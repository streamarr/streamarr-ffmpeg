#!/usr/bin/env python3
"""Check TrueHD and MLP packet timing at a seek and at the start of a clip.

    python3 streamarr/tests/mlp_seek_timestamps.py --ffmpeg PATH --ffprobe PATH"""
import argparse
import collections
import json
import os
import subprocess
import sys
import tempfile

from ffmpeg_cli import TIMEOUT_SECONDS, ffmpeg_run

# A video keyframe sets the seek point independently of the audio. The encoder writes
# a major sync every 16 access units. At 48 kHz the 3 s seek lands on one (control).
Case = collections.namedtuple("Case", "rate seek_ms sync_sample")
CASES = [
    Case(44100, 3000, 132480),
    Case(48000, 3030, 145920),
    Case(96000, 3030, 291840),
    Case(48000, 3000, 144000),
    Case(96000, 3000, 288000),
]
Frame = collections.namedtuple("Frame", "dts pts duration size crc")
Packet = collections.namedtuple("Packet", "pts dts pos size digest key")


def write_source(ffmpeg, source, codec, case, interval=16):
    ffmpeg_run(ffmpeg, [
        "-f", "lavfi", "-i", "color=size=16x16:rate=1000/%d:duration=4" % case.seek_ms,
        "-f", "lavfi", "-i", "sine=frequency=997:sample_rate=%d:duration=4" % case.rate,
        "-c:v", "ffv1", "-g", "1", "-ac", "2", "-c:a", codec, "-max_interval", str(interval),
        "-strict", "experimental", "-y", source])


def read_audio(ffmpeg, source, rate, seek_ms=None):
    """Stream 0 copies packets in milliseconds. Stream 1 decodes to PCM in samples."""
    seek = [] if seek_ms is None else ["-ss", "%dms" % seek_ms]
    output = ffmpeg_run(ffmpeg, ["-copyts", "-start_at_zero"] + seek + [
        "-i", source, "-map", "0:a", "-map", "0:a", "-c:a:0", "copy",
        "-c:a:1", "pcm_s32le", "-f", "framecrc", "pipe:1"])
    lines = output.decode("ascii").splitlines()
    if "#tb 0: 1/1000" not in lines or "#tb 1: 1/%d" % rate not in lines:
        raise RuntimeError("unexpected time base for copied packets or decoded samples")
    packets, pcm = [], []
    for line in lines:
        if line.startswith("#"):
            continue
        stream, dts, pts, duration, size, crc = line.split(",")[:6]
        (packets if stream == "0" else pcm).append(
            Frame(int(dts), int(pts), int(duration), int(size), crc.strip()))
    if len(packets) < 2 or len(pcm) != len(packets):
        raise RuntimeError("got %d packets and %d PCM frames" % (len(packets), len(pcm)))
    return packets, pcm


def probe(ffprobe, source, raw=False, seek_ms=None, max_packet_size=None):
    # Keep video selected during the seek. Selecting only audio seeks to an earlier
    # audio keyframe, bypassing the discarded blocks.
    options = ["-fflags", "+noparse+nofillin"] if raw else []
    if seek_ms is not None:
        options += ["-read_intervals", "%.3f%%+0.050" % (seek_ms / 1000)]
    if max_packet_size is not None:
        options += ["-max_packet_size", str(max_packet_size)]
    output = subprocess.check_output([ffprobe, "-v", "error"] + options + [
        "-show_packets", "-show_data_hash", "sha256", "-show_entries",
        "packet=codec_type,pts,dts,pos,size,data_hash,flags", "-of", "json", source],
        timeout=TIMEOUT_SECONDS)
    return [Packet(p.get("pts"), p.get("dts"), p.get("pos"), int(p["size"]), p["data_hash"],
                   "K" in p["flags"])
            for p in json.loads(output)["packets"] if p["codec_type"] == "audio"]


def check_seek(ffmpeg, ffprobe, source, case):
    packets, pcm = read_audio(ffmpeg, source, case.rate)
    sought, decoded = read_audio(ffmpeg, source, case.rate, case.seek_ms)
    # These sources have 40 samples per access unit at 44.1 and 48 kHz, 80 at 96 kHz.
    # Check the exact sync reached so a seek to an earlier keyframe cannot pass.
    index = case.sync_sample // pcm[0].duration
    if index >= len(pcm) or pcm[index].pts != case.sync_sample:
        raise RuntimeError("continuous read misses sample %d" % case.sync_sample)
    expected, actual = packets[index], sought[0]
    if (actual.size, actual.crc) != (expected.size, expected.crc):
        raise RuntimeError("expected packet %s at sample %d, got %s" %
                           (expected.crc, case.sync_sample, actual.crc))
    if (actual.pts, actual.dts) != (expected.pts, expected.dts):
        raise RuntimeError("packet %s has PTS/DTS %d/%d ms, continuous read %d/%d ms" %
                           (actual.crc, actual.pts, actual.dts, expected.pts, expected.dts))
    if sought[1:] != packets[index + 1:]:
        raise RuntimeError("later packets differ from the continuous read")
    if [(f.duration, f.size, f.crc) for f in decoded] != [
            (f.duration, f.size, f.crc) for f in pcm[index:]]:
        raise RuntimeError("decoded PCM differs from the continuous read at sample %d" %
                           case.sync_sample)
    # Matroska rounds the first timestamp to a millisecond. The next frame must
    # follow it by exactly one access unit, without a jump back to the source clock.
    first_pts = (expected.pts * case.rate + 500) // 1000
    if decoded[0].pts != first_pts or decoded[1].pts != first_pts + decoded[0].duration:
        raise RuntimeError("first decoded timestamps are %d and %d for sample %d" %
                           (decoded[0].pts, decoded[1].pts, case.sync_sample))
    blocks = probe(ffprobe, source, raw=True)
    after = probe(ffprobe, source, seek_ms=case.seek_ms)
    if not after or after[0].digest != blocks[index].digest:
        raise RuntimeError("ffprobe missed the expected major sync")
    if after[0].pos != blocks[index].pos or after[0].pos is None:
        raise RuntimeError("sync position %s, expected block at %s" %
                           (after[0].pos, blocks[index].pos))


def check_clip(ffmpeg, ffprobe, directory, source, codec, case):
    """Cut between syncs and compare a sequential read with the unparsed blocks."""
    clip = os.path.join(directory, "clip.mkv")
    copy = ["-i", source, "-ss", "0.002", "-map", "0:a", "-c:a", "copy", "-copyinkf", "-y"]
    ffmpeg_run(ffmpeg, copy + [clip])
    blocks = probe(ffprobe, clip, raw=True)
    sync = next((i for i, block in enumerate(blocks) if block.key), None)
    if not sync:
        raise RuntimeError("the clip needs non-sync blocks before its first major sync")
    parsed = probe(ffprobe, clip)
    if len(parsed) != len(blocks) - sync:
        raise RuntimeError("unexpected number of Matroska packets after sync")
    for block, packet in zip(blocks[sync:], parsed):
        if packet != block._replace(dts=block.pts):
            raise RuntimeError("Matroska block %s, parsed %s" % (block, packet))
    print("%s Matroska clip: ok" % codec)
    if codec != "truehd":
        return
    ts = os.path.join(directory, "clip.m2ts")
    for payload in (1, 2930):
        ffmpeg_run(ffmpeg, copy + ["-pes_payload_size", str(payload), ts])
        check_pes(ffprobe, ts, blocks, sync, payload)

    # With just one PES the demuxer cannot fill missing timestamps backwards
    # from a later PES. The first 346 bytes include the entire sync header.
    ffmpeg_run(ffmpeg, copy + ["-t", "0.050", "-pes_payload_size", "2930", ts])
    if sync != 14 or sum(b.size for b in blocks[:sync]) != 338:
        raise RuntimeError("expected a 338-byte prefix of 14 access units")
    if len(probe(ffprobe, ts, raw=True)) != 1:
        raise RuntimeError("expected a single PES in the 50 ms clip")
    check_pes(ffprobe, ts, blocks[:60], sync, 2930, (None, 184, 345, 346))

    # The sync lies beyond the four saved packet descriptors in one clip
    # and inside a later PES in the other.
    write_source(ffmpeg, source, codec, case, interval=64)
    copy += ["-t", "0.240"]
    ffmpeg_run(ffmpeg, copy + [clip])
    blocks = probe(ffprobe, clip, raw=True)
    sync = next((i for i, block in enumerate(blocks) if block.key), None)
    if sync != 62 or sum(b.size for b in blocks[:sync]) <= 4 * 184:
        raise RuntimeError("expected a long prefix before the first major sync")
    for payload in (2930, 1024):
        ffmpeg_run(ffmpeg, copy + ["-pes_payload_size", str(payload), ts])
        check_pes(ffprobe, ts, blocks, sync, payload, (None, 184))


def check_pes(ffprobe, ts, blocks, sync, payload, packet_sizes=(None,)):
    """Derive times and positions from whole PES packets before fragmenting them."""
    expected = []
    index = 0
    for pes in probe(ffprobe, ts, raw=True):
        start = index
        remaining = pes.size
        while remaining > 0 and index < len(blocks):
            unit = blocks[index]
            remaining -= unit.size
            if index >= sync:
                # 40 samples at 48 kHz span 75 ticks on the 90 kHz PES clock.
                pts = pes.pts + (index - start) * 75
                pos = pes.pos if index == start or index == sync else None
                expected.append(unit._replace(pts=pts, dts=pts, pos=pos))
            index += 1
        if remaining:
            raise RuntimeError("muxer split an access unit across PES packets")
        if start <= sync < index:
            if (start == sync) != (payload == 1) or index <= sync + 1:
                raise RuntimeError("unexpected grouping in the PES containing the major sync")
            if (start == 0) != (payload == 2930):
                raise RuntimeError("major sync in the wrong PES packet")
    if index != len(blocks):
        raise RuntimeError("PES payloads do not cover every access unit")
    for size in packet_sizes:
        name = "TrueHD MPEG-TS, %d units, payload %d, max_packet_size %s" % (
            len(expected), payload, size or "default")
        parsed = probe(ffprobe, ts, max_packet_size=size)
        if len(parsed) != len(expected):
            raise RuntimeError("%s: got %d units" % (name, len(parsed)))
        for i, (want, got) in enumerate(zip(expected, parsed)):
            if got != want:
                raise RuntimeError("%s, unit %d expected %s, got %s" % (name, i, want, got))
        print("%s: ok" % name)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ffmpeg", required=True)
    parser.add_argument("--ffprobe", help="defaults to ffprobe beside ffmpeg")
    arguments = parser.parse_args()
    ffprobe = arguments.ffprobe or os.path.join(os.path.dirname(arguments.ffmpeg), "ffprobe")
    failures = 0
    with tempfile.TemporaryDirectory() as directory:
        source = os.path.join(directory, "source.mkv")
        for codec in ("truehd", "mlp"):
            for case in CASES:
                name = "%s at %d Hz, seek to %d ms" % (codec, case.rate, case.seek_ms)
                write_source(arguments.ffmpeg, source, codec, case)
                try:
                    check_seek(arguments.ffmpeg, ffprobe, source, case)
                except (RuntimeError, subprocess.SubprocessError) as error:
                    failures += 1
                    print("%s: WRONG, %s" % (name, error))
                else:
                    print("%s: ok" % name)
                if case.rate == 48000 and case.seek_ms == 3030:
                    try:
                        check_clip(arguments.ffmpeg, ffprobe, directory, source, codec, case)
                    except (RuntimeError, subprocess.SubprocessError) as error:
                        failures += 1
                        print("%s clip: WRONG, %s" % (codec, error))
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
