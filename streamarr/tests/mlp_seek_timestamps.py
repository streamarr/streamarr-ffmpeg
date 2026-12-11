#!/usr/bin/env python3
"""Check the first TrueHD and MLP packets and decoded samples after a Matroska seek.

    python3 streamarr/tests/mlp_seek_timestamps.py --ffmpeg PATH"""
import argparse
import collections
import os
import subprocess
import sys
import tempfile

from ffmpeg_cli import ffmpeg_run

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


def write_source(ffmpeg, source, codec, case):
    ffmpeg_run(ffmpeg, [
        "-f", "lavfi", "-i", "color=size=16x16:rate=1000/%d:duration=4" % case.seek_ms,
        "-f", "lavfi", "-i", "sine=frequency=997:sample_rate=%d:duration=4" % case.rate,
        "-c:v", "ffv1", "-g", "1", "-ac", "2", "-c:a", codec, "-max_interval", "16",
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


def check(ffmpeg, source, case):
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


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ffmpeg", required=True)
    arguments = parser.parse_args()
    failures = 0
    with tempfile.TemporaryDirectory() as directory:
        source = os.path.join(directory, "source.mkv")
        for codec in ("truehd", "mlp"):
            for case in CASES:
                name = "%s at %d Hz, seek to %d ms" % (codec, case.rate, case.seek_ms)
                try:
                    write_source(arguments.ffmpeg, source, codec, case)
                    check(arguments.ffmpeg, source, case)
                except (RuntimeError, subprocess.TimeoutExpired) as error:
                    failures += 1
                    print("%s: WRONG, %s" % (name, error))
                else:
                    print("%s: ok" % name)
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
