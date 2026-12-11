#!/usr/bin/env python3
"""Checks that fragmented MP4 written to a pipe matches the same MP4 written to a file.

    python3 streamarr/tests/piped_mp4_box_sizes.py --ffmpeg PATH"""
import argparse
import collections
import os
import struct
import subprocess
import sys
import tempfile

# FFmpeg's output buffer (IO_BUFFER_SIZE in libavformat/avio.c). movenc fills in each box's size
# by seeking back to the box after writing it, and on a pipe it can seek back only within this
# buffer.
OUTPUT_BUFFER_BYTES = 32768
# 14 s of 24 fps H.264 with a keyframe every 12 s, one AAC track and one AC-3 track.
KEYFRAME_FRAMES = 288
SOURCE_SECONDS = 14
# The transcode worker's timestamp options and fragmented MP4 output (FfmpegCommandBuilder's
# MP4_MOVFLAGS, with 250 ms fragments).
WORKER_MOVFLAGS = "cmaf+delay_moov+skip_trailer+frag_keyframe+frag_discont"
WORKER_OUTPUT = ["-copyts", "-avoid_negative_ts", "disabled", "-start_at_zero", "-f", "mp4",
                 "-frag_duration", "250000"]
# A job that starts 1 s before the second keyframe: its copies start at the keyframe at 0 s and
# its encoded track at 11 s. The first moof waits for a sample of every track, so it holds 11 s
# of every copy: about 4.2 kB for each copied AAC track and 3.2 kB for the video.
JOB_START_SECONDS = 11
# Without cmaf, each tfhd holds the moof's offset from the start of the output.
OFFSET_MOVFLAGS = "delay_moov+skip_trailer+frag_keyframe+frag_discont"
# With -bitexact, the initialization vectors are the same on every run.
ENCRYPTION = ["-bitexact", "-encryption_scheme", "cenc-aes-ctr",
              "-encryption_key", "00112233445566778899aabbccddeeff",
              "-encryption_kid", "00112233445566778899aabbccddeeff"]
Case = collections.namedtuple("Case", "name box copies starts_late movflags options crosses")
# A case that starts late copies the AAC track and encodes the AC-3 track. The other cases copy
# every track from the start and stop after 1 s. The control's first moof fits in the buffer, so
# it passes with or without the patch. Each copy adds about 495 bytes to a delayed moov and 459 to
# a moov in the header, which has no edit lists, so 70 copies fill the buffer either way.
CASES = [
    Case("first moof, 8 copies", "moof", 8, True, WORKER_MOVFLAGS, [], True),
    Case("first moof, 7 copies (control)", "moof", 7, True, WORKER_MOVFLAGS, [], False),
    Case("first moof with offsets in tfhd, 8 copies", "moof", 8, True, OFFSET_MOVFLAGS, [], True),
    Case("encrypted first moof, 8 copies", "moof", 8, True, WORKER_MOVFLAGS, ENCRYPTION, True),
    Case("delayed moov, 70 copies", "moov", 70, False, WORKER_MOVFLAGS, [], True),
    Case("moov in the header, 70 copies", "moov", 70, False, "cmaf+skip_trailer+frag_keyframe",
         [], True),
]
# Each run takes well under a second. A run that does not end is a failure, not a reason to wait
# for the job's timeout.
TIMEOUT_SECONDS = 120


def ffmpeg_run(ffmpeg, arguments):
    result = subprocess.run([ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error"] + arguments,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            timeout=TIMEOUT_SECONDS)
    if result.returncode != 0:
        log = result.stderr.decode("utf-8", "replace").strip().splitlines()
        raise RuntimeError("FFmpeg exited with %d: %s" % (result.returncode,
                                                          log[0] if log else ""))
    return result.stdout


def write_source(ffmpeg, path):
    ffmpeg_run(ffmpeg, [
        "-f", "lavfi", "-i", "testsrc2=size=160x120:rate=24:duration=%d" % SOURCE_SECONDS,
        "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=%d" % SOURCE_SECONDS,
        "-f", "lavfi", "-i", "sine=frequency=880:sample_rate=48000:duration=%d" % SOURCE_SECONDS,
        "-map", "0:v", "-map", "1:a", "-map", "2:a",
        "-c:v", "libx264", "-preset", "veryfast", "-g", str(KEYFRAME_FRAMES),
        "-keyint_min", str(KEYFRAME_FRAMES), "-sc_threshold", "0", "-bf", "2",
        "-ac", "2", "-c:a:0", "aac", "-b:a:0", "96k", "-c:a:1", "ac3", "-b:a:1", "192k",
        "-y", path])


def job(source, case, output):
    """The worker's shape: video from one input and audio from another, both the same file."""
    start = ["-ss", str(JOB_START_SECONDS)] if case.starts_late else []
    maps = ["-map", "0:v"] + ["-map", "1:a:0"] * case.copies
    codecs = ["-c", "copy"]
    if case.starts_late:
        maps += ["-map", "1:a:1"]
        codecs += ["-c:a:%d" % case.copies, "aac", "-b:a:%d" % case.copies, "128k"]
    else:
        codecs += ["-t", "1"]
    return (start + ["-i", source] + start + ["-i", source] + maps
            + ["-map_metadata", "-1", "-map_chapters", "-1"] + codecs + case.options
            + WORKER_OUTPUT + ["-movflags", case.movflags, "-y", output])


def boxes(data, start, end):
    """Yields (offset, size, type) for each box from start to end, and stops after a box whose
    size does not end inside that range."""
    offset = start
    while offset + 8 <= end:
        size, kind = struct.unpack(">I4s", data[offset:offset + 8])
        yield offset, size, kind.decode("latin-1")
        if size < 8 or offset + size > end:
            return
        offset += size


def unsized_box(data):
    """Names the first top-level box, or box in a moof, whose size does not end inside its
    parent."""
    for offset, size, kind in boxes(data, 0, len(data)):
        if size < 8 or offset + size > len(data):
            return "%s at %d has size %d" % (kind, offset, size)
        if kind != "moof":
            continue
        for child_offset, child_size, child_kind in boxes(data, offset + 8, offset + size):
            if child_size < 8 or child_offset + child_size > offset + size:
                return "%s at %d in the moof at %d has size %d" % (
                    child_kind, child_offset, offset, child_size)
    return None


def fills_buffer(data, box):
    """Says whether the first box of the type reaches the end of the output buffer that it starts
    in. FFmpeg empties the buffer before each moof, and writes the moov right after the ftyp."""
    for offset, size, kind in boxes(data, 0, len(data)):
        if kind == box:
            start = 0 if box == "moof" else offset
            return start + size >= OUTPUT_BUFFER_BYTES
    raise RuntimeError("the file has no %s" % box)


def check(ffmpeg, source, directory, case):
    """Says how the piped MP4 differs from the file MP4, or returns None."""
    path = os.path.join(directory, "job.mp4")
    try:
        piped = ffmpeg_run(ffmpeg, job(source, case, "pipe:1"))
        ffmpeg_run(ffmpeg, job(source, case, path))
        with open(path, "rb") as stream:
            filed = stream.read()
        if fills_buffer(filed, case.box) != case.crosses:
            return "the file's first %s no longer %s the %d-byte output buffer" % (
                case.box, "fills" if case.crosses else "fits in", OUTPUT_BUFFER_BYTES)
    except subprocess.TimeoutExpired:
        return "FFmpeg did not finish within %d s" % TIMEOUT_SECONDS
    except RuntimeError as error:
        return str(error)
    problem = unsized_box(piped)
    if problem:
        return problem
    if piped != filed:
        first = next((i for i in range(min(len(piped), len(filed))) if piped[i] != filed[i]),
                     min(len(piped), len(filed)))
        return "the pipe got %d bytes and the file %d; they differ from byte %d" % (
            len(piped), len(filed), first)
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--ffmpeg", required=True)
    arguments = parser.parse_args()
    failures = 0
    with tempfile.TemporaryDirectory() as directory:
        source = os.path.join(directory, "source.mkv")
        write_source(arguments.ffmpeg, source)
        for case in CASES:
            error = check(arguments.ffmpeg, source, directory, case)
            failures += error is not None
            print("%s: %s" % (case.name, "ok" if error is None else "WRONG, " + error))
    print("%d WRONG" % failures)
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
