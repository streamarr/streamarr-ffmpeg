#!/usr/bin/env python3
"""Checks that a scale which converts nothing copies every row of a frame on every thread count.

    python3 streamarr/tests/swscale_noop_copy.py --ffmpeg PATH

Everything is synthetic: testsrc2 pictures, which name no primaries, transfer or matrix. The scale
filter keeps their size and only declares BT.709 primaries and transfer on its output. The frames
then differ, so the filter hands them to swscale, but swscale reads unknown primaries and transfer
as the ones it converts to, so its graph converts nothing and copies the frame in slices on its
threads. One case runs the transcode worker's own scale for a source whose only tag is limited
range and whose matrix the worker assumes to be BT.709.

Each case runs three pictures through that scale and compares them byte for byte with the same
pictures without it. The thread counts make slices whose height is not a multiple of the format's
vertical chroma subsampling: 720 lines over 16 threads are slices of 45, over 32 of 23, and 1080
lines over 24 are slices of 45. Without streamarr-0023 swscale cuts the copy's slices on any line,
and each slice that starts on an odd line leaves one chroma row of 4:2:0 unwritten: rows 44, 89,
134 and so on hold whatever the output buffer held, often zeros, a green line every 90 lines. Two
controls pass with or without the patch: 720 lines over 12 threads, slices of 60, and 4:2:2,
which has no vertical subsampling.

Exits 0 when every case copies every row, 1 when one does not, or FFmpeg fails or runs for more
than TIMEOUT_SECONDS.
"""
import argparse
import subprocess
import sys

# The transcode worker's scale for an SDR or untagged source, with the BT.709 matrix it assumes.
WORKER_SCALE = ("setparams=range=tv,scale=-2:{height}:in_color_matrix=bt709:out_color_matrix=bt709"
                ":out_range=tv:out_primaries=bt709:out_transfer=bt709:threads={threads}")
BARE_SCALE = "scale=-2:{height}:out_primaries=bt709:out_transfer=bt709:threads={threads}"
# (pixel format, width, height, threads, scale)
CASES = [
    ("yuv420p", 1280, 720, 16, BARE_SCALE),
    ("yuv420p", 1280, 720, 32, BARE_SCALE),
    ("yuv420p", 1920, 1080, 24, BARE_SCALE),
    ("yuv420p", 1280, 720, 16, WORKER_SCALE),
    ("yuv420p10le", 1280, 720, 16, BARE_SCALE),
    ("nv12", 1280, 720, 16, BARE_SCALE),
    ("yuv410p", 1280, 720, 16, BARE_SCALE),
    ("yuv420p", 1280, 720, 12, BARE_SCALE),
    ("yuv422p", 1280, 720, 16, BARE_SCALE),
]
# (bytes per sample, planes as (horizontal, vertical) subsampling shifts and samples per pixel)
LAYOUTS = {
    "yuv420p": (1, [(0, 0, 1), (1, 1, 1), (1, 1, 1)]),
    "yuv420p10le": (2, [(0, 0, 1), (1, 1, 1), (1, 1, 1)]),
    "nv12": (1, [(0, 0, 1), (1, 1, 2)]),
    "yuv410p": (1, [(0, 0, 1), (2, 2, 1), (2, 2, 1)]),
    "yuv422p": (1, [(0, 0, 1), (1, 0, 1), (1, 0, 1)]),
}
FRAMES = 3
# Each run takes well under a second. A run that does not end is a failure, not a reason to wait
# for the job's timeout.
TIMEOUT_SECONDS = 60


def planes(pixel_format, width, height):
    """Returns each plane's row length in bytes and its number of rows."""
    sample_bytes, layout = LAYOUTS[pixel_format]
    return [(-(-width >> x) * samples * sample_bytes, -(-height >> y))
            for x, y, samples in layout]


def decoded(ffmpeg, video_filter):
    result = subprocess.run([ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error",
                             "-f", "lavfi", "-i", video_filter, "-frames:v", str(FRAMES),
                             "-f", "rawvideo", "-"],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            timeout=TIMEOUT_SECONDS)
    if result.returncode != 0:
        log = result.stderr.decode("utf-8", "replace").strip().splitlines()
        raise RuntimeError("FFmpeg exited with %d: %s" % (result.returncode,
                                                          log[0] if log else ""))
    return result.stdout


def differing_rows(pixel_format, width, height, copied, source):
    """Lists (frame, plane, row) for every row of the copy that differs from the source."""
    layout = planes(pixel_format, width, height)
    frame_bytes = sum(row_bytes * rows for row_bytes, rows in layout)
    if len(copied) != len(source) or len(source) != FRAMES * frame_bytes:
        return None
    rows = []
    offset = 0
    for frame in range(FRAMES):
        for plane, (row_bytes, count) in enumerate(layout):
            for row in range(count):
                end = offset + row_bytes
                if copied[offset:end] != source[offset:end]:
                    rows.append((frame, plane, row))
                offset = end
    return rows


def check(ffmpeg, case):
    """Says how the scaled pictures differ from the source's, or returns None."""
    pixel_format, width, height, threads, scale = case
    source = "testsrc2=size=%dx%d:rate=24,format=%s" % (width, height, pixel_format)
    try:
        expected = decoded(ffmpeg, source)
        copied = decoded(ffmpeg, source + "," + scale.format(height=height, threads=threads))
    except subprocess.TimeoutExpired:
        return "FFmpeg did not finish within %d s" % TIMEOUT_SECONDS
    except RuntimeError as error:
        return str(error)
    rows = differing_rows(pixel_format, width, height, copied, expected)
    if rows is None:
        return "FFmpeg wrote %d bytes, the source %d" % (len(copied), len(expected))
    if not rows:
        return None
    first = [row for frame, plane, row in rows if (frame, plane) == rows[0][:2]]
    return "%d rows differ; frame %d plane %d rows %s" % (
        len(rows), rows[0][0], rows[0][1], ", ".join(str(row) for row in first[:10]))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--ffmpeg", required=True)
    arguments = parser.parse_args()
    failures = 0
    for case in CASES:
        pixel_format, width, height, threads, scale = case
        error = check(arguments.ffmpeg, case)
        failures += error is not None
        print("%s %dx%d, %d threads, %s scale: %s" % (
            pixel_format, width, height, threads, "worker" if scale == WORKER_SCALE else "bare",
            "ok" if error is None else "WRONG, " + error))
    print("%d WRONG" % failures)
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
