#!/usr/bin/env python3
"""Checks that frames before zero pass from one filtergraph to the next.

    python3 streamarr/tests/linked_filter_graphs.py --ffmpeg PATH

Everything is synthetic: a sine tone and a test pattern from FFmpeg's lavfi sources. Each case
moves the source's frames back in a filtergraph, so that the first frame starts before zero, and
passes them on to the output with anull or null. The framecrc muxer writes each frame's time,
duration, size and checksum. FFmpeg runs once with both filters in one -filter_complex, and once
for each way that frames reach a second -filter_complex:

    linked filtergraphs: the first filtergraph's output feeds the second
    a loopback decoder: the first output encodes the moved frames as PCM or raw video, and
    -dec 0:0 decodes them for the second filtergraph

Each must write the same frames as the run with one filtergraph, starting at the time the source
was moved to and lasting as long as the source.

The cases move audio by a whole frame of 1024 samples, audio by 1008 samples so that the first
frame straddles zero, video by one frame, and audio by a whole frame after the input's -ss and -t,
which the first filtergraph applies.

FFmpeg trims a filtergraph output bound to an encoder to the output file's -ss, -t and -to, and an
input fed by a demuxed stream to the input file's. Without streamarr-0021 every other output and
input is trimmed with fields that were never set: from 0, with no end. The output that feeds
another filtergraph and the input that it feeds both drop every frame before zero, and cut the part
before zero from an audio frame that straddles it, and so does an input fed by a loopback decoder.
A video frame that straddles zero is dropped whole.

Exits 0 when every case passes, 1 when one does not, or FFmpeg fails or runs for more than
TIMEOUT_SECONDS.
"""
import argparse
import collections
import subprocess
import sys

SINE = ["-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=0.1"]
PATTERN = ["-f", "lavfi", "-i", "testsrc2=size=64x64:rate=25:duration=0.2"]
AUDIO = dict(stream="[0:a]", passthrough="anull", encoder=["-c:a", "pcm_s16le"])
VIDEO = dict(stream="[0:v]", passthrough="null",
             encoder=["-c:v", "rawvideo", "-fps_mode", "passthrough"])
# move: the filter that moves the frames back. start and duration: the first frame's time and
# the frames' total duration, in the output's time base, 1/48000 for audio and 1/25 for video.
Case = collections.namedtuple("Case", "source stream move passthrough encoder start duration")
CASES = {
    "audio moved back by a whole frame": Case(
        SINE, move="asetpts=PTS-1024/(SR*TB)", start=-1024, duration=4800, **AUDIO),
    "audio moved back by part of a frame": Case(
        SINE, move="asetpts=PTS-1008/(SR*TB)", start=-1008, duration=4800, **AUDIO),
    "video moved back by one frame": Case(
        PATTERN, move="setpts=PTS-1/(FRAME_RATE*TB)", start=-1, duration=5, **VIDEO),
    "audio moved back by a whole frame after -ss and -t": Case(
        ["-ss", "0.025", "-t", "0.05"] + SINE, move="asetpts=PTS-1024/(SR*TB)", start=-1024,
        duration=2400, **AUDIO),
}
# Each run takes well under a second. A run that never ends is a failure, not a reason to wait
# for the job's timeout.
TIMEOUT_SECONDS = 60


def one_filtergraph(case):
    return ["-filter_complex", case.stream + case.move + "," + case.passthrough + "[out]"]


def linked_filtergraphs(case):
    return ["-filter_complex", case.stream + case.move + "[moved]",
            "-filter_complex", "[moved]" + case.passthrough + "[out]"]


def loopback_decoder(case):
    # The first output encodes the moved frames, and -dec 0:0 decodes them for the next filtergraph.
    return (["-filter_complex", case.stream + case.move + "[moved]", "-map", "[moved]"]
            + case.encoder + ["-f", "null", "-", "-dec", "0:0",
                              "-filter_complex", "[dec:0]" + case.passthrough + "[out]"])


ROUTES = {"linked filtergraphs": linked_filtergraphs, "a loopback decoder": loopback_decoder}


def frames(ffmpeg, case, route):
    """Returns the (pts, duration, size, checksum) of each frame, or why FFmpeg wrote none."""
    command = ([ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error"] + case.source
               + route(case) + ["-map", "[out]"] + case.encoder + ["-f", "framecrc", "-"])
    try:
        result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                timeout=TIMEOUT_SECONDS)
    except subprocess.TimeoutExpired:
        return "FFmpeg did not finish within %d s" % TIMEOUT_SECONDS
    if result.returncode != 0:
        log = result.stderr.decode("utf-8", "replace").strip().splitlines()
        return "FFmpeg exited with %d: %s" % (result.returncode, log[-1] if log else "")
    rows = []
    for line in result.stdout.decode("ascii").splitlines():
        if line.startswith("#"):
            continue
        _, _, pts, duration, size, checksum = (field.strip() for field in line.split(","))
        rows.append((int(pts), int(duration), int(size), checksum))
    return rows or "FFmpeg wrote no frame"


def difference(case, routed, together):
    if isinstance(routed, str):
        return routed
    if routed[0][0] != case.start:
        return "the first frame starts at %d, not %d" % (routed[0][0], case.start)
    total = sum(frame[1] for frame in routed)
    if total != case.duration:
        return "the frames last %d, not %d" % (total, case.duration)
    if routed != together:
        index = next((i for i, (a, b) in enumerate(zip(routed, together)) if a != b),
                     min(len(routed), len(together)))
        return "frame %d is %s, and with one filtergraph %s" % (
            index, routed[index] if index < len(routed) else "missing",
            together[index] if index < len(together) else "missing")
    return None


def check(ffmpeg, name, case):
    """Prints each route's result and returns how many were wrong."""
    together = frames(ffmpeg, case, one_filtergraph)
    if isinstance(together, str) or together[0][0] != case.start:
        print("%s: WRONG, with one filtergraph %s" % (
            name, together if isinstance(together, str) else
            "the first frame starts at %d, not %d" % (together[0][0], case.start)))
        return 1
    failures = 0
    for way, route in ROUTES.items():
        error = difference(case, frames(ffmpeg, case, route), together)
        failures += error is not None
        print("%s, through %s: %s" % (name, way, "ok" if error is None else "WRONG, " + error))
    return failures


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--ffmpeg", required=True)
    arguments = parser.parse_args()
    failures = sum(check(arguments.ffmpeg, name, case) for name, case in CASES.items())
    print("%d WRONG" % failures)
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
