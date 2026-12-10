#!/usr/bin/env python3
"""Checks that each CEA-608 roll-up and paint-on cue starts when its first character shows.

    python3 streamarr/tests/cea608_cue_start.py --ffmpeg PATH

Everything is synthetic. The check encodes a test picture with libx264 at 30 frames a second and
no B-frames, and puts CEA-608 field 1 caption data in an A53 SEI before the slice of each frame,
then reads the captions as the transcode worker does: the movie source's subcc output, written as
WebVTT. Every control code is sent twice, on two frames, and two characters follow on each frame,
so a roll-up or paint-on caption's first character shows four frames after the command that starts
it.

Roll-up captions start, add a line at each carriage return, are erased, then start again. Each
cue must start when its screen first shows it: the first cue and the first cue after the erase
at their first character, every other cue at its carriage return. The roll-up captions are read
twice, once with caption data on every frame and once with caption data from their first command
only. Paint-on captions show and are erased twice, and each cue starts at its first character.
Pop-on captions, which show at the end of caption command, must keep their times, also when
paint-on text comes between two of them without an erase.

Outside real-time mode FFmpeg takes a cue's start from the screen's previous capture, which
happens only at a carriage return or an erase. Without streamarr-0022 the first roll-up or
paint-on cue starts at 0, and a cue whose screen was erased starts at the erase.

Exits 0 when every cue comes out as expected, 1 when one does not, or FFmpeg fails or runs for
more than TIMEOUT_SECONDS.
"""
import argparse
import os
import re
import subprocess
import sys
import tempfile

FPS = 30
DURATION = 28
# A roll-up or paint-on caption's first character shows four frames after the command that starts
# it: two for the command, sent twice, and two for the preamble address code, sent twice.
CHARACTER = 4 / FPS
# Cue times are within half a frame: WebVTT writes milliseconds.
TOLERANCE = 0.5 / FPS
# Each read takes a few seconds. A read that never ends is a failure, not a reason to wait for
# the job's timeout.
TIMEOUT_SECONDS = 120

ROLL_UP_TWO_ROWS = (0x14, 0x25)
RESUME_DIRECT_CAPTIONING = (0x14, 0x29)
RESUME_CAPTION_LOADING = (0x14, 0x20)
ROW_15_INDENT_4 = (0x14, 0x72)
CARRIAGE_RETURN = (0x14, 0x2D)
ERASE_DISPLAYED = (0x14, 0x2C)
ERASE_NON_DISPLAYED = (0x14, 0x2E)
END_OF_CAPTION = (0x14, 0x2F)
NULL = (0x00, 0x00)

COMMANDS = {
    "roll up": [ROLL_UP_TWO_ROWS, ROLL_UP_TWO_ROWS, ROW_15_INDENT_4, ROW_15_INDENT_4],
    "paint": [RESUME_DIRECT_CAPTIONING, RESUME_DIRECT_CAPTIONING, ROW_15_INDENT_4,
              ROW_15_INDENT_4],
    "load": [RESUME_CAPTION_LOADING, RESUME_CAPTION_LOADING, ERASE_NON_DISPLAYED,
             ERASE_NON_DISPLAYED, ROW_15_INDENT_4, ROW_15_INDENT_4],
    "line": [CARRIAGE_RETURN, CARRIAGE_RETURN],
    "erase": [ERASE_DISPLAYED, ERASE_DISPLAYED],
    "show": [END_OF_CAPTION, END_OF_CAPTION],
}

# (second, command, text)
ROLL_UP = [
    (2, "roll up", "CAPTION 01"),
    (6, "line", "CAPTION 02"),
    (10, "line", "CAPTION 03"),
    (14, "erase", ""),
    (18, "roll up", "CAPTION 04"),
    (22, "line", "CAPTION 05"),
    (26, "erase", ""),
]
ROLL_UP_CUES = [
    (2 + CHARACTER, 6, ["CAPTION 01"]),
    (6, 10, ["CAPTION 01", "CAPTION 02"]),
    (10, 14, ["CAPTION 02", "CAPTION 03"]),
    (18 + CHARACTER, 22, ["CAPTION 04"]),
    (22, 26, ["CAPTION 04", "CAPTION 05"]),
]
PAINT_ON = [
    (2, "paint", "PAINT 01"),
    (6, "erase", ""),
    (10, "paint", "PAINT 02"),
    (14, "erase", ""),
]
PAINT_ON_CUES = [
    (2 + CHARACTER, 6, ["PAINT 01"]),
    (10 + CHARACTER, 14, ["PAINT 02"]),
]
POP_ON = [
    (2, "load", "POP 01"),
    (4, "show", ""),
    (7, "erase", ""),
    (8, "load", "POP 02"),
    (10, "show", ""),
    (12, "load", "POP 03"),
    (14, "show", ""),
    (17, "erase", ""),
]
POP_ON_CUES = [
    (4, 7, ["POP 01"]),
    (10, 14, ["POP 02"]),
    (14, 17, ["POP 03"]),
]
# Paint-on text shows between two pop-on captions, and no erase clears it. FFmpeg writes no cue
# for that text, with or without streamarr-0022.
POP_ON_AROUND_PAINT_ON = [
    (2, "load", "POP 01"),
    (4, "show", ""),
    (6, "paint", "PAINT 01"),
    (8, "load", "POP 02"),
    (10, "show", ""),
    (13, "erase", ""),
]
POP_ON_AROUND_PAINT_ON_CUES = [
    (4, 10, ["POP 01"]),
    (10, 13, ["POP 02"]),
]

# name: (schedule, caption data from its first command only, expected cues)
CASES = {
    "roll-up, caption data on every frame": (ROLL_UP, False, ROLL_UP_CUES),
    "roll-up, caption data from the first command": (ROLL_UP, True, ROLL_UP_CUES),
    "paint-on": (PAINT_ON, False, PAINT_ON_CUES),
    "pop-on": (POP_ON, False, POP_ON_CUES),
    "pop-on around paint-on": (POP_ON_AROUND_PAINT_ON, False, POP_ON_AROUND_PAINT_ON_CUES),
}

VTT_TIME = r"(?:(\d+):)?(\d+):(\d+)\.(\d+)"


def odd(value):
    """Sets the odd parity bit of a CEA-608 byte."""
    data = value & 0x7F
    return data | 0x80 if bin(data).count("1") % 2 == 0 else data


def pairs(schedule):
    """Returns the byte pair each frame carries, by frame number."""
    sent = {}
    for second, command, text in schedule:
        raw = text.encode("ascii") + b"\0" * (len(text) % 2)
        codes = COMMANDS[command] + [(raw[i], raw[i + 1]) for i in range(0, len(raw), 2)]
        for offset, pair in enumerate(codes):
            frame = second * FPS + offset
            if frame in sent:
                raise ValueError("two commands at frame %d" % frame)
            sent[frame] = pair
    return sent


def sei(pair):
    payload = bytes([0xB5, 0x00, 0x31]) + b"GA94" + bytes([0x03, 0x41, 0xFF, 0xFC, odd(pair[0]),
                                                           odd(pair[1]), 0xFF])
    return bytes([0, 0, 0, 1, 6, 4, len(payload)]) + payload + bytes([0x80])


def captioned(stream, schedule, from_first_command):
    """Puts an A53 SEI with the frame's caption pair before the slice of each frame."""
    sent = pairs(schedule)
    first = min(sent) if from_first_command else 0
    headers = [i for i in range(3, len(stream)) if stream[i - 3:i] == b"\0\0\1"]
    starts = [header - 4 if header >= 4 and stream[header - 4] == 0 else header - 3
              for header in headers]
    out = bytearray(stream[:starts[0]])
    frame = 0
    for index, header in enumerate(headers):
        if stream[header] & 0x1F in (1, 5):
            if frame >= first:
                out += sei(sent.get(frame, NULL))
            frame += 1
        out += stream[starts[index]:starts[index + 1] if index + 1 < len(starts) else len(stream)]
    return bytes(out)


def ffmpeg(binary, arguments, folder):
    result = subprocess.run([binary, "-nostdin", "-hide_banner", "-loglevel", "error"] + arguments,
                            cwd=folder, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            timeout=TIMEOUT_SECONDS)
    if result.returncode != 0:
        log = result.stderr.decode("utf-8", "replace").strip().splitlines()
        raise RuntimeError("FFmpeg exited with %d: %s" % (result.returncode,
                                                         log[0] if log else ""))
    return result.stdout.decode("utf-8", "replace")


def seconds(hours, minutes, whole, fraction):
    return (int(hours or 0) * 60 + int(minutes)) * 60 + int(whole) + int(fraction) / 10 ** len(
        fraction)


def read_vtt(text):
    blocks = text.strip("\n").split("\n\n")
    if blocks[0] != "WEBVTT":
        raise ValueError("unexpected header %r" % blocks[0])
    cues = []
    for block in blocks[1:]:
        lines = block.split("\n")
        found = re.fullmatch(VTT_TIME + " --> " + VTT_TIME + r"(?: .*)?", lines[0])
        if found is None:
            raise ValueError("unexpected timing %r" % lines[0])
        values = found.groups()
        # The check compares lines without their indent, which FFmpeg writes as ASS hard spaces.
        cues.append((seconds(*values[:4]), seconds(*values[4:]),
                     [line.replace("\\h", " ").strip() for line in lines[1:]]))
    return cues


def difference(cues, expected):
    """Says how the cues differ from those expected, or returns None."""
    if len(cues) != len(expected):
        return "%d cues instead of %d: %s" % (len(cues), len(expected), shown(cues))
    wrong = ["cue %d is %s, expected %s" % (number, shown([got]), shown([wanted]))
             for number, (got, wanted) in enumerate(zip(cues, expected), 1)
             if abs(got[0] - wanted[0]) > TOLERANCE or abs(got[1] - wanted[1]) > TOLERANCE or
             got[2] != wanted[2]]
    return "; ".join(wrong) if wrong else None


def shown(cues):
    return ", ".join("%.3f to %.3f s %r" % (start, end, " / ".join(lines))
                     for start, end, lines in cues)


def check(binary, folder, picture, case):
    schedule, from_first_command, expected = CASES[case]
    with open(os.path.join(folder, "captioned.h264"), "wb") as file:
        file.write(captioned(picture, schedule, from_first_command))
    ffmpeg(binary, ["-y", "-fflags", "+genpts", "-f", "h264", "-framerate", str(FPS), "-i",
                    "captioned.h264", "-c", "copy", "captioned.mkv"], folder)
    output = ffmpeg(binary, ["-f", "lavfi", "-i", "movie=captioned.mkv:streams=dv[out0+subcc]",
                             "-map", "0:s", "-c:s", "webvtt", "-f", "webvtt", "-"], folder)
    return difference(read_vtt(output), expected)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--ffmpeg", required=True)
    arguments = parser.parse_args()
    failures = 0
    with tempfile.TemporaryDirectory() as folder:
        ffmpeg(arguments.ffmpeg, ["-f", "lavfi", "-i",
                                  "testsrc2=size=160x120:rate=%d:duration=%d" % (FPS, DURATION),
                                  "-c:v", "libx264", "-preset", "ultrafast", "-bf", "0",
                                  "-threads", "1", "-pix_fmt", "yuv420p", "-f", "h264",
                                  "picture.h264"], folder)
        with open(os.path.join(folder, "picture.h264"), "rb") as file:
            picture = file.read()
        for case in CASES:
            try:
                error = check(arguments.ffmpeg, folder, picture, case)
            except (RuntimeError, ValueError, subprocess.TimeoutExpired) as problem:
                error = str(problem)
            failures += error is not None
            print("%s: %s" % (case, "ok" if error is None else "WRONG, " + error))
    print("%d WRONG" % failures)
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
