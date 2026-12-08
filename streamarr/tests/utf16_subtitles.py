#!/usr/bin/env python3
"""Checks that FFmpeg reads every byte of each character of UTF-16 text subtitles.

    python3 streamarr/tests/utf16_subtitles.py --ffmpeg PATH

Everything is synthetic. The check writes four cues with nine lines. Seven of them start with a
character of two, three or four UTF-8 bytes (Ü, 日 and 😀, the last a surrogate pair in UTF-16),
and two with ASCII. It writes them as SubRip in UTF-16 LE and BE with a byte order mark, and in
UTF-8 with and without one, each with LF, CRLF and CR line endings. ASS gets the same cues in the
same four encodings, with LF and CRLF: FFmpeg reads an ASS file with CR line endings as one line,
in UTF-8 too. WebVTT is not checked: it is UTF-8 only, and FFmpeg reads it byte by byte.

FFmpeg reads each file twice: a stream copy into the same format, which shows the text that the
demuxer hands on, and a conversion to WebVTT, which decodes it. Every cue's times and lines must
come out as written.

FFmpeg converts UTF-16 to UTF-8 one character at a time. After each line the SubRip reader peeks
past the line ending, and where no LF follows it, it peeks at the first character of the next
line. In a file with LF or CR line endings that is where each line of cue text starts. Without
streamarr-0020 that peek keeps only the first UTF-8 byte of the character, so in UTF-16 a cue line
that starts with a character of two or more UTF-8 bytes loses the rest of it, and the decoder
refuses the cue as invalid UTF-8.

Exits 0 when every cue comes out as written, 1 when one does not, or FFmpeg fails or runs for
more than TIMEOUT_SECONDS.
"""
import argparse
import os
import re
import subprocess
import sys
import tempfile

# (start ms, end ms, lines). Every line follows a line ending: the timing line or the line before.
CUES = [
    (1000, 2500, ["Über 日本"]),
    (3000, 4000, ["日本語の字幕", "Ärger über Öl"]),
    (5000, 6000, ["😀 smile", "ok"]),
    (7000, 8000, ["plain ASCII", "é", "ß 日", "😀"]),
]
LINES = sum(len(lines) for _, _, lines in CUES)
ENCODINGS = {
    "UTF-16 LE": lambda text: b"\xff\xfe" + text.encode("utf-16-le"),
    "UTF-16 BE": lambda text: b"\xfe\xff" + text.encode("utf-16-be"),
    "UTF-8": lambda text: text.encode("utf-8"),
    "UTF-8 with BOM": lambda text: b"\xef\xbb\xbf" + text.encode("utf-8"),
}
LINE_ENDINGS = {"LF": "\n", "CRLF": "\r\n", "CR": "\r"}
SRT_TIME = r"(\d+):(\d+):(\d+),(\d+)"
ASS_TIME = r"(\d+):(\d+):(\d+)\.(\d+)"
VTT_TIME = r"(?:(\d+):)?(\d+):(\d+)\.(\d+)"
# Each read takes well under a second. A reader that never reaches the end of its file is a
# failure, not a reason to wait for the job's timeout.
TIMEOUT_SECONDS = 60


def srt_time(ms):
    return "%02d:%02d:%02d,%03d" % (ms // 3600000, ms // 60000 % 60, ms // 1000 % 60, ms % 1000)


def ass_time(ms):
    return "%d:%02d:%02d.%02d" % (ms // 3600000, ms // 60000 % 60, ms // 1000 % 60, ms % 1000 // 10)


def subrip(eol):
    return "".join("%d%s%s --> %s%s%s%s" % (number, eol, srt_time(start), srt_time(end), eol,
                                            eol.join(lines), eol * 2)
                   for number, (start, end, lines) in enumerate(CUES, 1))


def ass(eol):
    header = ["[Script Info]", "ScriptType: v4.00+", "PlayResX: 384", "PlayResY: 288", "",
              "[V4+ Styles]",
              "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, "
              "BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, "
              "BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
              "Style: Default,Arial,16,&Hffffff,&Hffffff,&H0,&H0,0,0,0,0,100,100,0,0,1,1,0,2,10,"
              "10,10,0", "",
              "[Events]",
              "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text"]
    events = ["Dialogue: 0,%s,%s,Default,,0,0,0,,%s" % (ass_time(start), ass_time(end),
                                                       "\\N".join(lines))
              for start, end, lines in CUES]
    return eol.join(header + events) + eol


FORMATS = {
    # name: (extension, FFmpeg muxer, writer, line endings)
    "SubRip": ("srt", "srt", subrip, ["LF", "CRLF", "CR"]),
    "ASS": ("ass", "ass", ass, ["LF", "CRLF"]),
}


def times(pattern, text):
    """Reads 'start --> end' (or, for ASS, the two fields) as milliseconds."""
    found = re.fullmatch(pattern, text)
    if found is None:
        raise ValueError("unexpected timing %r" % text)
    values = found.groups()
    half = len(values) // 2
    return tuple(((int(hours or 0) * 60 + int(minutes)) * 60 + int(seconds)) * 1000 +
                 int(fraction.ljust(3, "0"))
                 for hours, minutes, seconds, fraction in (values[:half], values[half:]))


def read_srt(text):
    cues = []
    for block in text.strip("\n").split("\n\n"):
        lines = block.split("\n")
        if len(lines) < 2:
            raise ValueError("unexpected cue %r" % block)
        cues.append(times(SRT_TIME + " --> " + SRT_TIME, lines[1]) + (lines[2:],))
    return cues


def read_vtt(text):
    blocks = text.strip("\n").split("\n\n")
    if blocks[0] != "WEBVTT":
        raise ValueError("unexpected header %r" % blocks[0])
    return [times(VTT_TIME + " --> " + VTT_TIME, lines[0]) + (lines[1:],)
            for lines in (block.split("\n") for block in blocks[1:])]


def read_ass(text):
    cues = []
    for line in text.split("\n"):
        if line.startswith("Dialogue: "):
            fields = line.rstrip("\r")[len("Dialogue: "):].split(",", 9)
            if len(fields) != 10:
                raise ValueError("unexpected event %r" % line)
            cues.append(times(ASS_TIME + "," + ASS_TIME, ",".join(fields[1:3])) +
                        (fields[9].split("\\N"),))
    return cues


READERS = {"srt": read_srt, "ass": read_ass, "webvtt": read_vtt}


def difference(cues):
    """Says how the cues differ from those written, or returns None."""
    if len(cues) != len(CUES):
        return "%d cues instead of %d" % (len(cues), len(CUES))
    wrong = []
    for number, (got, written) in enumerate(zip(cues, CUES), 1):
        if got[:2] != written[:2]:
            return "cue %d is at %d to %d ms, written at %d to %d ms" % ((number,) + got[:2] +
                                                                         written[:2])
        if len(got[2]) != len(written[2]):
            return "cue %d has %d lines instead of %d" % (number, len(got[2]), len(written[2]))
        wrong += [(number, index, line, wanted)
                  for index, (line, wanted) in enumerate(zip(got[2], written[2]), 1)
                  if line != wanted]
    if not wrong:
        return None
    number, index, line, wanted = wrong[0]
    return "%d of %d lines differ; the first, cue %d line %d, is %s, written %s" % (
        len(wrong), LINES, number, index, line.encode("utf-8", "surrogateescape").hex(" "),
        wanted.encode("utf-8").hex(" "))


def read(ffmpeg, path, codec, muxer):
    """Returns how the cues FFmpeg writes differ from those written, or None."""
    try:
        result = subprocess.run([ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error",
                                 "-i", path, "-map", "0:s:0", "-c:s", codec, "-f", muxer, "-"],
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                timeout=TIMEOUT_SECONDS)
    except subprocess.TimeoutExpired:
        return "FFmpeg did not finish within %d s" % TIMEOUT_SECONDS
    if result.returncode != 0:
        log = result.stderr.decode("utf-8", "replace").strip().splitlines()
        first = next((line for line in log if "Invalid UTF-8" in line), log[0] if log else "")
        return "FFmpeg exited with %d: %s" % (result.returncode, first)
    try:
        return difference(READERS[muxer](result.stdout.decode("utf-8", "surrogateescape")))
    except ValueError as error:
        return "FFmpeg wrote %s output that the check cannot read: %s" % (muxer, error)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--ffmpeg", required=True)
    arguments = parser.parse_args()
    failures = 0
    with tempfile.TemporaryDirectory() as folder:
        for name, (extension, muxer, writer, endings) in FORMATS.items():
            for ending in endings:
                for encoding, encode in ENCODINGS.items():
                    path = os.path.join(folder, "cues." + extension)
                    with open(path, "wb") as file:
                        file.write(encode(writer(LINE_ENDINGS[ending])))
                    for way, codec, out in (("stream copy", "copy", muxer),
                                            ("to WebVTT", "webvtt", "webvtt")):
                        error = read(arguments.ffmpeg, path, codec, out)
                        failures += error is not None
                        print("%s, %s, %s, %s: %s" % (name, encoding, ending, way,
                                                      "ok" if error is None else
                                                      "WRONG, " + error))
    print("%d WRONG" % failures)
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
