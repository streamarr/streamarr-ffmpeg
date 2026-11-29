#!/usr/bin/env python3
"""Checks that a filter reshapes each pixel of Dolby Vision profile 5 with its own chroma sample.

    python3 streamarr/tests/dolby_vision_chroma_edges.py --ffmpeg PATH --filter NAME
                                                         [--cpuflags FLAGS] [--keep DIR]

A 4:2:0 picture carries one chroma sample for each block of 2x2 pixels, and the profile 5
definition reshapes that sample with the piece its own code picks (ETSI GS CCM 001, clauses
5.4.2.1 and 5.4.2.2). A filter that blends neighbouring chroma samples before it reshapes them
picks a piece from a code that no sample holds, and where a curve steps at a pivot it writes a
coloured line along the edge. This check holds a filter to the block's own sample: every pixel of
a block must come out as a flat patch of the block's base-layer triple would.

Everything is synthetic. The picture is a frame of tiles of 16x16 pixels. In each tile luma is
flat, and the chroma samples alternate between two codes like the squares of a checkerboard, so
that every block is on an edge between the two codes, across and down. One code of each pair
lies below a pivot of P or T and the other at or above it. Other pairs lie in the first piece,
on either side of neutral, or move P and T in opposite directions. Each RPU
of dolby_vision_profile5_colour.py runs on its own stream, and so does one more whose P curve
steps by 0.0625 at code 512.

The exact codes of a block are those of dolby_vision_profile5_colour.py for its own triple, and
each of the block's four luma samples and its two chroma samples must be within that check's
tolerance of them. Colours that it leaves unchecked are left out here too. tonemap_cuda runs its
direct kernels (tradeoff=0).
Exits 0 when every block is within tolerance, 1 when one is not, 2 when the fixture is unusable.
"""
import argparse
import array
import importlib.util
import os
import sys
import tempfile

spec = importlib.util.spec_from_file_location(
    "colour", os.path.join(os.path.dirname(os.path.abspath(__file__)), "dolby_vision_profile5_colour.py"))
colour = importlib.util.module_from_spec(spec)
spec.loader.exec_module(colour)

TILE = 16
COLUMNS = 24
LUMAS = (320, 512, 704)
# Distances from a pivot, in codes, of the code below it and the code at or above it.
ACROSS_PIVOT = ((1, 0), (24, 24), (60, 60))
AROUND_NEUTRAL = (24, 60, 120)
# The checked blocks of an RPU whose chroma is not neutral.
MIN_COLOURED_BLOCKS_PER_RPU = 500

# P is a constant 0.5 below code 512 and 0.6875 - 0.25 s from it: both pieces map codes 256 and
# 768 to neutral, and the curve steps by 0.0625 at the pivot. T keeps its value.
STEP = "chroma step at a pivot"
colour.RPUS[STEP] = (colour.LUMA,
                     colour.Curve((0, 512, 1023), (colour.Polynomial((0.5, 0)), colour.Polynomial((0.6875, -0.25)))),
                     colour.one_piece(colour.Polynomial((0, 1))))


def with_chroma(luma, component, code, other=512):
    return (luma, code, other) if component == 1 else (luma, other, code)


def tiles_of(rpu):
    """The tiles of an RPU's picture, each a pair of base-layer triples."""
    tiles = []
    for luma in LUMAS:
        for component in (1, 2):
            inner = colour.RPUS[rpu][component].pivots[1:-1]
            for pivot in inner:
                for below, above in ACROSS_PIVOT:
                    tiles.append((with_chroma(luma, component, pivot - below),
                                  with_chroma(luma, component, pivot + above)))
            # Two codes in the first piece, and codes on either side of neutral.
            first = inner[0] if inner else 512
            tiles.append((with_chroma(luma, component, first - 140), with_chroma(luma, component, first - 20)))
            tiles += [(with_chroma(luma, component, 512 - away), with_chroma(luma, component, 512 + away))
                      for away in AROUND_NEUTRAL]
        # A pair that moves P and T together.
        tiles.append(((luma, 400, 620), (luma, 620, 400)))
    tiles += [((512, 512, 512), (512, 512, 512))] * (-len(tiles) % COLUMNS)
    return tiles


def size_of(tiles):
    return COLUMNS * TILE, len(tiles) // COLUMNS * TILE


def own_triple(tiles, column, row):
    """The triple of the chroma sample at a chroma column and row."""
    half = TILE // 2
    pair = tiles[(row // half) * COLUMNS + column // half]
    return pair[(column + row) % 2]


def picture(tiles):
    width, height = size_of(tiles)
    luma = array.array("H", (tiles[(y // TILE) * COLUMNS + x // TILE][0][0]
                             for y in range(height) for x in range(width)))
    planes = [luma]
    for component in (1, 2):
        planes.append(array.array("H", (own_triple(tiles, x, y)[component]
                                        for y in range(height // 2) for x in range(width // 2))))
    if sys.byteorder == "big":
        for plane in planes:
            plane.byteswap()
    return b"".join(plane.tobytes() for plane in planes)


def check(tiles, raw, rpu, arguments):
    """Prints the blocks out of tolerance. Returns how many coloured blocks were checked and how many
    checked blocks failed."""
    width, height = size_of(tiles)
    samples = array.array("H")
    samples.frombytes(raw)
    if sys.byteorder == "big":
        samples.byteswap()
    luma, cb, cr = (samples[:width * height], samples[width * height:width * height * 5 // 4],
                    samples[width * height * 5 // 4:])
    above_range = colour.FILTERS[arguments.filter][2]
    exact = {}
    checked, coloured, failures, largest = 0, 0, [], [0, 0, 0]
    for row in range(height // 2):
        for column in range(width // 2):
            triple = own_triple(tiles, column, row)
            if triple not in exact:
                exact[triple] = colour.exact_codes(triple, rpu)
            expected, kind = exact[triple]
            if kind != colour.IN_GAMUT and not (kind == colour.ABOVE_RANGE and above_range):
                continue
            grey = triple[1:] == (512, 512)
            checked += 1
            coloured += not grey
            tolerance = colour.GREY_TOLERANCE if grey else colour.COLOUR_TOLERANCE
            written = ([luma[(2 * row + dy) * width + 2 * column + dx] for dy in (0, 1) for dx in (0, 1)],
                       [cb[row * width // 2 + column]], [cr[row * width // 2 + column]])
            furthest = [max(values, key=lambda value: abs(value - expected[component]))
                        for component, values in enumerate(written)]
            errors = [abs(furthest[component] - expected[component]) for component in range(3)]
            largest = [max(pair) for pair in zip(largest, errors)]
            if max(errors) > tolerance:
                failures.append((triple, expected, furthest))
    for triple, expected, furthest in failures[:12]:
        print("%s, block of I/P/T %4d/%4d/%4d: exact Y/Cb/Cr %4d/%4d/%4d, %s wrote %4d/%4d/%4d"
              % ((rpu,) + tuple(triple) + tuple(expected) + (arguments.filter,) + tuple(furthest)))
    print("%s, %s RPU: %d of %d checked blocks (%d coloured) are further from the exact code than allowed "
          "(grey %d, colour %d); largest error Y %d, Cb %d, Cr %d"
          % ((arguments.filter, rpu, len(failures), checked, coloured, colour.GREY_TOLERANCE,
              colour.COLOUR_TOLERANCE) + tuple(largest)))
    return coloured, len(failures)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--ffmpeg", required=True)
    parser.add_argument("--filter", required=True, choices=sorted(colour.FILTERS))
    parser.add_argument("--cpuflags", help="FFmpeg's -cpuflags for the filtering run")
    parser.add_argument("--keep", help="write the fixtures and the outputs to this directory")
    arguments = parser.parse_args()
    device, graph, _ = colour.FILTERS[arguments.filter]
    cpuflags = ["-cpuflags", arguments.cpuflags] if arguments.cpuflags is not None else []
    ffmpeg = [arguments.ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-y"]
    failed = 0
    with tempfile.TemporaryDirectory() as temporary:
        folder = arguments.keep or temporary
        os.makedirs(folder, exist_ok=True)
        for rpu in colour.RPUS:
            tiles = tiles_of(rpu)
            width, height = size_of(tiles)
            frame = picture(tiles)
            source, base, stream = (os.path.join(folder, "edges-%s.%s" % (colour.slug(rpu), extension))
                                    for extension in ("yuv", "base.hevc", "hevc"))
            with open(source, "wb") as file:
                file.write(frame)
            colour.run(ffmpeg + ["-f", "rawvideo", "-pix_fmt", "yuv420p10le", "-s", "%dx%d" % (width, height),
                                 "-color_range", "pc", "-i", source, "-frames:v", "1", "-c:v", "libx265",
                                 "-x265-params", "lossless=1:range=full:log-level=error", "-f", "hevc", base])
            with open(base, "rb") as file:
                access_unit = file.read()
            with open(stream, "wb") as file:
                file.write(access_unit + colour.rpu_nal(rpu))
            decoded = colour.run(ffmpeg + ["-i", stream, "-frames:v", "1", "-pix_fmt", "yuv420p10le",
                                           "-f", "rawvideo", "-"])
            if decoded != frame:
                sys.stderr.write("The decoded base layer differs from the tiles, so the fixture is unusable.\n")
                sys.exit(2)
            output = colour.run(ffmpeg + cpuflags + device + ["-i", stream, "-vf", graph, "-frames:v", "1",
                                                              "-pix_fmt", "yuv420p10le", "-f", "rawvideo", "-"])
            if arguments.keep:
                with open(os.path.join(folder, "edges-%s-%s.yuv" % (arguments.filter, colour.slug(rpu))),
                          "wb") as file:
                    file.write(output)
            if len(output) != len(frame):
                sys.stderr.write("%s wrote %d bytes where one frame is %d.\n"
                                 % (arguments.filter, len(output), len(frame)))
                sys.exit(2)
            coloured, failures = check(tiles, output, rpu, arguments)
            if coloured < MIN_COLOURED_BLOCKS_PER_RPU:
                sys.stderr.write("Only %d coloured blocks of the %s RPU are checked, so the fixture is unusable.\n"
                                 % (coloured, rpu))
                sys.exit(2)
            failed += failures
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
