"""What goes on inside a kernel, for engines built with marks for NVIDIA's IKET.

CUPTI times whole kernels and needs nothing from the engine, so every pass has that. IKET times the
parts of a kernel its authors marked: loading, waiting, computing. It is an optional layer on top.
The two cannot record together and share no clock, so the marks come from another run of the same
build (``run-iket profile --postprocess json``) and are laid over the pass by kernel name and size,
each launch stretched to one length. They say how a kernel spends its time, not when it ran.
"""

import collections
import gzip
import json
import statistics
from collections.abc import Callable
from pathlib import Path

LAYER = "sonar-inside/1"
READS = (1,)  # the versions of IKET's own JSON (``meta.version``) this reads
SLICES = 24
LAUNCHES = 16  # of one kernel and size, spread over the recording, are plenty for an average
WARPS = 1024  # of one launch, likewise
PARTS = 8
UNMARKED, REST = "not marked", "other marks"


class InsideError(ValueError):
    """The file cannot be used; the message says why."""


def innermost(ranges: list[tuple[int, int, str]], start: int, end: int) -> list[tuple[int, int, str]]:
    """One warp's life as (start, end, part) without overlap: in nested marks the one entered last counts."""
    edges = sorted({start, end, *(at for a, b, _ in ranges for at in (a, b) if start < at < end)})
    out = []
    for a, b in zip(edges, edges[1:]):
        inside = [mark for mark in ranges if mark[0] <= a and mark[1] >= b]
        out.append((a, b, max(inside, key=lambda mark: (mark[0], -mark[1]))[2] if inside else UNMARKED))
    return out


def launch(one: dict, strings: list[str]) -> dict | None:
    """Warp-nanoseconds by part and slice of the launch, and its length."""
    lives = {life["locIdx"]: (life["startTs"], life["endTs"]) for life in one.get("warpLifetimes") or []}
    if not lives:
        return None
    begin, stop = min(a for a, _ in lives.values()), max(b for _, b in lives.values())
    step = max(1, len(lives) / WARPS)
    lives = {warp: lives[warp] for warp in (sorted(lives)[int(i * step)] for i in range(min(WARPS, len(lives))))}
    marks = collections.defaultdict(list)
    for mark in one.get("ranges") or []:
        first, last = mark["warpLocIdxs"][0], mark["warpLocIdxs"][-1]
        if first == last and first in lives:  # one that ends in another warp describes neither
            marks[first].append((mark["startTs"], mark["endTs"], strings[mark["rangeNameIdx"]]))
    width = max(1, stop - begin) / SLICES
    parts: dict[str, list[float]] = collections.defaultdict(lambda: [0.0] * SLICES)
    for warp, (start, end) in lives.items():
        for a, b, name in innermost(marks[warp], start, end):
            for index in range(int((a - begin) / width), min(SLICES - 1, int((b - begin) / width)) + 1):
                parts[name][index] += max(0.0, min(b, begin + (index + 1) * width) - max(a, begin + index * width))
    return {"ns": stop - begin, "parts": parts}


def read(paths: list[str], names: Callable[[list[str]], dict[str, str]], wanted: set[tuple[str, str]]) -> dict[tuple[str, str], dict]:
    """By (name, size), each ``wanted`` kernel the files have: launches, length and parts.

    A part's numbers are per cent of the warps running at the time: over the whole kernel, and in
    each of ``SLICES`` equal pieces of it."""
    found, seen = collections.defaultdict(list), set()
    for path in paths:
        try:
            raw = Path(path).read_bytes()
            data = json.loads(gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw)
            version = data["meta"]["version"]
            launches = [*data["launches"], *(one for graph in data["graphLaunches"].values() for one in graph)]
        except (OSError, EOFError, ValueError, KeyError, TypeError, AttributeError) as error:
            raise InsideError(f"{path}: not a JSON trace from run-iket ({type(error).__name__}: {error})") from error
        if version not in READS:
            raise InsideError(f"{path}: IKET's file has version {version}; this Sonar reads {', '.join(map(str, READS))}")
        plain = names(sorted({one["kernelName"] for one in launches}))
        for one in launches:
            key = (plain[one["kernelName"]], "x".join(str(one[f"gridDim{axis}"]) for axis in "XYZ"))
            seen.add(" ".join(key))
            if key in wanted:
                found[key].append((one, data["stringTable"]))
    out = {}
    for key, every in found.items():
        step = max(1, len(every) / LAUNCHES)
        some = [made for made in (launch(*every[int(i * step)]) for i in range(min(LAUNCHES, len(every)))) if made]
        marked = {name for made in some for name in made["parts"]} - {UNMARKED}
        if not marked:
            continue
        # Each launch counts the same, however long it took.
        total = {name: [sum((made["parts"].get(name) or [0.0] * SLICES)[i] / made["ns"] for made in some) for i in range(SLICES)]
                 for name in [*marked, UNMARKED]}
        order = sorted(marked, key=lambda name: (-sum(total[name]), name))
        if len(order) > PARTS:
            total[REST] = [sum(total[name][i] for name in order[PARTS - 1:]) for i in range(SLICES)]
            order = [*order[:PARTS - 1], REST]
        order.append(UNMARKED)
        running = [sum(total[name][i] for name in order) or 1.0 for i in range(SLICES)]
        out[key] = {"size": key[1], "launches": len(every), "length_us": round(statistics.median(made["ns"] for made in some) / 1000, 2),
                    "parts": [[name, round(100 * sum(total[name]) / sum(running), 1), [round(100 * total[name][i] / running[i]) for i in range(SLICES)]]
                              for name in order]}
    if not out:
        raise InsideError(f"no marked kernel of this pass is in {', '.join(paths)}, which {'has ' + ', '.join(sorted(seen)[:8]) if seen else 'has none at all'}")
    return out
