"""What every Spark's GPU does during one forward pass, on one clock.

A small library (``trace/sonar_trace.c``) is loaded into the engine by CUDA itself, through two
environment variables, so an engine needs no change and no special build. It lists each kernel
and copy with CUPTI's start and end times. ``sonar trace record`` sends a request, records every
Spark for a moment, works out how far apart the Sparks' clocks are, and keeps one pass.

What it shows is the GPU. Network cards are not traced: a transfer appears as the kernel that
waits for it or combines what arrived, or as a gap in which the GPU has nothing to do.
"""

import argparse
import collections
import concurrent.futures
import gzip
import hashlib
import json
import re
import statistics
import subprocess
import threading
import time
from pathlib import Path

from . import chat, client, inside, machines, versions

SCHEMA = "sonar-trace/1"
RECORDING = "sonar-recording/1"  # everything recorded, kept with --raw
LINES = 1  # the form of the recorder's lines (trace/sonar_trace.c); a recording without a V line has form 1
COPIES = {1: "host to GPU", 2: "GPU to host", 8: "GPU to GPU", 10: "peer to peer"}
SSH = ("ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10")
WRITING = "Tell a long story about a lighthouse keeper who repairs clocks. Take your time and include many scenes."

# Runs on every Spark at once. The first answers with its clock; the others ask, and trust the
# exchange that came back quickest: the error is at most half of that round trip.
CLOCKS = r"""
import socket,sys,time
rank,address,port=int(sys.argv[1]),sys.argv[2],int(sys.argv[3])
s=socket.socket(socket.AF_INET,socket.SOCK_DGRAM)
if rank==0:
    s.bind(("",port)); s.settimeout(6)
    try:
        while True:
            data,who=s.recvfrom(64); s.sendto(data+b" %d"%time.time_ns(),who)
    except TimeoutError: print(0,0)
else:
    s.settimeout(.2); best=None; stop=time.time()+4
    for i in range(2000):
        if time.time()>stop: break
        a=time.time_ns(); s.sendto(b"%d"%i,(address,port))
        try: n,there=s.recvfrom(64)[0].split()
        except TimeoutError: continue
        b=time.time_ns()
        if int(n)==i and (best is None or b-a<best[0]): best=(b-a,int(there)-(a+b)//2)
        time.sleep(.0005)
    print(*(best[1],best[0]) if best else ("",""))
"""


class TraceError(RuntimeError):
    """The recording cannot be used; the message says why."""


def _ssh(node: str, command: str, *, stdin: str | None = None, timeout: float = 90) -> str:
    done = subprocess.run([*SSH, node, command], input=stdin, capture_output=True, text=True, timeout=timeout)
    if done.returncode:
        raise TraceError(f"{node}: {(done.stderr or done.stdout).strip()[-300:]}")
    return done.stdout


def _everywhere(nodes: list[str], work) -> list:
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(nodes)) as pool:
        return list(pool.map(work, range(len(nodes)), nodes))


def clocks(nodes: list[str], address: str | None = None, port: int = 29877) -> list[dict]:
    """For each Spark, ``offset_ns`` to add to its clock to get the first one's, and the ``error_ns``."""
    if len(nodes) == 1:
        return [{"offset_ns": 0, "error_ns": 0}]
    # The address by which the first Spark was reached is one the others usually reach too.
    address = address or _ssh(nodes[0], "echo ${SSH_CONNECTION}").split()[2]
    answers = _everywhere(nodes, lambda rank, node: _ssh(node, f"python3 - {rank} {address} {port}", stdin=CLOCKS).split())
    if any(len(answer) != 2 for answer in answers):
        raise TraceError(f"the Sparks could not compare clocks through {address}; name another with --address")
    return [{"offset_ns": int(offset), "error_ns": int(trip) // 2} for offset, trip in answers]


def capture(nodes: list[str], folder: str, seconds: float) -> list[str]:
    """One recording of ``seconds`` from every Spark, started together to within a connection."""
    script = (f"cd {folder} || exit 1; ls ready-* >/dev/null 2>&1 || {{ echo 'no engine has loaded the recorder here' >&2; exit 1; }}; "
              f"rm -f pass-*.txt; touch record; sleep {seconds}; rm record; "
              "for i in $(seq 200); do ls pass-*.txt >/dev/null 2>&1 && ! ls pass-*.part >/dev/null 2>&1 && break; sleep 0.05; done; sleep 0.2; "
              # An engine may have several processes that use CUDA: the busiest one computes the model.
              "gzip -c $(ls -S pass-*.txt | head -1) | base64 -w0")

    def one(rank: int, node: str) -> str:
        import base64
        text = _ssh(node, script)
        if not text:
            raise TraceError(f"{node}: nothing was recorded")
        return gzip.decompress(base64.b64decode(text)).decode()

    return _everywhere(nodes, one)


def parse(text: str) -> dict:
    """``events`` as (start, end, stream, graph, node, name, size), in the Spark's own real time."""
    events, ticks, whole = [], [], False
    for line in text.splitlines():
        kind, _, rest = line.partition(" ")
        if kind == "V":
            if int(rest) > LINES:
                raise TraceError(f"made by a newer recorder (form {rest}; this Sonar reads {LINES}). Update Sonar")
        elif kind == "K":
            start, end, stream, graph, node, x, y, z, name = rest.split(" ", 8)
            events.append((int(start), int(end), int(stream), int(graph), int(node), name, f"{x}x{y}x{z}"))
        elif kind == "C":
            start, end, stream, graph, node, size, way = map(int, rest.split())
            events.append((start, end, stream, graph, node, f"copy {COPIES.get(way, 'in memory')}", str(size)))
        elif kind == "S":
            start, end, stream, graph, node, size = map(int, rest.split())
            events.append((start, end, stream, graph, node, "fill", str(size)))
        elif kind == "T":
            ticks.append(tuple(map(int, rest.split())))
        elif kind == "E":
            dropped, lost = map(int, rest.split())
            if dropped or lost:
                raise TraceError(f"{dropped + lost} records were lost; record for a shorter time")
            whole = True
    if not whole or len(ticks) != 2:
        raise TraceError("the recording is not whole")
    shift = round(statistics.fmean(real - cupti for cupti, real in ticks))
    opened, closed = ticks[0][1], ticks[1][1]
    # What was running when the recording before this one stopped arrives now, with a wrong end.
    events = sorted((start + shift, end + shift, *rest) for start, end, *rest in events
                    if end >= start and start + shift >= opened and end + shift <= closed)
    return {"events": events, "window": (opened, closed)}


# --- one pass out of a recording -------------------------------------------------------------

def period(events: list[tuple]) -> tuple[str, list[int]]:
    """The kernel that begins a pass, and when each pass began.

    Kernels that run once a pass share one steady interval, whatever the engine; a layer's
    kernels run at shorter, uneven ones. Of those that run once, the one that starts after the
    longest wait begins the pass: before it the engine picks the next token's work."""
    at: dict[str, list[int]] = collections.defaultdict(list)
    waits: dict[str, list[int]] = collections.defaultdict(list)
    ended = events[0][0] if events else 0
    for start, end, *_, name, _size in events:
        at[name].append(start)
        waits[name].append(start - ended)
        ended = max(ended, end)
    steady = {}
    for name, starts in at.items():
        steps = [b - a for a, b in zip(starts, starts[1:])]
        if len(steps) >= 3 and statistics.pstdev(steps) < 0.35 * statistics.median(steps):
            steady[name] = statistics.median(steps)
    if not steady:
        raise TraceError("no kernel runs at a steady interval, so one pass cannot be told from the next; record for longer")
    alike = {name: [other for other, step in steady.items() if abs(step / steady[name] - 1) < 0.1] for name in steady}
    # A kernel that runs once in several passes can be steady too, but few are.
    once = max(alike.values(), key=lambda names: (len(names), steady[names[0]]))
    first = max(once, key=lambda name: statistics.median(waits[name]))
    return first, at[first]


def cut(ranks: list[list[tuple]]) -> list[list[tuple]]:
    """Each Spark's events of the same pass: of those every Spark recorded, one of middling length."""
    name, _ = period(ranks[0])
    begins = [[event[0] for event in events if event[5] == name] for events in ranks]
    if not all(begins):
        raise TraceError(f"not every Spark runs {name}, so their passes cannot be matched")
    passes = []
    for begin, end in zip(begins[0], begins[0][1:]):
        near = [min(range(len(own)), key=lambda i: abs(own[i] - begin)) for own in begins]
        if all(i + 1 < len(own) and abs(own[i] - begin) < (end - begin) / 4 for i, own in zip(near, begins)):
            passes.append((end - begin, [(own[i], own[i + 1]) for i, own in zip(near, begins)]))
    if not passes:
        raise TraceError("the Sparks' recordings share no whole pass; record for longer")
    _, windows = sorted(passes)[len(passes) // 2]
    return [[event for event in events if a <= event[0] < b] for events, (a, b) in zip(ranks, windows)]


def reading(ranks: list[list[tuple]], length_ns: int, rest_ns: int = 100_000_000) -> list[list[tuple]]:
    """What ran while a prompt was read. The client's clock is not the Sparks', so the first work
    after the engine's last rest of ``rest_ns`` begins it, and the time to the first word ends it."""
    begin = until = None
    for start, end, *_ in ranks[0]:
        if until is None or start - until > rest_ns:
            begin = start
        until = max(until or 0, end)
    out = [[event for event in events if begin - 1_000_000 <= event[0] < begin + length_ns] for events in ranks]
    if not all(out):
        raise TraceError("a Spark recorded nothing while the prompt was read")
    return out


def demangle(names: list[str]) -> dict[str, str]:
    """C++ names as their source has them, where ``c++filt`` is installed."""
    try:
        done = subprocess.run(["c++filt"], input="\n".join(names), capture_output=True, text=True, timeout=30)
        plain = done.stdout.split("\n") if done.returncode == 0 else names
    except (OSError, subprocess.TimeoutExpired):
        plain = names
    return dict(zip(names, plain))


def own(name: str) -> str:
    """A kernel's name with its namespaces, without its return type, template values or
    parameters: a type among those often names another part of the engine."""
    if name.startswith(("copy ", "fill")):
        return name
    depth, out = 0, []
    for char in name.replace("(anonymous namespace)::", ""):
        if char in "<(":
            if char == "(" and depth == 0:
                break
            depth += 1
        elif char in ">)":
            depth -= 1
        elif depth == 0:
            out.append(char)
    return ("".join(out).split() or [name])[-1]


def group(name: str, rules: list[list[str]]) -> str:
    """The first group whose expression is found in the kernel's own name; else ``other``."""
    return next((label for label, expression in rules if re.search(expression, name)), "copies" if name.startswith(("copy ", "fill")) else "other")


def phases(events: list[tuple], full: dict[str, str], rules: list[list[str]]) -> list[list]:
    """[label, start] of each part of the pass: it begins at the first kernel its expression finds
    after the part before it. Parts that never begin are left out."""
    out, after = [], 0
    for label, expression in rules:
        at = next((i for i in range(after, len(events)) if re.search(expression, full[events[i][5]])), None)
        if at is not None:
            out.append([label, round((events[at][0] - events[0][0]) / 100)])
            after = at + 1
    return out


def lanes(events: list[tuple]) -> list[int]:
    """The row each event is drawn on: the first one that is free."""
    free: list[int] = []
    rows = []
    for start, end, *_ in events:
        row = next((i for i, until in enumerate(free) if until <= start), len(free))
        if row == len(free):
            free.append(0)
        free[row] = end
        rows.append(row)
    return rows


def shares(events: list[tuple], groups: dict[str, str], end: int) -> dict[str, float]:
    """Microseconds of the pass by group, adding up to its length. Kernels overlap, so each counts
    for what it added after those before it had ended; ``idle`` is time with none running."""
    begin = until = events[0][0]
    out: dict[str, float] = collections.defaultdict(float)
    for start, stop, *_, name, _size in events:
        if start > until:
            out["idle"] += start - until
            until = start
        if stop > until:
            out[groups[name]] += stop - until
            until = stop
    out["idle"] += max(0, end - until)
    return {key: round(value / 1000, 1) for key, value in out.items()} | {"all": round((max(end, until) - begin) / 1000, 1)}


def together(events: list[tuple]) -> float:
    """Microseconds in which two or more kernels ran at once."""
    edges = sorted([(start, 1) for start, *_ in events] + [(end, -1) for _, end, *_ in events])
    running, since, total = 0, 0, 0
    for at, step in edges:
        if running >= 2:
            total += at - since
        running, since = running + step, at
    return round(total / 1000, 1)


def rules_digest(rules: dict) -> str:
    """Which list sorted the kernels: passes sorted by different lists cannot stand side by side."""
    return hashlib.sha256(json.dumps(rules, sort_keys=True).encode()).hexdigest()


def record(ranks: list[list[tuple]], rules: dict, what: str = "write", marks: list[str] | None = None) -> dict:
    """The pass as the page draws it: names once, times in tenths of a microsecond from its start.

    ``marks`` are IKET traces of the same build. They add ``layers``, and to each event of a kernel
    they describe a fifth number, its place in the layer. Everything else stays as it is without them."""
    names = sorted({event[5] for events in ranks for event in events})
    full = {name: own(plain) for name, plain in demangle(names).items()}
    groups = {name: group(full[name], rules.get("groups") or []) for name in names}
    begin = min(events[0][0] for events in ranks)
    number = {name: index for index, name in enumerate(names)}
    ran = {(full[event[5]], event[6]) for events in ranks for event in events}
    detail = inside.read(marks, lambda raw: {name: own(plain) for name, plain in demangle(raw).items()}, ran) if marks else {}
    place = {key: [index] for index, key in enumerate(detail)}
    out = []
    for events in ranks:
        finish = max(event[1] for event in events)
        out.append({"events": [[round((start - begin) / 100), max(1, round((end - start) / 100)), number[name], row, *place.get((full[name], size), ())]
                               for (start, end, _, _, _, name, size), row in zip(events, lanes(events))],
                    "rows": max(lanes(events)) + 1, "share_us": shares(events, groups, finish), "together_us": together(events)})
    layers = {"layers": [{"layer": inside.LAYER, "source": "IKET", "kernels": list(detail.values())}]} if detail else {}
    return {"names": [[full[name].split("::")[-1], groups[name]] for name in names], "sparks": out, **layers,
            "phases": phases(ranks[0], full, (rules.get("phases") or {}).get(what) or []),
            "length_us": round((max(event[1] for events in ranks for event in events) - begin) / 1000, 1)}


# --- the command -----------------------------------------------------------------------------

def _writing(args, model: str, extra: dict, log) -> tuple[list[str], dict, None]:
    """Record while ``--streams`` answers are being written."""
    records: list[dict] = [{} for _ in range(args.streams)]
    body = chat.body(model, WRITING, args.max_tokens, extra)
    flowing = threading.Semaphore(0)

    def one(index: int) -> None:
        records[index] = client.stream_chat(args.url, body | {"messages": [{"role": "user", "content": f"{WRITING} ({index + 1})"}]},
                                            on_first=lambda *_: flowing.release())
    threads = [threading.Thread(target=one, args=(index,), daemon=True) for index in range(args.streams)]
    for thread in threads:
        thread.start()
    for _ in threads:
        if not flowing.acquire(timeout=300):
            raise TraceError("the engine wrote nothing")
    time.sleep(1.0)
    raw = capture(args.nodes, args.folder, args.seconds)
    captured = time.monotonic()
    for thread in threads:
        thread.join()
    bad = next((r["error"] for r in records if r.get("error")), None)
    if bad:
        raise TraceError(f"a request failed: {bad}")
    if min(r["end"] for r in records) < captured:
        log("an answer ended before the recording did; use more --max-tokens if the pass looks quiet")
    # Did recording slow the engine down? Compare the time between chunks during it and otherwise.
    opened, closed = parse(raw[0])["window"]
    shift = time.time_ns() - time.monotonic_ns()
    gaps: dict[bool, list[float]] = {True: [], False: []}
    for r in records:
        times = [at for at, _ in r["events"]]
        for a, b in zip(times, times[1:]):
            gaps[opened <= a * 1e9 + shift and b * 1e9 + shift <= closed].append(b - a)
    about = {"streams": args.streams, "tokens_per_s": round(sum(
        (r["completion_tokens"] - 1) / (r["events"][-1][0] - r["first"]) for r in records), 1)}
    if all(len(values) >= 10 for values in gaps.values()):
        about |= {"gap_ms": {name: round(1000 * statistics.fmean(gaps[key]), 2) for name, key in (("recording", True), ("otherwise", False))}}
    return raw, about, None


def _reading(args, model: str, extra: dict, log) -> tuple[list[str], dict, tuple[int, int]]:
    """Record while a new prompt of ``--tokens`` is read, up to its first word."""
    sizer = chat.Sizer(args.url, model, extra)
    text, _ = sizer.document(args.tokens, 4242, "Summarize the document above in one sentence.")
    body = chat.body(model, chat.prompt(text, "Summarize the document above in one sentence."), 8, extra)
    with concurrent.futures.ThreadPoolExecutor(1) as pool:
        recording = pool.submit(capture, args.nodes, args.folder, args.seconds)
        time.sleep(args.lead)
        sent = time.time_ns()
        reply = client.stream_chat(args.url, body)
        first = sent + round((reply["first"] - reply["sent"]) * 1e9) if reply["first"] else None
        raw = recording.result()
    if reply["error"] or not first:
        raise TraceError(f"the request failed: {reply['error']}")
    return raw, {"tokens": args.tokens, "prompt_tokens": reply["prompt_tokens"]}, (sent, first)


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("url", help="base URL, e.g. http://127.0.0.1:8000")
    parser.add_argument("--nodes", required=True, type=lambda text: text.split(","), help="the Sparks by their SSH names, first the one that answers")
    parser.add_argument("--folder", required=True, help="SONAR_TRACE_DIR as each Spark sees it")
    parser.add_argument("--address", help="the first Spark's address for comparing clocks (default: the one SSH used)")
    parser.add_argument("--what", choices=("write", "read"), default="write")
    parser.add_argument("--streams", type=int, default=1, help="write: answers being written at once")
    parser.add_argument("--max-tokens", type=int, default=1500, help="write: long enough to last through the recording")
    parser.add_argument("--tokens", type=int, default=8192, help="read: the prompt's size")
    parser.add_argument("--seconds", type=float, default=2.0, help="how long to record (read: --lead and the time to the first word)")
    parser.add_argument("--lead", type=float, default=3.0, help="read: seconds to let every Spark start recording first")
    parser.add_argument("--kernels", help="JSON file that sorts each engine's kernels into groups (see site/traces/kernels.json)")
    parser.add_argument("--engine", help="the name to look up in --kernels, and to keep with the pass")
    parser.add_argument("--engine-version")
    parser.add_argument("--unreleased", action="store_true", help="the build is not a release")
    parser.add_argument("--shape", help="the setup, for example tp4-ring")
    parser.add_argument("--note", help="what a reader has to know, for example cabling that differs from the setup's")
    parser.add_argument("--raw", help="also keep the whole recording here (gzipped JSON)")
    parser.add_argument("--from-raw", help="cut a pass from a recording kept with --raw; asks the server nothing")
    parser.add_argument("--inside", action="append", default=[], metavar="FILE",
                        help="add what goes on inside the kernels: a JSON trace that run-iket made of the same build, in a run of its own (repeat)")
    parser.add_argument("--extra-body", help="JSON merged into every request body")
    parser.add_argument("--model", help="model id (default: the server's first)")
    parser.add_argument("--label", help="name for tables")
    parser.add_argument("--output", required=True, help="write the pass here")
    parser.set_defaults(func=command)


def command(args: argparse.Namespace) -> int:
    from .__main__ import model_id, progress, started  # the command line imports this module
    try:
        rules = json.loads(Path(args.kernels).read_text(encoding="utf-8")).get(args.engine) or {} if args.kernels else {}
        if args.from_raw:
            kept = versions.upgrade(json.loads(gzip.open(args.from_raw, "rt").read()), RECORDING)
        else:
            extra = json.loads(args.extra_body) if args.extra_body else {}
            model = args.model or model_id(args.url)
            began = started()
            raw, about, window = (_writing if args.what == "write" else _reading)(args, model, extra, progress)
            kept = {"schema": RECORDING, "what": args.what, "about": about, "window": window, "raw": raw, "clocks": clocks(args.nodes, args.address), "started_utc": began,
                    "machines": machines.describe(args.nodes)}
            if args.raw:
                with gzip.open(args.raw, "wt") as file:
                    file.write(json.dumps(kept))
        ranks = []
        for text, clock in zip(kept["raw"], kept["clocks"]):
            events = parse(text)["events"]
            ranks.append([(start + clock["offset_ns"], end + clock["offset_ns"], *rest) for start, end, *rest in events])
        chosen = reading(ranks, kept["window"][1] - kept["window"][0]) if kept["window"] else cut(ranks)
        made = record(chosen, rules, kept["what"], args.inside)
    except (RuntimeError, versions.VersionError, inside.InsideError, chat.ChatError, OSError, subprocess.TimeoutExpired) as error:
        raise SystemExit(f"sonar trace: {error}") from error
    result = {**versions.stamp(SCHEMA), "kernels_sha256": rules_digest(rules), "engine": args.engine, "version": args.engine_version, "released": not args.unreleased, "shape": args.shape,
              "note": args.note, "what": kept["what"], **kept["about"], "started_utc": kept["started_utc"],
              "clock_error_us": round(max(clock["error_ns"] for clock in kept["clocks"]) / 1000, 1), **made}
    if kept.get("machines"):
        result["machines"] = kept["machines"]
    if "tokens_per_s" in result:
        result["step_tokens"] = round(result["tokens_per_s"] * made["length_us"] / 1e6 / result["streams"], 2)
    Path(args.output).write_text(json.dumps(result, separators=(",", ":")) + "\n", encoding="utf-8")
    print(json.dumps({"summary": "sonar trace", "what": result["what"], "length_ms": round(made["length_us"] / 1000, 2),
                      "events": [len(spark["events"]) for spark in made["sparks"]], "clock_error_us": result["clock_error_us"],
                      "share_us": made["sparks"][0]["share_us"], "output": args.output}), flush=True)
    return 0
