"""Decode stalls while a long cold prompt prefills.

Every other stream on the server waits while a long prompt prefills: each engine step
that carries one of its chunks is longer than a decode step, and the long-prefill budget
sets how much longer. ``streams`` requests decode (fixed length, fresh cache salts, the
default prompt set); after a warm-up, the prefill step's cold real-text document of
``size`` tokens is sent for one output token. A stream's gaps between output chunks are
its step times: those that ended before the document was sent are the decode baseline,
and those that overlap the document's prefill are the stall. The prefill starts after the
server has tokenized and admitted the document, and until then the streams decode at their
baseline: a stream's overlapping gaps before its first one longer than ``LONG_GAP_FACTOR``
baseline steps are the admission (``admission_s``, sent to that gap's start, the streams'
median), and the stall's gaps are those from it to the first token. The longest is the worst
wait any stream saw; their mean, p90 and p99 show how slowly decoding ran meanwhile, and the
long share is the fraction of them a prefill chunk held up. The median is not compared: with
the admission's gaps counted, about as many short gaps as chunk steps put it on either side
from one repeat to the next. Each repeat keeps every overlapping gap (stream, start after
the document was sent, length, whether it was the admission's) and, with vLLM, the engine
steps between the document's send and its first token, from the step-tokens histogram (vLLM
counts a prompt's tokens at its first token, so the histogram does not tell chunk steps from
decode steps; the count does: about one a stream's gap). The streams stop ``tail_s`` after
the document's first token, so each records the chunk that ends its wait. A repeat fails unless every stream
decoded across the whole prefill.

``probes`` sends short cold requests (``probe_tokens`` of real text, fresh cache salts)
that many seconds after the document: their time to first token is what a new
conversation waits while a long prompt prefills. Only probes sent before the document's
first token count. Leave them free slots: streams + 1 + the probes in flight must not
exceed the server's ``--max-num-seqs``, or the probes measure slot queueing instead.

``control`` first sends as many probes at the same offsets with no document, on the same
streams: what a short request costs, and what it does to the streams, when no long prompt
is being read. The decode baseline then ends where the control begins.

Without the vLLM adapter the document and the probes are plain chat, sized and checked as
the prefill step's are: a server that refuses the document, cuts it short or says it had it
cached fails the repeat, since its streams then ran alone. No request can be made to run to
its budget, so the streams are asked for a list too long to finish, the warm-up starts once
all of them are writing, and a repeat needs at least one stream that decoded across the
whole prefill; ``covering`` says how many did.
"""
import threading
import time
import uuid

from . import chat, client, prefill, prom, prompts, stats

SCHEMA = "sonar-stall/1"
# A gap this many times the baseline step's median is a step a prefill chunk held up.
LONG_GAP_FACTOR = 2.0
STEP_HISTOGRAM = "vllm:iteration_tokens_total"
# A reply that outlasts the measurement on a server that cannot be told to ignore its end.
ENDLESS = ("Write a numbered list of 2,000 facts about {topic}, one full sentence each. Start at 1 and write "
           "out every item in order. Do not summarize, skip ahead or stop early.")
START_TIMEOUT_S = 120.0


def split_gaps(events: list, sent: float, first: float) -> tuple[list[float], list[float]]:
    """A stream's gaps between consecutive output chunks: those ending by ``sent`` (the
    baseline) and those overlapping the prefill, from ``sent`` to ``first``."""
    before: list[float] = []
    during = [length for _, length in overlapping(events, sent, first, before)]
    return before, during


def overlapping(events: list, sent: float, first: float, before: list | None = None) -> list[tuple[float, float]]:
    """The (start, length) of a stream's gaps that overlap the prefill; the gaps ending by
    ``sent`` go to ``before``."""
    gaps = []
    for (start, _), (end, _) in zip(events, events[1:]):
        if end <= sent:
            if before is not None:
                before.append(end - start)
        elif start < first:
            gaps.append((start, end - start))
    return gaps


def admission(gaps: list[tuple[float, float]], baseline: float | None) -> int:
    """How many of a stream's overlapping gaps came before the prefill's first chunk step:
    those before the first longer than ``LONG_GAP_FACTOR`` baseline steps (none if no gap is)."""
    if not baseline:
        return 0
    for index, (_, length) in enumerate(gaps):
        if length > LONG_GAP_FACTOR * baseline:
            return index
    return 0


def engine_window(start: str | None, end: str | None) -> dict | None:
    """The engine steps between two /metrics scrapes, and their step-tokens histogram."""
    if start is None or end is None:
        return None
    before = prom.by_label(start, STEP_HISTOGRAM + "_bucket", "le")
    after = prom.by_label(end, STEP_HISTOGRAM + "_bucket", "le")
    buckets = {bound: after[bound] - before.get(bound, 0.0) for bound in sorted(after, key=float)}
    if not buckets:
        return None
    return {"steps": buckets[max(buckets, key=float)],
            "buckets": [[bound, count] for bound, count in buckets.items()]}


def engine_note(sample: dict) -> str:
    """The engine's steps during the prefill against each stream's gaps, for the log."""
    engine = sample.get("engine")
    if not engine or not sample["covering"]:
        return ""
    return (f", engine steps {engine['steps']:.0f}, "
            f"overlapping gaps a stream {len(sample['gaps']) / sample['covering']:.1f}")


def long_share(during: list[float], baseline: float | None) -> float | None:
    """The fraction of the overlapping gaps longer than ``LONG_GAP_FACTOR`` baseline steps."""
    if not during or not baseline:
        return None
    return sum(gap > LONG_GAP_FACTOR * baseline for gap in during) / len(during)


def stream_body(model: str, text: str, max_tokens: int, vllm: bool, extra_body: dict) -> dict:
    if not vllm:
        return chat.body(model, chat.prompt("", text), max_tokens, extra_body)
    return {"model": model, "messages": [{"role": "user", "content": text}], "max_tokens": max_tokens,
            "temperature": 0, "cache_salt": uuid.uuid4().hex, "ignore_eos": True, "min_tokens": max_tokens,
            **extra_body}


class Probes:
    """Short cold requests sent at fixed offsets from ``begin``, each on its own thread."""

    def __init__(self, requests: prefill.Requests, offsets: tuple, tokens: int, max_tokens: int, seed: int, sleep):
        self.requests, self.offsets, self.sleep = requests, offsets, sleep
        self.built = [requests.build(tokens, seed + i, max_tokens) for i in range(len(offsets))]
        self.records: list[dict | None] = [None] * len(offsets)
        self.threads: list[threading.Thread] = []

    def _send(self, i: int) -> None:
        self.sleep(self.offsets[i])
        self.records[i] = self.requests.send(self.built[i])

    def begin(self) -> None:
        self.threads = [threading.Thread(target=self._send, args=(i,), daemon=True) for i in range(len(self.offsets))]
        for thread in self.threads:
            thread.start()

    def finish(self) -> None:
        for thread in self.threads:
            thread.join()

    def rows(self, until: float | None) -> list[dict]:
        """Each probe's time to first token, and whether it was sent before ``until``."""
        rows = []
        for offset, record in zip(self.offsets, self.records):
            record = record or {}
            sent, first = record.get("sent"), record.get("first")
            rows.append({"offset_s": offset, "ttft_s": first - sent if sent is not None and first is not None else None,
                         "during": until is not None and sent is not None and sent < until,
                         "error": record.get("error")})
        return rows


def _failed(rows: list[dict]) -> bool:
    return any(row["error"] or row["ttft_s"] is None for row in rows)


def _ttfts(rows: list[dict]) -> list[float]:
    return [row["ttft_s"] for row in rows if row["during"] and row["ttft_s"] is not None]


def measure(base_url: str, model: str, size: int, seed: int, texts: list[str], *, max_tokens: int,
            warmup_s: float, tail_s: float, vllm: bool, extra_body: dict, probes: tuple = (),
            probe_tokens: int = 500, probe_max_tokens: int = 64, control: bool = False,
            requests: prefill.Requests | None = None, sleep=time.sleep) -> dict:
    """One prefill of ``size`` tokens under ``len(texts)`` decoding streams, with short
    probes sent ``probes`` seconds after it (and, with ``control``, the same probes before it)."""
    requests = requests or prefill.Requests(base_url, model, vllm=vllm, extra_body=extra_body)
    try:
        document = requests.build(size, seed)
        asked = Probes(requests, probes, probe_tokens, probe_max_tokens, seed * 100 + 1, sleep)
        quiet = Probes(requests, probes if control else (), probe_tokens, probe_max_tokens, seed * 100 + 51, sleep)
    except chat.ChatError as error:
        return _refused(size, len(texts), f"sizing the prompts: {error}")
    stream_bodies = [stream_body(model, text, max_tokens, vllm, extra_body) for text in texts]
    stop = threading.Event()
    writing = threading.Semaphore(0)
    records: list[dict | None] = [None] * len(texts)

    def decode(i: int) -> None:
        records[i] = client.stream_chat(base_url, stream_bodies[i], continuous_usage=vllm, stop=stop,
                                        on_first=writing.release)

    threads = [threading.Thread(target=decode, args=(i,), daemon=True) for i in range(len(texts))]
    for thread in threads:
        thread.start()
    if not vllm:
        deadline = time.monotonic() + START_TIMEOUT_S
        for _ in texts:  # a server that cannot run them all at once would keep us here
            if not writing.acquire(timeout=max(0.0, deadline - time.monotonic())):
                break
    sleep(warmup_s)
    quiet_from = time.monotonic()
    quiet.begin()
    quiet.finish()
    quiet_to = time.monotonic()
    if control:
        sleep(tail_s)  # a pause the control caused ends before the document can add to it
    asked.begin()
    scraped = prom.fetch(base_url) if vllm else None
    record = requests.send(document, timeout=max(900.0, size / 500))
    engine = engine_window(scraped, prom.fetch(base_url) if scraped is not None else None)
    sleep(tail_s)
    stop.set()
    for thread in threads:
        thread.join()
    asked.finish()
    sent, first = record["sent"], record["first"]
    before, control_gaps, by_stream, covering = [], [], {}, 0
    for index, stream in enumerate(records):
        events = (stream or {}).get("events") or []
        if first is None or not events or events[0][0] >= sent or events[-1][0] < first:
            continue
        covering += 1
        if control:
            # A gap still open when the document was sent counts only up to then.
            control_gaps += [min(length, sent - start) for start, length in overlapping(events, quiet_from, quiet_to, before)]
        by_stream[index] = overlapping(events, sent, first, None if control else before)
    before_s = stats.percentiles(before)
    during, gaps, admitted = [], [], []
    for index, stream_gaps in by_stream.items():
        waited = admission(stream_gaps, before_s.get("p50"))
        if stream_gaps:
            admitted.append(stream_gaps[waited][0] - sent if waited else 0.0)
        for k, (start, length) in enumerate(stream_gaps):
            gaps.append([index, round(start - sent, 4), round(length, 4), k < waited])
            if k >= waited:
                during.append(length)
    tokens = record["prompt_tokens"] or document["counted"]
    ttft = first - sent if first is not None else None
    error = record["error"]
    if error is None and covering < (len(texts) if vllm else 1):
        error = f"{len(texts) - covering} of {len(texts)} streams did not decode across the prefill"
    probe_rows, quiet_rows = asked.rows(first), quiet.rows(quiet_to)
    if error is None and (_failed(probe_rows) or _failed(quiet_rows)):
        error = "a probe failed"
    probe_ttfts, quiet_ttfts = _ttfts(probe_rows), _ttfts(quiet_rows)
    sample = {"size": size, "prompt_tokens": tokens, "cached_tokens": record.get("cached_tokens"), "ttft_s": ttft,
              "tps": tokens / ttft if tokens and ttft else None, "streams": len(texts), "covering": covering,
              "before_s": before_s, "during_s": stats.percentiles(during),
              "long_share": long_share(during, before_s.get("p50")), "gaps": gaps, "engine": engine,
              "admission_s": stats.percentiles(admitted).get("p50"),
              "stall_s": max(during) if during else None, "probes": probe_rows,
              "probe_ttft_s": stats.percentiles(probe_ttfts),
              "probe_ttft_max_s": max(probe_ttfts) if probe_ttfts else None, "error": error}
    if control:
        sample |= {"control_s": stats.percentiles(control_gaps),
                   "control_stall_s": max(control_gaps) if control_gaps else None, "control_probes": quiet_rows,
                   "control_probe_ttft_s": stats.percentiles(quiet_ttfts),
                   "control_probe_ttft_max_s": max(quiet_ttfts) if quiet_ttfts else None}
    return sample


def _refused(size: int, streams: int, error: str) -> dict:
    """A repeat that never started."""
    nothing = {"n": 0}
    return {"size": size, "prompt_tokens": None, "cached_tokens": None, "ttft_s": None, "tps": None,
            "streams": streams, "covering": 0, "before_s": nothing, "during_s": nothing, "long_share": None,
            "gaps": [], "engine": None, "admission_s": None, "stall_s": None, "probes": [],
            "probe_ttft_s": nothing, "probe_ttft_max_s": None, "error": error}


def run(base_url: str, model: str, sizes: list[int], *, streams: int = 8, max_tokens: int = 16384,
        warmup_s: float = 20.0, tail_s: float = 2.0, repeats: int = 3, vllm: bool = True,
        extra_body: dict | None = None, probes: tuple = (), probe_tokens: int = 500,
        probe_max_tokens: int = 64, control: bool = False, log=lambda message: None,
        sleep=time.sleep) -> list[dict]:
    if control and not probes:
        raise ValueError("a control repeats the probes without the document, so it needs probes")
    pool = [p["text"] for p in prompts.default_prompts()]
    if not vllm:
        pool = [ENDLESS.format(topic=topic) for topic in prompts.TOPICS]
    requests = prefill.Requests(base_url, model, vllm=vllm, extra_body=extra_body)
    samples = []
    for repeat in range(repeats):
        for index, size in enumerate(sizes):
            turn = repeat * len(sizes) + index
            texts = [pool[(turn * streams + i) % len(pool)] for i in range(streams)]
            sample = measure(base_url, model, size, 1000 * repeat + index, texts, max_tokens=max_tokens,
                             warmup_s=warmup_s, tail_s=tail_s, vllm=vllm, extra_body=extra_body or {},
                             probes=tuple(probes), probe_tokens=probe_tokens,
                             probe_max_tokens=probe_max_tokens, control=control, requests=requests,
                             sleep=sleep)
            sample["repeat"] = repeat
            samples.append(sample)
            log(f"sonar: stall {size} repeat {repeat + 1}/{repeats}: "
                + (f"worst {sample['stall_s']:.2f} s, decode mean {sample['during_s']['mean']:.3f} s, "
                   f"p90 {sample['during_s']['p90']:.3f} s, p99 {sample['during_s']['p99']:.3f} s, "
                   f"long {100 * (sample['long_share'] or 0):.0f}%, "
                   f"admission {sample['admission_s'] or 0:.2f} s "
                   f"(baseline {sample['before_s'].get('p50', float('nan')):.3f} s)"
                   + engine_note(sample)
                   + (f", probe TTFT p50 {sample['probe_ttft_s']['p50']:.2f} s" if sample["probe_ttft_s"]["n"] else "")
                   + (f" ({sample['control_probe_ttft_s']['p50']:.2f} s without the document)" if control else "")
                   + (f", {sample['covering']} of {streams} streams decoded throughout"
                      if sample["covering"] < streams else "")
                   if sample["error"] is None else f"failed ({sample['error']})"))
    return samples


def summarize(samples: list[dict]) -> list[dict]:
    rows = []
    for size in dict.fromkeys(s["size"] for s in samples):
        ok = [s for s in samples if s["size"] == size and s["error"] is None]
        series = {"stall_s": [s["stall_s"] for s in ok],
                  "during_mean_s": [s["during_s"]["mean"] for s in ok],
                  "admission_s": [s["admission_s"] for s in ok if s.get("admission_s") is not None],
                  "during_p90_s": [s["during_s"]["p90"] for s in ok],
                  "during_p99_s": [s["during_s"]["p99"] for s in ok],
                  "long_share": [s["long_share"] for s in ok if s.get("long_share") is not None],
                  "before_p50_s": [s["before_s"]["p50"] for s in ok if s["before_s"]["n"]],
                  "tps": [s["tps"] for s in ok],
                  "probe_ttft_p50_s": [s["probe_ttft_s"]["p50"] for s in ok if s.get("probe_ttft_s", {}).get("n")],
                  "probe_ttft_max_s": [s["probe_ttft_max_s"] for s in ok if s.get("probe_ttft_max_s") is not None]}
        if any("control_s" in s for s in ok):
            series |= {"control_stall_s": [s["control_stall_s"] for s in ok if s.get("control_stall_s") is not None],
                       "control_probe_ttft_p50_s": [s["control_probe_ttft_s"]["p50"] for s in ok
                                                    if s.get("control_probe_ttft_s", {}).get("n")]}
        rows.append({"size": size, "prompt_tokens": ok[0]["prompt_tokens"] if ok else None,
                     "covering": min((s["covering"] for s in ok), default=0),
                     **{name: stats.describe(values) for name, values in series.items()},
                     "samples": {name: [round(v, 5) for v in values] for name, values in series.items()},
                     "failed": sum(1 for s in samples if s["size"] == size and s["error"] is not None)})
    return rows


METRICS = (("stall_s", "worst decode wait during {size:,} prefill (s)", False),
           ("during_p99_s", "decode step p99 during {size:,} prefill (s)", False),
           ("during_mean_s", "decode step mean during {size:,} prefill (s)", False),
           ("admission_s", "decode before {size:,} prefill's first chunk (s)", False),
           ("during_p90_s", "decode step p90 during {size:,} prefill (s)", False),
           ("long_share", "share of decode steps a chunk held during {size:,} prefill", False),
           ("tps", "prefill {size:,} tok/s under decode", True),
           ("probe_ttft_p50_s", "short request TTFT p50 during {size:,} prefill (s)", False),
           ("probe_ttft_max_s", "short request TTFT max during {size:,} prefill (s)", False))


def compare(base: list[dict], candidate: list[dict], *, tolerance_pct: float = 3.0) -> dict:
    """Size by size, each metric's change with its Welch interval over repeats."""
    by_size = {row["size"]: row for row in base}
    rows, warnings = [], []
    for row in candidate:
        other = by_size.get(row["size"])
        if other is None:
            warnings.append(f"stall {row['size']}: not in the base run")
            continue
        if other["prompt_tokens"] != row["prompt_tokens"]:
            warnings.append(f"stall {row['size']}: {other['prompt_tokens']} vs {row['prompt_tokens']} prompt tokens")
        for key, label, higher_is_better in METRICS:
            if key not in other["samples"] or key not in row["samples"]:
                continue
            test = stats.welch(other["samples"][key], row["samples"][key])
            if test is None:
                continue
            rows.append({"metric": label.format(size=row["size"]), "base": other[key]["mean"],
                         "candidate": row[key]["mean"], "change_pct": test["change_pct"],
                         "ci95_pct": test["ci95_pct"],
                         "verdict": stats.verdict(test["change_pct"], test["ci95_pct"], higher_is_better,
                                                  tolerance_pct)})
    return {"warnings": warnings, "rows": rows}
