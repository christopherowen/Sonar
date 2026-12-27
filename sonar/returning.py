"""Coming back to a long conversation after many others: does the engine still have it?

``conversations`` long prompts are read one time each, more text than the memory for cached
prompts usually holds (192 of 131,072 tokens is 25 million). Then the first ``again`` of them
come back, word for word. An engine that kept them, in memory or on disk, answers in a moment;
one that did not reads them from the start.

The first ``again`` are read one at a time, so their first times are clean; the rest go in
``concurrency`` at a time for one token each, only to fill the cache. Every conversation opens
with a new random line, so an earlier run cannot have left it behind. When the server stops
answering, the test stops too, and says at which conversation.
"""

import argparse
import concurrent.futures
import hashlib
import json
import time
import threading

from . import chat, client, report, stats

SCHEMA = "sonar-returning/1"
QUESTION = "Summarize the document above in three sentences."
# After this many failures in a row the server is taken to have stopped.
GIVE_UP = 3

# Some servers stream nothing for a reply's first token, so a one-token reply looks failed.
FILL_TOKENS = 8


def _read(base_url: str, body: dict, size: int, spare: int, *, cold: bool, tolerance: float) -> dict:
    record = client.stream_chat(base_url, body, timeout=max(900.0, size / 200), keep_text=True)
    error = chat.problem(record, size, spare, cold=cold, tolerance=tolerance)
    text = record["reasoning"] + "\0" + record["content"]
    return {"ttft_s": record["first"] - record["sent"] if record["first"] is not None and not error else None,
            "prompt_tokens": record["prompt_tokens"], "cached_tokens": record.get("cached_tokens"),
            "output_sha256": None if error else hashlib.sha256(text.encode()).hexdigest(), "error": error}


def run(base_url: str, model: str, *, conversations: int = 192, tokens: int = 131072, again: int = 8,
        concurrency: int = 4, max_tokens: int = 64, extra_body: dict | None = None,
        log=lambda message: None) -> dict:
    sizer = chat.Sizer(base_url, model, extra_body)
    kept: list[tuple[dict, int]] = []
    rows: list[dict] = []
    lock = threading.Lock()
    failures = 0  # in a row
    stopped = threading.Event()  # for good: an answer still on its way must not clear it

    def note(index: int, row: dict, done: str) -> dict:
        nonlocal failures
        with lock:
            failures = failures + 1 if row["error"] else 0
            if failures >= GIVE_UP:
                stopped.set()
        log(f"sonar: returning: conversation {index + 1}/{conversations} "
            + (f"failed ({row['error']})" if row["error"] else f"{done}, first token in {row['ttft_s']:.2f} s"))
        return {"conversation": index, **row}

    for index in range(min(again, conversations)):
        try:
            text, spare = sizer.document(tokens, 700000 + index, QUESTION)
        except chat.ChatError as error:
            return {"first": [*rows, note(index, {"error": f"sizing the prompt: {error}"}, "")], "returns": []}
        body = chat.body(model, chat.prompt(text, QUESTION), max_tokens, extra_body)
        rows.append(note(index, _read(base_url, body, tokens, spare, cold=True, tolerance=chat.SIZE_TOLERANCE), "read"))
        if rows[-1]["error"]:
            return {"first": rows, "returns": []}
        kept.append((body, spare))

    def fill(index: int) -> dict:
        if stopped.is_set():
            return {"conversation": index, "error": "not sent: the server had stopped answering"}
        text = chat.prompt(sizer.rough(tokens, 700000 + index), QUESTION)
        body = chat.body(model, text, FILL_TOKENS, extra_body)
        return note(index, _read(base_url, body, tokens, kept[0][1], cold=True, tolerance=0.3), "read")

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        rows += pool.map(fill, range(len(kept), conversations))
    returns = []
    for index, (body, spare) in enumerate(kept):
        if stopped.is_set():
            break
        row = note(index, _read(base_url, body, tokens, spare, cold=False, tolerance=chat.SIZE_TOLERANCE), "came back")
        reused = row["cached_tokens"] / row["prompt_tokens"] if type(row["cached_tokens"]) is int and not row["error"] else None
        same = row["output_sha256"] == rows[index]["output_sha256"]
        returns.append(row | {
            "first_time_s": rows[index]["ttft_s"], "reused_share": reused,
            # The same words after a full second reading show nothing about the cache.
            "outcome": ("failed" if row["error"] else "unverified" if (reused or 0) < 0.5 else
                        "same" if same else "answer changed")})
    return {"first": rows, "returns": returns}


def summarize(raw: dict, again: int) -> dict:
    ok = [row for row in raw["returns"] if not row["error"]]
    failed = [row for row in raw["first"] + raw["returns"] if row["error"]]
    outcomes = [row["outcome"] for row in raw["returns"]]
    return {"conversations_read": sum(not row["error"] for row in raw["first"]),
            "prompt_tokens": sum(row.get("prompt_tokens") or 0 for row in raw["first"]),
            "first_time_s": stats.percentiles([row["first_time_s"] for row in ok], (50,)),
            "coming_back_s": stats.percentiles([row["ttft_s"] for row in ok], (50,)),
            "reused_share": stats.percentiles([row["reused_share"] for row in ok], (50,)),
            "outcomes": {name: outcomes.count(name) for name in ("same", "answer changed", "unverified", "failed")},
            "complete": not failed and len(ok) == again, "failed": len(failed),
            "first_error": failed[0]["error"] if failed else None}


def compare(base: dict, candidate: dict, *, tolerance_pct: float = 3.0) -> dict:
    def column(result: dict, key: str) -> list:
        return [row[key] for row in result["returns"] if not row["error"]]
    return {"warnings": report.changed_workload(base, candidate), "rows": report.sampled_rows(
        [(label, column(base, key), column(candidate, key), higher) for label, key, higher in (
            ("first time, first token s", "first_time_s", False), ("coming back, first token s", "ttft_s", False),
            ("share of the prompt reused", "reused_share", True))], tolerance_pct)}


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("url", help="base URL, e.g. http://127.0.0.1:8000")
    parser.add_argument("--conversations", type=int, default=192, help="long prompts read before any comes back")
    parser.add_argument("--tokens", type=int, default=131072, help="each conversation's length")
    parser.add_argument("--again", type=int, default=8, help="how many of the first come back")
    parser.add_argument("--concurrency", type=int, default=4, help="requests at once while filling the cache")
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--extra-body", help="JSON merged into every request body")
    parser.add_argument("--model", help="model id (default: the server's first)")
    parser.add_argument("--label", help="name for tables")
    parser.add_argument("--output", help="write the result JSON here")
    parser.set_defaults(func=command)


def command(args: argparse.Namespace) -> int:
    from .__main__ import finish, model_id, progress, started  # the command line imports this module
    began, clock = started(), time.monotonic()
    extra = json.loads(args.extra_body) if args.extra_body else {}
    workload = {key: getattr(args, key) for key in ("conversations", "tokens", "again", "concurrency", "max_tokens")}
    model = args.model or model_id(args.url)
    raw = run(args.url, model, **workload, extra_body=extra, log=progress)
    summary = summarize(raw, min(args.again, args.conversations))
    finish(args, SCHEMA, began, model, workload | {"extra_body": extra, "question": QUESTION},
           {"summary": summary, **raw, "seconds": round(time.monotonic() - clock, 1)},
           {"first_time_s": summary["first_time_s"].get("p50"), "coming_back_s": summary["coming_back_s"].get("p50"),
            "reused_share": summary["reused_share"].get("p50"), "failed": summary["failed"]})
    return 0 if summary["complete"] else 1
