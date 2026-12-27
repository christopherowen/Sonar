"""Many long conversations at once, each with several turns.

Every session opens with a document of its own and asks one question after another about it,
sending the whole conversation back each time as chat clients do. All sessions of a level start
together. The first turn shows how an engine reads many long prompts at once; the later ones
whether it still has them, or reads everything again while others wait.
"""

import argparse
import concurrent.futures
import json
import threading
import time

from . import chat, client, report, stats

SCHEMA = "sonar-sessions/1"
TURNS = ("Summarize what this code is for, in a few sentences.",
         "Which three functions in it would you test first, and why?",
         "Suggest one change that would make it easier to read, and show the changed lines.",
         "What could go wrong if two threads used it at the same time?")


def _session(base_url: str, model: str, document: str, turns: int, max_tokens: int, extra_body: dict | None,
             gate: threading.Barrier) -> dict:
    messages = [{"role": "user", "content": chat.prompt(document, TURNS[0])}]
    rows = []
    gate.wait()
    for turn in range(turns):
        if turn:
            messages.append({"role": "user", "content": TURNS[turn]})
        body = chat.body(model, "", max_tokens, extra_body, messages=messages)
        record = client.stream_chat(base_url, body, keep_text=True)
        error = record["error"] or (None if record["first"] is not None and record["completion_tokens"] else "no text came back")
        rows.append({"turn": turn + 1, "sent": record["sent"], "end": record["end"], "error": error,
                     "ttft_s": record["first"] - record["sent"] if not error else None,
                     "prompt_tokens": record["prompt_tokens"], "completion_tokens": record["completion_tokens"],
                     "cached_tokens": record.get("cached_tokens"),
                     "tps": (record["completion_tokens"] - 1) / (record["end"] - record["first"])
                     if not error and record["completion_tokens"] > 1 and record["end"] > record["first"] else None})
        if error:
            break
        messages.append({"role": "assistant", "content": record["content"]})
    return {"turns": rows}


def run(base_url: str, model: str, levels: list[int], *, tokens: int = 8192, turns: int = 3, max_tokens: int = 256,
        extra_body: dict | None = None, log=lambda message: None) -> list[dict]:
    """One row a level: its sessions' turns, and ``completion_tokens`` in all (None if uncounted)."""
    sizer = chat.Sizer(base_url, model, extra_body)
    sizer.document(tokens, 900000, TURNS[0])  # learns this tokenizer's characters per token
    rows = []
    for level in levels:
        documents = [sizer.rough(tokens, 900000 + 1000 * level + index) for index in range(level)]
        gate = threading.Barrier(level)
        with concurrent.futures.ThreadPoolExecutor(max_workers=level) as pool:
            sessions = list(pool.map(lambda text: _session(base_url, model, text, turns, max_tokens, extra_body, gate), documents))
        every = [turn for session in sessions for turn in session["turns"]]
        counts = [turn["completion_tokens"] for turn in every]
        rows.append({"level": level, "sessions": sessions, "seconds": max(t["end"] for t in every) - min(t["sent"] for t in every),
                     "completion_tokens": sum(counts) if all(type(n) is int for n in counts) else None})
        row = summarize(rows[-1:])[0]
        log(f"sonar: sessions {level} at once: " + (f"{row['failed']} failed ({row['first_error']})" if row["failed"] else
            f"{row['tps']:.0f} tok/s, first token {row['first_turn_s']['p50']:.1f} s, later turns {row['later_turns_s'].get('p50', 0):.1f} s"))
    return rows


def summarize(rows: list[dict]) -> list[dict]:
    out = []
    for row in rows:
        every = [turn for session in row["sessions"] for turn in session["turns"]]
        ok, failed = [t for t in every if not t["error"]], [t for t in every if t["error"]]
        later = [t for t in ok if t["turn"] > 1]
        reused = [t["cached_tokens"] / t["prompt_tokens"] for t in later if type(t["cached_tokens"]) is int and t["prompt_tokens"]]
        out.append({"level": row["level"], "failed": len(failed), "first_error": failed[0]["error"] if failed else None,
                    "turned_away": report.turned_away(every),
                    "tps": row["completion_tokens"] / row["seconds"] if row["completion_tokens"] and row["seconds"] else None,
                    "first_turn_s": stats.percentiles([t["ttft_s"] for t in ok if t["turn"] == 1], (50, 95)),
                    "later_turns_s": stats.percentiles([t["ttft_s"] for t in later], (50, 95)),
                    "reused_share": stats.percentiles(reused, (50,)), "fairness": report.fairness([t["tps"] for t in ok if t["tps"]])})
    return out


def compare(base: dict, candidate: dict, *, tolerance_pct: float = 3.0) -> dict:
    entries = []
    for a, b in zip(base["summary"], candidate["summary"]):
        name = f"{a['level']} sessions"
        entries += [(f"{name}, tok/s", [a["tps"]], [b["tps"]], True),
                    (f"{name}, first turn's first token p50 s", [a["first_turn_s"].get("p50")], [b["first_turn_s"].get("p50")], False),
                    (f"{name}, later turns' first token p50 s", [a["later_turns_s"].get("p50")], [b["later_turns_s"].get("p50")], False)]
    return {"warnings": report.changed_workload(base, candidate), "rows": report.sampled_rows(entries, tolerance_pct)}


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("url", help="base URL, e.g. http://127.0.0.1:8000")
    parser.add_argument("--levels", default="32,64", help="sessions at once, comma-separated")
    parser.add_argument("--tokens", type=int, default=8192, help="each session's document")
    parser.add_argument("--turns", type=int, default=3, choices=range(2, len(TURNS) + 1))
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--extra-body", help="JSON merged into every request body")
    parser.add_argument("--model", help="model id (default: the server's first)")
    parser.add_argument("--label", help="name for tables")
    parser.add_argument("--output", help="write the result JSON here")
    parser.set_defaults(func=command)


def command(args: argparse.Namespace) -> int:
    from .__main__ import finish, model_id, progress, started  # the command line imports this module
    began, clock = started(), time.monotonic()
    extra = json.loads(args.extra_body) if args.extra_body else {}
    workload = {"levels": [int(level) for level in args.levels.split(",")], "tokens": args.tokens, "turns": args.turns,
                "max_tokens": args.max_tokens}
    model = args.model or model_id(args.url)
    rows = run(args.url, model, **workload, extra_body=extra, log=progress)
    summary = summarize(rows)
    failed = sum(row["failed"] for row in summary)
    finish(args, SCHEMA, began, model, workload | {"extra_body": extra},
           {"summary": summary, "rounds": rows, "seconds": round(time.monotonic() - clock, 1)},
           {"tps": {row["level"]: row["tps"] for row in summary}, "failed": failed})
    return 1 if failed else 0
