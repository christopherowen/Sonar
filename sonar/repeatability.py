"""Does an engine give the same answer to the same question? For any chat server.

``determinism`` compares tokens and log-probabilities and needs vLLM's request extras to
control the cache. This test needs only chat completions. At temperature 0 each prompt is
answered alone, and that answer is compared with the one it gets:

- ``repeat``: alone again;
- ``batch``: while other requests run, short prompts beside long new ones;
- ``prefix``: when all of a long prompt was cached, and when only its first part was.

A pair of answers is ``same``; ``reasoning changed`` (the answer is the same, the reasoning
is not); ``answer changed``; ``unverified``, when the server's own count of reused tokens
does not show that the cache was used as the case needs, so the pair proves nothing; or
``failed``. A server that reports no such count can therefore not pass the cached cases, and
does not fail them either.
"""

import argparse
import concurrent.futures
import hashlib
import json
import random
import threading
import time

from . import chat, report
from .determinism import PROMPTS

SCHEMA = "sonar-repeatability/1"
OUTCOMES = ("same", "reasoning changed", "answer changed", "unverified", "failed")
KINDS = ("repeat", "batch", "prefix")


def register(tag: str, tokens: int) -> str:
    """A long new text of about ``tokens`` tokens (some fourteen a line)."""
    rng = random.Random(tag)
    return f"Register {tag}\n" + "\n".join(
        f"entry {i:05d}: reading={rng.randint(1000, 9999)} station=S{i % 13} state=ok"
        for i in range(max(32, tokens // 14)))


def judge(first: dict, second: dict, verified: bool = True) -> dict:
    """The outcome for two answers to one prompt, and where they part."""
    errors = [answer["error"] for answer in (first, second) if answer.get("error")]
    if errors or not (first["reasoning"] or first["content"]):
        return {"outcome": "failed", "differs_at": None, "error": errors[0] if errors else "no text came back"}
    differs_at = None
    for part in ("reasoning", "content"):
        a, b = first[part], second[part]
        if a != b and differs_at is None:
            at = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
            differs_at = {"part": "answer" if part == "content" else part, "character": at}
    outcome = ("unverified" if not verified else "same" if differs_at is None else
               "answer changed" if first["content"] != second["content"] else "reasoning changed")
    return {"outcome": outcome, "differs_at": differs_at, "error": None}


def digests(answer: dict) -> dict:
    """Reasoning and answer hashed apart, and the counts, without the text."""
    kept = {key: answer.get(key) for key in ("prompt_tokens", "completion_tokens", "cached_tokens", "error")}
    for part in ("reasoning", "content"):
        text = answer.get(part)
        kept[f"{part}_sha256"] = None if text is None else hashlib.sha256(text.encode()).hexdigest()
    return kept


def tally(cases: list[dict]) -> dict:
    return {outcome: sum(case["outcome"] == outcome for case in cases) for outcome in OUTCOMES}


def reused(answer: dict) -> int | None:
    count = answer.get("cached_tokens")
    return count if type(count) is int else None


def run(base_url: str, model: str, *, prompts: int = 4, long_prompts: int = 2, batch: int = 16,
        long_tokens: int = 6144, prefix_tokens: int = 12288, tail_tokens: int = 2048, max_tokens: int = 512,
        extra_body: dict | None = None, timeout: float = 900.0, patience: float = 120.0,
        log=lambda message: None) -> list[dict]:
    questions = PROMPTS[:prompts]
    run_id = chat.fresh()[:12]  # nothing here may have been cached by an earlier run

    def ask(text: str, limit: int = max_tokens) -> dict:
        try:
            return {**chat.ask(base_url, model, text, limit, extra_body, timeout), "error": None}
        except chat.ChatError as error:
            return {"content": None, "reasoning": None, "error": str(error)}

    def case(kind: str, name: str, first: dict, second: dict, verified: bool = True, **more) -> None:
        cases.append({"kind": kind, "case": name, **judge(first, second, verified), **more,
                      "answers": [digests(first), digests(second)]})
        log(f"sonar: repeatability {kind} {name}: {cases[-1]['outcome']}")

    cases: list[dict] = []
    alone = [ask(question) for question in questions]
    for index, question in enumerate(questions):
        case("repeat", f"prompt {index + 1}", alone[index], ask(question))

    longs = [f"{register(f'{run_id}-batch-{i}', long_tokens)}\n\n{questions[i % len(questions)]}"
             for i in range(long_prompts)]
    fillers = [f"{register(f'{run_id}-filler-{i}', 100 * (1 + i % 4))}\n\nSummarize this register."
               for i in range(max(0, batch - len(questions) - len(longs)))]
    together = [*questions, *longs, *fillers]
    gate = threading.Barrier(len(together))
    ended = [time.monotonic()]  # when a request of the batch was last answered

    def beside(text: str) -> dict:
        """The answer. A server that is full is asked again until nobody got one for ``patience`` seconds."""
        if gate.wait() == 0:
            ended[0] = time.monotonic()
        while chat.turned_away((answer := ask(text))["error"]) and time.monotonic() - ended[0] < patience:
            time.sleep(0.25)
        if not answer["error"]:
            ended[0] = time.monotonic()
        return answer

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(together)) as pool:
        busy = list(pool.map(beside, together))
    for index in range(len(questions)):
        case("batch", f"prompt {index + 1}", alone[index], busy[index])
    for index, text in enumerate(longs):
        # Read new beside the others, then again alone. It shows something about the batch
        # only if the first reading really was new; silence about the cache is not proof.
        first = busy[len(questions) + index]
        case("batch", f"long prompt {index + 1}", first, ask(text), verified=reused(first) in (None, 0),
             cold_reported=reused(first) is not None)

    for index in range(min(2, len(questions))):
        text = f"{register(f'{run_id}-whole-{index}', prefix_tokens)}\n\n{questions[index]}"
        cold, again = ask(text), ask(text)
        case("prefix", f"whole prompt {index + 1}", cold, again,
             verified=(reused(again) or 0) > (reused(cold) or 0))
        start = register(f"{run_id}-start-{index}", prefix_tokens)
        ask(f"{start}\n\nReply with the word OK.", 1)
        text = f"{start}\n{register(f'{run_id}-tail-{index}', tail_tokens)}\n\n{questions[index]}"
        part, whole = ask(text), ask(text)
        case("prefix", f"first part {index + 1}", part, whole,
             verified=0 < (reused(part) or 0) < (reused(whole) or 0))
    return cases


def summarize(cases: list[dict]) -> dict:
    """Outcome counts by kind. ``repeatable`` is False when any pair differed or failed, None
    when none did but some could not be judged, True when every pair was the same."""
    kinds = {kind: tally([case for case in cases if case["kind"] == kind]) for kind in KINDS}
    total = tally(cases)
    bad = total["reasoning changed"] + total["answer changed"] + total["failed"]
    return {"outcomes": kinds, "cases": len(cases), "same": total["same"], "failed": total["failed"],
            "repeatable": False if bad else None if total["unverified"] else True}


def compare(base: dict, candidate: dict, *, tolerance_pct: float = 3.0) -> dict:
    """The outcome counts that changed; a count of answers has no interval to judge."""
    a, b = (result["summary"]["outcomes"] for result in (base, candidate))
    changed = [f"{kind}, {outcome}: {a[kind][outcome]} -> {b[kind][outcome]}"
               for kind in KINDS for outcome in OUTCOMES if a[kind][outcome] != b[kind][outcome]]
    return {"warnings": report.changed_workload(base, candidate), "rows": [],
            "note": "; ".join(changed) or f"the same outcomes on both ({base['summary']['same']} of {base['summary']['cases']} same)"}


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("url", help="base URL, e.g. http://127.0.0.1:8000")
    parser.add_argument("--prompts", type=int, default=4, help="short prompts, up to 8")
    parser.add_argument("--long-prompts", type=int, default=2, help="long new prompts in the busy batch")
    parser.add_argument("--batch", type=int, default=16, help="requests in the busy batch")
    parser.add_argument("--long-tokens", type=int, default=6144)
    parser.add_argument("--prefix-tokens", type=int, default=12288, help="how much is cached in the prefix cases")
    parser.add_argument("--tail-tokens", type=int, default=2048, help="the new part after a cached first part")
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--extra-body", help="JSON merged into every request body")
    parser.add_argument("--model", help="model id (default: the server's first)")
    parser.add_argument("--label", help="name for tables")
    parser.add_argument("--output", help="write the result JSON here")
    parser.set_defaults(func=command)


def command(args: argparse.Namespace) -> int:
    from .__main__ import finish, model_id, progress, started  # the command line imports this module
    if not 1 <= args.prompts <= len(PROMPTS):
        raise SystemExit(f"--prompts takes 1 to {len(PROMPTS)}")
    began, clock = started(), time.monotonic()
    extra = json.loads(args.extra_body) if args.extra_body else {}
    workload = {key: getattr(args, key) for key in ("prompts", "long_prompts", "batch", "long_tokens", "prefix_tokens",
                                                    "tail_tokens", "max_tokens")}
    model = args.model or model_id(args.url)
    cases = run(args.url, model, **workload, extra_body=extra, log=progress)
    summary = summarize(cases)
    finish(args, SCHEMA, began, model, workload | {"extra_body": extra},
           {"summary": summary, "cases": cases, "seconds": round(time.monotonic() - clock, 1)},
           {"repeatable": summary["repeatable"], "same": summary["same"], "cases": summary["cases"],
            "failed": summary["failed"]})
    return 1 if summary["failed"] else 0
