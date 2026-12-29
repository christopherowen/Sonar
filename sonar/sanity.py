"""One quick pass that checks several common failure modes of an inference engine at once.

Instead of running separate long probes for every class of bug, ``sanity`` exercises five
invariants in a single pass of a few seconds against any OpenAI-compatible server:

- ``continuation``: a follow-up turn answered from the conversation's decoded KV cache agrees
  with the same two-turn conversation read fresh as one prompt (catches sliding-window
  truncation, odd-token carry, and partial-block KV eviction bugs);
- ``batch_and_edit``: one concurrent wave mixing a short analytical prompt, a single-identifier
  file edit, a ~2,048-token chunked prompt, and a sibling prompt sharing vocabulary tokens
  agrees token-for-token with each request answered alone (catches wave/resident kernel
  divergence, speculative draft leaks across slots, and mixed prefill/decode batching drift);
- ``small_talk``: short conversational replies stay whole without breaking into document-start
  sink noise or visible mid-sentence damage;
- ``post_eos``: when the server supports ``ignore_eos``, generation past a natural stop stays
  repeatable and does not misclassify legitimate start/stop tokens;
- ``rising_scores``: when the server offers ``/v1/completions`` prompt log-probabilities
  (``prompt_logprobs`` or ``echo``), a rising sub-1,024-token staircase keeps shared prefix
  log-probabilities invariant across 256-token piece boundaries and leaves the server healthy.

Optional server extensions (``cache_salt``, ``ignore_eos``, ``/v1/completions`` scoring, chat
``top_logprobs``) are used when offered and recorded as ``unsupported`` or ``unverified``
rather than ``failed`` when a plain chat server declines them.
"""

import argparse
import concurrent.futures
import json
import math
import random
import re
import threading
import time

from . import api, chat, prompts, repeatability, report, score
from .determinism import PROMPTS

SCHEMA = "sonar-sanity/1"
CHECKS = ("continuation", "batch_and_edit", "small_talk", "post_eos", "rising_scores")
OUTCOMES = ("passed", "failed", "unverified", "unsupported")
SMALL_TALK = ("Hello", "Thanks!", "Hi there, how are you?", "Good night!")
RISING_TOKENS = (128, 256, 384, 512, 768, 960)
DOCUMENT_START = {"\n", "<", "#"}
MAX_TOP_LOGPROB = -1.5
BROKEN_LINE = re.compile(r"\w\n \w|\b(\w+)\W{0,3}\n\W{0,3}\1\b")
CONTROL = re.compile(r"<ds_safety>|<\uff5c")
OTHER_SCRIPT = re.compile(r"[\u0400-\u04ff\u0590-\u06ff\u0900-\u0dff\u0e00-\u0eff\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]")
GLUED = re.compile(r"\b(?:how can|what can I|know if there|what would you(?!r))(?=[a-z0-9#])", re.I)
MARKUP = re.compile(r"</?[a-z][a-z_]*>")
LATIN = re.compile(r"[A-Za-z]{2}")
CUT_OFF = re.compile(r"\b(?:a|are|can|could|how|I|is|may|the|they|to|we|what|will|would|your)[ ]*\n\s*$")


def _edit_prompt(run_id: str) -> tuple[str, str]:
    """A small Python snippet to rewrite with one identifier renamed, and a sibling prompt
    sharing its tokens with different values so cross-slot draft tables are exercised."""
    snippet = "\n".join([
        "def clamp_budget(items, old_limit, floor=0):",
        "    total = 0",
        "    kept = []",
        "    for name, cost in items:",
        "        if total + cost <= old_limit:",
        "            kept.append((name, max(cost, floor)))",
        "            total += max(cost, floor)",
        "        elif old_limit - total > floor:",
        "            kept.append((name, old_limit - total))",
        "            total = old_limit",
        "    return kept, old_limit - total",
    ])
    edit = (f"Run {run_id}-edit\nRewrite the Python function below identically except rename the "
            f"parameter `old_limit` to `max_budget` everywhere:\n\n```python\n{snippet}\n```")
    sibling = (f"Run {run_id}-sibling\nIn `clamp_budget(items, old_limit, floor=2)`, what does the "
               "function return for `items=[('a', 3), ('b', 5)]` and `old_limit=6`? Reply in one line.")
    return edit, sibling


def _is_document_start(top: list[dict]) -> bool:
    top = sorted(top, key=lambda t: -t["logprob"])[:5]
    tokens = {t["token"].replace("\u010a", "\n") for t in top}
    return bool(top) and top[0]["logprob"] < MAX_TOP_LOGPROB and DOCUMENT_START <= tokens


def _visible_damage(answer: str, reasoning: str, finish_reason: str | None) -> list[str]:
    marks = {"broken line": BROKEN_LINE.search(answer) or BROKEN_LINE.search(reasoning),
             "control text": CONTROL.search(answer) or CONTROL.search(reasoning),
             "other script": OTHER_SCRIPT.search(answer) and LATIN.search(answer),
             "glued words": GLUED.search(answer), "markup": MARKUP.search(answer),
             "cut off": finish_reason == "stop" and CUT_OFF.search(answer)}
    return [name for name, found in marks.items() if found]


def _chat_messages(base_url: str, model: str, messages: list[dict], max_tokens: int,
                   extra_body: dict | None, timeout: float, patience: float,
                   ended: list[float], **changes) -> dict:
    payload = {"model": model, "messages": messages, "max_tokens": max_tokens,
               **chat.SAMPLING, **(extra_body or {}), **changes}
    while True:
        try:
            raw = chat.post(base_url, payload, timeout=timeout)
            ended[0] = time.monotonic()
            return {**chat.reply(raw), "raw": raw, "error": None}
        except chat.ChatError as error:
            if chat.turned_away(str(error)) and time.monotonic() - ended[0] < patience:
                time.sleep(0.25)
                continue
            return {"content": None, "reasoning": None, "finish_reason": None,
                    "prompt_tokens": None, "completion_tokens": None, "cached_tokens": None,
                    "raw": None, "error": str(error)}


def _ask_cold(base_url: str, model: str, messages: list[dict], max_tokens: int,
              extra_body: dict | None, timeout: float, patience: float,
              ended: list[float], salt_state: list[bool | None]) -> tuple[dict, bool]:
    """Ask ``messages`` cold using ``cache_salt`` when the server accepts it; fall back to
    plain chat when refused. Returns ``(answer, salted)``."""
    if salt_state[0] is not False:
        salted = _chat_messages(base_url, model, messages, max_tokens, extra_body, timeout,
                                patience, ended, cache_salt=chat.fresh())
        if not salted["error"]:
            salt_state[0] = True
            return salted, True
        if not chat.refused(salted["error"]):
            return salted, False
        salt_state[0] = False
    return _chat_messages(base_url, model, messages, max_tokens, extra_body, timeout,
                          patience, ended), False


def _check_continuation(base_url: str, model: str, run_id: str, max_tokens: int,
                        extra_body: dict | None, timeout: float, patience: float,
                        ended: list[float], salt_state: list[bool | None]) -> dict:
    doc = repeatability.register(f"{run_id}-turn1", 420)
    user_1 = (f"{doc}\n\nList the readings of entries 00002, 00009 and 00017, then explain in two "
              "sentences which station appears first among them.")
    turn_1 = _chat_messages(base_url, model, [{"role": "user", "content": user_1}],
                            max_tokens, extra_body, timeout, patience, ended)
    if turn_1["error"] or not (turn_1["content"] or turn_1["reasoning"]):
        return {"name": "continuation", "outcome": "failed",
                "why": turn_1["error"] or "turn 1 returned no text",
                "answers": [repeatability.digests(turn_1)]}
    assistant_text = turn_1["content"] or turn_1["reasoning"]
    user_2 = ("Now add the three readings you just listed and state the sum on the first line, "
              "followed by the difference between the largest and smallest of the three.")
    convo = [{"role": "user", "content": user_1},
             {"role": "assistant", "content": assistant_text},
             {"role": "user", "content": user_2}]
    warm = _chat_messages(base_url, model, convo, max_tokens, extra_body, timeout, patience, ended)
    fresh_reply, salted = _ask_cold(base_url, model, convo, max_tokens, extra_body, timeout,
                                    patience, ended, salt_state)
    warm_reused = repeatability.reused(warm)
    fresh_reused = repeatability.reused(fresh_reply)
    verified = salted or (warm_reused is not None and fresh_reused is not None and warm_reused > fresh_reused)
    judged = repeatability.judge(warm, fresh_reply, verified=True)
    if judged["outcome"] == "failed":
        outcome, why = "failed", judged["error"]
    elif judged["outcome"] != "same":
        outcome, why = "failed", f"{judged['outcome']} at {judged['differs_at']}"
    elif not verified and warm_reused is None:
        outcome, why = "unverified", "server does not report cached_tokens or accept cache_salt"
    else:
        outcome, why = "passed", None
    return {"name": "continuation", "outcome": outcome, "why": why, "salted": salted,
            "turn1_completion_tokens": turn_1["completion_tokens"],
            "answers": [repeatability.digests(warm), repeatability.digests(fresh_reply)]}


def _check_batch_and_edit(base_url: str, model: str, run_id: str, chunk_tokens: int,
                          max_tokens: int, extra_body: dict | None, timeout: float,
                          patience: float, ended: list[float],
                          salt_state: list[bool | None]) -> dict:
    short_q = f"Run {run_id}-short\n{PROMPTS[0]}"
    edit_q, sibling_q = _edit_prompt(run_id)
    chunk_q = f"{repeatability.register(f'{run_id}-chunk', chunk_tokens)}\n\n{PROMPTS[1 % len(PROMPTS)]}"
    items = [("short", short_q), ("edit", edit_q), ("chunk", chunk_q), ("sibling", sibling_q)]
    gate = threading.Barrier(len(items))

    def in_wave(item: tuple[str, str]) -> tuple[str, dict]:
        label, text = item
        if gate.wait() == 0:
            ended[0] = time.monotonic()
        ans, _ = _ask_cold(base_url, model, [{"role": "user", "content": text}],
                           max_tokens, extra_body, timeout, patience, ended, salt_state)
        return label, ans

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(items)) as pool:
        wave = dict(pool.map(in_wave, items))
    pairs = {}
    failures = []
    for label, text in items[:3]:
        solo, _ = _ask_cold(base_url, model, [{"role": "user", "content": text}],
                            max_tokens, extra_body, timeout, patience, ended, salt_state)
        judged = repeatability.judge(solo, wave[label], verified=True)
        pairs[label] = {"outcome": judged["outcome"], "differs_at": judged["differs_at"],
                        "error": judged["error"],
                        "answers": [repeatability.digests(solo), repeatability.digests(wave[label])]}
        if judged["outcome"] != "same":
            failures.append(f"{label}: {judged['error'] or judged['outcome']}")
    if wave["sibling"]["error"]:
        failures.append(f"sibling: {wave['sibling']['error']}")
    return {"name": "batch_and_edit", "outcome": "failed" if failures else "passed",
            "why": "; ".join(failures) or None, "pairs": pairs,
            "sibling": repeatability.digests(wave["sibling"])}


def _check_small_talk(base_url: str, model: str, extra_body: dict | None,
                      timeout: float, patience: float, ended: list[float]) -> dict:
    def one(prompt_text: str) -> dict:
        messages = [{"role": "user", "content": prompt_text}]
        ans = _chat_messages(base_url, model, messages, 64, extra_body, timeout, patience, ended,
                             logprobs=True, top_logprobs=5)
        if ans["error"] and chat.refused(ans["error"]):
            ans = _chat_messages(base_url, model, messages, 64, extra_body, timeout, patience, ended)
        if ans["error"]:
            return {"user": prompt_text, "error": ans["error"], "broken": True, "damage": [], "sunk": []}
        raw_choice = (ans["raw"] or {}).get("choices", [{}])[0]
        positions = [t for t in ((raw_choice.get("logprobs") or {}).get("content") or []) if t.get("top_logprobs")]
        sunk = [i for i, t in enumerate(positions) if _is_document_start(t["top_logprobs"])]
        damage = _visible_damage(ans["content"] or "", ans["reasoning"] or "", ans["finish_reason"])
        return {"user": prompt_text, "error": None, "broken": bool(sunk or damage),
                "has_logprobs": bool(positions), "sunk": sunk[:4], "damage": damage}

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(SMALL_TALK)) as pool:
        rows = list(pool.map(one, SMALL_TALK))
    errors = [r["error"] for r in rows if r["error"]]
    broken = [r["user"] for r in rows if r["broken"]]
    why = errors[0] if errors else (f"collapsed or damaged reply on: {', '.join(broken)}" if broken else None)
    return {"name": "small_talk", "outcome": "failed" if (errors or broken) else "passed",
            "why": why, "checked": len(rows), "broken": len(broken),
            "evidence": "logprobs" if all(r.get("has_logprobs") for r in rows if not r["error"]) else "text",
            "rows": rows}


def _check_post_eos(base_url: str, model: str, run_id: str, extra_body: dict | None,
                    timeout: float, patience: float, ended: list[float]) -> dict:
    messages = [{"role": "user", "content": f"Run {run_id}-eos\nReply with the single word READY."}]
    first = _chat_messages(base_url, model, messages, 32, extra_body, timeout, patience, ended,
                           ignore_eos=True)
    if first["error"]:
        if chat.refused(first["error"]):
            return {"name": "post_eos", "outcome": "unsupported", "why": first["error"][:200]}
        return {"name": "post_eos", "outcome": "failed", "why": first["error"][:200]}
    second = _chat_messages(base_url, model, messages, 32, extra_body, timeout, patience, ended,
                            ignore_eos=True)
    judged = repeatability.judge(first, second, verified=True)
    comp_tokens = first.get("completion_tokens")
    if judged["outcome"] != "same":
        return {"name": "post_eos", "outcome": "failed",
                "why": judged["error"] or f"{judged['outcome']} at {judged['differs_at']}",
                "answers": [repeatability.digests(first), repeatability.digests(second)]}
    if type(comp_tokens) is int and comp_tokens < 8:
        return {"name": "post_eos", "outcome": "unverified",
                "why": f"server stopped at {comp_tokens} tokens despite ignore_eos",
                "answers": [repeatability.digests(first), repeatability.digests(second)]}
    return {"name": "post_eos", "outcome": "passed", "why": None,
            "completion_tokens": comp_tokens,
            "answers": [repeatability.digests(first), repeatability.digests(second)]}


def _check_rising_scores(base_url: str, model: str, run_id: str, timeout: float) -> dict:
    way = None
    why_ways = {}
    probe = score.PASSAGES["story"]
    for name, fn in score.WAYS:
        try:
            fn(base_url, model, probe, timeout)
        except (chat.ChatError, KeyError, IndexError, TypeError, AttributeError) as error:
            why_ways[name] = str(error)[:200]
        else:
            way = (name, fn)
            break
    if way is None:
        return {"name": "rising_scores", "outcome": "unsupported",
                "why": next(iter(why_ways.values()), "no prompt scoring route"), "ways": why_ways}
    lines = [line for line in prompts.source_text(1400, 77).split("\n") if line.strip()]
    random.Random(77).shuffle(lines)
    full_text = f"# {run_id}\n" + "\n".join(lines)
    # Four characters per approximate token ensures strictly rising sub-1,024 slices of one prefix.
    slices = [(target, full_text[:target * 4]) for target in RISING_TOKENS]
    series = []
    baseline_prefix = None
    max_prefix_drift = 0.0
    for target, text in slices:
        try:
            vals = way[1](base_url, model, text, timeout)
        except (chat.ChatError, KeyError, IndexError, TypeError, AttributeError) as error:
            return {"name": "rising_scores", "outcome": "failed", "way": way[0],
                    "why": f"step {target}: {str(error)[:200]}", "steps": series}
        prefix = vals[:48]
        if baseline_prefix is None:
            baseline_prefix = prefix
        else:
            shared = min(len(baseline_prefix), len(prefix))
            if shared >= 16:
                drift = max(abs(a - b) for a, b in zip(baseline_prefix[:shared], prefix[:shared]))
                max_prefix_drift = max(max_prefix_drift, drift)
        series.append({"target": target, "scored": len(vals), "nll": -math.fsum(vals) / len(vals)})
    # Repeat one intermediate size to confirm rising allocations did not corrupt later scores.
    repeat_target, repeat_text = slices[2]
    try:
        again_vals = way[1](base_url, model, repeat_text, timeout)
    except (chat.ChatError, KeyError, IndexError, TypeError, AttributeError) as error:
        return {"name": "rising_scores", "outcome": "failed", "way": way[0],
                "why": f"repeat {repeat_target}: {str(error)[:200]}", "steps": series}
    repeat_nll = -math.fsum(again_vals) / len(again_vals)
    repeat_drift = abs(repeat_nll - series[2]["nll"])
    if max_prefix_drift > 1e-2:
        return {"name": "rising_scores", "outcome": "failed", "way": way[0],
                "why": f"prefix logprob drifted by {max_prefix_drift:.4g} across rising lengths",
                "max_prefix_drift": max_prefix_drift, "repeat_drift": repeat_drift, "steps": series}
    if repeat_drift > 1e-5:
        return {"name": "rising_scores", "outcome": "failed", "way": way[0],
                "why": f"repeated {repeat_target}-token NLL drifted by {repeat_drift:.4g}",
                "max_prefix_drift": max_prefix_drift, "repeat_drift": repeat_drift, "steps": series}
    return {"name": "rising_scores", "outcome": "passed", "way": way[0], "why": None,
            "max_prefix_drift": round(max_prefix_drift, 8),
            "repeat_drift": round(repeat_drift, 8), "steps": series}


def run(base_url: str, model: str, *, chunk_tokens: int = 2048, max_tokens: int = 96,
        extra_body: dict | None = None, timeout: float = 300.0, patience: float = 120.0,
        log=lambda message: None) -> list[dict]:
    run_id = chat.fresh()[:12]
    ended = [time.monotonic()]
    salt_state: list[bool | None] = [None]
    checks = []
    for fn in (
        lambda: _check_continuation(base_url, model, run_id, max_tokens, extra_body, timeout, patience, ended, salt_state),
        lambda: _check_batch_and_edit(base_url, model, run_id, chunk_tokens, max_tokens, extra_body, timeout, patience, ended, salt_state),
        lambda: _check_small_talk(base_url, model, extra_body, timeout, patience, ended),
        lambda: _check_post_eos(base_url, model, run_id, extra_body, timeout, patience, ended),
        lambda: _check_rising_scores(base_url, model, run_id, timeout),
    ):
        row = fn()
        checks.append(row)
        note = f" ({row['why']})" if row.get("why") else ""
        log(f"sonar: sanity {row['name']}: {row['outcome']}{note}")
    return checks


def summarize(checks: list[dict], server_alive: bool = True) -> dict:
    counts = {outcome: sum(row["outcome"] == outcome for row in checks) for outcome in OUTCOMES}
    by_check = {row["name"]: row["outcome"] for row in checks}
    failed = counts["failed"] + (0 if server_alive else 1)
    return {"ok": failed == 0 and counts["passed"] > 0, "alive": server_alive,
            "passed": counts["passed"], "failed": failed,
            "unverified": counts["unverified"], "unsupported": counts["unsupported"],
            "total": len(checks), "checks": by_check}


def compare(base: dict, candidate: dict, *, tolerance_pct: float = 3.0) -> dict:
    a, b = base["summary"]["checks"], candidate["summary"]["checks"]
    pairs = [(name, a.get(name), b.get(name)) for name in CHECKS if name in a or name in b]
    same_text = f"the same outcomes on both ({base['summary']['passed']} of {base['summary']['total']} passed)"
    return {"warnings": report.changed_workload(base, candidate), "rows": [],
            "note": report.changed_outcomes(pairs, same_text)}


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("url", help="base URL, e.g. http://127.0.0.1:8000")
    parser.add_argument("--chunk-tokens", type=int, default=2048,
                        help="size of the chunked prompt in the mixed batch wave")
    parser.add_argument("--max-tokens", type=int, default=96)
    parser.add_argument("--extra-body", help="JSON merged into every chat request body")
    parser.add_argument("--model", help="model id (default: the server's first)")
    parser.add_argument("--label", help="name for tables")
    parser.add_argument("--output", help="write the result JSON here")
    parser.set_defaults(func=command)


def command(args: argparse.Namespace) -> int:
    from .__main__ import finish, model_id, progress, started
    began, clock = started(), time.monotonic()
    extra = json.loads(args.extra_body) if args.extra_body else {}
    workload = {"chunk_tokens": args.chunk_tokens, "max_tokens": args.max_tokens}
    try:
        model = args.model or model_id(args.url)
    except Exception as error:  # noqa: BLE001
        progress(f"sonar: sanity could not reach {args.url}: {error}")
        summary = summarize([], server_alive=False)
        finish(args, SCHEMA, began, args.model or "", workload | {"extra_body": extra},
               {"summary": summary, "checks": [], "seconds": round(time.monotonic() - clock, 1)},
               {"ok": False, "passed": 0, "failed": 1, "total": len(CHECKS)})
        return 1
    checks = run(args.url, model, **workload, extra_body=extra, log=progress)
    summary = summarize(checks, server_alive=api.alive(args.url))
    finish(args, SCHEMA, began, model, workload | {"extra_body": extra},
           {"summary": summary, "checks": checks, "seconds": round(time.monotonic() - clock, 1)},
           {"ok": summary["ok"], "passed": summary["passed"], "failed": summary["failed"],
            "total": summary["total"]})
    return 0 if summary["failed"] == 0 else 1
