"""How well a model, as an engine computes it, predicts a fixed text: the prompt score.

The engine is given a text and asked for the log-probability of each of its tokens. Their mean,
sign reversed, is the score (nats a token; lower is better). Engines computing one model exactly
agree to within rounding, whatever their speed, so a difference is a difference in arithmetic or
weights. It takes no judgement of answers and no sampling.

Servers offer this in two ways on ``/v1/completions``: ``echo`` with ``logprobs`` (OpenAI's own)
and ``prompt_logprobs`` (vLLM's). Both are tried. One that has neither is ``supported`` false:
that is a finding, not a failed run. ``behaviour`` compares builds in more depth, on vLLM.
"""

import argparse
import hashlib
import math
import random
import time

from . import chat, prompts, report

SCHEMA = "sonar-score/1"
# Whether a server puts a start token before the text changes the first few predictions only.
SKIP = 24
PASSAGES = {
    "story": """The ferry left at six, before the bakery opened, so nobody on board had eaten. Marta kept the engine log on her knee and
wrote down the temperature every ten minutes, though the gauge had not moved since spring. Behind her two schoolboys argued about whether
a gull could outfly a kite. When the fog came down she stopped writing. You learn to listen in fog: the bell on the north rock, the
slower bell on the harbour wall, and between them a long quiet that is only water. She counted to forty, turned the wheel a hand's
width to the left, and waited for the second bell to answer. It did, a little to the right of where she wanted it, and she smiled.""",
    "instructions": """To repot a fig, wait until the leaves have dropped. Tip the plant out and look at the roots: if they circle the
pot, cut the outer two centimetres away with a clean knife. Mix three parts compost with one part coarse grit. Put a handful in the
bottom of a pot no more than five centimetres wider than the old one, set the plant at the height it stood before, and fill the
sides, pressing gently so that no large gaps remain. Water once, thoroughly, and then not again until the surface feels dry. Keep it out
of direct sun for two weeks. New leaves should appear within a month; if none do, check that the pot drains.""",
    "reasoning": """A tank holds 240 litres. One pipe fills it in 8 minutes, so it delivers 240 / 8 = 30 litres a minute. A second pipe
empties it in 12 minutes, so it removes 240 / 12 = 20 litres a minute. With both open the tank gains 30 - 20 = 10 litres a minute, and an
empty tank is full after 240 / 10 = 24 minutes. If the second pipe is opened only after the tank is half full, the first half takes
120 / 30 = 4 minutes and the second half takes 120 / 10 = 12 minutes, which makes 16 minutes in all, 8 fewer than before.""",
    "table": """station,date,low,high,rain_mm\nalder,2031-03-01,-2,7,0.0\nalder,2031-03-02,-1,9,1.2\nalder,2031-03-03,1,8,6.4
birch,2031-03-01,0,10,0.0\nbirch,2031-03-02,2,11,0.8\nbirch,2031-03-03,3,9,5.1\ncedar,2031-03-01,-5,3,0.0\ncedar,2031-03-02,-4,4,2.6
cedar,2031-03-03,-2,4,9.7\nmean,2031-03-01,-2.3,6.7,0.0\nmean,2031-03-02,-1.0,8.0,1.5\nmean,2031-03-03,0.7,7.0,7.1""",
}


def texts(tokens: int) -> dict[str, str]:
    """Four short passages written for this test, and a long one: lines of source code in random
    order, because a model knows the files themselves by heart and hardly any arithmetic would
    change its mind about them."""
    lines = [line for line in prompts.source_text(tokens, 77).split("\n") if line.strip()]
    random.Random(77).shuffle(lines)
    return PASSAGES | {"code": "\n".join(lines)}


def _finite(values: list, tokens: int | None) -> list[float]:
    scored = [value for value in values[SKIP:] if value is not None]
    if len(scored) < 16 or not all(isinstance(v, (int, float)) and math.isfinite(v) and v <= 0.001 for v in scored):
        raise chat.ChatError(f"the server's log-probabilities cannot be used ({len(scored)} after the first {SKIP})")
    if tokens and len(values) < 0.95 * tokens:
        raise chat.ChatError(f"the server scored {len(values)} of {tokens} tokens")
    return scored


def _echo(base_url: str, model: str, text: str, timeout: float) -> list[float]:
    answer = chat.post(base_url, {"model": model, "prompt": text, "max_tokens": 1, "temperature": 0, "echo": True, "logprobs": 1},
                       path="/v1/completions", timeout=timeout)
    usage = answer.get("usage") or {}
    values = list(((answer["choices"][0].get("logprobs") or {}).get("token_logprobs")) or [])
    tokens = usage.get("prompt_tokens")
    # The one token written after the text is not part of it.
    return _finite(values[:tokens] if tokens else values[:-1], tokens)


def _prompt_logprobs(base_url: str, model: str, text: str, timeout: float) -> list[float]:
    answer = chat.post(base_url, {"model": model, "prompt": text, "max_tokens": 1, "temperature": 0, "prompt_logprobs": 0},
                       path="/v1/completions", timeout=timeout)
    rows = answer["choices"][0].get("prompt_logprobs") or []
    # With no alternatives asked for, each position holds the text's own token and nothing else.
    return _finite([next(iter(row.values()))["logprob"] if row else None for row in rows],
                   (answer.get("usage") or {}).get("prompt_tokens"))


WAYS = (("echo", _echo), ("prompt_logprobs", _prompt_logprobs))


def run(base_url: str, model: str, *, tokens: int = 16384, timeout: float = 900.0, log=lambda message: None) -> dict:
    """``way`` (None when the server offers none), ``why`` each other way failed, and the ``parts``."""
    way, why = None, {}
    probe = PASSAGES["story"]
    for name, ask in WAYS:
        try:
            ask(base_url, model, probe, timeout)
        except (chat.ChatError, KeyError, IndexError, TypeError, AttributeError) as error:
            why[name] = str(error)[:300]
            log(f"sonar: score: {name} is not offered ({why[name]})")
        else:
            way = (name, ask)
            break
    parts = {}
    for name, text in texts(tokens).items() if way else ():
        row = {"sha256": hashlib.sha256(text.encode()).hexdigest(), "tokens": 0, "nll": None, "error": None}
        try:
            scored = way[1](base_url, model, text, timeout)
            row |= {"tokens": len(scored), "nll": -math.fsum(scored) / len(scored)}
        except (chat.ChatError, KeyError, IndexError, TypeError, AttributeError) as error:
            row["error"] = str(error)[:300]
        parts[name] = row
        log(f"sonar: score {name}: " + (f"failed ({row['error']})" if row["error"] else f"{row['nll']:.4f} over {row['tokens']} tokens"))
    return {"way": way and way[0], "why": why, "parts": parts}


def summarize(raw: dict) -> dict:
    ok = [part for part in raw["parts"].values() if part["nll"] is not None]
    tokens = sum(part["tokens"] for part in ok)
    failed = sum(bool(part["error"]) for part in raw["parts"].values())
    return {"supported": raw["way"] is not None, "failed": failed, "tokens": tokens,
            "nll": math.fsum(part["nll"] * part["tokens"] for part in ok) / tokens if tokens and not failed else None}


def compare(base: dict, candidate: dict, *, tolerance_pct: float = 3.0) -> dict:
    a, b = base["parts"], candidate["parts"]
    warnings = report.changed_workload(base, candidate) + [
        f"{name}: the two runs scored different text" for name in a if name in b and a[name]["sha256"] != b[name]["sha256"]]
    rows = [{"metric": f"{name}, nats a token", "base": a[name]["nll"], "candidate": b[name]["nll"],
             "change_pct": 100 * (b[name]["nll"] / a[name]["nll"] - 1), "ci95_pct": None,
             "verdict": "same" if abs(b[name]["nll"] - a[name]["nll"]) < 5e-7 else "changed (exact comparison)"}
            for name in a if name in b and a[name]["nll"] and b[name]["nll"] is not None]
    return {"warnings": warnings, "rows": rows}


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("url", help="base URL, e.g. http://127.0.0.1:8000")
    parser.add_argument("--tokens", type=int, default=16384, help="about how much source code to score after the short passages")
    parser.add_argument("--model", help="model id (default: the server's first)")
    parser.add_argument("--label", help="name for tables")
    parser.add_argument("--output", help="write the result JSON here")
    parser.set_defaults(func=command)


def command(args: argparse.Namespace) -> int:
    from .__main__ import finish, model_id, progress, started  # the command line imports this module
    began, clock = started(), time.monotonic()
    model = args.model or model_id(args.url)
    raw = run(args.url, model, tokens=args.tokens, log=progress)
    summary = summarize(raw)
    finish(args, SCHEMA, began, model, {"tokens": args.tokens, "skip": SKIP},
           {"summary": summary, **raw, "seconds": round(time.monotonic() - clock, 1)}, summary)
    return 1 if summary["failed"] else 0
