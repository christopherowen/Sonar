"""One conversation that grows to the engine's limit: reading speed, facts, and coming back.

Reading a long prompt is the slowest thing an engine does, so this test reads one text once and
learns as much as it can from it. The prompt is real source text with notes planted in it. It
grows step by step to each of ``sizes``, and every step asks for five facts from the start to
the end of the text so far. That gives, at every length:

- the time to the first token and the new text read per second. An engine that kept the earlier
  part reads only the new one; one that did not reads everything again, and is that much slower
  for the person waiting;
- how many facts it found, each of which needs two notes from different places;
- how fast it wrote the answer with that much text behind it.

It ends at the longest prompt the engine takes. With ``time_limit``, the seconds all of it may
take, a step that would not end in time at the speed just measured is not sent, and the result
says how long it would have taken. Then a short unrelated question goes in between, and the
conversation comes back with a new question: at the length of ``again`` tokens, which most engines
reach, and at its longest. Last, the ``again`` prompt is sent once more word for word, to see
whether its answer is the same now that the engine has read it before.
"""

import argparse
import hashlib
import json
import random
import threading
import time

from . import chat, client, engine, prompts, recall, report

SCHEMA = "sonar-climb/1"
CRATES = 16      # planted at each step, with two notes each
SHORTER = 0.93   # a prompt the server finds too long is cut to this share and tried again
TRIES = 3        # so often; then the length is beyond the engine's limit
SPARE_S = 60     # seconds kept for the last answer and for coming back
END_S = 15  # and this long before the limit whatever is still going is given up, so that the rest is kept
TOLERANCE = 0.3  # a prompt further than this from the length it was built for was cut short


def planted(seed: int, steps: int) -> tuple[list[list[str]], list[dict]]:
    """The notes of each step in order, and every crate. One note of a crate is in the step it
    belongs to and the other in that step or an earlier one, in either order."""
    rng, count = random.Random(seed), steps * CRATES
    numbers, bays = rng.sample(range(100, 1000), count), rng.sample(range(100, 1000), count)
    people = rng.sample([f"{first} {last}" for first in recall.FIRST for last in recall.LAST], count)
    lines: list[list[str]] = [[] for _ in range(steps)]
    crates = []
    for i, (number, bay, person) in enumerate(zip(numbers, bays, people)):
        crate, step = f"{recall.CREATURES[i % len(recall.CREATURES)]}-{number}", i // CRATES
        notes = [f"# Stock note: crate {crate} is stored in bay {bay}.", f"# Safety note: bay {bay} is inspected by {person}."]
        crates.append({"crate": crate, "bay": bay, "name": person, "notes": tuple(notes)})
        rng.shuffle(notes)
        lines[step].append(notes[0])
        lines[rng.randint(0, step)].append(notes[1])
    for step in lines:
        rng.shuffle(step)
    return lines, crates


def asked(text: str, crates: list[dict], but: list[dict] = []) -> list[dict]:
    """The crates to ask about: of those with both notes in ``text``, the ones whose own note is
    nearest to each of ``recall.PLACES``. ``but`` holds questions already asked."""
    found = [{**{key: crate[key] for key in ("crate", "bay", "name")}, "crate_at": text.index(crate["notes"][0]) / len(text),
              "bay_at": text.index(crate["notes"][1]) / len(text)} for crate in crates
             if all(note in text for note in crate["notes"]) and crate["crate"] not in [row["crate"] for row in but]]
    rows = []
    for place in recall.PLACES:
        rows.append(min((row for row in found if row not in rows), key=lambda row: abs(row["crate_at"] - place)))
    return rows


def run(base_url: str, model: str, sizes: list[int], *, again: int = 65536, time_limit: float | None = None, max_tokens: int = 256,
        seed: int = 1, extra_body: dict | None = None, longest: int | None = None, log=lambda message: None) -> dict:
    sizes, opened = sorted(sizes), time.monotonic()
    lines, crates = planted(seed, len(sizes))  # the same for every engine, whatever its limit
    # An engine whose limit lies between two lengths is taken to the limit itself, and no further.
    for step, size in enumerate(sizes):
        if chat.beyond(size, longest) and longest > 1.1 * (sizes[step - 1] if step else 0):
            sizes.insert(step, longest)
            break
    opening, text, rows, sent = chat.fresh(), "", [], {}
    ratio, before, speed = prompts.SOURCE_CHARS_PER_TOKEN, 0, None  # characters a token, the last prompt's tokens, tokens a second

    def ask(body: dict, patience: float) -> dict:
        """The answer; ``late`` when it was given up because the time for all of this was over."""
        left = max(1.0, time_limit - END_S - (time.monotonic() - opened)) if time_limit else patience
        over = threading.Event()  # for a server that keeps the line alive; the timeout is for one that stays silent
        timer = threading.Timer(left, over.set)
        timer.daemon = True
        timer.start()
        record = client.stream_chat(base_url, body, timeout=min(patience, left), stop=over, keep_text=True)
        timer.cancel()
        record["late"] = left <= patience and bool(record.get("stopped") or "timed out" in (record["error"] or ""))
        record["output_sha256"] = hashlib.sha256((record["reasoning"] + "\0" + record["content"]).encode()).hexdigest()
        return record

    for step, size in enumerate(sizes):
        row = {"size": size, "prompt_tokens": None, "ttft_s": None, "answers": [], "refused": None, "too_long_s": None, "error": None}
        rows.append(row)
        if chat.beyond(size, longest):
            row["refused"] = chat.beyond(size, longest)
            log(f"sonar: climb {size}: {row['refused']}")
            break
        wanted = round(size * (1 - chat.MARGIN))
        if speed and time_limit and time.monotonic() - opened + (wanted - before) / speed > time_limit - SPARE_S:
            row["too_long_s"] = round((wanted - before) / speed)
            log(f"sonar: climb {size}: not sent, it would take about {row['too_long_s'] / 60:.0f} minutes")
            break
        more = recall.plant(prompts.source_text(round(wanted - before - recall.NOTE_TOKENS * len(lines[step])), seed * 1000 + step, chars_per_token=ratio),
                            lines[step])
        for _ in range(TRIES):
            whole = f"{text}\n{more}" if text else more
            questions = asked(whole, crates)
            body = chat.body(model, chat.prompt(whole, recall.question(questions), opening), max_tokens, extra_body)
            record = ask(body, max(900.0, 3 * (wanted - before) / speed if speed else size / 50))
            if not chat.refused(record["error"]):
                break
            more = more[:max(0, round(len(more) - (1 - SHORTER) * len(whole)))]
        if record["late"]:
            row["too_long_s"] = round((wanted - before) / speed if speed else time_limit)
            log(f"sonar: climb {size}: given up, there is no time left")
            break
        wrong = chat.problem(record, round(len(whole) / ratio), 0, cold=False, tolerance=TOLERANCE)
        if wrong is None and (record.get("cached_tokens") or 0) > before + 64:
            wrong = f"the server reused {record['cached_tokens']} tokens, but had been sent only {before} of this prompt"
        if wrong:
            row["refused" if chat.refused(wrong) else "error"] = wrong
            log(f"sonar: climb {size}: {'refused' if row['refused'] else 'failed'} ({wrong})")
            break
        text, ttft, wrote = whole, record["first"] - record["sent"], record["end"] - record["first"]
        tokens = record["prompt_tokens"]
        speed = (tokens - before) / ttft
        row |= {"prompt_tokens": tokens, "new_tokens": tokens - before, "cached_tokens": record.get("cached_tokens"), "ttft_s": ttft,
                "read_tps": speed, "completion_tokens": record["completion_tokens"],
                "write_tps": (record["completion_tokens"] - 1) / wrote if (record["completion_tokens"] or 0) > 1 and wrote > 0 else None,
                "answers": recall.grade(record["content"], questions), "output_sha256": record["output_sha256"]}
        before, ratio, sent[size] = tokens, len(text) / tokens, (text, questions, body)
        log(f"sonar: climb {size}: {tokens} tokens, {speed:.0f} new ones a second, {sum(a['right'] for a in row['answers'])} of {len(row['answers'])} right")

    returns = []
    read = [row for row in rows if row["prompt_tokens"]]
    if read:
        client.stream_chat(base_url, chat.body(model, f"{chat.fresh()}\nName three rivers.", 32, extra_body), timeout=900.0)
        for size in dict.fromkeys(size for size in (again, read[-1]["size"]) if size in sent):
            earlier, questions, _ = sent[size]
            others = asked(earlier, crates, questions)
            record = ask(chat.body(model, chat.prompt(earlier, recall.question(others), opening), max_tokens, extra_body), 1800.0)
            if record["late"]:
                returns.append({"size": size, "ttft_s": None, "error": None, "too_long": True})
                log(f"sonar: climb: back to {size}: given up, there is no time left")
                break
            row = {"size": size, "prompt_tokens": record["prompt_tokens"], "cached_tokens": record.get("cached_tokens"), "error": record["error"],
                   # The time to read all of it, one step after another.
                   "first_time_s": sum(row["ttft_s"] for row in read if row["size"] <= size),
                   "ttft_s": None if record["error"] or record["first"] is None else record["first"] - record["sent"],
                   "answers": [] if record["error"] else recall.grade(record["content"], others)}
            returns.append(row)
            log(f"sonar: climb: back to {size}: " + (f"failed ({row['error']})" if row["error"] else f"first token in {row['ttft_s']:.2f} s, {sum(a['right'] for a in row['answers'])} of {len(row['answers'])} right"))
    repeated = None
    if again in sent and not any(row["error"] or row.get("too_long") for row in returns) and not (record := ask(sent[again][2], 1800.0))["late"]:
        first = next(row for row in read if row["size"] == again)
        repeated = {"size": again, "error": record["error"], "output_sha256": record["output_sha256"],
                    "outcome": "failed" if record["error"] else "same" if record["output_sha256"] == first["output_sha256"] else "answer changed"}
        log(f"sonar: climb: the {again} prompt word for word: {repeated['outcome']}")
    return {"steps": rows, "returns": returns, "repeated": repeated}


def summarize(raw: dict) -> dict:
    read = [row for row in raw["steps"] if row["prompt_tokens"]]
    failed = [row for row in [*raw["steps"], *raw["returns"], *filter(None, [raw["repeated"]])] if row["error"]]
    return {"longest": read[-1]["prompt_tokens"] if read else None, "asked": len(recall.PLACES),
            "read_tps": {str(row["size"]): round(row["read_tps"], 1) for row in read},
            "right": {str(row["size"]): sum(answer["right"] for answer in row["answers"]) for row in read},
            "refused": [row["size"] for row in raw["steps"] if row["refused"]],
            "too_long": {str(row["size"]): row["too_long_s"] for row in raw["steps"] if row["too_long_s"]},
            "coming_back_s": {str(row["size"]): row["ttft_s"] for row in raw["returns"]},
            "repeated": raw["repeated"] and raw["repeated"]["outcome"],
            "failed": len(failed), "first_error": failed[0]["error"] if failed else None}


def compare(base: dict, candidate: dict, *, tolerance_pct: float = 3.0) -> dict:
    a, b = base["summary"], candidate["summary"]
    rows = [(f"{size} tokens, answers right", a["right"].get(size), b["right"].get(size)) for size in dict.fromkeys([*a["right"], *b["right"]])]
    steps = [{row["size"]: row for row in result["steps"] if row["prompt_tokens"]} for result in (base, candidate)]
    return {"warnings": report.changed_workload(base, candidate), "rows": report.sampled_rows(
        [(f"new tokens a second at {size}", [steps[0][size]["read_tps"]], [steps[1][size]["read_tps"]], True) for size in steps[0] if size in steps[1]],
        tolerance_pct), "note": report.changed_outcomes(rows, "the same number of right answers at every length")}


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("url", help="base URL, e.g. http://127.0.0.1:8000")
    parser.add_argument("--sizes", default="16384,65536,262144,524288,1048576", help="the lengths to grow to, in tokens, comma-separated")
    parser.add_argument("--again", type=int, default=65536, help="the length to come back to, beside the longest")
    parser.add_argument("--time-limit", type=float, metavar="SECONDS",
                        help="for all of it: a prompt that would not be read in time, at the speed just measured, is not sent")
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--longest", type=int, metavar="TOKENS",
                        help="the longest prompt the engine takes, when it doesn't say so itself; a longer one is never sent")
    parser.add_argument("--seed", type=int, default=1, help="picks the text, the notes and the questions")
    parser.add_argument("--extra-body", help="JSON merged into every request body")
    parser.add_argument("--model", help="model id (default: the server's first)")
    parser.add_argument("--label", help="name for tables")
    parser.add_argument("--output", help="write the result JSON here")
    parser.set_defaults(func=command)


def command(args: argparse.Namespace) -> int:
    from .__main__ import finish, model_id, progress, started  # the command line imports this module
    began, clock = started(), time.monotonic()
    extra = json.loads(args.extra_body) if args.extra_body else {}
    workload = {"sizes": [int(size) for size in args.sizes.split(",")], "again": args.again,
                "max_tokens": args.max_tokens, "seed": args.seed}
    model = args.model or model_id(args.url)
    raw = run(args.url, model, **workload, time_limit=args.time_limit, extra_body=extra,
              longest=args.longest or engine.max_model_len(args.url), log=progress)
    summary = summarize(raw)
    finish(args, SCHEMA, began, model, workload | {"extra_body": extra},
           {"summary": summary, "time_limit_s": args.time_limit, **raw, "seconds": round(time.monotonic() - clock, 1)}, summary)
    return 1 if summary["failed"] or not summary["longest"] else 0
