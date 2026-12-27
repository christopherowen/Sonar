"""Can an engine find facts anywhere in a long prompt, and put two of them together?

Notes are planted at even distances through real source text. Half say which bay a crate is
in, the other half who inspects a bay. A question names a crate and asks who inspects its bay,
so the answer needs two notes from different places, and every other note is a wrong answer of
the right shape. The crates asked about sit near the start, the end and three places between.

One request asks all five questions about a document, so an engine reads each length once
whether or not it keeps prompts. The seed fixes the text and the questions: engines with one
tokenizer get the same ones. A length the server refuses is recorded as its limit.
"""

import argparse
import json
import random
import time

from . import chat, client, engine, report

SCHEMA = "sonar-recall/1"
CREATURES = ("HERON", "OTTER", "LYNX", "PUFFIN", "BADGER", "GECKO", "MARTEN", "OSPREY")
FIRST = ("Odile", "Tomas", "Ingrid", "Rafael", "Yuki", "Amara", "Piotr", "Leila", "Bram", "Noor")
LAST = ("Marchetti", "Okafor", "Lindqvist", "Sorensen", "Takeda", "Vasquez", "Kowalski", "Haddad", "Fontaine", "Whitlock")
CRATES = 40                    # each has a note of its own, and one for its bay
PLACES = (0.03, 0.25, 0.5, 0.75, 0.97)  # where the notes on the crates asked about sit
NOTE_TOKENS = 22               # about, for one planted line


def notes(seed: int) -> tuple[list[str], list[dict]]:
    """The planted lines in order, and the questions: crate, bay, name, and both places (0-1)."""
    rng = random.Random(seed)
    numbers = rng.sample(range(100, 1000), CRATES)
    crates = [f"{CREATURES[i % len(CREATURES)]}-{number}" for i, number in enumerate(numbers)]
    bays = rng.sample(range(100, 1000), CRATES)
    people = rng.sample([f"{first} {last}" for first in FIRST for last in LAST], CRATES)
    slots: list[str | None] = [None] * (2 * CRATES)
    asked = [min(len(slots) - 1, int(place * len(slots))) for place in PLACES]
    free = [slot for slot in range(len(slots)) if slot not in asked]
    rng.shuffle(free)
    questions = []
    for i, (crate, bay, person) in enumerate(zip(crates, bays, people)):
        first = asked[i] if i < len(asked) else free.pop()
        second = free.pop()
        slots[first] = f"# Stock note: crate {crate} is stored in bay {bay}."
        slots[second] = f"# Safety note: bay {bay} is inspected by {person}."
        if i < len(asked):
            questions.append({"crate": crate, "bay": bay, "name": person, "crate_at": (first + 0.5) / len(slots),
                              "bay_at": (second + 0.5) / len(slots)})
    return slots, questions


def plant(text: str, lines: list[str]) -> str:
    """``text`` with ``lines`` put between its own lines at even distances."""
    own = text.split("\n")
    out, start = [], 0
    for index, line in enumerate(lines):
        end = round((index + 0.5) / len(lines) * len(own))
        out += [*own[start:end], line]
        start = end
    return "\n".join([*out, *own[start:]])


def question(questions: list[dict]) -> str:
    return ("Notes about crates and bays are scattered through the text above. For each crate listed here, find its bay, "
            "then find who inspects that bay. Answer with one line for each crate, written as CRATE: BAY, NAME, and nothing else.\n"
            + "\n".join(row["crate"] for row in questions))


def grade(answer: str, questions: list[dict]) -> list[dict]:
    """Each question with ``said`` (its line of the answer), whether that has the right bay (the
    first note was found) and whether it names the right person (both were)."""
    rows = []
    for row in questions:
        said = next((line for line in answer.split("\n") if row["crate"] in line.upper()), None)
        rows.append(row | {"said": said and said.strip()[:120], "bay_right": bool(said) and str(row["bay"]) in said, "right": bool(said) and row["name"].lower() in said.lower()})
    return rows


def run(base_url: str, model: str, sizes: list[int], *, max_tokens: int = 1024, seed: int = 1,
        extra_body: dict | None = None, longest: int | None = None, log=lambda message: None) -> list[dict]:
    sizer, rows = chat.Sizer(base_url, model, extra_body), []
    for index, size in enumerate(sizes):
        lines, questions = notes(seed * 1000 + index)
        asking = question(questions)
        row = {"size": size, "prompt_tokens": None, "ttft_s": None, "answers": [], "refused": chat.beyond(size, longest), "error": None}
        if row["refused"]:
            rows.append(row)
            log(f"sonar: recall {size}: {row['refused']}")
            continue
        try:
            text, spare = sizer.document(size - NOTE_TOKENS * len(lines), seed * 1000 + index, asking)
        except chat.ChatError as error:
            row["error"] = f"sizing the prompt: {error}"
        else:
            body = chat.body(model, chat.prompt(plant(text, lines), asking), max_tokens, extra_body)
            record = client.stream_chat(base_url, body, timeout=max(900.0, size / 500), keep_text=True)
            wrong = chat.problem(record, size, spare, tolerance=0.2)
            row |= {"prompt_tokens": record["prompt_tokens"], "completion_tokens": record["completion_tokens"]}
            if wrong is None:
                row |= {"ttft_s": record["first"] - record["sent"], "answers": grade(record["content"], questions)}
            else:
                row["refused" if chat.refused(wrong) else "error"] = wrong
        rows.append(row)
        log(f"sonar: recall {size}: " + (f"failed ({row['error']})" if row["error"] else f"refused ({row['refused']})"
            if row["refused"] else f"{sum(a['right'] for a in row['answers'])} of {len(row['answers'])} right"))
    return rows


def summarize(rows: list[dict]) -> dict:
    return {"right": {str(row["size"]): sum(a["right"] for a in row["answers"]) for row in rows if row["answers"]},
            "asked": len(PLACES), "refused": [row["size"] for row in rows if row["refused"]],
            "failed": sum(bool(row["error"]) for row in rows)}


def compare(base: dict, candidate: dict, *, tolerance_pct: float = 3.0) -> dict:
    a, b = base["summary"]["right"], candidate["summary"]["right"]
    return {"warnings": report.changed_workload(base, candidate), "rows": [], "note": report.changed_outcomes(
        [(f"{size} tokens, answers right", a.get(size), b.get(size)) for size in dict.fromkeys([*a, *b])],
        "the same number of right answers at every length")}


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("url", help="base URL, e.g. http://127.0.0.1:8000")
    parser.add_argument("--sizes", default="16384,65536,262144,524288,1000000", help="prompt sizes in tokens, comma-separated")
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=1, help="picks the text, the notes and the questions")
    parser.add_argument("--longest", type=int, metavar="TOKENS",
                        help="the longest prompt the engine takes, when it doesn't say so itself; a longer one is never sent")
    parser.add_argument("--extra-body", help="JSON merged into every request body")
    parser.add_argument("--model", help="model id (default: the server's first)")
    parser.add_argument("--label", help="name for tables")
    parser.add_argument("--output", help="write the result JSON here")
    parser.set_defaults(func=command)


def command(args: argparse.Namespace) -> int:
    from .__main__ import finish, model_id, progress, started  # the command line imports this module
    began, clock = started(), time.monotonic()
    extra = json.loads(args.extra_body) if args.extra_body else {}
    workload = {"sizes": [int(size) for size in args.sizes.split(",")], "max_tokens": args.max_tokens, "seed": args.seed}
    model = args.model or model_id(args.url)
    rows = run(args.url, model, **workload, extra_body=extra, longest=args.longest or engine.max_model_len(args.url), log=progress)
    summary = summarize(rows)
    finish(args, SCHEMA, began, model, workload | {"extra_body": extra},
           {"summary": summary, "lengths": rows, "seconds": round(time.monotonic() - clock, 1)}, summary)
    return 1 if summary["failed"] else 0
