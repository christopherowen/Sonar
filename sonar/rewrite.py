"""Decode speed on new text, and on text the request already holds.

Some speculative drafters copy: when a reply repeats a passage of its own prompt or of
itself, they propose what followed it there. Coding agents repeat a lot, because they send
files back with small edits. Each round asks twice about one file: write an unrelated new
file (``new``), and send this one back with three small edits (``edited``). Both hold the
same file in context, so they differ only in how much of the reply repeats it. The repeated
text is inside each request: sending one prompt twice warms a prompt cache, not a drafter.

The rate is output tokens after the first over the time they took. ``repeated_share`` is how
much of the reply had been seen in runs of eight words or marks, and ``exact`` whether the
edited file came back as asked.
"""

import argparse
import json
import random
import re
import statistics
import time
from string import Template

from . import chat, client, report

SCHEMA = "sonar-rewrite/1"
KINDS = ("new", "edited")

SOURCE = Template('''"""Track $things from intake to $done."""
import csv
import datetime as dt
from collections import defaultdict
from dataclasses import dataclass, field

$LIMIT = $limit
RETRY_SECONDS = $retry
STATES = ("$s0", "$s1", "$s2", "$done")


class ${Thing}Error(ValueError):
    """A $thing that breaks one of the rules below."""


@dataclass
class $Thing:
    ref: str
    owner: str
    weight_g: int
    state: str = STATES[0]
    notes: list[str] = field(default_factory=list)
    due: dt.date | None = None

    def advance(self):
        position = STATES.index(self.state)
        if position == len(STATES) - 1:
            raise ${Thing}Error(f"{self.ref} is already {self.state}")
        self.state = STATES[position + 1]
        return self.state


class $Store:
    def __init__(self, clock=dt.date.today):
        self._clock = clock
        self._by_ref = {}
        self._history = defaultdict(list)

    def add(self, $thing):
        if $thing.ref in self._by_ref:
            raise ${Thing}Error(f"duplicate reference {$thing.ref}")
        if not 0 < $thing.weight_g <= $LIMIT:
            raise ${Thing}Error(f"weight must be between 1 and {$LIMIT} grams")
        self._by_ref[$thing.ref] = $thing
        self._history[$thing.ref].append((self._clock(), $thing.state))

    def move(self, ref, note=""):
        found = self._by_ref.get(ref)
        if found is None:
            raise KeyError(ref)
        state = found.advance()
        if note:
            found.notes.append(note.strip())
        self._history[ref].append((self._clock(), state))
        return state

    def overdue(self):
        today = self._clock()
        late = [item for item in self._by_ref.values()
                if item.due and item.due < today and item.state != STATES[-1]]
        return sorted(late, key=lambda item: (item.due, item.ref))

    def weight_by_owner(self):
        totals = defaultdict(int)
        for item in self._by_ref.values():
            totals[item.owner] += item.weight_g
        return dict(sorted(totals.items(), key=lambda pair: -pair[1]))

    def split(self, refs):
        """Group references into loads that each stay within the limit."""
        loads, current, used = [], [], 0
        for ref in refs:
            grams = self._by_ref[ref].weight_g
            if current and used + grams > $LIMIT:
                loads.append(current)
                current, used = [], 0
            current.append(ref)
            used += grams
        if current:
            loads.append(current)
        return loads

    def days_in_state(self, ref):
        spent = defaultdict(int)
        steps = self._history[ref]
        for (start, state), (end, _) in zip(steps, steps[1:] + [(self._clock(), "")]):
            spent[state] += (end - start).days
        return dict(spent)


def load(path, store):
    skipped = []
    with open(path, newline="", encoding="utf-8") as handle:
        for number, row in enumerate(csv.DictReader(handle), start=2):
            try:
                due = dt.date.fromisoformat(row["due"]) if row.get("due") else None
                store.add($Thing(row["ref"], row["owner"], int(row["weight_g"]), due=due))
            except (KeyError, ValueError) as error:
                skipped.append(f"line {number}: {error}")
    return skipped


def retry(action, attempts=$attempts, sleep=None):
    for attempt in range(1, attempts + 1):
        try:
            return action()
        except ConnectionError:
            if attempt == attempts:
                raise
            if sleep:
                sleep(RETRY_SECONDS * attempt)


def report(store):
    lines = [f"{owner:<20}{grams / 1000:>9.2f} kg" for owner, grams in store.weight_by_owner().items()]
    late = store.overdue()
    lines.append(f"{len(late)} overdue" if late else "nothing overdue")
    return "\\n".join(lines)
''')
THINGS = (("parcel", "Depot", "delivered"), ("sample", "Freezer", "archived"), ("pallet", "Warehouse", "shipped"),
          ("casting", "Foundry", "inspected"), ("crate", "Quayside", "released"), ("reel", "Vault", "restored"))
STAGES = ("booked", "weighed", "sorted", "labelled", "sealed", "queued", "checked", "staged")
# Cold work: unrelated to the file above and different every round.
NEW_FILES = (
    "expression.py: a tokenizer, a recursive-descent parser and an evaluator for arithmetic with variables, unary minus and min/max calls",
    "calendar_slots.py: merge busy intervals from several people and find the free meeting slots inside working hours",
    "text_wrap.py: wrap paragraphs to a column width with hanging indents, long-word splitting and optional justification",
    "lru_cache.py: a thread-safe least-recently-used cache with per-entry expiry, an injectable clock and hit statistics",
)
RUN = 8  # words and marks in a row that count as repeated


def make_file(seed):
    """(source, edit instructions, the exact file they ask for)."""
    rng = random.Random(seed)
    thing, store, done = rng.choice(THINGS)
    old, new = rng.sample(("MAX_WEIGHT_G", "LOAD_LIMIT_G", "WEIGHT_CAP_G", "CEILING_G"), 2)
    retry = rng.randrange(20, 50)
    stages = rng.sample(STAGES, 3)
    source = SOURCE.substitute(
        thing=thing, things=thing + "s", Thing=thing.capitalize(), Store=store, done=done, LIMIT=old,
        limit=rng.randrange(12, 60) * 1000, retry=retry, attempts=rng.randrange(3, 7), s0=stages[0], s1=stages[1], s2=stages[2])
    anchor, added = "            found.notes.append(note.strip())", '            found.notes = found.notes[-20:]'
    edits = (f"1. Rename the constant {old} to {new} everywhere.\n"
             f"2. Change RETRY_SECONDS from {retry} to {retry + 15}.\n"
             f"3. Directly below the line `{anchor.strip()}`, add this line at the same indentation: `{added.strip()}`")
    wanted = (source.replace(old, new).replace(f"RETRY_SECONDS = {retry}\n", f"RETRY_SECONDS = {retry + 15}\n")
              .replace(anchor + "\n", anchor + "\n" + added + "\n"))
    return source, edits, wanted


def code_in(reply):
    """The reply's code block, or all of it, without trailing spaces."""
    block = re.search(r"```[^\n]*\n(.*?)(?:```|\Z)", reply, re.DOTALL)
    return "\n".join(line.rstrip() for line in (block.group(1) if block else reply).strip().splitlines())


def repeated_share(prompt, reply):
    """Share of the reply's words and marks that end a run of RUN already seen in the prompt or earlier in the reply."""
    words = re.findall(r"\w+|[^\w\s]", prompt)
    start = len(words)
    words += re.findall(r"\w+|[^\w\s]", reply)
    seen, repeated = set(), 0
    for end in range(RUN, len(words) + 1):
        run = tuple(words[end - RUN:end])
        repeated += end > start and run in seen
        seen.add(run)
    return repeated / (len(words) - start) if len(words) > start else 0.0


def asks(seed: int, index: int) -> dict:
    """Round ``index``: the two prompts by kind, and the exact edited file."""
    source, edits, wanted = make_file(seed + index)
    shared = f"Here is a Python file.\n\n```python\n{source}```\n\n"
    return {"new": shared + f"Now write a different, unrelated file, {NEW_FILES[index % len(NEW_FILES)]}. Do not reuse "
                   "code from the file above. Reply with the complete new file in one code block and nothing else.",
            "edited": shared + f"Make exactly these edits and no others:\n{edits}\n\nReply with the complete edited "
                      "file in one code block and nothing else.",
            "wanted": wanted}


def decode_rate(record: dict) -> float | None:
    """Output tokens after the first piece of text, over the time from it to the last."""
    events = record["events"]
    if record["error"] or len(events) < 2 or events[-1][0] <= events[0][0]:
        return None
    return (events[-1][1] - events[0][1]) / (events[-1][0] - events[0][0])


def run(base_url: str, model: str, *, rounds: int = 3, new_tokens: int = 1024, edited_tokens: int = 3072,
        seed: int = 20261224, extra_body: dict | None = None, log=lambda message: None) -> list[dict]:
    rows = []
    for index in range(rounds):
        wanted = asks(seed, index)
        for kind, limit in zip(KINDS, (new_tokens, edited_tokens)):
            record = client.stream_chat(base_url, chat.body(model, wanted[kind], limit, extra_body), keep_text=True)
            tps = decode_rate(record)
            row = {"round": index, "kind": kind, "tps": tps, "completion_tokens": record["completion_tokens"],
                   "repeated_share": round(repeated_share(wanted[kind], record["content"]), 4),
                   "token_times": record["token_times"], "finish_reason": record["finish_reason"],
                   "error": record["error"] or (None if tps else "too little text came back to time")}
            if kind == "edited":
                row["exact"] = code_in(record["content"]) == wanted["wanted"].strip()
            rows.append(row)
            log(f"sonar: rewrite {kind} {index + 1}/{rounds}: "
                + (f"failed ({row['error']})" if row["error"] else
                   f"{tps:.1f} tok/s, {100 * row['repeated_share']:.0f}% repeated"))
    return rows


def summarize(rows: list[dict]) -> dict:
    """The median rate of each kind, and how much faster the edited files came."""
    out: dict = {}
    for kind in KINDS:
        ok = [row for row in rows if row["kind"] == kind and not row["error"]]
        rates = [row["tps"] for row in ok]
        out[kind] = {"n": len(ok), "tps": statistics.median(rates) if ok else None,
                     "min": min(rates, default=None), "max": max(rates, default=None),
                     "repeated_share": statistics.median(row["repeated_share"] for row in ok) if ok else None}
    new, edited = out["new"]["tps"], out["edited"]["tps"]
    return out | {"speedup": edited / new if new and edited else None,
                  "exact": sum(bool(row.get("exact")) for row in rows), "failed": sum(bool(row["error"]) for row in rows)}


def compare(base: dict, candidate: dict, *, tolerance_pct: float = 3.0) -> dict:
    def rates(result: dict, kind: str) -> list:
        return [row["tps"] for row in result["rounds"] if row["kind"] == kind and not row["error"]]
    return {"warnings": report.changed_workload(base, candidate), "rows": report.sampled_rows(
        [(f"{kind} file, decode tok/s", rates(base, kind), rates(candidate, kind), True) for kind in KINDS], tolerance_pct)}


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("url", help="base URL, e.g. http://127.0.0.1:8000")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--new-tokens", type=int, default=1024, help="output budget for each new file")
    parser.add_argument("--edited-tokens", type=int, default=3072, help="output budget for each edited file")
    parser.add_argument("--seed", type=int, default=20261224, help="picks the files and their edits")
    parser.add_argument("--extra-body", help="JSON merged into every request body")
    parser.add_argument("--model", help="model id (default: the server's first)")
    parser.add_argument("--label", help="name for tables")
    parser.add_argument("--output", help="write the result JSON here")
    parser.set_defaults(func=command)


def command(args: argparse.Namespace) -> int:
    from .__main__ import finish, model_id, progress, started  # the command line imports this module
    began, clock = started(), time.monotonic()
    extra = json.loads(args.extra_body) if args.extra_body else {}
    workload = {key: getattr(args, key) for key in ("rounds", "new_tokens", "edited_tokens", "seed")}
    model = args.model or model_id(args.url)
    rows = run(args.url, model, **workload, extra_body=extra, log=progress)
    summary = summarize(rows)
    finish(args, SCHEMA, began, model, workload | {"extra_body": extra},
           {"summary": summary, "rounds": rows, "seconds": round(time.monotonic() - clock, 1)},
           {"new_tps": summary["new"]["tps"], "edited_tps": summary["edited"]["tps"], "exact": summary["exact"],
            "failed": summary["failed"]})
    return 1 if summary["failed"] else 0
