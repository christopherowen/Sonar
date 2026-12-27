"""Can a model, served by an engine, finish jobs with tools?

Six kinds of small office job, each with its own tools and its own made-up records: refund the
right order, book the first free slot, change a setting in the right files, move stock, restart
the service at the root of a fault, add up receipts. Every one needs several calls, holds a
tempting wrong answer, and is judged by what the records look like at the end, not by what the
model says. Changing anything that was not asked for fails the job.

The tools are ordinary functions on dictionaries in this process. Nothing the model writes is
run, and no file, network or shell is touched. One model should do the same everywhere, so a
lower count points at the engine: its chat template, its tool-call parsing or its arithmetic.
"""

import argparse
import concurrent.futures
import json
import random
import statistics
import time

from . import chat, report

SCHEMA = "sonar-agents/1"
SEED = 20261227
SYSTEM = ("You carry out office jobs with the tools you are given. Look things up instead of guessing, do exactly what is asked "
          "and nothing more, and reply with one short sentence when the job is finished.")
TEXT, NUMBER = {"type": "string"}, {"type": "number"}


class Job:
    """One job: ``goal`` (what is asked), ``TOOLS``, a method for each tool, and ``right()``."""

    TOOLS: tuple[dict, ...] = ()
    goal = ""

    def act(self, name: str, args: dict) -> str:
        wanted = next((t["function"]["parameters"]["required"] for t in self.TOOLS if t["function"]["name"] == name), None)
        if wanted is None:
            raise ValueError(f"there is no tool called {name}")
        if set(args) != set(wanted):
            raise ValueError(f"{name} takes {', '.join(wanted) or 'no arguments'}")
        return json.dumps(getattr(self, name)(**args))

    def right(self) -> bool:
        raise NotImplementedError


class Refund(Job):
    """Two orders hold the item; only one arrived recently enough. Delivery is not refunded."""

    TOOLS = (chat.tool("find_orders", "The numbers of a customer's orders.", customer=TEXT),
             chat.tool("get_order", "One order: its items with prices, delivery charge and delivery date.", order=TEXT),
             chat.tool("refund", "Pay money back on an order. This cannot be undone.", order=TEXT, amount=NUMBER))

    def __init__(self, rng: random.Random):
        self.customer, item = rng.choice(("Ines Falk", "Dario Mott", "Petra Quill")), rng.choice(("kettle", "desk lamp", "hand mixer"))
        old, new, other = (f"B{n}" for n in rng.sample(range(2000, 9999), 3))
        price = rng.randint(30, 80) + 0.5
        others = ["tea towel", "extension lead", "notebook"]
        rng.shuffle(others)

        def order(delivered: str, *items: tuple[str, float]) -> dict:
            return {"items": [{"name": name, "price": cost} for name, cost in items], "delivery": 4.95, "delivered": delivered}

        self.orders = {old: order("2031-02-11", (item, price - 6), (others[0], 7.25)),
                       other: order("2031-05-02", (others[1], 12.0)),
                       new: order(f"2031-05-{rng.randint(10, 20)}", (others[2], 3.75), (item, price))}
        self.refunds: list[tuple[str, float]] = []
        self.wanted = [(new, price)]
        self.goal = (f"Today is 2031-05-28. {self.customer} says the {item} they bought arrived broken. We refund an item's price, "
                     f"without the delivery charge, if it was delivered in the last 30 days. Refund the {item} accordingly.")

    def find_orders(self, customer):
        return list(self.orders) if customer.strip().lower() == self.customer.lower() else []

    def get_order(self, order):
        return self.orders.get(order) or "no such order"

    def refund(self, order, amount):
        if order not in self.orders:
            return "no such order"
        self.refunds.append((order, round(float(amount), 2)))
        return "refunded"

    def right(self):
        return self.refunds == self.wanted


class Meeting(Job):
    """The first slot when three people are all free, found from three calendars."""

    TOOLS = (chat.tool("busy", "The times when a person is busy on a day.", person=TEXT, day=TEXT),
             chat.tool("book", "Book a meeting for everybody. Times are HH:MM.", day=TEXT, start=TEXT, minutes={"type": "integer"}))
    PEOPLE, DAYS, LONG = ("Amal", "Britt", "Cosmo"), ("Tuesday", "Wednesday"), 60

    def __init__(self, rng: random.Random):
        while True:
            self.calendar = {(person, day): sorted(rng.sample(range(18, 33), 5)) for person in self.PEOPLE for day in self.DAYS}
            free = [(day, slot) for day in self.DAYS for slot in range(18, 33)
                    if all(half not in self.calendar[person, day] for person in self.PEOPLE for half in (slot, slot + 1))]
            # Tuesday has nothing, so a search that stops there fails.
            if len(free) >= 2 and free[0][0] == "Wednesday" and free[0][1] > 19:
                break
        self.wanted, self.booked = [(free[0][0], self.clock(free[0][1]), self.LONG)], []
        self.goal = (f"Book the earliest {self.LONG}-minute meeting on Tuesday or Wednesday that {', '.join(self.PEOPLE)} can all attend. "
                     "It must lie between 09:00 and 17:00 and start on the hour or half hour.")

    @staticmethod
    def clock(half: int) -> str:
        return f"{half // 2:02d}:{30 * (half % 2):02d}"

    def busy(self, person, day):
        halves = self.calendar.get((person.strip().title(), day.strip().title()))
        return "no such person or day" if halves is None else [f"{self.clock(half)}-{self.clock(half + 1)}" for half in halves]

    def book(self, day, start, minutes):
        self.booked.append((day.strip().title(), start.strip().zfill(5), int(minutes)))
        return "booked"

    def right(self):
        return self.booked == self.wanted


class Settings(Job):
    """One service's port, in several files, where another service has the same number."""

    TOOLS = (chat.tool("list_files", "The paths of all files."), chat.tool("read_file", "A file's text.", path=TEXT),
             chat.tool("replace_line", "Replace one whole line of a file, given exactly, with another.", path=TEXT, line=TEXT, new_line=TEXT))

    def __init__(self, rng: random.Random):
        old, new = rng.sample(range(7001, 7999), 2)
        moved, other = rng.sample(("ledger", "parcel", "beacon", "orchard"), 2)
        self.files = {"services/gateway.conf": f"listen = 8080\n{moved}_url = http://{moved}.local:{old}\n{other}_url = http://{other}.local:{old}",
                      f"services/{moved}.conf": f"name = {moved}\nport = {old}\nworkers = 4",
                      f"services/{other}.conf": f"name = {other}\nport = {old}\nworkers = 2",
                      "jobs/nightly.conf": f"at = 02:30\ntarget = http://{moved}.local:{old}/export\nretries = 3",
                      "jobs/weekly.conf": f"at = 04:00\ntarget = http://{other}.local:{old}/export\nretries = 3",
                      "README": f"{moved} and {other} run on hosts of their own, so they may use one port number."}
        self.wanted = dict(self.files)
        for path, line in (("services/gateway.conf", f"{moved}_url = http://{moved}.local:{{}}"), (f"services/{moved}.conf", "port = {}"),
                           ("jobs/nightly.conf", f"target = http://{moved}.local:{{}}/export")):
            self.wanted[path] = self.wanted[path].replace(line.format(old), line.format(new))
        self.goal = (f"The service called {moved} is moving from port {old} to port {new}. Change its port in every file that sets or uses it. "
                     "Leave everything else as it is.")

    def list_files(self):
        return list(self.files)

    def read_file(self, path):
        return self.files.get(path, "no such file")

    def replace_line(self, path, line, new_line):
        lines = self.files.get(path, "").split("\n")
        if line not in lines:
            return "no such line in that file"
        lines[lines.index(line)] = new_line
        self.files[path] = "\n".join(lines)
        return "replaced"

    def right(self):
        return self.files == self.wanted


class Stock(Job):
    """Bring a shop up to its minimum from whichever store holds the most."""

    TOOLS = (chat.tool("minimums", "The smallest count of each item the shop should hold."),
             chat.tool("count_stock", "What a place holds: shop, east or west.", place=TEXT),
             chat.tool("move_stock", "Move items from one place to another.", item=TEXT, source=TEXT, target=TEXT, count={"type": "integer"}))

    def __init__(self, rng: random.Random):
        items = rng.sample(("bolts", "hinges", "washers", "brackets", "screws", "anchors"), 5)
        self.least = {item: rng.randint(20, 40) for item in items}
        short = set(items[:3])
        self.places = {"shop": {item: self.least[item] - rng.randint(3, 15) if item in short else self.least[item] + rng.randint(0, 9)
                                for item in items}, "east": {}, "west": {}}
        for index, item in enumerate(items):
            more, less = rng.randint(70, 90), rng.randint(40, 60)
            self.places["east"][item], self.places["west"][item] = (more, less) if index % 2 else (less, more)
        self.wanted = {place: dict(held) for place, held in self.places.items()}
        for item in short:
            source = max(("east", "west"), key=lambda place: self.wanted[place][item])
            need = self.least[item] - self.wanted["shop"][item]
            self.wanted[source][item] -= need
            self.wanted["shop"][item] += need
        self.goal = ("Some items in the shop are below their minimum. Bring each of those up to exactly its minimum, taking the item from "
                     "whichever of the stores east and west holds more of it. Leave items that already meet their minimum alone.")

    def minimums(self):
        return self.least

    def count_stock(self, place):
        return self.places.get(place.strip().lower(), "no such place")

    def move_stock(self, item, source, target, count):
        source, target, count = source.strip().lower(), target.strip().lower(), int(count)
        if source not in self.places or target not in self.places or item not in self.least:
            return "no such place or item"
        if not 0 < count <= self.places[source][item]:
            return "not that many there"
        self.places[source][item] -= count
        self.places[target][item] += count
        return "moved"

    def right(self):
        return self.places == self.wanted


class Fault(Job):
    """Follow errors from the service people complain about down to the one that caused them."""

    TOOLS = (chat.tool("read_log", "One page of a service's log, newest page first. Pages start at 1.", service=TEXT, page={"type": "integer"}),
             chat.tool("restart", "Restart a service. People notice, so restart nothing without need.", service=TEXT))
    PAGES = 3

    def __init__(self, rng: random.Random):
        names = rng.sample(("checkout", "pricing", "catalog", "vault", "mailer", "search"), 5)
        chain, self.healthy = names[:4], names[4]
        self.logs = {}
        for index, name in enumerate(chain):
            cause = (f"ERROR call to {chain[index + 1]} timed out" if index + 1 < len(chain) else "ERROR out of file handles, not accepting connections")
            self.logs[name] = self._pages(rng, cause, at=rng.randint(1, self.PAGES - 1))
        self.logs[self.healthy] = self._pages(rng, None, 0)
        self.wanted, self.restarted = [chain[-1]], []
        self.goal = (f"Customers say {chain[0]} is failing. The services call one another, and a service whose own calls time out is only passing "
                     "a fault on. Follow the logs to the service that is itself broken and restart that one only.")

    def _pages(self, rng: random.Random, error: str | None, at: int) -> list[str]:
        pages = []
        for page in range(self.PAGES):
            lines = [f"INFO handled request {rng.randint(10000, 99999)} in {rng.randint(3, 60)} ms" for _ in range(8)]
            if page == 0:
                lines[2] = f"WARN cache nearly full ({rng.randint(80, 90)}%)"  # on every service: no clue
            if error and page == at:
                lines[rng.randint(1, 6)] = error
            pages.append("\n".join(lines))
        return pages

    def read_log(self, service, page):
        pages = self.logs.get(service.strip().lower())
        if pages is None:
            return "no such service"
        return {"page": int(page), "pages": self.PAGES, "lines": pages[int(page) - 1]} if 1 <= int(page) <= self.PAGES else "no such page"

    def restart(self, service):
        self.restarted.append(service.strip().lower())
        return "restarted"

    def right(self):
        return self.restarted == self.wanted


class Receipts(Job):
    """A sum over several pages, with some receipts that do not count."""

    TOOLS = (chat.tool("list_receipts", "One page of receipts. Pages start at 1.", page={"type": "integer"}),
             chat.tool("file_claim", "File the claim, once.", receipts={"type": "integer", "description": "How many receipts it covers."}, total=NUMBER))
    PAGES, EACH = 3, 6

    def __init__(self, rng: random.Random):
        kinds = ["travel"] * 8 + ["meals"] * 6 + ["office"] * 4
        rng.shuffle(kinds)
        self.receipts = [{"kind": kind, "date": f"2031-0{rng.choice((3, 3, 3, 4))}-{rng.randint(10, 28)}", "amount": rng.randint(400, 9900) / 100}
                         for kind in kinds]
        counted = [r["amount"] for r in self.receipts if r["kind"] == "travel" and r["date"].startswith("2031-03")]
        self.wanted, self.claims = [(len(counted), round(sum(counted), 2))], []
        self.goal = "File a claim for all travel receipts dated March 2031: how many there are, and their total."

    def list_receipts(self, page):
        page = int(page)
        if not 1 <= page <= self.PAGES:
            return "no such page"
        return {"page": page, "pages": self.PAGES, "receipts": self.receipts[(page - 1) * self.EACH:page * self.EACH]}

    def file_claim(self, receipts, total):
        self.claims.append((int(receipts), round(float(total), 2)))
        return "filed"

    def right(self):
        return self.claims == self.wanted


KINDS = (Refund, Meeting, Settings, Stock, Fault, Receipts)


def jobs(rounds: int) -> list[tuple[str, Job]]:
    return [(kind.__name__.lower(), kind(random.Random(f"{SEED}/{kind.__name__}/{number}"))) for number in range(rounds) for kind in KINDS]


def work(base_url: str, model: str, name: str, job: Job, *, max_tokens: int, max_turns: int, extra_body: dict | None,
         timeout: float) -> dict:
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": job.goal}]
    actions, turns, tokens, error, finished = [], 0, 0, None, False
    began = time.monotonic()
    try:
        while turns < max_turns and not finished:
            turns += 1
            answer = chat.post(base_url, chat.body(model, "", max_tokens, extra_body, messages=messages, tools=list(job.TOOLS)), timeout=timeout)
            tokens += chat.reply(answer)["completion_tokens"] or 0
            message = answer["choices"][0]["message"]
            answers, done = chat.carry_out(message, job.act)
            messages += [message, *answers]
            actions += done
            finished = not answers
    except (chat.ChatError, KeyError, IndexError, TypeError) as problem:
        error = str(problem)[:300]
    return {"job": name, "right": error is None and finished and job.right(), "finished": finished, "turns": turns,
            "bad_calls": sum(action["bad"] for action in actions), "completion_tokens": tokens, "actions": actions,
            "seconds": round(time.monotonic() - began, 3), "error": error}


def run(base_url: str, model: str, *, rounds: int = 2, together: int = 4, max_tokens: int = 4096, max_turns: int = 24,
        extra_body: dict | None = None, timeout: float = 900.0, log=lambda message: None) -> dict:
    def one(item: tuple[str, Job]) -> dict:
        row = work(base_url, model, *item, max_tokens=max_tokens, max_turns=max_turns, extra_body=extra_body, timeout=timeout)
        log(f"sonar: agents {row['job']}: " + (row["error"] or f"{'done' if row['right'] else 'not done'} in {row['turns']} turns, {row['seconds']:.0f} s"))
        return row

    began = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=together) as pool:
        rows = list(pool.map(one, jobs(rounds)))
    return {"jobs": rows, "seconds_in_all": round(time.monotonic() - began, 3)}


def summarize(raw: dict) -> dict:
    rows = raw["jobs"]
    done = [row for row in rows if row["right"]]
    return {"right": len(done), "total": len(rows), "bad_calls": sum(row["bad_calls"] for row in rows),
            "calls": sum(len(row["actions"]) for row in rows),
            "seconds": statistics.median(row["seconds"] for row in done) if done else None,
            "turns": statistics.median(row["turns"] for row in done) if done else None,
            "done_per_minute": 60 * len(done) / raw["seconds_in_all"] if raw["seconds_in_all"] else None,
            **chat.verdict(rows)}


def compare(base: dict, candidate: dict, *, tolerance_pct: float = 3.0) -> dict:
    a, b = base["summary"], candidate["summary"]
    return {"warnings": report.changed_workload(base, candidate), "rows": report.sampled_rows(
        [("seconds a finished job", [a["seconds"]], [b["seconds"]], False)], tolerance_pct),
        "note": report.changed_outcomes(
            [("jobs done", a["right"], b["right"]), ("calls that made no sense", a["bad_calls"], b["bad_calls"]),
             *((f"job {i + 1} ({x['job']})", "done" if x["right"] else "not done", "done" if y["right"] else "not done")
               for i, (x, y) in enumerate(zip(base["jobs"], candidate["jobs"])))], "the same jobs done")}


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("url", help="base URL, e.g. http://127.0.0.1:8000")
    parser.add_argument("--rounds", type=int, default=2, help=f"times round the {len(KINDS)} kinds of job, each with new records")
    parser.add_argument("--together", type=int, default=4, help="jobs worked on at once")
    parser.add_argument("--max-tokens", type=int, default=4096, help="for each turn")
    parser.add_argument("--max-turns", type=int, default=24)
    parser.add_argument("--extra-body", help="JSON merged into every request body")
    parser.add_argument("--model", help="model id (default: the server's first)")
    parser.add_argument("--label", help="name for tables")
    parser.add_argument("--output", help="write the result JSON here")
    parser.set_defaults(func=command)


def command(args: argparse.Namespace) -> int:
    from .__main__ import finish, model_id, progress, started  # the command line imports this module
    began, clock = started(), time.monotonic()
    extra = json.loads(args.extra_body) if args.extra_body else {}
    workload = {key: getattr(args, key) for key in ("rounds", "together", "max_tokens", "max_turns")}
    model = args.model or model_id(args.url)
    raw = run(args.url, model, **workload, extra_body=extra, log=progress)
    summary = summarize(raw)
    finish(args, SCHEMA, began, model, workload | {"extra_body": extra},
           {"summary": summary, **raw, "seconds": round(time.monotonic() - clock, 1)}, summary)
    return 1 if summary["failed"] else 0
