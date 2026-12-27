"""A stand-in for a model that can do the jobs Sonar sets, for ``PlainServer(whole=...)``.

It sees what a model would see, the messages, and works everything out from them, so a job
that could not be done with its tools, or a note that is not in the prompt, fails its test."""

import json
import random
import re

from sonar import computer


class Need(Exception):
    """The next tool call a job needs."""


def refund(goal: str, call) -> None:
    customer, item = re.search(r"2031-05-28\. (.+?) says the (.+?) they", goal).groups()
    for number in call("find_orders", customer=customer):
        order = call("get_order", order=number)
        price = next((thing["price"] for thing in order["items"] if thing["name"] == item), None)
        if price and order["delivered"] >= "2031-04-28":
            call("refund", order=number, amount=price)


def meeting(goal: str, call) -> None:
    people = re.search(r"that (.+?) can all", goal).group(1).split(", ")
    for day in ("Tuesday", "Wednesday"):
        taken = {time for person in people for time in call("busy", person=person, day=day)}
        halves = [f"{half // 2:02d}:{30 * (half % 2):02d}" for half in range(18, 35)]
        for first, second, third in zip(halves, halves[1:], halves[2:]):
            if f"{first}-{second}" not in taken and f"{second}-{third}" not in taken:
                call("book", day=day, start=first, minutes=60)
                return


def settings(goal: str, call) -> None:
    name, old, new = re.search(r"called (\w+) is moving from port (\d+) to port (\d+)", goal).groups()
    for path in call("list_files"):
        for line in call("read_file", path=path).split("\n"):
            if old in line and (name in line or path == f"services/{name}.conf"):
                call("replace_line", path=path, line=line, new_line=line.replace(old, new))


def stock(goal: str, call) -> None:
    least, shop, east, west = call("minimums"), *(call("count_stock", place=place) for place in ("shop", "east", "west"))
    for item, wanted in least.items():
        if shop[item] < wanted:
            call("move_stock", item=item, source="east" if east[item] > west[item] else "west", target="shop", count=wanted - shop[item])


def fault(goal: str, call) -> None:
    service, following = re.search(r"say (\w+) is", goal).group(1), True
    while following:
        following = False
        for page in (1, 2, 3):
            found = re.search(r"ERROR call to (\w+)", call("read_log", service=service, page=page)["lines"])
            if found:
                service, following = found.group(1), True
                break
    call("restart", service=service)


def receipts(goal: str, call) -> None:
    every = [receipt for page in (1, 2, 3) for receipt in call("list_receipts", page=page)["receipts"]]
    counted = [r["amount"] for r in every if r["kind"] == "travel" and r["date"].startswith("2031-03")]
    call("file_claim", receipts=len(counted), total=round(sum(counted), 2))


SOLVERS = {"refund": refund, "book": meeting, "replace_line": settings, "move_stock": stock, "restart": fault, "file_claim": receipts}


def _calls(name: str, args: dict, number: int) -> dict:
    return {"message": {"role": "assistant", "content": None, "tool_calls": [
        {"id": f"call-{number}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]}, "finish_reason": "tool_calls"}


def _says(text: str) -> dict:
    return {"message": {"role": "assistant", "content": text}, "finish_reason": "stop"}


def office(body: dict) -> dict:
    """The next step of a job: everything is worked out again from the answers so far."""
    solve = next(SOLVERS[tool["function"]["name"]] for tool in body["tools"] if tool["function"]["name"] in SOLVERS)
    answers = iter([json.loads(message["content"]) for message in body["messages"] if message["role"] == "tool"])

    def call(name: str, **args):
        for answer in answers:
            return answer
        raise Need(name, args)
    try:
        solve(body["messages"][1]["content"], call)
    except Need as need:
        return _calls(*need.args, len(body["messages"]))
    return _says("Done.")


def notes(text: str) -> str:
    """The answers to the questions of ``recall`` that the notes in ``text`` give."""
    bays = dict(re.findall(r"crate (\S+) is stored in bay (\d+)", text))
    people = dict(re.findall(r"bay (\d+) is inspected by ([^.\n]+)\.", text))
    asked = text.rsplit("nothing else.", 1)[-1]
    return "\n".join(f"{crate}: {bays.get(crate, 'unknown')}, {people.get(bays.get(crate), 'unknown')}"
                     for crate in re.findall(r"[A-Z]+-\d{3}", asked))


class Clerk:
    """Works the screens. It cannot see pictures, so it knows the drawn ones by heart and
    keeps a copy of each form, which it changes the way the test should."""

    def __init__(self, cases: int = 40):
        rng = random.Random(computer.SEED)
        self.places = {}
        for index in range(cases):
            case = computer._make_grounding_case(rng, *(computer.LARGE if index % 2 else computer.SCREEN), index)
            self.places[case["image_url"]] = case["bbox"]
        rng = random.Random(computer.SEED + 1800)
        for index in range(cases):
            case = computer._make_grounding_case(rng, *computer.SCREEN, index)
            self.places[case["image_url"]] = case["bbox"]
        rng = random.Random(computer.SEED + 900)
        self.forms = {(form := computer.Screen(rng, index + 1)).goal(): form for index in range(cases)}

    def __call__(self, body: dict) -> dict:
        text, picture = body["messages"][0]["content"]
        if not body.get("tools"):
            x0, y0, x1, y1 = self.places[picture["image_url"]["url"]]
            return _says(json.dumps({"x": (x0 + x1) // 2, "y": (y0 + y1) // 2}))
        form = self.forms[text["text"]]
        shown = [m for m in body["messages"] if isinstance(m["content"], list)][-1]["content"][1]["image_url"]["url"]
        assert shown == form.picture(), "the test shows another screen than its tools lead to"
        click = lambda box: ("click", {"x": box[0] + 5, "y": box[1] + 5})
        name, args = (("finish", {"code": form.confirmation}) if form.submitted else click(form.steps[form.step][1]) if form.stepping()
                      else click(form.submit) if form.typed else ("type_text", {"text": form.token}) if form.focused else click(form.field))
        form.act(name, args)
        return _calls(name, args, len(body["messages"]))


class Model:
    """All of it together: jobs, screens, notes, and plain words for everything else."""

    def __init__(self, words=lambda body: "word " * body["max_tokens"]):
        self.words, self.clerk = words, Clerk()

    def __call__(self, body: dict) -> dict:
        first = body["messages"][0]["content"]
        names = {tool["function"]["name"] for tool in body.get("tools") or []}
        if names & set(SOLVERS):
            return office(body)
        if isinstance(first, list) and ("click" in names or "pixel coordinates" in first[0].get("text", "")):
            return self.clerk(body)
        if isinstance(first, str) and "Notes about crates" in first:
            return _says(notes(first))
        return _says(self.words(body))
