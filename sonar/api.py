"""Which parts of the OpenAI chat API an engine really serves.

Each check asks for something small whose answer is known beforehand and depends on the
feature: a reply that stops where told, a tool called with the right arguments, a picture
described. Names, numbers and colours are drawn anew for every run, so no reply can come
from a cache. A check passes, fails with the reason, or is skipped, with the reason.

The reasoning checks need to know how the model's chat template switches reasoning on and
off (``--reasoning-on``, ``--reasoning-off``: JSON merged into the request), and the context
check how long a prompt to try (``--context``); without these they are skipped. When the
server has stopped by the end, the run fails and counts nothing: checks sent to a dead
server say nothing about its features.
"""

import argparse
import base64
import json
import random
import struct
import time
import urllib.request
import zlib

from . import chat, client, engine, prompts, report

SCHEMA = "sonar-api/1"
NAMES = ("Biscuit", "Juniper", "Marlow", "Pepper", "Saffron", "Tansy", "Wilbur", "Ziggy")
WORDS = ("marigold", "copper", "lagoon", "thistle", "walnut", "ember")
COLOURS = {"red": (220, 30, 30), "green": (30, 170, 50), "blue": (40, 70, 220), "yellow": (245, 215, 40)}
DAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday")
STATION_TOOL = {"type": "function", "function": {
    "name": "station_reading", "description": "The temperature a weather station recorded on one day.",
    "parameters": {"type": "object", "required": ["station", "day"], "additionalProperties": False, "properties": {
        "station": {"type": "string", "description": "The station's code, such as KX-104"},
        "day": {"type": "string", "enum": list(DAYS)}}}}}
ORDER_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["quantity", "colour", "gift"], "properties": {
    "quantity": {"type": "integer"}, "colour": {"type": "string", "enum": list(COLOURS)}, "gift": {"type": "boolean"}}}
MAX_TOKENS = 2048
CACHE_TOKENS = 6000


class Skip(Exception):
    """This check was not asked for."""


class Failed(Exception):
    """The feature did not work; the message says how."""


def need(condition, message: str) -> None:
    if not condition:
        raise Failed(message)


def quote(text: str | None) -> str:
    return json.dumps((text or "")[:80])


def picture(left: tuple, right: tuple, size: int = 256) -> str:
    """A PNG as a data URL, its left half one colour and its right half another."""
    row = b"\0" + bytes(left) * (size // 2) + bytes(right) * (size - size // 2)
    chunks = [(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0)), (b"IDAT", zlib.compress(row * size)), (b"IEND", b"")]
    data = b"\x89PNG\r\n\x1a\n" + b"".join(
        struct.pack(">I", len(content)) + name + content + struct.pack(">I", zlib.crc32(name + content))
        for name, content in chunks)
    return "data:image/png;base64," + base64.b64encode(data).decode()


def join_tool_calls(events: list[dict]) -> list[dict]:
    """The tool calls a stream spelled out piece by piece."""
    calls: dict[int, dict] = {}
    for event in events:
        for choice in event.get("choices") or []:
            for piece in (choice.get("delta") or {}).get("tool_calls") or []:
                call = calls.setdefault(piece.get("index", 0), {"id": "", "type": "function",
                                                               "function": {"name": "", "arguments": ""}})
                call["id"] = piece.get("id") or call["id"]
                for key in ("name", "arguments"):
                    call["function"][key] += (piece.get("function") or {}).get(key) or ""
    return [calls[index] for index in sorted(calls)]


class Checks:
    """One method a feature, in the order they run."""

    def __init__(self, base_url: str, model: str, *, extra_body: dict | None = None, reasoning_on: dict | None = None,
                 reasoning_off: dict | None = None, context: int = 0, longest: int | None = None, timeout: float = 900.0):
        self.base_url, self.model, self.extra_body, self.timeout = base_url, model, extra_body or {}, timeout
        self.on, self.off, self.context, self.longest = reasoning_on, reasoning_off, context, longest
        self.rng = random.Random(chat.fresh())

    def body(self, messages: list[dict] | str, **changes) -> dict:
        messages = [{"role": "user", "content": messages}] if isinstance(messages, str) else messages
        return {"model": self.model, "messages": messages, "max_tokens": MAX_TOKENS, **chat.SAMPLING,
                **self.extra_body, **changes}

    def post(self, messages: list[dict] | str, **changes) -> dict:
        return chat.post(self.base_url, self.body(messages, **changes), timeout=self.timeout)

    def ask(self, messages: list[dict] | str, **changes) -> dict:
        return chat.reply(self.post(messages, **changes))

    def events(self, messages: list[dict] | str, **changes) -> list[dict]:
        """Every event of a streamed reply, as sent."""
        request = urllib.request.Request(
            self.base_url.rstrip("/") + "/v1/chat/completions", method="POST", headers={"Content-Type": "application/json"},
            data=json.dumps(self.body(messages, stream=True, stream_options={"include_usage": True}, **changes)).encode())
        events = []
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            for line in response:
                if line.startswith(b"data:") and line[5:].strip() not in (b"", b"[DONE]"):
                    events.append(json.loads(line[5:]))
        return events

    def chat(self) -> None:
        answer = self.ask("Which day comes straight after Tuesday? Answer with the day only.")
        need("wednesday" in answer["content"].lower(), f"answered {quote(answer['content'])}")
        need(answer["finish_reason"] == "stop", f"finish_reason was {answer['finish_reason']!r}")
        need(answer["prompt_tokens"] and answer["completion_tokens"], "no token counts in usage")

    def system_message(self) -> None:
        word = self.rng.choice(WORDS)
        answer = self.ask([{"role": "system", "content": f"Whatever the user says, your whole reply is the word {word}."},
                           {"role": "user", "content": "Good morning! How are you?"}])
        need(word in answer["content"].lower(), f"answered {quote(answer['content'])}, not {word}")

    def conversation(self) -> None:
        name = self.rng.choice(NAMES)
        answer = self.ask([{"role": "user", "content": f"I have a new puppy called {name}."},
                           {"role": "assistant", "content": "Congratulations! That's a lovely name."},
                           {"role": "user", "content": "What did I call the puppy? Just the name."}])
        need(name.lower() in answer["content"].lower(), f"answered {quote(answer['content'])}, not {name}")

    def streaming(self) -> None:
        events = self.events("Write the numbers from one to twelve as words, separated by commas.")
        pieces = [choice["delta"]["content"] for event in events for choice in event.get("choices") or []
                  if (choice.get("delta") or {}).get("content")]
        need(len(pieces) > 1, f"the text came in {len(pieces)} piece(s)")
        need("twelve" in "".join(pieces).lower(), f"streamed {quote(''.join(pieces))}")
        need(any((event.get("usage") or {}).get("completion_tokens") for event in events), "no usage in the stream")

    def stop_sequence(self) -> None:
        answer = self.ask("Write the whole numbers from 1 to 9 in order, separated by single spaces.", stop=["7"])
        need("6" in answer["content"], f"answered {quote(answer['content'])}")
        need("7" not in answer["content"], "ran past the stop sequence")
        need(answer["finish_reason"] == "stop", f"finish_reason was {answer['finish_reason']!r}")

    def output_limit(self) -> None:
        answer = self.ask("Tell me a long story about a lighthouse.", max_tokens=12)
        need(answer["finish_reason"] == "length", f"finish_reason was {answer['finish_reason']!r}")
        need((answer["completion_tokens"] or 0) <= 12, f"wrote {answer['completion_tokens']} tokens, over the limit of 12")

    def _tool_question(self) -> tuple[str, dict]:
        wanted = {"station": f"KX-{self.rng.randint(100, 999)}", "day": self.rng.choice(DAYS)}
        return (f"What temperature did station {wanted['station']} record on {wanted['day']}? Look it up, then answer in "
                "one short sentence."), wanted

    def _finish_tool(self, question: str, message: dict, wanted: dict) -> None:
        """The call is the one asked for, and the model uses what the tool returns."""
        calls = message.get("tool_calls") or []
        need(len(calls) == 1, f"made {len(calls)} tool calls, not one")
        made = calls[0]["function"]
        try:
            arguments = json.loads(made["arguments"])
        except json.JSONDecodeError as error:
            raise Failed(f"the arguments are not JSON: {quote(made['arguments'])}") from error
        need(made["name"] == "station_reading" and arguments == wanted, f"called {made['name']} with {arguments}")
        need(calls[0].get("id"), "the call has no id")
        reading = f"{self.rng.randint(-30, 45)}.{self.rng.randint(1, 9)}"
        answer = self.ask([{"role": "user", "content": question}, message,
                           {"role": "tool", "tool_call_id": calls[0]["id"], "content": json.dumps({"celsius": float(reading)})}],
                          tools=[STATION_TOOL])
        need(reading.lstrip("-") in answer["content"], f"answered {quote(answer['content'])}, without {reading}")

    def tools(self) -> None:
        question, wanted = self._tool_question()
        choice = self.post(question, tools=[STATION_TOOL])["choices"][0]
        need(choice.get("finish_reason") == "tool_calls", f"finish_reason was {choice.get('finish_reason')!r}")
        self._finish_tool(question, choice["message"], wanted)

    def tools_streamed(self) -> None:
        question, wanted = self._tool_question()
        calls = join_tool_calls(self.events(question, tools=[STATION_TOOL]))
        self._finish_tool(question, {"role": "assistant", "content": None, "tool_calls": calls}, wanted)

    def json_schema(self) -> None:
        quantity, colour, gift = self.rng.randint(3, 60), self.rng.choice(list(COLOURS)), self.rng.random() < 0.5
        answer = self.ask(f"Turn this order into JSON: {quantity} {colour} scarves, {'gift-wrapped' if gift else 'no gift wrapping'}.",
                          response_format={"type": "json_schema",
                                           "json_schema": {"name": "order", "strict": True, "schema": ORDER_SCHEMA}})
        try:
            order = json.loads(answer["content"])
        except json.JSONDecodeError as error:
            raise Failed(f"the reply is not JSON: {quote(answer['content'])}") from error
        need(order == {"quantity": quantity, "colour": colour, "gift": gift}, f"returned {order}")

    def _sum(self) -> tuple[str, str]:
        a, b = self.rng.randint(120, 980), self.rng.randint(120, 980)
        return f"What is {a} + {b}? Give only the number.", str(a + b)

    def reasoning(self) -> None:
        if self.on is None:
            raise Skip("no --reasoning-on given")
        question, total = self._sum()
        answer = self.ask(question, **self.on)
        need(total in answer["content"].replace(",", ""), f"answered {quote(answer['content'])}, not {total}")
        need(answer["reasoning"], "no reasoning came back apart from the answer")

    def reasoning_off(self) -> None:
        if self.off is None:
            raise Skip("no --reasoning-off given")
        question, total = self._sum()
        answer = self.ask(question, **self.off)
        need(total in answer["content"].replace(",", ""), f"answered {quote(answer['content'])}, not {total}")
        need(not answer["reasoning"] and "</think>" not in answer["content"], "it reasoned all the same")

    def images(self) -> None:
        left, right = self.rng.sample(list(COLOURS), 2)
        answer = self.ask([{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": picture(COLOURS[left], COLOURS[right])}},
            {"type": "text", "text": "This picture has two halves, each one plain colour. Name the left colour, then the right "
                                     "colour, from: red, green, blue, yellow."}]}])
        named = [word for word in "".join(c if c.isalpha() else " " for c in answer["content"].lower()).split() if word in COLOURS]
        need(named[:2] == [left, right], f"answered {quote(answer['content'])} for {left} and {right}")

    def text_completions(self) -> None:
        answer = chat.post(self.base_url, {"model": self.model, "max_tokens": 8, "temperature": 0,
                                           "prompt": "Monday, Tuesday, Wednesday, Thursday,"},
                           path="/v1/completions", timeout=self.timeout)
        text = (answer.get("choices") or [{}])[0].get("text")
        need("friday" in (text or "").lower(), f"continued with {quote(text)}")

    def cached_token_counts(self) -> None:
        text = f"{chat.fresh()}\n{prompts.source_text(CACHE_TOKENS, 31)}\n\n"
        first, second = (self.ask(text + question, max_tokens=8) for question in ("Reply with yes.", "Reply with no."))
        need(type(second["cached_tokens"]) is int, "usage does not say how much of a prompt was reused")
        need(second["cached_tokens"] > (first["cached_tokens"] or 0),
             f"reported {second['cached_tokens']} reused tokens for a prompt it had just read")

    def long_context(self) -> None:
        if not self.context:
            raise Skip("no --context given")
        need(not chat.beyond(self.context, self.longest), chat.beyond(self.context, self.longest))
        name = self.rng.choice(NAMES)
        question = "What is the pet in the first line of this text called? Just the name."
        sizer = chat.Sizer(self.base_url, self.model, self.extra_body, timeout=self.timeout)
        text, spare = sizer.document(self.context, 41, question)
        opening = f"{chat.fresh()} The pet is called {name}."
        record = client.stream_chat(self.base_url, self.body(chat.prompt(text, question, opening), max_tokens=64),
                                    timeout=max(self.timeout, self.context / 200), keep_text=True)
        wrong = chat.problem(record, self.context, spare + 32)
        need(wrong is None, wrong)
        need(name.lower() in record["content"].lower(), f"answered {quote(record['content'])}, not {name}")


NAMES_IN_ORDER = ("chat", "system_message", "conversation", "streaming", "stop_sequence", "output_limit", "tools",
                  "tools_streamed", "json_schema", "reasoning", "reasoning_off", "images", "text_completions",
                  "cached_token_counts", "long_context")


def alive(base_url: str) -> bool:
    try:
        with urllib.request.urlopen(base_url.rstrip("/") + "/v1/models", timeout=30) as response:
            return response.status == 200
    except OSError:
        return False


def run(checks: Checks, log=lambda message: None) -> dict:
    """Each check's ``ok`` (True, False, or None when skipped), ``why`` and seconds."""
    results = {}
    for name in NAMES_IN_ORDER:
        began, ok, why = time.monotonic(), True, None
        try:
            getattr(checks, name)()
        except Skip as reason:
            ok, why = None, str(reason)
        except (Failed, chat.ChatError) as reason:
            ok, why = False, str(reason)
        except Exception as error:  # noqa: BLE001 - an answer of the wrong shape is a failed check
            ok, why = False, f"{type(error).__name__}: {error}"[:300]
        results[name] = {"ok": ok, "why": why, "seconds": round(time.monotonic() - began, 2)}
        log(f"sonar: api {name}: {'skipped' if ok is None else 'works' if ok else 'does not work'}" + (f" ({why})" if why else ""))
    return results


def summarize(results: dict, server_alive: bool) -> dict:
    asked = {name: row for name, row in results.items() if row["ok"] is not None}
    return {"server_alive": server_alive, "passed": sum(row["ok"] for row in asked.values()) if server_alive else None,
            "total": len(asked), "failed": sorted(name for name, row in asked.items() if not row["ok"])}


def compare(base: dict, candidate: dict, *, tolerance_pct: float = 3.0) -> dict:
    """The checks whose outcome changed."""
    words = {True: "works", False: "does not work", None: "skipped"}
    a, b = base["checks"], candidate["checks"]
    changed = [f"{name}: {words[a[name]['ok']]} -> {words[b[name]['ok']]}" for name in a if name in b and a[name]["ok"] != b[name]["ok"]]
    return {"warnings": report.changed_workload(base, candidate), "rows": [], "note": "; ".join(changed) or "the same checks work on both"}


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("url", help="base URL, e.g. http://127.0.0.1:8000")
    parser.add_argument("--reasoning-on", metavar="JSON", help="merged into a request to switch reasoning on")
    parser.add_argument("--reasoning-off", metavar="JSON", help="merged into a request to switch reasoning off")
    parser.add_argument("--context", type=int, default=0, help="also ask about the start of a prompt this long (tokens)")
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
    extra, on, off = (json.loads(text) if text else None for text in (args.extra_body, args.reasoning_on, args.reasoning_off))
    model = args.model or model_id(args.url)
    results = run(Checks(args.url, model, extra_body=extra, reasoning_on=on, reasoning_off=off, context=args.context,
                         longest=args.longest or engine.max_model_len(args.url)),
                  log=progress)
    summary = summarize(results, alive(args.url))
    finish(args, SCHEMA, began, model,
           {"extra_body": extra or {}, "reasoning_on": on, "reasoning_off": off, "context": args.context},
           {"summary": summary, "checks": results, "seconds": round(time.monotonic() - clock, 1)},
           {"passed": summary["passed"], "total": summary["total"], "not_working": summary["failed"]})
    return 0 if summary["server_alive"] else 1  # a missing feature is a finding, not a failed run
