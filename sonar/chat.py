"""Plain chat requests, for servers that offer nothing beyond ``/v1/chat/completions``.

The vLLM adapter sizes documents with ``/tokenize`` and keeps prompts cold with a cache
salt. An engine that lacks either would fail such a test however fast it reads. Here:

- a prompt is sized from the ``prompt_tokens`` the server reports for a sample of it;
- a prompt is cold because it opens with a random line no server has seen;
- each reading is checked against what the server says it did: a prompt it cut short, or a
  "new" prompt it says it had cached, is an error and not a measurement.
"""

import json
import re
import urllib.error
import urllib.request
import uuid

from . import prompts
from .client import cached_tokens, server_words

# Every setting a server might otherwise fill in its own way.
SAMPLING = {"temperature": 0, "top_p": 1, "presence_penalty": 0, "frequency_penalty": 0}
# Source text runs from 3.4 to 4.6 characters a token, by file. Two samples of this many
# characters, the second of the resized text, size a document within about 5% (1.5% typically).
SAMPLE_CHARS = 48000
SAMPLE_PARTS = 96
SAMPLES = 2
# Aim this far short, so that few prompts run over a context limit of exactly their size.
MARGIN = 0.03
# The opening line of the sizing requests. A random one is a few tokens longer or shorter each
# time, which would give two engines slightly different text.
COUNTED = "0123456789abcdef" * 2
# A prompt further from its size than this was cut short, or counted wrongly.
SIZE_TOLERANCE = 0.10


class ChatError(RuntimeError):
    """A request failed, or its answer cannot be used; the message says why."""


def refused(error: str | None) -> bool:
    """Whether an error is the server declining the request as asked (too long, or an option it
    lacks), which is a limit of the engine and not a failure of it."""
    return bool(re.search(r"HTTP Error (400|413|422)\b|\Anot sent: ", error or ""))


def beyond(size: int, longest: int | None) -> str | None:
    """Why a prompt of ``size`` tokens need not be sent to an engine whose own settings allow
    ``longest``, or None. It counts as ``refused``: the engine would only have said the same."""
    if not longest or size * (1 - MARGIN) <= longest:
        return None
    return f"not sent: the engine takes at most {longest} tokens"


def turned_away(error: str | None) -> bool:
    """Whether an error is the server saying it has too much to do already (HTTP 429 or 503)."""
    return bool(re.search(r"HTTP Error (429|503)\b", error or ""))


def verdict(rows: list[dict]) -> dict:
    """What the ``error`` of each row says about a test: how many failed, or, when the server
    declined every request, that it does not support what the test needs."""
    errors = [row["error"] for row in rows if row["error"]]
    supported = not (errors and len(errors) == len(rows) and all(refused(error) for error in errors))
    return {"supported": supported, "failed": len(errors) if supported else 0, "first_error": errors[0] if errors else None}


def body(model: str, text: str, max_tokens: int, extra_body: dict | None = None, **changes) -> dict:
    return {"model": model, "messages": [{"role": "user", "content": text}], "max_tokens": max_tokens,
            **SAMPLING, **(extra_body or {}), **changes}


def post(base_url: str, payload: dict, *, path: str = "/v1/chat/completions", timeout: float = 900.0) -> dict:
    """One request answered whole. Raises ``ChatError`` with the server's own words."""
    request = urllib.request.Request(base_url.rstrip("/") + path, data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            answer = json.load(response)
    except urllib.error.HTTPError as error:
        raise ChatError(server_words(error)) from error
    except Exception as error:  # noqa: BLE001 - a dropped connection or a bad body, all the same here
        raise ChatError(f"{type(error).__name__}: {error}") from error
    if not isinstance(answer, dict) or answer.get("error"):
        raise ChatError(f"server: {str(answer.get('error') if isinstance(answer, dict) else answer)[:300]}")
    return answer


def reply(answer: dict) -> dict:
    """A whole answer's parts: reasoning and content apart, and the server's token counts."""
    try:
        choice = answer["choices"][0]
        message = choice["message"]
    except (KeyError, IndexError, TypeError) as error:
        raise ChatError("the answer holds no message") from error
    usage = answer.get("usage") or {}
    return {"content": message.get("content") or "",
            "reasoning": message.get("reasoning_content") or message.get("reasoning") or "",
            "finish_reason": choice.get("finish_reason"), "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"), "cached_tokens": cached_tokens(usage)}


def ask(base_url: str, model: str, text: str, max_tokens: int, extra_body: dict | None = None,
        timeout: float = 900.0, **changes) -> dict:
    return reply(post(base_url, body(model, text, max_tokens, extra_body, **changes), timeout=timeout))


def tool(name: str, description: str, **properties) -> dict:
    """A tool definition whose arguments are all required."""
    return {"type": "function", "function": {"name": name, "description": description, "parameters": {
        "type": "object", "properties": properties, "required": list(properties)}}}


def carry_out(message: dict, act) -> tuple[list[dict], list[dict]]:
    """Run a reply's tool calls with ``act(name, arguments)``: (the messages that answer them,
    what was done). ``act`` raises ``ValueError``, ``KeyError`` or ``TypeError`` for a call that
    makes no sense; the model is told, and the call is marked ``bad``."""
    answers, done = [], []
    for call in message.get("tool_calls") or []:
        name, args, bad = call["function"]["name"], call["function"].get("arguments") or "{}", False
        try:
            args = json.loads(args) if isinstance(args, str) else dict(args)
            said = act(name, args)
        except (ValueError, KeyError, TypeError) as error:
            said, bad = f"Error: this call cannot be carried out ({type(error).__name__}: {error})", True
        done.append({"tool": name, "args": args, "said": said, "bad": bad})
        answers.append({"role": "tool", "tool_call_id": call.get("id"), "content": said})
    return answers, done


def fresh() -> str:
    """An opening line no server has read before."""
    return uuid.uuid4().hex


def sample(text: str) -> str:
    """Whole lines from evenly spaced places in ``text``, ``SAMPLE_CHARS`` in all; all of a
    short text."""
    if len(text) <= SAMPLE_CHARS:
        return text
    parts, width = [], SAMPLE_CHARS // SAMPLE_PARTS
    for part in range(SAMPLE_PARTS):
        start = text.find("\n", part * (len(text) - width) // SAMPLE_PARTS) + 1
        end = text.rfind("\n", start, start + width) + 1
        parts.append(text[start:end if end > start else start + width])
    return "".join(parts)


class Sizer:
    """Builds real-text prompts of a given total size on a server without a tokenizer route."""

    def __init__(self, base_url: str, model: str, extra_body: dict | None = None, timeout: float = 900.0):
        self.base_url, self.model, self.extra_body, self.timeout = base_url, model, extra_body, timeout
        self.around: dict[str, int] = {}
        self.ratios: list[float] = []  # characters per token of the documents sized so far

    def count(self, text: str) -> int:
        """The prompt tokens the server reports for ``text`` sent as one chat message."""
        tokens = ask(self.base_url, self.model, text, 1, self.extra_body, self.timeout)["prompt_tokens"]
        if type(tokens) is not int or tokens <= 0:
            raise ChatError("the server does not report prompt_tokens, so a prompt cannot be sized")
        return tokens

    def document(self, size: int, seed: int, question: str) -> tuple[str, int]:
        """(text, spare): ``source_text`` cut so that a whole prompt, with its opening line, the
        question and the chat template, comes to about ``size`` tokens; and the tokens around
        the text, the most a server may rightly have seen before. The same tokenizer always
        gets the same text, so engines serving one model read the same document."""
        if question not in self.around:
            self.around[question] = self.count(prompt("", question, COUNTED))
        spare = self.around[question]
        wanted = round(size * (1 - MARGIN)) - spare
        if wanted < 1:
            raise ChatError(f"{size} tokens is too short: the chat template and question take {spare}")
        text = prompts.source_text(wanted, seed)
        for _ in range(SAMPLES):
            measured = sample(text)
            inside = self.count(prompt(measured, question, COUNTED)) - spare
            if inside < 1:
                raise ChatError("the server counted no tokens for the document, so a prompt cannot be sized")
            text = prompts.source_text(wanted, seed, chars_per_token=len(measured) / inside)
        self.ratios.append(len(measured) / inside)
        return text, spare

    def rough(self, size: int, seed: int) -> str:
        """A document of ``size`` tokens within about 20%, by the characters per token of those
        sized so far. It costs no request: for text whose length need not be exact."""
        ratio = sum(self.ratios) / len(self.ratios) if self.ratios else prompts.SOURCE_CHARS_PER_TOKEN
        return prompts.source_text(size, seed, chars_per_token=ratio)


def prompt(document: str, question: str, opening: str | None = None) -> str:
    """The opening line, the document and the question. Without ``opening`` the first line is
    random, so the prompt is new to every server."""
    return f"{opening or fresh()}\n{document}\n\n{question}"


def problem(record: dict, size: int, spare: int, *, cold: bool = True,
            tolerance: float = SIZE_TOLERANCE) -> str | None:
    """Why a timed reading of a prompt sized to ``size`` tokens does not count, or None."""
    tokens = record["prompt_tokens"]
    if record["error"]:
        return record["error"]
    if type(tokens) is not int:
        return "the server did not report prompt_tokens"
    if abs(tokens - size) > tolerance * size:
        return f"the server counted {tokens} tokens for a prompt sized to {size}"
    if cold and (record.get("cached_tokens") or 0) > spare:
        return f"the server reused {record['cached_tokens']} tokens of a prompt it had never been sent"
    return None
