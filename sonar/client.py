"""One streamed chat request, timed chunk by chunk.

The record keeps every streamed chunk's arrival time with the request's cumulative output
tokens at that moment, so a measurement window can count exactly the tokens produced
inside it. Servers that report usage on every chunk (vLLM's ``continuous_usage_stats``)
give exact counts; otherwise the final count is spread over the chunks in order and the
record says so (``token_times: "approximate"``).
"""

import json
import os
import time
import urllib.error
import urllib.request

TIMEOUT_S = 900.0
# Which chunks count as output. "current": a chunk counts when it carries text or token ids,
# or (with per-chunk usage) when its cumulative count grew. "text-chunks": the earlier rule,
# only chunks carrying text, with the count read on them; select it to compare with records
# a text-chunk collector wrote, so both sides time their streams the same way.
STREAM_POLICY_ENV = "SONAR_STREAM_COLLECTOR"
STREAM_POLICIES = ("current", "text-chunks")
TEXT_CHUNKS = "text-chunks"


def stream_policy() -> str:
    policy = os.environ.get(STREAM_POLICY_ENV, "current")
    if policy not in STREAM_POLICIES:
        raise ValueError(f"unsupported stream collector policy: {policy} ({', '.join(STREAM_POLICIES)})")
    return policy


def server_words(error: urllib.error.HTTPError) -> str:
    """An HTTP error with the start of what the server said about it."""
    try:
        said = " ".join(error.read(2000).decode("utf-8", errors="replace").split())[:300]
    except OSError:
        said = ""
    return f"{type(error).__name__}: {error}" + (f": {said}" if said else "")


def cached_tokens(usage: dict | None) -> int | None:
    """Prompt tokens the server says it reused, or None when it does not say."""
    usage = usage or {}
    count = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    return usage.get("cached_tokens") if count is None else count


def stream_chat(base_url: str, payload: dict, *, continuous_usage: bool = False,
                timeout: float = TIMEOUT_S, clock=time.monotonic, stop=None, on_first=None,
                keep_text: bool = False) -> dict:
    """Send ``payload`` to ``base_url``/v1/chat/completions as a stream and time it.

    Returns a record: ``sent``, ``first`` (first chunk carrying output), ``end`` (clock
    readings), ``events`` ([time, cumulative output tokens] per output chunk),
    ``prompt_tokens``, ``completion_tokens``, ``finish_reason``, ``token_times`` and
    ``error`` (None when the request completed), and ``cached_tokens`` when the server
    reports the prompt tokens it reused. A set ``stop`` event (threading.Event) ends the stream at its next
    chunk and closes the connection, which aborts the request; the record then has
    ``stopped`` true and no error. ``on_first`` is called at the first chunk carrying
    output. ``keep_text`` also records the ``reasoning`` and the ``content``."""
    legacy = stream_policy() == TEXT_CHUNKS
    options = {"include_usage": True}
    if continuous_usage:
        options["continuous_usage_stats"] = True
    body = dict(payload, stream=True, stream_options=options)
    request = urllib.request.Request(
        base_url.rstrip("/") + "/v1/chat/completions", data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"}, method="POST")
    record = {"sent": clock(), "first": None, "end": None, "events": [],
              "prompt_tokens": None, "completion_tokens": None, "finish_reason": None,
              "token_times": "exact", "error": None}
    text: dict[str, list[str]] = {"content": [], "reasoning": []}
    counted = True  # every output chunk so far carried a cumulative count
    prev_tokens = 0
    usage: dict = {}
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            for raw in response:
                if stop is not None and stop.is_set():
                    record["stopped"] = True
                    break
                line = raw.decode("utf-8", errors="replace").strip()
                if not line.startswith("data: "):
                    continue
                if line == "data: [DONE]":
                    break
                event = json.loads(line[6:])
                now = clock()
                if event.get("error"):  # a server error sent inside the stream (HTTP 200)
                    detail = event["error"]
                    record["error"] = "server: " + (detail.get("message") if isinstance(detail, dict) else str(detail))[:300]
                    break
                usage = event.get("usage") or usage
                tokens = None if legacy else (event.get("usage") or {}).get("completion_tokens")
                emitted = False
                for choice in event.get("choices") or []:
                    record["finish_reason"] = choice.get("finish_reason") or record["finish_reason"]
                    delta = choice.get("delta") or {}
                    for key in ("content", "reasoning_content", "reasoning"):
                        if isinstance(delta.get(key), str) and delta[key]:
                            emitted = True
                            if keep_text:
                                text["content" if key == "content" else "reasoning"].append(delta[key])
                    if not legacy and choice.get("token_ids"):
                        emitted = True
                progressed = (not legacy and continuous_usage and counted
                              and tokens is not None and tokens > prev_tokens)
                if not emitted and not progressed:
                    continue
                if record["first"] is None:
                    record["first"] = now
                    if on_first is not None:
                        on_first()
                if legacy:
                    tokens = (event.get("usage") or {}).get("completion_tokens")
                if tokens is None:
                    counted = False
                else:
                    prev_tokens = tokens
                record["events"].append([now, tokens])
    except urllib.error.HTTPError as exception:
        record["error"] = server_words(exception)
    except Exception as exception:  # noqa: BLE001 - every failure belongs in the record
        record["error"] = f"{type(exception).__name__}: {exception}"
    record["end"] = clock()
    record["prompt_tokens"] = usage.get("prompt_tokens")
    if cached_tokens(usage) is not None:
        record["cached_tokens"] = cached_tokens(usage)
    record["completion_tokens"] = usage.get("completion_tokens")
    if keep_text:
        record.update({key: "".join(parts) for key, parts in text.items()})
    if record["error"] is None and record["first"] is None:
        record["error"] = "no output"
    events = record["events"]
    if events and not counted:
        record["token_times"] = "approximate"
        total = record["completion_tokens"] or len(events)
        for index, event in enumerate(events):
            event[1] = round(total * (index + 1) / len(events))
    return record


def tokens_at(record: dict, moment: float) -> int:
    """Output tokens the request had produced by ``moment`` (0 before its first chunk)."""
    produced = 0
    for at, cumulative in record["events"]:
        if at > moment:
            break
        produced = cumulative or produced
    return produced
