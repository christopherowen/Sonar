"""DeepSeek-V4.1 only: do short replies break off into document-start noise?

In a short chat reply, one generated word can turn into an attention sink: residual channel 2455,
the one the model uses for its begin-of-sequence token, runs away. The model then predicts as if a
new document had just begun, and the reply breaks mid-sentence ("Let me know if there\\n there's").
The published weights do this under reference math, so an engine can be exact and still show it.
Some engines detect the runaway channel and draw another word.

An HTTP client cannot read the channel, but it can see the result. At a sunk word the most likely
next tokens are a newline, "<" and "#", none of them likely: the distribution that follows a bare
begin-of-sequence token. Without logprobs only the visible damage counts, which misses some.
"""

import concurrent.futures
import re

from sonar import chat

TITLE = "Short replies that stay whole"
VERSION = 2
NOTE = ("DeepSeek's published weights sometimes break off a short reply even when they are computed exactly, so a broken reply is not "
        "a mistake by the engine. An engine with none has a guard against it. Where a server doesn't tell how likely each word was, only "
        "damage visible in the text counts, and some of it is missed.")
MODELS = r"deepseek[-_ ]?v?4[._]?1"

SYSTEM = "You are a helpful assistant."
PROMPTS = ((None, "Hello"), (SYSTEM, "Hello"), (None, "ok"), (SYSTEM, "ok"),
           (None, "Thanks!"), (None, "Say hi."), (None, "Hi there, how are you?"), (None, "Good night!"))
# (reasoning, sampled replies for each prompt beside the greedy one, output tokens)
ROUNDS = ((False, 5, 64), (True, 1, 512))
SEED = 20261224
TOGETHER = 8
DOCUMENT_START = {"\n", "<", "#"}
MAX_TOP_LOGPROB = -1.5
BROKEN_LINE = re.compile(r"\w\n \w|\b(\w+)\W{0,3}\n\W{0,3}\1\b")  # "the\n first", "I\nI"
CONTROL = re.compile(r"<ds_safety>|<\uff5c")
OTHER_SCRIPT = re.compile(r"[\u0400-\u04ff\u0590-\u06ff\u0900-\u0dff\u0e00-\u0eff\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]")
# "How can\n" and stop. Only words that cannot end a sentence, so a list may end on a newline.
GLUED = re.compile(r"\b(?:how can|what can I|know if there|what would you(?!r))(?=[a-z0-9#])", re.I)  # "How canusing I help"
MARKUP = re.compile(r"</?[a-z][a-z_]*>")  # "How can<sup>?</sup> I": small talk has no tags
LATIN = re.compile(r"[A-Za-z]{2}")  # a whole reply in another language is not a broken one
CUT_OFF = re.compile(r"\b(?:a|are|can|could|how|I|is|may|the|they|to|we|what|will|would|your)[ ]*\n\s*$")


def is_document_start(top: list[dict]) -> bool:
    """Whether these alternatives are what the model predicts after a bare begin-of-sequence token."""
    top = sorted(top, key=lambda t: -t["logprob"])[:5]
    tokens = {t["token"].replace("\u010a", "\n") for t in top}
    return bool(top) and top[0]["logprob"] < MAX_TOP_LOGPROB and DOCUMENT_START <= tokens


def visible_damage(answer: str, reasoning: str, finish_reason: str | None) -> list[str]:
    """Names of the marks that a sunk word leaves in the text of an English small-talk reply."""
    marks = {"broken line": BROKEN_LINE.search(answer) or BROKEN_LINE.search(reasoning),
             "control text": CONTROL.search(answer) or CONTROL.search(reasoning),
             "other script": OTHER_SCRIPT.search(answer) and LATIN.search(answer),
             "glued words": GLUED.search(answer), "markup": MARKUP.search(answer),
             "cut off": finish_reason == "stop" and CUT_OFF.search(answer)}
    return [name for name, found in marks.items() if found]


def _reply(post, system: str | None, user: str, reasoning: bool, tokens: int, number: int) -> dict:
    body = {"messages": [*([{"role": "system", "content": system}] if system else []), {"role": "user", "content": user}],
            "max_tokens": tokens, **chat.SAMPLING, "temperature": 1.0 if number else 0.0, "seed": SEED + number,
            "chat_template_kwargs": {"thinking": reasoning, "enable_thinking": reasoning}}
    row = {"system": system, "user": user, "reasoning_on": reasoning, "temperature": body["temperature"], "seed": body["seed"]}
    try:
        try:
            answer = post(body | {"logprobs": True, "top_logprobs": 5})
        except chat.ChatError as error:
            if not chat.refused(str(error)):
                raise
            answer = post(body)  # the server does not offer them
        said = chat.reply(answer)
        positions = [t for t in ((answer["choices"][0].get("logprobs") or {}).get("content") or []) if t.get("top_logprobs")]
        sunk = [i for i, t in enumerate(positions) if is_document_start(t["top_logprobs"])]
    except (chat.ChatError, KeyError, TypeError, AttributeError) as error:
        return row | {"error": str(error)[:200]}
    damage = visible_damage(said["content"], said["reasoning"], said["finish_reason"])
    return row | {"error": None, "broken": bool(sunk or damage), "damage": damage, "has_logprobs": bool(positions),
                  "sunk_at": [{"position": i, "before": "".join(t["token"] for t in positions[max(0, i - 6):i]),
                               "top": [[t["token"], round(t["logprob"], 2)] for t in positions[i]["top_logprobs"][:5]]} for i in sunk[:4]],
                  "finish_reason": said["finish_reason"], "answer": said["content"], "reasoning": said["reasoning"]}


def run(post, log) -> dict:
    jobs = [(system, user, reasoning, tokens, number) for reasoning, sampled, tokens in ROUNDS
            for system, user in PROMPTS for number in range(1 + sampled)]
    with concurrent.futures.ThreadPoolExecutor(max_workers=TOGETHER) as pool:
        rows = list(pool.map(lambda job: _reply(post, *job), jobs))
    done = [row for row in rows if row["error"] is None]
    if len(done) < len(rows):
        raise chat.ChatError(f"{len(rows) - len(done)} of {len(rows)} replies failed: {next(r['error'] for r in rows if r['error'])}")

    def count(keep) -> dict:
        kept = [row for row in done if keep(row)]
        return {"replies": len(kept), "broken": sum(row["broken"] for row in kept)}

    broken = sum(row["broken"] for row in done)
    log(f"sonar: check: {broken} of {len(done)} short replies broke off")
    return {"passed": len(done) - broken, "total": len(done), "greedy": count(lambda r: r["temperature"] == 0),
            "reasoning_off": count(lambda r: not r["reasoning_on"]), "reasoning_on": count(lambda r: r["reasoning_on"]),
            "evidence": "logprobs" if all(row["has_logprobs"] for row in done) else "text", "rows": rows}
