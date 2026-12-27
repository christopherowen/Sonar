"""Cold prefill: time to first token on real-text prompts of fixed sizes.

Each prompt is a long document (Python standard-library source from a fixed seed, so
every build reads the same text), sized by the server's tokenizer and sent with a fresh
cache salt, so nothing of it is cached. The rate is prompt tokens over time to first
token. Repeats go round the sizes in turn, so drift spreads over every size.

Without the vLLM adapter the same documents go out as plain chat (``chat``): sized from the
prompt tokens the server reports, cold because each opens with a new random line. A reading
fails when the server counts a different length or says it reused the prompt.

``replay`` sends each prompt a second time straight after the first: what a prompt costs
when the server has just read it.

A size the server refuses (HTTP 400, 413 or 422: past its context limit) is ``refused``, not
failed, and is not asked for again.
"""

import uuid

from . import chat, client, stats
from . import load as loads
from . import prompts

SCHEMA = "sonar-prefill/1"
QUESTION = "Summarize the document above in one sentence."
# Some servers stream nothing for a reply's first token, so a one-token reply shows no time.
PLAIN_OUTPUT_TOKENS = 8


def document(base_url: str, model: str, size: int, seed: int, vllm: bool) -> tuple[str, int | None]:
    """A document of about ``size`` tokens and its token count (rescaled once by the
    server's tokenizer when it has one)."""
    text = prompts.source_text(size, seed)
    counted = loads.token_count(base_url, model, text) if vllm else None
    if counted:
        text = prompts.source_text(size, seed, chars_per_token=len(text) / counted)
        counted = loads.token_count(base_url, model, text)
    return text, counted


class Requests:
    """Builds cold document requests, with the vLLM extras or as plain chat."""

    def __init__(self, base_url: str, model: str, *, vllm: bool = True, extra_body: dict | None = None):
        self.base_url, self.model, self.vllm, self.extra_body = base_url, model, vllm, extra_body or {}
        self.sizer = None if vllm else chat.Sizer(base_url, model, self.extra_body)

    def build(self, size: int, seed: int, max_tokens: int | None = None) -> dict:
        """``body`` to send, the document's ``counted`` tokens (None when only the reply can
        tell) and ``spare``, the tokens a plain server may rightly have seen before."""
        if self.sizer is not None:
            text, spare = self.sizer.document(size, seed, QUESTION)
            body = chat.body(self.model, chat.prompt(text, QUESTION), max_tokens or PLAIN_OUTPUT_TOKENS,
                             self.extra_body)
            return {"body": body, "size": size, "counted": None, "spare": spare}
        text, counted = document(self.base_url, self.model, size, seed, True)
        body = {"model": self.model, "messages": [{"role": "user", "content": f"{text}\n\n{QUESTION}"}],
                "max_tokens": max_tokens or 1, "temperature": 0, "cache_salt": uuid.uuid4().hex, **self.extra_body}
        return {"body": body, "size": size, "counted": counted, "spare": 0}

    def send(self, request: dict, *, cold: bool = True, **options) -> dict:
        record = client.stream_chat(self.base_url, request["body"], continuous_usage=self.vllm, **options)
        if self.sizer is not None:
            record["error"] = chat.problem(record, request["size"], request["spare"], cold=cold)
        return record


def run(base_url: str, model: str, sizes: list[int], *, repeats: int = 3, vllm: bool = True,
        extra_body: dict | None = None, replay: bool = False, log=lambda message: None) -> list[dict]:
    samples = []
    limits: set[int] = set()
    requests = Requests(base_url, model, vllm=vllm, extra_body=extra_body)
    for repeat in range(repeats):
        for index, size in enumerate(sizes):
            if size in limits:
                continue
            sample = {"size": size, "repeat": repeat, **_sample(requests, size, 1000 * repeat + index, replay)}
            samples.append(sample)
            if chat.refused(sample["error"]):
                limits.add(size)
            log(f"sonar: prefill {size} repeat {repeat + 1}/{repeats}: "
                + (f"{sample['tps']:.0f} tok/s" if sample["tps"] else f"failed ({sample['error']})")
                + (f", again in {sample['replay_ttft_s']:.2f} s" if sample.get("replay_ttft_s") else ""))
    return samples


def _sample(requests: Requests, size: int, seed: int, replay: bool) -> dict:
    timeout = max(900.0, size / 500)
    try:
        request = requests.build(size, seed)
    except chat.ChatError as error:
        return {"prompt_tokens": None, "ttft_s": None, "tps": None, "error": f"sizing the prompt: {error}"}
    record = requests.send(request, timeout=timeout)
    ttft = record["first"] - record["sent"] if record["first"] is not None else None
    tokens = record["prompt_tokens"] or request["counted"]
    ok = record["error"] is None and tokens and ttft
    sample = {"prompt_tokens": tokens, "cached_tokens": record.get("cached_tokens"), "ttft_s": ttft,
              "tps": tokens / ttft if ok else None, "error": record["error"]}
    if replay and ok:
        again = requests.send(request, cold=False, timeout=timeout)
        sample |= {"replay_ttft_s": None if again["error"] else again["first"] - again["sent"],
                   "replay_cached_tokens": again.get("cached_tokens"), "replay_error": again["error"]}
    return sample


def summarize(samples: list[dict]) -> list[dict]:
    rows = []
    for size in dict.fromkeys(s["size"] for s in samples):
        ok = [s for s in samples if s["size"] == size and s["tps"]]
        rows.append({"size": size, "prompt_tokens": ok[0]["prompt_tokens"] if ok else None,
                     "tps": stats.describe([s["tps"] for s in ok]), "samples": [round(s["tps"], 2) for s in ok],
                     "ttft_s": stats.describe([s["ttft_s"] for s in ok]),
                     "failed": sum(1 for s in samples if s["size"] == size and not s["tps"]
                                   and not chat.refused(s["error"]))})
        rows[-1]["refused"] = next((s["error"] for s in samples if s["size"] == size and chat.refused(s["error"])), None)
        # Whether the server's own counter says that nothing of these prompts was cached.
        rows[-1]["cold_reported"] = bool(ok) and all(type(s.get("cached_tokens")) is int for s in ok)
        again = [s for s in ok if s.get("replay_ttft_s") is not None]
        if any("replay_ttft_s" in s for s in ok):
            rows[-1] |= {"replay_ttft_s": stats.describe([s["replay_ttft_s"] for s in again]),
                         "replay_cached_tokens": [s["replay_cached_tokens"] for s in again],
                         "replay_failed": len(ok) - len(again)}
    return rows


def compare(base: list[dict], candidate: list[dict], *, tolerance_pct: float = 0.5) -> dict:
    """Size by size: prefill tok/s change with its Welch interval (higher is better)."""
    by_size = {row["size"]: row for row in base}
    rows, warnings = [], []
    for row in candidate:
        other = by_size.get(row["size"])
        if other is None:
            warnings.append(f"prefill {row['size']}: not in the base run")
            continue
        if other["prompt_tokens"] != row["prompt_tokens"]:
            warnings.append(f"prefill {row['size']}: {other['prompt_tokens']} vs {row['prompt_tokens']} prompt tokens")
        test = stats.welch(other["samples"], row["samples"])
        if test is None:
            continue
        rows.append({"metric": f"prefill {row['size']:,} tok/s", "base": other["tps"]["mean"],
                     "candidate": row["tps"]["mean"], "change_pct": test["change_pct"],
                     "ci95_pct": test["ci95_pct"],
                     "verdict": stats.verdict(test["change_pct"], test["ci95_pct"], True, tolerance_pct)})
    return {"warnings": warnings, "rows": rows}
