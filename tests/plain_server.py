"""A fake engine that offers ``/v1/chat/completions`` and the model list, and no more unless told.

No tokenizer route, no cache salt, no metrics, no per-chunk usage. It counts four characters
as a token, remembers prompts by their longest common start, and takes time to read what it
has not cached. Each switch below is a way real engines have differed or misbehaved.
"""

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

TEMPLATE_TOKENS = 10
BLOCK = 64  # tokens: reuse is counted in whole blocks


class Server(ThreadingHTTPServer):
    request_queue_size = 128
    daemon_threads = True


class PlainServer:
    def __init__(self, *, reply=None, read_tps: float = 1e6, chunk_s: float = 0.002, counts_cache: bool = True,
                 cache: int = 1000, claims_cached: int = 0, reads_at_most: int | None = None, refuses_over: int | None = None, states: int | None = None,
                 dies_after: int | None = None, whole=None, model: str = "plain", scores: str | None = None, refuses=None,
                 places: int | None = None):
        self.reply = reply or (lambda body: "word " * body["max_tokens"])  # the text, a word a token
        self.whole = whole                  # answers a request in full: its message and finish reason
        self.model = model                  # its name in the model list
        self.scores = scores                # how it tells the log-probabilities of a prompt: echo or prompt_logprobs
        self.refuses = refuses              # why a request gets 400, or None: called with the body
        self.places = places                # answers 503 to more requests than this at once
        self.busy = 0
        self.read_tps, self.chunk_s = read_tps, chunk_s
        self.counts_cache = counts_cache    # report cached_tokens at all
        self.states = states                # the longest prompt its model list names
        self.cache = cache                  # prompts remembered, the oldest forgotten first
        self.claims_cached = claims_cached  # tokens said to be reused whatever happened
        self.reads_at_most = reads_at_most  # cuts longer prompts short without a word
        self.refuses_over = refuses_over    # answers 400 to longer prompts
        self.dies_after = dies_after        # requests served before every later one fails
        self.lock = threading.Lock()
        self.reading = threading.Lock()     # one prompt is read at a time, and streams wait
        self.prompts: list[str] = []
        self.bodies: list[dict] = []
        self.paths: list[str] = []
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def answer(self, status: int, value: dict) -> None:
                data = json.dumps(value).encode()
                self.send_response(status)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                fake.paths.append(self.path)
                if self.path != "/v1/models" or fake.dead():
                    return self.answer(404, {"error": "no such route"})
                return self.answer(200, {"data": [{"id": fake.model} | ({"max_model_len": fake.states} if fake.states else {})]})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                with fake.lock:
                    fake.paths.append(self.path)
                    fake.bodies.append(body)
                if fake.dead():
                    return self.answer(503, {"error": {"message": "engine stopped"}})
                if self.path == "/v1/completions" and fake.scores and fake.scores in body:
                    # A token is four characters, and a rarer first character is less likely.
                    words = [body["prompt"][i:i + 4] for i in range(0, len(body["prompt"]), 4)]
                    likely = [None, *(-(ord(word[0]) % 7) / 2 for word in words[1:])]
                    choice = ({"logprobs": {"token_logprobs": [*likely, -9.0]}} if fake.scores == "echo" else
                              {"prompt_logprobs": [value if value is None else {"5": {"logprob": value}} for value in likely]})
                    return self.answer(200, {"choices": [{"text": ".", **choice}], "usage": {"prompt_tokens": len(words)}})
                if self.path != "/v1/chat/completions":
                    return self.answer(404, {"error": "no such route"})
                with fake.lock:
                    if fake.places is not None and fake.busy >= fake.places:
                        full = True
                    else:
                        full, fake.busy = False, fake.busy + 1
                if full:
                    return self.answer(503, {"error": {"message": "engine busy"}})
                try:
                    self.reply(body)
                finally:
                    with fake.lock:
                        fake.busy -= 1

            def reply(self, body: dict) -> None:
                if fake.refuses and fake.refuses(body):
                    return self.answer(400, {"error": {"message": fake.refuses(body)}})
                text = json.dumps([[part.get("text", "picture") for part in m["content"]] if isinstance(m.get("content"), list) else m.get("content")
                                   for m in body["messages"]])
                tokens = TEMPLATE_TOKENS + len(text) // 4
                if fake.refuses_over and tokens > fake.refuses_over:
                    return self.answer(400, {"error": {"message": f"prompt has {tokens} tokens, the limit is {fake.refuses_over}"}})
                tokens = min(tokens, fake.reads_at_most or tokens)
                cached = fake.read(text, tokens)
                usage = {"prompt_tokens": tokens}
                if fake.counts_cache:
                    usage["prompt_tokens_details"] = {"cached_tokens": max(cached, fake.claims_cached)}
                if not body.get("stream"):
                    choice = fake.whole(body) if fake.whole else {"message": {"content": fake.reply(body)}, "finish_reason": "stop"}
                    written = len((choice["message"].get("content") or "").split())
                    return self.answer(200, {"choices": [choice], "usage": usage | {"completion_tokens": written}})
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                try:
                    self.stream(body, usage)
                except (BrokenPipeError, ConnectionResetError):  # the client stopped the stream
                    pass

            def send(self, event: dict) -> None:
                self.wfile.write(f"data: {json.dumps(event)}\n\n".encode())
                self.wfile.flush()

            def stream(self, body: dict, usage: dict) -> None:
                message = fake.whole(body)["message"] if fake.whole else {"content": fake.reply(body)}
                for index, call in enumerate(message.get("tool_calls") or []):
                    arguments = call["function"]["arguments"]
                    for number, piece in enumerate((arguments[:5], arguments[5:])):
                        self.send({"choices": [{"delta": {"tool_calls": [{"index": index, "function": {"arguments": piece}} | (
                            {"id": call["id"], "function": {"name": call["function"]["name"], "arguments": piece}}
                            if number == 0 else {})]}}]})
                words = (message.get("content") or "").split(" ")
                for number, word in enumerate(words):
                    time.sleep(fake.chunk_s)
                    with fake.reading:  # a prompt being read holds up every stream
                        pass
                    self.send({"choices": [{"delta": {"content": word + (" " if number + 1 < len(words) else "")}}]})
                self.send({"choices": [{"delta": {}, "finish_reason": "stop"}], "usage": usage | {"completion_tokens": len(words)}})
                self.wfile.write(b"data: [DONE]\n\n")

        self.server = Server(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def dead(self) -> bool:
        return self.dies_after is not None and len(self.bodies) > self.dies_after

    def read(self, text: str, tokens: int) -> int:
        """Reads a prompt; the tokens of it that were remembered."""
        def shared(other: str) -> int:
            low, high = 0, min(len(text), len(other))
            while low < high:
                middle = (low + high + 1) // 2
                low, high = (middle, high) if text[:middle] == other[:middle] else (low, middle - 1)
            return low
        with self.lock:
            cached = min(max((shared(p) for p in self.prompts), default=0) // 4 // BLOCK * BLOCK, tokens)
            self.prompts = [*(p for p in self.prompts if p != text), text][-self.cache:] if self.cache else []
        with self.reading:
            time.sleep((tokens - cached) / self.read_tps)
        return cached

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
