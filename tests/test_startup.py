"""Timing a start: a small server that a shell command starts, late and not ready at first."""

import contextlib
import io
import json
import shlex
import socket
import sys
import tempfile
import time
import unittest
import urllib.request
from pathlib import Path
from unittest import mock

from sonar import __main__ as cli, startup

from .plain_server import PlainServer
from .test_any_engine import quietly

# Listens after ``late`` seconds and lists its model at once, but answers 503 until ``ready`` seconds later.
ENGINE = """
import json, sys, time
from http.server import BaseHTTPRequestHandler, HTTPServer
port, late, ready = int(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3])
time.sleep(late)
since = time.monotonic()
class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args): pass
    def send(self, status, data):
        self.send_response(status); self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data)
    def do_GET(self):
        self.send(200, json.dumps({"data": [{"id": "small"}]}).encode())
        if self.path == "/stop": self.server.done = True
    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        if time.monotonic() - since < ready: return self.send(503, b'{"error": {"message": "loading"}}')
        said = {"choices": [{"delta": {"content": "red"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 9, "completion_tokens": 1}}
        self.send(200, f"data: {json.dumps(said)}\\n\\ndata: [DONE]\\n\\n".encode())
server = HTTPServer(("127.0.0.1", port), Handler)
server.done, server.timeout, end = False, 0.2, time.monotonic() + 30
while not server.done and time.monotonic() < end: server.handle_request()
"""


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


class StartupTest(unittest.TestCase):
    def setUp(self):
        patch = mock.patch.object(startup, "POLL_S", 0.05)
        patch.start()
        self.addCleanup(patch.stop)
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.output = Path(folder.name) / "start.json"

    def test_the_clock_stops_at_the_first_token_and_not_at_the_model_list(self):
        port = free_port()
        url = f"http://127.0.0.1:{port}"
        start = shlex.join([sys.executable, "-c", ENGINE, str(port), "0.3", "0.8"])
        with mock.patch.object(startup, "uptimes", lambda nodes: [95.0, 120.5]):
            code, line = quietly("startup", url, "--start", start, "--node", "a", "--node", "b", "--output", str(self.output))
        self.assertEqual(urllib.request.urlopen(url + "/stop", timeout=5).status, 200)  # the server was left running
        made = json.loads(self.output.read_text())
        self.assertEqual((code, line["error"], made["test"], made["server"]["model"]), (0, None, "startup/1", "small"))
        self.assertGreaterEqual(made["summary"]["listed_s"], 0.3)
        self.assertGreaterEqual(made["summary"]["first_token_s"], made["summary"]["listed_s"] + 0.7)
        self.assertEqual((made["summary"]["up_s"], made["summary"]["restarted"]), ([95.0, 120.5], True))
        self.assertNotIn(sys.executable, self.output.read_text())  # the command stays out of the result

    def test_a_start_that_fails_or_never_answers_says_so(self):
        url = f"http://127.0.0.1:{free_port()}"
        for start, limit, why in (("exit 3", "30", "exit 3"), ("true", "0.3", "no answer within 0.3 seconds (nothing listened there)")):
            with self.subTest(start):
                began = time.monotonic()
                code, line = quietly("startup", url, "--start", start, "--limit", limit)
                self.assertEqual((code, line["first_token_s"], line["restarted"]), (1, None, None))
                self.assertIn(why, line["error"])
                self.assertLess(time.monotonic() - began, 5)

    def test_a_server_that_is_already_there_is_not_a_start(self):
        with PlainServer() as server, self.assertRaisesRegex(SystemExit, "already answers"):
            cli.main(["startup", server.url, "--start", "true"])

    def test_a_suite_keeps_the_start_it_ran_on(self):
        definition = self.output.with_name("suite.json")
        definition.write_text(json.dumps({"name": "one", "steps": [{"id": "c1", "command": "run", "args": {
            "concurrency": 1, "warmup": 0.1, "duration": 0.4, "batches": 2, "max_tokens": 4, "no_vllm": True}}]}))
        good = {"schema": "sonar-startup/1", "test": "startup/1", "workload": {},
                "summary": {"listed_s": 20.0, "first_token_s": 21.0, "up_s": [], "restarted": None, "error": None}}
        with PlainServer() as server:
            def measure(result: dict, folder: str) -> Path:
                self.output.write_text(json.dumps(result))
                out = self.output.with_name(folder)
                with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                    cli.main(["suite", server.url, "--suite", str(definition), "--out", str(out), "--startup", str(self.output)])
                return out
            for wrong in (good | {"summary": good["summary"] | {"error": "no answer"}}, {"schema": "sonar-run/1", "summary": {"error": None}}):
                with self.assertRaisesRegex(SystemExit, "not the result of a start that worked"):
                    measure(wrong, "wrong")
            one = measure(good, "one")
            two = measure(good | {"summary": good["summary"] | {"first_token_s": 42.0}}, "two")
        self.assertEqual(json.loads((one / "suite.json").read_text())["startup"], good)
        with contextlib.redirect_stdout(io.StringIO()) as shown:
            cli.main(["compare", str(one), str(two)])
        self.assertRegex(shown.getvalue(), r"== startup\n(.*\n)*.*until the first token, s.*21.*42")


if __name__ == "__main__":
    unittest.main()
