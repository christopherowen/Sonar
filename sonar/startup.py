"""How long an engine takes to start: from its start command to the first token of its first answer.

A server that lists its model may not be able to answer yet. Some open their port first and load the
model behind it, and some finish their preparations at the first request. So ``listed_s`` is noted,
but the clock stops at the first token of a short answer (``first_token_s``).

The caller gives the command that starts the engine, as its own guide says, since only the caller
knows it. It may return at once, return when the server is up, or be the server and stay. It is run
by a shell on this machine and is not kept in the result; nor is any machine's name.

What was in memory decides much of the time. After a restart of the machine nothing is, so that is
the start to compare. ``--node`` notes how long each machine had been up. One-time work (converting
the weights, compiling kernels) belongs to setting an engine up: start it once before the start that
counts.
"""

import argparse
import concurrent.futures
import http.client
import json
import subprocess
import time
import urllib.error
import urllib.request

from . import chat, client, report

SCHEMA = "sonar-startup/1"
QUESTION = "Name three colours."
MAX_TOKENS = 16
POLL_S = 0.5     # between two looks at a server that isn't there yet
LOOK_S = 2.0     # the longest one look may take
RESTARTED_S = 1800.0  # a machine up for less than this when the engine started counts as just restarted


def listed(base_url: str) -> str | None:
    """The first model the server lists, or None while it lists none."""
    try:
        with urllib.request.urlopen(base_url.rstrip("/") + "/v1/models", timeout=LOOK_S) as response:
            return json.load(response)["data"][0]["id"]
    except (OSError, http.client.HTTPException, ValueError, LookupError, TypeError):
        return None


def occupied(base_url: str) -> bool:
    """Whether a server is there already, even one that isn't ready."""
    try:
        urllib.request.urlopen(base_url.rstrip("/") + "/v1/models", timeout=LOOK_S).close()
        return True
    except urllib.error.HTTPError:
        return True
    except (OSError, http.client.HTTPException):
        return False


def uptimes(nodes: list[str]) -> list[float | None]:
    """How many seconds each machine has been up; None for one that doesn't say."""
    def one(node: str) -> float | None:
        command = ["cat", "/proc/uptime"]
        if node != "local":
            command = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", node, " ".join(command)]
        try:
            done = subprocess.run(command, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=30)
            return float(done.stdout.split()[0])
        except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
            return None

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, len(nodes))) as pool:
        return list(pool.map(one, nodes))


def run(base_url: str, start: str, *, limit_s: float = 7200.0, model: str | None = None,
        extra_body: dict | None = None, log=lambda message: None) -> dict:
    """Run ``start`` and time it. The command is left alone afterwards: it may be the server."""
    began = time.monotonic()
    process = subprocess.Popen(start, shell=True, stdin=subprocess.DEVNULL, stdout=2, start_new_session=True)
    out = {"model": model, "listed_s": None, "first_token_s": None, "error": None}
    said = "nothing listened there"
    while True:
        if process.poll():
            return out | {"error": f"the start command failed (exit {process.returncode})"}
        left = began + limit_s - time.monotonic()
        if left <= 0:
            return out | {"error": f"no answer within {limit_s:g} seconds ({said})"}
        if name := listed(base_url):
            if out["listed_s"] is None:
                out |= {"model": model or name, "listed_s": round(time.monotonic() - began, 2)}
                log(f"sonar: startup: the model is listed after {out['listed_s']:.1f} s")
            record = client.stream_chat(base_url, chat.body(out["model"], QUESTION, MAX_TOKENS, extra_body), timeout=left)
            if record["first"] is not None and not record["error"]:
                return out | {"first_token_s": round(record["first"] - began, 2)}
            said = record["error"] or "an empty answer"
            if chat.refused(record["error"]):
                return out | {"error": said}
        time.sleep(POLL_S)


def compare(base: dict, candidate: dict, *, tolerance_pct: float = 3.0) -> dict:
    warnings = report.changed_workload(base, candidate)
    if base["summary"]["restarted"] != candidate["summary"]["restarted"]:
        warnings.append("only one of the two starts came right after the machine was restarted")
    return {"warnings": warnings, "rows": report.sampled_rows(
        [(name, [base["summary"][key]], [candidate["summary"][key]], False) for name, key in (
            ("until the model is listed, s", "listed_s"), ("until the first token, s", "first_token_s"))], tolerance_pct)}


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("url", help="base URL the engine will serve, e.g. http://127.0.0.1:8000; nothing may be there yet")
    parser.add_argument("--start", required=True, metavar="COMMAND", help="the shell command that starts the engine, run here")
    parser.add_argument("--node", action="append", default=[], metavar="MACHINE",
                        help="note how long this machine has been up, 'local' or an ssh name (repeat for each one)")
    parser.add_argument("--limit", type=float, default=7200.0, help="give up after this many seconds")
    parser.add_argument("--extra-body", help="JSON merged into the request body")
    parser.add_argument("--model", help="model id (default: the server's first)")
    parser.add_argument("--label", help="name for tables")
    parser.add_argument("--output", help="write the result JSON here")
    parser.set_defaults(func=command)


def command(args: argparse.Namespace) -> int:
    from .__main__ import finish, progress, started  # the command line imports this module
    if occupied(args.url):
        raise SystemExit(f"sonar startup: a server already answers at {args.url}; stop it first")
    extra = json.loads(args.extra_body) if args.extra_body else {}
    up = uptimes(args.node)
    if None in up:
        progress(f"sonar: startup: machine {up.index(None) + 1} of {len(up)} doesn't say how long it has been up")
    began = started()
    found = run(args.url, args.start, limit_s=args.limit, model=args.model, extra_body=extra, log=progress)
    model = found.pop("model")
    summary = found | {"up_s": up, "restarted": max(up) < RESTARTED_S if up and None not in up else None}
    finish(args, SCHEMA, began, model, {"question": QUESTION, "max_tokens": MAX_TOKENS, "extra_body": extra},
           {"summary": summary}, summary)
    return 1 if found["error"] else 0
