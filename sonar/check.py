"""Runs a check written for one model, so that Sonar itself knows nothing about any model.

A check is a Python file with:

- ``TITLE``: what it looks for, in a few words;
- ``NOTE``: how to read the result, in a sentence or two;
- ``VERSION``: a whole number, raised whenever a change to the check could give another result;
- ``MODELS``: a regular expression; the check is skipped when the served model's names do not match;
- ``run(post, log)``: does the work. ``post(body)`` sends one chat completion for the served
  model and returns the server's whole answer, or raises ``chat.ChatError``; when the server is
  full it asks again. ``run`` returns
  ``{"passed": n, "total": n, ...}`` and may add ``rows`` with what it saw.

Checks kept with the engine page are in ``site/checks``. A check is code: run only files you trust.
"""

import argparse
import hashlib
import importlib.util
import json
import re
import time
import urllib.request
from pathlib import Path

from . import chat, report

SCHEMA = "sonar-check/1"


class CheckError(ValueError):
    """The file is not a check; the message says what it lacks."""


def load(name: str):
    """(module, SHA-256) of a check file, looked for here and then beside the package."""
    path = next((p for p in (Path(name), Path(__file__).resolve().parent.parent / name) if p.is_file()), None)
    if path is None:
        raise CheckError(f"{name}: no such file")
    spec = importlib.util.spec_from_file_location("sonar_check_" + re.sub(r"\W", "_", path.stem), path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    lacks = [key for key in ("TITLE", "NOTE", "VERSION", "MODELS", "run") if not hasattr(module, key)]
    if lacks:
        raise CheckError(f"{name}: a check needs {', '.join(lacks)}")
    return module, hashlib.sha256(path.read_bytes()).hexdigest()


def names(base_url: str, model: str) -> list[str]:
    """What the server calls the model: its id, and the path or repository it was loaded from."""
    try:
        with urllib.request.urlopen(base_url.rstrip("/") + "/v1/models", timeout=30) as response:
            entries = json.load(response).get("data") or []
    except (OSError, ValueError):
        entries = []
    return [model, *(str(entry[key]) for entry in entries for key in ("id", "root") if entry.get(key))]


def run(base_url: str, model: str, module, *, timeout: float = 900.0, patience: float = 120.0, log=lambda message: None) -> dict:
    if not any(re.search(module.MODELS, name, re.I) for name in names(base_url, model)):
        return {"applies": False, "passed": None, "total": 0}
    answered = [time.monotonic()]  # when the server last gave an answer

    def post(body: dict) -> dict:
        """The answer. A server that is full is asked again until nobody got one for ``patience`` seconds."""
        while True:
            try:
                answer = chat.post(base_url, {"model": model, **body}, timeout=timeout)
            except chat.ChatError as error:
                if not chat.turned_away(str(error)) or time.monotonic() - answered[0] > patience:
                    raise
                time.sleep(0.25)
            else:
                answered[0] = time.monotonic()
                return answer

    return {"applies": True, **module.run(post, log)}


def compare(base: dict, candidate: dict, *, tolerance_pct: float = 3.0) -> dict:
    a, b = (f"{r['summary']['passed']} of {r['summary']['total']}" for r in (base, candidate))
    return {"warnings": report.changed_workload(base, candidate), "rows": [],
            "note": report.changed_outcomes([(base["title"], a, b)], f"{base['title']}: {a} on both")}


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("url", help="base URL, e.g. http://127.0.0.1:8000")
    parser.add_argument("--file", required=True, help="the check, a Python file (it runs with your rights)")
    parser.add_argument("--model", help="model id (default: the server's first)")
    parser.add_argument("--label", help="name for tables")
    parser.add_argument("--output", help="write the result JSON here")
    parser.set_defaults(func=command)


def command(args: argparse.Namespace) -> int:
    from .__main__ import finish, model_id, progress, started  # the command line imports this module
    began, clock = started(), time.monotonic()
    try:
        module, digest = load(args.file)
    except CheckError as error:
        raise SystemExit(f"sonar check: {error}") from error
    model = args.model or model_id(args.url)
    try:
        result = run(args.url, model, module, log=progress)
    except chat.ChatError as error:
        raise SystemExit(f"sonar check: {error}") from error
    summary = {key: value for key, value in result.items() if key != "rows"}
    finish(args, SCHEMA, began, model, {"file": Path(args.file).name, "sha256": digest},
           {"title": module.TITLE, "note": module.NOTE, "summary": summary, "rows": result.get("rows") or [], "seconds": round(time.monotonic() - clock, 1)},
           {"title": module.TITLE, **summary}, part=f"{Path(args.file).stem}/{module.VERSION}")
    return 0
