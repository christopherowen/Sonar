"""The engine page: a static web page that sets engines serving one model side by side.

``sonar site build`` writes one self-contained HTML file from data kept beside it:

- ``engines.json``: the engines that qualify, why, the setups each one runs on, and its current version;
- ``lineups/ID/lineup.json``: one set of conditions (hardware, client, date), and
- ``lineups/ID/RUN/``: the folder ``sonar suite`` wrote for one start of an engine in them. The
  build works out every figure from these files; runs of one version are its starts;
- ``lineups/ID/*.json``: records of results that aren't Sonar's own runs;
- ``traces/*.json``: one forward pass of an engine on every Spark (``sonar trace``).

A chart only ever draws one line-up, so every point on it shares the hardware, the client
and the prompts. A record measured on an unreleased build (``released`` false) is left out
unless the page is built with ``--private``. ``sonar site versions`` refreshes the current
versions from GitHub; ``sonar site import`` makes a record from a SparkModelBench Protocol 5 result.
"""

import argparse
import base64
import datetime
import gzip
import hashlib
import json
import math
import os
import re
import statistics
import sys
import urllib.request
from pathlib import Path

from . import inside, trace as passes, versions
from .machines import NEEDED

ENGINES = "sonar-site-engines/2"
LINEUP = "sonar-site-lineup/1"
RECORD = "sonar-site-record/1"
RUN = "sonar-suite/1"
TRACE = passes.SCHEMA
PAGE = Path(__file__).resolve().parent / "page"
SLOTS = 16  # eight colours, each with a round mark and then with a diamond: an engine keeps its own
PROTOCOL5 = ("burst", "decode", "prefill", "arrivals", "returning", "nll", "api")
# What each part of the page answers, and the tests that answer it (from both kinds of session).
CATEGORIES = (
    ("correctness", "Correctness", "Does it compute the model faithfully?", ("nll", "score", "repeat", "check")),
    ("agents", "Agents and computer use", "Can it finish a job with tools and screens?", ("agents", "computer")),
    ("pacing", "Pacing and smoothness", "Does text keep flowing while other requests arrive?", ("mixed", "interrupt", "arrivals")),
    ("concurrency", "Concurrency and throughput", "How fast is it, for one person and for many?",
     ("steady", "burst", "decode", "rewrite", "sessions")),
    ("context", "Long prompts", "Can it read, search and remember very long prompts?", ("prefill", "recall", "returning")),
    ("api", "API features", "Do the parts of the API that apps rely on work?", ("api",)),
    ("startup", "Startup", "How soon can it answer after a start?", ("startup",)),
    ("energy", "Energy", "What does the speed cost in power?", ("energy",)),
)
# The setups the page keeps apart: how many Sparks, and how they are cabled.
SHAPES = (("tp1", "TP1", 1, "One Spark"), ("tp2", "TP2", 2, "Two Sparks"),
          ("tp3-triangle", "TP3-triangle", 3, "Three Sparks, each cabled to the other two"),
          ("tp4-ring", "TP4-ring", 4, "Four Sparks cabled in a ring, without a switch"),
          ("tp6-switched", "TP6-switched", 6, "Six Sparks on a switch"), ("tp8-switched", "TP8-switched", 8, "Eight Sparks on a switch"))
METRICS = tuple(metric for _, _, _, metrics in CATEGORIES for metric in metrics)
SUITE = tuple(metric for metric in METRICS if metric not in ("nll", "arrivals", "burst", "decode"))
SPARKS = {shape: count for shape, _, count, _ in SHAPES}
_ID = re.compile(r"[a-z0-9][a-z0-9-]*\Z")
_MARK = re.compile(r"/\*SONAR:(STYLE|DATA|SCRIPT)\*/")
# What a run's files must not say once they are public: a home folder, a private address, or a server by its name.
_OWN = re.compile(r"""/(?:home|Users)/[^/"\s]+|\b(?:10\.\d+|192\.168|172\.(?:1[6-9]|2\d|3[01])|100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7]))\.\d+\.\d+\b"""
                  r"""|(?<="url": ")https?://(?!127\.0\.0\.1[:/"]|localhost[:/"]|\[::1\])[^"]+""")


class SiteError(ValueError):
    """The page's data is wrong; the message names the file and what to change."""


def _setups_from_counts(old: dict) -> dict:
    """``sonar-site-engines/1`` listed numbers of Sparks; 2 lists setups, each with its source."""
    engines = [{key: value for key, value in engine.items() if key not in ("runs_on", "sparks", "kv", "evidence")} | {
        "setups": {shape: engine["url"] for shape, count in SPARKS.items() if count in engine["runs_on"]},
        "weights": {"text": engine.get("weights") or "Published values", "source": engine["url"]},
        "math": {"text": engine["evidence"], "source": engine["url"]}} for engine in old["engines"]]
    return {key: value for key, value in old.items() if key != "excluded"} | {"schema": "sonar-site-engines/2", "engines": engines}


versions.UPGRADES["sonar-site-engines/1"] = _setups_from_counts


def _read(path: Path, schema: str) -> dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise SiteError(f"{path}: {error}") from error
    try:
        return versions.upgrade(value, schema)
    except versions.VersionError as error:
        raise SiteError(f"{path}: {error}") from error


def _need(value: dict, keys: tuple, where) -> None:
    missing = [key for key in keys if value.get(key) in (None, "")]
    if missing:
        raise SiteError(f"{where}: missing {', '.join(missing)}")


def _numbers(value, where) -> None:
    """Every number on the page is finite and not negative."""
    if isinstance(value, dict):
        for key, item in value.items():
            _numbers(item, f"{where}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _numbers(item, f"{where}[{index}]")
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        if not math.isfinite(value) or value < 0:
            raise SiteError(f"{where}: {value} is not a measurement")


def step_test(result: dict, step: dict) -> str:
    """Which test a suite's step was, settings and all: its version, and a short hash of what else
    decides the figure. Two figures belong on one chart when these are the same."""
    settings: dict = {"record": versions.test("record"), "command": step["command"], "args": step.get("args") or {}}
    if step["command"] == "check":  # the check's own name and version are in the result; where it lies is not
        settings["args"] = {key: value for key, value in settings["args"].items() if key != "file"}
    if step["command"] == "score":  # its code passage comes from the client's own Python
        settings["texts"] = {name: part["sha256"] for name, part in (result.get("parts") or {}).items()}
    return f"{versions.of(result)} {hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:8]}"


def comparable(a: dict, b: dict) -> bool:
    """Whether two records' figures for one metric answer the same question: they have a step in
    common, and each such step was the same test. A step only one of them has does no harm."""
    shared = a.keys() & b.keys()
    return bool(shared) and all(a[step] == b[step] for step in shared)


def settle(records: list[dict], date: str) -> None:
    """Leave each metric with the records that can stand on one chart. Where records were measured
    with different forms of a test, the form most of them share stays, or the newest of those."""
    when = lambda record: max(record.get("started_utc") or [date])
    for metric in {metric for record in records for metric in record["metrics"]}:
        have = sorted((record for record in records if metric in record["metrics"]), key=when, reverse=True)
        best: list[dict] = []
        for first in have:
            group = [first]
            for record in have:
                if record is not first and all(comparable(record["tests"][metric], other["tests"][metric]) for other in group):
                    group.append(record)
            if len(group) > len(best):
                best = group
        for record in have:
            if not any(record is kept for kept in best):
                del record["metrics"][metric]
                record["missing"] = (record.get("missing") or {}) | {
                    metric: "It was measured with another version of this test than the others here, so it can’t be compared."}


def load_engines(root: Path) -> dict:
    path = root / "engines.json"
    registry = _read(path, ENGINES)
    _need(registry, ("model", "rules", "engines"), path)
    seen, slots = set(), set()
    for engine in registry["engines"]:
        _need(engine, ("id", "name", "url", "slot", "current", "setups", "weights", "math"), f"{path}: {engine.get('id')}")
        if not _ID.match(engine["id"]) or engine["id"] in seen:
            raise SiteError(f"{path}: engine id {engine['id']!r} is not a unique slug")
        if engine["slot"] not in range(1, SLOTS + 1) or engine["slot"] in slots:
            raise SiteError(f"{path}: {engine['id']}: slot {engine['slot']} is taken or not in 1-{SLOTS}")
        _need(engine["current"], ("version", "checked"), f"{path}: {engine['id']}.current")
        if not set(engine["setups"]) <= set(SPARKS):
            raise SiteError(f"{path}: {engine['id']}: setups are {', '.join(SPARKS)}")
        for name, source in (*engine["setups"].items(), *((part, engine[part].get("source")) for part in ("weights", "math"))):
            if not str(source).startswith("https://"):
                raise SiteError(f"{path}: {engine['id']}: {name} needs a link to the page that shows it")
        seen.add(engine["id"])
        slots.add(engine["slot"])
    return registry


def _known(engine: str, shape: str, setups: dict, where) -> None:
    if engine not in setups:
        raise SiteError(f"{where}: engine {engine!r} is not in engines.json")
    if shape not in setups[engine]:
        raise SiteError(f"{where}: engines.json doesn't list {shape} among the setups {engine} runs on")


def _machines(record: dict, shape: str, where) -> None:
    """The record says what each Spark was. Protocol 5 results never did, so only those may lack it."""
    machines = record.get("machines")
    if machines is None and not record.get("suite"):
        return
    if len(machines or ()) != SPARKS[shape]:
        raise SiteError(f"{where}: describes {len(machines or ())} machines on {shape}; run the suite with --node for every Spark")
    for number, machine in enumerate(machines, 1):
        _need(machine, NEEDED, f"{where}: machine {number}")


def _numbered(version: str) -> list[int]:
    return [int(number) for number in re.findall(r"\d+", version)]


def _ages(records: list[dict], current: str) -> None:
    """Number one engine's versions, the newest 0: the page draws each in its own style and
    shows the newest first. The engine's current version is always the newest."""
    order = sorted({record["version"] for record in records}, key=lambda version: (_same_version(version, current), _numbered(version)), reverse=True)
    for record in records:
        record["age"] = order.index(record["version"])


def described(*, engine: str | None, version: str | None, seats: int | None, machines: list, released: bool = True,
              weights: str | None = None, missing: list[str] = ()) -> dict | None:
    """What the page needs to know about a run that no test can tell, checked before the first step.
    ``sonar suite`` keeps it in ``suite.json`` as ``build``. None: the run isn't for the page."""
    if engine is None:
        if version or weights or missing or not released:
            raise SiteError("--engine-version, --unreleased, --weights and --missing describe a run for the engine page; name its --engine too")
        return None
    if lacking := [option for option, value in (("--engine-version", version), ("--seats", seats), ("--node", machines)) if not value]:
        raise SiteError(f"a run for the engine page also needs {', '.join(lacking)}")
    if not _ID.match(engine):
        raise SiteError(f"--engine takes the engine's id in engines.json, not {engine!r}")
    build = {"engine": engine, "version": version, "released": released, "seats": seats}
    return build | ({"weights": weights} if weights else {}) | ({"missing": _reasons(missing)} if missing else {})


def _reasons(items: list[str]) -> dict[str, str]:
    reasons = {}
    for item in items:
        name, _, reason = item.partition("=")
        if name not in METRICS or not reason.strip():
            raise SiteError(f"--missing takes NAME=REASON, NAME one of {', '.join(METRICS)}")
        reasons[name] = reason.strip()
    return reasons


def _records(folders: list[Path]) -> tuple[list[tuple[Path, dict]], bool]:
    """A line-up's records, each with where it comes from: one for every build whose runs lie in
    ``folders``, and those kept as files. Also whether there are any runs."""
    builds: dict[tuple[str, str], list[tuple[str, Path]]] = {}
    for path in (path for folder in folders for path in sorted(folder.glob("*/suite.json"))):
        index = _read(path, RUN)
        build = index.get("build") or {}
        _need(build, ("engine", "version", "seats"), f"{path}: build (sonar suite --engine)")
        builds.setdefault((build["engine"], _plain(build["version"])), []).append((index["started_utc"], path.parent))
    records = [(starts[0][1], from_runs([folder for _, folder in starts])) for starts in map(sorted, builds.values())]
    files = [file for folder in folders for file in sorted(folder.glob("*.json")) if file.name != "lineup.json"]
    return records + [(file, _read(file, RECORD)) for file in files], bool(builds)


def _fit_to_publish(folder: Path) -> None:
    """A run in the page's own folder is public with it, so none of its files may name whose machine it was."""
    for file in sorted(folder.glob("*/*")):
        opened = gzip.open if file.suffix == ".gz" else open
        with opened(file, "rt", encoding="utf-8") as stream:
            if found := _OWN.search(stream.read()):
                raise SiteError(f"{file}: says {found.group()!r}, which would be public; replace it, or keep the run outside and pass its folder with --extra")


def load_lineups(root: Path, setups: dict, extra: Path | None = None) -> list[dict]:
    """Every line-up with its records, newest first. ``setups`` are each engine's. ``extra`` is a second
    lineups folder (runs and records kept out of the repository) merged into the first by line-up id."""
    lineups = []
    for path in sorted((root / "lineups").glob("*/lineup.json")):
        lineup = _read(path, LINEUP)
        _need(lineup, ("title", "date", "shape", "hardware", "client", "runs", "source"), path)
        if lineup["shape"] not in SPARKS:
            raise SiteError(f"{path}: shape must be one of {', '.join(SPARKS)}")
        lineup["id"] = path.parent.name
        _fit_to_publish(path.parent)
        records, runs = _records([path.parent] + ([extra / path.parent.name] if extra else []))
        # Runs say themselves which tests their suite has; a record from elsewhere is held to a full list.
        expected = lineup.setdefault("metrics", [metric for metric in METRICS if any(metric in record["metrics"] or metric in record["missing"]
                                                                                     for _, record in records)] if runs else list(PROTOCOL5))
        if set(expected) - set(METRICS):
            raise SiteError(f"{path}: unknown metrics {', '.join(sorted(set(expected) - set(METRICS)))}")
        lineup["records"] = []
        for file, record in records:
            _need(record, ("engine", "version", "seats", "metrics", "tests"), file)
            _known(record["engine"], lineup["shape"], setups, file)
            if any(r["engine"] == record["engine"] and _same_version(r["version"], record["version"]) for r in lineup["records"]):
                raise SiteError(f"{file}: a second record of {record['engine']} {record['version']} in {lineup['id']}")
            _machines(record, lineup["shape"], file)
            if not isinstance(record.get("released"), bool):
                raise SiteError(f"{file}: say whether the build is released (true or false)")
            unknown = set(record["metrics"]) | set(record.get("missing") or {})
            if unknown - set(expected):
                raise SiteError(f"{file}: unknown metrics {', '.join(sorted(unknown - set(expected)))}")
            for metric in expected:
                if metric not in unknown:
                    raise SiteError(f"{file}: {metric} has neither a measurement nor a reason under 'missing'")
            _numbers(record["metrics"], f"{file}: metrics")
            unnamed = [metric for metric in record["metrics"] if not record["tests"].get(metric)]
            if unnamed:
                raise SiteError(f"{file}: 'tests' doesn't say which version of the test gave {', '.join(sorted(unnamed))}")
            if len({r["power_scope"] for r in [*lineup["records"], record] if r.get("power_scope")}) > 1:
                raise SiteError(f"{file}: measured with another kind of power reading than the rest of {lineup['id']}")
            lineup["records"].append(record)
        lineups.append(lineup)
    return sorted(lineups, key=lambda item: (item["date"], item["id"]), reverse=True)


def load_traces(root: Path, setups: dict, extra: Path | None = None) -> list[dict]:
    """Every recorded pass. The kernels go into the page compressed: a prompt being read has
    tens of thousands, and only the passes someone looks at are unpacked."""
    kernels = root / "traces" / "kernels.json"
    lists = json.loads(kernels.read_text(encoding="utf-8")) if kernels.is_file() else {}
    traces, seen = [], set()
    for path in (file for folder in (root, extra) if folder for file in sorted((folder / "traces").glob("*.json")) if file.name != "kernels.json"):
        trace = _read(path, TRACE)
        _need(trace, ("engine", "version", "shape", "what", "names", "sparks", "length_us"), path)
        _known(trace["engine"], trace["shape"], setups, path)
        if versions.of(trace) != versions.test("trace") or trace.get("kernels_sha256") != passes.rules_digest(lists.get(trace["engine"]) or {}):
            raise SiteError(f"{path}: cut by an older Sonar or sorted by an older traces/kernels.json; cut it again with sonar trace --from-raw")
        if len(trace["sparks"]) != SPARKS[trace["shape"]]:
            raise SiteError(f"{path}: {len(trace['sparks'])} Sparks recorded on {trace['shape']}")
        if not isinstance(trace.get("released"), bool):
            raise SiteError(f"{path}: say whether the build is released (true or false)")
        if any(name not in range(len(trace["names"])) or min(event) < 0
               for spark in trace["sparks"] for event in spark["events"] for name in event[2:3]):
            raise SiteError(f"{path}: an event has no name or a negative time")
        kind = f"write-{trace['streams']}" if trace["what"] == "write" else f"read-{trace['tokens']}"
        if (trace["shape"], trace["engine"], trace["version"], kind) in seen:
            raise SiteError(f"{path}: a second {kind} pass of {trace['engine']} {trace['version']} on {trace['shape']}")
        seen.add((trace["shape"], trace["engine"], trace["version"], kind))
        _machines(trace, trace["shape"], path)
        # A layer adds to a pass. One this Sonar can't read is left off, and the pass still stands.
        trace["layers"] = [layer for layer in trace.get("layers") or [] if layer.get("layer") == inside.LAYER]
        if any(len(event) > 4 and event[4] not in range(len(trace["layers"][0]["kernels"]))
               for spark in trace["sparks"] for event in spark["events"] if trace["layers"]):
            raise SiteError(f"{path}: an event points at a kernel its layer doesn't have")
        packed = gzip.compress(json.dumps({key: trace.pop(key) for key in ("names", "sparks", "phases", "layers") if key in trace},
                                          separators=(",", ":")).encode(), mtime=0)
        traces.append({key: value for key, value in trace.items() if key not in ("schema", "tool", "kernels_sha256")}
                      | {"kind": kind, "kernels": base64.b64encode(packed).decode()})
    return sorted(traces, key=lambda trace: (trace["what"] != "write", trace.get("streams") or trace.get("tokens")))


def _plain(version: str) -> str:
    return version.strip().lower().lstrip("v")


def _same_version(a: str, b: str) -> bool:
    return _plain(a) == _plain(b)


def assemble(root: Path, *, private: bool = False, extra: Path | None = None) -> dict:
    """What the page draws: the registry, the line-ups, and each engine's state in each."""
    registry = load_engines(root)
    setups = {engine["id"]: engine["setups"] for engine in registry["engines"]}
    lineups = load_lineups(root, setups, extra)
    traces = load_traces(root, setups, extra)
    held = [trace["engine"] for trace in traces if not (private or trace["released"])]
    traces = [trace for trace in traces if private or trace["released"]]
    for lineup in lineups:
        kept = [r for r in lineup["records"] if private or r["released"]]
        held += [r["engine"] for r in lineup["records"] if r not in kept]
        lineup["records"] = kept
        settle(kept, lineup["date"])
    for engine in registry["engines"]:
        current, own = engine["current"]["version"], lambda items: [item for item in items if item["engine"] == engine["id"]]
        for group in [own(lineup["records"]) for lineup in lineups] + [
                [trace for trace in own(traces) if (trace["shape"], trace["kind"]) == key] for key in {(t["shape"], t["kind"]) for t in traces}]:
            _ages(group, current)
        engine["on"] = {}
        for shape in engine["setups"]:  # an engine appears only where its own documents say it runs
            measured: dict[str, dict] = {}
            for lineup in lineups:  # the newest session with each version
                for record in own(lineup["records"]) if lineup["shape"] == shape else ():
                    measured.setdefault(record["version"], {"version": record["version"], "date": lineup["date"], "state": (
                        "unreleased" if not record["released"] else "current" if _same_version(record["version"], current) else "behind")})
            results = list(measured.values())
            _ages(results, current)
            results.sort(key=lambda result: result.pop("age"))
            engine["on"][shape] = {"state": results[0]["state"] if results else "unmeasured", "results": results}
    return {"model": registry["model"], "rules": registry["rules"], "engines": registry["engines"],
            "lineups": lineups, "private": private, "traces": traces,
            "shapes": [dict(zip(("id", "name", "sparks", "about"), shape)) for shape in SHAPES],
            "categories": [dict(zip(("id", "name", "question", "metrics"), category)) for category in CATEGORIES],
            "held": sorted(set(held)),
            "built": datetime.datetime.now(datetime.timezone.utc).date().isoformat()}


def render(data: dict) -> str:
    """The page as one HTML file, with its style, script and data inside it."""
    parts = {"STYLE": (PAGE / "style.css").read_text(encoding="utf-8"),
             "SCRIPT": (PAGE / "app.js").read_text(encoding="utf-8"),
             # "<" cannot close the script element from inside a JSON string once escaped.
             "DATA": json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")}
    return _MARK.sub(lambda match: parts[match.group(1)], (PAGE / "index.html").read_text(encoding="utf-8"))


def fetch_latest(repository: str) -> dict:
    request = urllib.request.Request(f"https://api.github.com/repos/{repository}/releases/latest",
                                     headers={"Accept": "application/vnd.github+json", "User-Agent": "sonar"})
    token = os.environ.get("GITHUB_TOKEN")
    if token:
        request.add_header("Authorization", f"Bearer {token}")
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.load(response)


def refresh_versions(root: Path, fetch=fetch_latest, today: str | None = None) -> list[str]:
    """Set each engine's current version to its latest GitHub release; returns what changed.
    An engine without ``releases`` (it publishes none) keeps the version set by hand."""
    path = root / "engines.json"
    registry = load_engines(root)
    changes = []
    for engine in registry["engines"]:
        if not engine.get("releases"):
            continue
        latest = fetch(engine["releases"])
        version, before = latest["tag_name"], engine["current"]["version"]
        engine["current"] = {"version": version, "published": latest["published_at"][:10], "url": latest["html_url"],
                             "checked": today or datetime.datetime.now(datetime.timezone.utc).date().isoformat()}
        if not _same_version(version, before):
            changes.append(f"{engine['name']}: {before} -> {version}")
    path.write_text(json.dumps(registry, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return changes


def _spread(stat: dict, digits: int = 1) -> list[float]:
    """[median, lowest, highest] of one repeated measurement."""
    return [round(stat[key], digits) for key in ("median", "minimum", "maximum")]


def import_protocol5(folder: Path, *, engine: str, version: str, seats: int, released: bool,
                     missing: dict[str, str]) -> dict:
    """A record from a SparkModelBench Protocol 5 result folder.

    Only lanes whose first version counted correctly are read. The pacing, long-prompt
    interference, determinism and stock-sampling lanes were corrected after the first runs,
    so those figures stay out. ``missing`` gives the reason for each metric that is absent."""
    result = json.loads((folder / "result.json").read_text(encoding="utf-8"))
    lanes, metrics = result["lanes"], {}

    def side(name: str) -> dict | None:
        file = folder / name
        return json.loads(file.read_text(encoding="utf-8")) if file.exists() else None

    burst = side("concurrency.json")
    if burst:
        metrics["burst"] = {level: _spread(row["aggregate_end_to_end_tokens_per_second"])
                            for level, row in burst.items()}
    rigmark = side("rigmark.json") or {}
    if rigmark.get("decode"):
        metrics["decode"] = {kind: _spread(rigmark["decode"][kind]["decode_tokens_per_second"])
                             for kind in ("code", "prose", "structured")}
    if lanes.get("prefill"):
        metrics["prefill"] = {}
        for depth in lanes["prefill"]:
            cold = (side(f"prefill-{depth}.json") or {}).get("cold")
            if cold and not any(run["cached_prompt_tokens"] for run in cold["runs"]):
                metrics["prefill"][depth] = _spread(cold["effective_prefill_tokens_per_second"], 0)
    rounds = [row for key, row in (lanes.get("c4") or {}).items() if key != "warmup" and isinstance(row, dict)]
    if rounds and all(row["complete"] for row in rounds):
        walls = sorted(row["wall_s"] for row in rounds)
        gaps = sorted(max(s["max_visible_gap_s"] for s in row["streams"]) for row in rounds)
        metrics["arrivals"] = {"wall_s": [round(walls[len(walls) // 2], 2), round(walls[0], 2), round(walls[-1], 2)],
                               "pause_s": [round(gaps[len(gaps) // 2], 2), round(gaps[0], 2), round(gaps[-1], 2)]}
    kept = lanes.get("kv_retention") or {}
    if kept.get("replay_ttft_median_s") is not None:
        metrics["returning"] = {"first_s": round(kept["cold_ttft_median_s"], 2),
                                "again_s": round(kept["replay_ttft_median_s"], 2)}
    overall = (lanes.get("fidelity") or {}).get("overall")
    if overall:
        metrics["nll"] = {"mean": overall["mean_nll"], "tokens": overall["scored_tokens"]}
    api = lanes.get("compliance") or {}
    if api.get("passed"):
        metrics["api"] = {"passed": api["passed"], "total": api["total"],
                          "failed": sorted(name for name, ok in api["checks"].items() if not ok)}
    for name in missing:
        metrics.pop(name, None)
    without = [name for name in PROTOCOL5 if name not in metrics and name not in missing]
    if without:
        raise SiteError(f"{folder}: no {', '.join(without)}; give the reason with --missing NAME=REASON")
    return {"schema": RECORD, "engine": engine, "version": version, "released": released, "seats": seats,
            "build": result["appliance"].get("serving_engine"), "model_revision": result["appliance"].get("model_revision"),
            "tests": {name: {"protocol-5": "sparkmodelbench-protocol/5"} for name in metrics},
            "metrics": metrics, "missing": dict(sorted(missing.items()))}


def _repeats(values: list, digits: int = 2) -> list[float]:
    """[median, lowest, highest] of the repeats, or of the starts."""
    return [round(value, digits) for value in (statistics.median(values), min(values), max(values))]


def _jobs(parts: list[dict]) -> dict:
    """The share of jobs done over every start, and how long a finished one took (none: absent)."""
    done = {"done_pct": round(100 * sum(part["right"] for part in parts) / sum(part["total"] for part in parts), 1)}
    seconds = [part["seconds"] for part in parts if part["seconds"] is not None]
    return done | ({"seconds": _repeats(seconds, 1)} if seconds else {})


def _each(result: dict) -> float | None:
    """One person's speed in a closed loop, in tokens a second once the reply has begun: the median
    of the requests that began in the window, or, when replies take so long that none did, of those
    that were being written in it."""
    if (speed := result["summary"]["latency"]["per_user_tps"].get("p50")) is not None or "request_table" not in result:
        return speed
    begins = result["workload"]["warmup_s"]
    ends = begins + result["workload"]["duration_s"]
    rows = [dict(zip(result["request_table"]["columns"], row)) for row in result["request_table"]["rows"]]
    speeds = [(row["completion_tokens"] - row["first_tokens"]) / (row["last"] - row["first"]) for row in rows
              if not row["error"] and row["first"] is not None and row["first"] < ends and row["last"] > max(begins, row["first"])]
    return statistics.median(speeds) if speeds else None


def _same_answers(levels: list[list[dict]], start: int) -> list[str]:
    """For each question of the steady streams that one start answered alone, and for every busier level
    that asked it again: whether the answers were the same. ``levels`` holds each level's results by start."""
    answers = []
    for items in sorted(levels, key=lambda items: items[0]["workload"]["concurrency"]):
        table = items[start].get("request_table") or {"columns": [], "rows": []}
        rows = [dict(zip(table["columns"], row)) for row in table["rows"]]
        said: dict[str, set] = {}
        for row in rows:
            if not row["error"] and row.get("answer"):
                said.setdefault(row["prompt"], set()).add(row["answer"])
        answers.append(said)
    if len(answers) < 2:
        return []
    alone, *busier = answers
    return ["same" if said[question] == alone[question] else "answer changed" for said in busier for question in alone if question in said]


def from_runs(folders: list[Path]) -> dict:
    """What one build measured, from the folders ``sonar suite`` wrote, one for each start of the server.

    Each says which build it was (``build``, see ``described``), and may give the reason why a
    metric is absent, which also drops a reading that isn't the engine's.
    A step in which anything failed gives no figure: part of a test is another test. The one
    exception is an engine that was full and said so. That is its limit, and is shown as such."""
    runs = []
    for folder in folders:
        index = _read(folder / "suite.json", RUN)
        asked = {step["id"]: step.get("args") or {} for step in index["suite"]["steps"]}
        runs.append((folder, index | {"steps": [step | {"args": asked[step["id"]]} for step in index["steps"]]}))
    if len({index["suite_sha256"] for _, index in runs}) != 1:
        raise SiteError(f"{folders[0]}: the starts ran different suites")
    if len({index["started_utc"] for _, index in runs}) != len(runs):
        raise SiteError(f"{folders[0]}: the same start is there twice")
    builds = [index["build"] for _, index in runs]
    build = {key: value for key, value in builds[0].items() if key != "missing"}
    if any({key: value for key, value in other.items() if key != "missing"} != build for other in builds):
        raise SiteError(f"{folders[0]}: the starts describe their build differently (version, seats, release or weights)")
    missing = {name: reason for other in reversed(builds) for name, reason in (other.get("missing") or {}).items()}
    tests: dict[str, dict[str, str]] = {}
    problems: dict[str, list[str]] = {}
    metrics: dict = {}
    setup: dict = {}
    limits: dict[str, list[int]] = {}
    late = {step["id"]: step["left_out"] for _, index in runs for step in index["steps"] if step.get("out_of_time")}
    unread: dict[str, str] = {}  # the tests the suite's time limit cut, and why
    reached = {step["id"]: step["left_out"] for _, index in runs for step in index["steps"] if step.get("out_of_reach")}
    unfit: dict[str, str] = {}  # the tests the engine's own limits rule out, and why

    def results(command: str, metric: str, wanted=lambda args: True, full=lambda result: False) -> dict[str, list[dict]]:
        """Each such step's result from every start; {} and a note when a start lacks one.
        ``full`` says whether a failed step failed only because the engine turned requests away."""
        found: dict[str, list[dict]] = {}
        for folder, index in runs:
            for step in index["steps"]:
                if step["command"] != command or not wanted(step["args"]):
                    continue
                if step["id"] in late:  # on any start
                    unread[metric] = late[step["id"]]
                    continue
                if step.get("left_out"):
                    if step["id"] in reached:
                        unfit[metric] = reached[step["id"]]
                    continue
                output = folder / (step.get("output") or "")
                try:
                    result = versions.present(json.loads(output.read_text(encoding="utf-8"))) if output.is_file() else None
                except versions.VersionError as error:
                    raise SiteError(f"{output}: {error}") from error
                if result is None or step["exit"] != 0 and not full(result):
                    problems.setdefault(metric, []).append(f"{folder.name}: step {step['id']} failed")
                    continue
                found.setdefault(step["id"], []).append(result)
                test = step_test(result, step)
                if tests.setdefault(metric, {}).setdefault(step["id"], test) != test:
                    raise SiteError(f"{output}: another version of the test than the first start ran ({test}, not {tests[metric][step['id']]})")
        return {} if metric in problems else found

    def full(result: dict) -> bool:
        requests = result["summary"]["requests"]
        return bool(requests.get("turned_away")) and requests["turned_away"] == requests["failed"] < requests["sent"]

    def level(items: list[dict]) -> int:
        return items[0]["workload"]["concurrency"]

    closed = lambda args: args.get("mode", "closed") == "closed"
    steady = list(results("run", "steady", closed, full).values())
    over = sorted(level(items) for items in steady if any(full(item) for item in items))
    if over:
        limits["steady"] = over
        steady = [items for items in steady if level(items) not in over]
        if not steady:
            missing = {"steady": "It turned requests away at every level."} | missing
    if waiting := sorted({step["args"]["concurrency"] for _, index in runs for step in index["steps"]
                          if step["id"] in reached and step["command"] == "run" and closed(step["args"])}):
        limits["waiting"] = waiting
    if steady:
        metrics["steady"] = {name: {str(items[0]["workload"]["concurrency"]): _repeats([value(item) for item in items], 1)
                                    for items in steady if all(value(item) is not None for item in items)} for name, value in (
            ("group", lambda item: item["summary"]["output_tps"]["mean"]), ("each", _each))}
        setup["steady"] = {"max_tokens": steady[0][0]["workload"]["max_tokens"]}
    joules: dict[str, list] = {}
    scopes = {(index.get("power") or {}).get("scope") for _, index in runs}
    for _, index in runs:
        for step in index["steps"]:
            if step["command"] == "run" and closed(step["args"]) and str(step["args"]["concurrency"]) in metrics.get("steady", {}).get("group", {}):
                joules.setdefault(str(step["args"]["concurrency"]), []).append(
                    (step.get("energy") or {}).get("joules_per_1k_output_tokens"))
    if joules and "steady" in metrics and scopes <= {"system", "wall"} and len(scopes) == 1 \
            and all(value is not None for values in joules.values() for value in values):
        metrics["energy"] = {streams: _repeats(values, 0) for streams, values in joules.items()}
        meters = {(index.get("power") or {}).get("test") or "power/1" for _, index in runs}
        if len(meters) > 1:
            raise SiteError(f"{folders[0]}: the starts read the power with different versions ({', '.join(sorted(meters))})")
        tests["energy"] = {step: f"{test} {min(meters)}" for step, test in tests["steady"].items()}
    else:
        missing = {"energy": "Whole-system power was not recorded for every step."} | missing

    for items in results("prefill", "prefill").values():
        by_size: dict[str, list] = {}
        for row in (row for item in items for row in item["prefill"]):
            by_size.setdefault(str(row["size"]), []).extend(row["samples"])
        metrics["prefill"] = {size: _repeats(values, 0) for size, values in by_size.items() if values}
    for items in results("stall", "interrupt", lambda args: args.get("control")).values():
        samples = [item["stall"][0]["samples"] for item in items]
        workload = items[0]["workload"]
        metrics["interrupt"] = {name: _repeats([value for sample in samples for value in sample[key]]) for name, key in (
            ("pause_before_s", "control_stall_s"), ("pause_s", "stall_s"),
            ("first_before_s", "control_probe_ttft_p50_s"), ("first_s", "probe_ttft_p50_s"))}
        setup["interrupt"] = {"tokens": workload["sizes"][0], "streams": workload["streams"], "probes": len(workload["probes"])}
    # A rate above one the engine fell far behind at is left out, on every start or only on some.
    beyond = {step["id"]: step["args"]["rate"] for _, run in runs for step in run["steps"]
              if step.get("left_out") and step["id"] not in late and step["id"] not in reached}
    arrivals = [items for step, items in results("run", "mixed", lambda args: args.get("mode") == "poisson", full).items() if step not in beyond]
    if arrivals and beyond:
        limits["mixed"] = sorted(beyond.values())
        tests["mixed"] = {step: test for step, test in tests["mixed"].items() if step not in beyond}
    if arrivals:
        metrics["mixed"] = {name: {f"{items[0]['workload']['rate']:g}": _repeats([value(item["summary"]["latency"]) for item in items], digits)
                                   for items in arrivals} for name, digits, value in (
            ("first_p50_s", 2, lambda part: part["short"]["ttft_s"]["p50"]), ("first_p95_s", 2, lambda part: part["short"]["ttft_s"]["p95"]),
            ("long_first_p50_s", 2, lambda part: part["long"]["ttft_s"]["p50"]),
            ("token_p50_ms", 1, lambda part: part["tpot_ms"]["p50"]), ("token_p90_ms", 1, lambda part: part["tpot_ms"]["p90"]),
            ("paused_pct", 1, lambda part: 100 * part["pauses"]["long_pause_share"]),
            ("met_pct", 1, lambda part: part["slo"]["attainment_pct"]), ("fairness", 3, lambda part: part["fairness"]))}
        metrics["mixed"]["turned_away_pct"] = {f"{items[0]['workload']['rate']:g}": _repeats(
            [100 * part.get("turned_away", 0) / part["sent"] for part in (item["summary"]["requests"] for item in items)], 1) for items in arrivals}
        workload = arrivals[0][0]["workload"]
        setup["mixed"] = {key: workload[key] for key in ("long_share", "long_tokens", "max_tokens")} | {
            key: arrivals[0][0]["summary"]["latency"]["slo"][key] for key in ("ttft_s", "long_ttft_s", "gap_ms")}
    for items in results("rewrite", "rewrite").values():
        metrics["rewrite"] = {kind: _repeats([row["tps"] for item in items for row in item["rounds"] if row["kind"] == kind], 1)
                              for kind in ("new", "edited")}
    for items in results("returning", "returning").values():
        metrics["returning"] = {name: _repeats([item["summary"][key]["p50"] for item in items]) for name, key in (
            ("first_s", "first_time_s"), ("again_s", "coming_back_s"))}
        setup["returning"] = {key: items[0]["workload"][key] for key in ("tokens", "conversations")}

    def crowded(result: dict) -> bool:
        turns = sum(len(session["turns"]) for row in result["rounds"] for session in row["sessions"])
        return all(row["failed"] == row.get("turned_away", 0) for row in result["summary"]) and sum(row["failed"] for row in result["summary"]) < turns

    for items in results("sessions", "sessions", full=crowded).values():
        every = {row["level"]: [part for item in items for part in item["summary"] if part["level"] == row["level"]]
                 for row in items[0]["summary"]}
        levels = {number: parts for number, parts in every.items() if not any(part["failed"] for part in parts)}
        if len(levels) < len(every):
            limits["sessions"] = sorted(set(every) - set(levels))
        if not levels:
            missing = {"sessions": f"It turned conversations away at every level ({' and '.join(map(str, every))} at once)."} | missing
            continue
        metrics["sessions"] = {f"{name}_{level}": _repeats([value(part) for part in parts], digits) for level, parts in levels.items()
                               for name, digits, value in (("tps", 1, lambda part: part["tps"]), ("first_s", 2, lambda part: part["first_turn_s"]["p50"]),
                                                           ("later_s", 2, lambda part: part["later_turns_s"]["p50"]))}
        setup["sessions"] = {"levels": list(every)} | {key: items[0]["workload"][key] for key in ("tokens", "turns", "max_tokens")}
    for items in results("recall", "recall").values():
        lengths = [row for item in items for row in item["lengths"]]
        read = {size: [row for row in lengths if row["size"] == size and row["answers"]] for size in items[0]["workload"]["sizes"]}
        metrics["recall"] = {str(size): round(100 * sum(answer["right"] for row in rows for answer in row["answers"])
                                              / sum(len(row["answers"]) for row in rows), 1) for size, rows in read.items() if rows}
        setup["recall"] = {"asked": len(items) * items[0]["summary"]["asked"]}
        # These prompts are new to the server too, so the longest ones also say how fast it reads.
        for size, rows in read.items():
            if rows and "prefill" in metrics and size > max(map(int, metrics["prefill"])):
                metrics["prefill"][str(size)] = _repeats([row["prompt_tokens"] / row["ttft_s"] for row in rows], 0)
                tests["prefill"] |= tests["recall"]
        over = sorted({row["size"] for row in lengths if row["refused"]})
        if over:
            limits["recall"] = limits["prefill"] = over
        if not metrics["recall"]:
            missing = {"recall": "It refused every prompt in this test."} | missing
    # One conversation that grew to the engine's limit answers all three questions about long prompts.
    grown = [results("climb", metric) for metric in ("prefill", "recall", "returning")][0]
    reach: dict = {}
    for items in grown.values():
        every = [row for item in items for row in item["steps"]]
        read = {size: [row for row in every if row["size"] == size and row["prompt_tokens"]] for size in dict.fromkeys(row["size"] for row in every)}
        read = {size: rows for size, rows in read.items() if rows}
        metrics["prefill"] = {str(size): _repeats([row["read_tps"] for row in rows], 0) for size, rows in read.items()}
        metrics["recall"] = {str(size): round(100 * sum(answer["right"] for row in rows for answer in row["answers"])
                                              / sum(len(row["answers"]) for row in rows), 1) for size, rows in read.items()}
        setup["prefill"] = {"grows": True}
        setup["recall"] = {"asked": len(items) * items[0]["summary"]["asked"]}
        if over := sorted({row["size"] for row in every if row["refused"]}):
            limits["recall"] = limits["prefill"] = over
        if slow := {str(row["size"]): row["too_long_s"] for row in every if row["too_long_s"]}:
            reach["too_long_s"] = slow
        back = {size: [row for item in items for row in item["returns"] if row["size"] == size and row["ttft_s"] is not None] for size in read}
        again = items[0]["workload"]["again"]
        if back.get(again):
            metrics["returning"] = {"first_s": _repeats([row["first_time_s"] for row in back[again]]), "again_s": _repeats([row["ttft_s"] for row in back[again]])}
            setup["returning"] = {"tokens": again}
        else:
            missing = {"returning": "There was no time left for it: every engine gets the same total time." if again in read
                       else "It doesn’t take a conversation as long as the one that comes back."} | missing
        top = max(read)
        reach |= {"tokens": max(row["prompt_tokens"] for row in read[top])} | (
            {"first_s": _repeats([row["first_time_s"] for row in back[top]])[0], "again_s": _repeats([row["ttft_s"] for row in back[top]])[0]} if back.get(top) else {})
    for items in results("score", "score").values():
        totals = {item["summary"]["nll"] for item in items}
        if None in totals:
            missing = {"score": "It doesn’t report how likely the words of a prompt are, so it can’t be scored."} | missing
        else:
            metrics["score"] = {"mean": round(max(totals), 6), "tokens": items[0]["summary"]["tokens"], "spread": round(max(totals) - min(totals), 6)}
    for items in results("check", "check").values():
        if not all(item["summary"]["applies"] for item in items):
            missing = {"check": "This check is for another model."} | missing
        else:
            metrics["check"] = {key: sum(item["summary"][key] for item in items) for key in ("passed", "total")}
            setup["check"] = {"title": items[0]["title"], "note": items[0]["note"]}
    for command, needs in (("agents", "tools"), ("computer", "pictures")):
        for items in results(command, command).values():
            parts = [item["summary"] for item in items]
            if not all(part["supported"] for part in parts):
                missing = {command: f"It refused every request with {needs}."} | missing
            elif command == "agents":
                metrics["agents"] = _jobs(parts) | {"bad_calls": sum(part["bad_calls"] for part in parts), "calls": sum(part["calls"] for part in parts)}
                setup["agents"] = {"jobs": parts[0]["total"], "together": items[0]["workload"]["together"], "starts": len(items)}
            else:
                found = [part[name] for part in parts for name in ("pointing", "together")]
                metrics["computer"] = {"found_pct": round(100 * sum(part["right"] for part in found) / sum(part["total"] for part in found), 1),
                                       **_jobs([part["tasks"] for part in parts]),
                                       "pictures_per_s": _repeats([part["together"]["pictures_per_s"] for part in parts])}
                setup["computer"] = {"together": parts[0]["together"]["total"], "found": sum(part["total"] for part in found),
                                     "tasks": sum(part["tasks"]["total"] for part in parts)}
    for items in results("repeatability", "repeat").values():
        cases = [case["outcome"] for item in items for case in item["cases"]]
        metrics["repeat"] = {"cases": len(cases), "same": cases.count("same"), "unverified": cases.count("unverified")}
    if "repeat" not in metrics and "repeat" not in problems:
        # The steady streams ask the same questions at every level, and the long conversation sends one prompt again word for word.
        cases = [outcome for start in range(len(runs)) for outcome in _same_answers(steady, start)]
        cases += [item["repeated"]["outcome"] for items in grown.values() for item in items if item["repeated"]]
        if cases:
            metrics["repeat"] = {"cases": len(cases), "same": cases.count("same"), "unverified": 0}
            tests["repeat"] = tests.get("steady", {}) | tests.get("prefill", {})
    for items in results("api", "api").values():
        checks = [item["checks"] for item in items]  # a feature works when it worked on every start
        asked = [name for name in checks[0] if all(run[name]["ok"] is not None for run in checks)]
        failed = sorted(name for name in asked if not all(run[name]["ok"] for run in checks))
        metrics["api"] = {"passed": len(asked) - len(failed), "total": len(asked), "failed": failed}

    starts = [run.get("startup") for _, run in runs]
    if all(starts):
        try:
            starts = [versions.present(start) for start in starts]
            versions.same(*starts)
        except versions.VersionError as error:
            raise SiteError(f"{folders[0]}: startup: {error}") from error
        metrics["startup"] = {key: _repeats([start["summary"][key] for start in starts], 1) for key in ("listed_s", "first_token_s")}
        tests["startup"] = {"startup": versions.of(starts[0])}
        setup["startup"] = {"restarted": all(start["summary"]["restarted"] for start in starts)}
    else:
        missing = {"startup": "How long it took to start was not recorded."} | missing

    missing = ({name: f"There was no time left for it: {why}." for name, why in unread.items() if name not in metrics}
               | {name: f"Not run: {why}." for name, why in unfit.items() if name not in metrics} | missing)
    for name in missing:
        metrics.pop(name, None)
    elsewhere = runs[0][1]["suite"].get("without") or []  # what the suite says it doesn't measure
    cut = [folder for folder, run in runs if not run.get("finished_utc")]
    absent = f"{cut[0].name} was cut short; go on with it: sonar suite --resume" if cut else "not in this suite"
    without = [f"{name} ({'; '.join(problems.get(name) or [absent])})" for name in SUITE
               if name not in metrics and name not in missing and name not in elsewhere]
    if without:
        raise SiteError(f"{folders[0]}: no {', '.join(without)}; give the reason in its suite.json, under build: missing")
    index = runs[0][1]
    if not index.get("machines"):
        raise SiteError(f"{folders[0]}: doesn't say what the machines were; run the suite with --node for every Spark")
    if any(run.get("machines") != index["machines"] for _, run in runs):
        raise SiteError(f"{folders[0]}: the starts ran on machines with different models, kernels or drivers; measure both on the same")
    energies = [step["energy"] for _, run in runs for step in run["steps"] if step.get("energy")]
    record = {"schema": RECORD, **build,
              "starts": len(runs), "started_utc": [run["started_utc"] for _, run in runs],
              "sonar": ", ".join(sorted({(run.get("tool") or {}).get("version") or "before 1.2.0" for _, run in runs})),
              "suite": {"name": index["suite"]["name"], "sha256": index["suite_sha256"]}, "machines": index["machines"],
              "tests": {metric: tests[metric] for metric in sorted(metrics)}, "setup": setup, "limits": limits,
              "metrics": metrics, "missing": dict(sorted(missing.items()))}
    if any(run.get("continued") for _, run in runs):
        record["continued"] = True
    if reach:
        record["reach"] = reach
    if "energy" in metrics:
        record["power_scope"] = scopes.pop()
    if any("max_gpu_c" in energy for energy in energies):
        record["heat"] = {"max_gpu_c": max(energy.get("max_gpu_c", 0) for energy in energies),
                          "slowed_s": round(max(energy.get("thermal_slowdown_s", 0) for energy in energies), 1)}
    return record


def command_build(args: argparse.Namespace) -> int:
    data = assemble(Path(args.root), private=args.private, extra=Path(args.extra) if args.extra else None)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render(data), encoding="utf-8")
    if data["held"] and not args.private:
        print(f"sonar: left out unreleased builds of {', '.join(data['held'])}", file=sys.stderr)
    print(json.dumps({"summary": "sonar site", "out": str(out), "private": args.private,
                      "lineups": len(data["lineups"]), "traces": len(data["traces"]),
                      "states": {engine["id"]: {shape: on["state"] for shape, on in engine["on"].items()} for engine in data["engines"]}}))
    return 0


def command_versions(args: argparse.Namespace) -> int:
    changes = refresh_versions(Path(args.root))
    for change in changes:
        print(change, file=sys.stderr)
    print(json.dumps({"summary": "sonar site versions", "changed": len(changes)}))
    return 0


def command_import(args: argparse.Namespace) -> int:
    folder = Path(args.result)
    if (folder / "suite.json").exists():
        raise SiteError(f"{folder} is a run of sonar suite, which needs no import: put the folder in lineups/ID/")
    record = import_protocol5(folder, engine=args.engine, version=args.engine_version, seats=args.seats,
                              released=not args.unreleased, missing=_reasons(args.missing))
    from .__main__ import write_json  # the command line imports this module
    write_json(args.output, record)
    print(json.dumps({"summary": "sonar site import", "engine": args.engine, "version": args.engine_version,
                      "metrics": sorted(record["metrics"]), "output": args.output}))
    return 0


def _guarded(command):
    def run(args: argparse.Namespace) -> int:
        try:
            return command(args)
        except SiteError as error:
            raise SystemExit(f"sonar site: {error}") from error
    return run


def add_parser(sub) -> None:
    parser = sub.add_parser("site", help="build the page that sets engines serving one model side by side")
    actions = parser.add_subparsers(dest="action", required=True)
    build = actions.add_parser("build", help="write the page as one HTML file")
    build.add_argument("--root", default="site", help="folder holding engines.json and lineups/")
    build.add_argument("--out", default="dist/index.html")
    build.add_argument("--extra", metavar="DIR", help="more runs and records, in the same layout as lineups/, and more passes in its traces/ (kept out of Git)")
    build.add_argument("--private", action="store_true",
                       help="include unreleased builds and mark the page as not for publishing")
    build.set_defaults(func=_guarded(command_build))
    versions = actions.add_parser("versions", help="set each engine's current version from its GitHub releases")
    versions.add_argument("--root", default="site")
    versions.set_defaults(func=_guarded(command_versions))
    convert = actions.add_parser("import", help="make a record from a SparkModelBench Protocol 5 result (Sonar's own runs need none)")
    convert.add_argument("result", help="its folder (result.json and its side files)")
    convert.add_argument("--engine", required=True, help="its id in engines.json")
    convert.add_argument("--engine-version", required=True)
    convert.add_argument("--seats", type=int, required=True, help="requests the server was started to run at once")
    convert.add_argument("--unreleased", action="store_true", help="the build is not a release")
    convert.add_argument("--missing", action="append", default=[], metavar="NAME=REASON",
                         help="why a metric is absent (repeat; it also drops a reading that is not the engine's)")
    convert.add_argument("--output", required=True)
    convert.set_defaults(func=_guarded(command_import))
