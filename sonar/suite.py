"""Suites: a fixed, named set of measurements, so every build is measured the same way.

A suite is data (``sonar/suites/<name>.json`` or any JSON file): steps, each a
Sonar command (one of ``COMMANDS``) with its arguments. A run writes each step's result
into one directory beside ``suite.json``, which records the suite itself and its SHA-256.
Comparing two suite runs compares step by step, and refuses runs of different suites: a
change to a suite is a new suite.

``model`` steps can score another run's text: ``corpus`` (a path, or the first arm's
model result when the lab passes ``--corpus``) makes every build score the same tokens.

``metadata`` is recorded in ``suite.json`` as given and never read here (except by an opted-in
model barrier, ``model_evidence``): a caller that knows the deployment (its image, topology,
configuration) stores it beside the measurements.

With ``power`` (``--power-node``) each step also records the energy it used and how hot the
machines ran, and ``power.json`` keeps every reading.

``engine`` steps need the server's dev-mode collective RPC (``needs_dev_rpc``), which a
production server should not expose: a suite with one runs against a development server.
"""

import datetime
import hashlib
import json
import math
import time
from pathlib import Path

from . import __version__, chat, engine, model_evidence as model_evidence_api, power as power_api, report, versions

SCHEMA = "sonar-suite/1"
BUILTIN = Path(__file__).with_name("suites")
COMMANDS = ("model", "engine", "run", "prefill", "stall", "repeatability", "returning", "rewrite", "api",
            "score", "recall", "sessions", "agents", "computer", "check", "climb", "sanity")


def builtin_names() -> list[str]:
    return sorted(path.stem for path in BUILTIN.glob("*.json"))


def load(name: str) -> dict:
    """A built-in suite by name, or a JSON file."""
    path = BUILTIN / f"{name}.json" if (BUILTIN / f"{name}.json").is_file() else Path(name)
    if not path.is_file():
        raise ValueError(f"no built-in suite {name!r} ({', '.join(builtin_names())}) and no such file")
    suite = json.loads(path.read_text())
    problems = check(suite)
    if problems:
        raise ValueError(f"suite {name}: " + "; ".join(problems))
    return suite


def check(suite: dict) -> list[str]:
    problems = []
    if not suite.get("name") or not isinstance(suite.get("steps"), list) or not suite["steps"]:
        return ["a suite needs a name and a list of steps"]
    ids = [step.get("id") for step in suite["steps"]]
    if len(set(ids)) != len(ids) or not all(ids):
        problems.append("every step needs a unique id")
    for step in suite["steps"]:
        if step.get("command") not in COMMANDS:
            problems.append(f"step {step.get('id')}: command must be one of {', '.join(COMMANDS)}")
    earlier: set = set()
    for step in suite["steps"]:
        if step.get("unless_behind") and step["unless_behind"] not in earlier:
            problems.append(f"step {step.get('id')}: unless_behind must name an earlier run step")
        if step.get("command") == "run":
            earlier.add(step.get("id"))
    return problems


def out_of_time(suite: dict, step: dict, elapsed: float) -> str | None:
    """Why a step no longer fits, or None. A suite's ``limit_s`` is the most seconds all its steps
    may take together, and a step's ``needs_s`` about how many it takes. ``time_left`` names the
    argument by which a step is told how many are left when it starts."""
    if not suite.get("limit_s") or elapsed + step.get("needs_s", 0) <= suite["limit_s"]:
        return None
    return f"this engine needed {elapsed / 60:.0f} of the {suite['limit_s'] / 60:g} minutes for the tests before it"


def left_out(step: dict, done: list[dict], folder: Path) -> str | None:
    """Why a step need not run, or None. ``unless_behind`` names a step with a lower arrival rate:
    an engine that had more than a quarter of that rate's requests still open when its window
    closed falls further behind at any higher one, for as long as the backlog takes to clear."""
    before = next((row for row in done if row["id"] == step.get("unless_behind")), None)
    if before is None or before.get("left_out"):
        return before and before["left_out"]
    if before["exit"] != 0:
        return None
    requests = json.loads((folder / before["output"]).read_text())["summary"]["requests"]
    if requests["unfinished"] <= requests["started_in_window"] / 4:
        return None
    return f"{before['id']} ended with {requests['unfinished']} requests unanswered of {requests['started_in_window']} that came in its window"


def interrupted(out: Path, suite: dict, label: str | None) -> dict:
    """The index of a run of this suite in ``out`` that ended before its last step."""
    try:
        index = json.loads((out / "suite.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ValueError(f"{out}: no run to go on with ({error})") from error
    if index.get("finished_utc"):
        raise ValueError(f"{out}: that run went through all its steps")
    if (index["suite_sha256"], index["label"], index["tool"]) != (digest(suite), label, {"name": "sonar", "version": __version__}):
        raise ValueError(f"{out}: that run had another suite, label or Sonar version")
    return index


def planned(url: str, longest: int | None, seats: int | None) -> dict:
    """What the engine's own configuration says about its limits, asked before the first step:
    the longest prompt it takes (``max_model_len`` in its model list, unless given) and ``seats``,
    the requests it runs at once, which no server states."""
    said = None
    if longest is None:
        try:
            said = engine.max_model_len(url)
        except (OSError, ValueError, LookupError, AttributeError):  # the steps will say what is wrong with the server
            pass
    return {"longest": longest or said, "longest_from": "given" if longest else "the server" if said else None, "seats": seats}


def out_of_reach(step: dict, limits: dict, done: list[dict], suite: dict) -> str | None:
    """Why the engine's own limits rule a step out before it starts, or None. A prompt it can't take
    is not sent. Of the closed loops with more streams than ``seats``, only the first runs: it shows
    what waiting for a seat does, and more streams would only wait longer."""
    args, longest, seats = step.get("args", {}), limits["longest"], limits["seats"]
    needs = {"stall": lambda: min(args.get("sizes", [131072])), "returning": lambda: args.get("tokens", 131072),
             "sessions": lambda: args.get("tokens", 8192), "run": lambda: max(args.get("context", 0), args.get("long_tokens", 0) if args.get("long_share") else 0)}
    if step["command"] in needs and chat.beyond(size := needs[step["command"]](), longest):
        return f"it needs prompts of {size} tokens, and the engine takes at most {longest}"
    if seats and step["command"] == "run" and args.get("mode", "closed") == "closed":
        ran = {row["id"] for row in done if row["command"] == "run" and not row.get("left_out")}
        waited = [other["args"]["concurrency"] for other in suite["steps"] if other["id"] in ran
                  and other["args"].get("mode", "closed") == "closed" and seats < other["args"]["concurrency"] < args["concurrency"]]
        if waited:
            return f"the engine runs {seats} at once, and {min(waited)} streams already had to wait"
    return None


def needs_dev_rpc(suite: dict) -> bool:
    """Whether a step times the engine grid, which needs the dev-mode collective RPC."""
    return any(step["command"] == "engine" for step in suite["steps"])


def digest(suite: dict) -> str:
    return hashlib.sha256(json.dumps(suite, sort_keys=True).encode()).hexdigest()


def arguments(step: dict, url: str, output: str, label: str | None, corpus: str | None) -> list[str]:
    """The sonar command line for one step: its arguments as options (``key`` becomes
    ``--key``, true becomes a flag, lists are comma-joined, objects JSON)."""
    argv = [step["command"], url, "--output", output]
    if label:
        argv += ["--label", f"{label}-{step['id']}"]
    for key, value in step.get("args", {}).items():
        option = "--" + key.replace("_", "-")
        if value is True:
            argv.append(option)
        elif value is False or value is None:
            continue
        elif isinstance(value, list):
            argv += [option, ",".join(str(v) for v in value)]
        elif isinstance(value, dict):
            argv += [option, json.dumps(value, sort_keys=True)]
        else:
            argv += [option, str(value)]
    if step["command"] == "model" and corpus and "corpus" not in step.get("args", {}):
        argv += ["--corpus", corpus]
    return argv


def output_name(step: dict) -> str:
    return f"{step['id']}.json.gz" if step["command"] == "model" else f"{step['id']}.json"


def run(main, url: str, suite: dict, out_dir: str, *, label: str | None = None, corpus: str | None = None,
        metadata: dict | None = None, log=print, model_evidence: dict | None = None,
        power: power_api.PowerWatch | None = None, machines: list[dict] | None = None,
        startup: dict | None = None, longest: int | None = None, seats: int | None = None, resume: bool = False,
        build: dict | None = None) -> dict:
    """Run every step through sonar's ``main`` and write ``suite.json``. ``power`` is a watch
    that is already reading; the caller closes it. ``machines`` says what each machine is
    (``machines.describe``), and ``startup`` how long this start took (``sonar startup``'s result).
    ``longest`` and ``seats`` are the engine's configured limits (``planned``). ``resume`` goes on
    with a run that was cut short: the steps it finished are kept and the others run now. ``build``
    says which engine and version this is (``site.described``), for the engine page."""
    out = Path(out_dir)
    before = interrupted(out, suite, label) if resume else None
    out.mkdir(parents=True, exist_ok=True)
    prepared_model = None
    if model_evidence and (suite["name"] == model_evidence["contract"]["suite"]
                           or any(step["command"] == "model" for step in suite["steps"])):
        prior = [out / "suite.json", out / "model.json.gz", out / "model.json.gz.evidence.json",
                 out / "model.preflight.evidence.json"]
        if any(path.exists() for path in prior):
            raise FileExistsError("prior opted-in model evidence exists; preserve it and use a distinct run")
        try:
            prepared_model = model_evidence_api.prepare(model_evidence, suite, digest(suite), label, metadata)
        except Exception as error:
            with (out / "model.preflight.evidence.json").open("x") as stream:
                json.dump({"schema": model_evidence_api.SCHEMA, "status": "preflight-failed",
                    "contract": {"path": model_evidence["path"], "sha256": model_evidence["sha256"]},
                    "model_requests_started": False, "parser_worker": getattr(error, "receipt", None),
                    "errors": [f"{type(error).__name__}: {error}"]}, stream, indent=2)
                stream.write("\n")
            raise
    index = {"schema": SCHEMA, "tool": {"name": "sonar", "version": __version__}, "suite": suite,
             "suite_sha256": digest(suite), "label": label, "corpus": corpus,
             "started_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"), "steps": []}
    if metadata is not None:
        index["metadata"] = metadata
    if build:
        index["build"] = build
    if machines:
        index["machines"] = machines
    if startup:
        index["startup"] = startup
    if power is not None:
        index["power"] = {"test": versions.test("power"), "scope": power.scope, "machines": len(power.samples)}
    limits = index["limits"] = planned(url, longest, seats)
    if before:
        if before["limits"] != limits:
            raise ValueError(f"{out}: the engine's limits were {before['limits']} and are now {limits}")
        if before.get("build") != build:
            raise ValueError(f"{out}: that run was of {before.get('build')}, and this is {build}")
        now = {key: index[key] for key in ("started_utc", "machines", "startup", "power") if key in index}
        index = before | {"continued": [*before.get("continued", []), now | {"steps_before": len(before["steps"])}]}
    opened = time.monotonic()
    for step in suite["steps"]:
        if any(row["id"] == step["id"] for row in index["steps"]):
            continue
        output = str(out / output_name(step))
        began = time.monotonic()
        late = out_of_time(suite, step, began - opened)
        over = None if late else out_of_reach(step, limits, index["steps"], suite)
        if reason := late or over or left_out(step, index["steps"], out):
            log(f"sonar suite {suite['name']}: step {step['id']} left out: {reason}")
            index["steps"].append({"id": step["id"], "command": step["command"], "output": output_name(step), "exit": None,
                                   "seconds": 0.0, "left_out": reason} | ({"out_of_time": True} if late else {"out_of_reach": True} if over else {}))
            continue
        if step.get("time_left") and suite.get("limit_s"):
            step = step | {"args": step.get("args", {}) | {step["time_left"]: round(suite["limit_s"] - (began - opened))}}
        if longest and step["command"] in ("api", "recall", "climb"):  # these ask the server themselves
            step = step | {"args": step.get("args", {}) | {"longest": longest}}
        log(f"sonar suite {suite['name']}: step {step['id']} ({step['command']})")
        try:
            code = main(arguments(step, url, output, label, corpus))
        except SystemExit as error:  # how a command says what is wrong; the remaining steps still run
            code = error.code if isinstance(error.code, int) else str(error.code)[:300] if error.code else 0
            if code:
                log(f"sonar suite {suite['name']}: step {step['id']} stopped: {code}")
        except Exception as error:  # noqa: BLE001 - recorded; the remaining steps still run
            code = f"{type(error).__name__}: {error}"[:300]
        index["steps"].append({"id": step["id"], "command": step["command"], "output": output_name(step),
                               "exit": code, "seconds": round(time.monotonic() - began, 1)})
        if power is not None:
            result = json.loads(Path(output).read_text()) if code == 0 and output.endswith(".json") else {}
            tokens = power_api.output_tokens(step["command"], result) if result else None
            index["steps"][-1]["energy"] = power.record(step["id"], began, time.monotonic(), tokens)
        # Native process outcome must survive any later parser/resource failure.
        (out / "suite.json").write_text(json.dumps(index, indent=1) + "\n")
        if prepared_model is not None and step["command"] == "model":
            try:
                evidence = model_evidence_api.evaluate(output, code, prepared_model)
            except Exception as error:
                evidence = {"schema": model_evidence_api.SCHEMA, "status": "failed",
                    "contract": prepared_model["binding"], "process_exit": code,
                    "references": prepared_model.get("references", []),
                    "required_evidence_passed": False,
                    "errors": [f"{type(error).__name__}: {error}"]}
            evidence_path = Path(output + ".evidence.json")
            with evidence_path.open("x") as stream:
                json.dump(evidence, stream, indent=2, allow_nan=False)
                stream.write("\n")
            index["model_evidence"] = {"output": evidence_path.name,
                "required_evidence_passed": evidence["required_evidence_passed"],
                "contract_sha256": prepared_model["binding"]["sha256"]}
            if not evidence["required_evidence_passed"]:
                index["stopped_before_timing"] = True
                log("required model evidence failed; remaining suite steps were not run")
                break
    if power is not None:
        name = f"power-{len(index['continued']) + 1}.json" if before else "power.json"
        (out / name).write_text(json.dumps(power.receipt()) + "\n")
    index["finished_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    (out / "suite.json").write_text(json.dumps(index, indent=1) + "\n")
    return index


def compare(read_json, base_dir: str, candidate_dir: str, compare_one) -> dict:
    """Step by step with ``compare_one(base_result, candidate_result)``; refuses different suites."""
    base, candidate = (json.loads((Path(d) / "suite.json").read_text()) for d in (base_dir, candidate_dir))
    if base["suite_sha256"] != candidate["suite_sha256"]:
        raise SystemExit(f"different suites: {base['suite']['name']} {base['suite_sha256'][:12]} vs "
                         f"{candidate['suite']['name']} {candidate['suite_sha256'][:12]}; a changed suite is a new suite")
    steps = {}
    if base.get("startup") and candidate.get("startup"):
        steps["startup"] = compare_one(base["startup"], candidate["startup"])
    for b, c in zip(base["steps"], candidate["steps"]):
        if reason := b.get("left_out") or c.get("left_out"):
            steps[b["id"]] = {"skipped": f"left out: {reason}"}
            continue
        if b["exit"] != 0 or c["exit"] != 0:
            steps[b["id"]] = {"skipped": f"exit {b['exit']} / {c['exit']}"}
            continue
        # A run kept as a reference may leave out a large output (the model step's text).
        missing = [str(Path(d) / r["output"]) for d, r in ((base_dir, b), (candidate_dir, c))
                   if not (Path(d) / r["output"]).is_file()]
        if missing:
            steps[b["id"]] = {"skipped": "not kept: " + ", ".join(missing)}
            continue
        steps[b["id"]] = compare_one(read_json(str(Path(base_dir) / b["output"])),
                                     read_json(str(Path(candidate_dir) / c["output"])))
    return {"suite": base["suite"]["name"], "suite_sha256": base["suite_sha256"],
            "labels": [base.get("label"), candidate.get("label")], "steps": steps}


def step_accounting(read_json, run_dir: str) -> dict:
    """Rows a step (report.rows_a_step) of every completed ``run`` step of a suite run."""
    index = json.loads((Path(run_dir) / "suite.json").read_text())
    out = {}
    for step in index["steps"]:
        path = Path(run_dir) / step["output"]
        if step["command"] == "run" and step["exit"] == 0 and path.is_file():
            out[step["id"]] = report.rows_a_step(read_json(str(path))["summary"])
    return out


def format_accounting(by_label: dict) -> str:
    """One line per run step and arm: tokens and verified rows a step, row yield, wasted rows,
    and per draft position survival / coverage."""
    width = max([24, *map(len, by_label)])
    lines = ["rows a step (window means; survival = accepted at k a draft, coverage = verified at k a draft)",
             f"{'step':8s} {'arm':{width}s} {'tokens':>7s} {'requests':>8s} {'rows':>6s} {'yield':>6s} {'wasted':>7s}"
             "  by position (survival/coverage)"]
    steps = []
    for cards in by_label.values():
        steps += [step for step in cards if step not in steps]
    for step in steps:
        for label, cards in by_label.items():
            card = cards.get(step)
            if card is None:
                continue
            if "verified_rows_per_step" not in card:
                lines.append(f"{step:8s} {label:{width}s} {'-':>7s}  (no speculative counters)")
                continue
            positions = " ".join(f"{p['position']}:{p['survival']:.3f}/{p['coverage']:.3f}" for p in card["positions"]
                                 if p["survival"] is not None and p["coverage"] is not None)
            cond_yield = " ".join(
                f"{p['position']}:{p['conditional_acceptance']:.3f}/{p['verified_yield']:.3f}"
                for p in card["positions"]
                if p.get("conditional_acceptance") is not None and p.get("verified_yield") is not None
            )
            pos_str = positions or "-"
            if cond_yield:
                pos_str += f" [cond/yield {cond_yield}]"
            lines.append(f"{step:8s} {label:{width}s} {card['tokens_per_step']:7.3f} "
                         f"{card['decoding_requests_per_step']:8.2f} {card['verified_rows_per_step']:6.2f} "
                         f"{card['row_yield']:6.3f} {card['wasted_rows_per_step']:7.2f}  {pos_str}")
    return "\n".join(lines)


HEADLINE = ("decode geometric mean", "decode tok/s, paired", "output tok/s", "prefill ")
PAIRED = "decode tok/s, paired"
GEOMEAN = "decode geometric mean"


def floor_metric(metric: str) -> bool:
    """Rows a recorded A/A floor judges: a run step's paired decode row and an engine grid
    step's geometric mean. Every other headline row keeps the run's own repeat."""
    return metric == PAIRED or metric.startswith(GEOMEAN)


def _step_rows(comparison: dict | None, step: str) -> dict:
    """A comparison's rows of one step by metric, or nothing when the step is absent or skipped."""
    steps = (comparison or {}).get("steps", {})
    if step not in steps or "skipped" in steps[step]:
        return {}
    return {row["metric"]: row for row in steps[step][1].get("rows", [])}


def _usable(row: dict | None) -> bool:
    if row is None or row.get("ci95_pct") is None:
        return False
    return row["metric"] != PAIRED or row.get("low_pct") is not None


def _sides(row: dict) -> tuple[float, float]:
    """The interval's width below and above the change (a paired row's sides differ)."""
    low, high = row.get("low_pct"), row.get("high_pct")
    below = row["change_pct"] - low if low is not None else row["ci95_pct"]
    above = high - row["change_pct"] if high is not None else row["ci95_pct"]
    return below, above


def boot_term(candidate_bound: float, reference_bound: float | None, candidate_boots: int,
              reference_boots: int) -> float:
    """The boot noise left in a change averaged over ``candidate_boots`` boots of the
    candidate and ``reference_boots`` of the reference, from bounds on one boot against
    another (each the larger of a recorded A/A floor and an observed repeat): a pair's
    difference carries two boots, so each side contributes bound^2 / (2 x its boots). With
    one bound for both sides this is bound x sqrt((1/b + 1/r) / 2): bound for one boot of
    each, x0.866 for two candidate boots, x0.707 for two of each."""
    reference_bound = candidate_bound if reference_bound is None else reference_bound
    return math.sqrt(candidate_bound ** 2 / (2 * candidate_boots) + reference_bound ** 2 / (2 * reference_boots))


def with_floor(reference_to_candidate: dict, repeat: dict, *, floors: dict | None = None,
               reference_to_repeat: dict | None = None, reference_repeat: dict | None = None,
               reference_again_to_candidate: dict | None = None,
               reference_again_to_repeat: dict | None = None) -> list[dict]:
    """Headline rows of a reference -> candidate suite comparison, judged against the run's
    own repeat (candidate -> candidate again on another boot). A boot carries a few tenths
    of a percent of its own that no within-run interval sees (on one system the same build
    moved -0.44% to +0.52% on the grid between boots), so a change counts only beyond its
    interval plus the repeat's own change.

    A paired row's interval is a few hundredths of a percent, so the boot is nearly all of
    its uncertainty, and one repeat is a single draw of it: judged against that alone, a
    build would differ from itself about half the time. ``floors`` gives such rows (and an
    engine grid step's geometric mean) a recorded A/A bound by step id: the 95% bound of
    one boot against another (in %) over past repeats. The run's own repeat widens it when
    larger. With ``reference_to_repeat`` the change is the mean over both candidate boots,
    whose boot term is smaller by sqrt(3/4). The margin is the interval and the boot term
    in quadrature.

    With the reference's own repeat (``reference_repeat``: reference -> reference again,
    and the reference's second boot against both candidate boots), every headline row is
    the mean over all four pairings, and the boot term counts both boots on each side
    (``boot_term``): x0.707 of one pair's. Floored rows bound each side by the larger of the
    floor and that side's repeat; other rows by the repeats themselves, added to the
    interval as before. Without it, rows are judged as they always were."""
    floors = floors or {}
    rows = []
    for step, outcome in reference_to_candidate["steps"].items():
        if "skipped" in outcome or step not in repeat["steps"] or "skipped" in repeat["steps"][step]:
            continue
        schema, result = outcome
        if "rows" not in result:
            continue
        again = _step_rows(repeat, step)
        second = _step_rows(reference_to_repeat, step)
        own = _step_rows(reference_repeat, step)
        third = _step_rows(reference_again_to_candidate, step)
        fourth = _step_rows(reference_again_to_repeat, step)
        window = next((r for r in result["rows"] if r["metric"] == "output tok/s"), None)
        # The paired row is the step's verdict row; the window row follows it.
        for row in sorted(result["rows"], key=lambda r: r["metric"] != PAIRED):
            metric = row["metric"]
            if not metric.startswith(HEADLINE) or metric not in again or row["ci95_pct"] is None:
                continue
            floored = floor_metric(metric) and step in floors
            if metric == PAIRED and not floored:
                continue  # its interval alone would miscall; only a recorded floor judges it
            repeat_pct = again[metric]["change_pct"]
            reference_repeat_pct = own[metric]["change_pct"] if metric in own else None
            # Pairings (reference boot, candidate boot): the first always; the candidate's
            # second boot for floored rows or whenever the reference's second boot is used.
            pairings = [(1, 1, row)]
            if reference_repeat_pct is not None and _usable(third.get(metric)):
                pairings.append((2, 1, third[metric]))
            if (floored or len(pairings) > 1) and _usable(second.get(metric)):
                pairings.append((1, 2, second[metric]))
                if len(pairings) == 3 and _usable(fourth.get(metric)):
                    pairings.append((2, 2, fourth[metric]))
            if not _usable(row):
                continue
            reference_boots = len({r for r, _, _ in pairings})
            candidate_boots = len({c for _, c, _ in pairings})
            used = [p for _, _, p in pairings]
            # Grid rows are step times; every other row says which way is better.
            higher_is_better = row.get("higher_is_better", not metric.startswith(GEOMEAN))
            change = sum(p["change_pct"] for p in used) / len(used)
            out = {"step": step, "metric": metric, "change_pct": change, "ci95_pct": row["ci95_pct"],
                   "repeat_pct": repeat_pct, "boots": candidate_boots, "reference_boots": reference_boots,
                   "reference_repeat_pct": reference_repeat_pct if reference_boots == 2 else None,
                   "floor_pct": None}
            if floored:
                # The interval's side toward no change decides; each side keeps its own width.
                below = max(_sides(p)[0] for p in used)
                above = max(_sides(p)[1] for p in used)
                out["ci95_pct"] = below if change >= 0 else above
                out["recorded_floor_pct"] = floors[step]
                candidate_bound = max(floors[step], abs(repeat_pct))
                reference_bound = (max(floors[step], abs(reference_repeat_pct)) if reference_boots == 2 else None)
                out["floor_pct"] = boot_term(candidate_bound, reference_bound, candidate_boots, reference_boots)
                out["margin_pct"] = math.hypot(out["ci95_pct"], out["floor_pct"])
                if window is not None and metric == PAIRED:
                    out["window"] = {"change_pct": window["change_pct"], "ci95_pct": window["ci95_pct"]}
            else:
                out["ci95_pct"] = max(p["ci95_pct"] for p in used)
                reference_bound = abs(reference_repeat_pct) if reference_boots == 2 else None
                out["boot_pct"] = boot_term(abs(repeat_pct), reference_bound, candidate_boots, reference_boots)
                out["margin_pct"] = out["ci95_pct"] + out["boot_pct"]
            if abs(out["change_pct"]) <= out["margin_pct"]:
                out["verdict"] = "same"
            else:
                out["verdict"] = "better" if (out["change_pct"] > 0) == higher_is_better else "worse"
            rows.append(out)
    return rows


def _boots_note(row: dict) -> str:
    if row.get("reference_boots", 1) == 2:
        return "both boots of each"
    return "both candidate boots" if row["boots"] == 2 else ""


def format_floor(rows: list[dict], reference: str, candidate: str, repeat: str,
                 reference_repeat: str | None = None, floors_note: str | None = None) -> str:
    averaged = reference_repeat is not None and any(row.get("reference_boots", 1) == 2 for row in rows)
    head = f"verdicts: {reference} -> {candidate}, against the run's own repeat ({candidate} -> {repeat})"
    if averaged:
        head += (f" and the reference's ({reference_repeat}); each change is the mean over both boots of each "
                 f"({candidate}, {repeat}; {reference}, {reference_repeat})")
    lines = [head, f"{'metric':36s} {'change':>8s} {'±95%':>7s} {'repeat':>8s} {'floor':>7s} {'margin':>7s}  verdict"]
    for row in rows:
        floor = f"{row['floor_pct']:6.2f}%" if row["floor_pct"] is not None else f"{'-':>7s}"
        line = (f"{row['step'] + ': ' + row['metric']:36s} {row['change_pct']:+7.2f}% {row['ci95_pct']:6.2f}% "
                f"{row['repeat_pct']:+7.2f}% {floor} {row['margin_pct']:6.2f}%  {row['verdict']}")
        notes = [_boots_note(row)] if _boots_note(row) else []
        if row.get("reference_repeat_pct") is not None:
            notes[-1] += f", reference repeat {row['reference_repeat_pct']:+.2f}%"
        if row["floor_pct"] is not None:
            notes.append(f"window tok/s {row['window']['change_pct']:+.2f}% ±{row['window']['ci95_pct']:.2f}%"
                         if row.get("window") else "recorded A/A floor")
        if notes:
            line += f" ({'; '.join(notes)})"
        lines.append(line)
    if floors_note:
        lines.append(floors_note)
    if any(row["floor_pct"] is not None for row in rows):
        lines.append("paired rows: margin = ±95% (over requests) and floor in quadrature, where floor is the boot "
                     "term of the boots averaged, each boot bounded by the recorded A/A bound or its repeat when "
                     "larger (the grid's geometric mean likewise when it has a recorded floor); other rows: "
                     "±95% + |repeat|" + (", over the boots averaged" if averaged else ""))
    return "\n".join(lines)
