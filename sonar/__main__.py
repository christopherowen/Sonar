"""Sonar command line: ``run`` measures a live server in a steady state, ``engine`` times its
steps, ``model`` records what it computes, ``prefill`` and ``stall`` time long prompts,
``suite`` runs a fixed set of them, ``compare`` and ``table`` judge results; ``determinism``,
``streams``, ``acceptance``, ``single``, ``ttft``, ``mixed``, ``matrix`` and ``watch`` are
the quick probes, the gate and the point matrix around them."""

import argparse
import datetime
import gzip
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from . import (SCHEMA, __version__, acceptance, agents, api, behaviour, canonical, check, climb, computer, determinism, engine,
               load, machines, matrix, model_evidence, power, prefill, probes, prompts, recall, repeatability, report, returning,
               rewrite, sanity, score, sessions, site, stall, startup, streams, suite, trace, verdict, versions, workload)

# The tests that need nothing beyond a chat server, each a module with its own arguments.
ANY_ENGINE = (repeatability, returning, rewrite, api, score, recall, sessions, agents, computer, check, startup, climb, sanity)

_SCALAR_ARRAY_RE = re.compile(
    r"\[\n\s+((?:(?:-?\d+(?:\.\d+)?(?:e[+-]?\d+)?|true|false|null|\"[^\"\\\n]*\"),?\n\s+)+)\]"
)


def model_id(base_url: str) -> str:
    with urllib.request.urlopen(base_url.rstrip("/") + "/v1/models", timeout=60) as response:
        return json.load(response)["data"][0]["id"]


def format_json(value: dict) -> str:
    """Pretty JSON with leaf arrays of scalars (such as request_table rows) on one line."""
    text = json.dumps(value, indent=1)
    return _SCALAR_ARRAY_RE.sub(
        lambda match: "[" + ", ".join(part.strip().rstrip(",") for part in match.group(1).strip().splitlines()) + "]",
        text,
    ) + "\n"


def write_json(path: str, value: dict) -> None:
    """Pretty JSON, gzip-compressed when the path ends in .gz."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "wt", encoding="utf-8") as handle:
        if path.endswith(".gz"):
            json.dump(value, handle, indent=None)
        else:
            handle.write(format_json(value))


def read_json(path: str) -> dict:
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as handle:
        return json.load(handle)


def started() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def progress(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def finish(args: argparse.Namespace, schema: str, began: str, model: str, workload_record: dict, parts: dict,
           line: dict, *, part: str = "") -> None:
    """Write a command's result and print its one-line summary. ``part`` completes the test's version."""
    if args.output:
        write_json(args.output, versions.stamp(schema, part) | {
            "started_utc": began, "label": args.label, "server": {"url": args.url, "model": model},
            "workload": workload_record, **parts})
    print(json.dumps({"summary": f"sonar {args.command}", "label": args.label, **line, "output": args.output}), flush=True)


def command_run(args: argparse.Namespace) -> int:
    prompt_set = prompts.load(args.prompts)
    spec = load.Load(mode=args.mode, concurrency=args.concurrency, rate=args.rate,
                     warmup_s=args.warmup, duration_s=args.duration, batches=args.batches,
                     max_tokens=args.max_tokens, fixed_length=not args.natural_length,
                     seed=args.seed, context_tokens=args.context, long_share=args.long_share,
                     long_tokens=args.long_tokens)
    extra = json.loads(args.extra_body) if args.extra_body else {}
    model = args.model or model_id(args.url)
    started = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    raw = load.run(args.url, model, prompt_set, spec, vllm=not args.no_vllm, extra_body=extra)
    summary = report.summarize(raw, slo_ttft_s=args.slo_ttft, slo_tpot_ms=args.slo_tpot,
                               slo_long_ttft_s=args.slo_long_ttft, slo_gap_ms=args.slo_gap)
    result = {
        **versions.stamp(SCHEMA), "started_utc": started, "label": args.label,
        "server": {"url": args.url, "model": model, "adapter": "openai" if args.no_vllm else "vllm"},
        "workload": spec.describe() | {"prompts": args.prompts, "prompt_count": len(prompt_set),
                                       "prompts_sha256": prompts.digest(prompt_set),
                                       "extra_body": extra},
        "summary": summary,
        # Small (a row a request): compare pairs two runs' requests by it.
        "request_table": report.request_table(raw),
    }
    if raw.get("documents"):
        result["documents"] = raw["documents"]
    if args.save_requests:
        origin = raw["start"]
        result["requests"] = [
            {key: (round(value - origin, 4) if key in ("sent", "first", "end") and value is not None else value)
             for key, value in record.items() if key != "events"}
            | {"events": [[round(t - origin, 4), n] for t, n in record["events"]]}
            for record in raw["records"]]
    if args.output:
        write_json(args.output, result)
    tps = summary.get("output_tps", {})
    line = {"summary": f"sonar {spec.mode}", "label": args.label, "mode": spec.mode,
            "concurrency": spec.concurrency if spec.mode != "poisson" else None,
            "rate": spec.rate if spec.mode == "poisson" else None,
            "tps_mean": tps.get("mean"), "ci95_pct": tps.get("ci95_pct"), "windows": tps.get("n"),
            "steps_per_s": summary.get("server", {}).get("steps_per_s", {}).get("mean"),
            "tokens_per_step": summary.get("server", {}).get("output_tokens_per_step", {}).get("mean"),
            "context_tokens": spec.context_tokens or None,
            "prefix_cache_hit_rate": summary.get("server", {}).get("prefix_cache_hit_rate", {}).get("mean"),
            "ttft_p50_s": summary["latency"]["ttft_s"].get("p50"),
            "tpot_p50_ms": summary["latency"]["tpot_ms"].get("p50"),
            "longest_pause_s": summary["latency"]["pauses"]["max_s"],
            "failed": summary["requests"]["failed"],
            "foreign_requests": summary["requests"]["foreign"], "output": args.output}
    print(json.dumps(line), flush=True)
    if summary["requests"]["foreign"]:
        print(f"sonar: {summary['requests']['foreign']} foreign requests finished during the run: "
              "the server was not serving this run alone", file=sys.stderr, flush=True)
        return 3
    return 1 if summary["requests"]["failed"] else 0


def command_engine(args: argparse.Namespace) -> int:
    if args.grid == "default":
        longest = args.max_context or engine.max_model_len(args.url)
        shapes = engine.default_shapes(drafts=args.drafts, max_context=longest, prefill=args.prefill,
                                       max_requests=args.max_requests)
    else:
        with open(args.grid, encoding="utf-8") as handle:
            shapes = json.load(handle)
    started = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    raw = engine.run(args.url, shapes, replays=args.replays, warmup=args.warmup, settle=args.settle)
    rows = engine.summarize(raw)
    result = {**versions.stamp(engine.SCHEMA), "started_utc": started, "label": args.label,
              "server": {"url": args.url, "workers": raw["workers"], "rank": raw["rank"],
                         "prefix_cache_reset": raw["prefix_cache_reset"]},
              "workload": {"grid": args.grid, "replays": args.replays, "warmup": args.warmup,
                           "settle": raw["settle"], "drafts": args.drafts, "prefill": args.prefill,
                           "max_requests": args.max_requests},
              "engine": rows}
    if args.output:
        write_json(args.output, result)
    for row in rows:
        d = row["step_ms"]
        print(f"{row['label']:32s} {d['mean']:9.3f} ms ±{d['ci95_pct'] or 0:.2f}%", file=sys.stderr)
    widest = max((row["step_ms"].get("ci95_pct") or 0) for row in rows)
    print(json.dumps({"summary": "sonar engine", "label": args.label, "shapes": len(rows),
                      "widest_ci95_pct": widest, "prefix_cache_reset": raw["prefix_cache_reset"],
                      "output": args.output}), flush=True)
    return 0 if raw["prefix_cache_reset"] else 1


def command_model(args: argparse.Namespace) -> int:
    prompt_set = prompts.load(args.prompts)[:args.limit or None]
    extra = json.loads(args.extra_body) if args.extra_body else {}
    model = args.model or model_id(args.url)
    started = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    generated = behaviour.generate(args.url, model, prompt_set, concurrency=args.concurrency,
                                   max_tokens=args.max_tokens, fixed_length=args.fixed_length,
                                   extra_body=extra)
    sequences, source = generated["sequences"], "self"
    if args.corpus:
        sequences, source = read_json(args.corpus)["generation"]["sequences"], args.corpus
    scores, score_seconds = None, None
    if not args.no_score:
        began = time.monotonic()
        scores = behaviour.score(args.url, model, sequences, top=args.top, concurrency=args.score_concurrency)
        score_seconds = round(time.monotonic() - began, 2)
    result = {**versions.stamp(behaviour.SCHEMA), "started_utc": started, "label": args.label, "server": {"url": args.url, "model": model},
              "workload": {"prompts": args.prompts, "prompt_count": len(prompt_set),
                           "prompts_sha256": prompts.digest(prompt_set), "concurrency": args.concurrency,
                           "max_tokens": args.max_tokens, "fixed_length": args.fixed_length,
                           "top": args.top, "extra_body": extra},
              "generation": generated,
              "corpus": {"source": source, "sha256": behaviour.corpus_digest(sequences),
                         "sequences": sum(1 for s in sequences if not s.get("error"))},
              "scores": scores, "score_seconds": score_seconds,
              "self_agreement": behaviour.self_agreement(scores) if scores and source == "self" else None}
    if args.output:
        write_json(args.output, result)
    failed = sum(1 for s in generated["sequences"] + (scores or []) if s.get("error"))
    agreement = result["self_agreement"] or {}
    print(json.dumps({"summary": "sonar model", "label": args.label,
                      "acceptance_length": generated["acceptance"].get("acceptance_length"),
                      "outputs_sha256": behaviour.corpus_digest(generated["sequences"]),
                      "rank1_fraction": agreement.get("rank1_fraction"),
                      "perplexity": agreement.get("perplexity"), "generate_s": generated["seconds"],
                      "score_s": score_seconds, "failed": failed, "output": args.output}), flush=True)
    return 1 if failed else 0


def compare_results(base: dict, candidate: dict, tolerance: float) -> tuple[str, dict]:
    """The comparison of two results of one kind and one version of the test; a result recorded
    under an earlier name or version of its schema compares with a current one."""
    try:
        base, candidate = versions.present(base), versions.present(candidate)
        schema = canonical(base.get("schema"))
        if schema != canonical(candidate.get("schema")):
            raise versions.VersionError(f"different result kinds: {base.get('schema')} vs {candidate.get('schema')}")
        versions.same(base, candidate)
    except versions.VersionError as error:
        raise SystemExit(f"sonar compare: {error}") from error
    if schema == behaviour.SCHEMA:
        return schema, behaviour.compare(base, candidate)
    if schema == engine.SCHEMA:
        return schema, engine.compare(base, candidate, tolerance_pct=tolerance)
    if schema == prefill.SCHEMA:
        return schema, prefill.compare(base["prefill"], candidate["prefill"], tolerance_pct=tolerance)
    if schema == stall.SCHEMA:
        return schema, stall.compare(base["stall"], candidate["stall"], tolerance_pct=tolerance)
    for module in ANY_ENGINE:
        if schema == module.SCHEMA:
            return schema, module.compare(base, candidate, tolerance_pct=tolerance)
    return schema, report.compare(base, candidate, tolerance_pct=tolerance)


def format_result(schema: str, result: dict, labels: list[str]) -> str:
    if schema == behaviour.SCHEMA:
        return behaviour.format_comparison(result, labels[0], labels[1])
    return report.format_comparison(result, labels[0][:12], labels[1][:12])


def command_compare(args: argparse.Namespace) -> int:
    if os.path.isdir(args.base) and os.path.isdir(args.candidate):
        result = suite.compare(read_json, args.base, args.candidate,
                               lambda b, c: compare_results(b, c, args.tolerance))
        labels = [label or path for label, path in zip(result["labels"], (args.base, args.candidate))]
        print(f"suite {result['suite']} ({result['suite_sha256'][:12]}): {labels[0]} -> {labels[1]}")
        for step, outcome in result["steps"].items():
            print(f"\n== {step}")
            print(f"skipped: {outcome['skipped']}" if "skipped" in outcome else format_result(*outcome, labels))
        if args.json:
            print(json.dumps(result))
        return 0
    runs = [read_json(path) for path in (args.base, args.candidate)]
    labels = [run.get("label") or path for run, path in zip(runs, (args.base, args.candidate))]
    schema, result = compare_results(runs[0], runs[1], args.tolerance)
    print(format_result(schema, result, labels))
    if args.json:
        print(json.dumps(result))
    return 0


def command_spread(args: argparse.Namespace) -> int:
    runs = [read_json(path) for path in args.grids]
    against = [read_json(path) for path in args.against] if args.against else None
    try:
        versions.same(*runs, *(against or []))
    except versions.VersionError as error:
        raise SystemExit(f"sonar spread: {error}") from error
    result = engine.spread(runs, against)
    print(engine.format_spread(result))
    if args.json:
        print(json.dumps(result))
    return 0


def command_prefill(args: argparse.Namespace) -> int:
    model = args.model or model_id(args.url)
    longest = engine.max_model_len(args.url)
    sizes = [int(size) for size in args.sizes.split(",")]
    skipped = [size for size in sizes if longest and size > longest - 1024]
    extra = json.loads(args.extra_body) if args.extra_body else {}
    started = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    samples = prefill.run(args.url, model, [s for s in sizes if s not in skipped], repeats=args.repeats,
                          vllm=not args.no_vllm, extra_body=extra, **({"replay": True} if args.replay else {}),
                          log=lambda message: print(message, file=sys.stderr, flush=True))
    rows = prefill.summarize(samples)
    result = {**versions.stamp(prefill.SCHEMA), "started_utc": started, "label": args.label,
              "server": {"url": args.url, "model": model, "max_model_len": longest},
              "workload": {"sizes": sizes, "repeats": args.repeats, "skipped": skipped, "extra_body": extra,
                           "question": prefill.QUESTION, "replay": args.replay,
                           "adapter": "openai" if args.no_vllm else "vllm"},
              "prefill": rows, "samples": samples}
    if args.output:
        write_json(args.output, result)
    failed = sum(row["failed"] for row in rows)
    print(json.dumps({"summary": "sonar prefill", "label": args.label,
                      "tps": {row["size"]: row["tps"].get("mean") for row in rows},
                      "ci95_pct": {row["size"]: row["tps"].get("ci95_pct") for row in rows},
                      "skipped": skipped, "failed": failed, "output": args.output}), flush=True)
    return 1 if failed else 0


def command_stall(args: argparse.Namespace) -> int:
    model = args.model or model_id(args.url)
    longest = engine.max_model_len(args.url)
    sizes = [int(size) for size in args.sizes.split(",")]
    skipped = [size for size in sizes if longest and size > longest - 1024]
    extra = json.loads(args.extra_body) if args.extra_body else {}
    started = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    probes = tuple(float(offset) for offset in args.probes.split(",")) if args.probes else ()
    samples = stall.run(args.url, model, [s for s in sizes if s not in skipped], streams=args.streams,
                        max_tokens=args.max_tokens, warmup_s=args.warmup, tail_s=args.tail, repeats=args.repeats,
                        vllm=not args.no_vllm, extra_body=extra, probes=probes, probe_tokens=args.probe_tokens,
                        probe_max_tokens=args.probe_max_tokens, control=args.control,
                        log=lambda message: print(message, file=sys.stderr, flush=True))
    rows = stall.summarize(samples)
    result = {**versions.stamp(stall.SCHEMA), "started_utc": started, "label": args.label,
              "server": {"url": args.url, "model": model, "max_model_len": longest},
              "workload": {"sizes": sizes, "streams": args.streams, "max_tokens": args.max_tokens,
                           "warmup_s": args.warmup, "tail_s": args.tail, "repeats": args.repeats, "skipped": skipped,
                           "probes": list(probes), "probe_tokens": args.probe_tokens,
                           "probe_max_tokens": args.probe_max_tokens, "control": args.control,
                           "adapter": "openai" if args.no_vllm else "vllm",
                           "extra_body": extra, "question": prefill.QUESTION},
              "stall": rows}
    if getattr(args, "save_samples", False):
        result["samples"] = samples
    if args.output:
        write_json(args.output, result)
    failed = sum(row["failed"] for row in rows)
    print(json.dumps({"summary": "sonar stall", "label": args.label,
                      "stall_s": {row["size"]: row["stall_s"].get("mean") for row in rows},
                      "during_mean_s": {row["size"]: row["during_mean_s"].get("mean") for row in rows},
                      "long_share": {row["size"]: row["long_share"].get("mean") for row in rows},
                      "before_p50_s": {row["size"]: row["before_p50_s"].get("mean") for row in rows},
                      "tps": {row["size"]: row["tps"].get("mean") for row in rows},
                      "skipped": skipped, "failed": failed, "output": args.output}), flush=True)
    return 1 if failed else 0


def command_suite(args: argparse.Namespace) -> int:
    definition = suite.load(args.suite)
    try:
        build = site.described(engine=args.engine, version=args.engine_version, seats=args.seats, machines=[*args.node, *args.power_node],
                               released=not args.unreleased, weights=args.weights, missing=args.missing)
    except site.SiteError as error:
        raise SystemExit(f"sonar suite: {error}") from error
    if args.resume:
        try:
            suite.interrupted(Path(args.out), definition, args.label)
        except ValueError as error:
            raise SystemExit(f"--resume: {error}") from error
    metadata = None
    if args.metadata:
        with open(args.metadata, encoding="utf-8") as handle:
            metadata = json.load(handle)
    options = {}
    if args.power_meter and not args.power_node:
        raise SystemExit("--power-meter needs --power-node for every machine the meters cover")
    if args.power_node:
        try:
            watch = options["power"] = power.PowerWatch(args.power_node, args.power_meter)
        except ValueError as error:
            raise SystemExit(f"--power-node: {error}") from error
    nodes = list(dict.fromkeys([*args.node, *args.power_node]))
    described = {}
    started_up = None
    if args.startup:
        try:
            started_up = versions.present(read_json(args.startup))
        except (OSError, ValueError) as error:
            raise SystemExit(f"--startup: {error}") from error
        if canonical(started_up.get("schema")) != startup.SCHEMA or started_up["summary"]["error"]:
            raise SystemExit(f"--startup: {args.startup} is not the result of a start that worked")
    if nodes:
        try:
            described = {"machines": machines.describe(nodes)}
        except (RuntimeError, OSError, subprocess.TimeoutExpired) as error:
            if options:
                options["power"].close()
            raise SystemExit(f"--node: {error}") from error
        for number, found in enumerate(described["machines"], 1):
            if missing := [name for name in machines.NEEDED if not found.get(name)]:
                progress(f"sonar: machine {number} of {len(nodes)} doesn't say its {' or '.join(missing)}; "
                         "the engine page can't take this run")
    else:
        progress("sonar: the machines' model, kernel and driver go unrecorded; name each one with --node")
    try:
        if options:
            try:
                watch.wait_ready()
            except RuntimeError as error:
                raise SystemExit(f"--power-node: {error}") from error
            if watch.scope == "gpu":
                progress("sonar: only GPU power can be read here; on a DGX Spark, "
                         "'sudo python3 sonar/power_sensor.py on' turns on the whole machine's sensor")
        index = suite.run(main, args.url, definition, args.out, label=args.label, corpus=args.corpus,
                          metadata=metadata, log=progress, model_evidence=model_evidence.from_environment(), startup=started_up,
                          longest=args.longest, seats=args.seats, resume=args.resume, build=build, **options, **described)
    finally:
        if options:
            watch.close()
    failed = [step["id"] for step in index["steps"] if step["exit"] != 0 and not step.get("left_out")]
    if index.get("model_evidence", {}).get("required_evidence_passed") is False and "model" not in failed:
        failed.append("model-required-evidence")
    print(json.dumps({"summary": "sonar suite", "suite": definition["name"],
                      "suite_sha256": index["suite_sha256"][:12], "label": args.label, "out": args.out,
                      "seconds": {step["id"]: step["seconds"] for step in index["steps"]}, "failed": failed}),
          flush=True)
    return 1 if failed else 0


def command_table(args: argparse.Namespace) -> int:
    names, reference_repeat = verdict.names_for(args)
    verdict.table(args.runs, names, verdict.load_floors(args.floors), compare_results, read_json, main,
                  tolerance=args.tolerance, reference_repeat=reference_repeat, floors_note=args.floors_note,
                  warning=args.warning)
    return 0


def command_suites(args: argparse.Namespace) -> int:
    for name in suite.builtin_names():
        definition = suite.load(name)
        print(f"{name:16s} {suite.digest(definition)[:12]}  {definition.get('description', '')}")
    return 0


def add_probe(sub, name: str, module, help_text: str) -> None:
    parser = sub.add_parser(name, help=help_text)
    module.add_arguments(parser)
    parser.set_defaults(func=module.command)


def build_parser() -> argparse.ArgumentParser:
    """The command line, without running anything (callers validate arguments with it)."""
    parser = argparse.ArgumentParser(prog="sonar", description="Measurements and verdicts for OpenAI-compatible LLM servers.")
    parser.add_argument("--version", action="version", version=f"sonar {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="measure a live OpenAI-compatible server")
    run.add_argument("url", help="base URL, e.g. http://127.0.0.1:8000")
    run.add_argument("--mode", choices=("closed", "poisson", "burst"), default="closed")
    run.add_argument("--concurrency", type=int, default=8, help="closed and burst: requests in flight")
    run.add_argument("--rate", type=float, default=1.0, help="poisson: requests per second")
    run.add_argument("--warmup", type=float, default=60.0, help="seconds before the window")
    run.add_argument("--duration", type=float, default=300.0, help="window length in seconds")
    run.add_argument("--batches", type=int, default=10, help="sub-windows for the intervals")
    run.add_argument("--max-tokens", type=int, default=256)
    run.add_argument("--natural-length", action="store_true",
                     help="let requests stop at end of sequence (default: exactly --max-tokens each)")
    run.add_argument("--prompts", default="default", help="prompt set name or JSONL path")
    run.add_argument("--context", type=int, default=0, metavar="TOKENS",
                     help="closed: each stream keeps its own cached document of about TOKENS tokens "
                          "before every question (decode at depth)")
    run.add_argument("--long-share", type=float, default=0.0, metavar="SHARE",
                     help="poisson: this share of the arrivals carries a new document (0 to 1)")
    run.add_argument("--long-tokens", type=int, default=24576, help="poisson: about how long that document is")
    run.add_argument("--seed", type=int, default=0, help="orders the prompts and the arrivals")
    run.add_argument("--model", help="model id (default: the server's first)")
    run.add_argument("--extra-body", help="JSON merged into every request body")
    run.add_argument("--no-vllm", action="store_true",
                     help="plain OpenAI requests (no cache_salt, ignore_eos, per-chunk usage)")
    run.add_argument("--slo-ttft", type=float, help="goodput: time to first token limit, seconds")
    run.add_argument("--slo-tpot", type=float, help="goodput: time per output token limit, ms")
    run.add_argument("--slo-long-ttft", type=float, help="goodput: the long arrivals' own first-token limit, seconds")
    run.add_argument("--slo-gap", type=float, help="goodput: limit on a request's p99 pause between pieces of text, ms")
    run.add_argument("--label", help="name for tables")
    run.add_argument("--output", help="write the full result JSON here")
    run.add_argument("--save-requests", action="store_true", help="keep every request's timeline")
    run.set_defaults(func=command_run)
    grid = sub.add_parser("engine", help="time identical dummy steps inside the server (engine cost grid)")
    grid.add_argument("url", help="base URL of a server with the dev-mode collective RPC")
    grid.add_argument("--grid", default="default", help="'default' or a JSON file of shapes")
    grid.add_argument("--replays", type=int, default=100, help="timed rounds over every shape")
    grid.add_argument("--warmup", type=int, default=2, help="untimed runs per shape first")
    grid.add_argument("--settle", type=int, default=1,
                      help="untimed runs of the same shape before each timed one (switching shapes "
                           "rebuilds the dummy metadata, the harness's cost)")
    grid.add_argument("--prefill", action="store_true",
                      help="add 8K prefill chunks (dummy prefill does not track real prefill)")
    grid.add_argument("--drafts", type=int, default=5, help="drafts per request in verify rows")
    grid.add_argument("--max-context", type=int, help="longest context (default: the server's)")
    grid.add_argument("--max-requests", type=int, default=16,
                      help="leave out shapes of more requests than this (the server's --max-num-seqs)")
    grid.add_argument("--label", help="name for tables")
    grid.add_argument("--output", help="write the result JSON here")
    grid.set_defaults(func=command_engine)
    behave = sub.add_parser("model", help="model behaviour: greedy acceptance by draft position and "
                                          "teacher-forced log-probabilities")
    behave.add_argument("url", help="base URL, e.g. http://127.0.0.1:8000")
    behave.add_argument("--corpus", help="score this earlier model run's sequences (default: this run's own)")
    behave.add_argument("--prompts", default="default", help="prompt set name or JSONL path")
    behave.add_argument("--limit", type=int, help="first N prompts only")
    behave.add_argument("--concurrency", type=int, default=16, help="greedy requests in flight")
    behave.add_argument("--max-tokens", type=int, default=256)
    behave.add_argument("--fixed-length", action="store_true",
                        help="write exactly --max-tokens past end of sequence (default: stop there)")
    behave.add_argument("--top", type=int, default=20,
                        help="log-probabilities kept per position (vLLM's --max-logprobs, default 20)")
    behave.add_argument("--score-concurrency", type=int, default=8)
    behave.add_argument("--no-score", action="store_true", help="generation and acceptance only")
    behave.add_argument("--model", help="model id (default: the server's first)")
    behave.add_argument("--extra-body", help="JSON merged into every generation request body")
    behave.add_argument("--label", help="name for tables")
    behave.add_argument("--output", help="write the result JSON here (.gz to compress)")
    behave.set_defaults(func=command_model)
    spreads = sub.add_parser("spread", help="boot-to-boot spread of engine grids (one grid per boot)")
    spreads.add_argument("grids", nargs="+", help="engine results of one build, each from its own boot")
    spreads.add_argument("--against", nargs="+", help="another set to compare, boots as the samples")
    spreads.add_argument("--json", action="store_true")
    spreads.set_defaults(func=command_spread)
    cold = sub.add_parser("prefill", help="cold prefill rate on real-text prompts of fixed sizes")
    cold.add_argument("url", help="base URL, e.g. http://127.0.0.1:8000")
    cold.add_argument("--sizes", default="32768,262144", help="prompt sizes in tokens, comma-separated")
    cold.add_argument("--repeats", type=int, default=3)
    cold.add_argument("--model", help="model id (default: the server's first)")
    cold.add_argument("--extra-body", help="JSON merged into every request body")
    cold.add_argument("--replay", action="store_true", help="send each prompt a second time straight after the first")
    cold.add_argument("--no-vllm", action="store_true",
                      help="plain chat for any engine: prompts sized from the prompt tokens it reports, cold by a "
                           "random first line, and refused when it says it reused them")
    cold.add_argument("--label", help="name for tables")
    cold.add_argument("--output", help="write the result JSON here")
    cold.set_defaults(func=command_prefill)
    waits = sub.add_parser("stall", help="decode stalls of concurrent streams while a long cold prompt prefills")
    waits.add_argument("url", help="base URL, e.g. http://127.0.0.1:8000")
    waits.add_argument("--sizes", default="131072", help="document sizes in tokens, comma-separated")
    waits.add_argument("--streams", type=int, default=8, help="decoding streams")
    waits.add_argument("--max-tokens", type=int, default=16384,
                       help="each stream's output budget; it must outlast warm-up and prefill")
    waits.add_argument("--warmup", type=float, default=20.0, help="seconds of decoding before the document")
    waits.add_argument("--tail", type=float, default=2.0, help="seconds of decoding after its first token")
    waits.add_argument("--probes", default="",
                       help="seconds after the document to send short cold requests, comma-separated "
                            "(their time to first token while it prefills); leave them free slots")
    waits.add_argument("--probe-tokens", type=int, default=500, help="each probe's prompt size in tokens")
    waits.add_argument("--probe-max-tokens", type=int, default=64, help="each probe's output budget")
    waits.add_argument("--repeats", type=int, default=3)
    waits.add_argument("--model", help="model id (default: the server's first)")
    waits.add_argument("--extra-body", help="JSON merged into every request body")
    waits.add_argument("--control", action="store_true",
                       help="send the same probes without the document first, on the same streams")
    waits.add_argument("--no-vllm", action="store_true", help="plain chat for any engine (see prefill --no-vllm)")
    waits.add_argument("--label", help="name for tables")
    waits.add_argument("--output", help="write the result JSON here")
    waits.add_argument("--save-samples", action="store_true",
                       help="keep every repeat's raw overlapping stream gaps")
    waits.set_defaults(func=command_stall)
    fixed = sub.add_parser("suite", help="run a fixed set of measurements (a built-in suite or a JSON file)")
    fixed.add_argument("url", help="base URL, e.g. http://127.0.0.1:8000")
    fixed.add_argument("--suite", default="standard", help="built-in suite name (sonar suites) or JSON path")
    fixed.add_argument("--out", required=True, help="directory for every step's result and suite.json")
    fixed.add_argument("--corpus", help="model steps score this model result's text (the first arm's)")
    fixed.add_argument("--label", help="name for tables")
    fixed.add_argument("--metadata", metavar="JSON",
                       help="a JSON file recorded in suite.json as given (the deployment's identity)")
    fixed.add_argument("--node", action="append", default=[], metavar="MACHINE",
                       help="record this machine's model, kernel and NVIDIA driver, 'local' or an ssh name (repeat for each "
                            "one that serves the model; every --power-node is recorded too)")
    fixed.add_argument("--startup", metavar="JSON", help="keep this result of 'sonar startup', for the start being measured, with the run")
    fixed.add_argument("--longest", type=int, metavar="TOKENS",
                       help="the longest prompt the engine is configured to take, when its model list doesn't say; "
                            "nothing longer is tried")
    fixed.add_argument("--seats", type=int, metavar="N",
                       help="requests the engine is configured to run at once; one closed loop above that is run, not every one")
    fixed.add_argument("--engine", metavar="ID",
                       help="make this a run for the engine page: the engine's id in engines.json. The run then says itself which "
                            "build it measured, and its folder can go straight into the page's lineups/ID/")
    fixed.add_argument("--engine-version", metavar="VERSION", help="with --engine: the version being measured")
    fixed.add_argument("--unreleased", action="store_true", help="with --engine: the build is not a release, so it stays off the public page")
    fixed.add_argument("--weights", metavar="NAME",
                       help="with --engine: the model it serves, when that is not the one the page is about, such as an older one")
    fixed.add_argument("--missing", action="append", default=[], metavar="NAME=REASON",
                       help="with --engine: why the page has no figure for a test, when the engine can't say so itself (repeat)")
    fixed.add_argument("--resume", action="store_true",
                       help="go on with a run that was cut short, in the same --out: the steps it finished are kept, the others run now")
    fixed.add_argument("--power-node", action="append", default=[], metavar="MACHINE",
                       help="record power and heat on this machine, 'local' or an ssh name (repeat for each one that "
                            "serves the model)")
    fixed.add_argument("--power-meter", action="append", default=[], metavar="COMMAND",
                       help="read a wall meter instead of the machines' own sensors: a command run here that prints "
                            "watts and exits (repeat until the meters cover every --power-node)")
    fixed.set_defaults(func=command_suite)
    compare = sub.add_parser("compare", help="judge a candidate run against a base run")
    compare.add_argument("base", help="a result file, or a suite run's directory")
    compare.add_argument("candidate")
    compare.add_argument("--tolerance", type=float, default=3.0,
                         help="budget in %% for metrics without an interval")
    compare.add_argument("--json", action="store_true", help="also print the comparison as JSON")
    compare.set_defaults(func=command_compare)
    verdict.add_parser(sub, command_table)
    listing = sub.add_parser("suites", help="list the built-in suites with their digests")
    listing.set_defaults(func=command_suites)
    add_probe(sub, "determinism", determinism,
              "temperature-0 determinism: the same prompts alone, together, staggered, mixed and cached")
    add_probe(sub, "repeatability", repeatability,
              "temperature-0 answers alone, beside others and after a cached prompt; any chat server")
    add_probe(sub, "returning", returning, "first token of long conversations that come back after many others")
    add_probe(sub, "rewrite", rewrite, "decode speed on new text and on small edits to a file in the prompt")
    add_probe(sub, "api", api, "which parts of the chat API work: streaming, tools, JSON, images, reasoning, counters")
    add_probe(sub, "score", score, "how well the served model predicts a fixed text (needs log-probabilities of a prompt)")
    add_probe(sub, "recall", recall, "facts found anywhere in prompts up to 1M tokens, and the time to read them")
    add_probe(sub, "climb", climb, "one conversation that grows to the engine's limit: reading speed, facts, and coming back")
    add_probe(sub, "sanity", sanity,
              "one quick pass for multi-turn KV, batch/edit repeatability, post-stop tokens, collapsed replies and rising prompt scores")
    add_probe(sub, "sessions", sessions, "many long conversations at once, each with several turns")
    add_probe(sub, "agents", agents, "small office jobs done with simulated tools, judged by the records they leave")
    add_probe(sub, "computer", computer, "finding buttons on drawn screens and working through a form")
    add_probe(sub, "check", check, "a check written for one model, from a Python file")
    add_probe(sub, "startup", startup, "how long an engine takes from its start command to its first token")
    add_probe(sub, "trace", trace, "what every Spark's GPU does during one forward pass (needs trace/ loaded into the engine)")
    add_probe(sub, "streams", streams, "N concurrent streams with N distinct prompts (a quick burst)")
    add_probe(sub, "acceptance", acceptance, "speculative-decoding acceptance per prompt, one prompt at a time")
    probes.add_parsers(sub)
    matrix.add_parser(sub)
    workload.add_parser(sub)
    site.add_parser(sub)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
