"""The engine page: what may reach it, how an engine's state is decided, and that data from
record files cannot become markup."""

import base64
import contextlib
import gzip
import io
import json
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from sonar import __main__ as cli, inside, site, trace, versions

REPOSITORY = Path(__file__).resolve().parent.parent
METRICS = {"burst": {"1": [100.0, 99.0, 101.0]}, "decode": {"code": [1.0, 1.0, 1.0]}, "prefill": {"8192": [5.0, 5.0, 5.0]},
           "arrivals": {"wall_s": [1.0, 1.0, 1.0]}, "returning": {"first_s": 2.0, "again_s": 1.0},
           "nll": {"mean": 0.87, "tokens": 10}, "api": {"passed": 1, "total": 1, "failed": []}}


def engine(name: str, slot: int, version: str = "v2") -> dict:
    return {"id": name, "name": name.title(), "url": "https://example.test/" + name, "releases": "owner/" + name,
            "slot": slot, "current": {"version": version, "checked": "2026-12-27"},
            "setups": {shape: "https://example.test/" + shape for shape in ("tp1", "tp4-ring")},
            "weights": {"text": "published", "source": "https://example.test/w"}, "math": {"text": "compared", "source": "https://example.test/m"}}


SPARK = {"model": "NVIDIA DGX Spark", "kernel": "7.0.0-1027-nvidia", "driver": "580.196.07", "page_size": 4096}


def record(name: str, version: str = "v2", **changes) -> dict:
    return {"schema": site.RECORD, "engine": name, "version": version, "released": True, "seats": 8,
            "tests": {metric: {"step": f"{metric}/1"} for metric in METRICS}, "metrics": METRICS, "missing": {}} | changes


def forward_pass(name: str, sparks: int = 4, **changes) -> dict:
    spark = {"events": [[0, 40, 0, 0], [45, 10, 1, 0]], "rows": 1, "share_us": {"experts": 4.0, "network": 1.0, "idle": 0.5, "all": 5.5}, "together_us": 0}
    return {**versions.stamp(site.TRACE), "kernels_sha256": trace.rules_digest({}), "engine": name, "version": "v2", "released": True, "shape": "tp4-ring", "what": "write", "streams": 1,
            "length_us": 5.5, "names": [["experts", "experts"], ["</script>", "network"]], "sparks": [spark] * sparks, "phases": []} | changes


class SiteTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name) / "site"
        self.write("engines.json", {"schema": site.ENGINES, "model": {"name": "Model"}, "rules": ["one"],
                                    "engines": [engine("alpha", 1), engine("beta", 2), engine("gamma", 3)]})
        self.write("lineups/first/lineup.json", {
            "schema": site.LINEUP, "title": "First", "date": "2026-12-24", "shape": "tp4-ring", "hardware": "four",
            "client": "one", "runs": 1, "source": "https://example.test", "tool": "Sonar", "notes": []})

    def write(self, name: str, value: dict, root: Path | None = None) -> None:
        path = (root or self.root) / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value), encoding="utf-8")

    def states(self, **options) -> dict:
        return {e["id"]: e["on"]["tp4-ring"]["state"] for e in site.assemble(self.root, **options)["engines"]}

    def test_state_follows_the_current_version(self):
        self.write("lineups/first/alpha.json", record("alpha", "2"))  # the leading v does not matter
        self.write("lineups/first/beta.json", record("beta", "v1"))
        self.assertEqual(self.states(), {"alpha": "current", "beta": "behind", "gamma": "unmeasured"})

    def test_a_result_counts_only_on_its_own_setup(self):
        self.write("lineups/first/alpha.json", record("alpha"))
        on = site.assemble(self.root)["engines"][0]["on"]
        self.assertEqual({shape: entry["state"] for shape, entry in on.items()}, {"tp1": "unmeasured", "tp4-ring": "current"})  # and no others
        self.write("lineups/first/lineup.json", json.loads((self.root / "lineups/first/lineup.json").read_text()) | {"shape": "tp5"})
        with self.assertRaisesRegex(site.SiteError, "shape must be one of tp1, tp2"):
            site.assemble(self.root)

    def test_an_engine_is_only_on_setups_it_is_shown_to_run_on(self):
        self.write("lineups/first/alpha.json", record("alpha"))
        for change, message in (({"setups": {"tp1": "https://example.test/tp1"}}, "doesn't list tp4-ring"), ({"setups": {"tp5": "https://example.test"}}, "setups are tp1, tp2"),
                                ({"setups": {"tp4-ring": "yes"}}, "tp4-ring needs a link"), ({"math": {"text": "trust us"}}, "math needs a link")):
            with self.subTest(message):
                self.write("engines.json", {"schema": site.ENGINES, "model": {"name": "Model"}, "rules": ["one"], "engines": [engine("alpha", 1) | change]})
                with self.assertRaisesRegex(site.SiteError, message):
                    site.assemble(self.root)

    def test_an_older_engine_list_still_reads(self):
        old = {key: value for key, value in engine("alpha", 1).items() if key not in ("setups", "weights", "math")} | {"runs_on": [1, 4], "evidence": "prompt score"}
        self.write("engines.json", {"schema": "sonar-site-engines/1", "model": {"name": "Model"}, "rules": ["one"], "engines": [old], "excluded": []})
        found = site.load_engines(self.root)["engines"][0]
        self.assertEqual((list(found["setups"]), found["math"]["text"]), (["tp1", "tp4-ring"], "prompt score"))

    def test_versions_of_one_engine_stand_side_by_side(self):
        self.write("engines.json", {"schema": site.ENGINES, "model": {"name": "Model"}, "rules": ["one"], "engines": [engine("alpha", 1, "v0.20.0"), engine("beta", 2)]})
        for number, version in enumerate(("v0.9.0", "v0.20.0", "v0.18.0")):
            self.write(f"lineups/first/alpha-{number}.json", record("alpha", version))
            self.write(f"traces/alpha-{number}.json", forward_pass("alpha", version=version))
        self.write("traces/kernels.json", {})
        data = site.assemble(self.root)
        ages = lambda items: {item["version"]: item["age"] for item in items}
        self.assertEqual(ages(data["lineups"][0]["records"]), {"v0.20.0": 0, "v0.18.0": 1, "v0.9.0": 2})  # not in the order of their letters
        self.assertEqual(ages(data["traces"]), ages(data["lineups"][0]["records"]))
        self.assertEqual([(result["version"], result["state"]) for result in data["engines"][0]["on"]["tp4-ring"]["results"]],
                         [("v0.20.0", "current"), ("v0.18.0", "behind"), ("v0.9.0", "behind")])
        self.write("lineups/first/again.json", record("alpha", "0.18.0"))
        with self.assertRaisesRegex(site.SiteError, "a second record of alpha 0.18.0|a second record of alpha v0.18.0"):
            site.assemble(self.root)

    def test_a_record_says_what_the_machines_were(self):
        self.write("lineups/first/alpha.json", record("alpha"))  # Protocol 5 never recorded them
        site.assemble(self.root)
        suite = {"suite": {"name": "s", "sha256": "0"}}
        for change, message in ((suite, "describes 0 machines on tp4-ring"), (suite | {"machines": [SPARK] * 3}, "describes 3 machines"),
                                (suite | {"machines": [SPARK] * 3 + [{"model": "x", "kernel": "y"}]}, "machine 4: missing driver")):
            with self.subTest(message):
                self.write("lineups/first/alpha.json", record("alpha", **change))
                with self.assertRaisesRegex(site.SiteError, message):
                    site.assemble(self.root)
        self.write("lineups/first/alpha.json", record("alpha", machines=[SPARK] * 4, **suite))
        self.assertEqual(site.assemble(self.root)["lineups"][0]["records"][0]["machines"][3]["driver"], "580.196.07")

    def test_every_metric_belongs_to_one_category(self):
        self.assertEqual(len(site.METRICS), len(set(site.METRICS)))
        self.assertLessEqual(set(site.PROTOCOL5) | set(site.SUITE), set(site.METRICS))

    def test_a_pass_is_packed_and_held_to_the_same_rules(self):
        self.write("traces/alpha.json", forward_pass("alpha"))
        self.write("traces/kernels.json", {"alpha": {}})  # the grouping rules beside them are no pass
        self.write("traces/beta.json", forward_pass("beta", released=False, version="candidate-secret"), root=self.root.parent / "private")
        public = site.assemble(self.root, extra=self.root.parent / "private")
        self.assertEqual(([t["engine"] for t in public["traces"]], public["held"]), (["alpha"], ["beta"]))
        self.assertNotIn("candidate-secret", site.render(public))
        self.assertEqual(site.render(public).count("</script>"), 3)
        inside = json.loads(gzip.decompress(base64.b64decode(public["traces"][0]["kernels"])))
        self.assertEqual((public["traces"][0]["kind"], len(inside["sparks"]), inside["names"][0]), ("write-1", 4, ["experts", "experts"]))
        for bad, message in ((forward_pass("delta"), "not in engines.json"), (forward_pass("beta", test="trace/0"), "cut it again"),
                             (forward_pass("beta", kernels_sha256="0"), "older traces/kernels.json"), (forward_pass("beta", sparks=3), "3 Sparks recorded on tp4-ring"),
                             (forward_pass("alpha"), "a second write-1 pass of alpha v2"), (forward_pass("beta", released=None), "released"),
                             (forward_pass("beta", names=[["experts", "experts"]]), "an event has no name")):
            with self.subTest(message):
                self.write("traces/other.json", bad)
                with self.assertRaisesRegex(site.SiteError, message):
                    site.assemble(self.root)

    def test_a_layer_adds_to_a_pass_and_never_breaks_it(self):
        kernels = [{"size": "8x1x1", "launches": 3, "length_us": 4.1, "parts": [["load", 60.0, [60] * 24], ["not marked", 40.0, [40] * 24]]}]
        spark = {"events": [[0, 40, 0, 0, 0], [45, 10, 1, 0]], "rows": 1, "share_us": {"experts": 4.0, "all": 5.5}, "together_us": 0}
        unpack = lambda: json.loads(gzip.decompress(base64.b64decode(site.assemble(self.root)["traces"][0]["kernels"])))["layers"]
        for layers, kept in (([{"layer": inside.LAYER, "source": "IKET", "kernels": kernels}], 1), ([{"layer": "sonar-inside/9", "parts": "unknown"}], 0), ([], 0)):
            self.write("traces/alpha.json", forward_pass("alpha", sparks=4, layers=layers) | {"sparks": [spark] * 4})
            self.assertEqual(len(unpack()), kept)
        self.write("traces/alpha.json", forward_pass("alpha", layers=[{"layer": inside.LAYER, "source": "IKET", "kernels": []}]) | {"sparks": [spark] * 4})
        with self.assertRaisesRegex(site.SiteError, "its layer doesn't have"):
            site.assemble(self.root)

    def test_only_the_same_form_of_a_test_shares_a_chart(self):
        def tests(**changes):
            return {metric: {"step": f"{metric}/1"} for metric in METRICS} | changes
        self.write("lineups/first/alpha.json", record("alpha", started_utc=["2026-12-24T09:00:00+00:00"]))
        self.write("lineups/first/beta.json", record("beta", started_utc=["2026-12-25T09:00:00+00:00"], tests=tests(api={"step": "api/2"})))
        have = lambda: {r["engine"]: ("api" in r["metrics"], r["missing"].get("api", "")) for r in site.assemble(self.root)["lineups"][0]["records"]}
        found = have()  # one of each: the newer one stays
        self.assertEqual((found["alpha"][0], found["beta"]), (False, (True, "")))
        self.assertIn("another version of this test", found["alpha"][1])
        self.write("lineups/first/gamma.json", record("gamma", started_utc=["2026-12-23T09:00:00+00:00"]))
        self.assertEqual({name: kept for name, (kept, _) in have().items()}, {"alpha": True, "beta": False, "gamma": True})  # the form most share
        # A step that only one record has does no harm: nothing contradicts it.
        self.write("lineups/first/beta.json", record("beta", tests=tests(api={"step": "api/1", "more": "api/1"})))
        self.assertEqual({kept for kept, _ in have().values()}, {True})
        # An unreleased build that the public page leaves out must not decide what the page shows.
        for name in ("beta", "gamma"):
            self.write(f"lineups/first/{name}.json", record(name, released=False, tests=tests(api={"step": "api/2"})))
        self.assertEqual(have(), {"alpha": (True, "")})
        self.write("lineups/first/alpha.json", record("alpha", tests=None))
        with self.assertRaisesRegex(site.SiteError, "missing tests"):
            site.assemble(self.root)
        self.write("lineups/first/alpha.json", record("alpha", tests={"api": {"step": "api/1"}}))
        with self.assertRaisesRegex(site.SiteError, "doesn't say which version of the test gave arrivals, burst"):
            site.assemble(self.root)

    def test_a_file_from_a_newer_sonar_says_so(self):
        self.write("lineups/first/alpha.json", record("alpha", schema="sonar-site-record/9"))
        with self.assertRaisesRegex(site.SiteError, "written by a newer Sonar"):
            site.assemble(self.root)

    def test_unreleased_builds_stay_out_of_the_public_page(self):
        extra = self.root.parent / "private"
        self.write("first/alpha.json", record("alpha", "candidate-secret", released=False), root=extra)
        public = site.assemble(self.root, extra=extra)
        self.assertEqual(public["held"], ["alpha"])
        self.assertNotIn("candidate-secret", site.render(public))
        private = site.assemble(self.root, extra=extra, private=True)
        self.assertEqual(private["engines"][0]["on"]["tp4-ring"]["state"], "unreleased")
        self.assertIn("candidate-secret", site.render(private))

    def test_a_missing_metric_needs_a_reason(self):
        metrics = {k: v for k, v in METRICS.items() if k != "prefill"}
        self.write("lineups/first/alpha.json", record("alpha", metrics=metrics))
        with self.assertRaisesRegex(site.SiteError, "prefill has neither"):
            site.assemble(self.root)
        self.write("lineups/first/alpha.json", record("alpha", metrics=metrics, missing={"prefill": "refused"}))
        site.assemble(self.root)

    def test_bad_records_are_refused(self):
        for bad, message in ((record("delta"), "not in engines.json"), (record("alpha", released=None), "released"),
                             (record("alpha", metrics=METRICS | {"speed": 9}), "unknown metrics"),
                             (record("alpha", metrics=METRICS | {"burst": {"1": [-1.0]}}), "not a measurement")):
            with self.subTest(message):
                self.write("lineups/first/alpha.json", bad)
                with self.assertRaisesRegex(site.SiteError, message):
                    site.assemble(self.root)

    def test_record_text_cannot_close_the_script(self):
        self.write("lineups/first/alpha.json", record("alpha", "</script><b>x"))
        page = site.render(site.assemble(self.root))
        self.assertNotIn("</script><b>", page)
        self.assertEqual(page.count("</script>"), 3)

    def test_versions_come_from_releases(self):
        latest = lambda repository: {"tag_name": "v3" if repository.endswith("alpha") else "v2",
                                     "published_at": "2026-12-26T10:00:00Z", "html_url": "https://example.test/r"}
        self.assertEqual(site.refresh_versions(self.root, latest, "2026-12-28"), ["Alpha: v2 -> v3"])
        current = site.load_engines(self.root)["engines"][0]["current"]
        self.assertEqual((current["version"], current["published"], current["checked"]), ("v3", "2026-12-26", "2026-12-28"))

    def test_import_keeps_only_sound_readings(self):
        run = self.root.parent / "run"
        stat = {"median": 2.04, "minimum": 1.0, "maximum": 3.0}
        self.write("result.json", {"appliance": {"serving_engine": "alpha"}, "lanes": {
            "prefill": {"8192": {}, "32768": {}}, "pacing": {"goodput_rate": 0.0},
            "c4": {"warmup": {"complete": True, "wall_s": 99, "streams": [{"max_visible_gap_s": 9}]}} | {
                str(n): {"complete": True, "wall_s": 10 + n, "streams": [{"max_visible_gap_s": n / 10}]} for n in (1, 2, 3)},
            "kv_retention": {"cold_ttft_median_s": 9.0, "replay_ttft_median_s": 0.5},
            "fidelity": {"overall": {"mean_nll": 0.87, "scored_tokens": 5}},
            "compliance": {"passed": 0, "total": 2, "checks": {"text": False, "chat": False}}}}, root=run)
        self.write("concurrency.json", {"1": {"aggregate_end_to_end_tokens_per_second": stat}}, root=run)
        self.write("rigmark.json", {"decode": {k: {"decode_tokens_per_second": stat} for k in ("code", "prose", "structured")}}, root=run)
        for depth, cached in ((8192, 0), (32768, 4096)):  # the second reused part of its prompt
            self.write(f"prefill-{depth}.json", {"cold": {"runs": [{"cached_prompt_tokens": cached}],
                                                          "effective_prefill_tokens_per_second": stat}}, root=run)
        options = {"engine": "alpha", "version": "v2", "seats": 8, "released": True}
        with self.assertRaisesRegex(site.SiteError, "no api"):  # 0 of 2 is a dead server, not a score
            site.import_protocol5(run, missing={}, **options)
        made = site.import_protocol5(run, missing={"api": "stopped", "nll": "not ours"}, **options)
        self.assertEqual(made["metrics"]["burst"], {"1": [2.0, 1.0, 3.0]})
        self.assertEqual(list(made["metrics"]["prefill"]), ["8192"])
        self.assertEqual(made["metrics"]["arrivals"], {"wall_s": [12, 11, 13], "pause_s": [0.2, 0.1, 0.3]})
        self.assertNotIn("nll", made["metrics"])
        self.write("lineups/first/alpha.json", made)
        site.assemble(self.root)

    def test_a_run_for_the_page_says_what_it_measured_before_it_starts(self):
        told = {"engine": "alpha", "version": "v2", "seats": 4, "machines": ["local"]}
        self.assertEqual(site.described(**told, released=False, weights="Model-1017", missing=["computer=Pictures are off."]),
                         {"engine": "alpha", "version": "v2", "released": False, "seats": 4, "weights": "Model-1017",
                          "missing": {"computer": "Pictures are off."}})
        nothing = {"engine": None, "version": None, "seats": 4, "machines": []}
        self.assertIsNone(site.described(**nothing))
        for wrong, why in ((told | {"seats": None, "machines": []}, "also needs --seats, --node"), (told | {"engine": "Alpha 1"}, "engine's id"),
                           (told | {"missing": ["pictures=off"]}, "NAME one of"), (told | {"missing": ["computer="]}, "NAME=REASON"),
                           (nothing | {"weights": "Model-1017"}, "name its --engine too"), (nothing | {"released": False}, "name its --engine too")):
            with self.assertRaisesRegex(site.SiteError, why):
                site.described(**wrong)
        with self.assertRaisesRegex(SystemExit, "also needs --engine-version, --seats, --node"):  # before anything is asked of the server
            cli.main(["suite", "http://127.0.0.1:9", "--suite", str(REPOSITORY / "site/suite.json"), "--out", "unused", "--engine", "alpha"])

    def test_a_full_engine_shows_its_limit_and_a_broken_one_nothing(self):
        def step(name: str, turned: int, failed: int, **args) -> dict:
            rate = {"rate": args["rate"]} if "rate" in args else {"concurrency": args["concurrency"]}
            spread = {"p50": 1.0, "p90": 1.0, "p95": 1.0}
            latency = {"per_user_tps": spread, "tpot_ms": spread, "ttft_s": spread, "short": {"ttft_s": spread}, "long": {"ttft_s": spread},
                       "pauses": {"long_pause_share": 0}, "fairness": 1.0, "slo": {"attainment_pct": 50, "ttft_s": 3, "long_ttft_s": 15, "gap_ms": 500}}
            self.write(f"{name}.json", {"workload": rate | {"max_tokens": 9, "long_share": 0.1, "long_tokens": 99}, "summary": {
                "requests": {"sent": 100, "failed": failed, "turned_away": turned}, "output_tps": {"mean": 5.0}, "latency": latency}}, root=folder)
            return {"id": name, "command": "run", "args": args, "exit": int(failed > 0), "output": f"{name}.json", "energy": None}

        folder = self.root.parent / "start"
        steps = [step("c8", 0, 0, concurrency=8), step("c16", 20, 20, concurrency=16), step("busy", 25, 25, mode="poisson", rate=1)]
        made = lambda: self.write("suite.json", {"schema": "sonar-suite/1", "suite_sha256": "0", "started_utc": "2026-12-27T09:00:00+00:00", "machines": [SPARK], "suite": {"name": "s", "steps": steps}, "steps": steps,
            "build": {"engine": "alpha", "version": "v2", "seats": 8, "released": True, "missing": {key: "not run" for key in site.METRICS if key not in given}}}, root=folder) or \
            site.from_runs([folder])
        given = ("steady", "mixed")
        entry = made()
        self.assertEqual((entry["limits"]["steady"], entry["metrics"]["steady"]["group"]), ([16], {"8": [5.0, 5.0, 5.0]}))
        self.assertEqual((entry["metrics"]["mixed"]["turned_away_pct"], entry["metrics"]["mixed"]["met_pct"]), ({"1": [25.0] * 3}, {"1": [50] * 3}))
        steps[1] = step("c16", 0, 0, concurrency=16)
        slow = json.loads((folder / "c16.json").read_text())
        slow["summary"]["latency"]["per_user_tps"] = {"n": 0}  # no request began inside the window
        self.write("c16.json", slow, root=folder)
        self.assertEqual({name: list(points) for name, points in made()["metrics"]["steady"].items()}, {"group": ["8", "16"], "each": ["8"]})
        steps[1] = step("c16", 20, 21, concurrency=16)  # one failed for another reason
        with self.assertRaisesRegex(site.SiteError, r"no steady \(start: step c16 failed\)"):
            made()

    def test_the_repository_page_builds(self):
        """The committed data is valid, holds only released builds, and names every file it needs."""
        data = site.assemble(REPOSITORY / "site")
        self.assertEqual(data["held"], [])
        self.assertTrue(data["lineups"][0]["records"])
        out = self.root.parent / "page.html"
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(cli.main(["site", "build", "--root", str(REPOSITORY / "site"), "--out", str(out)]), 0)
        page = out.read_text(encoding="utf-8")
        self.assertNotIn("SONAR:", page)
        self.assertIsNone(re.search(r"""(?:src|href)=["'](?!https://|#|data:)""", page))  # one file, nothing beside it

    @unittest.skipUnless(shutil.which("node"), "needs Node to read JavaScript")
    def test_the_pages_script_is_valid(self):
        for script in sorted((Path(site.__file__).parent / "page").glob("*.js")):
            checked = subprocess.run(["node", "--check", str(script)], capture_output=True, text=True)
            self.assertEqual(checked.returncode, 0, checked.stderr)


if __name__ == "__main__":
    unittest.main()
