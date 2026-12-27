"""The engine page's own suite, end to end: every engine can be asked for it, two starts of a
fake engine run a short copy of it, and the page draws what they measured."""

import concurrent.futures
import contextlib
import copy
import io
import json
import re
import shutil
import tempfile
import unittest
from pathlib import Path

from sonar import __main__ as cli, __version__, site, suite

from .clever_model import Model
from .plain_server import PlainServer
from .test_site import SPARK, engine

SUITE = Path(__file__).resolve().parent.parent / "site" / "suite.json"
ONE_SPARK = SUITE.with_name("suite-one-spark.json")
CLOSED = {"warmup": 0.1, "duration": 0.6, "batches": 2, "max_tokens": 16}
POISSON = {"warmup": 0.2, "duration": 1.5, "max_tokens": 6, "long_share": 0.3, "long_tokens": 2000, "batches": 3}
SHORT = {"api": {"context": 3000}, **{f"c{n}": CLOSED for n in (1, 4, 8, 16, 32, 64)},
         "score": {"tokens": 2000}, "check": {}, "agents": {"rounds": 1}, "computer": {"pointing": 2, "tasks": 1, "together": 2},
         "arrivals-quarter": POISSON | {"rate": 15}, "arrivals-half": POISSON | {"rate": 20}, "arrivals-one": POISSON | {"rate": 25},
         "sessions": {"levels": [2, 4], "tokens": 2048, "turns": 2, "max_tokens": 6}, "recall": {"sizes": [4096, 16384, 32768]},
         "prefill": {"sizes": [1024, 2048], "repeats": 2},
         "stall": {"sizes": [4096], "repeats": 1, "max_tokens": 3000, "warmup": 0.1, "tail": 0.1, "probes": [0.01, 0.02], "probe_tokens": 200},
         "rewrite": {"rounds": 2}, "repeatability": {"prompts": 1, "long_prompts": 1, "batch": 3, "long_tokens": 900, "prefix_tokens": 900,
                                                     "tail_tokens": 500, "max_tokens": 8},
         "returning": {"conversations": 4, "tokens": 2048, "again": 2, "max_tokens": 4}}
BUILD = {"engine": "alpha", "version": "v2", "released": True, "seats": 8}  # what the page is told about a run
OFF = {"chat_template_kwargs": {"thinking": False, "enable_thinking": False}}
ON = {"chat_template_kwargs": {"thinking": True, "enable_thinking": True}, "reasoning_effort": "low"}


class LineupTest(unittest.TestCase):
    def test_the_suite_asks_only_for_plain_chat(self):
        definition = suite.load(str(SUITE))
        self.assertEqual(suite.check(definition), [])
        for step in definition["steps"]:
            args = cli.build_parser().parse_args(suite.arguments(step, "http://x", "out.json", None, None))
            # Speed is measured without reasoning, jobs are done with it, and two tests set their own.
            if step["command"] not in ("score", "check"):
                self.assertEqual(json.loads(args.extra_body), ON if step["command"] in ("agents", "computer") else OFF, step["id"])
            if hasattr(args, "no_vllm"):
                self.assertTrue(args.no_vllm, step["id"])
        self.assertEqual({step["id"] for step in definition["steps"]}, set(SHORT))

    def test_the_one_spark_suite_fits_its_limit(self):
        definition = suite.load(str(ONE_SPARK))
        self.assertLessEqual(sum(step["needs_s"] for step in definition["steps"]), definition["limit_s"])
        self.assertEqual(definition["limit_s"], 1800)
        for step in definition["steps"]:
            args = cli.build_parser().parse_args(suite.arguments(step, "http://x", "out.json", None, None))
            if step["command"] not in ("score", "check"):
                self.assertEqual(json.loads(args.extra_body), OFF, step["id"])
            if hasattr(args, "no_vllm"):
                self.assertTrue(args.no_vllm, step["id"])

    def test_a_test_that_no_longer_fits_is_left_out(self):
        definition = {"name": "short", "limit_s": 100, "without": [name for name in site.SUITE if name not in ("score", "api", "startup", "energy")],
                      "steps": [{"id": "score", "needs_s": 90, "command": "score", "args": {"tokens": 2000}},
                                {"id": "api", "needs_s": 101, "command": "api", "args": {"context": 3000}}]}
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            folder = Path(tmp) / "one"
            with PlainServer(scores="echo") as server:
                index = suite.run(cli.main, server.url, definition, str(folder), machines=[SPARK], build=BUILD)
            self.assertEqual([(step["exit"], step.get("out_of_time")) for step in index["steps"]], [(0, None), (None, True)])
            made = site.from_runs([folder])
        self.assertEqual((set(made["metrics"]), set(made["missing"]), made["starts"]), ({"score"}, {"api", "startup", "energy"}, 1))
        self.assertEqual(made["missing"]["api"], "There was no time left for it: this engine needed 0 of the 1.66667 minutes for the tests before it.")

    def test_two_starts_become_a_page(self):
        definition = copy.deepcopy(json.loads(SUITE.read_text()))
        for step in definition["steps"]:
            step["args"] |= SHORT[step["id"]]
        definition["steps"] = [step for step in definition["steps"] if step["id"] not in ("c4", "c8", "c32")]  # three points fewer, less time
        words = lambda body: "word " * min(body["max_tokens"], 3000 if body["max_tokens"] == 3000 else 40)
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            tmp = Path(tmp)
            (tmp / "suite.json").write_text(json.dumps(definition))
            root = tmp / "site"
            folders = [root / "lineups/new" / name for name in ("one", "two")]  # where the page looks for runs

            def start(folder: Path) -> tuple[int, set]:
                with PlainServer(whole=Model(words), read_tps=400000, scores="echo", model="deepseek-v4.1-flash", refuses_over=20000) as server:
                    return cli.main(["suite", server.url, "--suite", str(tmp / "suite.json"), "--out", str(folder)]), set(server.paths)
            with concurrent.futures.ThreadPoolExecutor() as pool:  # each start has its own server
                for code, paths in pool.map(start, folders):
                    self.assertEqual(code, 0)
                    # One API check asks for text completions; counters are read only where a server has them.
                    self.assertEqual(paths - {"/v1/chat/completions", "/v1/models"}, {"/v1/completions", "/metrics"})

            def change(folder: Path, **more) -> dict:
                index = json.loads((folder / "suite.json").read_text()) | more
                (folder / "suite.json").write_text(json.dumps(index))
                return index
            for hour, folder in enumerate(folders):
                change(folder, build=BUILD, started_utc=f"2026-12-28T0{hour}:00:00+00:00")
            with self.assertRaisesRegex(site.SiteError, "run the suite with --node for every Spark"):
                site.from_runs(folders)
            change(folders[0], machines=[SPARK] * 4)
            change(folders[1], machines=[SPARK] * 3 + [SPARK | {"driver": "590.1"}])
            with self.assertRaisesRegex(site.SiteError, "different models, kernels or drivers"):
                site.from_runs(folders)
            change(folders[1], machines=[SPARK] * 4)
            made = site.from_runs(folders)
            self.assertEqual(set(made["metrics"]) | set(made["missing"]), set(site.SUITE))
            self.assertEqual((list(made["missing"]), made["starts"]), (["energy", "startup"], 2))
            took = lambda seconds: {"schema": "sonar-startup/1", "test": "startup/1", "summary": {
                "listed_s": seconds - 1, "first_token_s": seconds, "up_s": [90.0] * 4, "restarted": True, "error": None}}
            for folder, seconds in zip(folders, (40.0, 44.0)):
                change(folder, startup=took(seconds))
            made = site.from_runs(folders)
            self.assertEqual((made["metrics"]["startup"], made["tests"]["startup"], made["setup"]["startup"]),
                             ({"listed_s": [41.0, 39.0, 43.0], "first_token_s": [42.0, 40.0, 44.0]}, {"startup": "startup/1"}, {"restarted": True}))
            self.assertEqual({key: list(points) for key, points in made["metrics"]["steady"].items()}, {key: ["1", "16", "64"] for key in ("group", "each")})
            self.assertEqual(made["setup"]["returning"], {"tokens": 2048, "conversations": 4})
            self.assertEqual({key: list(points) for key, points in made["metrics"]["mixed"].items()}["fairness"], ["15", "20", "25"])
            self.assertEqual((made["metrics"]["recall"], made["limits"]["recall"]), ({"4096": 100.0, "16384": 100.0}, [32768]))
            self.assertEqual(list(made["metrics"]["prefill"]), ["1024", "2048", "4096", "16384"])  # the longer ones come from recall
            self.assertEqual((made["metrics"]["agents"]["done_pct"], made["metrics"]["agents"]["bad_calls"]), (100.0, 0))
            self.assertEqual((made["metrics"]["computer"]["found_pct"], made["metrics"]["computer"]["done_pct"]), (100.0, 100.0))
            self.assertEqual((made["metrics"]["check"], made["setup"]["check"]["title"]), ({"passed": 128, "total": 128}, "Short replies that stay whole"))
            self.assertEqual((made["metrics"]["score"]["spread"], set(made["metrics"]["sessions"])),
                             (0, {f"{name}_{level}" for name in ("tps", "first_s", "later_s") for level in (2, 4)}))
            self.assertFalse(re.search(r"127\.0\.0\.1|localhost", json.dumps(made)))  # no address reaches the page

            # A rate that one start left out is not drawn, and the page says why.
            kept = (folders[1] / "suite.json").read_text()
            index = json.loads(kept)
            index["steps"] = [step | ({"exit": None, "left_out": "arrivals-half ended behind"} if step["id"] == "arrivals-one" else {}) for step in index["steps"]]
            (folders[1] / "suite.json").write_text(json.dumps(index))
            slower = site.from_runs(folders)
            self.assertEqual((list(slower["metrics"]["mixed"]["met_pct"]), slower["limits"]["mixed"], set(slower["tests"]["mixed"])),
                             (["15", "20"], [25], {"arrivals-quarter", "arrivals-half"}))
            (folders[1] / "suite.json").write_text(kept)

            # Whole-system power on both starts becomes the energy chart; GPU power never does.
            for scope, drawn in (("gpu", False), ("system", True)):
                for number, folder in enumerate(folders, 1):
                    index = json.loads((folder / "suite.json").read_text())
                    index["power"] = {"scope": scope, "machines": 1}
                    for step in index["steps"]:
                        step["energy"] = {"max_gpu_c": 60 + number, "thermal_slowdown_s": 0.0, "joules_per_1k_output_tokens": 1000.0 * number}
                    (folder / "suite.json").write_text(json.dumps(index))
                made = site.from_runs(folders)
                self.assertEqual("energy" in made["metrics"], drawn)
            self.assertEqual((made["metrics"]["energy"]["16"], made["heat"]["max_gpu_c"]), ([1500.0, 1000.0, 2000.0], 62))

            # The page is built from the two folders as they are: nothing is made of them by hand first.
            (root / "engines.json").write_text(json.dumps({"schema": site.ENGINES, "model": {"name": "Model"}, "rules": ["one"],
                                                           "engines": [engine("alpha", 1), engine("beta", 2)]}))
            (root / "lineups/new/lineup.json").write_text(json.dumps({
                "schema": site.LINEUP, "title": "New", "date": "2026-12-28", "shape": "tp4-ring", "hardware": "four", "client": "one", "runs": 2,
                "source": "https://example.test", "tool": "Sonar", "notes": []}))
            data = site.assemble(root)
            self.assertEqual((data["engines"][0]["on"]["tp4-ring"]["state"], data["lineups"][0]["metrics"]), ("current", list(site.SUITE)))
            drawn = {key: value for key, value in data["lineups"][0]["records"][0].items() if key != "age"}
            self.assertEqual(drawn, made)
            # Every figure says which form of the test gave it, and a longer suite still compares.
            self.assertEqual(set(made["tests"]), set(made["metrics"]))
            self.assertEqual(made["sonar"], __version__)
            self.assertEqual((set(made["tests"]["steady"]), set(made["tests"]["prefill"])), ({"c1", "c16", "c64"}, {"prefill", "recall"}))
            self.assertRegex(made["tests"]["steady"]["c1"], r"\Arun/1 [0-9a-f]{8}\Z")
            self.assertRegex(made["tests"]["energy"]["c1"], r"\Arun/1 [0-9a-f]{8} power/1\Z")
            self.assertRegex(made["tests"]["check"]["check"], r"\Acheck/1 deepseek_v41_start_token/2 [0-9a-f]{8}\Z")
            tests = made["tests"] | {"steady": made["tests"]["steady"] | {"c128": "run/1 01234567"}, "agents": {"agents": "agents/2 01234567"}}
            (root / "lineups/new/beta.json").write_text(json.dumps(made | {"engine": "beta", "suite": {"name": "lineup", "sha256": "0"}, "tests": tests}))
            alpha, beta = site.assemble(root)["lineups"][0]["records"]
            self.assertEqual(set(alpha["metrics"]) ^ set(beta["metrics"]), {"agents"})

            # The same start can't count twice, and two starts must be of one build.
            for more, why in (({"started_utc": "2026-12-28T00:00:00+00:00"}, "the same start is there twice"),
                              ({"build": BUILD | {"seats": 4}}, "describe their build differently")):
                kept = (folders[1] / "suite.json").read_text()
                change(folders[1], **more)
                with self.assertRaisesRegex(site.SiteError, why):
                    site.assemble(root)
                (folders[1] / "suite.json").write_text(kept)

            # A public run names no address, home folder or machine. One kept outside may.
            told = json.loads((folders[0] / "api.json").read_text())
            for server in ({"url": "http://spark-1:8000"}, {"url": "http://192.168.1.20:8000"}, {"url": told["server"]["url"], "log": "/home/someone/log"}):
                (folders[0] / "api.json").write_text(json.dumps(told | {"server": server}))
                with self.assertRaisesRegex(site.SiteError, "which would be public"):
                    site.assemble(root)
            shutil.move(root / "lineups/new/one", tmp / "extra/new/one")
            shutil.move(root / "lineups/new/two", tmp / "extra/new/two")
            self.assertEqual([record["engine"] for record in site.assemble(root, extra=tmp / "extra")["lineups"][0]["records"]], ["alpha", "beta"])
            shutil.move(tmp / "extra/new/one", folders[0])
            shutil.move(tmp / "extra/new/two", folders[1])
            (folders[0] / "api.json").write_text(json.dumps(told))

            # Two starts measured with different versions of a test are not one record.
            agents = json.loads((folders[1] / "agents.json").read_text())
            (folders[1] / "agents.json").write_text(json.dumps(agents | {"test": "agents/2"}))
            with self.assertRaisesRegex(site.SiteError, "another version of the test than the first start ran"):
                site.from_runs(folders)
            (folders[1] / "agents.json").write_text(json.dumps(agents))

            # A failed step gives no figure, only a reason.
            index["steps"][-1]["exit"] = 1
            (folders[1] / "suite.json").write_text(json.dumps(index))
            with self.assertRaisesRegex(site.SiteError, r"no returning \(two: step returning failed\)"):
                site.from_runs(folders)
            index["build"] = BUILD | {"missing": {"returning": "It stopped."}}
            (folders[1] / "suite.json").write_text(json.dumps(index))
            self.assertEqual(site.from_runs(folders)["missing"]["returning"], "It stopped.")


if __name__ == "__main__":
    unittest.main()
