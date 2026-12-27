"""One conversation that grows to an engine's limit."""

import contextlib
import copy
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from sonar import __main__ as cli, climb, recall, site, suite

from .clever_model import Model, notes
from .plain_server import PlainServer
from .test_site import SPARK

ONE_SPARK = Path(__file__).resolve().parent.parent / "site" / "suite-one-spark.json"
SIZES = [4096, 16384, 32768]


def finds(body: dict) -> str:
    text = body["messages"][0]["content"]
    return notes(text) if "nothing else." in text else "Rhine, Nile, Congo"


class ClimbTest(unittest.TestCase):
    def test_every_question_can_be_answered_from_the_text_so_far(self):
        lines, crates = climb.planted(3, 6)
        text = ""
        for step in lines:
            text = f"{text}\n" + recall.plant("\n".join(f"line {n}" for n in range(500)), step)
            questions = climb.asked(text, crates)
            self.assertEqual(len({row["crate"] for row in questions}), len(recall.PLACES))
            self.assertTrue(all(row["right"] for row in recall.grade(notes(text + recall.question(questions)), questions)))
        self.assertLess(questions[0]["crate_at"], 0.15)
        self.assertGreater(questions[-1]["crate_at"], 0.85)

    def test_it_reads_the_text_once_and_comes_back(self):
        with PlainServer(reply=finds, read_tps=200000) as server:
            raw = climb.run(server.url, "plain", SIZES, again=16384)
            asked = len(server.bodies)
        summary = climb.summarize(raw)
        self.assertEqual((summary["right"], summary["failed"], summary["refused"]), ({str(size): 5 for size in SIZES}, 0, []))
        self.assertEqual(asked, len(SIZES) + 1 + 3)  # each length, the question in between, twice back, and once word for word
        for row in raw["steps"]:
            self.assertAlmostEqual(row["prompt_tokens"] / row["size"], 1, delta=0.2)
        for row, earlier in zip(raw["steps"][1:], raw["steps"]):
            self.assertGreater(row["cached_tokens"], 0.9 * earlier["prompt_tokens"])
            self.assertEqual(row["new_tokens"], row["prompt_tokens"] - earlier["prompt_tokens"])
        self.assertEqual([(row["size"], sum(answer["right"] for answer in row["answers"])) for row in raw["returns"]], [(16384, 5), (32768, 5)])
        for row in raw["returns"]:
            before = next(step for step in raw["steps"] if step["size"] == row["size"])
            self.assertFalse({answer["crate"] for answer in row["answers"]} & {answer["crate"] for answer in before["answers"]})
        self.assertEqual(raw["repeated"]["outcome"], "same")
        self.assertLess(raw["returns"][1]["ttft_s"], raw["returns"][1]["first_time_s"])

    def test_it_ends_at_the_longest_prompt_the_engine_takes(self):
        with PlainServer(reply=finds, refuses_over=15500) as server:
            raw = climb.run(server.url, "plain", SIZES, again=16384)
        summary = climb.summarize(raw)
        self.assertEqual((summary["refused"], summary["failed"], list(summary["right"])), ([32768], 0, ["4096", "16384"]))  # cut until it fitted
        self.assertLessEqual(summary["longest"], 15500)
        self.assertGreater(summary["longest"], 13500)
        self.assertEqual(summary["right"]["16384"], 5)

    def test_nothing_is_sent_that_the_engine_says_it_cannot_take(self):
        with PlainServer(reply=finds, states=32760, refuses_over=32760) as server:
            raw = climb.run(server.url, "plain", [4096, 16384, 32768, 65536, 131072], again=16384, longest=32760)
            between = climb.run(server.url, "plain", [4096, 16384, 65536, 131072], again=16384, longest=32760)
            free = climb.run(server.url, "plain", [4096, 16384], again=16384)
        for result in (raw, between):  # a limit between two lengths is measured at the limit itself
            self.assertEqual([row["size"] for row in result["steps"] if row["prompt_tokens"]][:2], [4096, 16384])
            self.assertGreater(climb.summarize(result)["longest"], 0.9 * 32760)
            self.assertEqual((climb.summarize(result)["refused"], climb.summarize(result)["failed"]), ([65536], 0))
        self.assertEqual([row["size"] for row in between["steps"]], [4096, 16384, 32760, 65536])
        self.assertIn("not sent: the engine takes at most 32760 tokens", raw["steps"][-1]["refused"])
        self.assertEqual(len(server.bodies), 2 * (3 + 1 + 3) + 2 + 1 + 2)  # and not one refused request among them
        self.assertEqual([len(result["steps"][0]["answers"]) for result in (raw, free)], [5, 5])

    def test_a_length_that_would_take_too_long_is_not_sent(self):
        with PlainServer(reply=finds, read_tps=20000) as server, mock.patch.object(climb, "SPARE_S", 0):
            raw = climb.run(server.url, "plain", [4096, 16384, 262144], again=16384, time_limit=3)
            self.assertLess(max(len(body["messages"][0]["content"]) for body in server.bodies), 4 * 32768)
        self.assertEqual([bool(row["too_long_s"]) for row in raw["steps"]], [False, False, True])
        self.assertAlmostEqual(raw["steps"][2]["too_long_s"], 12, delta=4)
        self.assertEqual(climb.summarize(raw)["failed"], 0)

    def test_what_is_still_going_at_the_limit_is_given_up_and_the_rest_kept(self):
        with PlainServer(reply=finds, read_tps=20000, cache=0) as server, mock.patch.multiple(climb, SPARE_S=0, END_S=0):
            raw = climb.run(server.url, "plain", SIZES, again=16384, time_limit=4.6)  # it remembers nothing, so coming back takes long
        self.assertEqual([row.get("too_long", False) for row in raw["returns"]], [False, True])
        self.assertIsNone(raw["repeated"])
        summary = climb.summarize(raw)
        self.assertEqual((summary["failed"], list(summary["right"])), (0, [str(size) for size in SIZES]))

    def test_a_dead_engine_and_a_false_claim_fail(self):
        with PlainServer(reply=finds, dies_after=1) as dead, PlainServer(reply=finds, claims_cached=9000) as claims:
            runs = [climb.summarize(climb.run(server.url, "plain", SIZES)) for server in (dead, claims)]
        self.assertEqual([run["failed"] for run in runs], [2, 1])  # a length, and coming back to the one before
        self.assertIn("reused 9000 tokens", runs[1]["first_error"])


class OneSparkTest(unittest.TestCase):
    def test_a_short_copy_of_its_suite_becomes_a_record(self):
        definition = copy.deepcopy(json.loads(ONE_SPARK.read_text()))
        closed = {"warmup": 0.1, "duration": 0.6, "batches": 2, "max_tokens": 16}
        short = {"c1": closed, "c4": closed, "c16": closed, "agents": {}, "check": {}, "api": {}, "score": {"tokens": 2000}, "rewrite": {},
                 "computer": {"pointing": 1, "tasks": 1, "together": 1}, "climb": {"sizes": SIZES, "again": 16384},
                 "arrivals": {"rate": 15, "warmup": 0.2, "duration": 1.5, "max_tokens": 6, "long_share": 0.3, "long_tokens": 2000, "batches": 3}}
        for step in definition["steps"]:
            step["args"] |= short[step["id"]]
            step["needs_s"] = 0
        words = lambda body: "word " * min(body["max_tokens"], 40)
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()), \
                PlainServer(whole=Model(words), read_tps=400000, scores="echo", model="deepseek-v4.1-flash", refuses_over=20000) as server:
            folder = Path(tmp) / "one"
            index = suite.run(cli.main, server.url, definition, str(folder), machines=[SPARK], seats=1,
                              build={"engine": "alpha", "version": "v2", "released": True, "seats": 4, "weights": "Model-1017"})
            self.assertEqual([(step["id"], step["exit"]) for step in index["steps"] if step["exit"] != 0], [("c16", None)])
            result = json.loads((folder / "climb.json").read_text())
            read = lambda: site.from_runs([folder])
            made = read()
            (folder / "suite.json").write_text(json.dumps(index | {"continued": [{"steps_before": 5}]}))
            self.assertEqual((made.get("continued"), read()["continued"]), (None, True))
            (folder / "suite.json").write_text(json.dumps({key: value for key, value in index.items() if key != "finished_utc"} | {"steps": index["steps"][:-1]}))
            with self.assertRaisesRegex(site.SiteError, "prefill .one was cut short; go on with it: sonar suite --resume"):
                read()
        self.assertEqual(made["weights"], "Model-1017")
        self.assertGreater(result["time_limit_s"], 1700)
        self.assertEqual(set(site.SUITE) - set(made["metrics"]) - set(made["missing"]), set(definition["without"]))
        self.assertEqual(set(made["missing"]), {"energy", "startup"})
        self.assertEqual((list(made["metrics"]["prefill"]), made["metrics"]["recall"], made["limits"]["recall"]),
                         (["4096", "16384"], {"4096": 100.0, "16384": 100.0}, [32768]))
        self.assertEqual((made["setup"]["returning"], made["setup"]["prefill"]), ({"tokens": 16384}, {"grows": True}))
        self.assertGreater(made["reach"]["tokens"], 14000)
        repeat = made["metrics"]["repeat"]
        self.assertEqual(repeat["same"], repeat["cases"])
        self.assertGreater(repeat["cases"], 2)
        self.assertEqual(set(made["tests"]["repeat"]), {"c1", "c4", "climb"})
        self.assertEqual((made["limits"]["waiting"], list(made["metrics"]["steady"]["group"])), ([16], ["1", "4"]))
        self.assertEqual(set(made["tests"]), set(made["metrics"]))

    def test_the_suite_is_planned_around_the_engines_own_limits(self):
        loops = [{"id": f"c{n}", "command": "run", "args": {"mode": "closed", "concurrency": n}} for n in (1, 4, 16, 64)]
        steps = [*loops, {"id": "returning", "command": "returning", "args": {}}, {"id": "stall", "command": "stall", "args": {"sizes": [65536]}},
                 {"id": "recall", "command": "recall", "args": {"sizes": [16384, 262144]}}, {"id": "sessions", "command": "sessions", "args": {}}]
        for seats, longest, expected in ((1, 65528, ["c1", "c4", "stall", "recall", "sessions"]), (16, 262144, [s["id"] for s in steps]),
                                         (4, None, ["c1", "c4", "c16", "returning", "stall", "recall", "sessions"]), (None, 4096, ["c1", "c4", "c16", "c64", "recall"])):
            asked = []
            with tempfile.TemporaryDirectory() as tmp, PlainServer(states=longest) as server:
                index = suite.run(lambda argv: asked.append(argv) or 0, server.url, {"name": "s", "steps": steps}, tmp, log=lambda text: None, seats=seats)
            self.assertEqual([step["id"] for step in index["steps"] if not step.get("left_out")], expected)
            self.assertEqual(index["limits"], {"longest": longest, "longest_from": longest and "the server", "seats": seats})
            self.assertFalse(any("--longest" in argv for argv in asked))  # each test asks the server itself
        reasons = {step["id"]: step["left_out"] for step in index["steps"] if step.get("left_out")}
        self.assertEqual(reasons["returning"], "it needs prompts of 131072 tokens, and the engine takes at most 4096")
        with tempfile.TemporaryDirectory() as tmp, PlainServer() as server:  # a server that doesn't say is told for
            suite.run(lambda argv: asked.append(argv) or 0, server.url, {"name": "s", "steps": steps}, tmp, log=lambda text: None, longest=65528)
        self.assertEqual([argv[0] for argv in asked if "--longest" in argv], ["recall"])

    def test_a_step_that_ends_the_command_does_not_end_the_suite_and_a_cut_run_goes_on(self):
        steps = [{"id": f"c{n}", "command": "run", "args": {"mode": "closed", "concurrency": n}} for n in (1, 2, 4)]
        ran, broken = [], [True]

        def main(argv: list[str]) -> int:
            ran.append(argv[argv.index("--output") + 1].rsplit("/", 1)[1])
            if ran[-1] == "c2.json" and broken[0]:
                raise SystemExit("sonar check: a reply failed")
            if ran[-1] == "c4.json" and broken[0]:
                raise KeyboardInterrupt  # the run is cut short here
            return 0

        go = lambda url, out, **options: suite.run(main, url, {"name": "s", "steps": steps}, out, label="one", log=lambda text: None, seats=4, **options)
        with tempfile.TemporaryDirectory() as tmp, PlainServer(states=65536) as server:
            with self.assertRaisesRegex(ValueError, "no run to go on with"):
                go(server.url, tmp, resume=True)
            with self.assertRaises(KeyboardInterrupt):
                go(server.url, tmp)
            broken[0] = False
            with PlainServer(states=4096) as other, self.assertRaisesRegex(ValueError, "limits were"):
                go(other.url, tmp, resume=True)
            index = go(server.url, tmp, resume=True, startup={"summary": {}})
            self.assertEqual(json.loads((Path(tmp) / "suite.json").read_text()), index)
            with self.assertRaisesRegex(ValueError, "went through all its steps"):
                go(server.url, tmp, resume=True)
        self.assertEqual(ran, ["c1.json", "c2.json", "c4.json", "c4.json"])
        self.assertEqual([(step["id"], step["exit"]) for step in index["steps"]], [("c1", 0), ("c2", "sonar check: a reply failed"), ("c4", 0)])
        self.assertEqual([(part["steps_before"], "startup" in part) for part in index["continued"]], [(2, True)])
        self.assertNotIn("startup", index)

    def test_each_persons_speed_is_known_when_no_reply_fits_the_window(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()), \
                PlainServer(chunk_s=0.05) as server:
            output = f"{tmp}/run.json"  # a reply takes two seconds, and the window half of one
            self.assertEqual(cli.main(["run", server.url, "--mode", "closed", "--concurrency", "2", "--warmup", "0.2", "--duration", "0.5", "--batches", "2",
                                       "--max-tokens", "40", "--no-vllm", "--output", output]), 0)
            result = json.loads(Path(output).read_text())
        self.assertIsNone(result["summary"]["latency"]["per_user_tps"].get("p50"))
        self.assertAlmostEqual(site._each(result), 19, delta=3)
        ended = [dict(zip(result["request_table"]["columns"], row)) | {"last": 0.1} for row in result["request_table"]["rows"]]
        self.assertIsNone(site._each(result | {"request_table": {"columns": list(ended[0]), "rows": [list(row.values()) for row in ended]}}))

    def test_an_answer_that_changes_under_load_is_counted(self):
        def level(concurrency: int, *answers: tuple) -> list[dict]:
            return [{"workload": {"concurrency": concurrency}, "request_table": {
                "columns": ["prompt", "error", "answer"], "rows": [[prompt, None, answer] for prompt, answer in answers]}}]
        self.assertEqual(site._same_answers([level(16, ("a", "1"), ("a", "9"), ("b", "2"), ("c", "3")), level(1, ("a", "1"), ("b", "2"))], 0),
                         ["answer changed", "same"])
        self.assertEqual(site._same_answers([level(1, ("a", "1"))], 0), [])


if __name__ == "__main__":
    unittest.main()
