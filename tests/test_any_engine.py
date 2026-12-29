"""The tests that need only plain chat, against an engine that offers only plain chat: what
they measure when it behaves, and what they refuse to report when it does not."""

import contextlib
import io
import json
import re
import tempfile
import unittest
from pathlib import Path

from sonar import __main__ as cli
from sonar import api, chat, load, prefill, prompts, repeatability, report, returning, rewrite, sanity, stall

from .plain_server import PlainServer


def quietly(*argv: str) -> tuple[int, dict]:
    """A command's exit code and its last printed line."""
    with contextlib.redirect_stdout(io.StringIO()) as out, contextlib.redirect_stderr(io.StringIO()):
        code = cli.main(list(argv))
    return code, json.loads(out.getvalue().strip().splitlines()[-1])


class PrefillTest(unittest.TestCase):
    def test_documents_are_sized_cold_and_fast_the_second_time(self):
        with PlainServer(read_tps=100000) as server:
            samples = prefill.run(server.url, "plain", [4096, 16384], repeats=2, vllm=False, replay=True)
            self.assertEqual({path for path in server.paths}, {"/v1/chat/completions"})
            sent = {key for body in server.bodies for key in body}
        self.assertFalse(sent & {"cache_salt", "ignore_eos", "min_tokens"})
        for sample in samples:
            self.assertIsNone(sample["error"])
            self.assertLess(abs(sample["prompt_tokens"] / sample["size"] - 1), chat.SIZE_TOLERANCE)
            self.assertLess(sample["replay_ttft_s"], sample["ttft_s"])
            self.assertGreater(sample["replay_cached_tokens"], 0.9 * sample["prompt_tokens"])
        rows = prefill.summarize(samples)
        self.assertEqual([(row["failed"], row["cold_reported"], row["replay_failed"]) for row in rows], [(0, True, 0)] * 2)
        self.assertLess(rows[1]["tps"]["mean"], 100000)

    def test_two_engines_with_one_tokenizer_read_the_same_text(self):
        texts = []
        for _ in range(2):
            with PlainServer() as server:
                texts.append(chat.Sizer(server.url, "plain").document(20000, 5, prefill.QUESTION))
        self.assertEqual(texts[0], texts[1])

    def test_a_reading_that_is_not_what_was_asked_is_refused(self):
        for options, why in (({"claims_cached": 3000}, "reused 3000 tokens of a prompt it had never been sent"),
                             ({"reads_at_most": 5000}, "counted 5000 tokens for a prompt sized to 8192"),
                             ({"refuses_over": 7000}, "sizing the prompt: HTTPError: HTTP Error 400.*the limit is 7000")):
            with self.subTest(why), PlainServer(**options) as server:
                sample = prefill.run(server.url, "plain", [8192], repeats=1, vllm=False)[0]
                self.assertRegex(sample["error"], why)
                self.assertIsNone(sample["tps"])

    def test_an_engine_that_reports_no_reuse_is_measured_but_not_called_cold(self):
        with PlainServer(counts_cache=False) as server:
            row = prefill.summarize(prefill.run(server.url, "plain", [2048], repeats=1, vllm=False))[0]
        self.assertEqual((row["failed"], row["cold_reported"]), (0, False))


class StallTest(unittest.TestCase):
    def run_one(self, server: PlainServer, **options) -> dict:
        return stall.run(server.url, "plain", [8192], streams=3, max_tokens=4000, warmup_s=0.2, tail_s=0.1, repeats=1,
                         vllm=False, probes=(0.05,), probe_tokens=200, probe_max_tokens=4, control=True, **options)[0]

    def test_the_control_shows_what_the_long_prompt_added(self):
        with PlainServer(read_tps=20000) as server:
            sample = self.run_one(server)
            asked = [body["messages"][0]["content"] for body in server.bodies if body["max_tokens"] == 4000]
        self.assertIsNone(sample["error"])
        self.assertEqual((sample["covering"], len(set(asked))), (3, 3))
        self.assertGreater(sample["stall_s"], 0.2)          # reading 8,192 tokens holds everyone up
        self.assertLess(sample["control_stall_s"], 0.1)     # the same short request alone does not
        self.assertGreater(sample["probe_ttft_max_s"], 3 * sample["control_probe_ttft_max_s"])
        row = stall.summarize([sample])[0]
        self.assertEqual((row["failed"], row["covering"]), (0, 3))
        self.assertLess(row["control_probe_ttft_p50_s"]["mean"], row["probe_ttft_p50_s"]["mean"])

    def test_a_refused_document_is_not_a_quiet_engine(self):
        """The streams ran undisturbed because nothing was read: no figure may come of it."""
        with PlainServer(claims_cached=9000) as server:
            sample = self.run_one(server)
        self.assertIn("never been sent", sample["error"])
        self.assertEqual(stall.summarize([sample])[0]["stall_s"], {"n": 0})

    def test_a_control_needs_probes(self):
        with self.assertRaisesRegex(ValueError, "needs probes"):
            stall.run("http://127.0.0.1:9", "plain", [8192], control=True)


class ArrivalsTest(unittest.TestCase):
    LOAD = load.Load(mode="poisson", rate=25, warmup_s=0.3, duration_s=1.5, batches=3, max_tokens=6, long_share=0.3, long_tokens=6000)

    def test_the_schedule_and_the_texts_repeat(self):
        times = load.schedule(self.LOAD)
        self.assertEqual(times, load.schedule(self.LOAD))
        self.assertTrue(0.1 < sum(long for _, long in times) / len(times) < 0.6)
        plain = load.Load(mode="poisson", rate=25, warmup_s=0.3, duration_s=1.5)
        self.assertEqual([at for at, _ in times], [at for at, _ in load.schedule(plain)])  # the long ones move nobody
        self.assertNotIn("long_share", plain.describe())
        self.assertEqual(self.LOAD.describe()["long_tokens"], 6000)

    def test_long_and_short_requests_are_told_apart(self):
        with PlainServer(read_tps=60000) as server:
            raw = load.run(server.url, "plain", prompts.default_prompts(), self.LOAD, vllm=False, log=lambda message: None)
        summary = report.summarize(raw, slo_ttft_s=0.05, slo_long_ttft_s=30.0, slo_gap_ms=5000.0)
        latency = summary["latency"]
        self.assertEqual(latency["short"]["requests"] + latency["long"]["requests"], summary["requests"]["started_in_window"])
        self.assertGreater(latency["long"]["ttft_s"]["p50"], 0.08)
        self.assertLess(summary["requests"]["sent_late_max_s"], 0.5)
        self.assertEqual(latency["pauses"]["long_pause_share"], 0.0)
        self.assertGreater(latency["pauses"]["gap_s"]["p99"], 0)
        self.assertGreaterEqual(latency["slo"]["attainment_pct"], 100 * latency["long"]["requests"] / summary["requests"]["started_in_window"])
        rows = {row[0]: row[1] for row in report.request_table(raw)["rows"]}
        for index, (_, long) in enumerate(load.schedule(self.LOAD)):
            self.assertEqual(rows[index].startswith("long:"), long)

    def test_a_pause_counts_against_the_request_that_had_it(self):
        def record(*times, long=False):
            return {"sent": 0.0, "first": times[0], "end": times[-1], "events": [[t, i + 1] for i, t in enumerate(times)],
                    "completion_tokens": len(times), "error": None, "long": long}
        out = report._latency([record(0.1, 0.2, 0.3), record(0.1, 0.9, 1.0), record(2.0, 2.1, long=True)], 0.5, None, 10.0,
                              slo_long_ttft_s=3.0, slo_gap_ms=300.0)
        self.assertEqual((out["pauses"]["max_s"], round(out["pauses"]["long_pause_share"], 3)), (0.8, 0.333))
        self.assertAlmostEqual(out["slo"]["attainment_pct"], 200 / 3)

    def test_a_full_engine_is_told_from_a_broken_one(self):
        closed = load.Load(mode="closed", concurrency=4, warmup_s=0.2, duration_s=1.5, batches=3, max_tokens=20)
        for options, full in (({"places": 2, "chunk_s": 0.01}, True), ({"dies_after": 30}, False)):
            with self.subTest(full=full), PlainServer(**options) as server:
                raw = load.run(server.url, "plain", prompts.default_prompts(), closed, vllm=False, log=lambda message: None)
                requests = report.summarize(raw)["requests"]
                self.assertGreater(requests["failed"], 0)
                self.assertEqual(requests["turned_away"], requests["failed"] if full else 0)
                self.assertLess(requests["failed"], 40)  # a client that was turned away waits before it asks again

    def test_long_arrivals_need_a_schedule(self):
        with PlainServer() as server, self.assertRaisesRegex(ValueError, "needs poisson"):
            load.run(server.url, "plain", prompts.default_prompts(), load.Load(long_share=0.5), vllm=False)


class RepeatabilityTest(unittest.TestCase):
    SMALL = {"prompts": 2, "long_prompts": 1, "batch": 4, "long_tokens": 900, "prefix_tokens": 1200, "tail_tokens": 600, "max_tokens": 8}

    def outcomes(self, more: dict | None = None, **options) -> dict:
        with PlainServer(**options) as server:
            return repeatability.summarize(repeatability.run(server.url, "plain", **self.SMALL, **(more or {})))

    def test_an_engine_that_repeats_itself_passes(self):
        summary = self.outcomes()
        self.assertEqual(summary["outcomes"]["prefix"]["same"], 4)
        self.assertIs(summary["repeatable"], True)

    def test_silence_about_the_cache_is_neither_pass_nor_fail(self):
        summary = self.outcomes(counts_cache=False)
        self.assertEqual((summary["outcomes"]["prefix"]["unverified"], summary["failed"]), (4, 0))
        self.assertIsNone(summary["repeatable"])

    def test_a_changed_answer_and_changed_reasoning_are_told_apart(self):
        turn = iter(range(1000))
        def drifting(part):
            return lambda body: {"finish_reason": "stop", "message": {"content": "same", "reasoning_content": "same", part: str(next(turn))}}
        for part, outcome in (("content", "answer changed"), ("reasoning_content", "reasoning changed")):
            summary = self.outcomes(whole=drifting(part))
            self.assertEqual(summary["outcomes"]["repeat"][outcome], 2, outcome)
            self.assertIs(summary["repeatable"], False)
        self.assertEqual(repeatability.judge({"reasoning": "", "content": "abcd"}, {"reasoning": "", "content": "abxd"})["differs_at"],
                         {"part": "answer", "character": 2})

    def test_a_dead_engine_fails_and_does_not_differ(self):
        summary = self.outcomes({"patience": 0.3}, dies_after=0)
        self.assertEqual(summary["failed"], summary["cases"])

    def test_a_full_engine_is_asked_again(self):
        self.assertIs(self.outcomes(places=2, chunk_s=0.02)["repeatable"], True)


class ReturningTest(unittest.TestCase):
    SMALL = {"conversations": 10, "tokens": 4096, "again": 2, "concurrency": 3, "max_tokens": 4}

    def test_an_engine_that_kept_them_answers_at_once(self):
        with PlainServer(read_tps=40000) as server:
            summary = returning.summarize(returning.run(server.url, "plain", **self.SMALL), 2)
        self.assertTrue(summary["complete"])
        self.assertEqual((summary["conversations_read"], summary["outcomes"]["same"]), (10, 2))
        self.assertGreater(summary["reused_share"]["p50"], 0.9)
        self.assertLess(summary["coming_back_s"]["p50"], 0.5 * summary["first_time_s"]["p50"])

    def test_an_engine_that_forgot_them_reads_them_again(self):
        with PlainServer(read_tps=40000, cache=4) as server:
            summary = returning.summarize(returning.run(server.url, "plain", **self.SMALL), 2)
        self.assertTrue(summary["complete"])
        self.assertEqual(summary["outcomes"]["unverified"], 2)  # the same words, but not from the cache
        self.assertGreater(summary["coming_back_s"]["p50"], 0.5 * summary["first_time_s"]["p50"])

    def test_it_stops_when_the_engine_does(self):
        with PlainServer(dies_after=9) as server:
            raw = returning.run(server.url, "plain", **self.SMALL | {"conversations": 40})
            sent = len(server.bodies)
        summary = returning.summarize(raw, 2)
        self.assertFalse(summary["complete"])
        self.assertIn("engine stopped", summary["first_error"])
        self.assertEqual(raw["returns"], [])
        self.assertLess(sent, 20)


class RewriteTest(unittest.TestCase):
    def test_an_edited_file_is_recognized(self):
        def reply(body):
            text = body["messages"][0]["content"]
            source = re.search(r"```python\n(.*?)```", text, re.S).group(1)
            if "unrelated file" in text:
                return "```python\n" + " ".join(f"line_{i} = {i * 7}" for i in range(60)) + "\n```"
            return "```python\n" + next(w for s, _, w in (rewrite.make_file(n) for n in (3, 4)) if s == source) + "```"
        with PlainServer(reply=reply, chunk_s=0.0005) as server:
            summary = rewrite.summarize(rewrite.run(server.url, "plain", rounds=2, seed=3))
        self.assertEqual((summary["exact"], summary["failed"]), (2, 0))
        self.assertGreater(summary["edited"]["repeated_share"], 0.8)
        self.assertLess(summary["new"]["repeated_share"], 0.2)
        self.assertGreater(summary["new"]["tps"], 0)

    def test_a_short_answer_is_not_a_speed(self):
        with PlainServer(reply=lambda body: "no") as server:
            summary = rewrite.summarize(rewrite.run(server.url, "plain", rounds=1))
        self.assertEqual((summary["failed"], summary["speedup"]), (2, None))


class ApiTest(unittest.TestCase):
    def test_a_missing_feature_is_named_and_a_dead_server_counts_nothing(self):
        def reply(body):
            text = json.dumps(body["messages"])
            word = re.search(r"reply is the word (\w+)", text) or re.search(r"puppy called (\w+)", text)
            return "Wednesday" if "Tuesday" in text else word.group(1) if word else "I would rather not say."
        with PlainServer(reply=reply) as server:
            results = api.run(api.Checks(server.url, "plain"))
            summary = api.summarize(results, api.alive(server.url))
        works = {name for name, row in results.items() if row["ok"]}
        self.assertEqual(works, {"chat", "system_message", "conversation", "cached_token_counts"})
        self.assertEqual((summary["passed"], summary["total"]), (4, 12))
        self.assertIn("404", results["text_completions"]["why"])
        self.assertEqual(results["reasoning"]["why"], "no --reasoning-on given")
        with PlainServer(dies_after=2) as server:
            code, line = quietly("api", server.url)
        self.assertEqual((code, line["passed"]), (1, None))

    def test_tool_calls_whole_and_streamed(self):
        def whole(body):
            text = body["messages"][0]["content"]
            if body["messages"][-1]["role"] == "tool":
                return {"message": {"content": f"It was {json.loads(body['messages'][-1]['content'])['celsius']} degrees."}, "finish_reason": "stop"}
            station, day = re.search(r"station (\S+) record on (\w+)", text).groups()
            call = {"id": "call_1", "type": "function",
                    "function": {"name": "station_reading", "arguments": json.dumps({"station": station, "day": day})}}
            return {"message": {"content": None, "tool_calls": [call]}, "finish_reason": "tool_calls"}
        with PlainServer(whole=whole) as server:
            checks = api.Checks(server.url, "plain")
            for _ in range(8):  # the readings are drawn anew, negative ones among them
                checks.tools()
                checks.tools_streamed()

    def test_the_picture_is_a_valid_png(self):
        import base64, struct, zlib
        data = base64.b64decode(api.picture((1, 2, 3), (4, 5, 6), 8).split(",")[1])
        self.assertEqual(struct.unpack(">II", data[16:24]), (8, 8))
        start = data.index(b"IDAT")
        size, = struct.unpack(">I", data[start - 4:start])
        self.assertEqual(zlib.decompress(data[start + 4:start + 4 + size]), (b"\0" + bytes((1, 2, 3)) * 4 + bytes((4, 5, 6)) * 4) * 8)


class CommandTest(unittest.TestCase):
    """Every new command writes a result of its kind that compares with itself."""

    COMMANDS = {
        "prefill": ["--sizes", "2048", "--repeats", "2", "--no-vllm", "--replay"],
        "stall": ["--sizes", "4096", "--streams", "2", "--max-tokens", "3000", "--warmup", "0.1", "--tail", "0.1", "--repeats", "2",
              "--probes", "0.01", "--probe-tokens", "200", "--control", "--no-vllm"],
        "repeatability": ["--prompts", "1", "--long-prompts", "1", "--batch", "3", "--long-tokens", "900", "--prefix-tokens", "900",
                      "--tail-tokens", "500", "--max-tokens", "8"],
        "returning": ["--conversations", "3", "--tokens", "2048", "--again", "2", "--max-tokens", "4"],
        "rewrite": ["--rounds", "2", "--new-tokens", "40", "--edited-tokens", "40"],
        "sanity": ["--chunk-tokens", "512", "--max-tokens", "16"],
        "api": []}

    def check(self, name: str) -> None:
        reply = (lambda body: "word " * 20) if name == "api" else None  # the checks need no long answers
        with PlainServer(read_tps=200000, reply=reply) as server, tempfile.TemporaryDirectory() as tmp:
            out = str(Path(tmp) / f"{name}.json")
            code, line = quietly(name, server.url, *self.COMMANDS[name], "--label", "x", "--output", out)
            self.assertEqual(code, 0, line)
            result = json.loads(Path(out).read_text())
            self.assertEqual((result["schema"], result["label"]), (f"sonar-{name}/1", "x"))
            with contextlib.redirect_stdout(io.StringIO()) as shown:
                self.assertEqual(cli.main(["compare", out, out]), 0)
            self.assertNotIn("better", shown.getvalue())
            self.assertNotIn("worse", shown.getvalue())

    def test_prefill(self):
        self.check("prefill")

    def test_stall(self):
        self.check("stall")

    def test_repeatability(self):
        self.check("repeatability")

    def test_returning(self):
        self.check("returning")

    def test_rewrite(self):
        self.check("rewrite")

    def test_api(self):
        self.check("api")

    def test_sanity(self):
        self.check("sanity")


class SanityTest(unittest.TestCase):
    def test_one_pass_verifies_all_five_invariants(self):
        with PlainServer(scores="prompt_logprobs") as server:
            checks = sanity.run(server.url, "plain", chunk_tokens=512, max_tokens=16)
            summary = sanity.summarize(checks, api.alive(server.url))
        self.assertTrue(summary["ok"])
        self.assertEqual(summary["failed"], 0)
        self.assertEqual(summary["passed"], 5)
        self.assertEqual(set(summary["checks"]), set(sanity.CHECKS))

    def test_plain_chat_without_optional_extensions_still_passes(self):
        def refuse_extras(body):
            for key in ("cache_salt", "ignore_eos", "top_logprobs"):
                if key in body:
                    return f"unknown field {key}"
            return None

        with PlainServer(refuses=refuse_extras, counts_cache=False) as server:
            checks = sanity.run(server.url, "plain", chunk_tokens=512, max_tokens=16)
            summary = sanity.summarize(checks, api.alive(server.url))
        self.assertTrue(summary["ok"])
        self.assertEqual(summary["failed"], 0)
        self.assertEqual(summary["checks"]["continuation"], "unverified")
        self.assertEqual(summary["checks"]["batch_and_edit"], "passed")
        self.assertEqual(summary["checks"]["small_talk"], "passed")
        self.assertEqual(summary["checks"]["post_eos"], "unsupported")
        self.assertEqual(summary["checks"]["rising_scores"], "unsupported")

    def test_multi_turn_drift_and_collapsed_reply_are_caught(self):
        seen_turn2 = [0]

        def broken_reply(body):
            msgs = body["messages"]
            if len(msgs) == 3:
                seen_turn2[0] += 1
                return f"sum is {100 + seen_turn2[0]}"
            if msgs[0]["content"] == "Hello":
                return "Let me know if there\n there is anything else"
            return "steady answer " * 8

        with PlainServer(reply=broken_reply) as server:
            checks = sanity.run(server.url, "plain", chunk_tokens=512, max_tokens=16)
            summary = sanity.summarize(checks, api.alive(server.url))
        self.assertFalse(summary["ok"])
        self.assertEqual(summary["checks"]["continuation"], "failed")
        self.assertEqual(summary["checks"]["small_talk"], "failed")


if __name__ == "__main__":
    unittest.main()
