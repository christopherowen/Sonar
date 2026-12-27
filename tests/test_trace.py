"""One forward pass out of recordings of several Sparks: found without knowing the engine, cut at
the same place on every Spark, and added up so that the parts make the whole."""

import contextlib
import gzip
import io
import json
import random
import tempfile
import unittest
from pathlib import Path

from sonar import __main__ as cli, inside, trace, versions

LAYERS, PASS, OFFSET = 12, 20_000_000, 700_000  # a pass of 20 ms; the second Spark's clock is 0.7 ms ahead
START = 1_800_000_000_000_000_000


def recording(spark: int, *, passes: int = 9, seed: int = 0, first: int = 0, tail: str = "E 0 0") -> str:
    """What the recorder writes: each pass embeds, runs its layers, picks a token and rests."""
    rng, lines, at = random.Random(seed), [], START + spark * OFFSET
    shift = 5_000  # CUPTI's clock is 5 µs behind the real one
    for number in range(passes):
        begin = START + spark * OFFSET + number * PASS + random.Random(number).randint(0, 2_000_000)  # passes differ, alike on both
        if number < first:
            continue
        put = lambda name, start, length, stream=7: lines.append(f"K {start - shift} {start + length - shift} {stream} 0 0 4 1 1 {name}")
        put("_ZN3eng5embedEPf", begin, 50_000)
        for layer in range(LAYERS):
            t = begin + 100_000 + layer * 1_300_000 + rng.randint(0, 9_000)
            put("_ZN3eng9attentionEPf", t, 400_000)
            put("_ZN3eng7expertsILi4EEEvPfi", t + 300_000, 600_000, stream=8)  # overlaps the end of attention
            put("_ZN3eng13wait_for_peerEv", t + 900_000, 200_000)
        put("_ZN3eng6sampleEPf", begin + 16_000_000, 100_000)
        lines.append(f"C {begin + 16_200_000 - shift} {begin + 16_210_000 - shift} 7 0 0 64 2")
    end = START + spark * OFFSET + passes * PASS
    return "\n".join(["V 1", f"T {at - shift - 1000} {at - 1000}", *lines, f"T {end - shift} {end}", tail]) + "\n"


def iket(kernels: dict[str, int]) -> dict:
    """What ``run-iket --postprocess json`` writes, for two launches of each kernel: four warps that
    load for the first half, wait in the middle of it, compute in the second and end unmarked."""
    names, launches = ["load", "wait", "compute", "crossing"], []
    for number, (kernel, length) in enumerate(kernels.items()):
        for start in (10_000 * number, 10_000 * number + 5_000):
            at = lambda share: start + round(length * share)
            mark = lambda name, a, b, warp, last=None: {"rangeNameIdx": names.index(name), "startTs": at(a), "endTs": at(b), "rangeType": 2, "rangeScope": 0,
                                                        "warpLocIdxs": [warp, warp if last is None else last], "internalEvents": []}
            launches.append({"kernelName": kernel, "gridId": len(launches), "contextId": 1, "gridDimX": 4, "gridDimY": 1, "gridDimZ": 1, "markers": [],
                             "warpLifetimes": [{"startTs": start, "endTs": at(1), "locIdx": warp} for warp in range(4)],
                             "ranges": [m for warp in range(4) for m in (mark("load", 0, .4, warp), mark("wait", .1, .2, warp), mark("compute", .5, 1, warp))]
                             + [mark("crossing", 0, 1, 0, 3)]})
    return {"meta": {"version": 1}, "stringTable": names, "locationTable": [], "launches": launches[:1], "graphLaunches": {"graph_exec_1:0": launches[1:]}}


CLOCKS = [{"offset_ns": 0, "error_ns": 0}, {"offset_ns": -OFFSET, "error_ns": 20_000}]
RULES = {"groups": [["network", "wait_"], ["experts", "experts"], ["attention", "attention"], ["output", "sample"]],
         "phases": {"write": [["Model", "embed"], ["Choosing", "sample"], ["Never", "nothing_like_it"]]}}


class TraceTest(unittest.TestCase):
    def ranks(self, **options) -> list:
        return [[(a + clock["offset_ns"], b + clock["offset_ns"], *rest) for a, b, *rest in trace.parse(recording(i, seed=i, **options))["events"]]
                for i, clock in enumerate(CLOCKS)]

    def test_a_pass_begins_where_the_engine_starts_again(self):
        name, starts = trace.period(self.ranks()[0])
        self.assertEqual((name, len(starts)), ("_ZN3eng5embedEPf", 9))

    def test_every_spark_is_cut_at_the_same_pass(self):
        one, two = trace.cut(self.ranks())
        self.assertEqual((len(one), len(two)), (3 * LAYERS + 3, 3 * LAYERS + 3))
        self.assertLess(abs(one[0][0] - two[0][0]), 1000)  # the same moment, once the clocks agree
        self.assertEqual([one[0][5], one[-1][5]], ["_ZN3eng5embedEPf", "copy GPU to host"])

    def test_a_spark_that_began_recording_later_still_matches(self):
        early, late = self.ranks()[0], [e for e in self.ranks()[1] if e[0] > START + 3 * PASS]
        one, two = trace.cut([early, late])
        self.assertLess(abs(one[0][0] - two[0][0]), 1000)
        with self.assertRaisesRegex(trace.TraceError, "share no whole pass"):
            trace.cut([[e for e in early if e[0] < START + 4 * PASS], [e for e in late if e[0] > START + 5 * PASS]])

    def test_the_parts_add_up_to_the_pass(self):
        made = trace.record(trace.cut(self.ranks()), RULES)
        for spark in made["sparks"]:
            share = dict(spark["share_us"])
            self.assertAlmostEqual(share.pop("all"), sum(share.values()), delta=1)
            self.assertAlmostEqual(share["attention"], LAYERS * 400, delta=1)
            self.assertAlmostEqual(share["experts"], LAYERS * 500, delta=1)  # what it adds after attention
            self.assertAlmostEqual(share["network"], LAYERS * 200, delta=1)
            self.assertAlmostEqual(spark["together_us"], LAYERS * 100, delta=1)
            self.assertEqual(spark["rows"], 2)
            for a in range(2):  # nothing overlaps within a row
                row = sorted(event for event in spark["events"] if event[3] == a)
                self.assertTrue(all(x[0] + x[1] <= y[0] + 1 for x, y in zip(row, row[1:])))
        self.assertEqual([label for label, _ in made["phases"]], ["Model", "Choosing"])
        self.assertAlmostEqual(made["phases"][1][1] / 10, 16_000, delta=1)

    def test_names_are_a_kernels_own(self):
        for full, wanted in (("void eng::experts<4>(float*, int)", "eng::experts"), ("copy GPU to host", "copy GPU to host"),
                             ("eng::(anonymous namespace)::norm(eng::attention::View const*)", "eng::norm"), ("plain_c_kernel", "plain_c_kernel")):
            self.assertEqual(trace.own(full), wanted)
        # A type among a kernel's parameters must not decide its group.
        self.assertEqual(trace.group(trace.own("eng::norm(eng::attention::View const*)"), RULES["groups"]), "other")
        self.assertEqual(trace.group("copy GPU to host", RULES["groups"]), "copies")

    def test_a_recording_with_holes_is_refused(self):
        for text, why in ((recording(0, tail="E 3 0"), "3 records were lost"), (recording(0, tail=""), "not whole")):
            with self.assertRaisesRegex(trace.TraceError, why):
                trace.parse(text)
        with self.assertRaisesRegex(trace.TraceError, "steady interval"):
            trace.cut([trace.parse(recording(0, passes=2))["events"]])

    def test_the_recorder_says_which_form_it_writes(self):
        text = recording(0)
        self.assertEqual(trace.parse(text.removeprefix("V 1\n")), trace.parse(text))  # from before it said so
        with self.assertRaisesRegex(trace.TraceError, "newer recorder"):
            trace.parse(text.replace("V 1", "V 2", 1))

    def test_marks_inside_kernels_are_laid_over_a_pass(self):
        with tempfile.TemporaryDirectory() as tmp:
            marks = Path(tmp) / "iket.json.gz"
            marks.write_bytes(gzip.compress(json.dumps(iket({"eng::attention": 1000, "never_ran": 500})).encode()))
            plain = trace.record(trace.cut(self.ranks()), RULES)
            made = trace.record(trace.cut(self.ranks()), RULES, marks=[str(marks)])
            layer = made.pop("layers")[0]
            self.assertEqual((layer["layer"], layer["source"], len(layer["kernels"])), ("sonar-inside/1", "IKET", 1))
            kernel = layer["kernels"][0]
            self.assertEqual((kernel["size"], kernel["launches"], kernel["length_us"]), ("4x1x1", 2, 1.0))
            parts = {name: (share, slices) for name, share, slices in kernel["parts"]}
            # Half loads and then computes; the nested wait takes its time from the load around it.
            self.assertEqual({name: share for name, (share, _) in parts.items()}, {"compute": 50.0, "load": 30.0, "wait": 10.0, "not marked": 10.0})
            self.assertEqual((parts["load"][1][5], parts["compute"][1][5], parts["compute"][1][-1]), (100, 0, 100))
            self.assertTrue(all(98 <= sum(slices[i] for _, slices in parts.values()) <= 102 for i in range(24)))
            # Every attention kernel points at it, and without the marks the pass is the same.
            for spark in made["sparks"]:
                self.assertEqual({made["names"][e[2]][0] for e in spark["events"] if len(e) > 4}, {"attention"})
                spark["events"] = [e[:4] for e in spark["events"]]
            self.assertEqual(made, plain)

            for value, why in ((iket({"never_ran": 5}), "no marked kernel of this pass is in .* never_ran 4x1x1"),
                               (iket({"eng::attention": 1000}) | {"meta": {"version": 2}}, "has version 2"), ({"launches": []}, "not a JSON trace from run-iket")):
                marks.write_text(json.dumps(value))
                with self.subTest(why), self.assertRaisesRegex(inside.InsideError, why):
                    trace.record(trace.cut(self.ranks()), RULES, marks=[str(marks)])

    def test_what_was_running_before_the_recording_is_left_out(self):
        stale = f"K {START - 60_000_000_000} {START + 5_000_000} 7 0 0 1 1 1 _ZN3eng9attentionEPf\n"
        clean = trace.parse(recording(0))["events"]
        self.assertEqual(trace.parse(recording(0).replace("\nK", "\n" + stale + "K", 1))["events"], clean)

    def test_reading_begins_after_the_last_rest_and_ends_with_the_first_word(self):
        ranks = [[(START + at, START + at + 40_000_000, 7, 0, 0, "read", "") for at in range(begin, begin + 2_000_000_000, 50_000_000)]
                 for begin in (3_000_000_000, 3_000_100_000)]
        ranks[0].insert(0, (START, START + 1_000_000, 7, 0, 0, "sizing", ""))  # an earlier, shorter request
        chosen = trace.reading(ranks, 900_000_000)
        self.assertEqual([len(events) for events in chosen], [18, 18])
        self.assertEqual({event[5] for event in chosen[0]}, {"read"})

    def test_a_kept_recording_becomes_a_pass_again(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw, rules, out = Path(tmp) / "raw.gz", Path(tmp) / "kernels.json", Path(tmp) / "pass.json"
            rules.write_text(json.dumps({"alpha": RULES}))
            with gzip.open(raw, "wt") as file:
                file.write(json.dumps({"schema": trace.RECORDING, "what": "write", "about": {"streams": 1, "tokens_per_s": 100.0}, "window": None, "clocks": CLOCKS,
                                       "raw": [recording(0), recording(1, seed=1)], "started_utc": "2026-12-27T00:00:00Z"}))
            with contextlib.redirect_stdout(io.StringIO()) as shown:
                self.assertEqual(cli.main(["trace", "http://x", "--nodes", "a,b", "--folder", "x", "--from-raw", str(raw), "--kernels", str(rules),
                                           "--engine", "alpha", "--engine-version", "v1", "--shape", "tp2", "--output", str(out)]), 0)
            made = json.loads(out.read_text())
        self.assertEqual((made["schema"], made["engine"], made["released"], made["shape"]), ("sonar-trace/1", "alpha", True, "tp2"))
        self.assertEqual((made["test"], made["tool"]["name"], made["kernels_sha256"]), (versions.test("trace"), "sonar", trace.rules_digest(RULES)))
        self.assertEqual((made["clock_error_us"], len(made["sparks"])), (20.0, 2))
        self.assertAlmostEqual(made["step_tokens"], made["length_us"] / 1e4, delta=0.01)
        self.assertIn('"length_ms": 16.21', shown.getvalue())


if __name__ == "__main__":
    unittest.main()
