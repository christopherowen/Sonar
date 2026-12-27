"""The tests of what a served model gets done: jobs with tools, screens, facts in long prompts,
many conversations, the prompt score, and checks written for one model."""

import contextlib
import importlib.util
import io
import json
import random
import tempfile
import unittest
from pathlib import Path

from sonar import __main__ as cli
from sonar import agents, chat, check, computer, recall, score, sessions

from . import clever_model
from .clever_model import Model
from .plain_server import PlainServer
from .test_any_engine import quietly

DEEPSEEK = Path(__file__).resolve().parent.parent / "site/checks/deepseek_v41_start_token.py"


def refuses(key: str):
    """A server without tools, or without pictures."""
    def why(body: dict) -> str | None:
        pictures = any(isinstance(message.get("content"), list) for message in body["messages"])
        return f"{key} are not supported" if (body.get("tools") if key == "tools" else pictures) else None
    return why


class AgentsTest(unittest.TestCase):
    def test_every_job_can_be_done_and_one_thing_more_spoils_it(self):
        for number in range(40):  # the records are drawn anew each round: none may be impossible
            for name, job in ((kind.__name__.lower(), kind(random.Random(f"{number}/{kind.__name__}"))) for kind in agents.KINDS):
                with self.subTest(job=name, number=number):
                    self.assertFalse(job.right())
                    solve = next(clever_model.SOLVERS[t["function"]["name"]] for t in job.TOOLS if t["function"]["name"] in clever_model.SOLVERS)
                    made = []

                    def call(tool, **args):
                        made.append((tool, args))
                        return json.loads(job.act(tool, args))
                    solve(job.goal, call)
                    self.assertTrue(job.right())
                    tool, args = made[-1]
                    if name == "settings":  # change the other service's port too
                        path = next(p for p, text in job.files.items() if "workers = 2" in text)
                        tool, args = "replace_line", {"path": path, "line": job.files[path].split("\n")[1], "new_line": "port = 1"}
                    elif name == "stock":
                        args = args | {"count": 1}
                    job.act(tool, args)
                    self.assertFalse(job.right())

    def test_a_model_that_can_do_them_does_them_all(self):
        with PlainServer(whole=Model()) as server:
            raw = agents.run(server.url, "plain", rounds=2, together=4)
        summary = agents.summarize(raw)
        self.assertEqual((summary["right"], summary["total"], summary["bad_calls"], summary["failed"]), (12, 12, 0, 0))
        self.assertGreater(summary["done_per_minute"], 0)

    def test_a_call_that_makes_no_sense_is_told_and_counted(self):
        def confused(body):
            said = [m["content"] for m in body["messages"] if m["role"] == "tool"]
            return clever_model._says("I give up.") if said else clever_model._calls("open_door", {"which": 1}, 1)
        with PlainServer(whole=confused) as server:
            raw = agents.run(server.url, "plain", rounds=1)
        summary = agents.summarize(raw)
        self.assertEqual((summary["right"], summary["bad_calls"], summary["calls"], summary["seconds"]), (0, 6, 6, None))
        self.assertIn("no tool called open_door", raw["jobs"][0]["actions"][0]["said"])

    def test_saying_it_is_done_does_not_make_it_done(self):
        with PlainServer(whole=lambda body: clever_model._says("Done.")) as server:
            self.assertEqual(agents.summarize(agents.run(server.url, "plain", rounds=1))["right"], 0)


class ComputerTest(unittest.TestCase):
    def test_an_engine_that_refuses_the_first_picture_is_asked_no_more(self):
        with PlainServer(whole=Model(), refuses=refuses("pictures")) as server:
            raw = computer.Computer(server.url, "plain").run(6, 4, 8)
            asked = len(server.bodies)
        summary = computer.summarize(raw)
        self.assertEqual((asked, summary["supported"], summary["failed"]), (1, False, 0))
        self.assertIsNone(summary["together"]["pictures_per_s"])

    def test_a_model_that_can_see_finishes_everything(self):
        with PlainServer(whole=Model()) as server:
            works = computer.Computer(server.url, "plain")
            raw = {"pointing": works.pointing(4), "tasks": works.tasks(2), "together": works.together(3)}
        summary = computer.summarize(raw)
        self.assertEqual([(summary[key]["right"], summary[key]["total"]) for key in ("pointing", "tasks", "together")], [(4, 4), (2, 2), (3, 3)])
        self.assertEqual((raw["tasks"][0]["turns"], summary["failed"]), (8, 0))  # field, code, four steps, submit, finish

    def test_a_form_needs_every_step_and_its_own_code(self):
        form = computer.Screen(random.Random(3), 1)
        click = lambda box: form.act("click", {"x": box[0] + 1, "y": box[1] + 1})
        self.assertEqual(form.act("type_text", {"text": form.token}), "No input focused.")
        click(form.field)
        click(form.submit)
        self.assertFalse(form.submitted)
        form.act("type_text", {"text": form.token})
        for _, box in form.steps:
            click(box)
        form.act("finish", {"code": form.confirmation})  # guessed before it was shown
        self.assertFalse(form.solved)
        click(form.submit)
        form.act("finish", {"code": form.confirmation})
        self.assertTrue(form.solved)

    def test_answers_are_read_in_the_forms_models_use(self):
        for text, wanted in (('{"x": 12, "y": 34}', (12, 34)), ("click(12, 34)", (12, 34)), ("<think>(1, 2)</think>[12, 34]", (12, 34)),
                             ('{"x": 0.5, "y": 0.25}', (500, 200)), ("no idea", None)):
            self.assertEqual(computer._parse_coords(text, 1000, 800), wanted)


class RecallTest(unittest.TestCase):
    def test_notes_lie_from_start_to_end(self):
        lines, questions = recall.notes(5)
        self.assertEqual(len(set(lines)), 2 * recall.CRATES)
        self.assertEqual([round(q["crate_at"], 1) for q in questions], [0.0, 0.3, 0.5, 0.8, 1.0])
        text = recall.plant("\n".join(f"line {n}" for n in range(1000)), lines)
        self.assertEqual([line for line in text.split("\n") if not line.startswith("line ")], lines)
        answer = clever_model.notes(text + recall.question(questions))
        self.assertTrue(all(row["right"] and row["bay_right"] for row in recall.grade(answer, questions)))

    def test_what_an_engine_forgets_costs_answers(self):
        """One keeps everything; one loses the first half of a long prompt; one refuses it."""
        def forgetful(body):
            text = body["messages"][0]["content"]
            return clever_model._says(clever_model.notes(text if len(text) < 40000 else text[len(text) // 2:]))
        with PlainServer(whole=Model()) as whole, PlainServer(whole=forgetful) as half, PlainServer(whole=Model(), refuses_over=12000) as short:
            runs = [recall.summarize(recall.run(server.url, "plain", [8192, 16384], max_tokens=64)) for server in (whole, half, short)]
        self.assertEqual(runs[0], {"right": {"8192": 5, "16384": 5}, "asked": 5, "refused": [], "failed": 0})
        self.assertEqual(runs[1]["right"]["8192"], 5)
        self.assertLess(runs[1]["right"]["16384"], 4)
        self.assertEqual((runs[2]["right"], runs[2]["refused"], runs[2]["failed"]), ({"8192": 5}, [16384], 0))


class SessionsTest(unittest.TestCase):
    def test_later_turns_show_whether_conversations_were_kept(self):
        rows = []
        for cache in (1000, 0):
            with PlainServer(read_tps=100000, cache=cache) as server:
                rows += sessions.summarize(sessions.run(server.url, "plain", [6], tokens=2048, turns=2, max_tokens=5))
        kept, lost = rows
        self.assertEqual((kept["failed"], lost["failed"]), (0, 0))
        self.assertGreater(kept["reused_share"]["p50"], 0.8)
        self.assertEqual(lost["reused_share"]["p50"], 0)
        self.assertLess(kept["later_turns_s"]["p50"], 0.5 * kept["first_turn_s"]["p50"])
        self.assertGreater(lost["later_turns_s"]["p50"], 2 * kept["later_turns_s"]["p50"])

    def test_a_full_engine_turns_conversations_away(self):
        with PlainServer(places=2, chunk_s=0.01) as server:
            row = sessions.summarize(sessions.run(server.url, "plain", [6], tokens=2048, turns=2, max_tokens=10))[0]
        self.assertGreater(row["failed"], 0)
        self.assertEqual(row["turned_away"], row["failed"])


class ScoreTest(unittest.TestCase):
    def test_both_ways_of_asking_give_the_same_score(self):
        found = []
        for way in ("echo", "prompt_logprobs"):
            with PlainServer(scores=way) as server:
                raw = score.run(server.url, "plain", tokens=2000)
            self.assertEqual(raw["way"], way)
            found.append(score.summarize(raw))
        self.assertEqual(found[0]["nll"], found[1]["nll"])
        self.assertEqual((found[0]["supported"], found[0]["failed"]), (True, 0))

    def test_a_server_without_either_is_not_a_failure(self):
        with PlainServer() as server:
            summary = score.summarize(score.run(server.url, "plain", tokens=2000))
        self.assertEqual((summary["supported"], summary["failed"], summary["nll"]), (False, 0, None))

    def test_numbers_that_cannot_be_log_probabilities_are_refused(self):
        for values in ([-1.0] * 30, [0.7] * 100, [float("nan")] * 100):
            with self.assertRaises(chat.ChatError):
                score._finite(values, None)
        with self.assertRaisesRegex(chat.ChatError, "scored 100 of 300 tokens"):
            score._finite([-1.0] * 100, 300)


class CheckTest(unittest.TestCase):
    def test_a_check_runs_only_on_its_own_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "even.py"
            path.write_text('TITLE, NOTE, VERSION, MODELS = "Even", "None.", 3, "clock"\n'
                            'def run(post, log):\n'
                            '    said = post({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 4})\n'
                            '    return {"passed": len(said["choices"][0]["message"]["content"].split()), "total": 4}\n')
            for model, wanted in (("clock-1", (True, 4)), ("plain", (False, None))):
                with PlainServer(model=model) as server:
                    code, line = quietly("check", server.url, "--file", str(path))
                self.assertEqual((code, line["applies"], line["passed"]), (0, *wanted))
            path.write_text("TITLE = 'no more'")
            with self.assertRaisesRegex(check.CheckError, "a check needs NOTE, VERSION, MODELS, run"):
                check.load(str(path))

    def test_a_check_waits_for_a_server_that_is_full(self):
        module, _ = check.load(str(DEEPSEEK))
        with PlainServer(reply=lambda body: "Hello there.", model="deepseek-v4.1-flash", places=1, chunk_s=0.001) as server:
            result = check.run(server.url, "deepseek-v4.1-flash", module)
            self.assertEqual((result["passed"], result["total"]), (64, 64))
        with PlainServer(model="deepseek-v4.1-flash", places=0) as server, self.assertRaisesRegex(chat.ChatError, "64 of 64 replies failed.*503"):
            check.run(server.url, "deepseek-v4.1-flash", module, patience=0.5)

    def test_the_deepseek_check_counts_broken_replies(self):
        spec = importlib.util.spec_from_file_location("deepseek_check", DEEPSEEK)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.assertEqual(module.visible_damage("Let me know if the\n first one", "", "stop"), ["broken line"])
        self.assertEqual(module.visible_damage("Hello! How can\n", "", "stop"), ["cut off"])
        self.assertEqual(module.visible_damage("Hello! How canusing can I help?", "", "stop"), ["glued words"])
        self.assertEqual(module.visible_damage("Let me know if there\u516c\u53f8 is more.", "", "stop"), ["other script"])
        for whole in ("Hello!\n\n- One\n- Two\n", "\u4f60\u597d\uff01", "How can I help? I cannot wait. What would your plan be?"):
            self.assertEqual(module.visible_damage(whole, "", "stop"), [])
        top = lambda *pairs: [{"token": token, "logprob": value} for token, value in pairs]
        self.assertTrue(module.is_document_start(top(("\n", -2.0), ("<", -2.4), ("#", -2.9), ("a", -4.0))))
        self.assertFalse(module.is_document_start(top(("\n", -0.1), ("<", -2.4), ("#", -2.9))))  # it is sure of a newline
        with PlainServer(model="DeepSeek-V4.1", whole=lambda body: clever_model._says("Hello there." if body["temperature"] else "How can\n")) as server:
            code, line = quietly("check", server.url, "--file", str(DEEPSEEK))
        self.assertEqual((code, line["total"], line["total"] - line["passed"], line["evidence"]), (0, 64, 16, "text"))


class CommandTest(unittest.TestCase):
    """Every command writes a result of its kind that compares with itself, and tells an engine
    that lacks what the test needs from one that failed."""

    COMMANDS = {"agents": ["--rounds", "1"], "computer": ["--pointing", "2", "--tasks", "1", "--together", "2"],
                "recall": ["--sizes", "8192,16384"], "sessions": ["--levels", "2,4", "--tokens", "2048", "--turns", "2", "--max-tokens", "6"],
                "score": ["--tokens", "2000"], "check": ["--file", str(DEEPSEEK)]}

    def test_results(self):
        with PlainServer(whole=Model(lambda body: "word " * 8), model="deepseek-v4.1", scores="echo") as server, tempfile.TemporaryDirectory() as tmp:
            for name, options in self.COMMANDS.items():
                with self.subTest(name):
                    out = str(Path(tmp) / f"{name}.json")
                    code, line = quietly(name, server.url, *options, "--label", "x", "--output", out)
                    self.assertEqual(code, 0, line)
                    self.assertEqual(json.loads(Path(out).read_text())["schema"], f"sonar-{name}/1")
                    with contextlib.redirect_stdout(io.StringIO()) as shown:
                        self.assertEqual(cli.main(["compare", out, out]), 0)
                    self.assertNotRegex(shown.getvalue(), "better|worse|changed")

    def test_an_engine_without_the_feature_is_told_from_a_broken_one(self):
        for name, lacks in (("agents", "tools"), ("computer", "pictures")):
            with self.subTest(name):
                with PlainServer(whole=Model(), refuses=refuses(lacks)) as server:
                    code, line = quietly(name, server.url, *self.COMMANDS[name])
                self.assertEqual((code, line["supported"], line["failed"]), (0, False, 0))
                with PlainServer(whole=Model(), dies_after=3) as server:
                    code, line = quietly(name, server.url, *self.COMMANDS[name])
                self.assertEqual((code, line["supported"]), (1, True))
                self.assertGreater(line["failed"], 0)


if __name__ == "__main__":
    unittest.main()
