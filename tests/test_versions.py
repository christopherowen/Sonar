"""Test versions, format versions, and a guard: a test that changed must not keep its number unnoticed.

The guard keeps a fingerprint of every function and constant a test's figures pass through, found by
following names from the test's command. When one changes, decide whether the same engine could now
get another figure. If so, raise the test in ``sonar/versions.py`` (or VERSION in the check's file).
Either way, record the new state with ``python3 -m tests.test_versions``. Comments, docstrings and
layout don't count.
"""

import ast
import hashlib
import json
import re
import unittest
from pathlib import Path
from unittest import mock

from sonar import __main__ as cli, check, versions

ROOT = Path(__file__).resolve().parent.parent
RECORDED = Path(__file__).with_name("versions.json")
CHECKS = sorted((ROOT / "site" / "checks").glob("*.py"))
# What decides no figure: format names, versions, and how results are written and announced.
NEUTRAL = {"SCHEMA", "RECORD", "RECORDING", "KINDS", "finish", "write_json", "format_json", "read_json", "progress", "started"}
IN_MAIN = ("run", "engine", "model", "prefill", "stall")


def dump(node) -> str:
    """The same text on every Python that can run Sonar."""
    if isinstance(node, list):
        return "[" + ",".join(map(dump, node)) + "]"
    if not isinstance(node, ast.AST):
        return repr(node)
    parts = []
    for name, value in ast.iter_fields(node):
        if name == "body" and isinstance(node, (ast.FunctionDef, ast.ClassDef, ast.Module)) and ast.get_docstring(node, clean=False) is not None:
            value = value[1:]
        if name not in ("ctx", "kind", "type_comment", "is_lazy") and value is not None and value != []:
            parts.append(f"{name}={dump(value)}")
    return f"{type(node).__name__}({','.join(parts)})"


class Source:
    """One module's top-level definitions, and what each imported name stands for."""

    def __init__(self, path: Path):
        self.defined: dict[str, ast.AST] = {}
        self.imported: dict[str, tuple[str, str | None]] = {}
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in tree.body:
            targets = node.targets if isinstance(node, ast.Assign) else [node.target] if isinstance(node, ast.AnnAssign) else []
            for name in [node.name] if isinstance(node, (ast.FunctionDef, ast.ClassDef)) else [
                    part.id for target in targets for part in ast.walk(target) if isinstance(part, ast.Name)]:
                self.defined[name] = node
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and (node.level == 1 or node.module == "sonar"):
                for alias in node.names:
                    inner = node.module if node.level == 1 else None
                    self.imported[alias.asname or alias.name] = (inner, alias.name) if inner else (alias.name, None)

    def uses(self, name: str) -> set[tuple[str | None, str]]:
        """(module or None for this one, name) of everything a definition refers to."""
        out = set()
        for node in ast.walk(self.defined[name]):
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and self.imported.get(node.value.id, ("", ""))[1] is None:
                out.add((self.imported[node.value.id][0], node.attr))
            elif isinstance(node, ast.Name):
                if node.id in self.defined:
                    out.add((None, node.id))
                elif self.imported.get(node.id, ("", None))[1]:
                    out.add(self.imported[node.id])
        return out


def pieces() -> dict[str, dict[str, str]]:
    """For each test, what its figures pass through: ``module.name`` and a fingerprint."""
    sources = {path.stem: Source(path) for path in (ROOT / "sonar").glob("*.py")}
    del sources["versions"]

    def follow(source: Source, home: str, names) -> dict[str, str]:
        found, todo = {}, [(home, name) for name in names]
        while todo:
            module, name = todo.pop()
            where = source if module == home else sources.get(module)
            key = f"{module}.{name}"
            if where is None or name not in where.defined or name in NEUTRAL or key in found:
                continue
            found[key] = digest(dump(where.defined[name]))
            todo += [(other or module, used) for other, used in where.uses(name)]
        return found

    def digest(text: str) -> str:
        return hashlib.sha256(text.encode()).hexdigest()[:12]

    commands = next(action.choices for action in cli.build_parser()._actions if isinstance(action.choices, dict))
    out = {}
    for test in versions.TESTS:
        if test == "power":
            out[test] = follow(sources["power"], "power", ("PowerWatch", "output_tokens")) | {
                "power_sensor": digest(dump(ast.parse((ROOT / "sonar/power_sensor.py").read_text(encoding="utf-8"))))}
            continue
        if test == "record":
            out[test] = follow(sources["site"], "site", ("import_suite",))
            continue
        home, root = ("__main__", f"command_{test}") if test in IN_MAIN else (test, "command")
        defaults = sorted((action.dest, repr(action.default)) for action in commands[test]._actions if action.dest not in ("help", "url", "output", "label"))
        out[test] = follow(sources[home], home, (root,)) | {f"{test} defaults": digest(repr(defaults))}
    recorder = re.sub(r"/\*.*?\*/|\s+", " ", (ROOT / "trace/sonar_trace.c").read_text(encoding="utf-8"), flags=re.S)
    out["trace"]["sonar_trace.c"] = digest(recorder)
    for path in CHECKS:
        source = Source(path)
        out[path.stem] = follow(source, path.stem, [name for name in source.defined if name != "VERSION"])
    return out


def numbers() -> dict[str, int]:
    return versions.TESTS | {path.stem: check.load(str(path))[0].VERSION for path in CHECKS}


def changed(recorded: dict, now: dict[str, dict[str, str]]) -> dict[str, list[str]]:
    return {test: names for test, parts in now.items() if (names := sorted(name for name, print_ in parts.items() if recorded["pieces"].get(name) != print_))}


class GuardTest(unittest.TestCase):
    def test_a_changed_test_gets_a_decision(self):
        recorded, now = json.loads(RECORDED.read_text(encoding="utf-8")), pieces()
        self.assertEqual({}, changed(recorded, now), "\nThese tests changed. Could the same engine now get another figure? Then raise the test's "
                         "number in sonar/versions.py (or VERSION in the check's file).\nEither way, record it: python3 -m tests.test_versions")
        self.assertEqual(recorded["tests"], numbers(), "\nA number changed without being recorded: python3 -m tests.test_versions")

    def test_the_guard_sees_what_decides_a_figure(self):
        now = pieces()
        for test, piece in (("agents", "agents.jobs"), ("run", "load.run"), ("run", "report.summarize"), ("run", "client.stream_chat"), ("recall", "chat.Sizer"),
                            ("score", "score.PASSAGES"), ("prefill", "prefill.QUESTION"), ("engine", "engine.default_shapes"), ("trace", "trace.cut"), ("record", "site._repeats")):
            self.assertIn(piece, now[test])
        self.assertNotIn("report.format_comparison", {name for parts in now.values() for name in parts})  # tables decide nothing

    def test_only_meaning_counts(self):
        read = lambda text: dump(ast.parse(text))
        self.assertEqual(read("def f(a):\n  'About.'\n  # why\n  return (a + 1)"), read("def f(a): return a+1"))
        self.assertNotEqual(read("def f(a): return a+1"), read("def f(a): return a+2"))


class VersionTest(unittest.TestCase):
    def test_every_result_names_its_test(self):
        made = versions.stamp("sonar-agents/1")
        self.assertEqual((made["schema"], made["test"], made["tool"]["name"]), ("sonar-agents/1", "agents/1", "sonar"))
        self.assertEqual(versions.stamp("sonar-check/1", "tidy/3")["test"], "check/1 tidy/3")
        self.assertEqual(versions.of({"schema": "sonar-run/1"}), "run/1")  # recorded before tests had versions

    def test_different_versions_are_never_compared(self):
        old, new = ({"schema": "sonar-agents/1", "test": f"agents/{n}"} for n in (1, 2))
        versions.same(old, old, {"schema": "sonar-agents/1"})
        with self.assertRaisesRegex(SystemExit, "agents/1 and agents/2. Their figures can't be compared"):
            cli.compare_results(old, new, 3.0)

    def test_old_formats_are_brought_forward_and_newer_ones_named(self):
        steps = {"sonar-thing/1": lambda old: {"schema": "sonar-thing/2", "seconds": old["ms"] / 1000},
                 "sonar-thing/2": lambda old: old | {"schema": "sonar-thing/3", "unit": "s"}}
        with mock.patch.object(versions, "UPGRADES", steps):
            self.assertEqual(versions.upgrade({"schema": "sonar-thing/1", "ms": 1500}, "sonar-thing/3"), {"schema": "sonar-thing/3", "seconds": 1.5, "unit": "s"})
            for have, why in (("sonar-thing/4", "newer Sonar"), ("sonar-other/1", "expected schema"), (None, "expected schema"), ("sonar-thing/0", "no longer")):
                with self.subTest(have), self.assertRaisesRegex(versions.VersionError, why):
                    versions.upgrade({"schema": have}, "sonar-thing/3")

    def test_a_kept_result_in_an_older_format_still_compares(self):
        with mock.patch.dict(versions.KINDS, {"sonar-agents/2": "agents"}), mock.patch.object(
                versions, "UPGRADES", {"sonar-agents/1": lambda old: old | {"schema": "sonar-agents/2", "new": True}}):
            del versions.KINDS["sonar-agents/1"]
            self.assertTrue(versions.present({"schema": "sonar-agents/1"})["new"])
        self.assertEqual(versions.present({"schema": "sonar-agents/1"}), {"schema": "sonar-agents/1"})


if __name__ == "__main__":
    before, state = json.loads(RECORDED.read_text(encoding="utf-8")) if RECORDED.is_file() else {"tests": {}, "pieces": {}}, pieces()
    for name, parts in changed(before, state).items():
        old, new = before["tests"].get(name), numbers()[name]
        print(f"{name}: {f'version {old} -> {new}' if old != new else f'stays at version {new}'} ({', '.join(parts[:6])}{', ...' if len(parts) > 6 else ''})")
    everything = {name: print_ for parts in state.values() for name, print_ in parts.items()}
    RECORDED.write_text(json.dumps({"tests": numbers(), "pieces": dict(sorted(everything.items()))}, indent=1) + "\n", encoding="utf-8")
