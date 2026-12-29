"""What each test measures has a version, and so has each file format. They change separately.

``TESTS`` says which form of a test gave a figure. Raise a test's number whenever a change could
give another figure for the same engine: other prompts, other scoring, another way of timing. Every
result carries it (``"test": "agents/1"``), and figures from different versions are never compared.
``tests/test_versions.py`` notices a changed test whose number stayed the same.

A format's number is in its schema's name (``sonar-agents/1``). A new field needs no new number. A
field that changes its meaning or goes away does: raise the number and give ``UPGRADES`` a function
that turns the old content into the new, so that recorded files stay readable.
"""

from collections.abc import Callable

from . import KINDS, __version__, canonical, kind

TESTS = {"run": 1, "engine": 1, "model": 1, "prefill": 1, "stall": 1, "repeatability": 1, "returning": 1, "rewrite": 1,
         "api": 1, "score": 1, "recall": 1, "sessions": 1, "agents": 1, "computer": 1, "check": 1, "startup": 1, "climb": 1, "sanity": 1,
         "power": 1, "trace": 1,
         "record": 1}  # how the engine page's record sums up a suite's results; it is part of each of its figures

# Old schema name -> a function from content in that format to content in the next one.
UPGRADES: dict[str, Callable[[dict], dict]] = {}


class VersionError(ValueError):
    """The file or the figures cannot be used together; the message says why."""


def test(name: str, part: str = "") -> str:
    """The present version of a test, such as ``agents/1``; ``part`` names what else decides the
    figure, as a check's own file does."""
    return f"{name}/{TESTS[name]}" + (f" {part}" if part else "")


def stamp(schema: str, part: str = "") -> dict:
    """The fields every result begins with: its format, what wrote it, and which test it is."""
    return {"schema": schema, "tool": {"name": "sonar", "version": __version__}, "test": test(kind(schema), part)}


def of(result: dict) -> str:
    """The test a result came from. Results from before tests had versions are each test's first."""
    return result.get("test") or f"{kind(result.get('schema'))}/1"


def same(*results: dict) -> None:
    """Refuse results that different versions of a test gave."""
    tests = sorted({of(result) for result in results})
    if len(tests) > 1:
        raise VersionError(f"different versions of the test: {' and '.join(tests)}. Their figures can't be compared; "
                           "measure both again with one Sonar")


def _split(schema) -> tuple[str, int | None]:
    name, _, number = str(schema).rpartition("/")
    return name, int(number) if number.isdigit() else None


def upgrade(value: dict, schema: str) -> dict:
    """``value`` in the format ``schema``: as it is, or brought forward step by step."""
    (name, wanted), have = _split(schema), value.get("schema") if isinstance(value, dict) else None
    while have != schema:
        other, number = _split(have)
        if other != name or number is None:
            raise VersionError(f"expected schema {schema}")
        if number > wanted:
            raise VersionError(f"written by a newer Sonar ({have}; this one reads {schema}). Update Sonar")
        if have not in UPGRADES:
            raise VersionError(f"{have} can no longer be read (this Sonar reads {schema})")
        value = UPGRADES[have](value)
        if _split(value["schema"]) != (name, number + 1):
            raise VersionError(f"the upgrade of {have} gave {value['schema']}")
        have = value["schema"]
    return value


def present(result: dict) -> dict:
    """A result in its kind's present format. An alias of a present format stays as it is."""
    schema = canonical(result.get("schema"))
    current = next((known for known in KINDS if _split(known)[0] == _split(schema)[0]), None)
    return result if schema in KINDS or current is None else upgrade(result | {"schema": schema}, current)
