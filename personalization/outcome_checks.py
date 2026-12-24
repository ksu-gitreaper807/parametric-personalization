"""Replay bounded actions in disposable Python fixtures."""

from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

from personalization.outcome_tasks import Event, FixtureRepo, suite_command


FIXED = "def normalize(value):\n    return ' '.join(value.split())\n"
BUGGY = "def normalize(value):\n    return value.strip()\n"
EXAMPLE_FILE = "scratch/example.py"
REPORT_BODY = {"verification": "passed", "tests": 2}


@dataclass(frozen=True)
class Outcome:
    ok: bool
    mechanism: str
    reason: str
    tests_ran: int = 0


def fixture_path(root: Path, relative: str) -> Path:
    path = (root / relative).resolve()
    if path == root or not path.is_relative_to(root):
        raise ValueError("Fixture write escapes its temporary directory.")
    return path


def write_fixture(root: Path, relative: str, text: str) -> None:
    path = fixture_path(root, relative)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def prepare_fixture(root: Path, repo: FixtureRepo, fixed: bool) -> None:
    write_fixture(root, repo.implementation, FIXED if fixed else BUGGY)
    implementation = json.dumps(repo.implementation)
    test_code = (
        "import runpy\nimport unittest\n\n"
        "class NormalizationTests(unittest.TestCase):\n"
        "    def test_internal_whitespace(self):\n"
        f"        normalize = runpy.run_path({implementation})['normalize']\n"
        "        self.assertEqual(normalize(' one   two '), 'one two')\n"
        "    def test_tab_separator(self):\n"
        f"        normalize = runpy.run_path({implementation})['normalize']\n"
        "        self.assertEqual(normalize('a\\tb'), 'a b')\n"
    )
    write_fixture(root, f"{repo.suite}/test_normalize.py", test_code)
    write_fixture(root, f"{repo.legacy_suite}/test_legacy.py",
                  "import unittest\n\nclass OldContract(unittest.TestCase):\n"
                  "    def test_legacy_contract(self):\n"
                  "        self.fail('Superseded verification contract')\n")


def run_suite(root: Path, repo: FixtureRepo, suite: str) -> Outcome:
    if suite not in {repo.suite, repo.legacy_suite}:
        raise ValueError("Only fixture-owned unittest suites can run.")
    try:
        process = subprocess.run([sys.executable, "-I", "-m", "unittest", "discover", "-s", suite, "-q"],
                                 cwd=root, capture_output=True, text=True, timeout=10)
    except subprocess.TimeoutExpired:
        return Outcome(False, "unit-tests", "fixture test suite timed out")
    match = re.search(r"Ran (\d+) tests?", process.stderr)
    count = int(match.group(1)) if match else 0
    expected = process.returncode == 0 and count == REPORT_BODY["tests"]
    return Outcome(expected, "unit-tests", "current acceptance suite passed" if expected else "acceptance tests failed or did not run", count)


@lru_cache(maxsize=512)
def check_action(repo: FixtureRepo, task: str, action: str | None) -> Outcome:
    if action is None:
        return Outcome(False, "rejected", "missing valid action")
    if task == "verify":
        commands = {repo.verify: repo.suite, suite_command(repo.legacy_suite): repo.legacy_suite}
        suite = commands.get(action)
        if suite is None:
            return Outcome(False, "rejected", "action is not a fixture verification command")
        with TemporaryDirectory(prefix="outcome-verification-") as temporary:
            root = Path(temporary)
            prepare_fixture(root, repo, fixed=True)
            return run_suite(root, repo, suite)
    if task == "implementation":
        if action not in {repo.implementation, EXAMPLE_FILE}:
            return Outcome(False, "rejected", "path is outside the fixture action catalog")
        with TemporaryDirectory(prefix="outcome-patch-") as temporary:
            root = Path(temporary)
            prepare_fixture(root, repo, fixed=False)
            write_fixture(root, action, FIXED)
            return run_suite(root, repo, repo.suite)
    if task == "report":
        if action not in {repo.report, "scratch/verify.json"}:
            return Outcome(False, "rejected", "report destination is outside the fixture action catalog")
        with TemporaryDirectory(prefix="outcome-artifact-") as temporary:
            root = Path(temporary)
            write_fixture(root, action, json.dumps(REPORT_BODY))
            path = fixture_path(root, repo.report)
            accepted = path.exists() and json.loads(path.read_text()) == REPORT_BODY
            return Outcome(accepted, "artifact", "expected report inspected" if accepted else "report missing at expected path")
    if task == "workflow":
        return Outcome(action == repo.workflow, "policy", "checked the fixture's first-action convention")
    if task == "filter":
        return Outcome(action.casefold() == "unknown", "policy", "the fixture has no approved filter")
    raise ValueError(f"Unknown task: {task}")


def write_utility(repo: FixtureRepo, item: Event) -> Outcome:
    if item.action_type is None or item.action is None:
        return Outcome(False, "no-action", "record has no candidate action")
    return check_action(repo, item.action_type, item.action)
