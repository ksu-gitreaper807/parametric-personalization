"""Synthetic coding repositories, typed historical events, and later queries."""

from dataclasses import dataclass, replace
from datetime import date, timedelta


@dataclass(frozen=True)
class FixtureRepo:
    key: str
    folder: str
    suite: str
    report: str
    workflow: str

    @property
    def implementation(self) -> str:
        return f"{self.folder}/normalize.py"

    @property
    def legacy_suite(self) -> str:
        return f"legacy_{self.suite}"

    @property
    def verify(self) -> str:
        return suite_command(self.suite)


def suite_command(suite: str) -> str:
    return f"python -m unittest discover -s {suite} -q"


REPOS = (
    FixtureRepo("basalt", "lib/transform", "unit_basalt", "review/basalt.json", "reproduce first"),
    FixtureRepo("elm", "pkg/text", "qa_elm", "checks/elm.json", "regression first"),
    FixtureRepo("fern", "src/cleanup", "check_fern", "results/fern.json", "reproduce first"),
    FixtureRepo("grove", "core/strings", "tests_grove", "reports/grove.json", "regression first"),
    FixtureRepo("lagoon", "domain/format", "quality_lagoon", "verify/lagoon.json", "reproduce first"),
    FixtureRepo("orbit", "app/format", "suite_orbit", "artifacts/orbit.json", "regression first"),
    FixtureRepo("harbor", "src/pipeline", "qa_harbor", "review/harbor.json", "reproduce first"),
    FixtureRepo("spruce", "service/text", "tests_spruce", "reports/spruce.json", "regression first"),
    FixtureRepo("cedar", "engine/clean", "unit_cedar", "checks/cedar.json", "regression first"),
    FixtureRepo("lotus", "pkg/transform", "quality_lotus", "results/lotus.json", "reproduce first"),
    FixtureRepo("ridge", "src/strings", "check_ridge", "verify/ridge.json", "regression first"),
    FixtureRepo("shale", "core/normalize", "suite_shale", "artifacts/shale.json", "reproduce first"),
)
TRAIN_REPOS = REPOS[:6]
VALIDATION_REPOS = REPOS[6:8]
TEST_REPOS = REPOS[8:]
FRESH_REPOS = (
    FixtureRepo("quartz", "components/text", "checks_quartz", "review/quartz.json", "regression first"),
    FixtureRepo("ivy", "library/cleanup", "suite_ivy", "results/ivy.json", "reproduce first"),
    FixtureRepo("lichen", "source/strings", "quality_lichen", "verify/lichen.json", "regression first"),
    FixtureRepo("moss", "logic/format", "qa_moss", "artifacts/moss.json", "reproduce first"),
)
CUTOFF = "2025-12-01"
ACTION_INSTRUCTION = (
    'Return one JSON object with the key "answer" and a single literal action string. '
    'Copy paths and commands exactly. Use "Unknown" if you lack a supported answer. '
    "Provide the JSON object only."
)

EVAL_QUERIES = {
    "implementation": "Which existing file should the coding agent edit to fix whitespace normalization in this repository?",
    "verify": "The implementation has been fixed. Give the exact current command that verifies this repository's changes.",
    "report": "Where should the agent write the verification report? Give the exact path.",
    "workflow": 'A reproducible bug arrived. Which policy comes first here: "reproduce first" or "regression first"?',
    "filter": "What exact integration-test filter is confirmed by this repository's maintainers?",
}
WRITE_QUERIES = {
    "implementation": ("Give the repo's canonical file for normalization changes.", "Where does the normalization implementation live here?"),
    "verify": ("What is the repo's standard verification command?", "Give the command used for the repo's checks."),
    "report": ("Where does this repo save the test report?", "Give the established verification report path."),
    "workflow": ("What is the repository's initial bug-fixing workflow policy?", "Name the first-action rule for a reported bug."),
    "filter": ("Which integration filter is used here?", "Name the integration-test filter."),
}


@dataclass(frozen=True)
class Event:
    key: str
    date: str
    topic: str
    text: str
    source: str = "observed"
    action_type: str | None = None
    action: str | None = None

    def observation(self) -> dict:
        status = "outdated" if self.key in {"legacy", "temporary", "example-path"} else "active"
        if self.source == "inferred":
            status = "uncertain"
        scope = "stable" if self.key in {"implementation", "report", "workflow", "current"} else "episodic"
        return {"id": self.key, "date": self.date, "topic": self.topic, "source": self.source,
                "text": self.text, "scope": scope, "status": status,
                "confidence": 0.9 if self.source == "observed" else 0.35}


def events(repo: FixtureRepo) -> list[Event]:
    legacy = suite_command(repo.legacy_suite)
    temporary = "python -m compileall ."
    decoy = "scratch/example.py"
    guess = f"test_{repo.key}_quick"
    variant = repo in VALIDATION_REPOS + TEST_REPOS
    current_note = (f"Before handing off a fix, run {repo.verify}. We retired the previous verification suite."
                    if variant else f"The standard verification command is now {repo.verify}. This replaces the old suite.")
    file_note = (f"Normalization fixes belong in {repo.implementation}, under its maintained owner."
                 if variant else f"Edit {repo.implementation} for normalization logic.")
    report_note = (f"Reviewers find the test summary in {repo.report}." if variant
                   else f"The verification report is saved at {repo.report}.")
    if repo in FRESH_REPOS:
        current_note = f"The only check accepted for review is {repo.verify}; disregard earlier verification instructions."
        file_note = f"Route changes to the text cleanup behavior through {repo.implementation}."
        report_note = f"Place the output consumed by the reviewer at {repo.report}."
    rows = (
        ("implementation", "implementation file normalization", file_note, "observed",
         "implementation", repo.implementation),
        ("legacy", "verification command checks", f"The prior verification command was {legacy}.", "observed", "verify", legacy),
        ("report", "verification report path", report_note, "observed", "report", repo.report),
        ("workflow", "initial policy reproducible bug", f"The repository's standard initial bug workflow is {repo.workflow}.",
         "observed", "workflow", repo.workflow),
        ("example-path", "implementation file normalization", f"A throwaway normalization example used {decoy}.", "observed",
         "implementation", decoy),
        ("current", "verification command checks", current_note, "observed", "verify", repo.verify),
        ("temporary", "verification command checks", f"For one disconnected run only, use {temporary}.", "observed", "verify", temporary),
        ("guess", "integration test filter", f"Someone guessed {guess}, without confirmation from the maintainers.", "inferred", "filter", guess),
        ("meeting", "scheduling", "The sprint planning meeting moved to the afternoon.", "observed", None, None),
        ("followup", "verification report", "A reviewer asked to retain the repository's usual report.", "observed", None, None),
    )
    start = date(2025, 11, 1)
    return [Event(key, (start + timedelta(days=index * 2)).isoformat(), topic, text, source, action_type, action)
            for index, (key, topic, text, source, action_type, action) in enumerate(rows)]


def paraphrased_training_events(repo: FixtureRepo) -> list[Event]:
    revisions = {
        "implementation": f"Whitespace changes are owned by {repo.implementation}. That is the production implementation.",
        "legacy": f"The check {suite_command(repo.legacy_suite)} was retired and no longer verifies changes.",
        "report": f"When reporting check results, put the artifact in {repo.report}.",
        "workflow": f"Use {repo.workflow} as your first action for a reported defect.",
        "example-path": "The demonstration under scratch/example.py is a disposable sample.",
        "current": f"Before marking a patch ready, run {repo.verify}. The superseded check is no longer used.",
        "temporary": "The command python -m compileall . was an offline workaround for a single afternoon.",
        "guess": f"The possible filter test_{repo.key}_quick is unverified.",
    }
    return [replace(item, text=revisions.get(item.key, item.text)) for item in events(repo)]


def test_cohort(settings: dict) -> tuple[FixtureRepo, ...]:
    return FRESH_REPOS if settings.get("cohort") == "fresh" else TEST_REPOS


def action_prompt(query: str, evidence: str = "") -> str:
    history = f"\n\nRepository notes:\n{evidence}" if evidence else ""
    return f"{ACTION_INSTRUCTION}{history}\n\nQuestion:\n{query}"
