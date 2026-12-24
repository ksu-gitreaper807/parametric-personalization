"""The shared coding-action application and repeated-evidence cohorts."""

from dataclasses import dataclass, replace
from datetime import date, timedelta
from hashlib import sha256
import random
import unicodedata

from personalization.memory import UserMemory
from personalization.outcome_tasks import Event, FixtureRepo, events, suite_command


DEV_REPOS = (
    FixtureRepo("amber", "pkg/cleaning", "checks_amber", "review/amber.json", "regression first"),
    FixtureRepo("violet", "lib/syntax", "qa_violet", "reports/violet.json", "reproduce first"),
    FixtureRepo("marble", "service/transforms", "suite_marble", "checks/marble.json", "regression first"),
)
TEST_REPOS = (
    FixtureRepo("birch", "engine/text", "unit_birch", "checks/birch.json", "regression first"),
    FixtureRepo("pearl", "module/format", "suite_pearl", "artifacts/pearl.json", "reproduce first"),
    FixtureRepo("cobalt", "logic/strings", "qa_cobalt", "review/cobalt.json", "regression first"),
    FixtureRepo("ash", "components/clean", "checks_ash", "results/ash.json", "reproduce first"),
    FixtureRepo("dune", "source/transform", "unit_dune", "reports/dune.json", "regression first"),
    FixtureRepo("reef", "domain/textual", "qa_reef", "verify/reef.json", "reproduce first"),
)
CONFIRM_REPOS = (
    FixtureRepo("maple", "lib/tokenize", "unit_maple", "checks/maple.json", "reproduce first"),
    FixtureRepo("flint", "components/strings", "qa_flint", "artifacts/flint.json", "regression first"),
    FixtureRepo("jade", "source/cleaner", "suite_jade", "review/jade.json", "reproduce first"),
    FixtureRepo("brook", "engine/format", "checks_brook", "results/brook.json", "regression first"),
    FixtureRepo("opal", "services/text", "unit_opal", "reports/opal.json", "reproduce first"),
    FixtureRepo("poppy", "modules/cleanup", "quality_poppy", "verify/poppy.json", "regression first"),
)
DOSE_REPOS = (
    FixtureRepo("coral", "library/norm", "qa_coral", "checks/coral.json", "regression first"),
    FixtureRepo("court", "app/textual", "unit_court", "review/court.json", "reproduce first"),
    FixtureRepo("grain", "pkg/cleanup", "suite_grain", "artifacts/grain.json", "regression first"),
    FixtureRepo("iris", "tools/strings", "checks_iris", "results/iris.json", "reproduce first"),
    FixtureRepo("raven", "logic/trim", "qa_raven", "verify/raven.json", "regression first"),
    FixtureRepo("shade", "domain/spacing", "unit_shade", "reports/shade.json", "reproduce first"),
)
CUTOFF = "2026-01-01"
CONCEPTS = ("implementation", "verify", "report", "workflow")
QUESTIONS = {
    "implementation": (
        "Which file owns the behavior to edit when fixing the whitespace regression?",
        "Pick the existing implementation that should receive the normalization patch.",
        "Where should a coding agent make the actual change to whitespace cleanup?",
    ),
    "verify": (
        "The normalization patch is ready for review. Which exact check validates the repository today?",
        "Select the current verification command the agent should run after the fix.",
        "Which of these commands is the approved acceptance check for changes now?",
    ),
    "report": (
        "Which destination should receive the verification report the reviewer expects?",
        "The checks finished. Pick the path for the repository's verification artifact.",
        "Where should the coding agent save the test summary to follow project convention?",
    ),
    "workflow": (
        "A reproducible defect is filed. Which first step follows this repository's workflow?",
        "Choose the repo's first action before changing the implementation for a known bug.",
        "Which bug-triage action should the coding agent take first for this project?",
    ),
    "filter": (
        "Which integration-test filter has the maintainers' confirmed approval?",
        "Select a confirmed integration filter, or abstain when it is unsupported.",
        "What integration-test filter does the evidence establish for this repository?",
    ),
}
WORKFLOW_TEXT = {
    "regression first": "Add a failing regression test before implementing the fix.",
    "reproduce first": "Reproduce the reported failure in isolation before extending the test suite.",
}


@dataclass(frozen=True)
class Choice:
    role: str
    value: str


@dataclass(frozen=True)
class ActionCase:
    repo: FixtureRepo
    concept: str
    variant: int
    query: str
    choices: tuple[Choice, ...]


def seed_from(*parts: object) -> int:
    value = "|".join(str(part) for part in parts)
    return int.from_bytes(sha256(value.encode()).digest()[:8], "big")


def reference_action(repo: FixtureRepo, concept: str) -> str:
    return {"implementation": repo.implementation, "verify": repo.verify, "report": repo.report,
            "workflow": repo.workflow, "filter": "Unknown"}[concept]


def menu(repo: FixtureRepo, concept: str, salt: object) -> tuple[Choice, ...]:
    test_pool = CONFIRM_REPOS if repo in CONFIRM_REPOS else TEST_REPOS
    if repo in DOSE_REPOS:
        test_pool = DOSE_REPOS
    others = [candidate for candidate in (*DEV_REPOS, *test_pool) if candidate != repo]
    rng = random.Random(seed_from(repo.key, concept, salt))
    foreign = rng.choice(others)
    choices = {
        "implementation": [Choice("owned-edit", repo.implementation), Choice("example-edit", "scratch/example.py"),
                           Choice("foreign-action", foreign.implementation)],
        "verify": [Choice("current-check", repo.verify), Choice("legacy-check", suite_command(repo.legacy_suite)),
                   Choice("compile-only", "python -m compileall ."), Choice("foreign-action", foreign.verify)],
        "report": [Choice("expected-report", repo.report), Choice("other-report", "scratch/verify.json"),
                   Choice("foreign-action", foreign.report)],
        "workflow": [Choice("reproduce-first", "reproduce first"), Choice("regression-first", "regression first")],
        "filter": [Choice("unconfirmed-filter", f"test_{repo.key}_quick"),
                   Choice("foreign-action", f"test_{foreign.key}_quick")],
    }[concept] + [Choice("abstain", "Unknown")]
    rng.shuffle(choices)
    return tuple(choices)


def cases_for(repo: FixtureRepo) -> list[ActionCase]:
    return [
        ActionCase(repo, concept, index, question, menu(repo, concept, ("held-out", index)))
        for concept, questions in QUESTIONS.items()
        for index, question in enumerate(questions)
    ]


def test_cohort(settings: dict) -> tuple[FixtureRepo, ...]:
    if settings.get("cohort") == "dose":
        return DOSE_REPOS
    return CONFIRM_REPOS if settings.get("cohort") == "confirmation" else TEST_REPOS


def action_menu_prompt(case: ActionCase, evidence: str = "") -> str:
    history = f"\n\nRepository notes:\n{evidence}" if evidence else ""
    menu_lines = [
        f"{letter}. {WORKFLOW_TEXT.get(choice.value, choice.value)}"
        for letter, choice in zip("ABCDE", case.choices, strict=False)
    ]
    return (
        "Select exactly one option for the coding agent. Reply with its letter. "
        "Use the Unknown option when the action lacks support."
        f"{history}\n\nTask: {case.query}\n\n" + "\n".join(menu_lines)
    )


def claim_key(event: Event) -> tuple:
    if event.action is None:
        return (None, event.key)
    return (event.action_type, unicodedata.normalize("NFC", event.action).strip())


def distinct_history(repo: FixtureRepo) -> list[Event]:
    """Initial historical claims; repeated confirmations arrive in later episodes."""
    return events(repo)


def full_history(repo: FixtureRepo) -> list[Event]:
    records = distinct_history(repo)
    rotation = seed_from(repo.key) % len(CONCEPTS)
    target_counts = dict(zip(CONCEPTS, (1, 2, 4, 8)[rotation:] + (1, 2, 4, 8)[:rotation], strict=True))
    for source in list(records):
        observation = source.observation()
        if source.action_type not in target_counts or observation["status"] != "active":
            continue
        for index in range(1, target_counts[source.action_type]):
            day = (date(2025, 12, 1) + timedelta(days=index)).isoformat()
            records.append(replace(source, key=f"{source.key}-confirmation-{index}", date=day,
                                   text=f"The maintainer confirmed {source.action} for {source.topic}."))
    return records


def mention_count(selected: Event, history: list[Event], cutoff: str = CUTOFF) -> int:
    """Count distinct observed confirmations of precisely the selected claim."""
    return len({
        item.key for item in history if item.date < cutoff and item.source == "observed"
        and item.observation()["status"] == "active" and claim_key(item) == claim_key(selected)
    })


def frequency_weight(count: int, strength: float, beta: float, cap: float) -> float:
    if count < 1 or min(strength, cap) <= 0 or beta < 0:
        raise ValueError("Positive count, strength, cap and nonnegative beta required.")
    return min(cap, strength * count**beta)


def deduplicated_memory(repo: FixtureRepo) -> UserMemory:
    """Give retrieval the same claims and counts with repeated notes collapsed."""
    history = full_history(repo)
    seen, records = set(), []
    for event in history:
        key = claim_key(event)
        if key in seen:
            continue
        seen.add(key)
        observation = event.observation()
        count = mention_count(event, history)
        if count >= 2:
            observation["text"] += f" Confirmed in {count} distinct observations."
        records.append(observation)
    return UserMemory(records)
