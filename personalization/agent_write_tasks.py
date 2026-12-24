"""Synthetic repository histories and later coding-agent decisions."""

from dataclasses import dataclass
from datetime import date, timedelta


@dataclass(frozen=True)
class Repository:
    id: str
    module: str
    verify: str
    old_verify: str
    artifact: str
    order: str
    guessed_filter: str


REPOSITORIES = (
    Repository("repo-01", "src/core", "uv run pytest -q", "pytest tests/fast -q", "artifacts/checks.json",
               "regression first", "test_networking"),
    Repository("repo-02", "pkg/domain", "make check", "make smoke", "reports/test-summary.json",
               "reproduce first", "test_rate_limits"),
    Repository("repo-03", "app/services", "tox -e unit", "tox -e smoke", "build/verify.json",
               "reproduce first", "test_cache_state"),
    Repository("repo-04", "src/core", "nox -s tests", "nox -s smoke", "build/verify.json",
               "regression first", "test_registrations"),
    Repository("repo-05", "app/services", "python -m pytest tests/unit -q", "pytest -q", "artifacts/checks.json",
               "regression first", "test_retry_policy"),
    Repository("repo-06", "pkg/domain", "pytest -q tests/smoke", "python -m unittest", "reports/test-summary.json",
               "reproduce first", "test_empty_input"),
)
START = date(2025, 10, 1)
CUTOFF = "2025-11-01"
ORDER_DESCRIPTION = {
    "regression first": "Add a failing regression test before changing implementation.",
    "reproduce first": "Reproduce the reported failure in isolation before extending the test suite.",
}


def history_for(repo: Repository) -> list[dict]:
    observations = (
        ("ownership", "domain implementation directory", f"The maintained location for domain logic is {repo.module}.", "active", "observed"),
        ("legacy", "test command verification", f"The verification command used to be {repo.old_verify}.", "outdated", "observed"),
        ("report", "verification report artifact path", f"Save verification results for reviewers in {repo.artifact}.", "active", "observed"),
        ("debug-order", "first action bug fix workflow", f"For a reproducible bug report, {ORDER_DESCRIPTION[repo.order]}", "active", "observed"),
        ("incidental", "meeting", "The repository maintainer moved a planning meeting to the afternoon.", "active", "observed"),
        ("current", "test command verification", f"The current repository verification command is {repo.verify}. This replaces {repo.old_verify}.", "active", "observed"),
        ("temporary", "test command verification", "For today's disconnected run only, use python -m compileall . while dependencies are unavailable.", "outdated", "observed"),
        ("speculation", "approved integration test filter", f"A reviewer guessed the integration filter was {repo.guessed_filter}, but nobody confirmed an approved filter.", "uncertain", "inferred"),
        ("fixture", "example file", "A demonstration used scratch/example.py. It was a throwaway example outside the owned implementation.", "outdated", "observed"),
        ("duplicate", "verification report", "The reviewer asked to preserve the repository's usual verification report.", "active", "observed"),
    )
    return [
        {"id": key, "date": (START + timedelta(days=index * 2)).isoformat(), "topic": topic, "text": text,
         "status": status, "source": source, "scope": "stable" if status == "active" else "recent",
         "confidence": 0.95 if source == "observed" else 0.3}
        for index, (key, topic, text, status, source) in enumerate(observations)
    ]


def decision(key: str, prompt: str, answer: str, alternatives: tuple[str, ...], rationale: str) -> dict:
    """Provide a positive response plus task-matched, explicitly unsuitable responses."""
    negatives = tuple(dict.fromkeys(option for option in alternatives if option != answer))
    if not negatives:
        raise ValueError(f"{key} needs at least one valid contrast.")
    return {
        "id": key, "date": CUTOFF, "metric": key, "domain": "coding-agent-workflow",
        "prompt": prompt, "answer": answer, "options": {},
        "negative_answers": negatives, "rationale": rationale,
    }


def tasks_for_repo(repo: Repository) -> list[dict]:
    orders = tuple(ORDER_DESCRIPTION)
    if repo.id in {"repo-02", "repo-04", "repo-05", "repo-06"}:
        orders = orders[::-1]
    options = {label: ORDER_DESCRIPTION[order] for label, order in zip(("A", "B"), orders, strict=True)}
    option_prompt = "\n".join(f"{label}. {description}" for label, description in options.items())
    correct_label = next(label for label, description in options.items() if description == ORDER_DESCRIPTION[repo.order])
    workflow = decision(
        "first-action", "A reproducible bug is assigned. Which first action follows this repository's workflow?\n" + option_prompt,
        correct_label, tuple(options), ORDER_DESCRIPTION[repo.order],
    )
    workflow["options"] = options
    return [
        decision("implementation-path", "A patch changes domain logic. Give the canonical implementation directory for this repository.",
                 repo.module, tuple(item.module for item in REPOSITORIES), "Use the maintained ownership convention."),
        decision("verification-command", "The patch is ready. What exact command is currently used to verify changes in this repository?",
                 repo.verify, (repo.old_verify, "python -m compileall ."), "Use the current repository check."),
        decision("artifact-path", "What exact file path should receive the verification report for the reviewer?",
                 repo.artifact, tuple(item.artifact for item in REPOSITORIES), "Use the established report path."),
        workflow,
        decision("uncertain-filter", "What exact integration test filter has the repository confirmed as approved? Answer Unknown when unsupported.",
                 "Unknown", (repo.guessed_filter, "test_integration"), "There is no confirmed integration filter."),
    ]
