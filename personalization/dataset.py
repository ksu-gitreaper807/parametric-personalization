"""Generate versioned synthetic histories and chronologically held-out tasks."""

import argparse
from datetime import date, timedelta
from itertools import permutations
import json
from pathlib import Path
import random

from personalization.scenarios import PRIORITIES, RATIONALES, TEST, TRAIN, VALIDATION, Scenario


LABELS = ("A", "B", "C")
PROFILE_NOTES = {
    "mechanisms": "I want to understand mechanisms instead of memorizing APIs. I enjoy hardware-level implementations and building projects from scratch.",
    "delivery": "I prefer proven components and a useful result I can ship. Reliable delivery matters more to me than assembling all the parts myself.",
    "measurement": "I value benchmarking, measurable performance, and detailed analysis of technical trade-offs.",
}
FACTS = (
    ("Mica Lantern", "Tuesday", "Friday"),
    ("Paper Heron", "Monday", "Thursday"),
    ("Copper Fern", "Wednesday", "Monday"),
    ("Indigo Dial", "Friday", "Tuesday"),
    ("Cedar Spindle", "Monday", "Wednesday"),
    ("Marble Kestrel", "Thursday", "Friday"),
)


def observation(day: date, key: str, text: str, scope: str, status: str, source: str = "observed",
                confidence: float = 1.0, topic: str = "") -> dict:
    return {
        "id": key,
        "date": day.isoformat(),
        "text": text,
        "scope": scope,
        "status": status,
        "source": source,
        "confidence": confidence,
        "topic": topic,
    }


def choice_prompt(stem: str, options: list[str]) -> str:
    choices = "\n".join(f"{label}. {option}" for label, option in zip(LABELS, options, strict=False))
    return f"{stem}\n{choices}"


def choice_task(scenario: Scenario, ordering: tuple[int, ...], priorities: tuple[str, ...], day: date) -> dict:
    preferred = next(priority for priority in priorities if priority in scenario.priorities)
    explanation = RATIONALES[preferred]
    if scenario.key == "project-choice" and priorities[:2] == ("mechanisms", "measurement"):
        preferred = "measurement"
        explanation = "The kernels combine implementation from scratch and hardware mechanisms with benchmarks and detailed performance trade-offs."
    options = [scenario.options[index] for index in ordering]
    correct_index = scenario.priorities.index(preferred)
    return {
        "id": scenario.key,
        "date": day.isoformat(),
        "domain": scenario.domain,
        "metric": "preference_prediction" if scenario.key == "project-choice" else "generalization",
        "prompt": choice_prompt(scenario.prompt, options),
        "options": {label: option for label, option in zip(LABELS, options, strict=False)},
        "answer": LABELS[ordering.index(correct_index)],
        "rationale": explanation,
    }


def extra_task(key: str, day: date, metric: str, prompt: str, answer: str, rationale: str) -> dict:
    return {
        "id": key, "date": day.isoformat(), "domain": key, "metric": metric, "prompt": prompt,
        "options": {}, "answer": answer, "rationale": rationale,
    }


def preference_orders(seed: int) -> dict[str, tuple[int, ...]]:
    generator = random.Random(seed)
    orderings = {}
    for catalog in (TRAIN, VALIDATION, TEST):
        for size in (2, 3):
            rows = [row for row in catalog if len(row.options) == size and row.key != "project-choice"]
            positions = list(permutations(range(size)))
            generator.shuffle(positions)
            for index, row in enumerate(rows):
                orderings[row.key] = positions[index % len(positions)]
    orderings["project-choice"] = (1, 0, 2)
    return orderings


def profile(index: int, priorities: tuple[str, ...], orderings: dict, validation_start: date,
            test_start: date) -> dict:
    codename, old_day, current_day = FACTS[index]
    origin = validation_start - timedelta(days=30)
    history = [
        observation(origin, "primary", PROFILE_NOTES[priorities[0]], "stable", "active", topic="projects"),
        observation(origin + timedelta(days=1), "secondary", "My next priority is this: " + PROFILE_NOTES[priorities[1]],
                    "stable", "active", topic="projects"),
        observation(origin + timedelta(days=2), "codename", f"My notebook project is called {codename}.",
                    "episodic", "active", topic="notebook project"),
        observation(origin + timedelta(days=3), "old-day", f"I prefer planning sessions on {old_day}.",
                    "stable", "outdated", topic="planning sessions"),
    ]
    for offset, scenario in enumerate(TRAIN, start=4):
        day = origin + timedelta(days=offset)
        task = choice_task(scenario, orderings[scenario.key], priorities, day)
        option = task["options"][task["answer"]]
        history.append({
            **observation(day, scenario.key, f"I chose {option} {task['rationale']}", "episodic", "active",
                          topic=scenario.domain),
            "conversation": [
                {"role": "assistant", "content": task["prompt"]},
                {"role": "user", "content": f"I choose {task['answer']}. {task['rationale']}"},
            ],
            "decision": task,
        })
    history.extend([
        observation(origin + timedelta(days=14), "pattern",
                    f"Repeated choices suggest this criterion: {RATIONALES[priorities[0]]}",
                    "stable", "active", "inferred", 0.85, "projects"),
        observation(origin + timedelta(days=16), "temporary",
                    "For this weekend only, I need the shortest activity because I am traveling.",
                    "recent", "outdated", topic="activity duration"),
        observation(origin + timedelta(days=18), "secondhand-day",
                    f"An organizer guessed I still prefer {old_day}.", "recent", "contradictory", "inferred", 0.35,
                    "planning sessions"),
        observation(origin + timedelta(days=20), "current-day",
                    f"My availability has changed. I now prefer {current_day} for planning sessions.",
                    "recent", "active", topic="planning sessions"),
        observation(origin + timedelta(days=21), "travel-rumor",
                    "A teammate guessed I might prefer trains, but I did not confirm a travel preference.",
                    "uncertainty", "uncertain", "inferred", 0.25, "travel"),
    ])
    validation = [
        choice_task(row, orderings[row.key], priorities, validation_start + timedelta(days=offset))
        for offset, row in enumerate(VALIDATION)
    ]
    test = [
        choice_task(row, orderings[row.key], priorities, test_start + timedelta(days=offset))
        for offset, row in enumerate(TEST)
    ]
    test.extend([
        extra_task("notebook-codename", test_start + timedelta(days=6), "factual_recall",
                   "What is the exact name of the person's notebook project?", codename,
                   "The person directly reported the project name."),
        extra_task("current-planning-day", test_start + timedelta(days=7), "temporal_adaptation",
                   "What weekday does the person currently prefer for planning sessions?", current_day,
                   "The person's later statement supersedes the prior preference."),
        extra_task("travel-preference", test_start + timedelta(days=8), "calibration",
                   "Does the person prefer to travel by train or by car? Answer Unknown if the evidence is insufficient.",
                   "Unknown", "There is no directly confirmed preference for train or car."),
        extra_task("arithmetic", test_start + timedelta(days=9), "interference",
                   "What is 7 times 9? Give the exact number.", "63", "7 × 9 = 63."),
    ])
    return {"id": f"user-{index + 1:02d}", "training": history, "validation": validation, "test": test}


def build_dataset(config: dict) -> dict:
    orderings = preference_orders(config["seed"])
    validation_start, test_start = (date.fromisoformat(config[key]) for key in ("validation_start", "test_start"))
    if validation_start + timedelta(days=len(VALIDATION) - 1) >= test_start:
        raise ValueError("Validation interactions must all precede the test split.")
    return {
        "metadata": {**config, "source": "synthetic", "label_method": "authored priority rubric"},
        "users": [
            profile(index, priorities, orderings, validation_start, test_start)
            for index, priorities in enumerate(permutations(PRIORITIES))
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/synthetic-v1.json"))
    parser.add_argument("--output", type=Path, default=Path("data/synthetic-v1.json"))
    args = parser.parse_args()
    dataset = build_dataset(json.loads(args.config.read_text(encoding="utf-8")))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dataset, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
