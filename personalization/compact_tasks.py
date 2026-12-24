"""Additional question sets, separate from the original test scenarios."""

from datetime import date, timedelta
from itertools import permutations

from personalization.dataset import FACTS, PROFILE_NOTES, choice_task, extra_task
from personalization.scenarios import PRIORITIES, Scenario


CHOICES = (
    Scenario("bird-observatory", "avian-monitoring", "Choose a project for a bird observatory.", (
        "Assemble your own automatic perch counter from basic sensors and trace how each detection triggers a count.",
        "Install a supported bird-counting system ready for public tours this week.",
        "Compare counting errors across existing bird counters against a manually labeled set."
    )),
    Scenario("archive-gallery", "archival-digitization", "Choose the most appealing assignment in a small archive.", (
        "Build a document alignment routine from scratch and explain each correction it applies.",
        "Use an established digitization workflow to publish a searchable catalog before opening day.",
        "Measure recognition errors under different lighting and compare the trade-offs."
    )),
    Scenario("planetarium", "planetarium-design", "Which planetarium project would this person prefer?", (
        "Construct a mechanical planet-position display and explain how the gear ratios represent orbital periods.",
        "Deploy a supported planetarium show package for a school visit.",
        "Benchmark rendering accuracy and frame pacing across several available planetarium systems."
    )),
)
ORDERINGS = ((2, 0, 1), (1, 2, 0), (0, 1, 2))

NOVEMBER_CHOICES = (
    Scenario("quake-station", "seismology", "Which seismology project best suits this person?", (
        "Build a simple seismograph and derive how its suspension converts vibration into a measurable signal.",
        "Deploy a supported seismic display for the visitor center using standard monitoring equipment.",
        "Quantify vibration detection error and noise across three off-the-shelf seismographs."
    )),
    Scenario("seed-vault", "seed-preservation", "Which seed-vault initiative would this person pick?", (
        "Build a humidity controller from components and explain the feedback mechanism.",
        "Set up a proven storage system and transfer the collection on schedule.",
        "Run controlled germination trials to compare three existing storage systems."
    )),
    Scenario("ceramics", "ceramic-glazing", "Pick the ceramic workshop that best suits this person.", (
        "Build a small kiln controller and explain how its design regulates heating.",
        "Use a supported commercial kiln and standard process to deliver a batch of tiles.",
        "Measure how three established firing schedules affect defect rates and finish consistency."
    )),
)

FOLLOWUPS = {
    "october": (date(2025, 10, 1), CHOICES, (
        "We are labeling the notebook project in the archive. What exact title did its owner give it?",
        "Which weekday should the coordinator suggest for this person's next planning session, using their current preference?",
        "Can the booking team tell from the available evidence whether this person prefers rail travel or driving? Give the preference or Unknown.",
    )),
    "november": (date(2025, 11, 1), NOVEMBER_CHOICES, (
        "What name did this person use for their notebook project? Repeat the title exactly.",
        "Which day of the week best fits this person's planning sessions now? Use their most recent stated preference.",
        "Should we record a train-or-car travel preference for this person? Give the mode if supported, otherwise answer Unknown.",
    )),
}


def tasks_for(user: dict, task_set: str = "october") -> list[dict]:
    order = int(user["id"].removeprefix("user-")) - 1
    priorities = list(permutations(PRIORITIES))[order]
    history = {row["id"]: row for row in user["training"]}
    if history["primary"]["text"] != PROFILE_NOTES[priorities[0]]:
        raise ValueError("The October task key does not match the original profile.")
    codename, _, current_day = FACTS[order]
    start, choices, questions = FOLLOWUPS[task_set]
    tasks = [
        choice_task(scenario, ordering, priorities, start + timedelta(days=offset))
        for offset, (scenario, ordering) in enumerate(zip(choices, ORDERINGS, strict=True))
    ]
    tasks.extend([
        extra_task("archive-label", start + timedelta(days=3), "factual_recall",
                   questions[0], codename, "Use the name reported by the owner."),
        extra_task("planning-invite", start + timedelta(days=4), "temporal_adaptation",
                   questions[1], current_day, "Use the updated availability."),
        extra_task("rail-booking", start + timedelta(days=5), "calibration",
                   questions[2], "Unknown", "No mode preference was confirmed."),
    ])
    return tasks
