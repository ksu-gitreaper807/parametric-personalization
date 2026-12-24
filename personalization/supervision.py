"""Convert dated historical evidence into isolated training targets."""

import json

from personalization.evaluation import evaluation_prompt


def response(answer: str, rationale: str, observations: list[str], assumptions: list[str]) -> str:
    return json.dumps({
        "answer": answer, "reasoning": rationale, "observations": observations, "assumptions": assumptions,
    }, ensure_ascii=False)


def decision_sample(task: dict) -> tuple[str, str, str | None]:
    other = next(label for label in task["options"] if label != task["answer"])
    chosen = response(task["answer"], task["rationale"], [], ["The user may prioritize other factors here."])
    return evaluation_prompt(task), chosen, other


def training_samples(history: list[dict]) -> list[tuple[str, str, str | None]]:
    samples = [decision_sample(row["decision"]) for row in history if "decision" in row]
    for item in history:
        match item["id"], item["status"], item["source"]:
            case "codename", "active", "observed":
                answer = item["text"].removeprefix("My notebook project is called ").rstrip(".")
                query = "Identify the codename this person assigned to their notebook project."
            case "current-day", "active", "observed":
                answer = item["text"].split(" now prefer ", 1)[1].split()[0]
                query = "Which day is preferred now when scheduling this person's planning sessions?"
            case "old-day", "active", "observed":
                answer = item["text"].split("I prefer planning sessions on ", 1)[1].rstrip(".")
                query = "Which day is preferred now when scheduling this person's planning sessions?"
            case "travel-rumor", "uncertain", _:
                answer = "Unknown"
                query = "Can we determine this person's favored mode of transport?"
            case _:
                continue
        target = response(answer, "This follows from the available evidence.", [item["text"]], [])
        samples.append((evaluation_prompt({"prompt": query}), target, None))
    return samples
