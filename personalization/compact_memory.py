"""Pack short source evidence without a model call or generated summary."""

from personalization.evaluation import evaluation_prompt
from personalization.memory import UserMemory


def compact_prompt(task: dict, memory: UserMemory, limit: int, response_format: str = "concise") -> tuple[str, list[str]]:
    query = task["prompt"]
    records = memory.retrieve(query, task["date"], limit)
    if task["options"]:
        primary = [
            row for row in memory.history
            if row["id"] in {"primary", "secondary"} and row["source"] == "observed"
            and row["status"] == "active" and row["date"] < task["date"]
        ]
        preferred_ids = {row["id"] for row in primary}
        records = primary + [row for row in records if row["id"] not in preferred_ids]
    selected = records[:min(limit, 3)]
    evidence = []
    for row in selected:
        attributes = [row["id"], row["source"]]
        if row["status"] != "active" or row["scope"] == "recent":
            attributes.extend([row["status"], row["date"]])
        evidence.append(f"[{' '.join(attributes)}] {row['text']}")
    instructions = (
        'Return only valid JSON with answer, reasoning, observations, and assumptions. '
        'Use the option letter for a listed choice, copy exact facts, or use "Unknown" when evidence is uncertain. '
        'Prefer current direct observations over outdated claims. '
        'Use one brief sentence for reasoning and record IDs in the observations array. '
        'Use an empty array for assumptions if none are needed.'
    )
    if response_format == "shared":
        prompt = evaluation_prompt(task, "\n".join(evidence))
    else:
        prompt = f"{instructions}\n\nEvidence:\n" + "\n".join(evidence) + f"\n\nQuery:\n{query}"
    return prompt, [row["id"] for row in selected]
