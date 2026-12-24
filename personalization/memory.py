"""Small timestamped episodic and semantic retriever for synthetic histories."""

from collections import Counter
from math import log1p
import re


STOPWORDS = frozenset(
    "a about an and are as at be by can choose does for from in is it of on or pick "
    "person prefer project s the their this to use was what which with would".split()
)


def terms(text: str) -> set[str]:
    return {token for token in re.findall(r"[a-z0-9]+", text.casefold()) if token not in STOPWORDS}


class UserMemory:
    """Search only the supplied history and honor the query's as-of date."""

    def __init__(self, history: list[dict]) -> None:
        self.history = tuple(history)

    def retrieve(self, query: str, as_of: str, limit: int) -> list[dict]:
        if limit < 1:
            raise ValueError("Retrieval limit must be positive.")
        eligible = [row for row in self.history if row["date"] < as_of]
        query_terms = terms(query)
        documents = [terms(f"{row['topic']} {row['text']}") for row in eligible]
        frequencies = Counter(term for document in documents for term in document)
        scores = []
        for row, document in zip(eligible, documents, strict=True):
            overlap = sum(log1p(len(documents) / frequencies[term]) for term in sorted(query_terms & document))
            if not overlap and row["scope"] != "stable":
                continue
            if not overlap and row["status"] != "active":
                continue
            score = overlap * (0.5 + 0.5 * row["confidence"])
            if row["status"] in {"outdated", "contradictory"}:
                score *= 0.35
            if row["scope"] == "stable" and row["status"] == "active":
                score += 1.0
            scores.append((score, row))
        ranked = sorted(scores, key=lambda item: (item[0], item[1]["date"], item[1]["id"]), reverse=True)
        return [row for _, row in ranked[:limit]]


def render_memory(rows: list[dict]) -> str:
    return "\n".join(
        f"- {row['date']} | {row['scope']} | {row['source']} | {row['status']} | "
        f"confidence={row['confidence']:.2f} | {row['text']}"
        for row in rows
    )
