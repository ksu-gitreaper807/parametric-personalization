"""Inspect and delete records in an explicitly materialized external store."""

import argparse
import json
from pathlib import Path
import re


def record_path(root: Path, record_id: str) -> Path:
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", record_id):
        raise ValueError("Invalid memory record ID.")
    return root / f"{record_id}.json"


def materialize(root: Path, history: list[dict]) -> None:
    root.mkdir(parents=True, exist_ok=False)
    for row in history:
        with record_path(root, row["id"]).open("x", encoding="utf-8") as output:
            json.dump(row, output, ensure_ascii=False, indent=2)


def inspect(root: Path) -> list[dict]:
    if not root.is_dir():
        raise ValueError("External store directory does not exist.")
    return [json.loads(path.read_text(encoding="utf-8")) for path in sorted(root.glob("*.json"))]


def delete(root: Path, record_id: str) -> None:
    record_path(root, record_id).unlink()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--delete-record")
    args = parser.parse_args()
    if args.delete_record:
        delete(args.root, args.delete_record)
    print(json.dumps(inspect(args.root), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
