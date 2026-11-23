import argparse, sys, os
import json, datetime, pathlib

from typing import TypedDict

class Problem(TypedDict):
    problem_id: int
    question: str
    answer: float

def read_jsonl(path: str):
    try:
        with open(path, encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]
    except:
        print(f"ERROR: Could not load problems {path}")
        return []

def append_newline(path, line):
    try:
        path = pathlib.Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(line) + "\n")
        return True
    except:
        print(f"ERROR: Could not save to {path}")
        return False

def main():
    problems = read_jsonl("./data/problems.jsonl")
    queries = read_jsonl("./data/raw/2026-11-22_19-23-50.jsonl")

    for q in queries:
        for p in problems:
            if p["problem_id"] == q["problem_id"]:
                q["correct"] = (p["answer"] == q["answer"])
                append_newline("./data/raw/2026-11-22_19-23-50-graded.jsonl", q)

if __name__ == "__main__":
    main()