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
    parser = argparse.ArgumentParser(
                    prog='run-models',
                    description='Saves output of models responses to probability questions.',
                    epilog='Text at the bottom of help')

    parser.add_argument("file", metavar="FILE", type=str, help="Ungraded data file path")
    parser.add_argument("-p", "--problems", metavar="FILE", type=str, default="./data/problems.jsonl", help="Problems file path")

    args = parser.parse_args()

    if not args.file:
        parser.print_help()
        sys.exit(0)

    problems = read_jsonl(args.problems)
    queries = read_jsonl(args.file)

    index = args.file.rfind(".")
    out_path = args.file[:index]+"-graded"+args.file[index:]

    for q in queries:
        for p in problems:
            if p["problem_id"] == q["problem_id"]:
                q["correct"] = (p["answer"] == q["answer"])
                append_newline(out_path, q)

if __name__ == "__main__":
    main()