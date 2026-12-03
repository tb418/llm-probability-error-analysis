import argparse
import json
import os
import pathlib
import sys

from dotenv import load_dotenv
from openai import OpenAI
from tqdm import tqdm

LABEL_ERROR = [{
    "type": "function",
    "name": "label_error",
    "description": (
        "Submit the first error found in the attempt. "
        "Use the exact spelling of a provided label, or create a new one. "
        "A new label is one or a few words, starts with a capital letter, and has no full stop."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "label": {
                "type": "string",
                "description": "The label for the error found.",
            }
        },
        "required": ["label"],
    },
}]

LABEL_INSTRUCTIONS = (
    "Find the first error in the attempted working. "
    "The correct working is provided after the attempt. "
    "The correct answer is the last line after \"FINAL ANSWER:\" and is correct to at least 4 decimal places. "
    "Call label_error with one of these labels, or create a new one: {labels}."
)

STARTING_LABELS = {"None", "Unidentified", "No answer submitted", "Arithmetic"}


def parse_args():
    parser = argparse.ArgumentParser(description="Label errors in a probability run.")
    parser.add_argument("model", metavar="MODEL", help="Labeler model ID")
    parser.add_argument("file", type=pathlib.Path, metavar="FILE", help="Run file")
    parser.add_argument("-p", "--problems", type=pathlib.Path, default=pathlib.Path("data/problems.jsonl"), help="Problems file")
    parser.add_argument("-r", "--reasoning", default="low", metavar="LEVEL", help="Reasoning level")
    return parser.parse_args()


def load_jsonl(path):
    rows = []
    with path.open(encoding="utf-8") as file:
        for line in file:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_row(path, row):
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(row) + "\n")


def request_label(client, model, reasoning, row, problem, labels):
    choices = sorted(labels - {"None"})
    kwargs = {
        "model": model,
        "instructions": LABEL_INSTRUCTIONS.format(labels=choices),
        "input": (
            f"Question: {problem['question']}\n\n"
            f"Attempted working:\n{row['working']}\n\n"
            f"Attempted answer: {row['answer']}\n\n"
            f"Correct working:\n{problem['working']}\n\n"
            f"FINAL ANSWER: {problem['answer']}"
        ),
        "tools": LABEL_ERROR,
        "tool_choice": {"type": "function", "name": "label_error"},
    }
    if reasoning is not None:
        kwargs["reasoning"] = {"effort": reasoning}
    for _ in range(2):
        res = client.responses.create(**kwargs)
        for item in res.output:
            if item.type == "function_call" and item.name == "label_error":
                try:
                    parsed = json.loads(item.arguments)
                except json.JSONDecodeError:
                    continue
                if isinstance(parsed, dict):
                    label = parsed.get("label")
                    if isinstance(label, str) and label.strip() and label != "None":
                        return label.strip()
    raise RuntimeError("No label")


def label_row(client, model, reasoning, row, problem, labels):
    if row["correct"]:
        row["error_label"] = "None"
        return row
    if not str(row.get("working") or "").strip():
        row["error_label"] = "No answer submitted"
        return row
    if problem is None:
        row["error_label"] = "Unidentified"
        return row
    try:
        row["error_label"] = request_label(client, model, reasoning, row, problem, labels)
    except Exception as exc:
        row["error_label"] = "Unidentified"
        row["label_error"] = str(exc)
    return row


def label_rows(client, model, reasoning, rows, problems, path):
    labels = set(STARTING_LABELS)
    for row in tqdm(rows):
        problem = problems.get(row["problem_id"])
        labeled = label_row(client, model, reasoning, row, problem, labels)
        if labeled["error_label"] not in labels:
            labels.add(labeled["error_label"])
        write_row(path, labeled)
        tqdm.write(f"Problem {labeled['problem_id']}: {labeled['error_label']}")
    tqdm.write(f"Wrote {path}")


def main():
    args = parse_args()

    if not args.file.is_file():
        print(f"ERROR: Cannot read run file {args.file}")
        sys.exit(1)
    if not args.problems.is_file():
        print(f"ERROR: Cannot read problems file {args.problems}")
        sys.exit(1)

    rows = load_jsonl(args.file)
    problems = {problem["problem_id"]: problem for problem in load_jsonl(args.problems)}
    if not rows:
        print(f"ERROR: No rows in {args.file}")
        sys.exit(1)

    load_dotenv()
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        print("ERROR: OPENROUTER_API_KEY is not set")
        sys.exit(1)

    client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=api_key,
        timeout=180,
    )

    path = args.file.with_name(f"{args.file.stem}-labeled{args.file.suffix}")
    label_rows(client, args.model, args.reasoning, rows, problems, path)


if __name__ == "__main__":
    main()