import argparse
import json
import os
import pathlib
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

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
    "The attempted answer did not match FINAL ANSWER to 4 decimal places. "
    "If the working is correct except for rounding or too few decimal places, use Rounding error. "
    "Call label_error with one of these labels, or create a new one: {labels}."
)

STARTING_LABELS = {
    "None",
    "Unidentified",
    "No answer submitted",
    "Arithmetic error",
    "Rounding error",
    "Submission mismatch",
}


def parse_args():
    parser = argparse.ArgumentParser(description="Label errors in a probability run.")

    parser.add_argument("model", metavar="MODEL", help="Labeler model ID")
    parser.add_argument("files", nargs="+", type=pathlib.Path, metavar="FILE", help="Run files")
    parser.add_argument("-p", "--problems", type=pathlib.Path, default=pathlib.Path("data/problems.jsonl"), help="Problems file")
    parser.add_argument("-r", "--reasoning", default="low", metavar="LEVEL", help="Reasoning level")
    parser.add_argument("-w", "--workers", type=int, default=4, choices=range(1, 33), metavar="N", help="Parallel requests")
    parser.add_argument("-s", "--provider", metavar="SLUG", help="OpenRouter provider slug")
    
    return parser.parse_args()


def load_jsonl(path):
    rows = []
    with path.open(encoding="utf-8") as file:
        for line in file:
            if line.strip():
                rows.append(json.loads(line))
    return rows


write_lock = threading.Lock()


def write_row(path, row):
    with write_lock:
        with path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(row) + "\n")


def request_label(client, model, reasoning, row, problem, labels, provider):
    choices = sorted(labels - {"None"})
    kwargs = {
        "model": model,
        "instructions": LABEL_INSTRUCTIONS.format(labels=choices),
        "input": (
            f"Question: {problem['question']}\n\n"
            f"Attempted working:\n{row['working']}\n\n"
            f"Attempted answer: {row['answer']}\n\n"
            f"Correct working:\n{problem['working']}\n\n"
            f"FINAL ANSWER: {problem['answer_numeric']}"
        ),
        "tools": LABEL_ERROR,
        "tool_choice": {"type": "function", "name": "label_error"},
    }
    if provider:
        kwargs["extra_body"] = {"provider": {"only": [provider], "allow_fallbacks": False}}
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


def label_row(client, model, reasoning, row, problem, labels, provider):
    if row["correct"]:
        row["error_label"] = "None"
        return row
    if str(row.get("error") or "").startswith("Error code:"):
        row["error_label"] = None
        return row
    if not str(row.get("working") or "").strip() or row.get("answer") is None:
        row["error_label"] = "No answer submitted"
        return row
    if problem is None:
        row["error_label"] = "Unidentified"
        return row
    try:
        row["error_label"] = request_label(client, model, reasoning, row, problem, labels, provider)
    except Exception as exc:
        row["error_label"] = "Unidentified"
        row["label_error"] = str(exc)
    return row


def label_rows(client, model, reasoning, rows, problems, file, path, workers, labels, provider):
    pair = (model, reasoning)
    remaining = {pair: len(rows)}
    started = set()
    state = threading.Lock()
    bar = tqdm(total=len(rows))

    def work(row):
        problem = problems.get(row["problem_id"])
        with state:
            first = pair not in started
            if first:
                started.add(pair)
            choices = set(labels)
        if first:
            tqdm.write(f"Querying {model} on {reasoning} for {file}...")
        labeled = label_row(client, model, reasoning, row, problem, choices, provider)
        write_row(path, labeled)
        with state:
            if labeled["error_label"] is not None and labeled["error_label"] not in labels:
                labels.add(labeled["error_label"])
            remaining[pair] -= 1
            last = remaining[pair] == 0
        if last:
            tqdm.write(f"Finished querying {model} on {reasoning} for {file}...")
        bar.update(1)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(work, row) for row in rows]
        for future in as_completed(futures):
            future.result()
    bar.close()
    tqdm.write(f"Wrote to {path}")


def main():
    args = parse_args()
    
    if not args.problems.is_file():
        print(f"ERROR: Cannot read problems file {args.problems}")
        sys.exit(1)
    
    problems = {problem["problem_id"]: problem for problem in load_jsonl(args.problems)}
    if not problems:
        print(f"ERROR: No rows in {args.problems}")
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

    labels = set(STARTING_LABELS)
    for file in args.files:
        if not file.is_file():
            print(f"ERROR: Cannot read run file {file}")
            sys.exit(1)
        
        rows = load_jsonl(file)
        if not rows:
            print(f"ERROR: No rows in {file}")
            sys.exit(1)
        
        path = file.with_name(f"{file.stem}-labeled{file.suffix}")
        label_rows(client, args.model, args.reasoning, rows, problems, file, path, args.workers, labels, args.provider)


if __name__ == "__main__":
    main()