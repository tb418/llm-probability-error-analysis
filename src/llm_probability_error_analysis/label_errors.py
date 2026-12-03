import argparse, sys, os
import json, datetime, pathlib

from typing import TypedDict
from dotenv import load_dotenv
from openai import OpenAI

tools = [{
    "type": "function",
    "name": "label_error",
    "description": "Submit first error found in the working from one of the labels provided. Use the exact spelling of the labels provided. Otherwise if the label does not exist, enter a new label in and it will be added to the list. The label should be one or a few words in length, start with a capital letter and not end with a fullstop.",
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

def load_data(path):
    try:
        with open(path, encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]
    except:
        print(f"ERROR: Could not load {path}")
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

def label_error(line, problem, labels, model_id, reasoning, client):
    if not str(line.get("working") or "").strip():
        line["error_label"] = "No answer submitted"
        print(f"Problem {line["problem_id"]}, Run {line["run"]} - No answer submitted")
        return line, labels

    choices = sorted(labels - {"None"})
    for _ in range(10):
        res = client.responses.create(
            model=model_id,
            instructions=f"Find the first error in the attempted working. The correct working is provided after the attempt. The correct answer is the last line after \"FINAL ANSWER:\" and is correct to at least 4 decimal places. Once you have found the error, submit your response by calling `label_error` choosing from one of the following labels or create a new error: {choices}.",
            input=f"Question: {problem["question"]}\n\nAttempted working:\n{line["working"]}\n\nAttempted answer: {line["answer"]}\n\nCorrect working:\n{problem["working"]}\n\nFINAL ANSWER: {problem["answer"]}",
            tools=tools,
            tool_choice={"type": "function", "name": "label_error"},
            reasoning={
                "effort": reasoning,
                "summary": "detailed"
            }
        )
        parsed = None
        for item in res.output:
            if item.type == "function_call" and item.name == "label_error":
                try:
                    parsed = json.loads(item.arguments)
                except json.JSONDecodeError:
                    print(f"ERROR: Problem {line["problem_id"]}, Run {line["run"]} - bad tool call")
        label = parsed.get("label") if parsed else None
        if not label or label == "None":
            print(f"ERROR: Problem {line["problem_id"]}, Run {line["run"]} - missing tool call")
            continue
        labels.add(label)
        line["error_label"] = label
        print(f"Problem {line["problem_id"]}, Run {line["run"]} - {label}")
        return line, labels

    line["error_label"] = "Unidentified"
    print(f"Problem {line["problem_id"]}, Run {line["run"]} - Unidentified")
    return line, labels

def main():
    load_dotenv()

    parser = argparse.ArgumentParser(
                    prog='run-models',
                    description='Saves output of models responses to probability questions.',
                    epilog='Text at the bottom of help')

    parser.add_argument("model", metavar="MODEL_ID", type=str, help="Model ID (e.g. openai/gpt-6.2-astra)")
    parser.add_argument("-f", "--file", metavar="FILE", type=str, required=True, help="Graded data file path")
    parser.add_argument("-p", "--problems", metavar="FILE", type=str, default="./data/problems.jsonl", help="Problems file path")
    parser.add_argument("-r", "--reasoning", metavar="LEVEL", type=str, default="low", help="Reasoning level (e.g. medium)")

    args = parser.parse_args()

    if not args.model:
        parser.print_help()
        sys.exit(0)

    client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=os.getenv("OPENROUTER_API_KEY"),
    )

    data = load_data(args.file)
    problems = {p["problem_id"]: p for p in load_data(args.problems)}

    labels = {"None", "Unidentified", "No answer submitted", "Arithmetic"}

    index = args.file.rfind(".")
    out_path = args.file[:index-7]+"-labeled"+args.file[index:]

    for line in data:
        if not line["correct"]:
            problem = problems.get(line["problem_id"])
            if problem is None:
                line["error_label"] = "Unidentified"
                print(f"ERROR: Problem {line["problem_id"]}, Run {line["run"]} - no matching problem")
            else:
                line, labels = label_error(line, problem, labels, args.model, args.reasoning, client)
        else:
            line["error_label"] = "None"
        append_newline(out_path, line)
            

if __name__ == "__main__":
    main()