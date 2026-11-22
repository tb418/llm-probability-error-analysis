import argparse, sys, os
import json, datetime, pathlib

from typing import TypedDict
from dotenv import load_dotenv
from openai import OpenAI

tools = [{
    "type": "function",
    "name": "submit_answer",
    "description": "Submit your final answer after working through the question.",
    "parameters": {
        "type": "object",
        "properties": {
            "answer": {
                "type": "number",
                "description": "The exact numerical answer as a decimal number. Round to 4 decimal places. Write -1 if you could not find an answer.",
            }
        },
        "required": ["answer"],
    },
}]

class Problem(TypedDict):
    problem_id: int
    question: str
    answer: float


def load_problems(path: str):
    try:
        with open(path, encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]
    except:
        print(f"ERROR: Could not load problems {path}")
        return []

def save_query(path: str, res: Response, model_id: str, reasoning: str, problem_id: int, run_id: int) -> Bool:
    working, parsed, error = "", None, None
    for item in res.output:
        if item.type == "message":
            working += "".join(b.text for b in item.content if b.type == "output_text")
        elif item.type == "function_call" and item.name == "submit_answer":
            try:
                parsed = json.loads(item.arguments)
            except json.JSONDecodeError:
                error = "Bad tool call"
                print("ERROR: Bad tool call")
    if not parsed:
        error = "Missing answer"
        print("ERROR: Missing tool call. No answer")
        return False

    record = {
        "problem_id": problem_id,
        "model": model_id,
        "model_served": res.model if res else None,
        "run": run_id,
        "reasoning_effort": reasoning,
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "answer": parsed.get("answer") if parsed else None,
        "working": working,
        "usage": res.usage.model_dump() if res and res.usage else None,
        "raw": res.model_dump() if res else None,
        "error": error,
    }
    
    try:
        path = pathlib.Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
        print(f"Saved {model_id} problem {problem_id} run {run_id}")
        return True
    except:
        print(f"ERROR: Could not save {model_id} problem {problem_id} run {run_id}")
        return False
    return False


def query_model(client: OpenAI, model_id: str, reasoning: str, problem: Problem, output_path: str) -> None:
    res = client.responses.create(
        model=model_id,
        instructions="Solve the problem step by step, showing your working in a message. "
                 "Then you MUST call submit_answer with your final answer.",
        input=problem["question"],
        tools=tools,
        tool_choice="auto",
        reasoning={
            "effort": reasoning,
            "summary": "detailed"
        }
    )
    save_query(output_path, res, model_id, reasoning, problem["problem_id"], 1)

def main():
    load_dotenv()

    parser = argparse.ArgumentParser(
                    prog='run-models',
                    description='Saves output of models responses to probability questions.',
                    epilog='Text at the bottom of help')

    parser.add_argument("models", metavar="MODEL_ID", type=str, nargs="+", help="Model ID (e.g. openai/gpt-6.2-luna)")
    parser.add_argument("-r", "--reasoning", metavar="LEVEL", type=str, default="low", help="Reasoning level (e.g. medium)")
    parser.add_argument("-o", "--output", metavar="LEVEL", type=str, default="./data/raw/", help="Raw output path")
    parser.add_argument("-p", "--problems", metavar="LEVEL", type=str, default="./data/problems.jsonl", help="Problems file location")

    if len(sys.argv) == 1:
        parser.print_help()
        sys.exit(0)

    args = parser.parse_args()
    client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=os.getenv("OPENROUTER_API_KEY"),
    )

    problems = load_problems(args.problems)
    problems_path = args.output+f"{datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")}.jsonl"

    for model_id in args.models:
        print(f"Running queries on {model_id}...")
        for problem in problems:
            query_model(client, model_id, args.reasoning, problem, problems_path)

if __name__ == "__main__":
    main()
