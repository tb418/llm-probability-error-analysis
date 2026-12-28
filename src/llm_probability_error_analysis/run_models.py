import argparse
import datetime
import json
import os
import pathlib
import sys
import urllib.request
from decimal import Decimal, ROUND_HALF_UP

from dotenv import load_dotenv
from openai import OpenAI
from tqdm import tqdm

import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

SUBMIT_ANSWER = [{
    "type": "function",
    "name": "submit_answer",
    "description": "Submit the final decimal answer.",
    "parameters": {
        "type": "object",
        "properties": {
            "answer": {
                "type": "number",
                "description": "The answer rounded to 4 decimal places. Use -1 if you cannot answer.",
            }
        },
        "required": ["answer"],
    },
}]

WORKING_INSTRUCTIONS = (
    "Solve the problem step by step. "
    "Write the working in your message. "
    "Do not call a tool."
)

ANSWER_INSTRUCTIONS = (
    "Call submit_answer with the decimal from the working above, "
    "rounded to 4 decimal places. Use -1 if you cannot answer."
)

write_lock = threading.Lock()


def parse_args():
    parser = argparse.ArgumentParser(description="Query models on probability problems.")

    parser.add_argument("models", nargs="+", metavar="MODEL", help="Model IDs")
    parser.add_argument("-r", "--reasoning", nargs="+", default=["low"], metavar="LEVEL", help="Reasoning levels")
    parser.add_argument("-p", "--problems", type=pathlib.Path, default=pathlib.Path("data/problems.jsonl"), help="Problems file")
    parser.add_argument("-o", "--output", type=pathlib.Path, default=pathlib.Path("data/raw"), help="Output directory")
    parser.add_argument("-w", "--workers", type=int, default=4, choices=range(1, 33), metavar="N", help="Parallel requests")
    parser.add_argument("-s", "--provider", metavar="SLUG", help="OpenRouter provider slug")

    return parser.parse_args()


def load_problems(path):
    problems = []
    with path.open(encoding="utf-8") as file:
        for line in file:
            if line.strip():
                problems.append(json.loads(line))
    
    return problems


def load_reasoning(models):
    with urllib.request.urlopen("https://openrouter.ai/api/v1/models") as response:
        catalog = json.load(response)["data"]
    by_id = {model["id"]: model for model in catalog}
    reasoning = {}
    for model in models:
        if model not in by_id:
            print(f"ERROR: Unknown model {model}")
            sys.exit(1)
        info = by_id[model].get("reasoning") or {}
        if "supported_efforts" not in info:
            reasoning[model] = []
        else:
            reasoning[model] = info["supported_efforts"]
    return reasoning


def build_jobs(models, reasoning, problems, model_reasoning):
    jobs = []
    for model in models:
        if model not in model_reasoning:
            print(f"ERROR: No reasoning levels for {model}")
            sys.exit(1)
        supported = model_reasoning[model]
        if supported is None:
            levels = list(reasoning)
        elif not supported:
            levels = [None]
        else:
            levels = [level for level in reasoning if level in supported]
            if not levels:
                print(f"ERROR: {model} accepts {', '.join(supported)}")
                sys.exit(1)
        for level in levels:
            for problem in problems:
                jobs.append((model, level, problem))
    return jobs


def write_row(path, row):
    with write_lock:
        with path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(row) + "\n")


def request_working(client, model, reasoning, problem, provider):
    kwargs = {
        "model": model,
        "instructions": WORKING_INSTRUCTIONS,
        "input": problem["question"],
        "extra_body": {"provider": {"sort": "price"}},
    }
    if provider:
        kwargs["extra_body"] = {"provider": {"only": [provider], "allow_fallbacks": False}}
    if reasoning is not None:
        kwargs["reasoning"] = {"effort": reasoning}
    res = client.responses.create(**kwargs)
    text = ""
    for item in res.output:
        if item.type == "message":
            text += "".join(block.text for block in item.content if block.type == "output_text")
    if not text.strip():
        raise RuntimeError("No working")
    return text


def request_answer(client, model, reasoning, problem, working, provider):
    conversation = [
        {"role": "user", "content": problem["question"]},
        {"role": "assistant", "content": working},
    ]
    kwargs = {
        "model": model,
        "instructions": ANSWER_INSTRUCTIONS,
        "input": conversation,
        "tools": SUBMIT_ANSWER,
        "tool_choice": {"type": "function", "name": "submit_answer"},
    }
    if provider:
        kwargs["extra_body"] = {"provider": {"only": [provider], "allow_fallbacks": False}}
    if reasoning is not None:
        kwargs["reasoning"] = {"effort": reasoning}
    for _ in range(2):
        res = client.responses.create(**kwargs)
        for item in res.output:
            if item.type == "function_call" and item.name == "submit_answer":
                try:
                    parsed = json.loads(item.arguments)
                except json.JSONDecodeError:
                    continue
                if isinstance(parsed, dict) and "answer" in parsed:
                    return parsed["answer"]
    raise RuntimeError("No answer")


def is_correct(answer, problem):
    place = Decimal("0.0001")
    submitted = Decimal(str(answer)).quantize(place, rounding=ROUND_HALF_UP)
    expected = Decimal(str(problem["answer_numeric"])).quantize(place, rounding=ROUND_HALF_UP)
    return submitted == expected


def run_one(client, model, reasoning, problem, provider):
    working = ""
    answer = None
    error = None
    try:
        working = request_working(client, model, reasoning, problem, provider)
        answer = request_answer(client, model, reasoning, problem, working, provider)
    except Exception as exc:
        error = str(exc)
    return {
        "problem_id": problem["problem_id"],
        "model": model,
        "reasoning": reasoning,
        "run": 1, # Only runs once for now
        "answer": answer,
        "working": working,
        "correct": error is None and is_correct(answer, problem),
        "error": error,
    }


def run_jobs(client, jobs, path, workers, provider):
    remaining = {}
    for model, reasoning, problem in jobs:
        remaining[(model, reasoning)] = remaining.get((model, reasoning), 0) + 1
    started = set()
    state = threading.Lock()
    bar = tqdm(total=len(jobs))

    def work(job):
        model, reasoning, problem = job
        pair = (model, reasoning)
        with state:
            first = pair not in started
            if first:
                started.add(pair)
        if first:
            tqdm.write(f"Querying {model} on {reasoning}...")
        row = run_one(client, model, reasoning, problem, provider)
        write_row(path, row)
        with state:
            remaining[pair] -= 1
            last = remaining[pair] == 0
        if last:
            tqdm.write(f"Finished querying {model} on {reasoning}...")

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(work, job) for job in jobs]
        for future in as_completed(futures):
            future.result()
            bar.update(1)
    bar.close()
    tqdm.write(f"Wrote to {path}")


def main():
    # Setup parser and get arguments. Print help and terminate if wrong arguments
    args = parse_args()

    # Load problems
    if not args.problems.is_file():
        print(f"ERROR: Cannot read problems file {args.problems}")
        sys.exit(1)

    problems = load_problems(args.problems)
    if not problems:
        print(f"ERROR: No problems in {args.problems}")
        sys.exit(1)

    # Load dotenv and api key
    load_dotenv()
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        print("ERROR: OPENROUTER_API_KEY is not set")
        sys.exit(1)

    # OpenAI load client
    client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=api_key,
        timeout=180,
    )

    # Generate path
    args.output.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    path = args.output / f"{timestamp}.jsonl"

    # Create jobs checking reasoning with models
    model_reasoning = load_reasoning(args.models)
    jobs = build_jobs(args.models, args.reasoning, problems, model_reasoning)

    # Run queries on models
    run_jobs(client, jobs, path, args.workers, args.provider)


if __name__ == "__main__":
    main()