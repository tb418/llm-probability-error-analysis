# LLM probability error analysis

Runs probability problems from `data/problems.jsonl` on OpenRouter models, grades each answer to 4 decimal places, and labels the first mistake in wrong attempts.

The 564 problems were built analytically and checked with 73 Monte Carlo simulators, one per problem family. The construction and verification code lives in `benchmark/`. A summary of the published dataset is in `docs/dataset_report.md`.

## Setup

```powershell
uv sync
```

To rebuild or re-check the benchmark, also install the benchmark extras:

```powershell
uv sync --extra benchmark
```

Put your key in `.env`:

```
OPENROUTER_API_KEY=sk-or-...
```

Run outputs are written to `data/raw/` and are not committed.

## Collect answers

Each model is asked for working, then for a number. A row is marked correct when the number matches the problem answer.

```powershell
uv run run-models openai/gpt-oss-120b -r low medium
```

Pass more model IDs to run them in the same sweep. `-w` sets the number of parallel requests (1–32, default 4). `-s` pins both requests to one OpenRouter provider slug and turns fallbacks off. Results go to a timestamped file in `data/raw/`.

## Label errors

Correct rows are labeled `None` without a model call. Wrong rows are sent to the labeler.

```powershell
uv run label-errors openai/gpt-oss-120b data/raw/2026-12-03_21-11-29.jsonl -r low
```

Pass more than one run file to label them in the same command. Labels found in earlier files are offered to later files. `-s` pins requests to one OpenRouter provider slug and turns fallbacks off. Each labeled copy is written next to its run file, with `-labeled` added to the name.

## Verify the benchmark

The published dataset is `data/problems.jsonl`. Monte Carlo verification compares each stored answer with an independent simulation of the original random experiment. A pass is statistical evidence that the analytical answer is consistent with that experiment. It does not prove that every answer is correct to 4 decimal places.

Check the simulators:

```powershell
uv run python benchmark/scripts/verify_simulations.py --all
```

Re-check the published problems without rewriting them:

```powershell
uv run python benchmark/scripts/verify_problems.py --all --problems data/problems.jsonl
```

Rebuild the problems from the author modules, then merge the verified section files:

```powershell
uv run python benchmark/scripts/verify_problems.py --all
uv run python benchmark/scripts/merge_dataset.py
```

Rebuild outputs go to `benchmark/build/` and are not committed. `data/problems.jsonl` stays the evaluation dataset unless you replace it yourself.
