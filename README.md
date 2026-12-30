# LLM probability error analysis

This project evaluates various language models on 564 probability problems and classifies the first mistake in each wrong answer. The problems cover eight topics from [MAST20004 Probability](https://handbook.unimelb.edu.au/2026/subjects/mast20004), and every problem was solved analytically and checked with independent Monte Carlo simulations.

Read the full writeup in [writeup.md](writeup.md) and the dataset verification summary in [docs/dataset_report.md](docs/dataset_report.md).

| |
| :---: |
| ![Leaderboard](figures/leaderboard.png) |
| *Leaderboard showing success rate for each model tested* |

## Key findings

Across 6 models and 15 reasoning configurations, 8,453 attempts were scored after excluding 7 provider API errors. Strong models solve almost all problems when given higher reasoning effort, and most of their remaining mistakes are calculation or submission errors rather than probability mistakes.

- Higher reasoning effort produced large gains on three of the four reasoning models. Accuracy rose from 67.2% to 91.4% on `gpt-oss-20b`, from 84.2% to 98.2% on `gpt-oss-120b`, and from 88.7% to 99.5% on `gpt-6-luna`.
- `deepseek-v4.1-flash-1214` started high at low reasoning effort (96.1%) and improved slightly at max reasoning effort (97.7%).
- Across 1,155 audited errors spanning 60 labels, over half came from four calculation and submission categories: `Arithmetic error` (27.6%), `Rounding error` (18.1%), `Incorrect standard normal CDF value` (5.7%), and `Submission mismatch` (5.3%).
- Conceptual probability mistakes, such as `Incorrect event definition` (7.0%) and `False case enumeration` (3.2%), came mostly from `llama-3.1-8b-instruct` (8.7% overall accuracy).

## Setup

Install the project dependencies with `uv`:

```powershell
uv sync
```

Install the benchmark extras if you also want to rebuild or check the problem set:

```powershell
uv sync --extra benchmark
```

Save your OpenRouter API key in `.env`:

```text
OPENROUTER_API_KEY=sk-or-...
```

Raw run logs go to `data/raw/` and generated chart outputs go to `data/graphs/`. Both directories are excluded from git.

## Collect answers

Each problem runs in two requests. First, the model writes step by step working in plain text. Second, the model calls `submit_answer` with the final decimal rounded to 4 decimal places. A row is marked correct when the submitted number matches the reference answer to 4 decimal places.

```powershell
uv run run-models openai/gpt-oss-120b -r low medium high
```

You can pass more than one model ID in a single command. Use `-w` to set parallel workers from 1 to 32 (default 4), and use `-s` to pin requests to one OpenRouter provider slug with fallbacks disabled. Results are written to a timestamped JSONL file in `data/raw/`.

## Label errors

Correct rows receive the label `None` without a model call. Provider HTTP errors receive `null` so they stay separate from model mistakes, and missing submissions receive `No answer submitted`. All other wrong rows are sent to a labeler model to identify the first error in the working.

```powershell
uv run label-errors openai/gpt-oss-120b data/raw/2026-12-29_00-15-41.jsonl -r low
```

Pass multiple run files in one command so labels discovered in earlier files are offered to later files. Use `-s` to pin requests to a single OpenRouter provider slug. Each output file is saved next to its input file with `-labeled` added to the name.

## Generate graphs

The plotting script reads one or more run files, joins them with `data/problems.jsonl`, excludes rows with a `null` error label, and saves PNG or SVG charts.

```powershell
uv run generate-graphs data/raw/*-labeled.jsonl -o data/graphs
```

The command writes four charts: `leaderboard.png`, `reasoning_curve.png`, `section_heatmap.png`, and `error_labels.png`. Use `-f svg` for vector output.

## Verify the benchmark

The evaluation dataset lives in `data/problems.jsonl`. Monte Carlo verification compares each analytical answer with an independent simulation of the underlying random experiment. A passing check provides statistical evidence that the stored answer matches the experiment, though it does not prove accuracy to 4 decimal places on its own.

Check the simulators:

```powershell
uv run python benchmark/scripts/verify_simulations.py --all
```

Re-check the published problems without rewriting them:

```powershell
uv run python benchmark/scripts/verify_problems.py --all --problems data/problems.jsonl
```

Rebuild the problem files from the author modules and merge them:

```powershell
uv run python benchmark/scripts/verify_problems.py --all
uv run python benchmark/scripts/merge_dataset.py
```

Rebuild outputs are written to `benchmark/build/` and are excluded from git. `data/problems.jsonl` stays unchanged unless you replace it yourself.