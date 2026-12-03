# LLM probability error analysis

Runs probability problems from `data/problems.jsonl` on OpenRouter models, grades each answer to 4 decimal places, and labels the first mistake in wrong attempts.

## Setup

```powershell
uv sync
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

Pass more model IDs to run them in the same sweep. `-w` sets the number of parallel requests (1–32, default 4). Results go to a timestamped file in `data/raw/`.

## Label errors

Correct rows are labeled `None` without a model call. Wrong rows are sent to the labeler.

```powershell
uv run label-errors openai/gpt-oss-120b data/raw/2026-12-03_21-11-29.jsonl -r low
```

The labeled copy is written next to the run file, with `-labeled` added to the name.
