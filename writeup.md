# Error analysis of language models on probability problems

Six language models were evaluated across 15 reasoning settings on 564 probability problems, producing 8,453 scored attempts after excluding 7 provider API errors. Across all 1,155 audited wrong answers, `Arithmetic error` (27.6%) and `Rounding error` (18.1%) make up 45.7% of failures. When the much weaker `llama-3.1-8b-instruct` baseline is separated out, there is a much clearer trend. Across the five newer models, 88.4% of their 640 errors are calculation or submission mistakes (wrong arithmetic, rounding past 4 decimal places, rough estimates of normal probabilities, or submitting the wrong number from correct working). Actual probability mistakes happen in fewer than 1% of their attempts.

## Benchmark and evaluation setup

The benchmark contains 564 problems covering the eight sections of [MAST20004 Probability](https://handbook.unimelb.edu.au/2026/subjects/mast20004), grouped into 73 problem families. Every problem belongs to one of four buckets:

- `baseline` (94 problems) tests standard versions of each topic.
- `edge_mode` (195 problems) tests boundary cases, truncated ranges, and less common parameter settings.
- `trap` (157 problems) targets common probability mistakes, such as non-adjacent placement versus contiguous blocks, finite versus infinite horizons, and Central Limit Theorem bounds without continuity correction.
- `twin` (118 problems) pairs a rewritten version with an existing baseline, trap, or edge problem (different stories and numbers, same math structure) to check consistency.

Each problem has an exact formula and a step by step reference solution. Every stored answer was checked against an independent Monte Carlo simulation of the original random experiment, and all 564 problems passed (see [docs/dataset_report.md](docs/dataset_report.md)).

Models answered each problem in two requests without access to code execution or a calculator. First, the model wrote step by step working in plain text. Second, the model called a `submit_answer` tool with a single decimal rounded to 4 decimal places (or `-1` if it could not answer). An attempt was marked correct only when the submitted decimal matched the reference probability to 4 decimal places using half-up rounding.

| |
| :---: |
| ![Correct answers by model and reasoning](figures/leaderboard.png) |
| *Overall accuracy across 15 runs, excluding 7 provider API errors* |

The leaderboard separates the models into two groups. The five modern models (`gpt-6-luna`, `gpt-oss-120b`, `deepseek-v4.1-flash-1214`, `nemotron-3.5-lightning`, and `gpt-oss-20b`) all score above 90% at their highest tested reasoning setting, peaking at 99.5% (`561/564`) for `gpt-6-luna` at max reasoning. The older non-reasoning baseline, `llama-3.1-8b-instruct`, solves only 8.7% (`49/564`) and produces 44.6% of all errors in the dataset on its own.

## Labelling and auditing errors

Because the main conclusion depends on the error categories, the labelling process needs to be transparent. Correct rows were labelled `None` automatically. Missing outputs were labelled `No answer submitted`, and provider HTTP failures (`400`, `402`, and `429` errors) were set to `null` and excluded from accuracy scores and error charts. Every remaining wrong attempt was sent to an LLM labeler along with the question, the model's working, the submitted answer, and the reference solution, with instructions to name the first error in the working.

The labeler started with a small seed set (`Arithmetic error`, `Rounding error`, `Submission mismatch`, `No answer submitted`, and `Unidentified`) and could create new labels as needed. Across all 11 run files, it ran in a single pass and generated 126 distinct labels with duplicate wording (such as splitting standard normal CDF lookups across `Incorrect Normal CDF interpolation` and `Incorrect standard normal CDF value`) and mislabels (such as inventing `No error` on 2 to 3 decimal rounding misses and blaming harmless typos when the final formula was right).

To make the error counts reliable, all 1,155 non-null error rows were checked against the reference solutions. The audit fixed 232 individual rows, set 7 HTTP API errors to `null`, removed vague labels (`Probability reasoning` and `Counting error`), and merged duplicate labels. Overall, the cleanup reduced 126 raw labels down to 60 distinct labels.

## What went wrong

| |
| :---: |
| ![Error labels across all runs](figures/error_labels.png) |
| *All 1,155 audited errors across 60 labels, stacked by model* |

The stacked colors in the error chart show a clear split between `llama-3.1-8b-instruct` (dark red) and the five newer models. Almost all of the probability and math setup errors below the top five bars belong to `llama-3.1-8b-instruct`, including `Incorrect event definition` (68 of 81 rows), `False case enumeration` (34 of 37), `Incorrect combinatorics` (27 of 28), `Incorrect integral evaluation` (22 of 25), and `Incorrect conditional probability` (22 of 24).

Across the five newer models (640 errors out of 7,889 scored attempts), five calculation and submission categories make up 88.4% of all errors:

- `Arithmetic error` accounts for 235 errors (36.7%), mostly from doing arithmetic without a calculator on exponentials, multi-term binomial sums, and long fraction divisions.
- `Rounding error` accounts for 200 errors (31.2%), where the working was right and only the final decimal missed the 4 decimal place check.
- `Incorrect standard normal CDF value` accounts for 65 errors (10.2%), where the model standardized the random variable properly and then estimated $\Phi(z)$ slightly off.
- `Submission mismatch` accounts for 52 errors (8.1%), where the working had the right probability and the tool call submitted a different number.
- `Incorrect bivariate normal CDF numerical evaluation` accounts for 14 errors (2.2%), where models set up the right bivariate normal integral and missed when estimating it by hand.

Checking all 209 `Rounding error` rows directly changes how the headline number should be read. Out of 209 rounding failures, 184 (88.0%) match the reference answer to 3 decimal places, and 150 (71.8%) are off by exactly `0.0001`. Another 67 (32.1%) submitted 3 or fewer decimal places (such as `0.556` instead of `0.5562`, or `0.636` instead of `0.6355`), largely because the working prompt did not ask for 4 decimal places. Several misses on top models come from rounding twice, such as `gpt-6-luna` at max reasoning rounding `0.8867497` to `0.88675` in text and then submitting `0.8868` instead of `0.8867`. Grading strictly to 4 decimal places without a calculator therefore makes models with sound probability reasoning look worse than they are.

The examples below show one probability mistake, one arithmetic mistake, and one submission mistake.

### Example 1: false independence on a shared random variable (`S05-G03-004`, `nemotron-3.5-lightning`)

An EV charging hub has 3 bays with independent $\mathrm{Exp}(0.4)$ remaining times. A waiting van enters the first bay to open and has an independent $\mathrm{Exp}(0.2)$ charging time. The question asks for the probability that at least 2 of the 3 initial vehicles finish strictly after the van.

`nemotron-3.5-lightning` applies the memoryless property cleanly to reduce the event to $\{R_1 > Y \text{ and } R_2 > Y\}$, where $R_1, R_2 \sim \mathrm{Exp}(0.4)$ and $Y \sim \mathrm{Exp}(0.2)$ are independent. It computes $\mathbb{P}(R_1 > Y) = \frac{0.2}{0.4 + 0.2} = \frac{1}{3}$ and then multiplies to get $\left(\frac{1}{3}\right)^2 = \frac{1}{9}$ (`0.1111`).

The mistake is treating $\{R_1 > Y\}$ and $\{R_2 > Y\}$ as unconditionally independent. Because both inequalities share the same random variable $Y$, they are only conditionally independent given $Y$ and are positively correlated unconditionally. Using competing exponentials, $Y$ must finish before $\min(R_1, R_2) \sim \mathrm{Exp}(0.8)$, which gives $\frac{0.2}{0.8 + 0.2} = \frac{1}{5} = 0.2$.

### Example 2: unscaled fraction addition (`S07-G02-002`, `gpt-6-luna` low and medium)

Three independent assembly stations run sequential tests with pass probability $0.5$. The failure counts before each station reaches its pass target follow $X_1 \sim \mathrm{NB}(1, 0.5)$, $X_2 \sim \mathrm{NB}(2, 0.5)$, and $X_3 \sim \mathrm{NB}(2, 0.5)$, with total failures $S_3 = X_1 + X_2 + X_3$. The question asks for $\mathbb{P}(S_3 \le 4)$.

`gpt-6-luna` uses probability generating functions to show $S_3 \sim \mathrm{NB}(5, 0.5)$ and writes the exact sum $\sum_{k=0}^{4} \binom{k+4}{4} \frac{1}{2^{k+5}}$. It then puts the five binomial coefficients directly over the largest denominator without scaling the earlier terms by powers of $2$, computing $\frac{1 + 5 + 15 + 35 + 70}{512} = \frac{126}{512} = \frac{63}{256}$ (`0.2461`).

The probability setup is right, and the error is pure fraction arithmetic. Scaling each term to the common denominator $512$ gives $\frac{16 + 40 + 60 + 70 + 70}{512} = \frac{256}{512} = 0.5$. `gpt-6-luna` made the same arithmetic slip at both low and medium reasoning before solving it at high and max.

### Example 3: extraction and notation bugs (`S07-G04-009`, `gpt-oss-120b` low, and multi-part prompts)

In `S07-G04-009`, two independent variables each have cumulant generating function $K_{X_i}(t) = -2\ln(1 - t/1.5)$, and the question asks for $\mathbb{P}(Y > \mu_Y + \kappa\sigma_Y)$ where $Y = X_1 + X_2$. `gpt-oss-120b` at low reasoning identifies $Y \sim \Gamma(4, 1.5)$, calculates $\mu_Y = 8/3$, $\sigma_Y = 4/3$, $\kappa = 1$, and threshold $4$, and derives the exact answer $61e^{-6}$ with zero mathematical errors. During `submit_answer`, the model reads `61e^{-6}` as scientific notation `61e-6` and submits `0.000061` instead of `0.1512`.

A similar submission mistake happened on multi-part questions that ask for an intermediate quantity (like a normalizing constant $c$, Beta parameters, or $\mathbb{E}[Y]$) and then a probability. Across the runs, 15 `Submission mismatch` rows solved the probability accurately and then submitted the first intermediate number instead, including 7 of Nemotron's 23 total errors (for example, solving $\mathbb{P}(0.3 \le X \le 0.6) = 0.56511$ on `S05-G06-002` and submitting $c = 60$). Because `submit_answer` asked for "the decimal from the working above" rather than "the final probability", models occasionally submitted the wrong number from their own final line.

## Where models went wrong

| |
| :---: |
| ![Accuracy by model, reasoning, and section](figures/section_heatmap.png) |
| *Section accuracy grouped by model and reasoning level, using a nonlinear color scale to separate high percentages* |

Section 7 (`limits`, covering generating functions and limit theorems) is the weakest column across almost every reasoning model, dropping to 71% on `gpt-6-luna` low, 65% on `gpt-oss-120b` low, 46% on `gpt-oss-20b` low, and 90% to 91% on `deepseek-v4.1-flash-1214` even at max reasoning.

The error logs show why Section 7 stands out. Excluding `llama-3.1-8b-instruct`, 146 of the 162 errors in Section 7 (90.1%) are calculation or rounding mistakes: `Rounding error` (65), `Arithmetic error` (46), and `Incorrect standard normal CDF value` (35, which is more than half of all newer-model Normal CDF errors in the benchmark). Nearly half of Section 7's non-Llama errors (76 of 162) occur in the two Central Limit Theorem families (`S07-G08` and `S07-G09`), with another 23 in compound generating-function sums (`S07-G03`) and 21 in linear combinations of normal variables (`S07-G07`). In CLT problems, models must compute a square root, divide to get a $z$-score, and estimate $\Phi(z)$ without a table or calculator. Because the normal density is near $0.3$ to $0.4$ around moderate $z$-scores, a $0.001$ drift in $z$ or a rough mental lookup is enough to miss 4 decimal places even when the standardization is right.

Section 5 (`continuous`) shows the second most visible dip on mid-tier runs and on `nemotron-3.5-lightning` (84%). The drop in Section 5 comes from continuous numerical calculations (Beta, Weibull, and Gamma tails), Nemotron's 7 multi-part submission mistakes (all in `S05-G06`, `S05-G07`, and `S05-G08`), and the `S05-G03` parallel-server queueing problems where models confuse conditional and unconditional independence.

Comparing the four problem buckets also showed that trap questions were not the main source of errors. On the five newer models, `trap` problems did not reliably lower accuracy compared to `baseline` problems. The gap stayed between `-1.9` and `+3.4` percentage points across top runs, and `gpt-oss-20b` scored higher on `trap` than `baseline` at all three reasoning levels (`73.2%` versus `68.1%` at low, `84.7%` versus `83.0%` at medium, and `92.4%` versus `89.4%` at high). The bucket that consistently pulled scores down was `edge_mode` (for example, `gpt-oss-120b` low dropped from `89.4%` on `baseline` to `80.5%` on `edge_mode`, and `nemotron-3.5-lightning` dropped from `98.9%` to `93.3%`), where truncated ranges and boundary cases add extra integration limits and arithmetic steps.

## Did more reasoning effort help

| |
| :---: |
| ![Accuracy by reasoning effort](figures/reasoning_curve.png) |
| *Accuracy across reasoning levels, with non-reasoning baselines shown for comparison* |

Extra reasoning effort produced large gains on three of the four reasoning models. From low to highest tested effort, `gpt-oss-20b` gained 24.2 percentage points (67.2% to 91.4%), `gpt-oss-120b` gained 14.0 points (84.2% to 98.2%), and `gpt-6-luna` gained 10.8 points (88.7% to 99.5%). Extra reasoning helps most on multi-step calculations because the model has more room to check its arithmetic, keep more digits during intermediate steps, and avoid shortcuts like collapsing a compound Poisson sum.

`deepseek-v4.1-flash-1214` follows a different curve, starting at 96.1% on low reasoning and rising only 1.6 points to 97.7% at max. Its error labels explain the flat ceiling. Across all three of its runs, 36 of its 51 total errors (70.6%) are pure `Rounding error` misses, with another 7 `Submission mismatch` rows and only 5 `Arithmetic error` rows. Once a model already gets the probability method right on almost every question, extra reasoning without a calculator cannot stop small rounding mistakes in the fourth decimal place.

## Limitations

- Strict 4 decimal place grading without a calculator tests mental arithmetic alongside probability knowledge. Because the working prompt did not ask for 4 decimal places and `submit_answer` asked for "the decimal" rather than "the final probability", many recorded errors come from prompt wording and strict grading rather than wrong math.
- Each model and reasoning setting was run once per problem (`run = 1`), so small accuracy differences of 1 to 3 problems between top models fall within single-run variance.
- Error labels were generated by an LLM in a single pass with parallel workers, so earlier rows never saw labels created later in the run and parallel requests could invent duplicate names at the same time. A second pass over the finalized label set was not run. While the later audit fixed clear mislabels and merged duplicates, picking a single "first" error in long, confused workings (mostly from `llama-3.1-8b-instruct`) still involves judgment calls.
- All 564 questions come from one undergraduate probability course with numerical probabilities in `[0, 1]`. High accuracy here does not imply the same reliability on open-ended proofs, measure-theoretic probability, or problems outside standard coursework.
