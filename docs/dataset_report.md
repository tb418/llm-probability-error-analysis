# MAST20004 Probability — Verified Benchmark Dataset Report

## 1. Executive Summary

- **Master Dataset**: `data/problems.jsonl` (**564** verified problems across **73/73** generalizations)
- **Monte Carlo Verification Pass Rate**: **564/564 (100%)** — Stage A: **564**, Stage B escalations: **0**
- **Worst `|z|`-score among exact checks and approximate checks with a stored true probability**: `3.4275` (`S05-G02-006`)
- **Worst `|z|`-score in the full verification report, including approximation-only comparisons**: `39.0236` (`S04-G08-003`)
- **Lowest MC acceptance rate**: `0.00966` (`S06-G05-006`)
- **Verification Modes**: `Approximate (CLT)`: **15**, `Approximate (Poisson)`: **13**, `Exact`: **536**
- **Diagnostic Buckets**: `baseline`: **94**, `edge_mode`: **195**, `trap`: **157**, `twin`: **118**
- **Last Full Lint Errors**: **0** | **Warnings**: **0** | **Total MC Runtime**: **60.33s**

## 2. Breakdown by Section

| Section | Slug | Families | Problems | Baseline | Edge/Mode | Trap | Twin |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 01 | `axioms` | 8 | 55 | 10 | 17 | 17 | 11 |
| 02 | `conditional_independence` | 9 | 64 | 10 | 21 | 19 | 14 |
| 03 | `random_variables` | 8 | 79 | 14 | 31 | 19 | 15 |
| 04 | `special_discrete` | 9 | 54 | 9 | 15 | 18 | 12 |
| 05 | `special_continuous` | 9 | 79 | 13 | 30 | 19 | 17 |
| 06 | `bivariate` | 12 | 105 | 17 | 39 | 28 | 21 |
| 07 | `generating_functions_limits` | 9 | 68 | 12 | 23 | 19 | 14 |
| 08 | `stochastic_processes` | 9 | 60 | 9 | 19 | 18 | 14 |

## 3. Breakdown by Generalization Family

| ID | Mode | Total | Baseline | Edge/Mode | Trap | Twin |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `S01-G01` | `Exact` | 12 | 2 | 5 | 3 | 2 |
| `S01-G02` | `Exact` | 5 | 1 | 1 | 2 | 1 |
| `S01-G03` | `Exact` | 5 | 1 | 1 | 2 | 1 |
| `S01-G04` | `Exact` | 10 | 2 | 4 | 2 | 2 |
| `S01-G05` | `Exact` | 5 | 1 | 1 | 2 | 1 |
| `S01-G06` | `Exact` | 5 | 1 | 1 | 2 | 1 |
| `S01-G07` | `Exact` | 5 | 1 | 1 | 2 | 1 |
| `S01-G08` | `Exact` | 8 | 1 | 3 | 2 | 2 |
| `S02-G01` | `Exact` | 8 | 1 | 3 | 2 | 2 |
| `S02-G02` | `Exact` | 8 | 1 | 3 | 2 | 2 |
| `S02-G03` | `Exact` | 8 | 1 | 3 | 2 | 2 |
| `S02-G04` | `Exact` | 5 | 1 | 1 | 2 | 1 |
| `S02-G05` | `Exact` | 5 | 1 | 1 | 2 | 1 |
| `S02-G06` | `Exact` | 8 | 1 | 3 | 2 | 2 |
| `S02-G07` | `Exact` | 5 | 1 | 1 | 2 | 1 |
| `S02-G08` | `Exact` | 5 | 1 | 1 | 2 | 1 |
| `S02-G09` | `Exact` | 12 | 2 | 5 | 3 | 2 |
| `S03-G01` | `Exact` | 10 | 2 | 4 | 2 | 2 |
| `S03-G02` | `Exact` | 8 | 1 | 3 | 2 | 2 |
| `S03-G03` | `Exact` | 12 | 2 | 5 | 3 | 2 |
| `S03-G04` | `Exact` | 12 | 2 | 5 | 3 | 2 |
| `S03-G05` | `Exact` | 5 | 1 | 1 | 2 | 1 |
| `S03-G06` | `Exact` | 12 | 2 | 5 | 3 | 2 |
| `S03-G07` | `Exact` | 10 | 2 | 4 | 2 | 2 |
| `S03-G08` | `Exact` | 10 | 2 | 4 | 2 | 2 |
| `S04-G01` | `Exact` | 8 | 1 | 3 | 2 | 2 |
| `S04-G02` | `Exact` | 5 | 1 | 1 | 2 | 1 |
| `S04-G03` | `Exact` | 5 | 1 | 1 | 2 | 1 |
| `S04-G04` | `Exact` | 5 | 1 | 1 | 2 | 1 |
| `S04-G05` | `Exact` | 5 | 1 | 1 | 2 | 1 |
| `S04-G06` | `Exact` | 8 | 1 | 3 | 2 | 2 |
| `S04-G07` | `Approximate (Poisson)` | 5 | 1 | 1 | 2 | 1 |
| `S04-G08` | `Approximate (Poisson)` | 8 | 1 | 3 | 2 | 2 |
| `S04-G09` | `Exact` | 5 | 1 | 1 | 2 | 1 |
| `S05-G01` | `Exact` | 10 | 2 | 4 | 2 | 2 |
| `S05-G02` | `Exact` | 10 | 2 | 4 | 2 | 2 |
| `S05-G03` | `Exact` | 5 | 1 | 1 | 2 | 1 |
| `S05-G04` | `Exact` | 8 | 1 | 3 | 2 | 2 |
| `S05-G05` | `Exact` | 8 | 1 | 3 | 2 | 2 |
| `S05-G06` | `Exact` | 8 | 1 | 3 | 2 | 2 |
| `S05-G07` | `Exact` | 10 | 2 | 4 | 2 | 2 |
| `S05-G08` | `Exact` | 12 | 2 | 5 | 3 | 2 |
| `S05-G09` | `Exact` | 8 | 1 | 3 | 2 | 2 |
| `S06-G01` | `Exact` | 10 | 2 | 4 | 2 | 2 |
| `S06-G02` | `Exact` | 8 | 1 | 3 | 2 | 2 |
| `S06-G03` | `Exact` | 12 | 2 | 5 | 3 | 2 |
| `S06-G04` | `Exact` | 12 | 2 | 5 | 3 | 2 |
| `S06-G05` | `Exact` | 8 | 1 | 3 | 2 | 2 |
| `S06-G06` | `Exact` | 12 | 2 | 5 | 3 | 2 |
| `S06-G07` | `Exact` | 12 | 2 | 5 | 3 | 2 |
| `S06-G08` | `Exact` | 8 | 1 | 3 | 2 | 2 |
| `S06-G09` | `Exact` | 5 | 1 | 1 | 2 | 1 |
| `S06-G10` | `Exact` | 5 | 1 | 1 | 2 | 1 |
| `S06-G11` | `Exact` | 8 | 1 | 3 | 2 | 2 |
| `S06-G12` | `Exact` | 5 | 1 | 1 | 2 | 1 |
| `S07-G01` | `Exact` | 8 | 1 | 3 | 2 | 2 |
| `S07-G02` | `Exact` | 8 | 1 | 3 | 2 | 2 |
| `S07-G03` | `Exact` | 10 | 2 | 4 | 2 | 2 |
| `S07-G04` | `Exact` | 12 | 2 | 5 | 3 | 2 |
| `S07-G05` | `Exact` | 5 | 1 | 1 | 2 | 1 |
| `S07-G06` | `Exact` | 5 | 1 | 1 | 2 | 1 |
| `S07-G07` | `Exact` | 5 | 1 | 1 | 2 | 1 |
| `S07-G08` | `Approximate (CLT)` | 10 | 2 | 4 | 2 | 2 |
| `S07-G09` | `Approximate (CLT)` | 5 | 1 | 1 | 2 | 1 |
| `S08-G01` | `Exact` | 8 | 1 | 3 | 2 | 2 |
| `S08-G02` | `Exact` | 5 | 1 | 1 | 2 | 1 |
| `S08-G03` | `Exact` | 5 | 1 | 1 | 2 | 1 |
| `S08-G04` | `Exact` | 8 | 1 | 3 | 2 | 2 |
| `S08-G05` | `Exact` | 5 | 1 | 1 | 2 | 1 |
| `S08-G06` | `Exact` | 8 | 1 | 3 | 2 | 2 |
| `S08-G07` | `Exact` | 8 | 1 | 3 | 2 | 2 |
| `S08-G08` | `Exact` | 5 | 1 | 1 | 2 | 1 |
| `S08-G09` | `Exact` | 8 | 1 | 3 | 2 | 2 |
