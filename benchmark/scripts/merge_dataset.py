#!/usr/bin/env python3
"""Gate 4 final merger: verifies all 8 section JSONLs and builds immutable problems.jsonl + dataset_report.md."""

from __future__ import annotations

import json
import os
import sys
from collections import Counter
from pathlib import Path

import jsonschema

ROOT = str(Path(__file__).resolve().parents[1])
REPO_ROOT = str(Path(ROOT).parent)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from templates.author_lib import SECTION_SLUGS, load_record_schema

BUILD_DIR = os.path.join(ROOT, "build")
SECTION_DIR = os.path.join(BUILD_DIR, "sections")
OUT_JSONL = os.path.join(BUILD_DIR, "problems.jsonl")
OUT_REPORT = os.path.join(BUILD_DIR, "dataset_report.md")
VERIF_REPORT = os.path.join(BUILD_DIR, "verification_report.json")
PUBLISHED_JSONL = os.path.join(REPO_ROOT, "data", "problems.jsonl")


def main() -> None:
    schema = load_record_schema()
    all_recs = []
    seen = set()

    for sec in range(1, 9):
        slug = SECTION_SLUGS[sec]
        path = os.path.join(SECTION_DIR, f"sec_{sec:02d}_{slug}.jsonl")
        if not os.path.exists(path):
            raise FileNotFoundError(f"Missing verified section JSONL: {path}")
        with open(path, encoding="utf-8") as f:
            for lineno, line in enumerate(f, 1):
                if not line.strip():
                    continue
                rec = json.loads(line)
                jsonschema.validate(instance=rec, schema=schema)
                pid = rec["problem_id"]
                if pid in seen:
                    raise ValueError(f"Duplicate problem_id `{pid}` in {path}:{lineno}")
                mc = rec.get("mc_check")
                if not mc or mc.get("passed") is not True:
                    raise ValueError(f"Record `{pid}` has not passed mc_check!")
                seen.add(pid)
                all_recs.append(rec)

    all_recs.sort(key=lambda r: r["problem_id"])
    os.makedirs(BUILD_DIR, exist_ok=True)
    with open(OUT_JSONL, "w", encoding="utf-8") as f:
        for r in all_recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Gather summary statistics
    by_sec = Counter(r["section"] for r in all_recs)
    by_fam = Counter(r["generalization_id"] for r in all_recs)
    by_bucket = Counter(r["bucket"] for r in all_recs)
    by_mode = Counter(r["verification_mode"] for r in all_recs)
    by_stage = Counter(r["mc_check"]["stage"] for r in all_recs)
    zs = [
        (abs(r["mc_check"]["z_score"]), r["problem_id"])
        for r in all_recs
        if r["mc_check"].get("z_score") is not None
        and (r["verification_mode"] == "Exact" or r["answer_true_numeric"] is not None)
    ]
    worst_z, worst_pid = max(zs) if zs else (0.0, "N/A")
    min_acc = min((r["mc_check"]["accept_rate"], r["problem_id"]) for r in all_recs)

    vrep = json.load(open(VERIF_REPORT, encoding="utf-8")) if os.path.exists(VERIF_REPORT) else {}

    md = [
        "# MAST20004 Probability — Verified Benchmark Dataset Report\n",
        "## 1. Executive Summary\n",
        f"- **Master Dataset**: `data/problems.jsonl` (**{len(all_recs)}** verified problems across **{len(by_fam)}/73** generalizations)",
        f"- **Monte Carlo Verification Pass Rate**: **{len(all_recs)}/{len(all_recs)} (100%)** — Stage A: **{by_stage['A']}**, Stage B escalations: **{by_stage['B']}**",
        f"- **Worst `|z|`-score (among verified records)**: `{worst_z:.4f}` (`{worst_pid}`)",
        f"- **Lowest MC acceptance rate**: `{min_acc[0]:.5f}` (`{min_acc[1]}`)",
        f"- **Verification Modes**: " + ", ".join(f"`{k}`: **{v}**" for k, v in sorted(by_mode.items())),
        f"- **Diagnostic Buckets**: " + ", ".join(f"`{k}`: **{v}**" for k, v in sorted(by_bucket.items())),
    ]
    if vrep:
        md.append(f"- **Last Full Lint Errors**: **{vrep.get('lint_error_count', 'N/A')}** | **Warnings**: **{vrep.get('lint_warning_count', 'N/A')}** | **Total MC Runtime**: **{vrep.get('elapsed_sec', 'N/A')}s**")
    md.append("\n## 2. Breakdown by Section\n")
    md.append("| Section | Slug | Families | Problems | Baseline | Edge/Mode | Trap | Twin |")
    md.append("| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for sec in range(1, 9):
        s_recs = [r for r in all_recs if r["section"] == sec]
        sb = Counter(r["bucket"] for r in s_recs)
        nf = len({r["generalization_id"] for r in s_recs})
        md.append(
            f"| {sec:02d} | `{SECTION_SLUGS[sec]}` | {nf} | {len(s_recs)} | "
            f"{sb['baseline']} | {sb['edge_mode']} | {sb['trap']} | {sb['twin']} |"
        )
    md.append("\n## 3. Breakdown by Generalization Family\n")
    md.append("| ID | Mode | Total | Baseline | Edge/Mode | Trap | Twin |")
    md.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: |")
    for gid in sorted(by_fam):
        f_recs = [r for r in all_recs if r["generalization_id"] == gid]
        fb = Counter(r["bucket"] for r in f_recs)
        md.append(
            f"| `{gid}` | `{f_recs[0]['verification_mode']}` | {len(f_recs)} | "
            f"{fb['baseline']} | {fb['edge_mode']} | {fb['trap']} | {fb['twin']} |"
        )
    md.append("")

    with open(OUT_REPORT, "w", encoding="utf-8") as f:
        f.write("\n".join(md))

    print(f"Merged {len(all_recs)} verified records -> {OUT_JSONL}")
    print(f"Wrote dataset report -> {OUT_REPORT}")
    print(f"Published evaluation dataset remains {PUBLISHED_JSONL}")


if __name__ == "__main__":
    main()
