#!/usr/bin/env python3
"""Stage 3 blind verification harness for MAST20004 problem dataset.

Executes:
  1. Static anti-MC AST audit on every problems/authors/sec_XX/SXX_GYY.py
     (proves zero imports/calls to simulations/, random, np.random, secrets, default_rng).
  2. Clean deterministic rebuild of section JSONL files via templates.author_lib.
  3. Schema, param_contracts, simulator validate_fn, quota_manifest, enum coverage,
     twin_of integrity, duplicate-param, duplicate-question, and LaTeX/working lint.
  4. Two-stage parallel blind Monte Carlo verification (200k -> 2M effective trials;
     25k -> 150k with halved eps for eps_band families) across CPU cores.
  5. Writes updated section JSONLs with populated `mc_check`, plus
     build/verification_report.json and build/failures.jsonl.

Pass `--problems data/problems.jsonl` to verify the published dataset without
rebuilding author modules or overwriting `data/problems.jsonl`.
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import multiprocessing as mp
import os
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import jsonschema

ROOT = str(Path(__file__).resolve().parents[1])
REPO_ROOT = str(Path(ROOT).parent)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from simulations.base import evaluate_check, validate_params
from simulations.registry import load_section_specs
from templates.author_lib import (
    SECTION_SLUGS,
    build_section_jsonl,
    check_working_structure,
    load_record_schema,
)

QUOTA_PATH = os.path.join(ROOT, "templates", "quota_manifest.json")
CONTRACTS_PATH = os.path.join(ROOT, "simulations", "param_contracts.json")
BUILD_DIR = os.path.join(ROOT, "build")
SECTION_DIR = os.path.join(BUILD_DIR, "sections")
REPORT_PATH = os.path.join(BUILD_DIR, "verification_report.json")
FAILURES_PATH = os.path.join(BUILD_DIR, "failures.jsonl")
DEFAULT_PROBLEMS = os.path.join(REPO_ROOT, "data", "problems.jsonl")

FORBIDDEN_AUTHOR_IMPORTS = frozenset(
    {"simulations", "random", "secrets", "numpy.random", "verify_simulations", "verify_problems"}
)
FORBIDDEN_AUTHOR_CALLS = frozenset(
    {"default_rng", "RandomState", "run_simulation", "evaluate_check", "eval", "exec"}
)


def ast_audit_author_file(py_path: str) -> list[str]:
    """Ensure author module never imports simulations or any RNG primitive."""
    errors: list[str] = []
    src = open(py_path, encoding="utf-8").read()
    tree = ast.parse(src, filename=py_path)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                if top in FORBIDDEN_AUTHOR_IMPORTS or alias.name in FORBIDDEN_AUTHOR_IMPORTS:
                    errors.append(f"{os.path.basename(py_path)}:{node.lineno}: forbidden import `{alias.name}`")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            top = mod.split(".")[0]
            if top in FORBIDDEN_AUTHOR_IMPORTS or mod in FORBIDDEN_AUTHOR_IMPORTS:
                errors.append(f"{os.path.basename(py_path)}:{node.lineno}: forbidden import from `{mod}`")
        elif isinstance(node, ast.Attribute):
            if node.attr == "random" and isinstance(node.value, ast.Name) and node.value.id in ("np", "numpy"):
                errors.append(f"{os.path.basename(py_path)}:{node.lineno}: forbidden `np.random` access")
            if node.attr in FORBIDDEN_AUTHOR_CALLS:
                errors.append(f"{os.path.basename(py_path)}:{node.lineno}: forbidden attribute `.{node.attr}`")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_AUTHOR_CALLS:
                errors.append(f"{os.path.basename(py_path)}:{node.lineno}: forbidden call `{node.func.id}()`")
    return errors


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _dollar_balance_ok(text: str) -> bool:
    """Rough balance check for unescaped $ signs (ignoring \\$)."""
    cleaned = re.sub(r"\\\$", "", text)
    # Remove $$ blocks first
    cleaned = cleaned.replace("$$", "")
    return cleaned.count("$") % 2 == 0


# Worker cache inside multiprocessing pool
_WORKER_SPECS: dict[str, Any] = {}


def _get_worker_spec(section: int, gen_id: str) -> Any:
    if gen_id not in _WORKER_SPECS:
        for spec in load_section_specs(section):
            _WORKER_SPECS[spec.gen_id] = spec
    return _WORKER_SPECS[gen_id]


def _mc_worker(task: tuple[dict[str, Any], float]) -> tuple[str, dict[str, Any], str | None]:
    rec, min_accept = task
    pid = rec["problem_id"]
    try:
        spec = _get_worker_spec(rec["section"], rec["generalization_id"])
        is_eps = "eps_band" in spec.method_flags
        # For eps_band continuous conditioning, accept_rate can be ~0.002-0.015 (handled by adaptive max_raw)
        eff_min_acc = 0.0005 if is_eps else min_accept
        chk = evaluate_check(
            spec,
            rec["params"],
            seed_prefix=f"prob:{pid}",
            answer_numeric=rec["answer_numeric"],
            answer_true_numeric=rec["answer_true_numeric"],
            approx_tol=rec["approx_tol"],
            min_accept_rate=eff_min_acc,
        )
        return pid, chk, None
    except Exception as exc:
        return pid, {}, f"{type(exc).__name__}: {exc}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Blind MC verification and lint for problem JSONLs.")
    scope = parser.add_mutually_exclusive_group(required=True)
    scope.add_argument("--all", action="store_true")
    scope.add_argument("--section", type=int, choices=range(1, 9))
    scope.add_argument("--family", help="Single generalization_id, e.g. S06-G04")
    parser.add_argument("--workers", type=int, default=4, help="Parallel CPU workers for MC")
    parser.add_argument("--no-mc", action="store_true", help="Skip Monte Carlo execution (lint & rebuild only)")
    parser.add_argument("--min-accept", type=float, default=0.015, help="Min accept_rate for discrete conditioning")
    parser.add_argument("--skip-quota", action="store_true", help="Skip quota count check (for partial debug)")
    parser.add_argument(
        "--problems",
        type=Path,
        help=f"Verify an existing JSONL instead of rebuilding authors (published file: {DEFAULT_PROBLEMS})",
    )
    args = parser.parse_args()

    if args.all:
        sections = list(range(1, 9))
        only_family = None
    elif args.section is not None:
        sections = [args.section]
        only_family = None
    else:
        only_family = args.family.strip()
        sec_num = int(only_family[1:3])
        sections = [sec_num]

    record_schema = load_record_schema()
    contracts = json.load(open(CONTRACTS_PATH, encoding="utf-8"))
    quota_data = json.load(open(QUOTA_PATH, encoding="utf-8")) if os.path.exists(QUOTA_PATH) else None

    t0 = time.perf_counter()
    lint_errors: list[str] = []
    lint_warnings: list[str] = []
    section_records: dict[int, list[dict[str, Any]]] = {}
    all_specs: dict[str, Any] = {}

    # Load specs first. Either rebuild from authors or read an existing dataset.
    for sec in sections:
        for spec in load_section_specs(sec):
            all_specs[spec.gen_id] = spec

    if args.problems is not None:
        problems_path = args.problems
        if not problems_path.is_file():
            print(f"ERROR: Cannot read problems file {problems_path}")
            sys.exit(1)
        loaded: dict[int, list[dict[str, Any]]] = {sec: [] for sec in sections}
        with problems_path.open(encoding="utf-8") as file:
            for line in file:
                if not line.strip():
                    continue
                rec = json.loads(line)
                sec = rec.get("section")
                if sec in loaded:
                    loaded[sec].append(rec)
        for sec in sections:
            section_records[sec] = loaded[sec]
    else:
        preserved_mc: dict[int, dict[str, Any]] = {}
        if only_family:
            for sec in sections:
                slug = SECTION_SLUGS[sec]
                out_path = os.path.join(SECTION_DIR, f"sec_{sec:02d}_{slug}.jsonl")
                existing_mc: dict[str, Any] = {}
                if os.path.exists(out_path):
                    with open(out_path, encoding="utf-8") as ef:
                        for line in ef:
                            if line.strip():
                                obj = json.loads(line)
                                if obj.get("mc_check") is not None:
                                    existing_mc[obj["problem_id"]] = obj["mc_check"]
                preserved_mc[sec] = existing_mc

        for sec in sections:
            sec_dir = os.path.join(ROOT, "problems", "authors", f"sec_{sec:02d}")
            if not os.path.isdir(sec_dir):
                lint_errors.append(f"Missing author directory: {sec_dir}")
                continue
            py_files = sorted(f for f in os.listdir(sec_dir) if re.fullmatch(rf"S{sec:02d}_G\d{{2}}\.py", f))
            for pf in py_files:
                lint_errors.extend(ast_audit_author_file(os.path.join(sec_dir, pf)))

            try:
                recs, _ = build_section_jsonl(sec)
                section_records[sec] = recs
            except Exception as exc:
                lint_errors.append(f"Section {sec:02d} build failed: {type(exc).__name__}: {exc}")

    # Lint all records
    all_records: list[dict[str, Any]] = []
    seen_pids: dict[str, dict[str, Any]] = {}
    seen_params: dict[tuple[str, str], str] = {}
    seen_questions: dict[str, str] = {}
    by_family: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for sec in sections:
        for rec in section_records.get(sec, []):
            pid = rec["problem_id"]
            gid = rec["generalization_id"]
            if only_family and gid != only_family:
                continue
            all_records.append(rec)
            by_family[gid].append(rec)

            try:
                jsonschema.validate(instance=rec, schema=record_schema)
            except jsonschema.ValidationError as exc:
                lint_errors.append(f"[{pid}] schema error: {exc.message}")

            if pid in seen_pids:
                lint_errors.append(f"[{pid}] duplicate problem_id")
            seen_pids[pid] = rec

            if gid not in all_specs:
                lint_errors.append(f"[{pid}] unknown generalization_id `{gid}`")
            else:
                try:
                    validate_params(all_specs[gid], rec["params"])
                except ValueError as exc:
                    lint_errors.append(f"[{pid}] simulator validate_fn failed: {exc}")

            pkey = (gid, _canonical_json(rec["params"]))
            if pkey in seen_params:
                lint_errors.append(f"[{pid}] duplicate params matching `{seen_params[pkey]}`")
            else:
                seen_params[pkey] = pid

            qnorm = re.sub(r"\s+", " ", rec["question"]).strip().lower()
            if qnorm in seen_questions:
                lint_errors.append(f"[{pid}] duplicate question text matching `{seen_questions[qnorm]}`")
            else:
                seen_questions[qnorm] = pid

            lint_errors.extend(check_working_structure(pid, rec["working"], rec["answer_numeric"]))
            if not _dollar_balance_ok(rec["question"]):
                lint_errors.append(f"[{pid}] unbalanced `$` delimiters in question")
            if not _dollar_balance_ok(rec["working"]):
                lint_errors.append(f"[{pid}] unbalanced `$` delimiters in working")

            # Approximation explicit wording check
            if rec["verification_mode"] == "Approximate (CLT)":
                ql = rec["question"].lower()
                if "central limit theorem" not in ql or "without continuity correction" not in ql:
                    lint_warnings.append(
                        f"[{pid}] CLT question should explicitly mention 'Central Limit Theorem' and 'without continuity correction'"
                    )
            elif rec["verification_mode"] == "Approximate (Poisson)":
                if "poisson approximation" not in rec["question"].lower():
                    lint_warnings.append(
                        f"[{pid}] Poisson approx question should explicitly mention 'Poisson approximation'"
                    )

            # Soft extreme-probability warning
            if rec["answer_numeric"] < 0.005 or rec["answer_numeric"] > 0.995:
                lint_warnings.append(
                    f"[{pid}] extreme answer_numeric={rec['answer_numeric']:.6f} (outside [0.005, 0.995])"
                )

    # Twin integrity check
    for rec in all_records:
        if rec["bucket"] == "twin":
            pid = rec["problem_id"]
            tgt = rec["twin_of"]
            if tgt not in seen_pids:
                lint_errors.append(f"[{pid}] twin_of `{tgt}` does not exist")
            else:
                partner = seen_pids[tgt]
                if partner["generalization_id"] != rec["generalization_id"]:
                    lint_errors.append(f"[{pid}] twin_of `{tgt}` is in different family")
                if sorted(partner["mode_tags"]) != sorted(rec["mode_tags"]):
                    lint_warnings.append(
                        f"[{pid}] twin_of `{tgt}` mode_tags differ: {rec['mode_tags']} vs {partner['mode_tags']}"
                    )

    # Quota & enum coverage checks
    if quota_data and not args.skip_quota:
        for sec in sections:
            for gid, qspec in quota_data["families"].items():
                if int(gid[1:3]) != sec:
                    continue
                if only_family and gid != only_family:
                    continue
                recs = by_family.get(gid, [])
                exp_total = qspec["total"]
                if len(recs) != exp_total:
                    lint_errors.append(f"[{gid}] expected {exp_total} problems per quota_manifest, found {len(recs)}")
                bcounts = Counter(r["bucket"] for r in recs)
                for bname, bval in qspec["buckets"].items():
                    if bcounts.get(bname, 0) != bval:
                        lint_errors.append(
                            f"[{gid}] bucket `{bname}`: expected {bval}, found {bcounts.get(bname, 0)}"
                        )
                # Primary enum coverage (from curated quota_manifest)
                for pname, vals in qspec.get("primary_enums", {}).items():
                    used = {r["params"].get(pname) for r in recs}
                    missing = [v for v in vals if v is not None and v not in used]
                    if missing:
                        lint_errors.append(f"[{gid}] primary enum `{pname}` missing from authored problems: {missing}")

    # Run blind two-stage Monte Carlo verification
    failures: list[dict[str, Any]] = []
    mc_results: dict[str, dict[str, Any]] = {}
    stage_b_count = 0
    max_abs_z = 0.0
    max_abs_z_pid = ""

    if not args.no_mc and all_records:
        tasks = [(rec, args.min_accept) for rec in all_records]
        if args.workers <= 1 or len(tasks) <= 2:
            outputs = [_mc_worker(t) for t in tasks]
        else:
            with mp.Pool(processes=min(args.workers, len(tasks))) as pool:
                outputs = pool.map(_mc_worker, tasks)

        for pid, chk, crash in outputs:
            rec = seen_pids[pid]
            if crash:
                failures.append({"problem_id": pid, "generalization_id": rec["generalization_id"], "crash": crash, "params": rec["params"], "answer_numeric": rec["answer_numeric"]})
                continue
            mc_results[pid] = chk
            rec["mc_check"] = chk
            if chk["stage"] == "B":
                stage_b_count += 1
            if chk["z_score"] is not None and abs(chk["z_score"]) > max_abs_z:
                max_abs_z = abs(chk["z_score"])
                max_abs_z_pid = pid
            if not chk["passed"]:
                failures.append({
                    "problem_id": pid,
                    "generalization_id": rec["generalization_id"],
                    "verification_mode": rec["verification_mode"],
                    "params": rec["params"],
                    "answer_exact": rec["answer_exact"],
                    "answer_numeric": rec["answer_numeric"],
                    "answer_true_numeric": rec["answer_true_numeric"],
                    "approx_tol": rec["approx_tol"],
                    "mc_check": chk,
                })

        os.makedirs(SECTION_DIR, exist_ok=True)
        os.makedirs(BUILD_DIR, exist_ok=True)

        # Write updated section JSONLs with populated mc_check.
        # Published --problems runs leave data/problems.jsonl unchanged.
        if args.problems is None:
            for sec in sections:
                if sec not in section_records:
                    continue
                slug = SECTION_SLUGS[sec]
                out_path = os.path.join(SECTION_DIR, f"sec_{sec:02d}_{slug}.jsonl")
                existing_mc = preserved_mc.get(sec, {}) if only_family else {}
                with open(out_path, "w", encoding="utf-8") as f:
                    for rec in section_records[sec]:
                        if rec["problem_id"] in mc_results:
                            rec["mc_check"] = mc_results[rec["problem_id"]]
                        elif only_family and rec["problem_id"] in existing_mc:
                            rec["mc_check"] = existing_mc[rec["problem_id"]]
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")

        # Write failures.jsonl
        with open(FAILURES_PATH, "w", encoding="utf-8") as f:
            for fl in failures:
                f.write(json.dumps(fl, ensure_ascii=False) + "\n")

    elapsed = time.perf_counter() - t0
    report = {
        "scope": "all" if args.all else (f"section_{args.section:02d}" if args.section else only_family),
        "total_checked": len(all_records),
        "lint_error_count": len(lint_errors),
        "lint_warning_count": len(lint_warnings),
        "mc_ran": not args.no_mc,
        "mc_passed": sum(1 for c in mc_results.values() if c.get("passed")),
        "mc_failed": len(failures),
        "stage_b_escalations": stage_b_count,
        "max_abs_z": round(max_abs_z, 4),
        "max_abs_z_problem": max_abs_z_pid,
        "elapsed_sec": round(elapsed, 2),
        "lint_errors": lint_errors,
        "lint_warnings": lint_warnings[:100],
        "failure_ids": [f["problem_id"] for f in failures],
    }
    if args.all:
        os.makedirs(BUILD_DIR, exist_ok=True)
        with open(REPORT_PATH, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)

    print(f"=== Problem Verification ({report['scope']}) ===")
    print(f"Checked: {report['total_checked']} problems | Lint errors: {len(lint_errors)} | Warnings: {len(lint_warnings)}")
    if not args.no_mc:
        print(f"MC Passed: {report['mc_passed']}/{report['total_checked']} | Failed: {len(failures)} | "
              f"Stage B escalations: {stage_b_count} | Max |z|: {report['max_abs_z']} ({max_abs_z_pid}) | Time: {elapsed:.1f}s")
    for e in lint_errors[:50]:
        print(f"  [LINT ERROR] {e}")
    if len(lint_errors) > 50:
        print(f"  ... and {len(lint_errors) - 50} more lint errors")
    for w in lint_warnings[:25]:
        print(f"  [WARN] {w}")
    if len(lint_warnings) > 25:
        print(f"  ... and {len(lint_warnings) - 25} more warnings")
    for fl in failures[:30]:
        if "crash" in fl:
            print(f"  [MC CRASH] {fl['problem_id']}: {fl['crash']}")
        else:
            c = fl["mc_check"]
            print(f"  [MC FAIL]  {fl['problem_id']}: ans={fl['answer_numeric']:.6f} est={c['estimate']:.6f} "
                  f"se={c['se']:.6f} stage={c['stage']} n_eff={c['n_eff']} ({c['reason']})")
    if len(failures) > 30:
        print(f"  ... and {len(failures) - 30} more MC failures (see {FAILURES_PATH})")

    sys.exit(0 if (not lint_errors and not failures) else 1)


if __name__ == "__main__":
    main()
