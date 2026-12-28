#!/usr/bin/env python3
"""Gate 1 automated verifier for all 73 MAST20004 Monte Carlo simulators.

Checks:
  1. Module importability & exact spec count/ID ordering (SXX-G01..SXX-GNN).
  2. AST non-circularity & determinism audit (no scipy/sympy/random imports,
     no analytical CDF/PMF/PDF/comb/erf/solve/eig calls, no unseeded np.random.*).
  3. JSON Schema validity (Draft-07) & metadata sanity.
  4. Determinism: identical seed_key -> bitwise-identical (estimate, hits, n_eff).
  5. Invalid-param rejection: every invalid_param_case raises ValueError.
  6. Enum coverage: every declared enum value appears in at least one AnchorCase
     (for enums with <= 12 options; except purely auxiliary operator variants if noted).
  7. Two-stage MC verification of every AnchorCase + speed monitoring.
"""

from __future__ import annotations

import argparse
import ast
import inspect
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import jsonschema

ROOT = str(Path(__file__).resolve().parents[1])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from simulations.base import (
    VALID_METHOD_FLAGS,
    VALID_VERIFICATION_MODES,
    evaluate_check,
    run_simulation,
    validate_params,
)
from simulations.registry import EXPECTED_COUNTS, SECTION_MODULES, load_section_specs

FORBIDDEN_IMPORTS = frozenset(
    {"scipy", "sympy", "random", "secrets", "statistics", "fractions"}
)
FORBIDDEN_ATTR_CALLS = frozenset(
    {
        "erf",
        "erfc",
        "lgamma",
        "gammainc",
        "gammaincc",
        "betainc",
        "comb",
        "perm",
        "factorial",
        "binom",
        "cdf",
        "sf",
        "pmf",
        "pdf",
        "ppf",
        "logpdf",
        "logpmf",
        "solve",
        "inv",
        "pinv",
        "matrix_power",
        "eig",
        "eigvals",
        "eigh",
        "convolve",
        "fft",
        "rfft",
    }
)
FORBIDDEN_BARE_CALLS = FORBIDDEN_ATTR_CALLS | frozenset({"eval", "exec", "gamma"})
# Allow rng.gamma(...) (primitive sampler), ban math.gamma(...)
RNG_ALLOWED_ATTRS = frozenset({"gamma"})


def ast_audit_module(module_path: str) -> list[str]:
    """Static AST check guaranteeing non-circularity and no unseeded randomness."""
    errors: list[str] = []
    src = open(module_path, encoding="utf-8").read()
    tree = ast.parse(src, filename=module_path)

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                if top in FORBIDDEN_IMPORTS:
                    errors.append(f"Line {node.lineno}: forbidden import `{alias.name}`")
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                top = node.module.split(".")[0]
                if top in FORBIDDEN_IMPORTS:
                    errors.append(f"Line {node.lineno}: forbidden import from `{node.module}`")
        elif isinstance(node, ast.Call):
            fn = node.func
            if isinstance(fn, ast.Name):
                if fn.id in FORBIDDEN_BARE_CALLS:
                    errors.append(f"Line {node.lineno}: forbidden call `{fn.id}()`")
            elif isinstance(fn, ast.Attribute):
                attr = fn.attr
                # Ban unseeded np.random.<anything> (except Generator/default_rng outside batch)
                if (
                    isinstance(fn.value, ast.Attribute)
                    and fn.value.attr == "random"
                    and isinstance(fn.value.value, ast.Name)
                    and fn.value.value.id in ("np", "numpy")
                ):
                    if attr not in ("Generator", "BitGenerator"):
                        errors.append(
                            f"Line {node.lineno}: unseeded `np.random.{attr}()` forbidden (use `rng`)"
                        )
                # Ban math.gamma / np.gamma / etc., while permitting rng.gamma
                if attr == "gamma":
                    if not (isinstance(fn.value, ast.Name) and "rng" in fn.value.id):
                        errors.append(
                            f"Line {node.lineno}: forbidden call `.gamma()` (only `rng.gamma()` allowed)"
                        )
                elif attr in FORBIDDEN_ATTR_CALLS:
                    errors.append(f"Line {node.lineno}: forbidden analytical call `.{attr}()`")
                # Ban rng.default_rng / creating new rngs inside batch functions
                if attr in ("default_rng", "RandomState"):
                    errors.append(f"Line {node.lineno}: do not create RNG inside sim module; use passed `rng`")
    return errors


def verify_section(section: int, fast: bool = False) -> dict[str, Any]:
    mod_name = SECTION_MODULES[section]
    mod_file = os.path.join(ROOT, *mod_name.split(".")) + ".py"
    errors: list[str] = []
    warnings: list[str] = []
    spec_reports: list[dict[str, Any]] = []

    if not os.path.exists(mod_file):
        return {
            "section": section,
            "module": mod_name,
            "passed": False,
            "errors": [f"Missing module file: {mod_file}"],
            "warnings": [],
            "specs": [],
        }

    # 1. AST audit
    errors.extend(ast_audit_module(mod_file))

    # 2. Load specs
    try:
        specs = load_section_specs(section)
    except Exception as exc:
        return {
            "section": section,
            "module": mod_name,
            "passed": False,
            "errors": errors + [f"Failed to import {mod_name}: {exc}"],
            "warnings": [],
            "specs": [],
        }

    expected_n = EXPECTED_COUNTS[section]
    if len(specs) != expected_n:
        errors.append(f"Expected {expected_n} specs in Section {section}, found {len(specs)}")

    for idx, spec in enumerate(specs):
        exp_id = f"S{section:02d}-G{idx + 1:02d}"
        s_errs: list[str] = []
        s_warns: list[str] = []

        if spec.gen_id != exp_id:
            s_errs.append(f"Expected gen_id `{exp_id}`, got `{spec.gen_id}`")
        if spec.section != section:
            s_errs.append(f"[{spec.gen_id}] section={spec.section}, expected {section}")
        if spec.verification_mode not in VALID_VERIFICATION_MODES:
            s_errs.append(f"[{spec.gen_id}] invalid verification_mode `{spec.verification_mode}`")
        bad_flags = set(spec.method_flags) - VALID_METHOD_FLAGS
        if bad_flags:
            s_errs.append(f"[{spec.gen_id}] unknown method_flags: {sorted(bad_flags)}")

        # Schema check
        try:
            jsonschema.Draft7Validator.check_schema(spec.param_schema)
        except Exception as exc:
            s_errs.append(f"[{spec.gen_id}] invalid JSON Schema: {exc}")
        if spec.param_schema.get("additionalProperties") is not False:
            s_errs.append(f"[{spec.gen_id}] param_schema must set additionalProperties=False")

        # Validate snake_case / non-keyword param names
        import keyword
        for pname in spec.param_schema.get("properties", {}):
            if not pname.isascii() or pname != pname.lower() or " " in pname or "-" in pname:
                s_errs.append(f"[{spec.gen_id}] param `{pname}` must be ASCII snake_case")
            if keyword.iskeyword(pname):
                s_errs.append(f"[{spec.gen_id}] param `{pname}` is a Python keyword")

        if not spec.anchor_tests:
            s_errs.append(f"[{spec.gen_id}] must have at least 1 AnchorCase")
        if not spec.invalid_param_cases:
            s_errs.append(f"[{spec.gen_id}] must have at least 1 invalid_param_case")

        # Enum coverage across anchor_tests
        props = spec.param_schema.get("properties", {})
        for pname, pdef in props.items():
            if isinstance(pdef, dict) and "enum" in pdef:
                vals = pdef["enum"]
                if len(vals) <= 12:
                    seen = {a.params.get(pname) for a in spec.anchor_tests}
                    missing = [v for v in vals if v is not None and v not in seen]
                    if missing:
                        # Operator enums with many aliases are warned; primary mode enums are errors
                        if pname in ("op", "op_e", "ineq", "cmp", "op_1", "op_2", "cond_op"):
                            s_warns.append(
                                f"[{spec.gen_id}] operator enum `{pname}` missing from anchors: {missing}"
                            )
                        else:
                            s_errs.append(
                                f"[{spec.gen_id}] enum `{pname}` values missing from anchor_tests: {missing}"
                            )

        # Invalid-param rejection
        for i_idx, bad_p in enumerate(spec.invalid_param_cases):
            try:
                validate_params(spec, bad_p)
                s_errs.append(
                    f"[{spec.gen_id}] invalid_param_cases[{i_idx}] did NOT raise ValueError: {bad_p}"
                )
            except ValueError:
                pass
            except Exception as exc:
                s_errs.append(
                    f"[{spec.gen_id}] invalid_param_cases[{i_idx}] raised {type(exc).__name__} instead of ValueError: {exc}"
                )

        # Determinism check on first anchor
        if spec.anchor_tests:
            a0 = spec.anchor_tests[0]
            try:
                r1 = run_simulation(spec, a0.params, seed_key=f"det:{spec.gen_id}", target_eff=5_000, max_raw=500_000, batch_size=min(20_000, spec.default_batch_size))
                r2 = run_simulation(spec, a0.params, seed_key=f"det:{spec.gen_id}", target_eff=5_000, max_raw=500_000, batch_size=min(20_000, spec.default_batch_size))
                if (r1.estimate, r1.hits, r1.n_eff) != (r2.estimate, r2.hits, r2.n_eff):
                    s_errs.append(f"[{spec.gen_id}] NON-DETERMINISTIC output for same seed!")
            except Exception as exc:
                s_errs.append(f"[{spec.gen_id}] determinism run failed on `{a0.name}`: {exc}")

        # Run all AnchorCases
        anchor_results = []
        is_eps = "eps_band" in spec.method_flags
        eff_a = (10_000 if is_eps else 50_000) if fast else None
        eff_b = (80_000 if is_eps else 500_000) if fast else None

        for a in spec.anchor_tests:
            if not (0.0 <= a.expected <= 1.0) or not math.isfinite(a.expected):
                s_errs.append(f"[{spec.gen_id}:{a.name}] expected={a.expected} outside [0, 1]")
                continue
            try:
                chk = evaluate_check(
                    spec,
                    a.params,
                    seed_prefix=f"anchor:{spec.gen_id}:{a.name}",
                    answer_numeric=a.expected,
                    answer_true_numeric=a.expected_true,
                    approx_tol=a.approx_tol,
                    stage_a_eff=eff_a,
                    stage_b_eff=eff_b,
                )
                anchor_results.append({"name": a.name, "expected": a.expected, **chk})
                if not chk["passed"]:
                    s_errs.append(
                        f"[{spec.gen_id}:{a.name}] FAIL expected={a.expected:.6f} "
                        f"est={chk['estimate']:.6f} se={chk['se']:.6f} "
                        f"n_eff={chk['n_eff']} stage={chk['stage']} ({chk['reason']})"
                    )
                if chk["elapsed_sec"] > 5.0 and chk["stage"] == "A":
                    s_warns.append(
                        f"[{spec.gen_id}:{a.name}] slow Stage A: {chk['elapsed_sec']:.2f}s (n_raw={chk['n_raw']})"
                    )
            except Exception as exc:
                s_errs.append(f"[{spec.gen_id}:{a.name}] CRASH: {type(exc).__name__}: {exc}")

        errors.extend(s_errs)
        warnings.extend(s_warns)
        spec_reports.append(
            {
                "gen_id": spec.gen_id,
                "anchors": len(spec.anchor_tests),
                "passed": not s_errs,
                "errors": s_errs,
                "warnings": s_warns,
                "results": anchor_results,
            }
        )

    return {
        "section": section,
        "module": mod_name,
        "passed": not errors,
        "errors": errors,
        "warnings": warnings,
        "specs": spec_reports,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify MAST20004 Monte Carlo simulators.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--section", type=int, choices=range(1, 9))
    group.add_argument("--all", action="store_true")
    parser.add_argument("--fast", action="store_true", help="Use smaller trial counts for rapid dev check")
    parser.add_argument("--json-out", help="Optional path to save JSON report")
    args = parser.parse_args()

    sections = list(range(1, 9)) if args.all else [args.section]
    all_reports = []
    total_errors = 0
    total_anchors = 0
    t0 = time.perf_counter()

    for sec in sections:
        rep = verify_section(sec, fast=args.fast)
        all_reports.append(rep)
        total_errors += len(rep["errors"])
        sec_anchors = sum(s["anchors"] for s in rep["specs"])
        total_anchors += sec_anchors
        status = "PASS" if rep["passed"] else f"FAIL ({len(rep['errors'])} errors)"
        print(f"Section {sec:02d} ({rep['module']}): {len(rep['specs'])}/{EXPECTED_COUNTS[sec]} specs | {sec_anchors} anchors | {status}")
        for e in rep["errors"]:
            print(f"  [ERROR] {e}")
        for w in rep["warnings"]:
            print(f"  [WARN]  {w}")

    elapsed = time.perf_counter() - t0
    print(f"\nTotal: {sum(len(r['specs']) for r in all_reports)} specs | {total_anchors} anchors | "
          f"{total_errors} errors | {elapsed:.1f}s")

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump({"elapsed_sec": elapsed, "total_errors": total_errors, "sections": all_reports}, f, indent=2)

    sys.exit(0 if total_errors == 0 else 1)


if __name__ == "__main__":
    main()
