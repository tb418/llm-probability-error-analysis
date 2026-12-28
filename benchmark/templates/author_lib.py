"""Shared pure-analytical problem builder used by every problems/authors/sec_XX/SXX_GYY.py.

IMPORTANT: This module intentionally NEVER imports `simulations` or any RNG library.
It reads ONLY `simulations/param_contracts.json` (parameter schemas & metadata) and
`templates/problem_record_schema.json` (record schema).
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
import re
import sys
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Any, Callable

import jsonschema

ROOT = str(Path(__file__).resolve().parents[1])
CONTRACTS_PATH = os.path.join(ROOT, "simulations", "param_contracts.json")
RECORD_SCHEMA_PATH = os.path.join(ROOT, "templates", "problem_record_schema.json")
SECTION_DIR = os.path.join(ROOT, "build", "sections")

REQUIRED_WORKING_HEADINGS: list[str] = [
    "**1. Setup & Random Variables**",
    "**2. Method & Formula**",
    "**3. Substitution & Derivation**",
    "**4. Exact Answer**",
    "**5. Numerical Evaluation**",
]

_CONTRACTS_CACHE: dict[str, Any] | None = None
_RECORD_SCHEMA_CACHE: dict[str, Any] | None = None


def load_contracts() -> dict[str, Any]:
    global _CONTRACTS_CACHE
    if _CONTRACTS_CACHE is None:
        with open(CONTRACTS_PATH, encoding="utf-8") as f:
            _CONTRACTS_CACHE = json.load(f)
    return _CONTRACTS_CACHE


def load_record_schema() -> dict[str, Any]:
    global _RECORD_SCHEMA_CACHE
    if _RECORD_SCHEMA_CACHE is None:
        with open(RECORD_SCHEMA_PATH, encoding="utf-8") as f:
            _RECORD_SCHEMA_CACHE = json.load(f)
    return _RECORD_SCHEMA_CACHE


def check_working_structure(problem_id: str, working: str, answer_numeric: float) -> list[str]:
    """Verify the 5 mandatory headings appear in order and Step 5 matches answer_numeric."""
    errs: list[str] = []
    positions: list[int] = []
    for h in REQUIRED_WORKING_HEADINGS:
        pos = working.find(h)
        if pos == -1:
            errs.append(f"[{problem_id}] missing working heading: {h}")
        else:
            positions.append(pos)
    if len(positions) == len(REQUIRED_WORKING_HEADINGS) and positions != sorted(positions):
        errs.append(f"[{problem_id}] working headings are out of order")

    if positions and len(positions) == len(REQUIRED_WORKING_HEADINGS):
        step5 = working[positions[-1]:]
        decimals = re.findall(r"(?<![.\d])(?:0\.\d{4,}|1\.0{4,})(?![.\d])", step5)
        if not decimals:
            errs.append(
                f"[{problem_id}] Step 5 of working must contain a 4+ decimal probability "
                f"(expected near {answer_numeric:.6f})"
            )
        else:
            matched = any(abs(float(d) - answer_numeric) <= 5e-5 for d in decimals)
            if not matched:
                errs.append(
                    f"[{problem_id}] Step 5 decimals {decimals} do not match "
                    f"answer_numeric={answer_numeric:.6f} (tol 5e-5)"
                )

    # Check balanced LaTeX \begin{...} / \end{...}
    begins = re.findall(r"\\begin\{([^}]+)\}", working)
    ends = re.findall(r"\\end\{([^}]+)\}", working)
    if begins != ends:
        errs.append(f"[{problem_id}] mismatched LaTeX environments in working: {begins} vs {ends}")
    return errs


class ProblemBuilder:
    """Collects and strictly validates analytically computed problems for one SXX-GYY family."""

    def __init__(self, gen_id: str) -> None:
        contracts = load_contracts()
        if gen_id not in contracts["families"]:
            raise ValueError(f"Unknown generalization_id `{gen_id}` in param_contracts.json")
        self.meta = contracts["families"][gen_id]
        self.gen_id = gen_id
        self.section = int(self.meta["section"])
        self.verification_mode = str(self.meta["verification_mode"])
        self.param_schema = self.meta["param_schema"]
        self.records: list[dict[str, Any]] = []
        self._seen_ids: set[str] = set()

    def add(
        self,
        index: int,
        *,
        bucket: str,
        question: str,
        working: str,
        params: dict[str, Any],
        answer_exact: str,
        compute_fn: Callable[[], float],
        mode_tags: list[str],
        twin_of: str | None = None,
        trap_tag: str | None = None,
        true_compute_fn: Callable[[], float] | None = None,
        approx_tol: float | None = None,
    ) -> dict[str, Any]:
        if not isinstance(index, int) or index < 1 or index > 999:
            raise ValueError(f"[{self.gen_id}] index must be int in 1..999, got {index}")
        pid = f"{self.gen_id}-{index:03d}"
        if pid in self._seen_ids:
            raise ValueError(f"Duplicate problem_id: {pid}")
        self._seen_ids.add(pid)

        # Strip outer whitespace uniformly
        q_clean = question.strip()
        w_clean = working.strip()
        ae_clean = answer_exact.strip()

        # Catch accidental non-raw-string LaTeX escapes like "\frac" -> \x0c, "\binom" -> \x08, "\text" -> \t, "\right" -> \r, "\alpha" -> \x07
        for field_name, val_str in (("question", q_clean), ("working", w_clean), ("answer_exact", ae_clean)):
            bad_ctrl = [repr(ch) for ch in ("\x07", "\x08", "\x0b", "\x0c", "\x0d", "\t") if ch in val_str]
            if bad_ctrl:
                raise ValueError(
                    f"[{pid}] `{field_name}` contains raw control char(s) {bad_ctrl} — "
                    f"likely a missing `r\"...\"` raw string prefix before LaTeX (e.g. \\frac, \\text, \\binom, \\right, \\alpha)!"
                )

        # Check params against exported param_contracts.json
        try:
            jsonschema.validate(instance=params, schema=self.param_schema)
        except jsonschema.ValidationError as exc:
            raise ValueError(f"[{pid}] params violate param_contracts.json: {exc.message}") from exc

        # Analytical evaluation
        ans = float(compute_fn())
        if not math.isfinite(ans) or not (-1e-12 <= ans <= 1.0 + 1e-12):
            raise ValueError(f"[{pid}] compute_fn() returned invalid probability: {ans}")
        ans = min(1.0, max(0.0, ans))

        ans_true: float | None = None
        if self.verification_mode == "Exact":
            if true_compute_fn is not None:
                raise ValueError(f"[{pid}] Exact family must not set true_compute_fn")
            if approx_tol is not None:
                raise ValueError(f"[{pid}] Exact family must not set approx_tol")
        else:
            if approx_tol is None:
                raise ValueError(f"[{pid}] Approximate family MUST specify approx_tol")
            if true_compute_fn is not None:
                ans_true = float(true_compute_fn())
                if not math.isfinite(ans_true) or not (-1e-12 <= ans_true <= 1.0 + 1e-12):
                    raise ValueError(f"[{pid}] true_compute_fn() returned invalid probability: {ans_true}")
                ans_true = min(1.0, max(0.0, ans_true))
                if abs(ans - ans_true) > approx_tol:
                    raise ValueError(
                        f"[{pid}] |approx ({ans:.6f}) - true ({ans_true:.6f})| = "
                        f"{abs(ans - ans_true):.6f} > approx_tol ({approx_tol})"
                    )

        # Twin / trap field sanity
        if bucket == "twin" and not twin_of:
            raise ValueError(f"[{pid}] bucket='twin' requires twin_of='<SXX-GYY-NNN>'")
        if bucket != "twin" and twin_of is not None:
            raise ValueError(f"[{pid}] twin_of must be None unless bucket='twin'")
        if bucket == "trap" and not trap_tag:
            raise ValueError(f"[{pid}] bucket='trap' requires a descriptive trap_tag")

        # Validate working template and Step 5 decimal consistency
        w_errs = check_working_structure(pid, w_clean, ans)
        if w_errs:
            raise ValueError("; ".join(w_errs))

        record: dict[str, Any] = {
            "problem_id": pid,
            "section": self.section,
            "generalization_id": self.gen_id,
            "verification_mode": self.verification_mode,
            "bucket": bucket,
            "twin_of": twin_of,
            "trap_tag": trap_tag,
            "mode_tags": list(mode_tags),
            "params": params,
            "question": q_clean,
            "answer_exact": ae_clean,
            "answer_numeric": ans,
            "answer_true_numeric": ans_true,
            "approx_tol": float(approx_tol) if approx_tol is not None else None,
            "working": w_clean,
            "mc_check": None,
        }

        try:
            jsonschema.validate(instance=record, schema=load_record_schema())
        except jsonschema.ValidationError as exc:
            raise ValueError(f"[{pid}] record schema violation: {exc.message}") from exc

        self.records.append(record)
        return record

    def build_list(self) -> list[dict[str, Any]]:
        return sorted(self.records, key=lambda r: r["problem_id"])


def fmt_p(val: float) -> str:
    """Format a probability for Step 5 of working using half-up rounding.

    Matches the evaluation grader: 6 decimal places, then 4 decimal places.
    """
    number = Decimal(str(val))
    six = number.quantize(Decimal("0.000001"), rounding=ROUND_HALF_UP)
    four = number.quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP)
    return f"${six:.6f}$ (or ${four:.4f}$ to 4 decimal places)"


SECTION_SLUGS: dict[int, str] = {
    1: "axioms",
    2: "conditional_independence",
    3: "random_variables",
    4: "special_discrete",
    5: "special_continuous",
    6: "bivariate",
    7: "generating_functions_limits",
    8: "stochastic_processes",
}


def load_family_records(py_path: str) -> list[dict[str, Any]]:
    mod_name = "author_" + os.path.splitext(os.path.basename(py_path))[0]
    spec = importlib.util.spec_from_file_location(mod_name, py_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load module from {py_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    build_fn = getattr(mod, "build", None)
    if not callable(build_fn):
        raise RuntimeError(f"{py_path} must define callable build() -> list[dict]")
    return list(build_fn())


def build_section_jsonl(section: int) -> tuple[list[dict[str, Any]], str]:
    slug = SECTION_SLUGS[section]
    sec_dir = os.path.join(ROOT, "problems", "authors", f"sec_{section:02d}")
    files = sorted(
        f for f in os.listdir(sec_dir) if re.fullmatch(rf"S{section:02d}_G\d{{2}}\.py", f)
    )
    all_recs: list[dict[str, Any]] = []
    seen: set[str] = set()
    for fname in files:
        recs = load_family_records(os.path.join(sec_dir, fname))
        for r in recs:
            if r["problem_id"] in seen:
                raise ValueError(f"Duplicate problem_id across section {section}: {r['problem_id']}")
            seen.add(r["problem_id"])
            all_recs.append(r)
    all_recs.sort(key=lambda r: r["problem_id"])
    os.makedirs(SECTION_DIR, exist_ok=True)
    out_path = os.path.join(SECTION_DIR, f"sec_{section:02d}_{slug}.jsonl")
    with open(out_path, "w", encoding="utf-8") as f:
        for r in all_recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return all_recs, out_path
