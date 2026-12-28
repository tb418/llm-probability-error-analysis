"""Section 06: Bivariate Random Variables — Monte Carlo Simulators (S06-G01..S06-G12)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from simulations.base import (
    AnchorCase,
    SimulatorSpec,
    compare_op,
    eps_band_mask,
    rejection_sample_1d,
    rejection_sample_2d,
    sample_categorical_batch,
)


def _is_strictly_increasing_int(seq: list[int]) -> bool:
    if len(seq) < 2:
        return False
    for i in range(len(seq) - 1):
        if seq[i] >= seq[i + 1]:
            return False
    return True


# ---------------------------------------------------------------------------
# S06-G01: Discrete Bivariate Joint PMF, CDF Table, Conditionals & Event Inequalities
# ---------------------------------------------------------------------------

S06_G01_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["spec_mode", "x_grid", "y_grid", "event_mode", "cond_mode"],
    "properties": {
        "spec_mode": {
            "type": "string",
            "enum": ["pmf_kernel", "cdf_table"],
            "description": "Joint law specification mode (symbol: spec_mode).",
        },
        "x_grid": {
            "type": "array",
            "items": {"type": "integer"},
            "minItems": 2,
            "description": "Strictly increasing integer support for X (symbol: \\mathcal{X}). MC-safe: length 2..8.",
        },
        "y_grid": {
            "type": "array",
            "items": {"type": "integer"},
            "minItems": 2,
            "description": "Strictly increasing integer support for Y (symbol: \\mathcal{Y}). MC-safe: length 2..8.",
        },
        "kernel_matrix": {
            "type": ["array", "null"],
            "items": {"type": "array", "items": {"type": "number", "minimum": 0.0}},
            "description": "Unnormalized nonnegative PMF kernel K (symbol: K) when spec_mode='pmf_kernel'.",
        },
        "cdf_matrix": {
            "type": ["array", "null"],
            "items": {
                "type": "array",
                "items": {"type": "number", "minimum": 0.0, "maximum": 1.0},
            },
            "description": "Valid joint CDF table F (symbol: F) when spec_mode='cdf_table'.",
        },
        "event_mode": {
            "type": "string",
            "enum": ["linear", "rectangle", "product_vs_indep"],
            "description": "Target event type (symbol: event_mode).",
        },
        "a": {
            "type": ["number", "null"],
            "description": "Coefficient of X in linear event (symbol: a).",
        },
        "b": {
            "type": ["number", "null"],
            "description": "Coefficient of Y in linear event (symbol: b).",
        },
        "op_e": {
            "type": ["string", "null"],
            "enum": ["lt", "le", "eq", "ge", "gt", None],
            "description": "Comparison operator for linear event (symbol: op_E).",
        },
        "t": {
            "type": ["number", "null"],
            "description": "Threshold for linear event (symbol: t).",
        },
        "x_lo": {
            "type": ["number", "null"],
            "description": "Lower exclusive bound on X for rectangle event (symbol: x_lo).",
        },
        "x_hi": {
            "type": ["number", "null"],
            "description": "Upper inclusive bound on X for rectangle event (symbol: x_hi).",
        },
        "y_lo": {
            "type": ["number", "null"],
            "description": "Lower exclusive bound on Y for rectangle event (symbol: y_lo).",
        },
        "y_hi": {
            "type": ["number", "null"],
            "description": "Upper inclusive bound on Y for rectangle event (symbol: y_hi).",
        },
        "e_x": {
            "type": ["number", "null"],
            "description": "Fixed analytical E[X] threshold for product_vs_indep (symbol: E_X).",
        },
        "e_y": {
            "type": ["number", "null"],
            "description": "Fixed analytical E[Y] threshold for product_vs_indep (symbol: E_Y).",
        },
        "cond_mode": {
            "type": "string",
            "enum": ["none", "Y_eq", "linear_cond"],
            "description": "Conditioning event mode (symbol: cond_mode).",
        },
        "y0": {
            "type": ["integer", "null"],
            "description": "Conditioned value of Y when cond_mode='Y_eq' (symbol: y_0).",
        },
        "a_c": {
            "type": ["number", "null"],
            "description": "Coefficient of X in linear_cond (symbol: a_C).",
        },
        "b_c": {
            "type": ["number", "null"],
            "description": "Coefficient of Y in linear_cond (symbol: b_C).",
        },
        "t_c": {
            "type": ["number", "null"],
            "description": "Upper bound in linear_cond a_C*X + b_C*Y <= t_C (symbol: t_C).",
        },
    },
}


def _extract_g01_probs(params: dict[str, Any]) -> np.ndarray:
    mx = len(params["x_grid"])
    my = len(params["y_grid"])
    if params["spec_mode"] == "pmf_kernel":
        k_mat = np.asarray(params["kernel_matrix"], dtype=np.float64)
        total = float(k_mat.sum())
        return k_mat / total
    f_mat = np.asarray(params["cdf_matrix"], dtype=np.float64)
    p = np.zeros((mx, my), dtype=np.float64)
    p[0, 0] = f_mat[0, 0]
    p[1:, 0] = f_mat[1:, 0] - f_mat[:-1, 0]
    p[0, 1:] = f_mat[0, 1:] - f_mat[0, :-1]
    p[1:, 1:] = f_mat[1:, 1:] - f_mat[:-1, 1:] - f_mat[1:, :-1] + f_mat[:-1, :-1]
    return p


def validate_s06_g01(params: dict[str, Any]) -> None:
    xg = params["x_grid"]
    yg = params["y_grid"]
    if not _is_strictly_increasing_int(xg):
        raise ValueError("x_grid must be strictly increasing integers")
    if not _is_strictly_increasing_int(yg):
        raise ValueError("y_grid must be strictly increasing integers")
    mx, my = len(xg), len(yg)

    if params["spec_mode"] == "pmf_kernel":
        km = params.get("kernel_matrix")
        if km is None or len(km) != mx or any(len(row) != my for row in km):
            raise ValueError(f"kernel_matrix must have shape ({mx}, {my})")
        arr = np.asarray(km, dtype=np.float64)
        if np.any(arr < 0.0) or float(arr.sum()) <= 0.0:
            raise ValueError("kernel_matrix entries must be >= 0 with positive sum")
    else:
        fm = params.get("cdf_matrix")
        if fm is None or len(fm) != mx or any(len(row) != my for row in fm):
            raise ValueError(f"cdf_matrix must have shape ({mx}, {my})")
        arr = np.asarray(fm, dtype=np.float64)
        if abs(float(arr[-1, -1]) - 1.0) > 1e-6:
            raise ValueError(f"cdf_matrix[-1][-1] must be 1.0, got {arr[-1, -1]}")
        p_mat = _extract_g01_probs(params)
        if np.any(p_mat < -1e-9):
            raise ValueError("cdf_matrix has negative rectangle mass")

    p_mat = _extract_g01_probs(params)
    ev = params["event_mode"]
    if ev == "linear":
        a, b, op_e, t = params.get("a"), params.get("b"), params.get("op_e"), params.get("t")
        if a is None or b is None or op_e is None or t is None:
            raise ValueError("linear event_mode requires a, b, op_e, t")
        if a == 0.0 and b == 0.0:
            raise ValueError("(a, b) cannot both be 0")
    elif ev == "rectangle":
        x_lo, x_hi = params.get("x_lo"), params.get("x_hi")
        y_lo, y_hi = params.get("y_lo"), params.get("y_hi")
        if x_lo is None or x_hi is None or y_lo is None or y_hi is None:
            raise ValueError("rectangle event_mode requires x_lo, x_hi, y_lo, y_hi")
        if x_lo >= x_hi or y_lo >= y_hi:
            raise ValueError("rectangle bounds must satisfy x_lo < x_hi and y_lo < y_hi")
    elif ev == "product_vs_indep":
        if params.get("e_x") is None or params.get("e_y") is None:
            raise ValueError("product_vs_indep requires e_x and e_y")

    cm = params["cond_mode"]
    if cm == "Y_eq":
        y0 = params.get("y0")
        if y0 is None or y0 not in yg:
            raise ValueError(f"y0 ({y0}) must be in y_grid")
        j = yg.index(y0)
        if float(p_mat[:, j].sum()) <= 0.0:
            raise ValueError("Conditioning event Y == y0 has zero probability")
    elif cm == "linear_cond":
        a_c, b_c, t_c = params.get("a_c"), params.get("b_c"), params.get("t_c")
        if a_c is None or b_c is None or t_c is None:
            raise ValueError("linear_cond requires a_c, b_c, t_c")
        if a_c == 0.0 and b_c == 0.0:
            raise ValueError("(a_c, b_c) cannot both be 0")
        xg_arr = np.asarray(xg, dtype=np.float64)[:, None]
        yg_arr = np.asarray(yg, dtype=np.float64)[None, :]
        c_mask = (a_c * xg_arr + b_c * yg_arr) <= t_c
        if float(p_mat[c_mask].sum()) <= 0.0:
            raise ValueError("linear_cond event has zero probability")


def batch_s06_g01(
    params: dict[str, Any], batch_size: int, rng: np.random.Generator
) -> tuple[int, int]:
    xg = np.asarray(params["x_grid"], dtype=np.int64)
    yg = np.asarray(params["y_grid"], dtype=np.int64)
    my = yg.size
    p_mat = np.maximum(_extract_g01_probs(params), 0.0)
    p_flat = p_mat.ravel()
    p_flat = p_flat / p_flat.sum()

    idx = sample_categorical_batch(p_flat, batch_size, rng)
    x = xg[idx // my]
    y = yg[idx % my]

    cm = params["cond_mode"]
    if cm == "none":
        c_mask = np.ones(batch_size, dtype=bool)
    elif cm == "Y_eq":
        c_mask = y == params["y0"]
    else:
        c_mask = (params["a_c"] * x + params["b_c"] * y) <= params["t_c"]

    ev = params["event_mode"]
    if ev == "linear":
        vals = params["a"] * x + params["b"] * y
        e_mask = compare_op(vals, params["op_e"], params["t"])
    elif ev == "rectangle":
        e_mask = (
            (x > params["x_lo"])
            & (x <= params["x_hi"])
            & (y > params["y_lo"])
            & (y <= params["y_hi"])
        )
    else:
        e_mask = (x * y) > (params["e_x"] * params["e_y"])

    valid = int(c_mask.sum())
    hits = int((e_mask & c_mask).sum())
    return hits, valid


S06_G01_SPEC = SimulatorSpec(
    gen_id="S06-G01",
    section=6,
    title="Discrete Bivariate Joint PMF, CDF Table, Conditionals & Event Inequalities",
    verification_mode="Exact",
    param_schema=S06_G01_SCHEMA,
    validate_fn=validate_s06_g01,
    batch_fn=batch_s06_g01,
    method_flags=["conditional"],
    anchor_tests=[
        AnchorCase(
            name="q135c_pmf_kernel_linear_ge_Y_eq",
            params={
                "spec_mode": "pmf_kernel",
                "x_grid": [1, 2, 3],
                "y_grid": [1, 2],
                "kernel_matrix": [[2, 3], [3, 4], [4, 5]],
                "event_mode": "linear",
                "a": 1,
                "b": 0,
                "op_e": "ge",
                "t": 2,
                "cond_mode": "Y_eq",
                "y0": 1,
            },
            expected=0.7777777777777778,  # 7/9
        ),
        AnchorCase(
            name="q135c_op_lt",
            params={
                "spec_mode": "pmf_kernel",
                "x_grid": [1, 2, 3],
                "y_grid": [1, 2],
                "kernel_matrix": [[2, 3], [3, 4], [4, 5]],
                "event_mode": "linear",
                "a": 1,
                "b": 0,
                "op_e": "lt",
                "t": 2,
                "cond_mode": "Y_eq",
                "y0": 1,
            },
            expected=0.2222222222222222,  # 2/9
        ),
        AnchorCase(
            name="q135c_op_le",
            params={
                "spec_mode": "pmf_kernel",
                "x_grid": [1, 2, 3],
                "y_grid": [1, 2],
                "kernel_matrix": [[2, 3], [3, 4], [4, 5]],
                "event_mode": "linear",
                "a": 1,
                "b": 0,
                "op_e": "le",
                "t": 2,
                "cond_mode": "Y_eq",
                "y0": 1,
            },
            expected=0.5555555555555556,  # 5/9
        ),
        AnchorCase(
            name="q135c_op_eq",
            params={
                "spec_mode": "pmf_kernel",
                "x_grid": [1, 2, 3],
                "y_grid": [1, 2],
                "kernel_matrix": [[2, 3], [3, 4], [4, 5]],
                "event_mode": "linear",
                "a": 1,
                "b": 0,
                "op_e": "eq",
                "t": 2,
                "cond_mode": "Y_eq",
                "y0": 1,
            },
            expected=0.3333333333333333,  # 3/9
        ),
        AnchorCase(
            name="q135c_op_gt",
            params={
                "spec_mode": "pmf_kernel",
                "x_grid": [1, 2, 3],
                "y_grid": [1, 2],
                "kernel_matrix": [[2, 3], [3, 4], [4, 5]],
                "event_mode": "linear",
                "a": 1,
                "b": 0,
                "op_e": "gt",
                "t": 2,
                "cond_mode": "Y_eq",
                "y0": 1,
            },
            expected=0.4444444444444444,  # 4/9
        ),
        AnchorCase(
            name="cdf_table_rectangle_none",
            params={
                "spec_mode": "cdf_table",
                "x_grid": [1, 2],
                "y_grid": [1, 2],
                "cdf_matrix": [[0.1, 0.3], [0.4, 1.0]],
                "event_mode": "rectangle",
                "x_lo": 0.5,
                "x_hi": 1.5,
                "y_lo": 0.5,
                "y_hi": 2.5,
                "cond_mode": "none",
            },
            expected=0.3,
        ),
        AnchorCase(
            name="product_vs_indep_linear_cond",
            params={
                "spec_mode": "pmf_kernel",
                "x_grid": [1, 2],
                "y_grid": [1, 2],
                "kernel_matrix": [[1, 2], [3, 4]],
                "event_mode": "product_vs_indep",
                "e_x": 1.7,
                "e_y": 1.6,
                "cond_mode": "linear_cond",
                "a_c": -1,
                "b_c": -1,
                "t_c": -3,
            },
            expected=0.4444444444444444,  # 4/9
        ),
    ],
    invalid_param_cases=[
        {
            "spec_mode": "pmf_kernel",
            "x_grid": [2, 1],
            "y_grid": [1, 2],
            "kernel_matrix": [[1, 1], [1, 1]],
            "event_mode": "linear",
            "a": 1,
            "b": 0,
            "op_e": "ge",
            "t": 1,
            "cond_mode": "none",
        },
        {
            "spec_mode": "cdf_table",
            "x_grid": [1, 2],
            "y_grid": [1, 2],
            "cdf_matrix": [[0.4, 0.3], [0.5, 1.0]],
            "event_mode": "rectangle",
            "x_lo": 0.5,
            "x_hi": 1.5,
            "y_lo": 0.5,
            "y_hi": 2.5,
            "cond_mode": "none",
        },
    ],
)


# ---------------------------------------------------------------------------
# S06-G02: Multivariate Hypergeometric Sampling Without Replacement
# ---------------------------------------------------------------------------

S06_G02_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["pop_n", "d1", "d2", "n", "a", "b", "op_e", "t", "cond_mode"],
    "properties": {
        "pop_n": {
            "type": "integer",
            "minimum": 3,
            "maximum": 200,
            "description": "Total population size (symbol: N). MC-safe: 15..100.",
        },
        "d1": {
            "type": "integer",
            "minimum": 1,
            "description": "Count of Type 1 items (symbol: D_1).",
        },
        "d2": {
            "type": "integer",
            "minimum": 1,
            "description": "Count of Type 2 items (symbol: D_2).",
        },
        "n": {
            "type": "integer",
            "minimum": 1,
            "description": "Sample size drawn without replacement (symbol: n).",
        },
        "a": {
            "type": "number",
            "description": "Coefficient of X in a*X + b*Y op_E t (symbol: a).",
        },
        "b": {
            "type": "number",
            "description": "Coefficient of Y in a*X + b*Y op_E t (symbol: b).",
        },
        "op_e": {
            "type": "string",
            "enum": ["lt", "le", "eq", "ge", "gt"],
            "description": "Comparison operator (symbol: op_E).",
        },
        "t": {
            "type": "number",
            "description": "Threshold value (symbol: t).",
        },
        "cond_mode": {
            "type": "string",
            "enum": ["none", "Y_eq", "sum_le"],
            "description": "Conditioning mode (symbol: cond_mode).",
        },
        "y0": {
            "type": ["integer", "null"],
            "minimum": 0,
            "description": "Conditioned value of Y when cond_mode='Y_eq' (symbol: y_0).",
        },
        "m": {
            "type": ["integer", "null"],
            "minimum": 0,
            "description": "Upper bound on X + Y when cond_mode='sum_le' (symbol: m).",
        },
    },
}


def validate_s06_g02(params: dict[str, Any]) -> None:
    pop_n, d1, d2, n = params["pop_n"], params["d1"], params["d2"], params["n"]
    if d1 + d2 > pop_n:
        raise ValueError("d1 + d2 must be <= pop_n")
    if n > pop_n:
        raise ValueError("n must be <= pop_n")
    if params["a"] == 0.0 and params["b"] == 0.0:
        raise ValueError("(a, b) cannot both be 0")
    cm = params["cond_mode"]
    if cm == "Y_eq":
        y0 = params.get("y0")
        y_lo = max(0, n - (pop_n - d2))
        y_hi = min(n, d2)
        if y0 is None or y0 < y_lo or y0 > y_hi:
            raise ValueError(f"y0 must satisfy {y_lo} <= y0 <= {y_hi}, got {y0}")
    elif cm == "sum_le":
        m = params.get("m")
        m_lo = max(0, n - (pop_n - d1 - d2))
        if m is None or m < m_lo or m > n:
            raise ValueError(f"m must satisfy {m_lo} <= m <= {n}, got {m}")


def batch_s06_g02(
    params: dict[str, Any], batch_size: int, rng: np.random.Generator
) -> tuple[int, int]:
    pop_n, d1, d2, n = params["pop_n"], params["d1"], params["d2"], params["n"]
    # Literal without-replacement draw from population of size pop_n
    pop = np.empty(pop_n, dtype=np.int8)
    pop[:d1] = 1
    pop[d1 : d1 + d2] = 2
    pop[d1 + d2 :] = 3

    scores = rng.random((batch_size, pop_n))
    if n == pop_n:
        x = np.full(batch_size, d1, dtype=np.int64)
        y = np.full(batch_size, d2, dtype=np.int64)
    else:
        chosen_idx = np.argpartition(scores, n - 1, axis=1)[:, :n]
        drawn = pop[chosen_idx]
        x = (drawn == 1).sum(axis=1)
        y = (drawn == 2).sum(axis=1)

    cm = params["cond_mode"]
    if cm == "none":
        c_mask = np.ones(batch_size, dtype=bool)
    elif cm == "Y_eq":
        c_mask = y == params["y0"]
    else:
        c_mask = (x + y) <= params["m"]

    vals = params["a"] * x + params["b"] * y
    e_mask = compare_op(vals, params["op_e"], params["t"])
    return int((e_mask & c_mask).sum()), int(c_mask.sum())


S06_G02_SPEC = SimulatorSpec(
    gen_id="S06-G02",
    section=6,
    title="Multivariate Hypergeometric Sampling Without Replacement",
    verification_mode="Exact",
    param_schema=S06_G02_SCHEMA,
    validate_fn=validate_s06_g02,
    batch_fn=batch_s06_g02,
    method_flags=["conditional"],
    anchor_tests=[
        AnchorCase(
            name="q137b_deck_ge_none",
            params={
                "pop_n": 52,
                "d1": 13,
                "d2": 13,
                "n": 7,
                "a": 1,
                "b": -1,
                "op_e": "ge",
                "t": 0,
                "cond_mode": "none",
            },
            expected=0.6110730416125747,  # 3144313 / 5145560
        ),
        AnchorCase(
            name="y_eq_cond_ge",
            params={
                "pop_n": 20,
                "d1": 6,
                "d2": 5,
                "n": 5,
                "a": 1,
                "b": 0,
                "op_e": "ge",
                "t": 2,
                "cond_mode": "Y_eq",
                "y0": 1,
            },
            expected=0.5384615384615384,
        ),
        AnchorCase(
            name="sum_le_cond_lt",
            params={
                "pop_n": 20,
                "d1": 6,
                "d2": 5,
                "n": 5,
                "a": 1,
                "b": 0,
                "op_e": "lt",
                "t": 2,
                "cond_mode": "sum_le",
                "m": 3,
            },
            expected=0.6123260437375746,
        ),
        AnchorCase(
            name="op_eq",
            params={
                "pop_n": 20,
                "d1": 6,
                "d2": 5,
                "n": 5,
                "a": 1,
                "b": 0,
                "op_e": "eq",
                "t": 2,
                "cond_mode": "none",
            },
            expected=0.3521671826625387,
        ),
        AnchorCase(
            name="op_le",
            params={
                "pop_n": 20,
                "d1": 6,
                "d2": 5,
                "n": 5,
                "a": 1,
                "b": 0,
                "op_e": "le",
                "t": 2,
                "cond_mode": "none",
            },
            expected=0.8686790505675954,
        ),
        AnchorCase(
            name="op_gt",
            params={
                "pop_n": 20,
                "d1": 6,
                "d2": 5,
                "n": 5,
                "a": 1,
                "b": 0,
                "op_e": "gt",
                "t": 2,
                "cond_mode": "none",
            },
            expected=0.13132094943240458,
        ),
    ],
    invalid_param_cases=[
        {
            "pop_n": 20,
            "d1": 12,
            "d2": 10,
            "n": 5,
            "a": 1,
            "b": 0,
            "op_e": "ge",
            "t": 2,
            "cond_mode": "none",
        },
        {
            "pop_n": 20,
            "d1": 6,
            "d2": 5,
            "n": 5,
            "a": 1,
            "b": 0,
            "op_e": "ge",
            "t": 2,
            "cond_mode": "Y_eq",
            "y0": 6,
        },
    ],
)


# ---------------------------------------------------------------------------
# S06-G03: Continuous Bivariate Joint PDFs over Geometric Regions & Functional Events
# ---------------------------------------------------------------------------

S06_G03_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["domain_type", "kernel_type", "event_type"],
    "properties": {
        "domain_type": {
            "type": "string",
            "enum": [
                "rectangle",
                "triangle_lower",
                "triangle_sum",
                "diamond",
                "disk",
                "stick_pair",
            ],
            "description": "Support geometry D (symbol: domain_type).",
        },
        "a_x": {"type": ["number", "null"], "description": "Lower X bound (symbol: a_X)."},
        "b_x": {"type": ["number", "null"], "description": "Upper X bound (symbol: b_X)."},
        "a_y": {"type": ["number", "null"], "description": "Lower Y bound (symbol: a_Y)."},
        "b_y": {"type": ["number", "null"], "description": "Upper Y bound (symbol: b_Y)."},
        "length": {
            "type": ["number", "null"],
            "exclusiveMinimum": 0.0,
            "description": "Simplex/stick length L > 0 (symbol: L).",
        },
        "radius": {
            "type": ["number", "null"],
            "exclusiveMinimum": 0.0,
            "description": "Diamond/disk radius R > 0 (symbol: R).",
        },
        "kernel_type": {
            "type": "string",
            "enum": ["uniform", "monomial", "sum_power", "sin_sum", "copula_mix"],
            "description": "Unnormalized density kernel form (symbol: kernel_type).",
        },
        "p1": {"type": ["number", "null"], "description": "Exponent p_1 >= 0 (symbol: p_1)."},
        "p2": {"type": ["number", "null"], "description": "Exponent p_2 >= 0 (symbol: p_2)."},
        "theta": {
            "type": ["number", "null"],
            "minimum": -1.0,
            "maximum": 1.0,
            "description": "FGM copula parameter in [-1, 1] (symbol: theta).",
        },
        "m_bound": {
            "type": ["number", "null"],
            "exclusiveMinimum": 0.0,
            "description": "Upper bound M >= sup k(x,y) on D (symbol: M).",
        },
        "event_type": {
            "type": "string",
            "enum": [
                "linear",
                "product",
                "radial",
                "rectangle",
                "closer_to_partner",
                "wallet_payoff",
                "piece_diff",
            ],
            "description": "Target geometric/functional event (symbol: event_type).",
        },
        "op_e": {
            "type": ["string", "null"],
            "enum": ["le", "ge", None],
            "description": "Comparison direction for linear/product/radial/piece_diff (symbol: op_E).",
        },
        "c1": {"type": ["number", "null"], "description": "Coefficient c_1 for linear (symbol: c_1)."},
        "c2": {"type": ["number", "null"], "description": "Coefficient c_2 for linear (symbol: c_2)."},
        "tau": {"type": ["number", "null"], "description": "Threshold tau (symbol: tau)."},
        "r0": {
            "type": ["number", "null"],
            "exclusiveMinimum": 0.0,
            "description": "Radius r_0 > 0 for radial event (symbol: r_0).",
        },
        "x0": {"type": ["number", "null"], "description": "Upper X bound for rectangle event (symbol: x_0)."},
        "y0": {"type": ["number", "null"], "description": "Upper Y bound for rectangle event (symbol: y_0)."},
        "w": {"type": ["number", "null"], "description": "Payoff threshold w for wallet_payoff (symbol: w)."},
    },
}


def validate_s06_g03(params: dict[str, Any]) -> None:
    dt = params["domain_type"]
    kt = params["kernel_type"]
    if dt in ("rectangle", "triangle_lower"):
        for k in ("a_x", "b_x", "a_y", "b_y"):
            if params.get(k) is None:
                raise ValueError(f"{dt} requires {k}")
        if params["a_x"] >= params["b_x"] or params["a_y"] >= params["b_y"]:
            raise ValueError("Require a_x < b_x and a_y < b_y")
        if dt == "triangle_lower" and params["b_x"] <= params["a_y"]:
            raise ValueError("triangle_lower (y <= x) requires a_y < b_x")
    elif dt in ("triangle_sum", "stick_pair"):
        if params.get("length") is None or params["length"] <= 0.0:
            raise ValueError(f"{dt} requires length > 0")
    elif dt in ("diamond", "disk"):
        if params.get("radius") is None or params["radius"] <= 0.0:
            raise ValueError(f"{dt} requires radius > 0")

    if dt != "stick_pair" and (params.get("m_bound") is None or params["m_bound"] <= 0.0):
        raise ValueError("2D domain requires m_bound > 0")
    if kt in ("monomial", "sum_power"):
        if params.get("p1") is None or params.get("p2") is None:
            raise ValueError(f"{kt} requires p1 and p2")
        if params["p1"] < 0.0 or params["p2"] < 0.0:
            raise ValueError("p1, p2 must be >= 0")
    if kt == "copula_mix" and params.get("theta") is None:
        raise ValueError("copula_mix requires theta in [-1, 1]")

    et = params["event_type"]
    if et == "linear":
        if params.get("c1") is None or params.get("c2") is None or params.get("tau") is None:
            raise ValueError("linear event requires c1, c2, tau")
        if params["c1"] == 0.0 and params["c2"] == 0.0:
            raise ValueError("(c1, c2) cannot both be 0")
    elif et == "product" and params.get("tau") is None:
        raise ValueError("product event requires tau")
    elif et == "radial" and (params.get("r0") is None or params["r0"] <= 0.0):
        raise ValueError("radial event requires r0 > 0")
    elif et == "rectangle" and (params.get("x0") is None or params.get("y0") is None):
        raise ValueError("rectangle event requires x0, y0")
    elif et == "wallet_payoff" and params.get("w") is None:
        raise ValueError("wallet_payoff requires w")
    elif et == "piece_diff" and params.get("tau") is None:
        raise ValueError("piece_diff requires tau")


def batch_s06_g03(
    params: dict[str, Any], batch_size: int, rng: np.random.Generator
) -> tuple[int, int]:
    dt = params["domain_type"]
    kt = params["kernel_type"]

    if dt == "stick_pair":
        l_val = float(params["length"])
        x = rng.uniform(0.0, l_val, size=batch_size)
        y = l_val - x
    elif dt == "rectangle" and kt == "uniform":
        x = rng.uniform(float(params["a_x"]), float(params["b_x"]), size=batch_size)
        y = rng.uniform(float(params["a_y"]), float(params["b_y"]), size=batch_size)
    else:
        if dt == "rectangle":
            x_lo, x_hi = float(params["a_x"]), float(params["b_x"])
            y_lo, y_hi = float(params["a_y"]), float(params["b_y"])
        elif dt == "triangle_lower":
            x_lo, x_hi = float(params["a_x"]), float(params["b_x"])
            y_lo, y_hi = float(params["a_y"]), float(min(params["b_y"], params["b_x"]))
        elif dt == "triangle_sum":
            l_val = float(params["length"])
            x_lo, x_hi, y_lo, y_hi = 0.0, l_val, 0.0, l_val
        else:
            r_val = float(params["radius"])
            x_lo, x_hi, y_lo, y_hi = -r_val, r_val, -r_val, r_val

        def unnorm_kernel(xv: np.ndarray, yv: np.ndarray) -> np.ndarray:
            if dt == "rectangle":
                in_d = np.ones_like(xv, dtype=bool)
            elif dt == "triangle_lower":
                in_d = yv <= xv
            elif dt == "triangle_sum":
                in_d = (xv + yv) < float(params["length"])
            elif dt == "diamond":
                in_d = (np.abs(xv) + np.abs(yv)) <= float(params["radius"])
            else:
                in_d = (xv * xv + yv * yv) <= float(params["radius"]) ** 2

            if kt == "uniform":
                k_val = np.ones_like(xv, dtype=np.float64)
            elif kt == "monomial":
                k_val = np.power(xv, params["p1"]) * np.power(yv, params["p2"])
            elif kt == "sum_power":
                k_val = np.power(xv, params["p1"]) + np.power(yv, params["p2"])
            elif kt == "sin_sum":
                k_val = np.sin(xv + yv)
            else:
                th = float(params["theta"])
                k_val = 1.0 + th * (2.0 * xv - 1.0) * (2.0 * yv - 1.0)
            return np.where(in_d, np.maximum(k_val, 0.0), 0.0)

        x, y = rejection_sample_2d(
            unnorm_kernel,
            x_lo,
            x_hi,
            y_lo,
            y_hi,
            float(params["m_bound"]),
            batch_size,
            rng,
        )

    et = params["event_type"]
    op_e = params.get("op_e") or "le"
    if et == "linear":
        vals = params["c1"] * x + params["c2"] * y
        mask = compare_op(vals, op_e, params["tau"])
    elif et == "product":
        mask = compare_op(x * y, op_e, params["tau"])
    elif et == "radial":
        mask = compare_op(x * x + y * y, op_e, float(params["r0"]) ** 2)
    elif et == "rectangle":
        mask = (x <= params["x0"]) & (y <= params["y0"])
    elif et == "closer_to_partner":
        mask = np.abs(x - y) < x
    elif et == "wallet_payoff":
        mask = (x < y) & (y > params["w"])
    else:
        mask = compare_op(np.abs(x - y), op_e, params["tau"])

    return int(mask.sum()), batch_size


S06_G03_SPEC = SimulatorSpec(
    gen_id="S06-G03",
    section=6,
    title="Continuous Bivariate Joint PDFs over Geometric Regions & Functional Events",
    verification_mode="Exact",
    param_schema=S06_G03_SCHEMA,
    validate_fn=validate_s06_g03,
    batch_fn=batch_s06_g03,
    method_flags=["rejection_pdf"],
    anchor_tests=[
        AnchorCase(
            name="q139c_rect_uniform_product_le",
            params={
                "domain_type": "rectangle",
                "a_x": 0.0,
                "b_x": 1.0,
                "a_y": 0.0,
                "b_y": 1.0,
                "kernel_type": "uniform",
                "m_bound": 1.0,
                "event_type": "product",
                "op_e": "le",
                "tau": 0.25,
            },
            expected=0.5965735902799727,  # (1 + ln 4) / 4
        ),
        AnchorCase(
            name="tri_lower_monomial_linear",
            params={
                "domain_type": "triangle_lower",
                "a_x": 0.0,
                "b_x": 1.0,
                "a_y": 0.0,
                "b_y": 1.0,
                "kernel_type": "monomial",
                "p1": 1,
                "p2": 1,
                "m_bound": 1.0,
                "event_type": "linear",
                "op_e": "le",
                "c1": 1.0,
                "c2": 1.0,
                "tau": 1.0,
            },
            expected=0.16666666666666666,
        ),
        AnchorCase(
            name="tri_sum_sum_power_rect",
            params={
                "domain_type": "triangle_sum",
                "length": 1.0,
                "kernel_type": "sum_power",
                "p1": 1,
                "p2": 1,
                "m_bound": 1.0,
                "event_type": "rectangle",
                "x0": 0.5,
                "y0": 0.7,
            },
            expected=0.566,
        ),
        AnchorCase(
            name="diamond_uniform_radial",
            params={
                "domain_type": "diamond",
                "radius": 1.0,
                "kernel_type": "uniform",
                "m_bound": 1.0,
                "event_type": "radial",
                "op_e": "le",
                "r0": math.sqrt(0.5),
            },
            expected=0.7853981633974483,  # pi / 4
        ),
        AnchorCase(
            name="disk_uniform_closer_to_partner",
            params={
                "domain_type": "disk",
                "radius": 1.0,
                "kernel_type": "uniform",
                "m_bound": 1.0,
                "event_type": "closer_to_partner",
            },
            expected=0.17620819117478337,  # atan(2) / (2 * pi)
        ),
        AnchorCase(
            name="rect_copula_mix_wallet_payoff",
            params={
                "domain_type": "rectangle",
                "a_x": 0.0,
                "b_x": 1.0,
                "a_y": 0.0,
                "b_y": 1.0,
                "kernel_type": "copula_mix",
                "theta": 0.5,
                "m_bound": 1.5,
                "event_type": "wallet_payoff",
                "w": 0.5,
            },
            expected=0.359375,
        ),
        AnchorCase(
            name="rect_sin_sum_linear_ge",
            params={
                "domain_type": "rectangle",
                "a_x": 0.0,
                "b_x": math.pi / 2.0,
                "a_y": 0.0,
                "b_y": math.pi / 2.0,
                "kernel_type": "sin_sum",
                "m_bound": 1.0,
                "event_type": "linear",
                "op_e": "ge",
                "c1": 1.0,
                "c2": 1.0,
                "tau": math.pi / 2.0,
            },
            expected=0.5,
        ),
        AnchorCase(
            name="stick_pair_piece_diff",
            params={
                "domain_type": "stick_pair",
                "length": 2.0,
                "kernel_type": "uniform",
                "event_type": "piece_diff",
                "op_e": "le",
                "tau": 0.8,
            },
            expected=0.4,
        ),
    ],
    invalid_param_cases=[
        {
            "domain_type": "rectangle",
            "a_x": 1.0,
            "b_x": 0.0,
            "a_y": 0.0,
            "b_y": 1.0,
            "kernel_type": "uniform",
            "m_bound": 1.0,
            "event_type": "product",
            "op_e": "le",
            "tau": 0.25,
        },
        {
            "domain_type": "disk",
            "radius": 1.0,
            "kernel_type": "uniform",
            "event_type": "radial",
            "r0": 0.5,
        },
    ],
)


# ---------------------------------------------------------------------------
# S06-G04: Continuous Conditional Densities & Sequential Hierarchical Sampling
# ---------------------------------------------------------------------------

S06_G04_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["dgp_mode", "query_type", "support_type", "kernel_spec", "alpha", "beta"],
    "properties": {
        "dgp_mode": {
            "type": "string",
            "enum": ["hierarchical_given", "joint_kernel"],
            "description": "DGP regime (symbol: dgp_mode).",
        },
        "query_type": {
            "type": "string",
            "enum": ["conditional_interval", "marginal_interval"],
            "description": "Query mode (symbol: query_type).",
        },
        "support_type": {
            "type": "string",
            "enum": ["unit_square", "triangle_upper", "triangle_lower", "diamond", "exp_wedge"],
            "description": "2D support geometry (symbol: D).",
        },
        "kernel_spec": {
            "type": "string",
            "enum": ["uniform_slice", "linear_sum", "quad_sum", "exp_wedge"],
            "description": "Functional density form (symbol: kernel_spec).",
        },
        "radius": {
            "type": ["number", "null"],
            "exclusiveMinimum": 0.0,
            "description": "Diamond radius R > 0 when support_type='diamond' (symbol: R).",
        },
        "y0": {
            "type": ["number", "null"],
            "description": "Conditioned value y_0 for conditional_interval (symbol: y_0).",
        },
        "alpha": {
            "type": "number",
            "description": "Lower interval bound alpha on X (symbol: alpha).",
        },
        "beta": {
            "type": "number",
            "description": "Upper interval bound beta on X (symbol: beta).",
        },
        "eps": {
            "type": ["number", "null"],
            "exclusiveMinimum": 0.0,
            "description": "Conditioning half-width eps for joint_kernel conditional_interval (symbol: varepsilon).",
        },
    },
}


def validate_s06_g04(params: dict[str, Any]) -> None:
    if params["alpha"] >= params["beta"]:
        raise ValueError("alpha must be < beta")
    st = params["support_type"]
    ks = params["kernel_spec"]
    if st == "diamond" and (params.get("radius") is None or params["radius"] <= 0.0):
        raise ValueError("diamond support_type requires radius > 0")
    if ks == "exp_wedge" and st != "exp_wedge":
        raise ValueError("exp_wedge kernel_spec requires support_type='exp_wedge'")
    if st == "exp_wedge" and ks != "exp_wedge":
        raise ValueError("exp_wedge support_type requires kernel_spec='exp_wedge'")
    if ks in ("linear_sum", "quad_sum"):
        if params["dgp_mode"] == "hierarchical_given" and st != "unit_square":
            raise ValueError(f"{ks} under hierarchical_given requires support_type='unit_square'")
        if st not in ("unit_square", "triangle_upper", "triangle_lower"):
            raise ValueError(f"{ks} requires support_type in {{'unit_square', 'triangle_upper', 'triangle_lower'}}")
    if params["query_type"] == "conditional_interval":
        y0 = params.get("y0")
        if y0 is None:
            raise ValueError("conditional_interval requires y0")
        if st in ("unit_square", "triangle_upper", "triangle_lower") and not (0.0 < y0 < 1.0):
            raise ValueError("y0 must be in (0, 1)")
        if st == "diamond" and abs(y0) >= params["radius"]:
            raise ValueError("y0 must satisfy |y0| < radius")


def batch_s06_g04(
    params: dict[str, Any], batch_size: int, rng: np.random.Generator
) -> tuple[int, int]:
    dgp = params["dgp_mode"]
    qt = params["query_type"]
    st = params["support_type"]
    ks = params["kernel_spec"]
    alpha, beta = float(params["alpha"]), float(params["beta"])

    if dgp == "hierarchical_given" and qt == "conditional_interval":
        y0 = float(params["y0"])
        if ks == "uniform_slice":
            if st == "unit_square":
                lo, hi = 0.0, 1.0
            elif st == "triangle_upper":
                lo, hi = 0.0, y0
            elif st == "triangle_lower":
                lo, hi = y0, 1.0
            else:
                r_val = float(params["radius"])
                lo, hi = -(r_val - abs(y0)), r_val - abs(y0)
            x = rng.uniform(lo, hi, size=batch_size)
        elif ks == "linear_sum":
            def unnorm_kernel_lin(xv: np.ndarray) -> np.ndarray:
                return xv + y0

            x = rejection_sample_1d(unnorm_kernel_lin, 0.0, 1.0, 1.0 + y0, batch_size, rng)
        elif ks == "quad_sum":
            def unnorm_kernel_quad(xv: np.ndarray) -> np.ndarray:
                return xv * xv + y0 * y0

            x = rejection_sample_1d(unnorm_kernel_quad, 0.0, 1.0, 1.0 + y0 * y0, batch_size, rng)
        else:
            x = abs(y0) + rng.exponential(1.0, size=batch_size)
        hits = int(((x > alpha) & (x < beta)).sum())
        return hits, batch_size

    if dgp == "hierarchical_given" and qt == "marginal_interval":
        if st == "unit_square" and ks == "uniform_slice":
            x = rng.uniform(0.0, 1.0, size=batch_size)
        elif st == "triangle_upper":
            y = rng.uniform(0.0, 1.0, size=batch_size)
            x = rng.uniform(0.0, y)
        elif st == "triangle_lower":
            y = rng.uniform(0.0, 1.0, size=batch_size)
            x = rng.uniform(y, 1.0)
        elif st == "diamond":
            r_val = float(params["radius"])
            y = r_val * (rng.uniform(0.0, 1.0, size=batch_size) - rng.uniform(0.0, 1.0, size=batch_size))
            bound = r_val - np.abs(y)
            x = rng.uniform(-bound, bound)
        elif st == "exp_wedge":
            signs = np.where(rng.random(batch_size) < 0.5, -1.0, 1.0)
            y = signs * rng.exponential(1.0, size=batch_size)
            x = np.abs(y) + rng.exponential(1.0, size=batch_size)
        else:
            # unit_square with linear_sum or quad_sum
            def unnorm_kernel_2d(xv: np.ndarray, yv: np.ndarray) -> np.ndarray:
                return (xv + yv) if ks == "linear_sum" else (xv * xv + yv * yv)

            x, _ = rejection_sample_2d(unnorm_kernel_2d, 0.0, 1.0, 0.0, 1.0, 2.0, batch_size, rng)

        hits = int(((x > alpha) & (x < beta)).sum())
        return hits, batch_size

    # dgp == "joint_kernel"
    if st == "exp_wedge":
        xs: list[np.ndarray] = []
        ys: list[np.ndarray] = []
        collected = 0
        while collected < batch_size:
            need = max(int((batch_size - collected) * 1.6), 2048)
            xp = rng.exponential(2.0, size=need)
            yp = rng.uniform(-xp, xp)
            acc_p = (math.e / 2.0) * xp * np.exp(-0.5 * xp)
            mask = rng.random(need) <= acc_p
            if np.any(mask):
                xs.append(xp[mask])
                ys.append(yp[mask])
                collected += int(mask.sum())
        x = np.concatenate(xs)[:batch_size]
        y = np.concatenate(ys)[:batch_size]
    else:
        if st == "diamond":
            r_val = float(params["radius"])
            x_lo, x_hi, y_lo, y_hi = -r_val, r_val, -r_val, r_val
        else:
            x_lo, x_hi, y_lo, y_hi = 0.0, 1.0, 0.0, 1.0
        m_bound = 2.0 if ks in ("linear_sum", "quad_sum") else 1.0

        def unnorm_kernel(xv: np.ndarray, yv: np.ndarray) -> np.ndarray:
            if st == "unit_square":
                in_d = np.ones_like(xv, dtype=bool)
            elif st == "triangle_upper":
                in_d = xv < yv
            elif st == "triangle_lower":
                in_d = yv < xv
            else:
                in_d = (np.abs(xv) + np.abs(yv)) <= float(params["radius"])
            if ks == "uniform_slice":
                kv = np.ones_like(xv, dtype=np.float64)
            elif ks == "linear_sum":
                kv = xv + yv
            else:
                kv = xv * xv + yv * yv
            return np.where(in_d, kv, 0.0)

        x, y = rejection_sample_2d(unnorm_kernel, x_lo, x_hi, y_lo, y_hi, m_bound, batch_size, rng)

    if qt == "marginal_interval":
        hits = int(((x > alpha) & (x < beta)).sum())
        return hits, batch_size

    y0 = float(params["y0"])
    eps_base = float(params.get("eps") or 0.01)
    eps_val = eps_base * float(params.get("_eps_scale", 1.0))
    c_mask = eps_band_mask(y, y0, eps_val)
    e_mask = (x > alpha) & (x < beta)
    return int((e_mask & c_mask).sum()), int(c_mask.sum())


S06_G04_SPEC = SimulatorSpec(
    gen_id="S06-G04",
    section=6,
    title="Continuous Conditional Densities & Sequential Hierarchical Sampling",
    verification_mode="Exact",
    param_schema=S06_G04_SCHEMA,
    validate_fn=validate_s06_g04,
    batch_fn=batch_s06_g04,
    method_flags=["conditional", "eps_band", "rejection_pdf"],
    max_raw=10_000_000,
    anchor_tests=[
        AnchorCase(
            name="q149_hier_cond_unit_square_quad_sum",
            params={
                "dgp_mode": "hierarchical_given",
                "query_type": "conditional_interval",
                "support_type": "unit_square",
                "kernel_spec": "quad_sum",
                "y0": 0.75,
                "alpha": 0.25,
                "beta": 0.5,
            },
            expected=0.19767441860465115,  # 17/86
        ),
        AnchorCase(
            name="q151_hier_marg_tri_lower_uniform",
            params={
                "dgp_mode": "hierarchical_given",
                "query_type": "marginal_interval",
                "support_type": "triangle_lower",
                "kernel_spec": "uniform_slice",
                "alpha": 0.2,
                "beta": 0.6,
            },
            expected=0.21199854830170572,
        ),
        AnchorCase(
            name="joint_cond_unit_square_linear_sum",
            params={
                "dgp_mode": "joint_kernel",
                "query_type": "conditional_interval",
                "support_type": "unit_square",
                "kernel_spec": "linear_sum",
                "y0": 0.5,
                "alpha": 0.2,
                "beta": 0.8,
                "eps": 0.01,
            },
            expected=0.6,
        ),
        AnchorCase(
            name="joint_marg_tri_upper_uniform",
            params={
                "dgp_mode": "joint_kernel",
                "query_type": "marginal_interval",
                "support_type": "triangle_upper",
                "kernel_spec": "uniform_slice",
                "alpha": 0.2,
                "beta": 0.5,
            },
            expected=0.39,
        ),
        AnchorCase(
            name="joint_cond_diamond_uniform",
            params={
                "dgp_mode": "joint_kernel",
                "query_type": "conditional_interval",
                "support_type": "diamond",
                "kernel_spec": "uniform_slice",
                "radius": 1.0,
                "y0": 0.5,
                "alpha": -0.25,
                "beta": 0.25,
                "eps": 0.01,
            },
            expected=0.5,
        ),
        AnchorCase(
            name="joint_marg_exp_wedge",
            params={
                "dgp_mode": "joint_kernel",
                "query_type": "marginal_interval",
                "support_type": "exp_wedge",
                "kernel_spec": "exp_wedge",
                "alpha": 1.0,
                "beta": 2.0,
            },
            expected=0.32975303263304656,
        ),
        AnchorCase(
            name="joint_marg_tri_upper_linear_sum",
            params={
                "dgp_mode": "joint_kernel",
                "query_type": "marginal_interval",
                "support_type": "triangle_upper",
                "kernel_spec": "linear_sum",
                "alpha": 0.25,
                "beta": 0.75,
            },
            expected=0.59375,  # F_X(x) = x + x^2 - x^3 -> 19/32
        ),
    ],
    invalid_param_cases=[
        {
            "dgp_mode": "hierarchical_given",
            "query_type": "conditional_interval",
            "support_type": "unit_square",
            "kernel_spec": "quad_sum",
            "y0": 1.5,
            "alpha": 0.2,
            "beta": 0.5,
        },
        {
            "dgp_mode": "joint_kernel",
            "query_type": "marginal_interval",
            "support_type": "exp_wedge",
            "kernel_spec": "uniform_slice",
            "alpha": 1.0,
            "beta": 2.0,
        },
    ],
)


# ---------------------------------------------------------------------------
# S06-G05: Bivariate Normal & Correlated Normal Linear Combinations
# ---------------------------------------------------------------------------

S06_G05_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["k", "mu", "cov", "query_type"],
    "properties": {
        "k": {
            "type": "integer",
            "minimum": 2,
            "maximum": 10,
            "description": "Dimension k >= 2 (symbol: k).",
        },
        "mu": {
            "type": "array",
            "items": {"type": "number"},
            "minItems": 2,
            "description": "Mean vector of length k (symbol: \\vec{\\mu}).",
        },
        "cov": {
            "type": "array",
            "items": {"type": "array", "items": {"type": "number"}},
            "minItems": 2,
            "description": "Symmetric positive-definite k x k covariance matrix (symbol: \\Sigma).",
        },
        "query_type": {
            "type": "string",
            "enum": ["conditional_normal", "joint_quadrant_rect", "linear_combination"],
            "description": "Query mode (symbol: query_type).",
        },
        "x0": {"type": ["number", "null"], "description": "Conditioned X=x_0 or quadrant X<=x_0 (symbol: x_0)."},
        "y0": {"type": ["number", "null"], "description": "Quadrant Y<=y_0 (symbol: y_0)."},
        "a_x": {"type": ["number", "null"], "description": "Rect lower X bound (symbol: a_X)."},
        "b_x": {"type": ["number", "null"], "description": "Rect upper X bound (symbol: b_X)."},
        "a_y": {"type": ["number", "null"], "description": "Rect lower Y bound (symbol: a_Y)."},
        "b_y": {"type": ["number", "null"], "description": "Rect upper Y bound (symbol: b_Y)."},
        "w": {
            "type": ["array", "null"],
            "items": {"type": "number"},
            "description": "Weight vector w of length k for linear_combination (symbol: \\vec{w}).",
        },
        "c0": {"type": ["number", "null"], "description": "Constant offset c_0 (symbol: c_0)."},
        "t": {"type": ["number", "null"], "description": "Threshold t (symbol: t)."},
        "op_e": {
            "type": ["string", "null"],
            "enum": ["le", "ge", None],
            "description": "Comparison operator (symbol: op_E).",
        },
        "eps": {
            "type": ["number", "null"],
            "exclusiveMinimum": 0.0,
            "description": "Conditioning half-width eps around x_0 (symbol: varepsilon).",
        },
    },
}


def validate_s06_g05(params: dict[str, Any]) -> None:
    k = params["k"]
    mu = params["mu"]
    cov = params["cov"]
    if len(mu) != k:
        raise ValueError(f"mu must have length {k}")
    if len(cov) != k or any(len(row) != k for row in cov):
        raise ValueError(f"cov must be {k}x{k}")
    cov_arr = np.asarray(cov, dtype=np.float64)
    if not np.allclose(cov_arr, cov_arr.T, atol=1e-9):
        raise ValueError("cov must be symmetric")
    try:
        np.linalg.cholesky(cov_arr)
    except np.linalg.LinAlgError as exc:
        raise ValueError("cov must be positive-definite") from exc

    qt = params["query_type"]
    if qt in ("conditional_normal", "joint_quadrant_rect") and k != 2:
        raise ValueError(f"{qt} requires k == 2")
    if qt == "conditional_normal":
        if params.get("x0") is None or params.get("t") is None or params.get("op_e") is None:
            raise ValueError("conditional_normal requires x0, t, op_e")
    elif qt == "joint_quadrant_rect":
        has_quad = params.get("x0") is not None and params.get("y0") is not None
        has_rect = all(params.get(m) is not None for m in ("a_x", "b_x", "a_y", "b_y"))
        if not has_quad and not has_rect:
            raise ValueError("joint_quadrant_rect requires (x0, y0) or (a_x, b_x, a_y, b_y)")
        if has_rect and (params["a_x"] >= params["b_x"] or params["a_y"] >= params["b_y"]):
            raise ValueError("Rectangle bounds must satisfy a_x < b_x and a_y < b_y")
    else:
        w = params.get("w")
        if w is None or len(w) != k:
            raise ValueError(f"linear_combination requires w of length {k}")
        if all(wi == 0.0 for wi in w):
            raise ValueError("w cannot be all zeros")
        if params.get("t") is None or params.get("op_e") is None:
            raise ValueError("linear_combination requires t and op_e")


def batch_s06_g05(
    params: dict[str, Any], batch_size: int, rng: np.random.Generator
) -> tuple[int, int]:
    k = params["k"]
    mu = np.asarray(params["mu"], dtype=np.float64)
    cov = np.asarray(params["cov"], dtype=np.float64)
    qt = params["query_type"]

    if k == 2:
        sx = math.sqrt(float(cov[0, 0]))
        sy = math.sqrt(float(cov[1, 1]))
        rho = float(cov[0, 1]) / (sx * sy)
        z1, z2 = rng.standard_normal((2, batch_size))
        x = float(mu[0]) + sx * z1
        y = float(mu[1]) + sy * (rho * z1 + math.sqrt(max(0.0, 1.0 - rho * rho)) * z2)

        if qt == "conditional_normal":
            eps_base = float(params.get("eps") or (0.015 * sx))
            eps_val = eps_base * float(params.get("_eps_scale", 1.0))
            c_mask = eps_band_mask(x, float(params["x0"]), eps_val)
            e_mask = compare_op(y, params["op_e"], float(params["t"]))
            return int((e_mask & c_mask).sum()), int(c_mask.sum())
        if qt == "joint_quadrant_rect":
            if params.get("a_x") is not None:
                e_mask = (
                    (x >= params["a_x"])
                    & (x <= params["b_x"])
                    & (y >= params["a_y"])
                    & (y <= params["b_y"])
                )
            else:
                e_mask = (x <= params["x0"]) & (y <= params["y0"])
            return int(e_mask.sum()), batch_size
        w = params["w"]
        c0 = float(params.get("c0") or 0.0)
        lin = float(w[0]) * x + float(w[1]) * y + c0
        e_mask = compare_op(lin, params["op_e"], float(params["t"]))
        return int(e_mask.sum()), batch_size

    L = np.linalg.cholesky(cov)
    z = rng.standard_normal((batch_size, k))
    x_mat = mu + z @ L.T
    w = np.asarray(params["w"], dtype=np.float64)
    c0 = float(params.get("c0") or 0.0)
    lin = x_mat @ w + c0
    e_mask = compare_op(lin, params["op_e"], float(params["t"]))
    return int(e_mask.sum()), batch_size


S06_G05_SPEC = SimulatorSpec(
    gen_id="S06-G05",
    section=6,
    title="Bivariate Normal & Correlated Normal Linear Combinations",
    verification_mode="Exact",
    param_schema=S06_G05_SCHEMA,
    validate_fn=validate_s06_g05,
    batch_fn=batch_s06_g05,
    method_flags=["conditional", "eps_band"],
    max_raw=10_000_000,
    anchor_tests=[
        AnchorCase(
            name="q180_conditional_normal_ge",
            params={
                "k": 2,
                "mu": [180.0, 152.0],
                "cov": [[7.6 * 7.6, 0.45 * 7.6 * 6.9], [0.45 * 7.6 * 6.9, 6.9 * 6.9]],
                "query_type": "conditional_normal",
                "x0": 178.0,
                "t": 150.0,
                "op_e": "ge",
            },
            expected=0.5761168529010425,
        ),
        AnchorCase(
            name="joint_quadrant_bvn",
            params={
                "k": 2,
                "mu": [0.0, 0.0],
                "cov": [[1.0, 0.5], [0.5, 1.0]],
                "query_type": "joint_quadrant_rect",
                "x0": 0.5,
                "y0": 0.5,
            },
            expected=0.5462444438570896,
        ),
        AnchorCase(
            name="linear_combination_k3_le",
            params={
                "k": 3,
                "mu": [1.0, 2.0, 3.0],
                "cov": [[1.0, 0.2, 0.0], [0.2, 2.0, -0.3], [0.0, -0.3, 1.5]],
                "query_type": "linear_combination",
                "w": [1.0, -1.0, 2.0],
                "c0": 0.0,
                "t": 6.0,
                "op_e": "le",
            },
            expected=0.6253029075187146,
        ),
    ],
    invalid_param_cases=[
        {
            "k": 2,
            "mu": [0.0, 0.0],
            "cov": [[1.0, 1.5], [1.5, 1.0]],
            "query_type": "joint_quadrant_rect",
            "x0": 0.5,
            "y0": 0.5,
        },
        {
            "k": 3,
            "mu": [0.0, 0.0, 0.0],
            "cov": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            "query_type": "conditional_normal",
            "x0": 0.0,
            "t": 0.0,
            "op_e": "le",
        },
    ],
)


# ---------------------------------------------------------------------------
# S06-G06: Order Statistics (max(X,Y) and min(X,Y)) of Independent Random Variables
# ---------------------------------------------------------------------------

S06_G06_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["dist_x", "params_x", "dist_y", "params_y", "stat_type"],
    "properties": {
        "dist_x": {
            "type": "string",
            "enum": ["U", "Exp", "N", "DU", "G"],
            "description": "Distribution family of X (symbol: dist_X).",
        },
        "params_x": {
            "type": "array",
            "items": {"type": "number"},
            "minItems": 1,
            "maxItems": 2,
            "description": "Parameters of X: [a,b] for U/DU, [alpha] for Exp, [mu,var] for N, [p] for G (symbol: theta_X).",
        },
        "dist_y": {
            "type": "string",
            "enum": ["U", "Exp", "N", "DU", "G"],
            "description": "Distribution family of Y (symbol: dist_Y).",
        },
        "params_y": {
            "type": "array",
            "items": {"type": "number"},
            "minItems": 1,
            "maxItems": 2,
            "description": "Parameters of Y: [a,b] for U/DU, [alpha] for Exp, [mu,var] for N, [p] for G (symbol: theta_Y).",
        },
        "stat_type": {
            "type": "string",
            "enum": ["max", "min", "joint_range"],
            "description": "Order statistic target (symbol: stat_type).",
        },
        "op_e": {
            "type": ["string", "null"],
            "enum": ["le", "gt", None],
            "description": "Comparison operator for max/min (symbol: op_E).",
        },
        "t": {"type": ["number", "null"], "description": "Threshold t for max/min (symbol: t)."},
        "a0": {"type": ["number", "null"], "description": "Lower bound a_0 for joint_range (symbol: a_0)."},
        "b0": {"type": ["number", "null"], "description": "Upper bound b_0 for joint_range (symbol: b_0)."},
    },
}


def _validate_dist_params(dist: str, p: list[float], label: str) -> None:
    if dist in ("U", "DU"):
        if len(p) != 2 or p[0] >= p[1]:
            raise ValueError(f"{label} ({dist}) requires [a, b] with a < b")
        if dist == "DU" and (int(p[0]) != p[0] or int(p[1]) != p[1]):
            raise ValueError(f"{label} (DU) requires integer endpoints")
    elif dist == "Exp":
        if len(p) != 1 or p[0] <= 0.0:
            raise ValueError(f"{label} (Exp) requires [alpha] with alpha > 0")
    elif dist == "N":
        if len(p) != 2 or p[1] <= 0.0:
            raise ValueError(f"{label} (N) requires [mu, var] with var > 0")
    elif dist == "G":
        if len(p) != 1 or not (0.0 < p[0] < 1.0):
            raise ValueError(f"{label} (G) requires [p] with 0 < p < 1")


def _sample_1d_dist(dist: str, p: list[float], size: int, rng: np.random.Generator) -> np.ndarray:
    if dist == "U":
        return rng.uniform(p[0], p[1], size=size)
    if dist == "Exp":
        return rng.exponential(1.0 / p[0], size=size)
    if dist == "N":
        return rng.normal(p[0], math.sqrt(p[1]), size=size)
    if dist == "DU":
        return rng.integers(int(p[0]), int(p[1]) + 1, size=size).astype(np.float64)
    return (rng.geometric(p[0], size=size) - 1).astype(np.float64)


def validate_s06_g06(params: dict[str, Any]) -> None:
    _validate_dist_params(params["dist_x"], params["params_x"], "params_x")
    _validate_dist_params(params["dist_y"], params["params_y"], "params_y")
    st = params["stat_type"]
    if st in ("max", "min"):
        if params.get("op_e") is None or params.get("t") is None:
            raise ValueError(f"{st} requires op_e and t")
    else:
        a0, b0 = params.get("a0"), params.get("b0")
        if a0 is None or b0 is None or a0 >= b0:
            raise ValueError("joint_range requires a0 < b0")


def batch_s06_g06(
    params: dict[str, Any], batch_size: int, rng: np.random.Generator
) -> tuple[int, int]:
    x = _sample_1d_dist(params["dist_x"], params["params_x"], batch_size, rng)
    y = _sample_1d_dist(params["dist_y"], params["params_y"], batch_size, rng)
    u = np.maximum(x, y)
    v = np.minimum(x, y)
    st = params["stat_type"]
    if st == "max":
        mask = compare_op(u, params["op_e"], float(params["t"]))
    elif st == "min":
        mask = compare_op(v, params["op_e"], float(params["t"]))
    else:
        mask = (v >= float(params["a0"])) & (u <= float(params["b0"]))
    return int(mask.sum()), batch_size


S06_G06_SPEC = SimulatorSpec(
    gen_id="S06-G06",
    section=6,
    title="Order Statistics (max(X,Y) and min(X,Y)) of Independent Random Variables",
    verification_mode="Exact",
    param_schema=S06_G06_SCHEMA,
    validate_fn=validate_s06_g06,
    batch_fn=batch_s06_g06,
    anchor_tests=[
        AnchorCase(
            name="q146_u_max_le",
            params={
                "dist_x": "U",
                "params_x": [-1.0, 1.0],
                "dist_y": "U",
                "params_y": [-1.0, 1.0],
                "stat_type": "max",
                "op_e": "le",
                "t": 1.0 / 3.0,
            },
            expected=0.4444444444444444,
        ),
        AnchorCase(
            name="exp_n_min_gt",
            params={
                "dist_x": "Exp",
                "params_x": [1.0],
                "dist_y": "N",
                "params_y": [0.0, 1.0],
                "stat_type": "min",
                "op_e": "gt",
                "t": 0.5,
            },
            expected=0.18713747690958502,
        ),
        AnchorCase(
            name="du_g_joint_range",
            params={
                "dist_x": "DU",
                "params_x": [1, 6],
                "dist_y": "G",
                "params_y": [0.4],
                "stat_type": "joint_range",
                "a0": 1.0,
                "b0": 3.0,
            },
            expected=0.2352,
        ),
        AnchorCase(
            name="g_u_max_le",
            params={
                "dist_x": "G",
                "params_x": [0.4],
                "dist_y": "U",
                "params_y": [0.0, 5.0],
                "stat_type": "max",
                "op_e": "le",
                "t": 2.0,
            },
            expected=0.31360000000000005,
        ),
        AnchorCase(
            name="n_exp_min_le",
            params={
                "dist_x": "N",
                "params_x": [0.0, 1.0],
                "dist_y": "Exp",
                "params_y": [1.0],
                "stat_type": "min",
                "op_e": "le",
                "t": 1.0,
            },
            expected=0.9416339938447823,
        ),
        AnchorCase(
            name="u_du_max_gt",
            params={
                "dist_x": "U",
                "params_x": [0.0, 4.0],
                "dist_y": "DU",
                "params_y": [1, 4],
                "stat_type": "max",
                "op_e": "gt",
                "t": 2.0,
            },
            expected=0.75,
        ),
    ],
    invalid_param_cases=[
        {
            "dist_x": "Exp",
            "params_x": [-1.0],
            "dist_y": "U",
            "params_y": [0.0, 1.0],
            "stat_type": "max",
            "op_e": "le",
            "t": 0.5,
        },
        {
            "dist_x": "U",
            "params_x": [0.0, 1.0],
            "dist_y": "U",
            "params_y": [0.0, 1.0],
            "stat_type": "joint_range",
            "a0": 0.8,
            "b0": 0.2,
        },
    ],
)


# ---------------------------------------------------------------------------
# S06-G07: Independent Two-Variable Convolutions & Ratios (X+Y, X-Y, X/Y)
# ---------------------------------------------------------------------------

S06_G07_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["family_pair", "op_type"],
    "properties": {
        "family_pair": {
            "type": "string",
            "enum": ["Pn", "Bi", "NB", "U", "Gamma_same_rate", "Exp_diff_rate"],
            "description": "Independent pair family (symbol: family_pair).",
        },
        "op_type": {
            "type": "string",
            "enum": ["sum", "diff", "ratio"],
            "description": "Combination operator X+Y, X-Y, or X/Y (symbol: op_type).",
        },
        "lam1": {"type": ["number", "null"], "exclusiveMinimum": 0.0, "description": "Poisson rate 1 (symbol: lambda_1)."},
        "lam2": {"type": ["number", "null"], "exclusiveMinimum": 0.0, "description": "Poisson rate 2 (symbol: lambda_2)."},
        "n1": {"type": ["integer", "null"], "minimum": 1, "description": "Binomial trials 1 (symbol: n_1)."},
        "n2": {"type": ["integer", "null"], "minimum": 1, "description": "Binomial trials 2 (symbol: n_2)."},
        "r1": {"type": ["number", "null"], "exclusiveMinimum": 0.0, "description": "NB/Gamma shape 1 (symbol: r_1)."},
        "r2": {"type": ["number", "null"], "exclusiveMinimum": 0.0, "description": "NB/Gamma shape 2 (symbol: r_2)."},
        "p": {
            "type": ["number", "null"],
            "exclusiveMinimum": 0.0,
            "exclusiveMaximum": 1.0,
            "description": "Success probability p for Bi/NB (symbol: p).",
        },
        "a1": {"type": ["number", "null"], "description": "Uniform 1 lower bound (symbol: a_1)."},
        "b1": {"type": ["number", "null"], "description": "Uniform 1 upper bound (symbol: b_1)."},
        "a2": {"type": ["number", "null"], "description": "Uniform 2 lower bound (symbol: a_2)."},
        "b2": {"type": ["number", "null"], "description": "Uniform 2 upper bound (symbol: b_2)."},
        "alpha": {"type": ["number", "null"], "exclusiveMinimum": 0.0, "description": "Common Gamma rate (symbol: alpha)."},
        "alpha1": {"type": ["number", "null"], "exclusiveMinimum": 0.0, "description": "Exp rate 1 (symbol: alpha_1)."},
        "alpha2": {"type": ["number", "null"], "exclusiveMinimum": 0.0, "description": "Exp rate 2 (symbol: alpha_2)."},
        "t_lo": {"type": ["number", "null"], "description": "Lower exclusive bound (null for -inf) (symbol: t_lo)."},
        "t_hi": {"type": ["number", "null"], "description": "Upper inclusive bound (null for +inf) (symbol: t_hi)."},
    },
}


def validate_s06_g07(params: dict[str, Any]) -> None:
    fp = params["family_pair"]
    ot = params["op_type"]
    if ot == "ratio" and fp in ("Pn", "Bi", "NB"):
        raise ValueError("ratio is restricted to positive continuous pairs")
    if fp == "Pn":
        if params.get("lam1") is None or params.get("lam2") is None:
            raise ValueError("Pn requires lam1, lam2")
    elif fp == "Bi":
        if params.get("n1") is None or params.get("n2") is None or params.get("p") is None:
            raise ValueError("Bi requires n1, n2, p")
    elif fp == "NB":
        if params.get("r1") is None or params.get("r2") is None or params.get("p") is None:
            raise ValueError("NB requires r1, r2, p")
    elif fp == "U":
        for k in ("a1", "b1", "a2", "b2"):
            if params.get(k) is None:
                raise ValueError(f"U requires {k}")
        if params["a1"] >= params["b1"] or params["a2"] >= params["b2"]:
            raise ValueError("U requires a1 < b1 and a2 < b2")
        if ot == "ratio" and (params["a1"] < 0.0 or params["a2"] <= 0.0):
            raise ValueError("U ratio requires a1 >= 0 and a2 > 0")
    elif fp == "Gamma_same_rate":
        if params.get("r1") is None or params.get("r2") is None or params.get("alpha") is None:
            raise ValueError("Gamma_same_rate requires r1, r2, alpha")
    elif fp == "Exp_diff_rate":
        if params.get("alpha1") is None or params.get("alpha2") is None:
            raise ValueError("Exp_diff_rate requires alpha1, alpha2")
        if params["alpha1"] == params["alpha2"]:
            raise ValueError("Exp_diff_rate requires alpha1 != alpha2")

    t_lo, t_hi = params.get("t_lo"), params.get("t_hi")
    if t_lo is None and t_hi is None:
        raise ValueError("At least one of t_lo, t_hi must be finite")
    if t_lo is not None and t_hi is not None and t_lo >= t_hi:
        raise ValueError("t_lo must be < t_hi")


def batch_s06_g07(
    params: dict[str, Any], batch_size: int, rng: np.random.Generator
) -> tuple[int, int]:
    fp = params["family_pair"]
    ot = params["op_type"]
    if fp == "Pn":
        x = rng.poisson(float(params["lam1"]), size=batch_size).astype(np.float64)
        y = rng.poisson(float(params["lam2"]), size=batch_size).astype(np.float64)
    elif fp == "Bi":
        x = rng.binomial(int(params["n1"]), float(params["p"]), size=batch_size).astype(np.float64)
        y = rng.binomial(int(params["n2"]), float(params["p"]), size=batch_size).astype(np.float64)
    elif fp == "NB":
        x = rng.negative_binomial(float(params["r1"]), float(params["p"]), size=batch_size).astype(np.float64)
        y = rng.negative_binomial(float(params["r2"]), float(params["p"]), size=batch_size).astype(np.float64)
    elif fp == "U":
        x = rng.uniform(float(params["a1"]), float(params["b1"]), size=batch_size)
        y = rng.uniform(float(params["a2"]), float(params["b2"]), size=batch_size)
    elif fp == "Gamma_same_rate":
        scale = 1.0 / float(params["alpha"])
        x = rng.gamma(float(params["r1"]), scale, size=batch_size)
        y = rng.gamma(float(params["r2"]), scale, size=batch_size)
    else:
        x = rng.exponential(1.0 / float(params["alpha1"]), size=batch_size)
        y = rng.exponential(1.0 / float(params["alpha2"]), size=batch_size)

    if ot == "sum":
        z = x + y
    elif ot == "diff":
        z = x - y
    else:
        z = x / y

    mask = np.ones(batch_size, dtype=bool)
    if params.get("t_lo") is not None:
        mask &= z > float(params["t_lo"])
    if params.get("t_hi") is not None:
        mask &= z <= float(params["t_hi"])
    return int(mask.sum()), batch_size


S06_G07_SPEC = SimulatorSpec(
    gen_id="S06-G07",
    section=6,
    title="Independent Two-Variable Convolutions & Ratios (X+Y, X-Y, X/Y)",
    verification_mode="Exact",
    param_schema=S06_G07_SCHEMA,
    validate_fn=validate_s06_g07,
    batch_fn=batch_s06_g07,
    anchor_tests=[
        AnchorCase(
            name="q145_gamma_ratio",
            params={
                "family_pair": "Gamma_same_rate",
                "op_type": "ratio",
                "r1": 1.0,
                "r2": 1.0,
                "alpha": 1.0,
                "t_lo": 0.0,
                "t_hi": 3.0,
            },
            expected=0.75,
        ),
        AnchorCase(
            name="q154_u_sum",
            params={
                "family_pair": "U",
                "op_type": "sum",
                "a1": 0.0,
                "b1": 1.0,
                "a2": 0.0,
                "b2": 1.0,
                "t_lo": 0.0,
                "t_hi": 1.5,
            },
            expected=0.875,
        ),
        AnchorCase(
            name="pn_sum",
            params={
                "family_pair": "Pn",
                "op_type": "sum",
                "lam1": 2.0,
                "lam2": 3.0,
                "t_lo": 2.0,
                "t_hi": 5.0,
            },
            expected=0.49130863534998187,
        ),
        AnchorCase(
            name="bi_diff",
            params={
                "family_pair": "Bi",
                "op_type": "diff",
                "n1": 4,
                "n2": 4,
                "p": 0.5,
                "t_lo": -1.0,
                "t_hi": 1.0,
            },
            expected=0.4921875,
        ),
        AnchorCase(
            name="nb_sum",
            params={
                "family_pair": "NB",
                "op_type": "sum",
                "r1": 2,
                "r2": 2,
                "p": 0.5,
                "t_lo": None,
                "t_hi": 3.0,
            },
            expected=0.5,
        ),
        AnchorCase(
            name="exp_diff_rate_sum",
            params={
                "family_pair": "Exp_diff_rate",
                "op_type": "sum",
                "alpha1": 1.0,
                "alpha2": 2.0,
                "t_lo": None,
                "t_hi": 1.0,
            },
            expected=0.39957640089372803,
        ),
    ],
    invalid_param_cases=[
        {
            "family_pair": "Pn",
            "op_type": "ratio",
            "lam1": 2.0,
            "lam2": 3.0,
            "t_lo": 0.0,
            "t_hi": 2.0,
        },
        {
            "family_pair": "Exp_diff_rate",
            "op_type": "sum",
            "alpha1": 1.5,
            "alpha2": 1.5,
            "t_lo": 0.0,
            "t_hi": 1.0,
        },
    ],
)


# ---------------------------------------------------------------------------
# S06-G08: Hierarchical Compound, Thinned & Mixture Distributions
# ---------------------------------------------------------------------------

S06_G08_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["model_mode"],
    "properties": {
        "model_mode": {
            "type": "string",
            "enum": [
                "pois_binom_thin",
                "binom_binom_thin",
                "pois_uniform_exp",
                "two_rv_mixture",
            ],
            "description": "Two-stage hierarchical model (symbol: model_mode).",
        },
        "lam": {"type": ["number", "null"], "exclusiveMinimum": 0.0, "description": "Poisson rate (symbol: lambda)."},
        "m": {"type": ["integer", "null"], "minimum": 1, "description": "Binomial stage-1 trials (symbol: m)."},
        "q": {
            "type": ["number", "null"],
            "exclusiveMinimum": 0.0,
            "exclusiveMaximum": 1.0,
            "description": "Binomial stage-1 probability (symbol: q).",
        },
        "p": {
            "type": ["number", "null"],
            "exclusiveMinimum": 0.0,
            "exclusiveMaximum": 1.0,
            "description": "Thinning or mixture weight probability (symbol: p).",
        },
        "a": {"type": ["number", "null"], "minimum": 0.0, "description": "Uniform exposure lower bound (symbol: a)."},
        "b": {"type": ["number", "null"], "exclusiveMinimum": 0.0, "description": "Uniform exposure upper bound (symbol: b)."},
        "mix_family": {
            "type": ["string", "null"],
            "enum": ["N", "Exp", None],
            "description": "Component family for two_rv_mixture (symbol: mix_family).",
        },
        "mu1": {"type": ["number", "null"], "description": "Normal component 1 mean (symbol: mu_1)."},
        "var1": {"type": ["number", "null"], "exclusiveMinimum": 0.0, "description": "Normal component 1 variance (symbol: sigma_1^2)."},
        "mu2": {"type": ["number", "null"], "description": "Normal component 2 mean (symbol: mu_2)."},
        "var2": {"type": ["number", "null"], "exclusiveMinimum": 0.0, "description": "Normal component 2 variance (symbol: sigma_2^2)."},
        "alpha1": {"type": ["number", "null"], "exclusiveMinimum": 0.0, "description": "Exp component 1 rate (symbol: alpha_1)."},
        "alpha2": {"type": ["number", "null"], "exclusiveMinimum": 0.0, "description": "Exp component 2 rate (symbol: alpha_2)."},
        "k_lo": {"type": ["number", "null"], "description": "Lower inclusive bound (null for -inf) (symbol: k_lo)."},
        "k_hi": {"type": ["number", "null"], "description": "Upper inclusive bound (null for +inf) (symbol: k_hi)."},
    },
}


def validate_s06_g08(params: dict[str, Any]) -> None:
    mm = params["model_mode"]
    if mm == "pois_binom_thin":
        if params.get("lam") is None or params.get("p") is None:
            raise ValueError("pois_binom_thin requires lam and p")
    elif mm == "binom_binom_thin":
        if params.get("m") is None or params.get("q") is None or params.get("p") is None:
            raise ValueError("binom_binom_thin requires m, q, p")
    elif mm == "pois_uniform_exp":
        if params.get("lam") is None or params.get("a") is None or params.get("b") is None:
            raise ValueError("pois_uniform_exp requires lam, a, b")
        if params["a"] >= params["b"]:
            raise ValueError("pois_uniform_exp requires a < b")
    else:
        mf = params.get("mix_family")
        if params.get("p") is None or mf not in ("N", "Exp"):
            raise ValueError("two_rv_mixture requires p and mix_family in {'N', 'Exp'}")
        if mf == "N":
            for k in ("mu1", "var1", "mu2", "var2"):
                if params.get(k) is None:
                    raise ValueError(f"two_rv_mixture (N) requires {k}")
        else:
            if params.get("alpha1") is None or params.get("alpha2") is None:
                raise ValueError("two_rv_mixture (Exp) requires alpha1, alpha2")

    k_lo, k_hi = params.get("k_lo"), params.get("k_hi")
    if k_lo is None and k_hi is None:
        raise ValueError("At least one of k_lo, k_hi must be finite")
    if k_lo is not None and k_hi is not None and k_lo > k_hi:
        raise ValueError("k_lo must be <= k_hi")


def batch_s06_g08(
    params: dict[str, Any], batch_size: int, rng: np.random.Generator
) -> tuple[int, int]:
    mm = params["model_mode"]
    if mm == "pois_binom_thin":
        n_stage1 = rng.poisson(float(params["lam"]), size=batch_size)
        x = rng.binomial(n_stage1, float(params["p"])).astype(np.float64)
    elif mm == "binom_binom_thin":
        n_stage1 = rng.binomial(int(params["m"]), float(params["q"]), size=batch_size)
        x = rng.binomial(n_stage1, float(params["p"])).astype(np.float64)
    elif mm == "pois_uniform_exp":
        t_stage1 = rng.uniform(float(params["a"]), float(params["b"]), size=batch_size)
        x = rng.poisson(float(params["lam"]) * t_stage1).astype(np.float64)
    else:
        ind = rng.random(batch_size) < float(params["p"])
        if params["mix_family"] == "N":
            w1 = rng.normal(float(params["mu1"]), math.sqrt(float(params["var1"])), size=batch_size)
            w2 = rng.normal(float(params["mu2"]), math.sqrt(float(params["var2"])), size=batch_size)
        else:
            w1 = rng.exponential(1.0 / float(params["alpha1"]), size=batch_size)
            w2 = rng.exponential(1.0 / float(params["alpha2"]), size=batch_size)
        x = np.where(ind, w1, w2)

    mask = np.ones(batch_size, dtype=bool)
    if params.get("k_lo") is not None:
        mask &= x >= float(params["k_lo"])
    if params.get("k_hi") is not None:
        mask &= x <= float(params["k_hi"])
    return int(mask.sum()), batch_size


S06_G08_SPEC = SimulatorSpec(
    gen_id="S06-G08",
    section=6,
    title="Hierarchical Compound, Thinned & Mixture Distributions",
    verification_mode="Exact",
    param_schema=S06_G08_SCHEMA,
    validate_fn=validate_s06_g08,
    batch_fn=batch_s06_g08,
    anchor_tests=[
        AnchorCase(
            name="q178_pois_uniform_exp",
            params={
                "model_mode": "pois_uniform_exp",
                "lam": 2.0,
                "a": 3.0,
                "b": 8.0,
                "k_lo": 0.0,
                "k_hi": 10.0,
            },
            expected=0.48761308241572604,
        ),
        AnchorCase(
            name="q175_pois_binom_thin",
            params={
                "model_mode": "pois_binom_thin",
                "lam": 10.0,
                "p": 0.4,
                "k_lo": 0.0,
                "k_hi": 3.0,
            },
            expected=0.43347012036670896,
        ),
        AnchorCase(
            name="binom_binom_thin",
            params={
                "model_mode": "binom_binom_thin",
                "m": 20,
                "q": 0.5,
                "p": 0.4,
                "k_lo": 2.0,
                "k_hi": 5.0,
            },
            expected=0.7350324951831384,
        ),
        AnchorCase(
            name="two_rv_mixture_normal",
            params={
                "model_mode": "two_rv_mixture",
                "p": 0.3,
                "mix_family": "N",
                "mu1": 0.0,
                "var1": 1.0,
                "mu2": 3.0,
                "var2": 4.0,
                "k_lo": 1.0,
                "k_hi": 4.0,
            },
            expected=0.4205521199466764,
        ),
        AnchorCase(
            name="two_rv_mixture_exp",
            params={
                "model_mode": "two_rv_mixture",
                "p": 0.5,
                "mix_family": "Exp",
                "alpha1": 1.0,
                "alpha2": 2.0,
                "k_lo": 1.0,
                "k_hi": None,
            },
            expected=0.2516073622040275,
        ),
    ],
    invalid_param_cases=[
        {
            "model_mode": "pois_uniform_exp",
            "lam": 2.0,
            "a": 8.0,
            "b": 3.0,
            "k_lo": 0.0,
            "k_hi": 10.0,
        },
        {
            "model_mode": "two_rv_mixture",
            "p": 0.5,
            "mix_family": "N",
            "mu1": 0.0,
            "k_lo": 0.0,
            "k_hi": 1.0,
        },
    ],
)


# ---------------------------------------------------------------------------
# S06-G09: Consecutive-Run Stopping-Time Probabilities
# ---------------------------------------------------------------------------

S06_G09_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["p", "r", "n", "op_e"],
    "properties": {
        "p": {
            "type": "number",
            "exclusiveMinimum": 0.0,
            "exclusiveMaximum": 1.0,
            "description": "Success probability per Bernoulli trial (symbol: p). MC-safe: 0.1..0.8.",
        },
        "r": {
            "type": "integer",
            "minimum": 1,
            "maximum": 20,
            "description": "Required consecutive successes run length (symbol: r). MC-safe: 2..5.",
        },
        "n": {
            "type": "integer",
            "minimum": 1,
            "maximum": 5000,
            "description": "Trial horizon n >= r (symbol: n). MC-safe: r..2000.",
        },
        "op_e": {
            "type": "string",
            "enum": ["le", "gt", "eq"],
            "description": "Stopping time comparison T <= n, T > n, or T == n (symbol: op_E).",
        },
    },
}


def validate_s06_g09(params: dict[str, Any]) -> None:
    if params["n"] < params["r"]:
        raise ValueError(f"n ({params['n']}) must be >= r ({params['r']})")


def batch_s06_g09(
    params: dict[str, Any], batch_size: int, rng: np.random.Generator
) -> tuple[int, int]:
    p, r, n, op_e = float(params["p"]), int(params["r"]), int(params["n"]), params["op_e"]
    streak = np.zeros(batch_size, dtype=np.int32)
    first_hit = np.full(batch_size, n + 1, dtype=np.int32)
    active = np.ones(batch_size, dtype=bool)

    for start in range(0, n, 64):
        idx_act = np.flatnonzero(active)
        if idx_act.size == 0:
            break
        cols = min(64, n - start)
        flips = rng.random((idx_act.size, cols)) < p
        s_act = streak[idx_act]
        fh_act = first_hit[idx_act]
        for c in range(cols):
            s_act = np.where(flips[:, c], s_act + 1, 0)
            newly_hit = (s_act == r) & (fh_act > n)
            if np.any(newly_hit):
                fh_act[newly_hit] = start + c + 1
        streak[idx_act] = s_act
        first_hit[idx_act] = fh_act
        active[idx_act] = fh_act > n

    if op_e == "le":
        mask = first_hit <= n
    elif op_e == "gt":
        mask = first_hit > n
    else:
        mask = first_hit == n
    return int(mask.sum()), batch_size


S06_G09_SPEC = SimulatorSpec(
    gen_id="S06-G09",
    section=6,
    title="Consecutive-Run Stopping-Time Probabilities",
    verification_mode="Exact",
    param_schema=S06_G09_SCHEMA,
    validate_fn=validate_s06_g09,
    batch_fn=batch_s06_g09,
    anchor_tests=[
        AnchorCase(
            name="q172_le",
            params={"p": 0.5, "r": 2, "n": 6, "op_e": "le"},
            expected=0.671875,  # 43/64
        ),
        AnchorCase(
            name="q172_gt",
            params={"p": 0.5, "r": 2, "n": 6, "op_e": "gt"},
            expected=0.328125,  # 21/64
        ),
        AnchorCase(
            name="q172_eq",
            params={"p": 0.5, "r": 2, "n": 6, "op_e": "eq"},
            expected=0.078125,  # 5/64
        ),
    ],
    invalid_param_cases=[
        {"p": 0.5, "r": 4, "n": 3, "op_e": "le"},
    ],
)


# ---------------------------------------------------------------------------
# S06-G10: Indicator-Method Symmetric Matching & Occupancy Probabilities
# ---------------------------------------------------------------------------

S06_G10_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["model_type", "n", "k_lo", "k_hi"],
    "properties": {
        "model_type": {
            "type": "string",
            "enum": ["permutation_matching", "balls_in_bins"],
            "description": "Occupancy/matching model (symbol: model_type).",
        },
        "n": {
            "type": "integer",
            "minimum": 2,
            "maximum": 200,
            "description": "Number of items/envelopes or boxes (symbol: n). MC-safe: 4..60.",
        },
        "m": {
            "type": ["integer", "null"],
            "minimum": 1,
            "maximum": 500,
            "description": "Number of balls for balls_in_bins (symbol: m). MC-safe: 4..150.",
        },
        "k_lo": {
            "type": "integer",
            "minimum": 0,
            "description": "Lower inclusive count bound (symbol: k_lo).",
        },
        "k_hi": {
            "type": "integer",
            "minimum": 0,
            "description": "Upper inclusive count bound (symbol: k_hi).",
        },
    },
}


def validate_s06_g10(params: dict[str, Any]) -> None:
    n, k_lo, k_hi = params["n"], params["k_lo"], params["k_hi"]
    if k_lo > k_hi or k_hi > n:
        raise ValueError("Require 0 <= k_lo <= k_hi <= n")
    if params["model_type"] == "balls_in_bins" and params.get("m") is None:
        raise ValueError("balls_in_bins requires m >= 1")


def batch_s06_g10(
    params: dict[str, Any], batch_size: int, rng: np.random.Generator
) -> tuple[int, int]:
    n, k_lo, k_hi = int(params["n"]), int(params["k_lo"]), int(params["k_hi"])
    if params["model_type"] == "permutation_matching":
        perms = np.argsort(rng.random((batch_size, n)), axis=1)
        x = (perms == np.arange(n)[None, :]).sum(axis=1)
    else:
        m = int(params["m"])
        balls = rng.integers(0, n, size=(batch_size, m))
        sb = np.sort(balls, axis=1)
        occupied = 1 + (sb[:, 1:] != sb[:, :-1]).sum(axis=1)
        x = n - occupied
    mask = (x >= k_lo) & (x <= k_hi)
    return int(mask.sum()), batch_size


S06_G10_SPEC = SimulatorSpec(
    gen_id="S06-G10",
    section=6,
    title="Indicator-Method Symmetric Matching & Occupancy Probabilities",
    verification_mode="Exact",
    param_schema=S06_G10_SCHEMA,
    validate_fn=validate_s06_g10,
    batch_fn=batch_s06_g10,
    anchor_tests=[
        AnchorCase(
            name="q158_balls_in_bins",
            params={"model_type": "balls_in_bins", "n": 40, "m": 80, "k_lo": 0, "k_hi": 5},
            expected=0.5615261928851624,
        ),
        AnchorCase(
            name="q157_permutation_matching_derangement",
            params={"model_type": "permutation_matching", "n": 10, "k_lo": 0, "k_hi": 0},
            expected=0.3678794642857143,
        ),
    ],
    invalid_param_cases=[
        {"model_type": "balls_in_bins", "n": 10, "k_lo": 0, "k_hi": 5},
        {"model_type": "permutation_matching", "n": 5, "k_lo": 3, "k_hi": 6},
    ],
)


# ---------------------------------------------------------------------------
# S06-G11: Bivariate Jacobian Transformations — Linear & Sum-Ratio Families
# ---------------------------------------------------------------------------

S06_G11_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["transform_mode", "source_dist"],
    "properties": {
        "transform_mode": {
            "type": "string",
            "enum": ["sum_ratio", "linear"],
            "description": "Transformation mode (symbol: transform_mode).",
        },
        "source_dist": {
            "type": "string",
            "enum": ["Gamma", "U", "Exp"],
            "description": "Source distribution of independent X, Y (symbol: source_dist).",
        },
        "r1": {"type": ["integer", "null"], "minimum": 1, "description": "Gamma shape 1 (symbol: r_1)."},
        "r2": {"type": ["integer", "null"], "minimum": 1, "description": "Gamma shape 2 (symbol: r_2)."},
        "alpha": {"type": ["number", "null"], "exclusiveMinimum": 0.0, "description": "Common Gamma rate (symbol: alpha)."},
        "alpha1": {"type": ["number", "null"], "exclusiveMinimum": 0.0, "description": "Exp rate 1 (symbol: alpha_1)."},
        "alpha2": {"type": ["number", "null"], "exclusiveMinimum": 0.0, "description": "Exp rate 2 (symbol: alpha_2)."},
        "a": {"type": ["number", "null"], "description": "Linear coeff a in U=aX+bY (symbol: a)."},
        "b": {"type": ["number", "null"], "description": "Linear coeff b in U=aX+bY (symbol: b)."},
        "c": {"type": ["number", "null"], "description": "Linear coeff c in V=cX+dY (symbol: c)."},
        "d": {"type": ["number", "null"], "description": "Linear coeff d in V=cX+dY (symbol: d)."},
        "u1": {"type": ["number", "null"], "description": "Lower bound on U (null for -inf) (symbol: u_1)."},
        "u2": {"type": ["number", "null"], "description": "Upper bound on U (null for +inf) (symbol: u_2)."},
        "v1": {"type": ["number", "null"], "description": "Lower bound on V (null for -inf) (symbol: v_1)."},
        "v2": {"type": ["number", "null"], "description": "Upper bound on V (null for +inf) (symbol: v_2)."},
    },
}


def validate_s06_g11(params: dict[str, Any]) -> None:
    tm = params["transform_mode"]
    sd = params["source_dist"]
    if tm == "sum_ratio":
        if sd != "Gamma":
            raise ValueError("sum_ratio requires source_dist='Gamma'")
        if params.get("r1") is None or params.get("r2") is None or params.get("alpha") is None:
            raise ValueError("sum_ratio requires r1, r2, alpha")
    else:
        if sd not in ("U", "Exp"):
            raise ValueError("linear requires source_dist in {'U', 'Exp'}")
        if sd == "Exp" and (params.get("alpha1") is None or params.get("alpha2") is None):
            raise ValueError("linear (Exp) requires alpha1, alpha2")
        for k in ("a", "b", "c", "d"):
            if params.get(k) is None:
                raise ValueError(f"linear requires {k}")
        if params["a"] * params["d"] - params["b"] * params["c"] == 0.0:
            raise ValueError("Determinant a*d - b*c must be nonzero")
    u1, u2 = params.get("u1"), params.get("u2")
    v1, v2 = params.get("v1"), params.get("v2")
    if u1 is not None and u2 is not None and u1 >= u2:
        raise ValueError("u1 must be < u2")
    if v1 is not None and v2 is not None and v1 >= v2:
        raise ValueError("v1 must be < v2")


def batch_s06_g11(
    params: dict[str, Any], batch_size: int, rng: np.random.Generator
) -> tuple[int, int]:
    tm = params["transform_mode"]
    sd = params["source_dist"]
    if sd == "Gamma":
        scale = 1.0 / float(params["alpha"])
        x = rng.gamma(float(params["r1"]), scale, size=batch_size)
        y = rng.gamma(float(params["r2"]), scale, size=batch_size)
    elif sd == "U":
        x = rng.uniform(0.0, 1.0, size=batch_size)
        y = rng.uniform(0.0, 1.0, size=batch_size)
    else:
        x = rng.exponential(1.0 / float(params["alpha1"]), size=batch_size)
        y = rng.exponential(1.0 / float(params["alpha2"]), size=batch_size)

    if tm == "sum_ratio":
        u = x + y
        v = x / u
    else:
        u = float(params["a"]) * x + float(params["b"]) * y
        v = float(params["c"]) * x + float(params["d"]) * y

    mask = np.ones(batch_size, dtype=bool)
    if params.get("u1") is not None:
        mask &= u >= float(params["u1"])
    if params.get("u2") is not None:
        mask &= u <= float(params["u2"])
    if params.get("v1") is not None:
        mask &= v >= float(params["v1"])
    if params.get("v2") is not None:
        mask &= v <= float(params["v2"])
    return int(mask.sum()), batch_size


S06_G11_SPEC = SimulatorSpec(
    gen_id="S06-G11",
    section=6,
    title="Bivariate Jacobian Transformations — Linear & Sum-Ratio Families",
    verification_mode="Exact",
    param_schema=S06_G11_SCHEMA,
    validate_fn=validate_s06_g11,
    batch_fn=batch_s06_g11,
    anchor_tests=[
        AnchorCase(
            name="ex6_25_sum_ratio_gamma",
            params={
                "transform_mode": "sum_ratio",
                "source_dist": "Gamma",
                "r1": 1,
                "r2": 1,
                "alpha": 1.0,
                "u1": 0.0,
                "u2": 2.0,
                "v1": 0.2,
                "v2": 0.7,
            },
            expected=0.29699707514508095,
        ),
        AnchorCase(
            name="linear_uniform",
            params={
                "transform_mode": "linear",
                "source_dist": "U",
                "a": 1.0,
                "b": 1.0,
                "c": 1.0,
                "d": -1.0,
                "u1": 0.0,
                "u2": 1.0,
                "v1": -2.0,
                "v2": 2.0,
            },
            expected=0.5,
        ),
        AnchorCase(
            name="linear_exp",
            params={
                "transform_mode": "linear",
                "source_dist": "Exp",
                "alpha1": 1.0,
                "alpha2": 2.0,
                "a": 1.0,
                "b": 1.0,
                "c": 1.0,
                "d": -1.0,
                "u1": 0.0,
                "u2": 1.0,
                "v1": 0.0,
                "v2": None,
            },
            expected=0.22841466452168846,
        ),
    ],
    invalid_param_cases=[
        {
            "transform_mode": "linear",
            "source_dist": "U",
            "a": 1.0,
            "b": 2.0,
            "c": 2.0,
            "d": 4.0,
            "u1": 0.0,
            "u2": 1.0,
        },
        {
            "transform_mode": "sum_ratio",
            "source_dist": "U",
            "u1": 0.0,
            "u2": 1.0,
        },
    ],
)


# ---------------------------------------------------------------------------
# S06-G12: Polar & Box-Muller Bivariate Jacobian Transformations
# ---------------------------------------------------------------------------

S06_G12_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["sigma", "r1", "theta1", "theta2"],
    "properties": {
        "sigma": {
            "type": "number",
            "exclusiveMinimum": 0.0,
            "description": "Common standard deviation of independent X, Y ~ N(0, sigma^2) (symbol: sigma). MC-safe: 0.5..25.",
        },
        "r1": {
            "type": "number",
            "minimum": 0.0,
            "description": "Lower radial bound r_1 >= 0 (symbol: r_1).",
        },
        "r2": {
            "type": ["number", "null"],
            "exclusiveMinimum": 0.0,
            "description": "Upper radial bound r_2 > r_1 (null for +inf) (symbol: r_2).",
        },
        "theta1": {
            "type": "number",
            "minimum": 0.0,
            "description": "Lower angular bound in [0, 2*pi) (symbol: theta_1).",
        },
        "theta2": {
            "type": "number",
            "exclusiveMinimum": 0.0,
            "maximum": 2.0 * math.pi + 1e-9,
            "description": "Upper angular bound in (theta_1, 2*pi] (symbol: theta_2).",
        },
    },
}


def validate_s06_g12(params: dict[str, Any]) -> None:
    if params.get("r2") is not None and params["r2"] <= params["r1"]:
        raise ValueError("r2 must be > r1")
    if params["theta1"] >= params["theta2"]:
        raise ValueError("theta1 must be < theta2")


def batch_s06_g12(
    params: dict[str, Any], batch_size: int, rng: np.random.Generator
) -> tuple[int, int]:
    sigma = float(params["sigma"])
    x = rng.normal(0.0, sigma, size=batch_size)
    y = rng.normal(0.0, sigma, size=batch_size)
    r = np.hypot(x, y)
    theta = np.arctan2(y, x) % (2.0 * math.pi)
    mask = (r >= float(params["r1"])) & (theta >= float(params["theta1"])) & (theta <= float(params["theta2"]))
    if params.get("r2") is not None:
        mask &= r <= float(params["r2"])
    return int(mask.sum()), batch_size


S06_G12_SPEC = SimulatorSpec(
    gen_id="S06-G12",
    section=6,
    title="Polar & Box-Muller Bivariate Jacobian Transformations",
    verification_mode="Exact",
    param_schema=S06_G12_SCHEMA,
    validate_fn=validate_s06_g12,
    batch_fn=batch_s06_g12,
    anchor_tests=[
        AnchorCase(
            name="q181b_disk",
            params={
                "sigma": 9.0,
                "r1": 0.0,
                "r2": 6.0,
                "theta1": 0.0,
                "theta2": 2.0 * math.pi,
            },
            expected=0.19926259708319194,
        ),
        AnchorCase(
            name="annulus_sector",
            params={
                "sigma": 2.0,
                "r1": 1.0,
                "r2": 3.0,
                "theta1": 0.0,
                "theta2": math.pi / 2.0,
            },
            expected=0.13946110880656143,
        ),
    ],
    invalid_param_cases=[
        {
            "sigma": 2.0,
            "r1": 3.0,
            "r2": 1.0,
            "theta1": 0.0,
            "theta2": math.pi,
        },
        {
            "sigma": 2.0,
            "r1": 0.0,
            "r2": 2.0,
            "theta1": 2.0,
            "theta2": 1.0,
        },
    ],
)


SPECS: list[SimulatorSpec] = [
    S06_G01_SPEC,
    S06_G02_SPEC,
    S06_G03_SPEC,
    S06_G04_SPEC,
    S06_G05_SPEC,
    S06_G06_SPEC,
    S06_G07_SPEC,
    S06_G08_SPEC,
    S06_G09_SPEC,
    S06_G10_SPEC,
    S06_G11_SPEC,
    S06_G12_SPEC,
]
