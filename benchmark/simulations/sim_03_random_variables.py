"""Monte Carlo simulators for Section 03: Random variables and their distributions.

Covers S03-G01 through S03-G08. Every `batch_*` function implements only the
primitive random experiment using vectorized NumPy and `simulations.base` helpers.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from simulations.base import (
    AnchorCase,
    SimulatorSpec,
    rejection_sample_1d,
    sample_categorical_batch,
)

# ---------------------------------------------------------------------------
# S03-G01: Multi-Category Urn Sampling & Linear Payoff Distributions
# ---------------------------------------------------------------------------

S03_G01_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["counts", "payoffs", "n", "sampling_mode", "query_mode"],
    "properties": {
        "counts": {
            "type": "array",
            "minItems": 2,
            "maxItems": 20,
            "items": {"type": "integer", "minimum": 1, "maximum": 200},
            "description": "Category counts (symbol: N = (N_1, ..., N_K)). MC-safe: K in 2..6, sum N_j <= 100.",
        },
        "payoffs": {
            "type": "array",
            "minItems": 2,
            "maxItems": 20,
            "items": {"type": "number"},
            "description": "Category payoffs (symbol: w = (w_1, ..., w_K)). MC-safe: w_j in [-20, 20].",
        },
        "n": {
            "type": "integer",
            "minimum": 1,
            "maximum": 100,
            "description": "Number of drawn items (symbol: n). Require n <= sum(counts) if without_replacement.",
        },
        "sampling_mode": {
            "type": "string",
            "enum": ["without_replacement", "with_replacement"],
            "description": "Urn sampling regime (symbol: m).",
        },
        "query_mode": {
            "type": "string",
            "enum": ["point", "interval", "cdf", "mean_multiple", "std_dev"],
            "description": "Probability query type (symbol: q).",
        },
        "a": {
            "type": ["number", "null"],
            "description": "Target value for 'point' or lower bound for 'interval' (symbol: a).",
        },
        "b": {
            "type": ["number", "null"],
            "description": "Upper bound for 'interval' or 'cdf' (symbol: b).",
        },
        "kappa": {
            "type": ["number", "null"],
            "exclusiveMinimum": 0.0,
            "description": "Positive multiplier for 'mean_multiple' or 'std_dev' (symbol: kappa).",
        },
    },
}


def _s03_g01_moments(
    counts: list[int], payoffs: list[float], n: int, sampling_mode: str
) -> tuple[float, float]:
    n_total = sum(counts)
    probs = [c / n_total for c in counts]
    w_bar = sum(w * p for w, p in zip(payoffs, probs))
    var_w = sum((w * w) * p for w, p in zip(payoffs, probs)) - w_bar * w_bar
    mu_x = n * w_bar
    if sampling_mode == "with_replacement":
        var_x = n * var_w
    else:
        var_x = n * var_w * (n_total - n) / (n_total - 1) if n_total > 1 else 0.0
    return mu_x, max(0.0, var_x)


def validate_s03_g01(params: dict[str, Any]) -> None:
    counts = params["counts"]
    payoffs = params["payoffs"]
    n = params["n"]
    sampling_mode = params["sampling_mode"]
    query_mode = params["query_mode"]
    if len(counts) != len(payoffs):
        raise ValueError(f"counts length ({len(counts)}) must equal payoffs length ({len(payoffs)})")
    n_total = sum(counts)
    if sampling_mode == "without_replacement" and n > n_total:
        raise ValueError(f"n ({n}) must be <= total urn size ({n_total}) for without_replacement")
    mu_x, var_x = _s03_g01_moments(counts, payoffs, n, sampling_mode)
    a, b, kappa = params.get("a"), params.get("b"), params.get("kappa")
    if query_mode == "point":
        if a is None:
            raise ValueError("a is required when query_mode='point'")
    elif query_mode == "interval":
        if a is None or b is None or a > b:
            raise ValueError(f"a <= b required when query_mode='interval' (got a={a}, b={b})")
    elif query_mode == "cdf":
        if b is None:
            raise ValueError("b is required when query_mode='cdf'")
    elif query_mode == "mean_multiple":
        if kappa is None or kappa <= 0.0:
            raise ValueError("kappa > 0 required when query_mode='mean_multiple'")
        if mu_x <= 0.0:
            raise ValueError(f"mu_X ({mu_x}) must be > 0 for query_mode='mean_multiple'")
    elif query_mode == "std_dev":
        if kappa is None or kappa <= 0.0:
            raise ValueError("kappa > 0 required when query_mode='std_dev'")
        if var_x <= 0.0:
            raise ValueError(f"var_X ({var_x}) must be > 0 for query_mode='std_dev'")


def batch_s03_g01(
    params: dict[str, Any], batch_size: int, rng: np.random.Generator
) -> tuple[int, int]:
    counts = params["counts"]
    payoffs = params["payoffs"]
    n = params["n"]
    sampling_mode = params["sampling_mode"]
    query_mode = params["query_mode"]

    urn_w = np.repeat(
        np.asarray(payoffs, dtype=np.float64),
        np.asarray(counts, dtype=np.int64),
    )
    n_total = urn_w.size

    if sampling_mode == "with_replacement":
        idx = rng.integers(0, n_total, size=(batch_size, n))
        x = urn_w[idx].sum(axis=1)
    else:
        keys = rng.random((batch_size, n_total))
        idx = np.argpartition(keys, n - 1, axis=1)[:, :n]
        x = urn_w[idx].sum(axis=1)

    if query_mode == "point":
        a = float(params["a"])
        mask = np.abs(x - a) <= 1e-9
    elif query_mode == "interval":
        a = float(params["a"])
        b = float(params["b"])
        mask = (x >= a - 1e-12) & (x <= b + 1e-12)
    elif query_mode == "cdf":
        b = float(params["b"])
        mask = x <= b + 1e-12
    elif query_mode == "mean_multiple":
        kappa = float(params["kappa"])
        mu_x, _ = _s03_g01_moments(counts, payoffs, n, sampling_mode)
        mask = x > kappa * mu_x
    else:
        kappa = float(params["kappa"])
        mu_x, var_x = _s03_g01_moments(counts, payoffs, n, sampling_mode)
        mask = np.abs(x - mu_x) >= kappa * math.sqrt(var_x) - 1e-12

    return int(mask.sum()), batch_size


S03_G01_SPEC = SimulatorSpec(
    gen_id="S03-G01",
    section=3,
    title="Multi-Category Urn Sampling & Linear Payoff Distributions",
    verification_mode="Exact",
    param_schema=S03_G01_SCHEMA,
    validate_fn=validate_s03_g01,
    batch_fn=batch_s03_g01,
    method_flags=[],
    default_batch_size=200_000,
    max_raw=5_000_000,
    anchor_tests=[
        AnchorCase(
            name="q38_point_neg6",
            params={
                "counts": [5, 5, 5],
                "payoffs": [-3, 2, 1],
                "n": 2,
                "sampling_mode": "without_replacement",
                "query_mode": "point",
                "a": -6,
            },
            expected=0.0952380952,  # C(5,2)/C(15,2) = 2/21
        ),
        AnchorCase(
            name="q38_point_neg2",
            params={
                "counts": [5, 5, 5],
                "payoffs": [-3, 2, 1],
                "n": 2,
                "sampling_mode": "without_replacement",
                "query_mode": "point",
                "a": -2,
            },
            expected=0.2380952381,  # 5*5/C(15,2) = 5/21
        ),
        AnchorCase(
            name="q54_mean_multiple",
            params={
                "counts": [5, 15],
                "payoffs": [1, 0],
                "n": 3,
                "sampling_mode": "without_replacement",
                "query_mode": "mean_multiple",
                "kappa": 1.0,
            },
            expected=0.6008771930,  # 137/228
        ),
        AnchorCase(
            name="interval_without_repl",
            params={
                "counts": [5, 15],
                "payoffs": [1, 0],
                "n": 3,
                "sampling_mode": "without_replacement",
                "query_mode": "interval",
                "a": 1,
                "b": 2,
            },
            expected=0.5921052632,  # (C(5,1)C(15,2)+C(5,2)C(15,1))/C(20,3)
        ),
        AnchorCase(
            name="cdf_with_repl",
            params={
                "counts": [5, 15],
                "payoffs": [1, 0],
                "n": 3,
                "sampling_mode": "with_replacement",
                "query_mode": "cdf",
                "b": 1,
            },
            expected=0.84375,  # 0.75^3 + 3*0.25*0.75^2
        ),
        AnchorCase(
            name="std_dev_without_repl",
            params={
                "counts": [5, 15],
                "payoffs": [1, 0],
                "n": 3,
                "sampling_mode": "without_replacement",
                "query_mode": "std_dev",
                "kappa": 1.0,
            },
            expected=0.5394736842,  # 1 - C(5,1)C(15,2)/C(20,3)
        ),
    ],
    invalid_param_cases=[
        {
            "counts": [5, 5],
            "payoffs": [1, 0],
            "n": 11,
            "sampling_mode": "without_replacement",
            "query_mode": "cdf",
            "b": 1,
        },
        {
            "counts": [5, 5],
            "payoffs": [1, -1],
            "n": 2,
            "sampling_mode": "with_replacement",
            "query_mode": "mean_multiple",
            "kappa": 1.0,
        },
    ],
)

# ---------------------------------------------------------------------------
# S03-G02: Discrete Order Statistics (Minimum & Maximum) of i.i.d. Trials
# ---------------------------------------------------------------------------

S03_G02_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["a", "b", "k", "stat", "query_mode"],
    "properties": {
        "a": {
            "type": "integer",
            "description": "Minimum support integer (symbol: a).",
        },
        "b": {
            "type": "integer",
            "description": "Maximum support integer, b > a (symbol: b).",
        },
        "probs": {
            "type": ["array", "null"],
            "minItems": 2,
            "items": {"type": "number", "minimum": 0.0, "maximum": 1.0},
            "description": "Single-trial PMF on {a,...,b}; null for uniform DU(a,b) (symbol: p).",
        },
        "k": {
            "type": "integer",
            "minimum": 2,
            "maximum": 50,
            "description": "Number of i.i.d. discrete trials (symbol: k). MC-safe: 2..12.",
        },
        "stat": {
            "type": "string",
            "enum": ["min", "max"],
            "description": "Order statistic type: minimum or maximum (symbol: stat).",
        },
        "query_mode": {
            "type": "string",
            "enum": ["point", "cdf", "interval", "std_dev"],
            "description": "Probability query mode (symbol: q).",
        },
        "x1": {
            "type": ["integer", "null"],
            "description": "Target integer for 'point' or lower bound for 'interval' (symbol: x_1).",
        },
        "x2": {
            "type": ["integer", "null"],
            "description": "Upper bound integer for 'cdf' or 'interval' (symbol: x_2).",
        },
        "kappa": {
            "type": ["number", "null"],
            "exclusiveMinimum": 0.0,
            "description": "Positive multiplier for 'std_dev' (symbol: kappa).",
        },
    },
}


def _s03_g02_moments(
    a: int, b: int, probs: list[float] | None, k: int, stat: str
) -> tuple[float, float]:
    m = b - a + 1
    p_vec = [1.0 / m] * m if probs is None else list(probs)
    if stat == "max":
        cum = 0.0
        prev_pow = 0.0
        pmf_x = []
        for pj in p_vec:
            cum += pj
            cur_pow = cum**k
            pmf_x.append(cur_pow - prev_pow)
            prev_pow = cur_pow
    else:
        surv = 1.0
        pmf_x = []
        for idx in range(m):
            cur_pow = surv**k
            surv = max(0.0, surv - p_vec[idx])
            next_pow = surv**k
            pmf_x.append(cur_pow - next_pow)
    xs = [a + i for i in range(m)]
    mu_x = sum(x * px for x, px in zip(xs, pmf_x))
    var_x = sum((x * x) * px for x, px in zip(xs, pmf_x)) - mu_x * mu_x
    return mu_x, max(0.0, var_x)


def validate_s03_g02(params: dict[str, Any]) -> None:
    a, b, k = params["a"], params["b"], params["k"]
    stat, query_mode = params["stat"], params["query_mode"]
    probs = params.get("probs")
    if a >= b:
        raise ValueError(f"a ({a}) must be < b ({b})")
    m = b - a + 1
    if probs is not None:
        if len(probs) != m:
            raise ValueError(f"probs length ({len(probs)}) must equal b - a + 1 ({m})")
        if abs(sum(probs) - 1.0) > 1e-6:
            raise ValueError(f"probs must sum to 1.0 (got {sum(probs)})")
    x1, x2, kappa = params.get("x1"), params.get("x2"), params.get("kappa")
    if query_mode == "point":
        if x1 is None or x1 < a or x1 > b:
            raise ValueError(f"x1 must satisfy {a} <= x1 <= {b} for query_mode='point'")
    elif query_mode == "cdf":
        if x2 is None or x2 < a or x2 > b:
            raise ValueError(f"x2 must satisfy {a} <= x2 <= {b} for query_mode='cdf'")
    elif query_mode == "interval":
        if x1 is None or x2 is None or x1 < a or x1 > x2 or x2 > b:
            raise ValueError(f"x1, x2 must satisfy {a} <= x1 <= x2 <= {b} for query_mode='interval'")
    elif query_mode == "std_dev":
        if kappa is None or kappa <= 0.0:
            raise ValueError("kappa > 0 required for query_mode='std_dev'")
        _, var_x = _s03_g02_moments(a, b, probs, k, stat)
        if var_x <= 0.0:
            raise ValueError("var_X must be > 0 for query_mode='std_dev'")


def batch_s03_g02(
    params: dict[str, Any], batch_size: int, rng: np.random.Generator
) -> tuple[int, int]:
    a, b, k = params["a"], params["b"], params["k"]
    stat, query_mode = params["stat"], params["query_mode"]
    probs = params.get("probs")

    if probs is None:
        draws = rng.integers(a, b + 1, size=(batch_size, k))
    else:
        draws = a + sample_categorical_batch(probs, batch_size * k, rng).reshape(batch_size, k)

    x = draws.min(axis=1) if stat == "min" else draws.max(axis=1)

    if query_mode == "point":
        mask = x == int(params["x1"])
    elif query_mode == "cdf":
        mask = x <= int(params["x2"])
    elif query_mode == "interval":
        mask = (x >= int(params["x1"])) & (x <= int(params["x2"]))
    else:
        kappa = float(params["kappa"])
        mu_x, var_x = _s03_g02_moments(a, b, probs, k, stat)
        mask = np.abs(x - mu_x) >= kappa * math.sqrt(var_x) - 1e-12

    return int(mask.sum()), batch_size


S03_G02_SPEC = SimulatorSpec(
    gen_id="S03-G02",
    section=3,
    title="Discrete Order Statistics (Minimum & Maximum) of i.i.d. Discrete Trials",
    verification_mode="Exact",
    param_schema=S03_G02_SCHEMA,
    validate_fn=validate_s03_g02,
    batch_fn=batch_s03_g02,
    method_flags=[],
    default_batch_size=200_000,
    max_raw=5_000_000,
    anchor_tests=[
        AnchorCase(
            name="q44_min_point_1",
            params={"a": 1, "b": 6, "k": 2, "stat": "min", "query_mode": "point", "x1": 1},
            expected=0.3055555556,  # 11/36
        ),
        AnchorCase(
            name="q44_min_cdf_3",
            params={"a": 1, "b": 6, "k": 2, "stat": "min", "query_mode": "cdf", "x2": 3},
            expected=0.75,  # 27/36
        ),
        AnchorCase(
            name="max_interval_2_4",
            params={
                "a": 1,
                "b": 6,
                "k": 2,
                "stat": "max",
                "query_mode": "interval",
                "x1": 2,
                "x2": 4,
            },
            expected=0.4166666667,  # (4/6)^2 - (1/6)^2 = 15/36
        ),
        AnchorCase(
            name="nonunif_max_std_dev",
            params={
                "a": 1,
                "b": 4,
                "probs": [0.1, 0.2, 0.3, 0.4],
                "k": 2,
                "stat": "max",
                "query_mode": "std_dev",
                "kappa": 1.0,
            },
            expected=0.09,  # P(X in {1, 2}) = 0.3^2 = 0.09
        ),
    ],
    invalid_param_cases=[
        {"a": 5, "b": 5, "k": 2, "stat": "min", "query_mode": "point", "x1": 5},
        {
            "a": 1,
            "b": 3,
            "probs": [0.5, 0.5],
            "k": 2,
            "stat": "max",
            "query_mode": "cdf",
            "x2": 2,
        },
    ],
)

# ---------------------------------------------------------------------------
# S03-G03: Discrete First-Success & Two-Type Completion Waiting Distributions
# ---------------------------------------------------------------------------

S03_G03_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["p", "wait_mode", "query_mode"],
    "properties": {
        "p": {
            "type": "number",
            "exclusiveMinimum": 0.0,
            "exclusiveMaximum": 1.0,
            "description": "Probability of Type A per independent trial (symbol: p). MC-safe: 0.1..0.9.",
        },
        "wait_mode": {
            "type": "string",
            "enum": ["first_A", "both_types"],
            "description": "Stopping rule: first Type A or both Type A and Type B observed (symbol: wait_mode).",
        },
        "query_mode": {
            "type": "string",
            "enum": ["point", "cdf", "interval", "tail", "mean_multiple", "std_dev"],
            "description": "Probability query mode (symbol: q).",
        },
        "n1": {
            "type": ["integer", "null"],
            "minimum": 1,
            "description": "Target trial count for 'point' or lower bound for 'interval' (symbol: n_1).",
        },
        "n2": {
            "type": ["integer", "null"],
            "minimum": 1,
            "description": "Upper bound for 'cdf', 'interval', or 'tail' (symbol: n_2).",
        },
        "kappa": {
            "type": ["number", "null"],
            "exclusiveMinimum": 0.0,
            "description": "Positive multiplier for 'mean_multiple' or 'std_dev' (symbol: kappa).",
        },
    },
}


def _s03_g03_moments(p: float, wait_mode: str) -> tuple[float, float]:
    if wait_mode == "first_A":
        return 1.0 / p, (1.0 - p) / (p * p)
    mu_x = 1.0 / p + 1.0 / (1.0 - p) - 1.0
    ex2 = (1.0 + p) / ((1.0 - p) ** 2) + (2.0 - p) / (p * p) - 1.0
    return mu_x, max(0.0, ex2 - mu_x * mu_x)


def validate_s03_g03(params: dict[str, Any]) -> None:
    wait_mode = params["wait_mode"]
    query_mode = params["query_mode"]
    min_n = 1 if wait_mode == "first_A" else 2
    n1, n2, kappa = params.get("n1"), params.get("n2"), params.get("kappa")
    if query_mode == "point":
        if n1 is None or n1 < min_n:
            raise ValueError(f"n1 >= {min_n} required for query_mode='point'")
    elif query_mode in ("cdf", "tail"):
        if n2 is None or n2 < min_n:
            raise ValueError(f"n2 >= {min_n} required for query_mode='{query_mode}'")
    elif query_mode == "interval":
        if n1 is None or n2 is None or n1 < min_n or n1 > n2:
            raise ValueError(f"{min_n} <= n1 <= n2 required for query_mode='interval'")
    elif query_mode in ("mean_multiple", "std_dev"):
        if kappa is None or kappa <= 0.0:
            raise ValueError(f"kappa > 0 required for query_mode='{query_mode}'")


def batch_s03_g03(
    params: dict[str, Any], batch_size: int, rng: np.random.Generator
) -> tuple[int, int]:
    p = float(params["p"])
    wait_mode = params["wait_mode"]
    query_mode = params["query_mode"]

    if wait_mode == "first_A":
        # MAST20004 G(p) counts failures before 1st success: X = G + 1
        g = rng.geometric(p, size=batch_size) - 1
        x = g + 1
    else:
        # First trial is Type A with prob p, then wait for first Type B (prob 1-p), or vice versa
        is_a1 = rng.random(batch_size) < p
        n_a = int(is_a1.sum())
        n_b = batch_size - n_a
        x = np.empty(batch_size, dtype=np.int64)
        if n_a > 0:
            x[is_a1] = 1 + rng.geometric(1.0 - p, size=n_a)
        if n_b > 0:
            x[~is_a1] = 1 + rng.geometric(p, size=n_b)

    if query_mode == "point":
        mask = x == int(params["n1"])
    elif query_mode == "cdf":
        mask = x <= int(params["n2"])
    elif query_mode == "interval":
        mask = (x >= int(params["n1"])) & (x <= int(params["n2"]))
    elif query_mode == "tail":
        mask = x > int(params["n2"])
    elif query_mode == "mean_multiple":
        mu_x, _ = _s03_g03_moments(p, wait_mode)
        mask = x > float(params["kappa"]) * mu_x
    else:
        mu_x, var_x = _s03_g03_moments(p, wait_mode)
        mask = np.abs(x - mu_x) >= float(params["kappa"]) * math.sqrt(var_x) - 1e-12

    return int(mask.sum()), batch_size


S03_G03_SPEC = SimulatorSpec(
    gen_id="S03-G03",
    section=3,
    title="Discrete First-Success & Two-Type Completion Waiting Distributions",
    verification_mode="Exact",
    param_schema=S03_G03_SCHEMA,
    validate_fn=validate_s03_g03,
    batch_fn=batch_s03_g03,
    method_flags=[],
    default_batch_size=200_000,
    max_raw=5_000_000,
    anchor_tests=[
        AnchorCase(
            name="q47_first_A_cdf_4",
            params={"p": 1.0 / 6.0, "wait_mode": "first_A", "query_mode": "cdf", "n2": 4},
            expected=0.5177469136,  # 1 - (5/6)^4 = 671/1296
        ),
        AnchorCase(
            name="q57_both_types_mean_multiple",
            params={
                "p": 0.5,
                "wait_mode": "both_types",
                "query_mode": "mean_multiple",
                "kappa": 1.0,
            },
            expected=0.25,  # P(X > 3) = 0.5^3 + 0.5^3
        ),
        AnchorCase(
            name="first_A_point_3",
            params={"p": 0.5, "wait_mode": "first_A", "query_mode": "point", "n1": 3},
            expected=0.125,  # 0.5^3
        ),
        AnchorCase(
            name="first_A_interval_2_4",
            params={
                "p": 0.5,
                "wait_mode": "first_A",
                "query_mode": "interval",
                "n1": 2,
                "n2": 4,
            },
            expected=0.4375,  # 0.5 - 0.5^4
        ),
        AnchorCase(
            name="both_types_tail_4",
            params={"p": 0.4, "wait_mode": "both_types", "query_mode": "tail", "n2": 4},
            expected=0.1552,  # 0.4^4 + 0.6^4
        ),
        AnchorCase(
            name="both_types_std_dev",
            params={"p": 0.5, "wait_mode": "both_types", "query_mode": "std_dev", "kappa": 1.0},
            expected=0.125,  # P(|X - 3| >= sqrt(2)) = P(X >= 5) = 0.125
        ),
    ],
    invalid_param_cases=[
        {"p": 0.5, "wait_mode": "both_types", "query_mode": "point", "n1": 1},
        {"p": 0.5, "wait_mode": "first_A", "query_mode": "interval", "n1": 4, "n2": 2},
    ],
)

# ---------------------------------------------------------------------------
# S03-G04: General Discrete CDF/PMF Normalization, Jump Intervals & Moments
# ---------------------------------------------------------------------------

S03_G04_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["spec_mode", "transform", "query_mode"],
    "properties": {
        "spec_mode": {
            "type": "string",
            "enum": ["cdf_step", "unnorm_finite", "unnorm_geom"],
            "description": "Distribution specification regime (symbol: spec_mode).",
        },
        "x_vals": {
            "type": ["array", "null"],
            "minItems": 2,
            "items": {"type": "number"},
            "description": "Strictly increasing support points (symbol: x_1 < ... < x_m).",
        },
        "cdf_vals": {
            "type": ["array", "null"],
            "minItems": 2,
            "items": {"type": "number", "exclusiveMinimum": 0.0, "maximum": 1.0},
            "description": "Step CDF levels ending at 1.0 for 'cdf_step' (symbol: F).",
        },
        "weights": {
            "type": ["array", "null"],
            "minItems": 2,
            "items": {"type": "number", "exclusiveMinimum": 0.0},
            "description": "Positive unnormalized PMF weights for 'unnorm_finite' (symbol: w).",
        },
        "x0": {
            "type": ["integer", "null"],
            "description": "Starting integer support for 'unnorm_geom' (symbol: x_0).",
        },
        "r": {
            "type": ["number", "null"],
            "exclusiveMinimum": 0.0,
            "exclusiveMaximum": 1.0,
            "description": "Geometric ratio for 'unnorm_geom' (symbol: r).",
        },
        "transform": {
            "type": "string",
            "enum": ["identity", "affine", "quad_abs", "signed_sq"],
            "description": "LOTUS transform psi(x): x, a*x+b, x^2-c*|x|, or x*|x| (symbol: psi).",
        },
        "a": {
            "type": ["number", "null"],
            "description": "Nonzero slope for 'affine' transform (symbol: a).",
        },
        "b": {
            "type": ["number", "null"],
            "description": "Intercept for 'affine' transform (symbol: b).",
        },
        "c": {
            "type": ["number", "null"],
            "description": "Coefficient for 'quad_abs' transform x^2 - c*|x| (symbol: c).",
        },
        "query_mode": {
            "type": "string",
            "enum": ["point", "half_open", "closed", "lotus_threshold", "std_dev"],
            "description": "Probability query mode (symbol: q).",
        },
        "u": {
            "type": ["number", "null"],
            "description": "Target for 'point' or lower bound for 'half_open'/'closed' (symbol: u).",
        },
        "v": {
            "type": ["number", "null"],
            "description": "Upper bound for 'half_open'/'closed' (symbol: v).",
        },
        "kappa": {
            "type": ["number", "null"],
            "exclusiveMinimum": 0.0,
            "description": "Positive multiplier for 'lotus_threshold' or 'std_dev' (symbol: kappa).",
        },
    },
}


def _eval_psi_scalar(x: float, transform: str, a: float | None, b: float | None, c: float | None) -> float:
    if transform == "identity":
        return x
    if transform == "affine":
        return float(a) * x + float(b)
    if transform == "quad_abs":
        return x * x - float(c) * abs(x)
    return x * abs(x)


def _s03_g04_moments(params: dict[str, Any]) -> tuple[float, float]:
    spec_mode = params["spec_mode"]
    transform = params["transform"]
    a, b, c = params.get("a"), params.get("b"), params.get("c")
    if spec_mode in ("cdf_step", "unnorm_finite"):
        x_vals = [float(v) for v in params["x_vals"]]
        if spec_mode == "cdf_step":
            f_vals = [float(v) for v in params["cdf_vals"]]
            probs = [f_vals[0]] + [f_vals[i] - f_vals[i - 1] for i in range(1, len(f_vals))]
        else:
            w_vals = [float(v) for v in params["weights"]]
            w_sum = sum(w_vals)
            probs = [w / w_sum for w in w_vals]
        ys = [_eval_psi_scalar(x, transform, a, b, c) for x in x_vals]
        mu_y = sum(y * p for y, p in zip(ys, probs))
        var_y = sum((y * y) * p for y, p in zip(ys, probs)) - mu_y * mu_y
        return mu_y, max(0.0, var_y)

    # unnorm_geom: P(X = x0 + g) = (1 - r) * r^g for g >= 0
    x0 = int(params["x0"])
    r = float(params["r"])
    # Truncate exact tail when contribution < 1e-15 (since r <= 0.99, fast convergence)
    mu_y = 0.0
    ey2 = 0.0
    prob = 1.0 - r
    g = 0
    while prob > 1e-16 or g < 20:
        x = float(x0 + g)
        y = _eval_psi_scalar(x, transform, a, b, c)
        mu_y += y * prob
        ey2 += (y * y) * prob
        prob *= r
        g += 1
        if g > 10_000 and prob < 1e-15:
            break
    return mu_y, max(0.0, ey2 - mu_y * mu_y)


def validate_s03_g04(params: dict[str, Any]) -> None:
    spec_mode = params["spec_mode"]
    transform = params["transform"]
    query_mode = params["query_mode"]

    if spec_mode == "cdf_step":
        x_vals, cdf_vals = params.get("x_vals"), params.get("cdf_vals")
        if x_vals is None or cdf_vals is None or len(x_vals) != len(cdf_vals):
            raise ValueError("x_vals and cdf_vals of equal length required for 'cdf_step'")
        if any(x_vals[i] >= x_vals[i + 1] for i in range(len(x_vals) - 1)):
            raise ValueError("x_vals must be strictly increasing")
        if any(cdf_vals[i] >= cdf_vals[i + 1] for i in range(len(cdf_vals) - 1)):
            raise ValueError("cdf_vals must be strictly increasing")
        if abs(cdf_vals[-1] - 1.0) > 1e-9:
            raise ValueError(f"cdf_vals[-1] must be 1.0 (got {cdf_vals[-1]})")
    elif spec_mode == "unnorm_finite":
        x_vals, weights = params.get("x_vals"), params.get("weights")
        if x_vals is None or weights is None or len(x_vals) != len(weights):
            raise ValueError("x_vals and weights of equal length required for 'unnorm_finite'")
        if any(x_vals[i] >= x_vals[i + 1] for i in range(len(x_vals) - 1)):
            raise ValueError("x_vals must be strictly increasing")
    elif spec_mode == "unnorm_geom":
        if params.get("x0") is None or params.get("r") is None:
            raise ValueError("x0 and r required for 'unnorm_geom'")

    if transform == "affine":
        a, b = params.get("a"), params.get("b")
        if a is None or a == 0.0 or b is None:
            raise ValueError("a != 0 and b required for transform='affine'")
    elif transform == "quad_abs":
        if params.get("c") is None:
            raise ValueError("c required for transform='quad_abs'")

    u, v, kappa = params.get("u"), params.get("v"), params.get("kappa")
    if query_mode == "point":
        if u is None:
            raise ValueError("u required for query_mode='point'")
    elif query_mode in ("half_open", "closed"):
        if u is None or v is None or u >= v:
            raise ValueError("u < v required for query_mode='half_open'/'closed'")
    elif query_mode in ("lotus_threshold", "std_dev"):
        if kappa is None or kappa <= 0.0:
            raise ValueError("kappa > 0 required for 'lotus_threshold'/'std_dev'")
        mu_y, var_y = _s03_g04_moments(params)
        if query_mode == "lotus_threshold" and mu_y <= 0.0:
            raise ValueError(f"mu_Y ({mu_y}) must be > 0 for query_mode='lotus_threshold'")
        if query_mode == "std_dev" and var_y <= 0.0:
            raise ValueError(f"var_Y ({var_y}) must be > 0 for query_mode='std_dev'")


def batch_s03_g04(
    params: dict[str, Any], batch_size: int, rng: np.random.Generator
) -> tuple[int, int]:
    spec_mode = params["spec_mode"]
    transform = params["transform"]
    query_mode = params["query_mode"]

    if spec_mode == "cdf_step":
        f_arr = np.asarray(params["cdf_vals"], dtype=np.float64)
        probs = np.empty_like(f_arr)
        probs[0] = f_arr[0]
        probs[1:] = f_arr[1:] - f_arr[:-1]
        idx = sample_categorical_batch(probs, batch_size, rng)
        x = np.asarray(params["x_vals"], dtype=np.float64)[idx]
    elif spec_mode == "unnorm_finite":
        w_arr = np.asarray(params["weights"], dtype=np.float64)
        probs = w_arr / w_arr.sum()
        idx = sample_categorical_batch(probs, batch_size, rng)
        x = np.asarray(params["x_vals"], dtype=np.float64)[idx]
    else:
        x0 = int(params["x0"])
        r = float(params["r"])
        g = rng.geometric(1.0 - r, size=batch_size) - 1
        x = (x0 + g).astype(np.float64)

    if transform == "identity":
        y = x
    elif transform == "affine":
        y = float(params["a"]) * x + float(params["b"])
    elif transform == "quad_abs":
        y = x * x - float(params["c"]) * np.abs(x)
    else:
        y = x * np.abs(x)

    if query_mode == "point":
        mask = np.abs(x - float(params["u"])) <= 1e-9
    elif query_mode == "half_open":
        mask = (x > float(params["u"])) & (x <= float(params["v"]))
    elif query_mode == "closed":
        mask = (x >= float(params["u"])) & (x <= float(params["v"]))
    elif query_mode == "lotus_threshold":
        mu_y, _ = _s03_g04_moments(params)
        mask = y > float(params["kappa"]) * mu_y
    else:
        mu_y, var_y = _s03_g04_moments(params)
        mask = np.abs(y - mu_y) >= float(params["kappa"]) * math.sqrt(var_y) - 1e-12

    return int(mask.sum()), batch_size


S03_G04_SPEC = SimulatorSpec(
    gen_id="S03-G04",
    section=3,
    title="General Discrete CDF/PMF Normalization, Jump-Point Intervals & Moment-Threshold Probabilities",
    verification_mode="Exact",
    param_schema=S03_G04_SCHEMA,
    validate_fn=validate_s03_g04,
    batch_fn=batch_s03_g04,
    method_flags=[],
    default_batch_size=200_000,
    max_raw=5_000_000,
    anchor_tests=[
        AnchorCase(
            name="q56_cdf_step_quad_abs_lotus",
            params={
                "spec_mode": "cdf_step",
                "x_vals": [-3, 0, 3, 4],
                "cdf_vals": [0.375, 0.5, 0.75, 1.0],
                "transform": "quad_abs",
                "c": 2.0,
                "query_mode": "lotus_threshold",
                "kappa": 1.0,
            },
            expected=0.25,  # P(X^2 - 2|X| > 31/8) = p_X(4) = 1/4
        ),
        AnchorCase(
            name="q59_cdf_step_identity_std_dev",
            params={
                "spec_mode": "cdf_step",
                "x_vals": [-3, 0, 6],
                "cdf_vals": [0.375, 0.75, 1.0],
                "transform": "identity",
                "query_mode": "std_dev",
                "kappa": 1.0,
            },
            expected=0.25,  # P(|X - 3/8| >= sigma_X) = p_X(6) = 1/4
        ),
        AnchorCase(
            name="unnorm_finite_affine_closed",
            params={
                "spec_mode": "unnorm_finite",
                "x_vals": [1, 2, 3, 4],
                "weights": [1, 2, 3, 4],
                "transform": "affine",
                "a": 2.0,
                "b": -1.0,
                "query_mode": "closed",
                "u": 2.0,
                "v": 3.0,
            },
            expected=0.5,  # (2 + 3) / 10
        ),
        AnchorCase(
            name="unnorm_geom_half_open",
            params={
                "spec_mode": "unnorm_geom",
                "x0": 1,
                "r": 0.5,
                "transform": "identity",
                "query_mode": "half_open",
                "u": 1.0,
                "v": 3.0,
            },
            expected=0.375,  # p(2) + p(3) = 0.25 + 0.125
        ),
        AnchorCase(
            name="unnorm_finite_signed_sq_point",
            params={
                "spec_mode": "unnorm_finite",
                "x_vals": [-2, 1, 2],
                "weights": [1, 2, 1],
                "transform": "signed_sq",
                "query_mode": "point",
                "u": -2.0,
            },
            expected=0.25,  # 1 / 4
        ),
    ],
    invalid_param_cases=[
        {
            "spec_mode": "cdf_step",
            "x_vals": [1, 2],
            "cdf_vals": [0.5, 0.9],
            "transform": "identity",
            "query_mode": "point",
            "u": 1.0,
        },
        {
            "spec_mode": "unnorm_geom",
            "x0": 0,
            "r": 0.5,
            "transform": "affine",
            "a": 0.0,
            "b": 1.0,
            "query_mode": "point",
            "u": 0.0,
        },
    ],
)

# ---------------------------------------------------------------------------
# S03-G05: Continuous Uniform Nonlinear & Polynomial Transformation
# ---------------------------------------------------------------------------

S03_G05_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["a", "b", "func_mode", "ineq"],
    "properties": {
        "a": {"type": "number", "description": "Uniform lower bound (symbol: a)."},
        "b": {"type": "number", "description": "Uniform upper bound, b > a (symbol: b)."},
        "func_mode": {
            "type": "string",
            "enum": ["power", "quadratic"],
            "description": "Transformation family: c*x^p or A*x^2 + B*x + C (symbol: func_mode).",
        },
        "c": {"type": ["number", "null"], "description": "Nonzero multiplier for 'power' (symbol: c)."},
        "p": {
            "type": ["number", "null"],
            "exclusiveMinimum": 0.0,
            "description": "Positive exponent for 'power' (symbol: p).",
        },
        "coef_a": {
            "type": ["number", "null"],
            "description": "Nonzero x^2 coefficient for 'quadratic' (symbol: A).",
        },
        "coef_b": {
            "type": ["number", "null"],
            "description": "x coefficient for 'quadratic' (symbol: B).",
        },
        "coef_c": {
            "type": ["number", "null"],
            "description": "Constant term for 'quadratic' (symbol: C).",
        },
        "ineq": {
            "type": "string",
            "enum": ["gt", "lt", "between"],
            "description": "Inequality direction for Y = g(X) (symbol: ineq).",
        },
        "t": {"type": ["number", "null"], "description": "Threshold for 'gt'/'lt' (symbol: t)."},
        "t1": {"type": ["number", "null"], "description": "Lower bound for 'between' (symbol: t_1)."},
        "t2": {"type": ["number", "null"], "description": "Upper bound for 'between' (symbol: t_2)."},
    },
}


def validate_s03_g05(params: dict[str, Any]) -> None:
    a, b = params["a"], params["b"]
    func_mode, ineq = params["func_mode"], params["ineq"]
    if a >= b:
        raise ValueError(f"a ({a}) must be < b ({b})")
    if func_mode == "power":
        c, p = params.get("c"), params.get("p")
        if c is None or c == 0.0:
            raise ValueError("c != 0 required for func_mode='power'")
        if p is None or p <= 0.0:
            raise ValueError("p > 0 required for func_mode='power'")
        if p != int(p) and a < 0.0:
            raise ValueError(f"a ({a}) must be >= 0 for non-integer p ({p})")
    else:
        ca, cb, cc = params.get("coef_a"), params.get("coef_b"), params.get("coef_c")
        if ca is None or ca == 0.0 or cb is None or cc is None:
            raise ValueError("coef_a != 0, coef_b, coef_c required for func_mode='quadratic'")
    if ineq in ("gt", "lt"):
        if params.get("t") is None:
            raise ValueError(f"t required for ineq='{ineq}'")
    else:
        t1, t2 = params.get("t1"), params.get("t2")
        if t1 is None or t2 is None or t1 >= t2:
            raise ValueError("t1 < t2 required for ineq='between'")


def batch_s03_g05(
    params: dict[str, Any], batch_size: int, rng: np.random.Generator
) -> tuple[int, int]:
    x = rng.uniform(float(params["a"]), float(params["b"]), size=batch_size)
    if params["func_mode"] == "power":
        c = float(params["c"])
        p = float(params["p"])
        y = c * (x ** int(p)) if p == int(p) else c * (x**p)
    else:
        ca = float(params["coef_a"])
        cb = float(params["coef_b"])
        cc = float(params["coef_c"])
        y = ca * (x * x) + cb * x + cc

    ineq = params["ineq"]
    if ineq == "gt":
        mask = y > float(params["t"])
    elif ineq == "lt":
        mask = y < float(params["t"])
    else:
        mask = (y > float(params["t1"])) & (y < float(params["t2"]))
    return int(mask.sum()), batch_size


S03_G05_SPEC = SimulatorSpec(
    gen_id="S03-G05",
    section=3,
    title="Continuous Uniform Nonlinear & Polynomial Transformation Probabilities",
    verification_mode="Exact",
    param_schema=S03_G05_SCHEMA,
    validate_fn=validate_s03_g05,
    batch_fn=batch_s03_g05,
    method_flags=[],
    default_batch_size=200_000,
    max_raw=5_000_000,
    anchor_tests=[
        AnchorCase(
            name="q39_power_gt",
            params={
                "a": 1.0,
                "b": 1.25,
                "func_mode": "power",
                "c": 1.0,
                "p": 3.0,
                "ineq": "gt",
                "t": 1.424,
            },
            expected=0.4998189373,  # (1.25 - 1.424^(1/3)) / 0.25
        ),
        AnchorCase(
            name="q42_quadratic_gt",
            params={
                "a": 0.0,
                "b": 3.0,
                "func_mode": "quadratic",
                "coef_a": 1.0,
                "coef_b": -5.0,
                "coef_c": 6.0,
                "ineq": "gt",
                "t": 0.0,
            },
            expected=0.6666666667,  # 2/3
        ),
        AnchorCase(
            name="power_lt",
            params={
                "a": 0.0,
                "b": 2.0,
                "func_mode": "power",
                "c": 1.0,
                "p": 2.0,
                "ineq": "lt",
                "t": 1.0,
            },
            expected=0.5,  # P(X < 1) on U(0,2)
        ),
        AnchorCase(
            name="quadratic_between",
            params={
                "a": 0.0,
                "b": 4.0,
                "func_mode": "quadratic",
                "coef_a": 1.0,
                "coef_b": -4.0,
                "coef_c": 3.0,
                "ineq": "between",
                "t1": 0.0,
                "t2": 3.0,
            },
            expected=0.5,  # X in (0,1) union (3,4) -> length 2/4
        ),
    ],
    invalid_param_cases=[
        {"a": 2.0, "b": 1.0, "func_mode": "power", "c": 1.0, "p": 2.0, "ineq": "gt", "t": 1.0},
        {"a": -1.0, "b": 2.0, "func_mode": "power", "c": 1.0, "p": 0.5, "ineq": "lt", "t": 1.0},
    ],
)

# ---------------------------------------------------------------------------
# S03-G06: Continuous PDF/CDF Normalization, Conditional Intervals & LOTUS
# ---------------------------------------------------------------------------

S03_G06_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["dist_family", "query_mode"],
    "properties": {
        "dist_family": {
            "type": "string",
            "enum": ["pareto_tail", "trunc_power", "poly_bounded", "exp_rate"],
            "description": "Continuous distribution family (symbol: dist_family).",
        },
        "x0": {
            "type": ["number", "null"],
            "exclusiveMinimum": 0.0,
            "description": "Scale parameter > 0 for 'pareto_tail' (symbol: x_0).",
        },
        "gamma": {
            "type": ["number", "null"],
            "description": "Exponent parameter (> 0 for 'pareto_tail', real for 'trunc_power') (symbol: gamma).",
        },
        "a": {
            "type": ["number", "null"],
            "description": "Lower support bound for 'trunc_power' (> 0) and 'poly_bounded' (symbol: a).",
        },
        "b": {
            "type": ["number", "null"],
            "description": "Upper support bound > a for 'trunc_power' and 'poly_bounded' (symbol: b).",
        },
        "c0": {"type": ["number", "null"], "description": "Constant coeff for 'poly_bounded' (symbol: c_0)."},
        "c1": {"type": ["number", "null"], "description": "Linear coeff for 'poly_bounded' (symbol: c_1)."},
        "c2": {"type": ["number", "null"], "description": "Quadratic coeff for 'poly_bounded' (symbol: c_2)."},
        "lam": {
            "type": ["number", "null"],
            "exclusiveMinimum": 0.0,
            "description": "Rate parameter > 0 for 'exp_rate' (symbol: lambda).",
        },
        "query_mode": {
            "type": "string",
            "enum": ["interval", "lotus_threshold"],
            "description": "Query mode: conditional interval or LOTUS threshold (symbol: query_mode).",
        },
        "c_l": {"type": ["number", "null"], "description": "Conditioning lower bound; null = -inf (symbol: c_L)."},
        "c_r": {"type": ["number", "null"], "description": "Conditioning upper bound; null = +inf (symbol: c_R)."},
        "t_l": {"type": ["number", "null"], "description": "Target lower bound; null = -inf (symbol: t_L)."},
        "t_r": {"type": ["number", "null"], "description": "Target upper bound; null = +inf (symbol: t_R)."},
        "transform": {
            "type": ["string", "null"],
            "enum": ["identity", "exp_theta", "ln", "inv", None],
            "description": "LOTUS transform psi(x): x, exp(theta*x), ln(x), 1/x (symbol: psi).",
        },
        "theta": {"type": ["number", "null"], "description": "Exponent multiplier for 'exp_theta' (symbol: theta)."},
        "kappa": {
            "type": ["number", "null"],
            "exclusiveMinimum": 0.0,
            "description": "Positive multiplier for 'lotus_threshold' (symbol: kappa).",
        },
    },
}

_EULER_GAMMA = 0.5772156649015329


def _poly_norm_and_bound(a: float, b: float, c0: float, c1: float, c2: float) -> tuple[float, float]:
    integral = c0 * (b - a) + 0.5 * c1 * (b * b - a * a) + (1.0 / 3.0) * c2 * (b**3 - a**3)
    if abs(integral) <= 1e-12:
        raise ValueError("poly_bounded polynomial integrates to zero on [a, b]")
    k = 1.0 / integral
    pts = [a, b]
    if c2 != 0.0:
        vx = -c1 / (2.0 * c2)
        if a < vx < b:
            pts.append(vx)
    vals = [k * (c0 + c1 * x + c2 * x * x) for x in pts]
    if min(vals) < -1e-9:
        raise ValueError("poly_bounded polynomial changes sign on [a, b]")
    m_bound = max(vals) * (1.0 + 1e-9)
    return k, m_bound


def _simpson_integral(fn: Any, a: float, b: float, n_panels: int = 200) -> float:
    h = (b - a) / n_panels
    s = fn(a) + fn(b)
    for i in range(1, n_panels):
        x = a + i * h
        s += (4.0 if i % 2 == 1 else 2.0) * fn(x)
    return s * h / 3.0


def _s03_g06_lotus_mean(params: dict[str, Any]) -> float:
    dist = params["dist_family"]
    tr = params["transform"]
    theta = float(params["theta"]) if params.get("theta") is not None else 0.0

    if dist == "pareto_tail":
        x0, gamma = float(params["x0"]), float(params["gamma"])
        if tr == "identity":
            if gamma <= 1.0:
                raise ValueError("gamma > 1 required for E[X] in pareto_tail")
            return gamma * x0 / (gamma - 1.0)
        if tr == "exp_theta":
            if theta > 0.0:
                raise ValueError("theta <= 0 required for E[exp(theta*X)] in pareto_tail")
            if theta == 0.0:
                return 1.0
            return _simpson_integral(
                lambda u: gamma * (x0**gamma) * (u ** (-gamma - 1.0)) * math.exp(theta * u),
                x0,
                x0 + 40.0 / abs(theta),
                400,
            )
        if tr == "ln":
            return math.log(x0) + 1.0 / gamma
        return gamma / ((gamma + 1.0) * x0)

    if dist == "trunc_power":
        a, b, gamma = float(params["a"]), float(params["b"]), float(params["gamma"])
        k = (
            1.0 / math.log(b / a)
            if abs(gamma - 1.0) < 1e-12
            else (1.0 - gamma) / (b ** (1.0 - gamma) - a ** (1.0 - gamma))
        )
        if tr == "identity":
            if abs(gamma - 1.0) < 1e-12:
                return k * (b - a)
            if abs(gamma - 2.0) < 1e-12:
                return k * math.log(b / a)
            return k * (b ** (2.0 - gamma) - a ** (2.0 - gamma)) / (2.0 - gamma)
        if tr == "exp_theta":
            return _simpson_integral(lambda x: k * (x ** (-gamma)) * math.exp(theta * x), a, b, 200)
        if tr == "ln":
            if abs(gamma - 1.0) < 1e-12:
                return 0.5 * (math.log(a) + math.log(b))
            m = 1.0 - gamma
            return k * ((b**m * math.log(b) - a**m * math.log(a)) / m - (b**m - a**m) / (m * m))
        # inv: 1/x
        if abs(gamma) < 1e-12:
            return k * math.log(b / a)
        return k * (b ** (-gamma) - a ** (-gamma)) / (-gamma)

    if dist == "poly_bounded":
        a, b = float(params["a"]), float(params["b"])
        c0, c1, c2 = float(params["c0"]), float(params["c1"]), float(params["c2"])
        k, _ = _poly_norm_and_bound(a, b, c0, c1, c2)
        if tr == "identity":
            return k * (
                0.5 * c0 * (b * b - a * a)
                + (1.0 / 3.0) * c1 * (b**3 - a**3)
                + 0.25 * c2 * (b**4 - a**4)
            )
        if tr == "exp_theta":
            if theta == 0.0:
                return 1.0
            def _antideriv(x: float) -> float:
                return math.exp(theta * x) * (
                    c0 / theta
                    + c1 * (theta * x - 1.0) / (theta**2)
                    + c2 * (theta * theta * x * x - 2.0 * theta * x + 2.0) / (theta**3)
                )
            return k * (_antideriv(b) - _antideriv(a))
        if tr == "ln":
            if a <= 0.0:
                raise ValueError("a > 0 required for ln(X) on poly_bounded")
            return _simpson_integral(
                lambda x: k * (c0 + c1 * x + c2 * x * x) * math.log(x), a, b, 200
            )
        if a <= 0.0 and b >= 0.0:
            raise ValueError("0 not in (a,b) required for 1/X on poly_bounded")
        return k * (c0 * math.log(b / a) + c1 * (b - a) + 0.5 * c2 * (b * b - a * a))

    # exp_rate
    lam = float(params["lam"])
    if tr == "identity":
        return 1.0 / lam
    if tr == "exp_theta":
        if theta >= lam:
            raise ValueError(f"theta ({theta}) must be < lam ({lam}) for exp_rate E[exp(theta*X)]")
        return lam / (lam - theta)
    if tr == "ln":
        return -_EULER_GAMMA - math.log(lam)
    raise ValueError("E[1/X] diverges for exp_rate")


def validate_s03_g06(params: dict[str, Any]) -> None:
    dist = params["dist_family"]
    query_mode = params["query_mode"]
    if dist == "pareto_tail":
        x0, gamma = params.get("x0"), params.get("gamma")
        if x0 is None or x0 <= 0.0 or gamma is None or gamma <= 0.0:
            raise ValueError("x0 > 0 and gamma > 0 required for 'pareto_tail'")
    elif dist == "trunc_power":
        a, b, gamma = params.get("a"), params.get("b"), params.get("gamma")
        if a is None or b is None or a <= 0.0 or a >= b or gamma is None:
            raise ValueError("0 < a < b and gamma required for 'trunc_power'")
    elif dist == "poly_bounded":
        a, b = params.get("a"), params.get("b")
        c0, c1, c2 = params.get("c0"), params.get("c1"), params.get("c2")
        if a is None or b is None or a >= b or c0 is None or c1 is None or c2 is None:
            raise ValueError("a < b and c0, c1, c2 required for 'poly_bounded'")
        _poly_norm_and_bound(float(a), float(b), float(c0), float(c1), float(c2))
    else:
        lam = params.get("lam")
        if lam is None or lam <= 0.0:
            raise ValueError("lam > 0 required for 'exp_rate'")

    c_l, c_r = params.get("c_l"), params.get("c_r")
    if c_l is not None and c_r is not None and c_l >= c_r:
        raise ValueError("c_l < c_r required")

    if query_mode == "interval":
        t_l, t_r = params.get("t_l"), params.get("t_r")
        if t_l is not None and t_r is not None and t_l >= t_r:
            raise ValueError("t_l < t_r required for query_mode='interval'")
    else:
        tr = params.get("transform")
        kappa = params.get("kappa")
        if tr is None or kappa is None or kappa <= 0.0:
            raise ValueError("transform and kappa > 0 required for query_mode='lotus_threshold'")
        if tr == "exp_theta" and params.get("theta") is None:
            raise ValueError("theta required for transform='exp_theta'")
        mu_psi = _s03_g06_lotus_mean(params)
        if mu_psi <= 0.0:
            raise ValueError(f"E[psi(X)] ({mu_psi}) must be > 0 for query_mode='lotus_threshold'")


def batch_s03_g06(
    params: dict[str, Any], batch_size: int, rng: np.random.Generator
) -> tuple[int, int]:
    dist = params["dist_family"]
    if dist == "pareto_tail":
        x0 = float(params["x0"])
        gamma = float(params["gamma"])
        u = rng.random(batch_size)
        x = x0 * ((1.0 - u) ** (-1.0 / gamma))
    elif dist == "trunc_power":
        a = float(params["a"])
        b = float(params["b"])
        gamma = float(params["gamma"])
        u = rng.random(batch_size)
        if abs(gamma - 1.0) < 1e-12:
            x = a * ((b / a) ** u)
        else:
            p1 = 1.0 - gamma
            x = (a**p1 + u * (b**p1 - a**p1)) ** (1.0 / p1)
    elif dist == "exp_rate":
        lam = float(params["lam"])
        u = rng.random(batch_size)
        x = -np.log(1.0 - u) / lam
    else:
        a, b = float(params["a"]), float(params["b"])
        c0, c1, c2 = float(params["c0"]), float(params["c1"]), float(params["c2"])
        k, m_bound = _poly_norm_and_bound(a, b, c0, c1, c2)

        def unnorm_kernel(v: np.ndarray) -> np.ndarray:
            return np.maximum(0.0, k * (c0 + c1 * v + c2 * v * v))

        x = rejection_sample_1d(unnorm_kernel, a, b, m_bound, batch_size, rng)

    c_l, c_r = params.get("c_l"), params.get("c_r")
    if c_l is not None or c_r is not None:
        cond = np.ones(batch_size, dtype=bool)
        if c_l is not None:
            cond &= x > float(c_l)
        if c_r is not None:
            cond &= x < float(c_r)
        x = x[cond]

    valid = int(x.size)
    if valid == 0:
        return 0, 0

    if params["query_mode"] == "interval":
        t_l, t_r = params.get("t_l"), params.get("t_r")
        mask = np.ones(valid, dtype=bool)
        if t_l is not None:
            mask &= x > float(t_l)
        if t_r is not None:
            mask &= x < float(t_r)
    else:
        tr = params["transform"]
        mu_psi = _s03_g06_lotus_mean(params)
        if tr == "identity":
            psi_x = x
        elif tr == "exp_theta":
            psi_x = np.exp(float(params["theta"]) * x)
        elif tr == "ln":
            psi_x = np.log(x)
        else:
            psi_x = 1.0 / x
        mask = psi_x > float(params["kappa"]) * mu_psi

    return int(mask.sum()), valid


S03_G06_SPEC = SimulatorSpec(
    gen_id="S03-G06",
    section=3,
    title="Continuous PDF/CDF Normalization, Conditional Intervals & LOTUS-Threshold Probabilities",
    verification_mode="Exact",
    param_schema=S03_G06_SCHEMA,
    validate_fn=validate_s03_g06,
    batch_fn=batch_s03_g06,
    method_flags=["inv_cdf", "rejection_pdf", "conditional"],
    default_batch_size=200_000,
    max_raw=5_000_000,
    anchor_tests=[
        AnchorCase(
            name="q50_trunc_power_interval",
            params={
                "dist_family": "trunc_power",
                "a": 1.0,
                "b": 2.0,
                "gamma": 2.0,
                "query_mode": "interval",
                "t_r": 1.5,
            },
            expected=0.6666666667,  # 2/3
        ),
        AnchorCase(
            name="q50_trunc_power_cond_interval",
            params={
                "dist_family": "trunc_power",
                "a": 1.0,
                "b": 2.0,
                "gamma": 2.0,
                "query_mode": "interval",
                "c_r": 1.5,
                "t_l": 1.0,
                "t_r": 1.25,
            },
            expected=0.6,  # (2/5) / (2/3)
        ),
        AnchorCase(
            name="q64_exp_rate_lotus_exp_theta",
            params={
                "dist_family": "exp_rate",
                "lam": 3.0,
                "query_mode": "lotus_threshold",
                "transform": "exp_theta",
                "theta": 1.0,
                "kappa": 1.0,
            },
            expected=0.2962962963,  # (2/3)^3 = 8/27
        ),
        AnchorCase(
            name="q49_pareto_tail_interval",
            params={
                "dist_family": "pareto_tail",
                "x0": 4.0,
                "gamma": 2.0,
                "query_mode": "interval",
                "t_l": 5.0,
                "t_r": 7.0,
            },
            expected=0.3134693878,  # (4/5)^2 - (4/7)^2
        ),
        AnchorCase(
            name="q52_poly_bounded_interval",
            params={
                "dist_family": "poly_bounded",
                "a": -1.0,
                "b": 0.0,
                "c0": 0.0,
                "c1": 2.0,
                "c2": -3.0,
                "query_mode": "interval",
                "t_l": -0.5,
                "t_r": 0.0,
            },
            expected=0.1875,  # 3/16
        ),
        AnchorCase(
            name="q66_trunc_power_lotus_ln",
            params={
                "dist_family": "trunc_power",
                "a": 1.0,
                "b": 2.0,
                "gamma": 2.0,
                "query_mode": "lotus_threshold",
                "transform": "ln",
                "kappa": 1.0,
            },
            expected=0.4715177647,  # P(ln X > 1 - ln 2) = 1 - F_X(e/2) = 4/e - 1
        ),
        AnchorCase(
            name="exp_rate_lotus_identity",
            params={
                "dist_family": "exp_rate",
                "lam": 2.0,
                "query_mode": "lotus_threshold",
                "transform": "identity",
                "kappa": 1.0,
            },
            expected=0.3678794412,  # e^-1
        ),
        AnchorCase(
            name="trunc_power_lotus_inv",
            params={
                "dist_family": "trunc_power",
                "a": 1.0,
                "b": 2.0,
                "gamma": 0.0,
                "query_mode": "lotus_threshold",
                "transform": "inv",
                "kappa": 1.0,
            },
            expected=0.4426950409,  # 1/ln(2) - 1
        ),
    ],
    invalid_param_cases=[
        {
            "dist_family": "exp_rate",
            "lam": 2.0,
            "query_mode": "lotus_threshold",
            "transform": "exp_theta",
            "theta": 2.0,
            "kappa": 1.0,
        },
        {
            "dist_family": "poly_bounded",
            "a": -1.0,
            "b": 1.0,
            "c0": 0.0,
            "c1": 1.0,
            "c2": 0.0,
            "query_mode": "interval",
            "t_l": 0.0,
            "t_r": 0.5,
        },
    ],
)

# ---------------------------------------------------------------------------
# S03-G07: Censored & Jump-Continuous Mixed Random Variables
# ---------------------------------------------------------------------------

S03_G07_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["base_dist", "censor_mode", "threshold", "query_mode"],
    "properties": {
        "base_dist": {
            "type": "string",
            "enum": ["exp", "unif", "pareto"],
            "description": "Baseline continuous distribution (symbol: base_dist).",
        },
        "lam": {
            "type": ["number", "null"],
            "exclusiveMinimum": 0.0,
            "description": "Rate > 0 for 'exp' (symbol: lambda).",
        },
        "a": {
            "type": ["number", "null"],
            "minimum": 0.0,
            "description": "Lower bound >= 0 for 'unif' (symbol: a).",
        },
        "b": {
            "type": ["number", "null"],
            "description": "Upper bound > a for 'unif' (symbol: b).",
        },
        "x0": {
            "type": ["number", "null"],
            "exclusiveMinimum": 0.0,
            "description": "Scale > 0 for 'pareto' (symbol: x_0).",
        },
        "gamma": {
            "type": ["number", "null"],
            "exclusiveMinimum": 1.0,
            "description": "Shape > 1 for 'pareto' (symbol: gamma).",
        },
        "censor_mode": {
            "type": "string",
            "enum": ["right", "left"],
            "description": "Right censoring Y=min(X,M) or left censoring Y=max(X,m) (symbol: censor_mode).",
        },
        "threshold": {
            "type": "number",
            "description": "Censoring threshold M or m strictly inside support (symbol: M or m).",
        },
        "query_mode": {
            "type": "string",
            "enum": ["point_mass", "cdf", "interval", "mean_threshold"],
            "description": "Query mode for mixed RV Y (symbol: q).",
        },
        "t1": {"type": ["number", "null"], "description": "Lower bound for 'interval' (symbol: t_1)."},
        "t2": {
            "type": ["number", "null"],
            "description": "Upper bound for 'cdf' or 'interval' (symbol: t_2).",
        },
        "kappa": {
            "type": ["number", "null"],
            "exclusiveMinimum": 0.0,
            "description": "Positive multiplier for 'mean_threshold' (symbol: kappa).",
        },
    },
}


def _s03_g07_mean(params: dict[str, Any]) -> float:
    base = params["base_dist"]
    censor = params["censor_mode"]
    thr = float(params["threshold"])
    if base == "exp":
        lam = float(params["lam"])
        if censor == "right":
            return (1.0 - math.exp(-lam * thr)) / lam
        return thr + math.exp(-lam * thr) / lam
    if base == "unif":
        a, b = float(params["a"]), float(params["b"])
        if censor == "right":
            return thr - ((thr - a) ** 2) / (2.0 * (b - a))
        return thr + ((b - thr) ** 2) / (2.0 * (b - a))
    x0, gamma = float(params["x0"]), float(params["gamma"])
    if censor == "right":
        return x0 + (x0 / (gamma - 1.0)) * (1.0 - (x0 / thr) ** (gamma - 1.0))
    return thr + (x0**gamma) / ((gamma - 1.0) * (thr ** (gamma - 1.0)))


def validate_s03_g07(params: dict[str, Any]) -> None:
    base = params["base_dist"]
    thr = float(params["threshold"])
    if base == "exp":
        lam = params.get("lam")
        if lam is None or lam <= 0.0:
            raise ValueError("lam > 0 required for base_dist='exp'")
        if thr <= 0.0:
            raise ValueError("threshold must be > 0 for base_dist='exp'")
    elif base == "unif":
        a, b = params.get("a"), params.get("b")
        if a is None or b is None or a < 0.0 or a >= b:
            raise ValueError("0 <= a < b required for base_dist='unif'")
        if not (a < thr < b):
            raise ValueError(f"threshold ({thr}) must be strictly in ({a}, {b})")
    else:
        x0, gamma = params.get("x0"), params.get("gamma")
        if x0 is None or x0 <= 0.0 or gamma is None or gamma <= 1.0:
            raise ValueError("x0 > 0 and gamma > 1 required for base_dist='pareto'")
        if thr <= x0:
            raise ValueError(f"threshold ({thr}) must be > x0 ({x0})")

    q = params["query_mode"]
    if q == "cdf":
        if params.get("t2") is None:
            raise ValueError("t2 required for query_mode='cdf'")
    elif q == "interval":
        t1, t2 = params.get("t1"), params.get("t2")
        if t1 is None or t2 is None or t1 >= t2:
            raise ValueError("t1 < t2 required for query_mode='interval'")
    elif q == "mean_threshold":
        if params.get("kappa") is None or params["kappa"] <= 0.0:
            raise ValueError("kappa > 0 required for query_mode='mean_threshold'")


def batch_s03_g07(
    params: dict[str, Any], batch_size: int, rng: np.random.Generator
) -> tuple[int, int]:
    base = params["base_dist"]
    u = rng.random(batch_size)
    if base == "exp":
        x = -np.log(1.0 - u) / float(params["lam"])
    elif base == "unif":
        a, b = float(params["a"]), float(params["b"])
        x = a + (b - a) * u
    else:
        x0, gamma = float(params["x0"]), float(params["gamma"])
        x = x0 * ((1.0 - u) ** (-1.0 / gamma))

    thr = float(params["threshold"])
    y = np.minimum(x, thr) if params["censor_mode"] == "right" else np.maximum(x, thr)

    q = params["query_mode"]
    if q == "point_mass":
        mask = y == thr
    elif q == "cdf":
        mask = y <= float(params["t2"])
    elif q == "interval":
        mask = (y > float(params["t1"])) & (y <= float(params["t2"]))
    else:
        mu_y = _s03_g07_mean(params)
        mask = y > float(params["kappa"]) * mu_y

    return int(mask.sum()), batch_size


S03_G07_SPEC = SimulatorSpec(
    gen_id="S03-G07",
    section=3,
    title="Censored & Jump-Continuous Mixed Random Variables",
    verification_mode="Exact",
    param_schema=S03_G07_SCHEMA,
    validate_fn=validate_s03_g07,
    batch_fn=batch_s03_g07,
    method_flags=["inv_cdf"],
    default_batch_size=200_000,
    max_raw=5_000_000,
    anchor_tests=[
        AnchorCase(
            name="q43_exp_right_point_mass",
            params={
                "base_dist": "exp",
                "lam": 0.2,
                "censor_mode": "right",
                "threshold": 5.0,
                "query_mode": "point_mass",
            },
            expected=0.3678794412,  # e^-1
        ),
        AnchorCase(
            name="q43_exp_right_cdf_3",
            params={
                "base_dist": "exp",
                "lam": 0.2,
                "censor_mode": "right",
                "threshold": 5.0,
                "query_mode": "cdf",
                "t2": 3.0,
            },
            expected=0.4511883639,  # 1 - e^-0.6
        ),
        AnchorCase(
            name="q43_exp_right_mean_threshold",
            params={
                "base_dist": "exp",
                "lam": 0.2,
                "censor_mode": "right",
                "threshold": 5.0,
                "query_mode": "mean_threshold",
                "kappa": 1.0,
            },
            expected=0.5314636054,  # exp(-(1 - e^-1))
        ),
        AnchorCase(
            name="unif_left_interval",
            params={
                "base_dist": "unif",
                "a": 0.0,
                "b": 10.0,
                "censor_mode": "left",
                "threshold": 4.0,
                "query_mode": "interval",
                "t1": 4.0,
                "t2": 7.0,
            },
            expected=0.3,  # F_Y(7) - F_Y(4) = 0.7 - 0.4
        ),
        AnchorCase(
            name="pareto_right_point_mass",
            params={
                "base_dist": "pareto",
                "x0": 2.0,
                "gamma": 3.0,
                "censor_mode": "right",
                "threshold": 4.0,
                "query_mode": "point_mass",
            },
            expected=0.125,  # (2/4)^3
        ),
    ],
    invalid_param_cases=[
        {
            "base_dist": "unif",
            "a": 0.0,
            "b": 5.0,
            "censor_mode": "right",
            "threshold": 5.0,
            "query_mode": "point_mass",
        },
        {
            "base_dist": "pareto",
            "x0": 3.0,
            "gamma": 2.0,
            "censor_mode": "left",
            "threshold": 2.0,
            "query_mode": "point_mass",
        },
    ],
)

# ---------------------------------------------------------------------------
# S03-G08: Continuous Moment-Defined Threshold Probabilities
# ---------------------------------------------------------------------------

S03_G08_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["dist_family", "query_mode", "kappa"],
    "properties": {
        "dist_family": {
            "type": "string",
            "enum": ["laplace", "hyperexp", "pareto_shifted", "neg_exp", "beta_shifted"],
            "description": "Continuous distribution family (symbol: dist_family).",
        },
        "mu0": {"type": ["number", "null"], "description": "Location for 'laplace' (symbol: mu_0)."},
        "lam": {
            "type": ["number", "null"],
            "exclusiveMinimum": 0.0,
            "description": "Rate > 0 for 'laplace' or 'neg_exp' (symbol: lambda).",
        },
        "alpha": {
            "type": ["number", "null"],
            "description": "Mix weight in [0,1] for 'hyperexp' or location for 'neg_exp' (symbol: alpha).",
        },
        "lam1": {
            "type": ["number", "null"],
            "exclusiveMinimum": 0.0,
            "description": "Rate 1 > 0 for 'hyperexp' (symbol: lambda_1).",
        },
        "lam2": {
            "type": ["number", "null"],
            "exclusiveMinimum": 0.0,
            "description": "Rate 2 > 0 for 'hyperexp' (symbol: lambda_2).",
        },
        "x0": {
            "type": ["number", "null"],
            "exclusiveMinimum": 0.0,
            "description": "Scale > 0 for 'pareto_shifted' (symbol: x_0).",
        },
        "s": {
            "type": ["number", "null"],
            "minimum": 0.0,
            "description": "Shift >= 0 for 'pareto_shifted' (symbol: s).",
        },
        "gamma": {
            "type": ["number", "null"],
            "exclusiveMinimum": 1.0,
            "description": "Shape > 1 (> 2 for std_dev) for 'pareto_shifted' (symbol: gamma).",
        },
        "a": {"type": ["number", "null"], "description": "Lower bound for 'beta_shifted' (symbol: a)."},
        "b": {"type": ["number", "null"], "description": "Upper bound > a for 'beta_shifted' (symbol: b)."},
        "p": {
            "type": ["integer", "null"],
            "minimum": 0,
            "description": "Integer exponent >= 0 for (x-a)^p in 'beta_shifted' (symbol: p).",
        },
        "q": {
            "type": ["integer", "null"],
            "minimum": 0,
            "description": "Integer exponent >= 0 for (b-x)^q in 'beta_shifted' (symbol: q).",
        },
        "query_mode": {
            "type": "string",
            "enum": ["std_dev", "mean_multiple"],
            "description": "Moment-threshold query mode (symbol: query_mode).",
        },
        "kappa": {
            "type": "number",
            "exclusiveMinimum": 0.0,
            "description": "Positive multiplier (symbol: kappa).",
        },
    },
}


def _s03_g08_moments(params: dict[str, Any]) -> tuple[float, float]:
    dist = params["dist_family"]
    if dist == "laplace":
        lam = float(params["lam"])
        return float(params["mu0"]), 2.0 / (lam * lam)
    if dist == "hyperexp":
        alpha = float(params["alpha"])
        beta = 1.0 - alpha
        l1, l2 = float(params["lam1"]), float(params["lam2"])
        mu_x = alpha / l1 + beta / l2
        ex2 = 2.0 * alpha / (l1 * l1) + 2.0 * beta / (l2 * l2)
        return mu_x, max(0.0, ex2 - mu_x * mu_x)
    if dist == "pareto_shifted":
        x0, s, gamma = float(params["x0"]), float(params["s"]), float(params["gamma"])
        mu_x = gamma * x0 / (gamma - 1.0) - s
        var_x = (
            gamma * x0 * x0 / (((gamma - 1.0) ** 2) * (gamma - 2.0))
            if gamma > 2.0
            else float("inf")
        )
        return mu_x, var_x
    if dist == "neg_exp":
        alpha, lam = float(params["alpha"]), float(params["lam"])
        return alpha - 1.0 / lam, 1.0 / (lam * lam)
    a, b = float(params["a"]), float(params["b"])
    p, q = int(params["p"]), int(params["q"])
    mu_x = a + (b - a) * (p + 1) / (p + q + 2)
    var_x = ((b - a) ** 2) * (p + 1) * (q + 1) / (((p + q + 2) ** 2) * (p + q + 3))
    return mu_x, var_x


def validate_s03_g08(params: dict[str, Any]) -> None:
    dist = params["dist_family"]
    query_mode = params["query_mode"]
    if dist == "laplace":
        if params.get("mu0") is None or params.get("lam") is None or params["lam"] <= 0.0:
            raise ValueError("mu0 and lam > 0 required for 'laplace'")
    elif dist == "hyperexp":
        alpha, l1, l2 = params.get("alpha"), params.get("lam1"), params.get("lam2")
        if alpha is None or not (0.0 <= alpha <= 1.0) or l1 is None or l1 <= 0.0 or l2 is None or l2 <= 0.0:
            raise ValueError("alpha in [0,1] and lam1, lam2 > 0 required for 'hyperexp'")
    elif dist == "pareto_shifted":
        x0, s, gamma = params.get("x0"), params.get("s"), params.get("gamma")
        if x0 is None or x0 <= 0.0 or s is None or s < 0.0 or gamma is None or gamma <= 1.0:
            raise ValueError("x0 > 0, s >= 0, gamma > 1 required for 'pareto_shifted'")
        if query_mode == "std_dev" and gamma <= 2.0:
            raise ValueError("gamma > 2 required for query_mode='std_dev' in 'pareto_shifted'")
    elif dist == "neg_exp":
        if params.get("alpha") is None or params.get("lam") is None or params["lam"] <= 0.0:
            raise ValueError("alpha and lam > 0 required for 'neg_exp'")
    else:
        a, b, p, q = params.get("a"), params.get("b"), params.get("p"), params.get("q")
        if a is None or b is None or a >= b or p is None or p < 0 or q is None or q < 0:
            raise ValueError("a < b and integer p, q >= 0 required for 'beta_shifted'")

    mu_x, _ = _s03_g08_moments(params)
    if query_mode == "mean_multiple" and mu_x <= 0.0:
        raise ValueError(f"mu_X ({mu_x}) must be > 0 for query_mode='mean_multiple'")


def batch_s03_g08(
    params: dict[str, Any], batch_size: int, rng: np.random.Generator
) -> tuple[int, int]:
    dist = params["dist_family"]
    if dist == "laplace":
        x = rng.laplace(float(params["mu0"]), 1.0 / float(params["lam"]), size=batch_size)
    elif dist == "hyperexp":
        alpha = float(params["alpha"])
        comp = sample_categorical_batch([alpha, 1.0 - alpha], batch_size, rng)
        x = np.where(
            comp == 0,
            rng.exponential(1.0 / float(params["lam1"]), size=batch_size),
            rng.exponential(1.0 / float(params["lam2"]), size=batch_size),
        )
    elif dist == "pareto_shifted":
        x0, s, gamma = float(params["x0"]), float(params["s"]), float(params["gamma"])
        x = x0 * (1.0 + rng.pareto(gamma, size=batch_size)) - s
    elif dist == "neg_exp":
        x = float(params["alpha"]) - rng.exponential(1.0 / float(params["lam"]), size=batch_size)
    else:
        a, b = float(params["a"]), float(params["b"])
        p, q = int(params["p"]), int(params["q"])
        if p == 0 and q == 0:
            x = rng.uniform(a, b, size=batch_size)
        else:
            mode = a + (p / (p + q)) * (b - a)
            m_bound = ((mode - a) ** p) * ((b - mode) ** q) * (1.0 + 1e-9)

            def unnorm_kernel(v: np.ndarray) -> np.ndarray:
                return ((v - a) ** p) * ((b - v) ** q)

            x = rejection_sample_1d(unnorm_kernel, a, b, m_bound, batch_size, rng)

    mu_x, var_x = _s03_g08_moments(params)
    kappa = float(params["kappa"])
    if params["query_mode"] == "std_dev":
        mask = np.abs(x - mu_x) >= kappa * math.sqrt(var_x)
    else:
        mask = x > kappa * mu_x
    return int(mask.sum()), batch_size


S03_G08_SPEC = SimulatorSpec(
    gen_id="S03-G08",
    section=3,
    title="Continuous Moment-Defined Threshold Probabilities for Laplace, Mixture & Power-Law/Beta Densities",
    verification_mode="Exact",
    param_schema=S03_G08_SCHEMA,
    validate_fn=validate_s03_g08,
    batch_fn=batch_s03_g08,
    method_flags=["inv_cdf", "rejection_pdf"],
    default_batch_size=200_000,
    max_raw=5_000_000,
    anchor_tests=[
        AnchorCase(
            name="q67_laplace_std_dev",
            params={
                "dist_family": "laplace",
                "mu0": 0.0,
                "lam": 1.0,
                "query_mode": "std_dev",
                "kappa": 1.0,
            },
            expected=0.2431167344,  # exp(-sqrt(2))
        ),
        AnchorCase(
            name="q62a_pareto_shifted_mean_multiple",
            params={
                "dist_family": "pareto_shifted",
                "x0": 4.0,
                "s": 0.0,
                "gamma": 2.0,
                "query_mode": "mean_multiple",
                "kappa": 1.0,
            },
            expected=0.25,  # (4/8)^2
        ),
        AnchorCase(
            name="q63_beta_shifted_std_dev",
            params={
                "dist_family": "beta_shifted",
                "a": 1.0,
                "b": 2.0,
                "p": 1,
                "q": 1,
                "query_mode": "std_dev",
                "kappa": 1.0,
            },
            expected=0.3739009663,  # 1 - 7*sqrt(5)/25
        ),
        AnchorCase(
            name="q65_neg_exp_mean_multiple",
            params={
                "dist_family": "neg_exp",
                "alpha": 10.0,
                "lam": 0.5,
                "query_mode": "mean_multiple",
                "kappa": 1.0,
            },
            expected=0.6321205588,  # 1 - e^-1
        ),
        AnchorCase(
            name="q71_hyperexp_mean_multiple",
            params={
                "dist_family": "hyperexp",
                "alpha": 1.0 / 3.0,
                "lam1": 1.0,
                "lam2": 2.0,
                "query_mode": "mean_multiple",
                "kappa": 1.0,
            },
            expected=0.3468704651,  # (1/3)e^(-2/3) + (2/3)e^(-4/3)
        ),
    ],
    invalid_param_cases=[
        {
            "dist_family": "pareto_shifted",
            "x0": 4.0,
            "s": 0.0,
            "gamma": 2.0,
            "query_mode": "std_dev",
            "kappa": 1.0,
        },
        {
            "dist_family": "laplace",
            "mu0": 0.0,
            "lam": 1.0,
            "query_mode": "mean_multiple",
            "kappa": 1.0,
        },
    ],
)

SPECS: list[SimulatorSpec] = [
    S03_G01_SPEC,
    S03_G02_SPEC,
    S03_G03_SPEC,
    S03_G04_SPEC,
    S03_G05_SPEC,
    S03_G06_SPEC,
    S03_G07_SPEC,
    S03_G08_SPEC,
]
