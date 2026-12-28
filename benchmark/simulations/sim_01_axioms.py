"""Monte Carlo simulators for Section 01: Axioms of Probability (S01-G01..S01-G08)."""

from __future__ import annotations

from typing import Any

import numpy as np

from simulations.base import (
    AnchorCase,
    SimulatorSpec,
    sample_categorical_batch,
)

# ---------------------------------------------------------------------------
# S01-G01: Constrained Permutations, Adjacency & Podium Ordering
# ---------------------------------------------------------------------------

S01_G01_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["n", "m", "mode"],
    "properties": {
        "n": {
            "type": "integer",
            "minimum": 3,
            "maximum": 100,
            "description": "Total number of distinct objects (symbol: N, N >= 3). MC-safe: 3..25.",
        },
        "m": {
            "type": "integer",
            "minimum": 1,
            "maximum": 100,
            "description": "Size of distinguished subset S = {1, ..., m} (symbol: m, 2 <= m <= N; m = r for top_r_exact_order/top_r_unordered). MC-safe: 2..6.",
        },
        "r": {
            "type": ["integer", "null"],
            "minimum": 1,
            "maximum": 100,
            "description": "Prefix/podium size for top_r_* modes (symbol: r, 1 <= r <= N). MC-safe: 1..6.",
        },
        "t": {
            "type": ["integer", "null"],
            "minimum": 0,
            "maximum": 100,
            "description": "Minimum count of S-objects in top r for top_r_at_least_t (symbol: t, max(0, m+r-N) <= t <= min(m, r)).",
        },
        "mode": {
            "type": "string",
            "enum": [
                "adjacent_ordered",
                "adjacent_any_order",
                "relative_order",
                "all_separated",
                "top_r_exact_order",
                "top_r_unordered",
                "top_r_at_least_t",
            ],
            "description": "Structural arrangement event mode (symbol: mode).",
        },
    },
}


def validate_s01_g01(params: dict[str, Any]) -> None:
    n = params["n"]
    m = params["m"]
    mode = params["mode"]
    r = params.get("r")
    t = params.get("t")

    if m > n:
        raise ValueError(f"m ({m}) must be <= n ({n})")
    if mode in ("top_r_exact_order", "top_r_unordered"):
        if r is None or r < 1 or r > n:
            raise ValueError(f"r must satisfy 1 <= r <= n for mode={mode!r} (got {r})")
        if m != r:
            raise ValueError(f"m ({m}) must equal r ({r}) for mode={mode!r}")
    else:
        if m < 2:
            raise ValueError(f"m ({m}) must be >= 2 for mode={mode!r}")

    if mode == "all_separated":
        if m > (n + 1) // 2:
            raise ValueError(f"m ({m}) must be <= ceil(n/2) ({(n + 1) // 2}) for all_separated")
    elif mode == "top_r_at_least_t":
        if r is None or r < 1 or r > n:
            raise ValueError(f"r must satisfy 1 <= r <= n for top_r_at_least_t (got {r})")
        lo = max(0, m + r - n)
        hi = min(m, r)
        if t is None or t < lo or t > hi:
            raise ValueError(f"t must satisfy {lo} <= t <= {hi} (got {t})")


def batch_s01_g01(
    params: dict[str, Any], batch_size: int, rng: np.random.Generator
) -> tuple[int, int]:
    n = params["n"]
    m = params["m"]
    mode = params["mode"]
    r = params.get("r")
    t = params.get("t")

    # Uniform random permutations via argsort of i.i.d. U(0, 1) keys.
    # orderings[:, :m] gives the 0-indexed positions of items 0..m-1.
    orderings = rng.random((batch_size, n)).argsort(axis=1)
    pos_s = orderings[:, :m]

    if mode == "adjacent_ordered":
        hits = int(np.all(np.diff(pos_s, axis=1) == 1, axis=1).sum())
    elif mode == "adjacent_any_order":
        sorted_pos = np.sort(pos_s, axis=1)
        hits = int(((sorted_pos[:, -1] - sorted_pos[:, 0]) == (m - 1)).sum())
    elif mode == "relative_order":
        hits = int(np.all(np.diff(pos_s, axis=1) > 0, axis=1).sum())
    elif mode == "all_separated":
        sorted_pos = np.sort(pos_s, axis=1)
        hits = int(np.all(np.diff(sorted_pos, axis=1) >= 2, axis=1).sum())
    elif mode == "top_r_exact_order":
        hits = int(np.all(pos_s == np.arange(r)[None, :], axis=1).sum())
    elif mode == "top_r_unordered":
        hits = int(np.all(pos_s < r, axis=1).sum())
    elif mode == "top_r_at_least_t":
        hits = int(((pos_s < r).sum(axis=1) >= t).sum())
    else:
        raise ValueError(f"Unsupported mode: {mode!r}")

    return hits, batch_size


S01_G01_SPEC = SimulatorSpec(
    gen_id="S01-G01",
    section=1,
    title="Constrained Permutations, Adjacency & Podium Ordering",
    verification_mode="Exact",
    param_schema=S01_G01_SCHEMA,
    validate_fn=validate_s01_g01,
    batch_fn=batch_s01_g01,
    method_flags=[],
    default_batch_size=50_000,
    max_raw=5_000_000,
    anchor_tests=[
        AnchorCase(
            name="worked_anchor_adjacent_ordered",
            params={"n": 3, "m": 2, "mode": "adjacent_ordered"},
            expected=0.3333333333333333,  # (3-2+1)! / 3! = 1/3 (Booklet Q1)
        ),
        AnchorCase(
            name="anchor_adjacent_any_order",
            params={"n": 5, "m": 3, "mode": "adjacent_any_order"},
            expected=0.3,  # 3! * (5-3+1)! / 5! = 36 / 120 = 0.3
        ),
        AnchorCase(
            name="anchor_relative_order",
            params={"n": 6, "m": 3, "mode": "relative_order"},
            expected=0.16666666666666666,  # 1 / 3! = 1/6
        ),
        AnchorCase(
            name="anchor_all_separated",
            params={"n": 6, "m": 3, "mode": "all_separated"},
            expected=0.2,  # C(4, 3) / C(6, 3) = 4 / 20 = 0.2
        ),
        AnchorCase(
            name="anchor_top_r_exact_order",
            params={"n": 5, "m": 2, "r": 2, "mode": "top_r_exact_order"},
            expected=0.05,  # 1 / (5 * 4) = 0.05
        ),
        AnchorCase(
            name="anchor_top_r_unordered",
            params={"n": 5, "m": 2, "r": 2, "mode": "top_r_unordered"},
            expected=0.1,  # 1 / C(5, 2) = 0.1
        ),
        AnchorCase(
            name="anchor_top_r_at_least_t",
            params={"n": 8, "m": 3, "r": 4, "t": 2, "mode": "top_r_at_least_t"},
            expected=0.5,  # (C(3,2)C(5,2) + C(3,3)C(5,1)) / C(8,4) = 35 / 70 = 0.5
        ),
    ],
    invalid_param_cases=[
        {"n": 5, "m": 4, "mode": "all_separated"},
        {"n": 5, "m": 3, "r": 2, "mode": "top_r_exact_order"},
    ],
)


# ---------------------------------------------------------------------------
# S01-G02: Sequential First-Hitting Race (Target vs. Hazard, With/Without Replacement)
# ---------------------------------------------------------------------------

S01_G02_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["n_total", "a", "b", "replacement"],
    "properties": {
        "n_total": {
            "type": "integer",
            "minimum": 2,
            "maximum": 1000,
            "description": "Total number of items in urn/deck (symbol: N, N >= 2). MC-safe: 4..100.",
        },
        "a": {
            "type": "integer",
            "minimum": 1,
            "maximum": 1000,
            "description": "Number of Type-A target items (symbol: a, 1 <= a <= N). MC-safe: 1..30.",
        },
        "b": {
            "type": "integer",
            "minimum": 0,
            "maximum": 1000,
            "description": "Number of Type-B hazard items (symbol: b, 0 <= b <= N - a). MC-safe: 0..30.",
        },
        "k_max": {
            "type": ["integer", "null"],
            "minimum": 1,
            "maximum": 10000,
            "description": "Maximum draw horizon K >= 1, or null for unbounded K = inf (symbol: K). MC-safe: 1..50 or null with (a+b)/N >= 0.05.",
        },
        "replacement": {
            "type": "string",
            "enum": ["with", "without"],
            "description": "Sampling regime: 'with' or 'without' replacement (symbol: replacement).",
        },
    },
}


def validate_s01_g02(params: dict[str, Any]) -> None:
    n_total = params["n_total"]
    a = params["a"]
    b = params["b"]
    if a > n_total:
        raise ValueError(f"a ({a}) must be <= n_total ({n_total})")
    if b > n_total - a:
        raise ValueError(f"b ({b}) must be <= n_total - a ({n_total - a})")


def batch_s01_g02(
    params: dict[str, Any], batch_size: int, rng: np.random.Generator
) -> tuple[int, int, int]:
    n_total = params["n_total"]
    a = params["a"]
    b = params["b"]
    k_max = params.get("k_max")
    replacement = params["replacement"]

    active = np.ones(batch_size, dtype=bool)
    hits = 0

    if replacement == "with":
        max_steps = k_max if k_max is not None else 5000
        for _ in range(max_steps):
            n_act = int(active.sum())
            if n_act == 0:
                break
            draws = rng.integers(0, n_total, size=n_act)
            hit_a = draws < a
            stop = draws < (a + b)
            hits += int(hit_a.sum())
            active[active] = ~stop
        truncated = int(active.sum()) if k_max is None else 0
        valid = batch_size - truncated
        return hits, valid, truncated

    # replacement == "without":
    # Any trial still active at step t has drawn only neutral items in steps 0..t-1.
    max_possible = n_total - a - b + 1
    k_eff = max_possible if k_max is None else min(k_max, max_possible)
    for t in range(k_eff):
        n_act = int(active.sum())
        if n_act == 0:
            break
        rem_total = n_total - t
        draws = rng.integers(0, rem_total, size=n_act)
        hit_a = draws < a
        stop = draws < (a + b)
        hits += int(hit_a.sum())
        active[active] = ~stop

    return hits, batch_size, 0


S01_G02_SPEC = SimulatorSpec(
    gen_id="S01-G02",
    section=1,
    title="Sequential First-Hitting Race (Target vs. Hazard, With or Without Replacement)",
    verification_mode="Exact",
    param_schema=S01_G02_SCHEMA,
    validate_fn=validate_s01_g02,
    batch_fn=batch_s01_g02,
    method_flags=["infinite_horizon"],
    default_batch_size=200_000,
    max_raw=5_000_000,
    anchor_tests=[
        AnchorCase(
            name="worked_anchor_with_inf",
            params={"n_total": 52, "a": 4, "b": 12, "k_max": None, "replacement": "with"},
            expected=0.25,  # 4 / (4 + 12) = 1/4 (Booklet Q4a)
        ),
        AnchorCase(
            name="worked_anchor_without_37",
            params={"n_total": 52, "a": 4, "b": 12, "k_max": 37, "replacement": "without"},
            expected=0.25,  # 4 / (4 + 12) = 1/4 (Booklet Q4b)
        ),
        AnchorCase(
            name="anchor_with_finite_k",
            params={"n_total": 10, "a": 2, "b": 3, "k_max": 3, "replacement": "with"},
            expected=0.35,  # (2/5) * (1 - (5/10)^3) = 0.4 * 0.875 = 0.35
        ),
        AnchorCase(
            name="anchor_without_finite_k",
            params={"n_total": 10, "a": 2, "b": 3, "k_max": 2, "replacement": "without"},
            expected=0.3111111111111111,  # (2/5) * (1 - C(5,2)/C(10,2)) = 14/45
        ),
    ],
    invalid_param_cases=[
        {"n_total": 10, "a": 6, "b": 5, "k_max": 3, "replacement": "with"},
        {"n_total": 10, "a": 11, "b": 0, "k_max": None, "replacement": "without"},
    ],
)


# ---------------------------------------------------------------------------
# S01-G03: Finite Partition Probability Assignment
# ---------------------------------------------------------------------------

S01_G03_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["k_outcomes", "model_type", "e_set"],
    "properties": {
        "k_outcomes": {
            "type": "integer",
            "minimum": 2,
            "maximum": 100,
            "description": "Number of mutually exclusive outcomes in {1, ..., K} (symbol: K). MC-safe: 2..50.",
        },
        "model_type": {
            "type": "string",
            "enum": ["multiplicative_weights", "additive_shifts"],
            "description": "Probability assignment rule (symbol: model_type).",
        },
        "w": {
            "type": ["array", "null"],
            "items": {"type": "number", "minimum": 0.0},
            "minItems": 2,
            "description": "Non-negative multiplicative weights (w_1, ..., w_K) with sum > 0 for multiplicative_weights (symbol: w).",
        },
        "delta": {
            "type": ["array", "null"],
            "items": {"type": "number", "minimum": 0.0},
            "minItems": 2,
            "description": "Non-negative additive shifts (delta_1, ..., delta_K) with min=0 and sum < 1 for additive_shifts (symbol: delta).",
        },
        "e_set": {
            "type": "array",
            "items": {"type": "integer", "minimum": 1},
            "description": "1-indexed target outcome subset E subset of {1, ..., K} (symbol: E).",
        },
        "c_set": {
            "type": ["array", "null"],
            "items": {"type": "integer", "minimum": 1},
            "description": "Optional 1-indexed conditioning subset C subset of {1, ..., K}, or null (symbol: C).",
        },
    },
}


def validate_s01_g03(params: dict[str, Any]) -> None:
    k_out = params["k_outcomes"]
    model_type = params["model_type"]
    e_set = params["e_set"]
    c_set = params.get("c_set")

    if len(set(e_set)) != len(e_set) or any(x < 1 or x > k_out for x in e_set):
        raise ValueError(f"e_set must contain unique 1-indexed integers in 1..{k_out}")
    if c_set is not None:
        if len(c_set) == 0 or len(set(c_set)) != len(c_set) or any(x < 1 or x > k_out for x in c_set):
            raise ValueError(f"c_set must be non-empty unique 1-indexed integers in 1..{k_out}")

    if model_type == "multiplicative_weights":
        w = params.get("w")
        if w is None or len(w) != k_out:
            raise ValueError(f"w must have length k_outcomes={k_out} for multiplicative_weights")
        if sum(w) <= 0.0:
            raise ValueError("sum(w) must be strictly positive")
    elif model_type == "additive_shifts":
        delta = params.get("delta")
        if delta is None or len(delta) != k_out:
            raise ValueError(f"delta must have length k_outcomes={k_out} for additive_shifts")
        if abs(min(delta)) > 1e-9:
            raise ValueError(f"min(delta) must be 0 (got {min(delta)})")
        if sum(delta) >= 1.0 - 1e-12:
            raise ValueError(f"sum(delta) must be < 1 (got {sum(delta)})")


def batch_s01_g03(
    params: dict[str, Any], batch_size: int, rng: np.random.Generator
) -> tuple[int, int]:
    k_out = params["k_outcomes"]
    model_type = params["model_type"]
    e_set = params["e_set"]
    c_set = params.get("c_set")

    if model_type == "multiplicative_weights":
        w = params["w"]
        total_w = float(sum(w))
        probs = [float(wi) / total_w for wi in w]
    else:
        delta = params["delta"]
        dtot = float(sum(delta))
        p_min = (1.0 - dtot) / k_out
        probs = [p_min + float(di) for di in delta]

    x = sample_categorical_batch(probs, batch_size, rng) + 1
    e_mask = np.zeros(k_out + 1, dtype=bool)
    if e_set:
        e_mask[e_set] = True
    in_e = e_mask[x]

    if c_set is None:
        return int(in_e.sum()), batch_size

    c_mask = np.zeros(k_out + 1, dtype=bool)
    c_mask[c_set] = True
    in_c = c_mask[x]
    return int((in_e & in_c).sum()), int(in_c.sum())


S01_G03_SPEC = SimulatorSpec(
    gen_id="S01-G03",
    section=1,
    title="Finite Partition Probability Assignment (Multiplicative Weights & Additive Shifts)",
    verification_mode="Exact",
    param_schema=S01_G03_SCHEMA,
    validate_fn=validate_s01_g03,
    batch_fn=batch_s01_g03,
    method_flags=[],
    default_batch_size=200_000,
    max_raw=5_000_000,
    anchor_tests=[
        AnchorCase(
            name="worked_anchor_multiplicative",
            params={"k_outcomes": 3, "model_type": "multiplicative_weights", "w": [1.2, 1.0, 1.0], "e_set": [1]},
            expected=0.375,  # 1.2 / 3.2 = 3/8 (Booklet Q7 multiplicative)
        ),
        AnchorCase(
            name="worked_anchor_additive",
            params={"k_outcomes": 3, "model_type": "additive_shifts", "delta": [0.2, 0.0, 0.0], "e_set": [1]},
            expected=0.4666666666666667,  # (1 - 0.2)/3 + 0.2 = 7/15 (Booklet Q7 additive)
        ),
        AnchorCase(
            name="anchor_conditional_subset",
            params={
                "k_outcomes": 4,
                "model_type": "multiplicative_weights",
                "w": [1.0, 2.0, 3.0, 4.0],
                "e_set": [1, 2],
                "c_set": [2, 3, 4],
            },
            expected=0.2222222222222222,  # 2 / (2 + 3 + 4) = 2/9
        ),
    ],
    invalid_param_cases=[
        {"k_outcomes": 3, "model_type": "multiplicative_weights", "w": [0.0, 0.0, 0.0], "e_set": [1]},
        {"k_outcomes": 3, "model_type": "additive_shifts", "delta": [0.5, 0.5, 0.0], "e_set": [1]},
    ],
)


# ---------------------------------------------------------------------------
# S01-G04: Divisibility & Multi-Set Inclusion–Exclusion over Integer Intervals
# ---------------------------------------------------------------------------

S01_G04_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["low", "high", "d", "query_mode"],
    "properties": {
        "low": {
            "type": "integer",
            "minimum": 1,
            "description": "Lower bound of discrete uniform integer interval {L, ..., U} (symbol: L >= 1). MC-safe: 1..10^4.",
        },
        "high": {
            "type": "integer",
            "minimum": 1,
            "description": "Upper bound of discrete uniform integer interval {L, ..., U} (symbol: U >= L). MC-safe: L+19..10^6.",
        },
        "d": {
            "type": "array",
            "items": {"type": "integer", "minimum": 1},
            "minItems": 1,
            "maxItems": 10,
            "description": "Positive integer divisors (d_1, ..., d_m) (symbol: d, 1 <= m <= 6). MC-safe: 2..50.",
        },
        "query_mode": {
            "type": "string",
            "enum": ["none", "at_least_one", "first_only", "exact_mask", "at_least_r"],
            "description": "Boolean divisibility query mode (symbol: query_mode).",
        },
        "z": {
            "type": ["array", "null"],
            "items": {"type": "integer", "minimum": 0, "maximum": 1},
            "description": "Binary divisibility mask (z_1, ..., z_m) in {0, 1}^m for exact_mask (symbol: z).",
        },
        "r": {
            "type": ["integer", "null"],
            "minimum": 1,
            "description": "Minimum number of satisfied divisors for at_least_r (symbol: r, 1 <= r <= m).",
        },
    },
}


def validate_s01_g04(params: dict[str, Any]) -> None:
    low = params["low"]
    high = params["high"]
    d = params["d"]
    qm = params["query_mode"]
    z = params.get("z")
    r = params.get("r")

    if high < low:
        raise ValueError(f"high ({high}) must be >= low ({low})")
    if qm == "exact_mask":
        if z is None or len(z) != len(d):
            raise ValueError(f"z must have length len(d)={len(d)} for exact_mask")
    elif qm == "at_least_r":
        if r is None or r < 1 or r > len(d):
            raise ValueError(f"r must satisfy 1 <= r <= {len(d)} for at_least_r (got {r})")


def batch_s01_g04(
    params: dict[str, Any], batch_size: int, rng: np.random.Generator
) -> tuple[int, int]:
    low = params["low"]
    high = params["high"]
    d = np.asarray(params["d"], dtype=np.int64)
    qm = params["query_mode"]

    x = rng.integers(low, high + 1, size=batch_size, dtype=np.int64)
    div = (x[:, None] % d[None, :]) == 0

    if qm == "none":
        hits = int((div.sum(axis=1) == 0).sum())
    elif qm == "at_least_one":
        hits = int((div.sum(axis=1) >= 1).sum())
    elif qm == "first_only":
        hits = int((div[:, 0] & (div[:, 1:].sum(axis=1) == 0)).sum())
    elif qm == "exact_mask":
        z_arr = np.asarray(params["z"], dtype=bool)
        hits = int(np.all(div == z_arr[None, :], axis=1).sum())
    elif qm == "at_least_r":
        r = params["r"]
        hits = int((div.sum(axis=1) >= r).sum())
    else:
        raise ValueError(f"Unsupported query_mode: {qm!r}")

    return hits, batch_size


S01_G04_SPEC = SimulatorSpec(
    gen_id="S01-G04",
    section=1,
    title="Divisibility & Multi-Set Inclusion-Exclusion over Integer Intervals",
    verification_mode="Exact",
    param_schema=S01_G04_SCHEMA,
    validate_fn=validate_s01_g04,
    batch_fn=batch_s01_g04,
    method_flags=[],
    default_batch_size=200_000,
    max_raw=5_000_000,
    anchor_tests=[
        AnchorCase(
            name="worked_anchor_first_only",
            params={"low": 1, "high": 1000, "d": [3, 5], "query_mode": "first_only"},
            expected=0.267,  # (333 - 66) / 1000 (Booklet Q10a)
        ),
        AnchorCase(
            name="worked_anchor_none",
            params={"low": 1, "high": 1000, "d": [3, 5], "query_mode": "none"},
            expected=0.533,  # 1 - (333 + 200 - 66) / 1000 (Booklet Q10b)
        ),
        AnchorCase(
            name="anchor_at_least_one",
            params={"low": 1, "high": 1000, "d": [3, 5], "query_mode": "at_least_one"},
            expected=0.467,  # 467 / 1000
        ),
        AnchorCase(
            name="anchor_exact_mask",
            params={"low": 1, "high": 100, "d": [2, 3], "query_mode": "exact_mask", "z": [0, 1]},
            expected=0.17,  # (33 - 16) / 100
        ),
        AnchorCase(
            name="anchor_at_least_r",
            params={"low": 10, "high": 109, "d": [2, 3, 5], "query_mode": "at_least_r", "r": 2},
            expected=0.28,  # 28 / 100
        ),
    ],
    invalid_param_cases=[
        {"low": 100, "high": 50, "d": [2, 3], "query_mode": "none"},
        {"low": 1, "high": 100, "d": [2, 3], "query_mode": "at_least_r", "r": 3},
    ],
)


# ---------------------------------------------------------------------------
# S01-G05: Three-Event Venn / Boolean Probability System
# ---------------------------------------------------------------------------

S01_G05_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["e", "p_dgp"],
    "properties": {
        "m_matrix": {
            "type": ["array", "null"],
            "items": {
                "type": "array",
                "items": {"type": "integer", "minimum": 0, "maximum": 1},
                "minItems": 8,
                "maxItems": 8,
            },
            "description": "Optional K x 8 binary constraint matrix for observed Boolean events (symbol: M).",
        },
        "b": {
            "type": ["array", "null"],
            "items": {"type": "number", "minimum": 0.0, "maximum": 1.0},
            "description": "Optional length-K vector of observed event probabilities M p = b (symbol: b).",
        },
        "e": {
            "type": "array",
            "items": {"type": "integer", "minimum": 0, "maximum": 1},
            "minItems": 8,
            "maxItems": 8,
            "description": "Length-8 binary indicator of target Boolean event E over atomic Venn cells (000..111) (symbol: e).",
        },
        "f": {
            "type": ["array", "null"],
            "items": {"type": "integer", "minimum": 0, "maximum": 1},
            "minItems": 8,
            "maxItems": 8,
            "description": "Optional length-8 binary indicator of conditioning event F, or null (symbol: f).",
        },
        "p_dgp": {
            "type": "array",
            "items": {"type": "number", "minimum": 0.0, "maximum": 1.0},
            "minItems": 8,
            "maxItems": 8,
            "description": "Feasible 8-cell probability vector (p_000, ..., p_111) summing to 1 and satisfying M p_dgp = b (symbol: p_dgp).",
        },
    },
}


def validate_s01_g05(params: dict[str, Any]) -> None:
    p_dgp = params["p_dgp"]
    if abs(sum(p_dgp) - 1.0) > 1e-9:
        raise ValueError(f"p_dgp must sum to 1.0 (got {sum(p_dgp)})")

    m_matrix = params.get("m_matrix")
    b = params.get("b")
    if (m_matrix is None) != (b is None):
        raise ValueError("m_matrix and b must either both be provided or both be null")
    if m_matrix is not None and b is not None:
        if len(m_matrix) != len(b):
            raise ValueError(f"len(m_matrix) ({len(m_matrix)}) must equal len(b) ({len(b)})")
        for idx, (row, bi) in enumerate(zip(m_matrix, b)):
            lhs = sum(row[j] * p_dgp[j] for j in range(8))
            if abs(lhs - bi) > 1e-8:
                raise ValueError(
                    f"Constraint row {idx} violated by p_dgp: m_matrix[i]@p_dgp={lhs} != b[i]={bi}"
                )


def batch_s01_g05(
    params: dict[str, Any], batch_size: int, rng: np.random.Generator
) -> tuple[int, int]:
    p_dgp = params["p_dgp"]
    e_arr = np.asarray(params["e"], dtype=bool)
    f = params.get("f")

    cells = sample_categorical_batch(p_dgp, batch_size, rng)
    in_e = e_arr[cells]

    if f is None:
        return int(in_e.sum()), batch_size

    f_arr = np.asarray(f, dtype=bool)
    in_f = f_arr[cells]
    return int((in_e & in_f).sum()), int(in_f.sum())


S01_G05_SPEC = SimulatorSpec(
    gen_id="S01-G05",
    section=1,
    title="Three-Event Venn / Boolean Probability System",
    verification_mode="Exact",
    param_schema=S01_G05_SCHEMA,
    validate_fn=validate_s01_g05,
    batch_fn=batch_s01_g05,
    method_flags=[],
    default_batch_size=200_000,
    max_raw=5_000_000,
    anchor_tests=[
        AnchorCase(
            name="worked_anchor_q11",
            params={
                "m_matrix": [
                    [0, 0, 0, 0, 0, 1, 0, 1],
                    [0, 0, 0, 0, 1, 1, 0, 0],
                    [0, 0, 0, 0, 1, 0, 0, 0],
                ],
                "b": [0.55, 0.34, 0.15],
                "e": [0, 0, 0, 0, 0, 0, 0, 1],
                "p_dgp": [0.06, 0.06, 0.06, 0.06, 0.15, 0.19, 0.06, 0.36],
            },
            expected=0.36,  # p_111 = 0.55 - (0.34 - 0.15) = 0.36 (Booklet Q11)
        ),
        AnchorCase(
            name="anchor_conditional_venn",
            params={
                "e": [0, 0, 0, 0, 0, 0, 0, 1],
                "f": [0, 0, 0, 0, 1, 1, 1, 1],
                "p_dgp": [0.06, 0.06, 0.06, 0.06, 0.15, 0.19, 0.06, 0.36],
            },
            expected=0.47368421052631576,  # 0.36 / 0.76 = 9/19
        ),
    ],
    invalid_param_cases=[
        {
            "e": [0, 0, 0, 0, 0, 0, 0, 1],
            "p_dgp": [0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1],
        },
        {
            "m_matrix": [[0, 0, 0, 0, 1, 0, 0, 0]],
            "b": [0.5],
            "e": [0, 0, 0, 0, 0, 0, 0, 1],
            "p_dgp": [0.06, 0.06, 0.06, 0.06, 0.15, 0.19, 0.06, 0.36],
        },
    ],
)


# ---------------------------------------------------------------------------
# S01-G06: Generalized Monty Hall Problem
# ---------------------------------------------------------------------------

S01_G06_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["n_doors", "m", "k", "q"],
    "properties": {
        "n_doors": {
            "type": "integer",
            "minimum": 3,
            "maximum": 200,
            "description": "Total number of closed doors (symbol: N >= 3). MC-safe: 3..50.",
        },
        "m": {
            "type": "integer",
            "minimum": 1,
            "maximum": 198,
            "description": "Number of prize doors (symbol: m, 1 <= m <= N - 2). MC-safe: 1..N-2.",
        },
        "k": {
            "type": "integer",
            "minimum": 0,
            "maximum": 198,
            "description": "Number of unpicked empty doors opened by host (symbol: k, 0 <= k <= N - m - 1).",
        },
        "q": {
            "type": "number",
            "minimum": 0.0,
            "maximum": 1.0,
            "description": "Switching probability (symbol: q, 0 <= q <= 1; 0=stay, 1=switch).",
        },
    },
}


def validate_s01_g06(params: dict[str, Any]) -> None:
    n_doors = params["n_doors"]
    m = params["m"]
    k = params["k"]
    if m > n_doors - 2:
        raise ValueError(f"m ({m}) must be <= n_doors - 2 ({n_doors - 2})")
    if k > n_doors - m - 1:
        raise ValueError(f"k ({k}) must be <= n_doors - m - 1 ({n_doors - m - 1})")


def batch_s01_g06(
    params: dict[str, Any], batch_size: int, rng: np.random.Generator
) -> tuple[int, int]:
    n_doors = params["n_doors"]
    m = params["m"]
    k = params["k"]
    q = params["q"]

    row_idx = np.arange(batch_size)
    # 1. Select m prize doors uniformly without replacement
    prize_order = rng.random((batch_size, n_doors)).argsort(axis=1)
    is_prize = np.zeros((batch_size, n_doors), dtype=bool)
    is_prize[row_idx[:, None], prize_order[:, :m]] = True

    # 2. Contestant picks initial door d1 uniformly
    d1 = rng.integers(0, n_doors, size=batch_size)

    # 3. Host opens k unpicked empty doors
    is_opened = np.zeros((batch_size, n_doors), dtype=bool)
    if k > 0:
        eligible = ~is_prize
        eligible[row_idx, d1] = False
        u_host = rng.random((batch_size, n_doors))
        u_host[~eligible] = 2.0
        opened = u_host.argsort(axis=1)[:, :k]
        is_opened[row_idx[:, None], opened] = True

    # 4. Contestant switches with probability q to a uniform remaining unopened door
    do_switch = rng.random(batch_size) < q
    rem = ~is_opened
    rem[row_idx, d1] = False
    u_sw = rng.random((batch_size, n_doors))
    u_sw[~rem] = 2.0
    d_switch = u_sw.argmin(axis=1)

    d2 = np.where(do_switch, d_switch, d1)
    hits = int(is_prize[row_idx, d2].sum())
    return hits, batch_size


S01_G06_SPEC = SimulatorSpec(
    gen_id="S01-G06",
    section=1,
    title="Generalized Monty Hall Problem",
    verification_mode="Exact",
    param_schema=S01_G06_SCHEMA,
    validate_fn=validate_s01_g06,
    batch_fn=batch_s01_g06,
    method_flags=[],
    default_batch_size=50_000,
    max_raw=5_000_000,
    anchor_tests=[
        AnchorCase(
            name="worked_anchor_stay",
            params={"n_doors": 3, "m": 1, "k": 1, "q": 0.0},
            expected=0.3333333333333333,  # 1/3 (Lecture 1.1.1)
        ),
        AnchorCase(
            name="worked_anchor_switch",
            params={"n_doors": 3, "m": 1, "k": 1, "q": 1.0},
            expected=0.6666666666666666,  # 2/3 (Lecture 1.1.1)
        ),
        AnchorCase(
            name="anchor_general_mixed",
            params={"n_doors": 5, "m": 2, "k": 2, "q": 0.5},
            expected=0.6,  # (2/5) * (1 + 0.5*2/(5-1-2)) = 0.6
        ),
    ],
    invalid_param_cases=[
        {"n_doors": 3, "m": 2, "k": 0, "q": 1.0},
        {"n_doors": 5, "m": 2, "k": 3, "q": 1.0},
    ],
)


# ---------------------------------------------------------------------------
# S01-G07: Generalized Birthday & Multi-Way Collision Problem
# ---------------------------------------------------------------------------

S01_G07_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["n", "n_bins", "r", "mode"],
    "properties": {
        "n": {
            "type": "integer",
            "minimum": 2,
            "maximum": 500,
            "description": "Number of distinguishable items/people (symbol: n >= 2). MC-safe: 2..100.",
        },
        "n_bins": {
            "type": "integer",
            "minimum": 2,
            "maximum": 5000,
            "description": "Number of equally likely bins/days (symbol: M >= 2). MC-safe: 2..1000.",
        },
        "r": {
            "type": "integer",
            "minimum": 2,
            "maximum": 20,
            "description": "Collision multiplicity threshold (symbol: r >= 2). MC-safe: 2..4.",
        },
        "mode": {
            "type": "string",
            "enum": ["at_least_one_r_collision", "no_r_collision"],
            "description": "Target collision event mode (symbol: mode).",
        },
    },
}


def validate_s01_g07(params: dict[str, Any]) -> None:
    if params["n"] < 2 or params["n_bins"] < 2 or params["r"] < 2:
        raise ValueError("n, n_bins, r must all be >= 2")


def batch_s01_g07(
    params: dict[str, Any], batch_size: int, rng: np.random.Generator
) -> tuple[int, int]:
    n = params["n"]
    n_bins = params["n_bins"]
    r = params["r"]
    mode = params["mode"]

    if n < r:
        has_collision = np.zeros(batch_size, dtype=bool)
    else:
        bins = rng.integers(0, n_bins, size=(batch_size, n))
        sorted_bins = np.sort(bins, axis=1)
        has_collision = np.any(sorted_bins[:, : n - r + 1] == sorted_bins[:, r - 1 :], axis=1)

    if mode == "at_least_one_r_collision":
        hits = int(has_collision.sum())
    else:
        hits = int((~has_collision).sum())
    return hits, batch_size


S01_G07_SPEC = SimulatorSpec(
    gen_id="S01-G07",
    section=1,
    title="Generalized Birthday & Multi-Way Collision Problem",
    verification_mode="Exact",
    param_schema=S01_G07_SCHEMA,
    validate_fn=validate_s01_g07,
    batch_fn=batch_s01_g07,
    method_flags=[],
    default_batch_size=50_000,
    max_raw=5_000_000,
    anchor_tests=[
        AnchorCase(
            name="worked_anchor_birthday_23",
            params={"n": 23, "n_bins": 365, "r": 2, "mode": "at_least_one_r_collision"},
            expected=0.507297234324,  # 1 - 365! / ((365-23)! * 365^23)
        ),
        AnchorCase(
            name="anchor_no_r_collision",
            params={"n": 10, "n_bins": 30, "r": 2, "mode": "no_r_collision"},
            expected=0.184638775309,  # 30! / ((30-10)! * 30^10)
        ),
        AnchorCase(
            name="anchor_triple_collision",
            params={"n": 6, "n_bins": 10, "r": 3, "mode": "at_least_one_r_collision"},
            expected=0.1576,  # 1 - N(6, 10, <3) / 10^6
        ),
    ],
    invalid_param_cases=[
        {"n": 1, "n_bins": 365, "r": 2, "mode": "at_least_one_r_collision"},
        {"n": 10, "n_bins": 30, "r": 1, "mode": "no_r_collision"},
    ],
)


# ---------------------------------------------------------------------------
# S01-G08: Classical Multi-Category & Rank-Suit Combinatorial Hand Counting
# ---------------------------------------------------------------------------

S01_G08_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["structure", "n", "hand_pattern"],
    "properties": {
        "structure": {
            "type": "string",
            "enum": ["multi_category_urn", "rank_suit_deck"],
            "description": "Population structure (symbol: structure).",
        },
        "n_cats": {
            "type": ["integer", "null"],
            "minimum": 2,
            "maximum": 20,
            "description": "Number of categories for multi_category_urn (symbol: C >= 2). MC-safe: 2..8.",
        },
        "m": {
            "type": ["array", "null"],
            "items": {"type": "integer", "minimum": 1},
            "description": "Category sizes (m_1, ..., m_C) for multi_category_urn (symbol: m).",
        },
        "k": {
            "type": ["array", "null"],
            "items": {"type": "integer", "minimum": 0},
            "description": "Target category counts (k_1, ..., k_C) for exact_vector (symbol: k).",
        },
        "n_ranks": {
            "type": ["integer", "null"],
            "minimum": 2,
            "maximum": 50,
            "description": "Number of ranks for rank_suit_deck (symbol: R >= 2). MC-safe: 4..20.",
        },
        "n_suits": {
            "type": ["integer", "null"],
            "minimum": 2,
            "maximum": 20,
            "description": "Number of suits for rank_suit_deck (symbol: S >= 2). MC-safe: 2..6.",
        },
        "n": {
            "type": "integer",
            "minimum": 1,
            "maximum": 50,
            "description": "Hand/sample size drawn without replacement (symbol: n). MC-safe: 2..12.",
        },
        "hand_pattern": {
            "type": "string",
            "enum": [
                "exact_vector",
                "all_distinct_ranks",
                "single_suit_flush",
                "rank_multiplicity_signature",
            ],
            "description": "Target hand pattern (symbol: hand_pattern).",
        },
        "lam": {
            "type": ["array", "null"],
            "items": {"type": "integer", "minimum": 1},
            "description": "Non-increasing rank multiplicity partition for rank_multiplicity_signature (symbol: lambda).",
        },
    },
}


def validate_s01_g08(params: dict[str, Any]) -> None:
    structure = params["structure"]
    n = params["n"]
    pattern = params["hand_pattern"]

    if structure == "multi_category_urn":
        if pattern != "exact_vector":
            raise ValueError("multi_category_urn requires hand_pattern='exact_vector'")
        n_cats = params.get("n_cats")
        m = params.get("m")
        k = params.get("k")
        if n_cats is None or m is None or k is None:
            raise ValueError("n_cats, m, k are required for multi_category_urn")
        if len(m) != n_cats or len(k) != n_cats:
            raise ValueError(f"m and k must both have length n_cats={n_cats}")
        if any(kc > mc for kc, mc in zip(k, m)):
            raise ValueError("Each k_c must satisfy 0 <= k_c <= m_c")
        if sum(k) != n or n > sum(m):
            raise ValueError(f"sum(k)={sum(k)} must equal n={n} and n <= sum(m)={sum(m)}")
    elif structure == "rank_suit_deck":
        if pattern == "exact_vector":
            raise ValueError("rank_suit_deck does not support hand_pattern='exact_vector'")
        n_ranks = params.get("n_ranks")
        n_suits = params.get("n_suits")
        if n_ranks is None or n_suits is None:
            raise ValueError("n_ranks and n_suits are required for rank_suit_deck")
        if n < 2 or n > n_ranks * n_suits:
            raise ValueError(f"n ({n}) must satisfy 2 <= n <= n_ranks*n_suits ({n_ranks * n_suits})")
        if pattern in ("all_distinct_ranks", "single_suit_flush") and n > n_ranks:
            raise ValueError(f"n ({n}) must be <= n_ranks ({n_ranks}) for {pattern}")
        if pattern == "rank_multiplicity_signature":
            lam = params.get("lam")
            if lam is None or len(lam) == 0 or len(lam) > n_ranks:
                raise ValueError(f"lam must have length 1..n_ranks ({n_ranks})")
            if sum(lam) != n:
                raise ValueError(f"sum(lam)={sum(lam)} must equal n={n}")
            if any(v > n_suits for v in lam):
                raise ValueError(f"All entries of lam must be <= n_suits ({n_suits})")
            if any(lam[i] < lam[i + 1] for i in range(len(lam) - 1)):
                raise ValueError("lam must be non-increasing")


def batch_s01_g08(
    params: dict[str, Any], batch_size: int, rng: np.random.Generator
) -> tuple[int, int]:
    structure = params["structure"]
    n = params["n"]
    pattern = params["hand_pattern"]

    if structure == "multi_category_urn":
        n_cats = params["n_cats"]
        m = params["m"]
        k = params["k"]
        n_tot = sum(m)
        labels = np.repeat(np.arange(n_cats, dtype=np.int64), m)
        idx = rng.random((batch_size, n_tot)).argpartition(n, axis=1)[:, :n]
        hand_cats = labels[idx]
        match = np.ones(batch_size, dtype=bool)
        for c in range(n_cats):
            match &= (hand_cats == c).sum(axis=1) == k[c]
        return int(match.sum()), batch_size

    # structure == "rank_suit_deck"
    n_ranks = params["n_ranks"]
    n_suits = params["n_suits"]
    n_tot = n_ranks * n_suits
    hand = rng.random((batch_size, n_tot)).argpartition(n, axis=1)[:, :n]
    ranks = hand // n_suits
    suits = hand % n_suits

    if pattern == "all_distinct_ranks":
        sr = np.sort(ranks, axis=1)
        hits = int(np.all(sr[:, 1:] != sr[:, :-1], axis=1).sum())
    elif pattern == "single_suit_flush":
        hits = int(np.all(suits == suits[:, :1], axis=1).sum())
    elif pattern == "rank_multiplicity_signature":
        lam = params["lam"]
        counts = (ranks[:, :, None] == np.arange(n_ranks)[None, None, :]).sum(axis=1)
        sc = np.sort(counts, axis=1)[:, ::-1]
        target = np.zeros(n_ranks, dtype=np.int64)
        target[: len(lam)] = lam
        hits = int(np.all(sc == target[None, :], axis=1).sum())
    else:
        raise ValueError(f"Unsupported hand_pattern: {pattern!r}")

    return hits, batch_size


S01_G08_SPEC = SimulatorSpec(
    gen_id="S01-G08",
    section=1,
    title="Classical Multi-Category & Rank-Suit Combinatorial Hand Counting",
    verification_mode="Exact",
    param_schema=S01_G08_SCHEMA,
    validate_fn=validate_s01_g08,
    batch_fn=batch_s01_g08,
    method_flags=[],
    default_batch_size=50_000,
    max_raw=5_000_000,
    anchor_tests=[
        AnchorCase(
            name="worked_anchor_one_pair",
            params={
                "structure": "rank_suit_deck",
                "n_ranks": 13,
                "n_suits": 4,
                "n": 5,
                "hand_pattern": "rank_multiplicity_signature",
                "lam": [2, 1, 1, 1],
            },
            expected=0.422569027611,  # 352 / 833
        ),
        AnchorCase(
            name="anchor_all_distinct_ranks",
            params={
                "structure": "rank_suit_deck",
                "n_ranks": 13,
                "n_suits": 4,
                "n": 5,
                "hand_pattern": "all_distinct_ranks",
            },
            expected=0.507082833133,  # 2112 / 4165
        ),
        AnchorCase(
            name="anchor_single_suit_flush",
            params={
                "structure": "rank_suit_deck",
                "n_ranks": 6,
                "n_suits": 3,
                "n": 4,
                "hand_pattern": "single_suit_flush",
            },
            expected=0.014705882353,  # 3 * C(6,4) / C(18,4) = 1/68
        ),
        AnchorCase(
            name="anchor_multi_category_urn",
            params={
                "structure": "multi_category_urn",
                "n_cats": 3,
                "m": [4, 5, 6],
                "k": [1, 2, 1],
                "n": 4,
                "hand_pattern": "exact_vector",
            },
            expected=0.175824175824,  # C(4,1)C(5,2)C(6,1) / C(15,4) = 16/91
        ),
    ],
    invalid_param_cases=[
        {
            "structure": "multi_category_urn",
            "n_cats": 2,
            "m": [3, 4],
            "k": [4, 1],
            "n": 5,
            "hand_pattern": "exact_vector",
        },
        {
            "structure": "rank_suit_deck",
            "n_ranks": 13,
            "n_suits": 4,
            "n": 5,
            "hand_pattern": "rank_multiplicity_signature",
            "lam": [1, 2, 2],
        },
    ],
)


SPECS: list[SimulatorSpec] = [
    S01_G01_SPEC,
    S01_G02_SPEC,
    S01_G03_SPEC,
    S01_G04_SPEC,
    S01_G05_SPEC,
    S01_G06_SPEC,
    S01_G07_SPEC,
    S01_G08_SPEC,
]
