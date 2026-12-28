"""Section 02: Conditional Probability and Independence (S02-G01..S02-G09)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from simulations.base import (
    AnchorCase,
    SimulatorSpec,
    sample_categorical_batch,
)

# ---------------------------------------------------------------------------
# S02-G01: Conditional Sample-Space Filtering on Discrete Die Rolls and Tuples
# ---------------------------------------------------------------------------

S02_G01_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["n", "s", "cond_mode", "target_mode"],
    "properties": {
        "n": {
            "type": "integer",
            "minimum": 1,
            "maximum": 20,
            "description": "Number of independent die rolls (symbol: n; >=2 for abs_diff_eq). MC-safe: 2..4.",
        },
        "s": {
            "type": "integer",
            "minimum": 2,
            "maximum": 50,
            "description": "Number of die faces 1..s (symbol: s). MC-safe: 4..10.",
        },
        "w": {
            "type": ["array", "null"],
            "items": {"type": "number", "exclusiveMinimum": 0.0, "exclusiveMaximum": 1.0},
            "description": "Face probabilities (w_1..w_s) summing to 1, or null for uniform 1/s (symbol: w). MC-safe: uniform or >=0.05.",
        },
        "cond_mode": {
            "type": "string",
            "enum": ["sum_mod", "sum_range", "coord_eq"],
            "description": "Conditioning filter mode (symbol: cond_mode).",
        },
        "d": {
            "type": ["integer", "null"],
            "minimum": 2,
            "description": "Modulus divisor d >= 2 when cond_mode='sum_mod' (symbol: d). MC-safe: 2..6.",
        },
        "r": {
            "type": ["integer", "null"],
            "minimum": 0,
            "description": "Remainder 0 <= r < d when cond_mode='sum_mod' (symbol: r).",
        },
        "a_c": {
            "type": ["integer", "null"],
            "minimum": 1,
            "description": "Lower sum bound n <= a_c <= b_c when cond_mode='sum_range' (symbol: a_C).",
        },
        "b_c": {
            "type": ["integer", "null"],
            "minimum": 1,
            "description": "Upper sum bound a_c <= b_c <= n*s when cond_mode='sum_range' (symbol: b_C).",
        },
        "x_0": {
            "type": ["integer", "null"],
            "minimum": 1,
            "description": "Fixed first coordinate 1 <= x_0 <= s when cond_mode='coord_eq' (symbol: x_0).",
        },
        "target_mode": {
            "type": "string",
            "enum": ["all_eq", "abs_diff_eq", "sum_ge"],
            "description": "Target tuple event mode (symbol: target_mode).",
        },
        "t": {
            "type": ["integer", "null"],
            "minimum": 1,
            "description": "Target face value 1 <= t <= s when target_mode='all_eq' (symbol: t).",
        },
        "delta": {
            "type": ["integer", "null"],
            "minimum": 0,
            "description": "Adjacent difference 0 <= delta <= s-1 when target_mode='abs_diff_eq' (symbol: delta).",
        },
        "k_e": {
            "type": ["integer", "null"],
            "minimum": 1,
            "description": "Lower sum threshold n <= k_e <= n*s when target_mode='sum_ge' (symbol: k_E).",
        },
    },
}


def validate_s02_g01(params: dict[str, Any]) -> None:
    n, s = params["n"], params["s"]
    w = params.get("w")
    if w is not None:
        if len(w) != s:
            raise ValueError(f"w must have length s={s}, got {len(w)}")
        if not math.isclose(sum(w), 1.0, rel_tol=0.0, abs_tol=1e-6):
            raise ValueError(f"w must sum to 1, got {sum(w)}")

    cond_mode = params["cond_mode"]
    if cond_mode == "sum_mod":
        d, r = params.get("d"), params.get("r")
        if d is None or r is None or r < 0 or r >= d:
            raise ValueError(f"sum_mod requires d >= 2 and 0 <= r < d (got d={d}, r={r})")
    elif cond_mode == "sum_range":
        a_c, b_c = params.get("a_c"), params.get("b_c")
        if a_c is None or b_c is None or a_c < n or a_c > b_c or b_c > n * s:
            raise ValueError(f"sum_range requires n <= a_c <= b_c <= n*s (got a_c={a_c}, b_c={b_c})")
    elif cond_mode == "coord_eq":
        x_0 = params.get("x_0")
        if x_0 is None or x_0 < 1 or x_0 > s:
            raise ValueError(f"coord_eq requires 1 <= x_0 <= s (got x_0={x_0})")

    target_mode = params["target_mode"]
    if target_mode == "all_eq":
        t = params.get("t")
        if t is None or t < 1 or t > s:
            raise ValueError(f"all_eq requires 1 <= t <= s (got t={t})")
    elif target_mode == "abs_diff_eq":
        delta = params.get("delta")
        if n < 2:
            raise ValueError(f"abs_diff_eq requires n >= 2 (got n={n})")
        if delta is None or delta < 0 or delta > s - 1:
            raise ValueError(f"abs_diff_eq requires 0 <= delta <= s-1 (got delta={delta})")
    elif target_mode == "sum_ge":
        k_e = params.get("k_e")
        if k_e is None or k_e < n or k_e > n * s:
            raise ValueError(f"sum_ge requires n <= k_e <= n*s (got k_e={k_e})")


def batch_s02_g01(
    params: dict[str, Any], batch_size: int, rng: np.random.Generator
) -> tuple[int, int]:
    n, s = params["n"], params["s"]
    w = params.get("w")
    if w is None:
        rolls = rng.integers(1, s + 1, size=(batch_size, n))
    else:
        rolls = sample_categorical_batch(w, batch_size * n, rng).reshape(batch_size, n) + 1

    sums = rolls.sum(axis=1)
    cond_mode = params["cond_mode"]
    if cond_mode == "sum_mod":
        cond_mask = (sums % params["d"]) == params["r"]
    elif cond_mode == "sum_range":
        cond_mask = (sums >= params["a_c"]) & (sums <= params["b_c"])
    else:
        cond_mask = rolls[:, 0] == params["x_0"]

    target_mode = params["target_mode"]
    if target_mode == "all_eq":
        target_mask = np.all(rolls == params["t"], axis=1)
    elif target_mode == "abs_diff_eq":
        target_mask = np.abs(rolls[:, 0] - rolls[:, 1]) == params["delta"]
    else:
        target_mask = sums >= params["k_e"]

    return int((cond_mask & target_mask).sum()), int(cond_mask.sum())


S02_G01_SPEC = SimulatorSpec(
    gen_id="S02-G01",
    section=2,
    title="Conditional Sample-Space Filtering on Discrete Die Rolls and Tuples",
    verification_mode="Exact",
    param_schema=S02_G01_SCHEMA,
    validate_fn=validate_s02_g01,
    batch_fn=batch_s02_g01,
    method_flags=["conditional"],
    anchor_tests=[
        AnchorCase(
            name="worked_q13_sum_mod_all_eq",
            params={"n": 2, "s": 6, "w": None, "cond_mode": "sum_mod", "d": 5, "r": 0, "target_mode": "all_eq", "t": 5},
            expected=0.14285714285714285,  # 1/7
        ),
        AnchorCase(
            name="sum_range_abs_diff_eq",
            params={"n": 2, "s": 6, "cond_mode": "sum_range", "a_c": 7, "b_c": 9, "target_mode": "abs_diff_eq", "delta": 1},
            expected=0.26666666666666666,  # 4/15
        ),
        AnchorCase(
            name="coord_eq_sum_ge_weighted",
            params={"n": 2, "s": 4, "w": [0.1, 0.2, 0.3, 0.4], "cond_mode": "coord_eq", "x_0": 2, "target_mode": "sum_ge", "k_e": 5},
            expected=0.7,  # P(X_2 >= 3) = 0.3 + 0.4
        ),
    ],
    invalid_param_cases=[
        {"n": 2, "s": 6, "cond_mode": "sum_mod", "d": 5, "r": 5, "target_mode": "all_eq", "t": 5},
        {"n": 1, "s": 6, "cond_mode": "coord_eq", "x_0": 1, "target_mode": "abs_diff_eq", "delta": 0},
    ],
)


# ---------------------------------------------------------------------------
# S02-G02: Sequential Sampling Without Replacement
# ---------------------------------------------------------------------------

S02_G02_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["n_pop", "d_target", "query_mode"],
    "properties": {
        "n_pop": {
            "type": "integer",
            "minimum": 2,
            "maximum": 500,
            "description": "Finite population size (symbol: N). MC-safe: 8..60.",
        },
        "d_target": {
            "type": "integer",
            "minimum": 1,
            "description": "Number of target items 1 <= D <= N-1 (symbol: D). MC-safe: 2..N-2.",
        },
        "query_mode": {
            "type": "string",
            "enum": ["count_in_set", "positional_hit"],
            "description": "Query mode (symbol: query_mode).",
        },
        "i_c": {
            "type": ["array", "null"],
            "items": {"type": "integer", "minimum": 1},
            "description": "Conditioning 1-indexed draw positions in 1..N (empty/null for positional_hit) (symbol: I_C).",
        },
        "k_c": {
            "type": ["integer", "null"],
            "minimum": 0,
            "description": "Observed target count on I_C (symbol: k_C).",
        },
        "i_e": {
            "type": ["array", "null"],
            "items": {"type": "integer", "minimum": 1},
            "description": "Target 1-indexed draw positions disjoint from I_C for count_in_set (symbol: I_E).",
        },
        "a_e": {
            "type": ["integer", "null"],
            "minimum": 0,
            "description": "Lower target count bound on I_E for count_in_set (symbol: a_E).",
        },
        "b_e": {
            "type": ["integer", "null"],
            "minimum": 0,
            "description": "Upper target count bound on I_E for count_in_set (symbol: b_E).",
        },
        "hit_op": {
            "type": ["string", "null"],
            "enum": ["eq", "le", None],
            "description": "Hitting operator for positional_hit: 'eq' (exact draw k) or 'le' (at or before k) (symbol: hit_op).",
        },
        "r": {
            "type": ["integer", "null"],
            "minimum": 1,
            "description": "Target rank 1 <= r <= D for positional_hit (symbol: r).",
        },
        "k": {
            "type": ["integer", "null"],
            "minimum": 1,
            "description": "Draw index r <= k <= N - D + r for positional_hit (symbol: k).",
        },
    },
}


def validate_s02_g02(params: dict[str, Any]) -> None:
    n_pop, d_target = params["n_pop"], params["d_target"]
    if d_target >= n_pop:
        raise ValueError(f"d_target ({d_target}) must be <= n_pop - 1 ({n_pop - 1})")

    qmode = params["query_mode"]
    i_c = params.get("i_c") or []
    if len(set(i_c)) != len(i_c) or any(idx < 1 or idx > n_pop for idx in i_c):
        raise ValueError(f"i_c must contain distinct integers in 1..{n_pop}")

    if qmode == "count_in_set":
        m_c = len(i_c)
        if m_c > 0:
            k_c = params.get("k_c")
            lo_c = max(0, m_c - (n_pop - d_target))
            hi_c = min(m_c, d_target)
            if k_c is None or k_c < lo_c or k_c > hi_c:
                raise ValueError(f"k_c must satisfy {lo_c} <= k_c <= {hi_c} (got {k_c})")
        i_e = params.get("i_e")
        if not i_e or len(set(i_e)) != len(i_e) or any(idx < 1 or idx > n_pop for idx in i_e):
            raise ValueError(f"i_e must be non-empty distinct integers in 1..{n_pop}")
        if set(i_c) & set(i_e):
            raise ValueError("i_c and i_e must be disjoint")
        a_e, b_e = params.get("a_e"), params.get("b_e")
        if a_e is None or b_e is None or a_e < 0 or a_e > b_e or b_e > len(i_e):
            raise ValueError(f"0 <= a_e <= b_e <= {len(i_e)} required (got a_e={a_e}, b_e={b_e})")
    else:
        if i_c:
            raise ValueError("i_c must be empty or null for positional_hit")
        hit_op = params.get("hit_op")
        if hit_op not in ("eq", "le"):
            raise ValueError(f"positional_hit requires hit_op in ('eq', 'le'), got {hit_op!r}")
        r, k = params.get("r"), params.get("k")
        if r is None or r < 1 or r > d_target:
            raise ValueError(f"1 <= r <= d_target ({d_target}) required (got r={r})")
        if k is None or k < r or k > n_pop - d_target + r:
            raise ValueError(f"r <= k <= n_pop - d_target + r ({n_pop - d_target + r}) required (got k={k})")


def batch_s02_g02(
    params: dict[str, Any], batch_size: int, rng: np.random.Generator
) -> tuple[int, int]:
    n_pop, d_target = params["n_pop"], params["d_target"]
    qmode = params["query_mode"]

    rem_d = np.full(batch_size, d_target, dtype=np.int64)
    rem_n = n_pop

    if qmode == "count_in_set":
        i_c_set = set(params.get("i_c") or [])
        i_e_set = set(params["i_e"])
        max_pos = max(max(i_c_set) if i_c_set else 0, max(i_e_set))
        c_count = np.zeros(batch_size, dtype=np.int64)
        e_count = np.zeros(batch_size, dtype=np.int64)
        for pos in range(1, max_pos + 1):
            hit = rng.random(batch_size) < (rem_d / rem_n)
            rem_d -= hit
            rem_n -= 1
            if pos in i_c_set:
                c_count += hit
            if pos in i_e_set:
                e_count += hit
        target_mask = (e_count >= params["a_e"]) & (e_count <= params["b_e"])
        if i_c_set:
            cond_mask = c_count == params["k_c"]
            return int((cond_mask & target_mask).sum()), int(cond_mask.sum())
        return int(target_mask.sum()), batch_size

    k = params["k"]
    r = params["r"]
    cum_hits = np.zeros(batch_size, dtype=np.int64)
    hit_at_k = np.zeros(batch_size, dtype=bool)
    for pos in range(1, k + 1):
        hit = rng.random(batch_size) < (rem_d / rem_n)
        rem_d -= hit
        rem_n -= 1
        cum_hits += hit
        if pos == k:
            hit_at_k = hit
    if params["hit_op"] == "eq":
        target_mask = hit_at_k & (cum_hits == r)
    else:
        target_mask = cum_hits >= r
    return int(target_mask.sum()), batch_size


S02_G02_SPEC = SimulatorSpec(
    gen_id="S02-G02",
    section=2,
    title="Sequential Sampling Without Replacement: Conditional Subsequences and Positional Hitting",
    verification_mode="Exact",
    param_schema=S02_G02_SCHEMA,
    validate_fn=validate_s02_g02,
    batch_fn=batch_s02_g02,
    method_flags=["conditional"],
    anchor_tests=[
        AnchorCase(
            name="worked_q18_positional_hit_eq",
            params={"n_pop": 52, "d_target": 13, "query_mode": "positional_hit", "hit_op": "eq", "r": 4, "k": 10},
            expected=0.05898285394660414,  # 27417/464830
        ),
        AnchorCase(
            name="positional_hit_le",
            params={"n_pop": 20, "d_target": 6, "query_mode": "positional_hit", "hit_op": "le", "r": 2, "k": 5},
            expected=0.48348813209494323,  # 937/1938
        ),
        AnchorCase(
            name="q14_count_in_set_forward",
            params={"n_pop": 16, "d_target": 7, "query_mode": "count_in_set", "i_c": [1, 2, 3], "k_c": 0, "i_e": [4, 5], "a_e": 2, "b_e": 2},
            expected=0.2692307692307692,  # 7/26
        ),
        AnchorCase(
            name="q32_count_in_set_backward",
            params={"n_pop": 13, "d_target": 10, "query_mode": "count_in_set", "i_c": [2, 3, 4], "k_c": 3, "i_e": [1], "a_e": 1, "b_e": 1},
            expected=0.7,  # 7/10
        ),
    ],
    invalid_param_cases=[
        {"n_pop": 10, "d_target": 10, "query_mode": "positional_hit", "hit_op": "eq", "r": 1, "k": 1},
        {"n_pop": 10, "d_target": 4, "query_mode": "count_in_set", "i_c": [1, 2], "k_c": 1, "i_e": [2, 3], "a_e": 1, "b_e": 2},
    ],
)


# ---------------------------------------------------------------------------
# S02-G03: Law of Total Probability and Bayes' Theorem Over K Latent Causes
# ---------------------------------------------------------------------------

S02_G03_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["k_causes", "p", "m", "query_mode"],
    "properties": {
        "k_causes": {
            "type": "integer",
            "minimum": 2,
            "maximum": 20,
            "description": "Number of mutually exclusive latent causes (symbol: K). MC-safe: 2..8.",
        },
        "p": {
            "type": "array",
            "items": {"type": "number", "exclusiveMinimum": 0.0, "exclusiveMaximum": 1.0},
            "description": "Prior probabilities (p_1..p_K) summing to 1 (symbol: p). MC-safe: min >= 0.01.",
        },
        "q": {
            "type": ["array", "null"],
            "items": {"type": "number", "minimum": 0.0, "maximum": 1.0},
            "description": "Conditional positive probabilities (q_1..q_K), or null if q_bar and q_2 given for K=2,m=1 (symbol: q).",
        },
        "q_bar": {
            "type": ["number", "null"],
            "minimum": 0.0,
            "maximum": 1.0,
            "description": "Marginal positive rate when K=2, m=1, and q is null (symbol: q_bar).",
        },
        "q_2": {
            "type": ["number", "null"],
            "minimum": 0.0,
            "maximum": 1.0,
            "description": "Cause-2 positive rate when K=2, m=1, and q is null (symbol: q_2).",
        },
        "m": {
            "type": "integer",
            "minimum": 1,
            "maximum": 50,
            "description": "Number of conditionally independent binary trials (symbol: m). MC-safe: 1..5.",
        },
        "query_mode": {
            "type": "string",
            "enum": ["marginal", "posterior", "posterior_predictive"],
            "description": "Inference mode (symbol: query_mode).",
        },
        "a_e": {
            "type": ["integer", "null"],
            "minimum": 0,
            "description": "Lower bound 0 <= a_e <= b_e <= m for query_mode='marginal' (symbol: a_E).",
        },
        "b_e": {
            "type": ["integer", "null"],
            "minimum": 0,
            "description": "Upper bound a_e <= b_e <= m for query_mode='marginal' (symbol: b_E).",
        },
        "s_c": {
            "type": ["integer", "null"],
            "minimum": 0,
            "description": "Observed positive count 0 <= s_c <= m for posterior/posterior_predictive (symbol: s_C).",
        },
        "s_set": {
            "type": ["array", "null"],
            "items": {"type": "integer", "minimum": 1},
            "description": "Non-empty proper subset of 1..K for query_mode='posterior' (symbol: S).",
        },
    },
}


def _resolve_s02_g03_q(params: dict[str, Any]) -> list[float]:
    q = params.get("q")
    if q is not None:
        return [float(x) for x in q]
    p = params["p"]
    q_1 = (params["q_bar"] - p[1] * params["q_2"]) / p[0]
    return [float(q_1), float(params["q_2"])]


def validate_s02_g03(params: dict[str, Any]) -> None:
    k_causes, m = params["k_causes"], params["m"]
    p = params["p"]
    if len(p) != k_causes or not math.isclose(sum(p), 1.0, rel_tol=0.0, abs_tol=1e-6):
        raise ValueError(f"p must have length {k_causes} and sum to 1")

    q = params.get("q")
    if q is not None:
        if len(q) != k_causes:
            raise ValueError(f"q must have length {k_causes}")
    else:
        if k_causes != 2 or m != 1:
            raise ValueError("q can only be null when k_causes == 2 and m == 1")
        q_bar, q_2 = params.get("q_bar"), params.get("q_2")
        if q_bar is None or q_2 is None:
            raise ValueError("q_bar and q_2 are required when q is null")
        q_1 = (q_bar - p[1] * q_2) / p[0]
        if q_1 < -1e-9 or q_1 > 1.0 + 1e-9:
            raise ValueError(f"Implied q_1={q_1} is outside [0, 1]")

    qmode = params["query_mode"]
    if qmode == "marginal":
        a_e, b_e = params.get("a_e"), params.get("b_e")
        if a_e is None or b_e is None or a_e < 0 or a_e > b_e or b_e > m:
            raise ValueError(f"marginal requires 0 <= a_e <= b_e <= {m}")
    else:
        s_c = params.get("s_c")
        if s_c is None or s_c < 0 or s_c > m:
            raise ValueError(f"{qmode} requires 0 <= s_c <= {m}")
        if qmode == "posterior":
            s_set = params.get("s_set")
            if not s_set or len(set(s_set)) >= k_causes or any(i < 1 or i > k_causes for i in s_set):
                raise ValueError(f"posterior requires non-empty proper subset s_set of 1..{k_causes}")


def batch_s02_g03(
    params: dict[str, Any], batch_size: int, rng: np.random.Generator
) -> tuple[int, int]:
    p = params["p"]
    q_arr = np.asarray(np.clip(_resolve_s02_g03_q(params), 0.0, 1.0), dtype=np.float64)
    m = params["m"]

    cause_idx = sample_categorical_batch(p, batch_size, rng)
    q_trial = q_arr[cause_idx]
    h = rng.random((batch_size, m)) < q_trial[:, None]
    s_count = h.sum(axis=1)

    qmode = params["query_mode"]
    if qmode == "marginal":
        hits = int(((s_count >= params["a_e"]) & (s_count <= params["b_e"])).sum())
        return hits, batch_size

    cond_mask = s_count == params["s_c"]
    if qmode == "posterior":
        target_mask = np.isin(cause_idx + 1, params["s_set"])
    else:
        target_mask = rng.random(batch_size) < q_trial
    return int((cond_mask & target_mask).sum()), int(cond_mask.sum())


S02_G03_SPEC = SimulatorSpec(
    gen_id="S02-G03",
    section=2,
    title="Law of Total Probability and Bayes' Theorem Over K Latent Causes",
    verification_mode="Exact",
    param_schema=S02_G03_SCHEMA,
    validate_fn=validate_s02_g03,
    batch_fn=batch_s02_g03,
    method_flags=["conditional"],
    anchor_tests=[
        AnchorCase(
            name="worked_q17_posterior_inverse_rate",
            params={"k_causes": 2, "p": [0.82, 0.18], "q": None, "q_bar": 0.75, "q_2": 0.30, "m": 1, "query_mode": "posterior", "s_c": 1, "s_set": [1]},
            expected=0.928,  # 116/125
        ),
        AnchorCase(
            name="q26_marginal",
            params={"k_causes": 6, "p": [1.0 / 6.0] * 6, "q": [0.6, 0.5, 0.7, 0.9, 0.7, 0.8], "m": 1, "query_mode": "marginal", "a_e": 1, "b_e": 1},
            expected=0.7,
        ),
        AnchorCase(
            name="posterior_predictive",
            params={"k_causes": 2, "p": [0.5, 0.5], "q": [0.8, 0.2], "m": 2, "query_mode": "posterior_predictive", "s_c": 2},
            expected=0.7647058823529411,  # 13/17
        ),
    ],
    invalid_param_cases=[
        {"k_causes": 2, "p": [0.5, 0.5], "q": [0.2, 0.3], "m": 1, "query_mode": "posterior", "s_c": 1, "s_set": [1, 2]},
        {"k_causes": 2, "p": [0.8, 0.2], "q": None, "q_bar": 0.9, "q_2": 0.1, "m": 1, "query_mode": "posterior", "s_c": 1, "s_set": [1]},
    ],
)


# ---------------------------------------------------------------------------
# S02-G04: Multi-Urn and Multi-Card Sampling With Bayesian Inference
# ---------------------------------------------------------------------------

S02_G04_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["k_urns", "p", "r_counts", "b_counts", "with_replacement", "n", "r_c", "query_mode"],
    "properties": {
        "k_urns": {
            "type": "integer",
            "minimum": 2,
            "maximum": 20,
            "description": "Number of urns/cards (symbol: K). MC-safe: 2..6.",
        },
        "p": {
            "type": "array",
            "items": {"type": "number", "exclusiveMinimum": 0.0, "exclusiveMaximum": 1.0},
            "description": "Prior urn probabilities (p_1..p_K) summing to 1 (symbol: p). MC-safe: min >= 0.05.",
        },
        "r_counts": {
            "type": "array",
            "items": {"type": "integer", "minimum": 0},
            "description": "Target item counts (R_1..R_K) per urn (symbol: R). MC-safe: 0..50.",
        },
        "b_counts": {
            "type": "array",
            "items": {"type": "integer", "minimum": 0},
            "description": "Non-target item counts (B_1..B_K) per urn (symbol: B). MC-safe: 0..50.",
        },
        "with_replacement": {
            "type": "boolean",
            "description": "Whether Stage 1 draws are with replacement (symbol: with_replacement).",
        },
        "n": {
            "type": "integer",
            "minimum": 1,
            "maximum": 50,
            "description": "Number of Stage 1 draws (symbol: n). MC-safe: 1..6.",
        },
        "r_c": {
            "type": "integer",
            "minimum": 0,
            "description": "Observed Stage 1 target count 0 <= r_c <= n (symbol: r_C).",
        },
        "query_mode": {
            "type": "string",
            "enum": ["posterior_urn", "posterior_predictive"],
            "description": "Inference target mode (symbol: query_mode).",
        },
        "s_set": {
            "type": ["array", "null"],
            "items": {"type": "integer", "minimum": 1},
            "description": "Non-empty proper subset of 1..K for query_mode='posterior_urn' (symbol: S).",
        },
    },
}


def validate_s02_g04(params: dict[str, Any]) -> None:
    k_urns = params["k_urns"]
    p, r_counts, b_counts = params["p"], params["r_counts"], params["b_counts"]
    if len(p) != k_urns or len(r_counts) != k_urns or len(b_counts) != k_urns:
        raise ValueError(f"p, r_counts, b_counts must all have length {k_urns}")
    if not math.isclose(sum(p), 1.0, rel_tol=0.0, abs_tol=1e-6):
        raise ValueError(f"p must sum to 1, got {sum(p)}")
    n_totals = [r + b for r, b in zip(r_counts, b_counts)]
    if any(nt < 1 for nt in n_totals):
        raise ValueError("Every urn must have R_k + B_k >= 1")

    n, r_c = params["n"], params["r_c"]
    with_repl = params["with_replacement"]
    qmode = params["query_mode"]
    if r_c > n:
        raise ValueError(f"r_c ({r_c}) must be <= n ({n})")

    if not with_repl:
        req = n + 1 if qmode == "posterior_predictive" else n
        if min(n_totals) < req:
            raise ValueError(f"Without replacement requires min(N_k) >= {req}, got {min(n_totals)}")
        feasible = any(r_c <= rk and (n - r_c) <= bk for rk, bk in zip(r_counts, b_counts))
    else:
        feasible = any((r_c == 0 or rk > 0) and (n - r_c == 0 or bk > 0) for rk, bk in zip(r_counts, b_counts))
    if not feasible:
        raise ValueError(f"r_c={r_c} is impossible in all urns")

    if qmode == "posterior_urn":
        s_set = params.get("s_set")
        if not s_set or len(set(s_set)) >= k_urns or any(i < 1 or i > k_urns for i in s_set):
            raise ValueError(f"posterior_urn requires non-empty proper subset s_set of 1..{k_urns}")


def batch_s02_g04(
    params: dict[str, Any], batch_size: int, rng: np.random.Generator
) -> tuple[int, int]:
    p = params["p"]
    r_arr = np.asarray(params["r_counts"], dtype=np.int64)
    b_arr = np.asarray(params["b_counts"], dtype=np.int64)
    n_arr = r_arr + b_arr
    n = params["n"]

    u_idx = sample_categorical_batch(p, batch_size, rng)
    r_u = r_arr[u_idx]
    b_u = b_arr[u_idx]
    n_u = n_arr[u_idx]

    if params["with_replacement"]:
        y1 = rng.binomial(n, r_u / n_u)
    else:
        y1 = rng.hypergeometric(r_u, b_u, n)

    cond_mask = y1 == params["r_c"]
    if params["query_mode"] == "posterior_urn":
        target_mask = np.isin(u_idx + 1, params["s_set"])
    else:
        if params["with_replacement"]:
            theta = r_u / n_u
        else:
            theta = (r_u - y1) / (n_u - n)
        target_mask = rng.random(batch_size) < theta
    return int((cond_mask & target_mask).sum()), int(cond_mask.sum())


S02_G04_SPEC = SimulatorSpec(
    gen_id="S02-G04",
    section=2,
    title="Multi-Urn and Multi-Card Sampling With Bayesian Posterior and Predictive Inference",
    verification_mode="Exact",
    param_schema=S02_G04_SCHEMA,
    validate_fn=validate_s02_g04,
    batch_fn=batch_s02_g04,
    method_flags=["conditional"],
    anchor_tests=[
        AnchorCase(
            name="worked_q36_with_repl_predictive",
            params={"k_urns": 2, "p": [0.5, 0.5], "r_counts": [20, 25], "b_counts": [13, 8], "with_replacement": True, "n": 1, "r_c": 1, "query_mode": "posterior_predictive"},
            expected=0.6902356902356902,  # 205/297
        ),
        AnchorCase(
            name="q35_two_sided_cards_posterior_urn",
            params={"k_urns": 3, "p": [1.0 / 3.0] * 3, "r_counts": [0, 2, 1], "b_counts": [2, 0, 1], "with_replacement": False, "n": 1, "r_c": 1, "query_mode": "posterior_urn", "s_set": [3]},
            expected=0.3333333333333333,  # 1/3
        ),
        AnchorCase(
            name="without_repl_predictive",
            params={"k_urns": 2, "p": [0.5, 0.5], "r_counts": [3, 1], "b_counts": [1, 3], "with_replacement": False, "n": 1, "r_c": 1, "query_mode": "posterior_predictive"},
            expected=0.5,  # (3/4)*(2/3) + (1/4)*0 = 1/2
        ),
    ],
    invalid_param_cases=[
        {"k_urns": 2, "p": [0.5, 0.5], "r_counts": [1, 2], "b_counts": [1, 2], "with_replacement": False, "n": 2, "r_c": 1, "query_mode": "posterior_predictive"},
        {"k_urns": 2, "p": [0.5, 0.5], "r_counts": [0, 0], "b_counts": [2, 2], "with_replacement": True, "n": 1, "r_c": 1, "query_mode": "posterior_urn", "s_set": [1]},
    ],
)


# ---------------------------------------------------------------------------
# S02-G05: Two-Stage Urn Transfer with Bayesian Posterior Inference
# ---------------------------------------------------------------------------

S02_G05_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["r1", "b1", "r2", "b2", "m", "k", "s", "cond_active"],
    "properties": {
        "r1": {
            "type": "integer",
            "minimum": 1,
            "maximum": 200,
            "description": "Initial red (non-target) chips in Urn 1 (symbol: R_1). MC-safe: 2..25.",
        },
        "b1": {
            "type": "integer",
            "minimum": 1,
            "maximum": 200,
            "description": "Initial blue (target) chips in Urn 1 (symbol: B_1). MC-safe: 2..25.",
        },
        "r2": {
            "type": "integer",
            "minimum": 0,
            "maximum": 200,
            "description": "Initial red chips in Urn 2 (symbol: R_2). MC-safe: 0..10.",
        },
        "b2": {
            "type": "integer",
            "minimum": 0,
            "maximum": 200,
            "description": "Initial blue chips in Urn 2 (symbol: B_2). MC-safe: 0..10.",
        },
        "m": {
            "type": "integer",
            "minimum": 1,
            "description": "Chips transferred from Urn 1 to Urn 2 (symbol: m). MC-safe: 1..10.",
        },
        "k": {
            "type": "integer",
            "minimum": 1,
            "description": "Chips drawn from updated Urn 2 in Stage 2 (symbol: k). MC-safe: 1..5.",
        },
        "s": {
            "type": "integer",
            "minimum": 0,
            "description": "Observed/target blue count in Stage 2 (symbol: s).",
        },
        "cond_active": {
            "type": "boolean",
            "description": "If true, compute P(a_T <= T <= b_T | S_2 = s); if false, P(S_2 = s) (symbol: cond_active).",
        },
        "a_t": {
            "type": ["integer", "null"],
            "minimum": 0,
            "description": "Lower transfer bound when cond_active=true (symbol: a_T).",
        },
        "b_t": {
            "type": ["integer", "null"],
            "minimum": 0,
            "description": "Upper transfer bound when cond_active=true (symbol: b_T).",
        },
    },
}


def validate_s02_g05(params: dict[str, Any]) -> None:
    r1, b1, r2, b2 = params["r1"], params["b1"], params["r2"], params["b2"]
    m, k, s = params["m"], params["k"], params["s"]
    if m > r1 + b1:
        raise ValueError(f"m ({m}) must be <= r1 + b1 ({r1 + b1})")
    if k > r2 + b2 + m:
        raise ValueError(f"k ({k}) must be <= r2 + b2 + m ({r2 + b2 + m})")
    s_lo = max(0, k - (r2 + min(m, r1)))
    s_hi = min(k, b2 + min(m, b1))
    if s < s_lo or s > s_hi:
        raise ValueError(f"s ({s}) must satisfy {s_lo} <= s <= {s_hi}")

    if params["cond_active"]:
        a_t, b_t = params.get("a_t"), params.get("b_t")
        t_lo = max(0, m - r1)
        t_hi = min(m, b1)
        if a_t is None or b_t is None or a_t < t_lo or a_t > b_t or b_t > t_hi:
            raise ValueError(f"a_t, b_t must satisfy {t_lo} <= a_t <= b_t <= {t_hi}")


def batch_s02_g05(
    params: dict[str, Any], batch_size: int, rng: np.random.Generator
) -> tuple[int, int]:
    r1, b1, r2, b2 = params["r1"], params["b1"], params["r2"], params["b2"]
    m, k, s = params["m"], params["k"], params["s"]

    t_transfer = rng.hypergeometric(b1, r1, m, size=batch_size)
    s2 = rng.hypergeometric(b2 + t_transfer, r2 + (m - t_transfer), k)

    if params["cond_active"]:
        cond_mask = s2 == s
        target_mask = (t_transfer >= params["a_t"]) & (t_transfer <= params["b_t"])
        return int((cond_mask & target_mask).sum()), int(cond_mask.sum())
    return int((s2 == s).sum()), batch_size


S02_G05_SPEC = SimulatorSpec(
    gen_id="S02-G05",
    section=2,
    title="Two-Stage Urn Transfer with Bayesian Posterior Inference",
    verification_mode="Exact",
    param_schema=S02_G05_SCHEMA,
    validate_fn=validate_s02_g05,
    batch_fn=batch_s02_g05,
    method_flags=["conditional"],
    anchor_tests=[
        AnchorCase(
            name="worked_q37_posterior_transfer",
            params={"r1": 5, "b1": 3, "r2": 0, "b2": 0, "m": 4, "k": 1, "s": 1, "cond_active": True, "a_t": 2, "b_t": 2},
            expected=0.5714285714285714,  # 4/7
        ),
        AnchorCase(
            name="q37_marginal_stage2",
            params={"r1": 5, "b1": 3, "r2": 0, "b2": 0, "m": 4, "k": 1, "s": 1, "cond_active": False},
            expected=0.375,  # 3/8
        ),
    ],
    invalid_param_cases=[
        {"r1": 5, "b1": 3, "r2": 0, "b2": 0, "m": 9, "k": 1, "s": 1, "cond_active": False},
        {"r1": 5, "b1": 3, "r2": 0, "b2": 0, "m": 4, "k": 1, "s": 1, "cond_active": True, "a_t": 3, "b_t": 4},
    ],
)


# ---------------------------------------------------------------------------
# S02-G06: Independent Non-Identical Events and Series-Parallel Reliability
# ---------------------------------------------------------------------------

S02_G06_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["m_stages", "m_widths", "p_matrix", "query_mode"],
    "properties": {
        "m_stages": {
            "type": "integer",
            "minimum": 1,
            "maximum": 20,
            "description": "Number of stages in series (M=1 for single-stage modes) (symbol: M). MC-safe: 1..6.",
        },
        "m_widths": {
            "type": "array",
            "items": {"type": "integer", "minimum": 1, "maximum": 30},
            "description": "Number of parallel components m_j per stage (symbol: m). MC-safe: 1..8.",
        },
        "p_matrix": {
            "type": "array",
            "items": {
                "type": "array",
                "items": {"type": "number", "minimum": 0.0, "maximum": 1.0},
            },
            "description": "Component activation probabilities p_{j,l} (symbol: P). MC-safe: 0.05..0.95.",
        },
        "query_mode": {
            "type": "string",
            "enum": ["series_parallel_up", "at_least_one", "none", "exact_k"],
            "description": "Reliability / event query mode (symbol: query_mode).",
        },
        "k": {
            "type": ["integer", "null"],
            "minimum": 0,
            "description": "Exact active count 0 <= k <= m_1 when query_mode='exact_k' (symbol: k).",
        },
    },
}


def validate_s02_g06(params: dict[str, Any]) -> None:
    m_stages = params["m_stages"]
    m_widths = params["m_widths"]
    p_matrix = params["p_matrix"]
    if len(m_widths) != m_stages or len(p_matrix) != m_stages:
        raise ValueError(f"m_widths and p_matrix must have length m_stages={m_stages}")
    for j, (mj, row) in enumerate(zip(m_widths, p_matrix)):
        if len(row) != mj:
            raise ValueError(f"p_matrix[{j}] length {len(row)} != m_widths[{j}]={mj}")

    qmode = params["query_mode"]
    if qmode in ("at_least_one", "none", "exact_k") and m_stages != 1:
        raise ValueError(f"query_mode={qmode!r} requires m_stages == 1")
    if qmode == "exact_k":
        k = params.get("k")
        if k is None or k < 0 or k > m_widths[0]:
            raise ValueError(f"exact_k requires 0 <= k <= {m_widths[0]} (got k={k})")


def batch_s02_g06(
    params: dict[str, Any], batch_size: int, rng: np.random.Generator
) -> tuple[int, int]:
    qmode = params["query_mode"]
    p_matrix = params["p_matrix"]
    if qmode == "series_parallel_up":
        sys_up = np.ones(batch_size, dtype=bool)
        for row in p_matrix:
            p_row = np.asarray(row, dtype=np.float64)
            comp = rng.random((batch_size, p_row.size)) < p_row[None, :]
            sys_up &= np.any(comp, axis=1)
        return int(sys_up.sum()), batch_size

    p_row = np.asarray(p_matrix[0], dtype=np.float64)
    comp = rng.random((batch_size, p_row.size)) < p_row[None, :]
    if qmode == "at_least_one":
        return int(np.any(comp, axis=1).sum()), batch_size
    if qmode == "none":
        return int((~np.any(comp, axis=1)).sum()), batch_size
    return int((comp.sum(axis=1) == params["k"]).sum()), batch_size


S02_G06_SPEC = SimulatorSpec(
    gen_id="S02-G06",
    section=2,
    title="Independent Non-Identical Events and Series-Parallel System Reliability",
    verification_mode="Exact",
    param_schema=S02_G06_SCHEMA,
    validate_fn=validate_s02_g06,
    batch_fn=batch_s02_g06,
    method_flags=[],
    anchor_tests=[
        AnchorCase(
            name="worked_fig5_system_a",
            params={"m_stages": 2, "m_widths": [2, 2], "p_matrix": [[0.9, 0.9], [0.9, 0.9]], "query_mode": "series_parallel_up"},
            expected=0.9801,
        ),
        AnchorCase(
            name="worked_fig5_system_b",
            params={"m_stages": 2, "m_widths": [1, 3], "p_matrix": [[0.9], [0.9, 0.9, 0.9]], "query_mode": "series_parallel_up"},
            expected=0.8991,
        ),
        AnchorCase(
            name="at_least_one",
            params={"m_stages": 1, "m_widths": [3], "p_matrix": [[0.2, 0.3, 0.5]], "query_mode": "at_least_one"},
            expected=0.72,  # 1 - 0.8*0.7*0.5
        ),
        AnchorCase(
            name="none_active",
            params={"m_stages": 1, "m_widths": [3], "p_matrix": [[0.2, 0.3, 0.5]], "query_mode": "none"},
            expected=0.28,  # 0.8*0.7*0.5
        ),
        AnchorCase(
            name="exact_k_active",
            params={"m_stages": 1, "m_widths": [3], "p_matrix": [[0.2, 0.3, 0.5]], "query_mode": "exact_k", "k": 2},
            expected=0.22,  # 0.2*0.3*0.5 + 0.2*0.7*0.5 + 0.8*0.3*0.5
        ),
    ],
    invalid_param_cases=[
        {"m_stages": 2, "m_widths": [2, 2], "p_matrix": [[0.9, 0.9], [0.9]], "query_mode": "series_parallel_up"},
        {"m_stages": 2, "m_widths": [2, 2], "p_matrix": [[0.9, 0.9], [0.9, 0.9]], "query_mode": "none"},
    ],
)


# ---------------------------------------------------------------------------
# S02-G07: Repeated Independent Trials With Replacement & Positional Matching
# ---------------------------------------------------------------------------

S02_G07_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["n", "trial_mode", "a", "b", "c_0"],
    "properties": {
        "n": {
            "type": "integer",
            "minimum": 1,
            "maximum": 100,
            "description": "Number of independent trials (symbol: n). MC-safe: 2..20.",
        },
        "trial_mode": {
            "type": "string",
            "enum": ["urn_replacement", "die_match"],
            "description": "Per-trial mechanism (symbol: trial_mode).",
        },
        "r_balls": {
            "type": ["integer", "null"],
            "minimum": 1,
            "description": "Target balls in urn for urn_replacement (symbol: R). MC-safe: 1..20.",
        },
        "b_balls": {
            "type": ["integer", "null"],
            "minimum": 1,
            "description": "Non-target balls in urn for urn_replacement (symbol: B). MC-safe: 1..20.",
        },
        "s": {
            "type": ["integer", "null"],
            "minimum": 2,
            "description": "Die faces 1..s for die_match (symbol: s). MC-safe: 2..12.",
        },
        "t": {
            "type": ["array", "null"],
            "items": {"type": "integer", "minimum": 1},
            "description": "Target sequence (t_1..t_n) in 1..s for die_match (symbol: t).",
        },
        "a": {
            "type": "integer",
            "minimum": 0,
            "description": "Lower target count bound c_0 <= a <= b <= n (symbol: a).",
        },
        "b": {
            "type": "integer",
            "minimum": 0,
            "description": "Upper target count bound a <= b <= n (symbol: b).",
        },
        "c_0": {
            "type": "integer",
            "minimum": 0,
            "description": "Lower conditioning bound 0 <= c_0 <= n-1 (0 means unconditional) (symbol: c_0).",
        },
    },
}


def validate_s02_g07(params: dict[str, Any]) -> None:
    n, a, b, c_0 = params["n"], params["a"], params["b"], params["c_0"]
    if c_0 >= n:
        raise ValueError(f"c_0 ({c_0}) must be <= n - 1 ({n - 1})")
    if a < c_0 or a > b or b > n:
        raise ValueError(f"Bounds must satisfy c_0 ({c_0}) <= a ({a}) <= b ({b}) <= n ({n})")

    if params["trial_mode"] == "urn_replacement":
        if params.get("r_balls") is None or params.get("b_balls") is None:
            raise ValueError("urn_replacement requires r_balls and b_balls")
    else:
        s, t = params.get("s"), params.get("t")
        if s is None or t is None or len(t) != n or any(ti < 1 or ti > s for ti in t):
            raise ValueError(f"die_match requires s >= 2 and t of length {n} with entries in 1..{s}")


def batch_s02_g07(
    params: dict[str, Any], batch_size: int, rng: np.random.Generator
) -> tuple[int, int]:
    n = params["n"]
    if params["trial_mode"] == "urn_replacement":
        r_b, b_b = params["r_balls"], params["b_balls"]
        draws = rng.integers(1, r_b + b_b + 1, size=(batch_size, n))
        k_count = (draws <= r_b).sum(axis=1)
    else:
        s = params["s"]
        t_arr = np.asarray(params["t"], dtype=np.int64)
        draws = rng.integers(1, s + 1, size=(batch_size, n))
        k_count = (draws == t_arr[None, :]).sum(axis=1)

    target_mask = (k_count >= params["a"]) & (k_count <= params["b"])
    c_0 = params["c_0"]
    if c_0 == 0:
        return int(target_mask.sum()), batch_size
    cond_mask = k_count >= c_0
    return int((cond_mask & target_mask).sum()), int(cond_mask.sum())


S02_G07_SPEC = SimulatorSpec(
    gen_id="S02-G07",
    section=2,
    title="Repeated Independent Trials With Replacement and Positional Matching",
    verification_mode="Exact",
    param_schema=S02_G07_SCHEMA,
    validate_fn=validate_s02_g07,
    batch_fn=batch_s02_g07,
    method_flags=["conditional"],
    anchor_tests=[
        AnchorCase(
            name="worked_q21_die_match",
            params={"n": 6, "trial_mode": "die_match", "s": 6, "t": [1, 2, 3, 4, 5, 6], "a": 1, "b": 6, "c_0": 0},
            expected=0.6651020233196159,  # 31031/46656
        ),
        AnchorCase(
            name="q24_urn_replacement",
            params={"n": 5, "trial_mode": "urn_replacement", "r_balls": 4, "b_balls": 2, "a": 3, "b": 3, "c_0": 0},
            expected=0.3292181069958848,  # 80/243
        ),
        AnchorCase(
            name="conditional_c0_gt_0",
            params={"n": 4, "trial_mode": "urn_replacement", "r_balls": 1, "b_balls": 1, "a": 3, "b": 4, "c_0": 2},
            expected=0.45454545454545453,  # 5/11
        ),
    ],
    invalid_param_cases=[
        {"n": 4, "trial_mode": "urn_replacement", "r_balls": 1, "b_balls": 1, "a": 1, "b": 3, "c_0": 2},
        {"n": 3, "trial_mode": "die_match", "s": 6, "t": [1, 2], "a": 1, "b": 3, "c_0": 0},
    ],
)


# ---------------------------------------------------------------------------
# S02-G08: Competing Mutually Exclusive Events ("A Before B")
# ---------------------------------------------------------------------------

S02_G08_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["k_events", "p", "i_star", "cond_finish"],
    "properties": {
        "k_events": {
            "type": "integer",
            "minimum": 2,
            "maximum": 20,
            "description": "Number of competing mutually exclusive events A_1..A_K (symbol: K). MC-safe: 2..5.",
        },
        "p": {
            "type": "array",
            "items": {"type": "number", "exclusiveMinimum": 0.0, "exclusiveMaximum": 1.0},
            "description": "Event probabilities (p_1..p_K) with sum <= 1 (symbol: p). MC-safe: p_j >= 0.02, sum >= 0.05.",
        },
        "i_star": {
            "type": "integer",
            "minimum": 1,
            "description": "Designated winning event index 1 <= i_star <= K (symbol: i^*).",
        },
        "t_max": {
            "type": ["integer", "null"],
            "minimum": 1,
            "description": "Maximum trial horizon T_max, or null for infinity (symbol: T_max).",
        },
        "cond_finish": {
            "type": "string",
            "enum": ["unconditional", "within_horizon"],
            "description": "Whether to condition on termination by T_max (symbol: cond_finish).",
        },
    },
}


def validate_s02_g08(params: dict[str, Any]) -> None:
    k_events, p, i_star = params["k_events"], params["p"], params["i_star"]
    if len(p) != k_events:
        raise ValueError(f"p must have length {k_events}")
    if sum(p) > 1.0 + 1e-9:
        raise ValueError(f"sum(p) must be <= 1 (got {sum(p)})")
    if i_star < 1 or i_star > k_events:
        raise ValueError(f"i_star ({i_star}) must be in 1..{k_events}")
    if params["cond_finish"] == "within_horizon" and params.get("t_max") is None:
        raise ValueError("within_horizon requires finite t_max")


def batch_s02_g08(
    params: dict[str, Any], batch_size: int, rng: np.random.Generator
) -> tuple[int, int, int]:
    p = [float(x) for x in params["p"]]
    p_0 = max(0.0, 1.0 - sum(p))
    probs = [p_0] + p
    t_max = params.get("t_max")
    max_steps = t_max if t_max is not None else 10_000

    active = np.arange(batch_size, dtype=np.int64)
    winner = np.zeros(batch_size, dtype=np.int64)
    for _ in range(max_steps):
        if active.size == 0:
            break
        u = sample_categorical_batch(probs, active.size, rng)
        done = u != 0
        if np.any(done):
            winner[active[done]] = u[done]
            active = active[~done]

    i_star = params["i_star"]
    if params["cond_finish"] == "within_horizon":
        cond_mask = winner != 0
        hits = int(((winner == i_star) & cond_mask).sum())
        return hits, int(cond_mask.sum()), 0

    truncated = int(active.size) if t_max is None else 0
    valid = batch_size - truncated
    hits = int((winner == i_star).sum())
    return hits, valid, truncated


S02_G08_SPEC = SimulatorSpec(
    gen_id="S02-G08",
    section=2,
    title="Competing Mutually Exclusive Events in Repeated Independent Trials ('A Before B')",
    verification_mode="Exact",
    param_schema=S02_G08_SCHEMA,
    validate_fn=validate_s02_g08,
    batch_fn=batch_s02_g08,
    method_flags=["conditional", "infinite_horizon"],
    anchor_tests=[
        AnchorCase(
            name="worked_q25_a_before_b_infinite",
            params={"k_events": 2, "p": [0.25, 0.15], "i_star": 1, "t_max": None, "cond_finish": "unconditional"},
            expected=0.625,  # 5/8
        ),
        AnchorCase(
            name="finite_horizon_unconditional",
            params={"k_events": 3, "p": [0.2, 0.3, 0.1], "i_star": 2, "t_max": 3, "cond_finish": "unconditional"},
            expected=0.468,  # 117/250
        ),
        AnchorCase(
            name="finite_horizon_within_horizon",
            params={"k_events": 3, "p": [0.2, 0.3, 0.1], "i_star": 2, "t_max": 3, "cond_finish": "within_horizon"},
            expected=0.5,  # 0.3 / 0.6
        ),
    ],
    invalid_param_cases=[
        {"k_events": 2, "p": [0.6, 0.5], "i_star": 1, "t_max": None, "cond_finish": "unconditional"},
        {"k_events": 2, "p": [0.25, 0.15], "i_star": 1, "t_max": None, "cond_finish": "within_horizon"},
    ],
)


# ---------------------------------------------------------------------------
# S02-G09: Conditional Probability & Independence Verification
# ---------------------------------------------------------------------------

S02_G09_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["model_mode", "query_type"],
    "properties": {
        "model_mode": {
            "type": "string",
            "enum": ["binary_seq", "single_die", "weighted_pair_strata"],
            "description": "Discrete probability model (symbol: model_mode).",
        },
        "query_type": {
            "type": "string",
            "enum": ["cond_prob", "marginal_prob", "joint_prob"],
            "description": "Query type: P(E|C), P(E), or P(E and C) (symbol: query_type).",
        },
        "n": {
            "type": ["integer", "null"],
            "minimum": 2,
            "maximum": 50,
            "description": "Sequence length for binary_seq (symbol: n). MC-safe: 2..10.",
        },
        "p": {
            "type": ["number", "null"],
            "exclusiveMinimum": 0.0,
            "exclusiveMaximum": 1.0,
            "description": "Bernoulli probability for binary_seq (symbol: p). MC-safe: 0.2..0.8.",
        },
        "l_e": {
            "type": ["integer", "null"],
            "minimum": 0,
            "description": "Lower sum bound for E_0 in binary_seq (symbol: l_E).",
        },
        "u_e": {
            "type": ["integer", "null"],
            "minimum": 0,
            "description": "Upper sum bound for E_0 in binary_seq (symbol: u_E).",
        },
        "seq_cond_type": {
            "type": ["string", "null"],
            "enum": ["sum_interval", "prefix_ones", None],
            "description": "Conditioning predicate type for binary_seq (symbol: seq_cond_type).",
        },
        "l_c": {
            "type": ["integer", "null"],
            "minimum": 0,
            "description": "Lower sum bound for sum_interval in binary_seq (symbol: l_C).",
        },
        "u_c": {
            "type": ["integer", "null"],
            "minimum": 0,
            "description": "Upper sum bound for sum_interval in binary_seq (symbol: u_C).",
        },
        "r": {
            "type": ["integer", "null"],
            "minimum": 1,
            "description": "Prefix length 1 <= r <= n for prefix_ones in binary_seq (symbol: r).",
        },
        "s": {
            "type": ["integer", "null"],
            "minimum": 2,
            "maximum": 100,
            "description": "Die faces 1..s for single_die (symbol: s). MC-safe: 4..12.",
        },
        "e_set": {
            "type": ["array", "null"],
            "items": {"type": "integer", "minimum": 1},
            "description": "Target subset of 1..s for single_die (symbol: E_set).",
        },
        "c_set": {
            "type": ["array", "null"],
            "items": {"type": "integer", "minimum": 1},
            "description": "Conditioning subset of 1..s for single_die (symbol: C_set).",
        },
        "n_cand": {
            "type": ["integer", "null"],
            "minimum": 4,
            "maximum": 100,
            "description": "Total candidates N >= 4 for weighted_pair_strata (symbol: N). MC-safe: 4..20.",
        },
        "k_sel": {
            "type": ["integer", "null"],
            "minimum": 2,
            "description": "Subset size 2 <= k <= N-2 for weighted_pair_strata (symbol: k).",
        },
        "w": {
            "type": ["array", "null"],
            "items": {"type": "number", "minimum": 0.0, "maximum": 1.0},
            "description": "Joint stratum PMF [w_11, w_10, w_01, w_00] summing to 1 (symbol: w).",
        },
        "c_v": {
            "type": ["integer", "null"],
            "enum": [0, 1, None],
            "description": "Conditioning value I_v = c_v in {0, 1} for weighted_pair_strata (symbol: c_v).",
        },
    },
}


def validate_s02_g09(params: dict[str, Any]) -> None:
    mmode, qtype = params["model_mode"], params["query_type"]
    if mmode == "binary_seq":
        n, p = params.get("n"), params.get("p")
        l_e, u_e = params.get("l_e"), params.get("u_e")
        if n is None or p is None or l_e is None or u_e is None or l_e > u_e or u_e > n:
            raise ValueError("binary_seq requires n, p, and 0 <= l_e <= u_e <= n")
        if qtype != "marginal_prob":
            sct = params.get("seq_cond_type")
            if sct == "sum_interval":
                l_c, u_c = params.get("l_c"), params.get("u_c")
                if l_c is None or u_c is None or l_c > u_c or u_c > n:
                    raise ValueError("sum_interval requires 0 <= l_c <= u_c <= n")
            elif sct == "prefix_ones":
                r = params.get("r")
                if r is None or r < 1 or r > n:
                    raise ValueError("prefix_ones requires 1 <= r <= n")
            else:
                raise ValueError(f"binary_seq with {qtype} requires seq_cond_type")
    elif mmode == "single_die":
        s, e_set = params.get("s"), params.get("e_set")
        if s is None or not e_set or any(x < 1 or x > s for x in e_set):
            raise ValueError("single_die requires s >= 2 and non-empty e_set in 1..s")
        if qtype != "marginal_prob":
            c_set = params.get("c_set")
            if not c_set or any(x < 1 or x > s for x in c_set):
                raise ValueError("single_die with cond/joint requires non-empty c_set in 1..s")
    else:
        n_cand, k_sel, w = params.get("n_cand"), params.get("k_sel"), params.get("w")
        if n_cand is None or k_sel is None or k_sel < 2 or k_sel > n_cand - 2:
            raise ValueError("weighted_pair_strata requires n_cand >= 4 and 2 <= k_sel <= n_cand - 2")
        if w is None or len(w) != 4 or not math.isclose(sum(w), 1.0, rel_tol=0.0, abs_tol=1e-6):
            raise ValueError("weighted_pair_strata requires w of length 4 summing to 1")
        if qtype != "marginal_prob" and params.get("c_v") not in (0, 1):
            raise ValueError("weighted_pair_strata with cond/joint requires c_v in (0, 1)")


def batch_s02_g09(
    params: dict[str, Any], batch_size: int, rng: np.random.Generator
) -> tuple[int, int]:
    mmode, qtype = params["model_mode"], params["query_type"]
    c0 = np.ones(batch_size, dtype=bool)

    if mmode == "binary_seq":
        x = rng.random((batch_size, params["n"])) < params["p"]
        s_sum = x.sum(axis=1)
        e0 = (s_sum >= params["l_e"]) & (s_sum <= params["u_e"])
        if qtype != "marginal_prob":
            if params["seq_cond_type"] == "sum_interval":
                c0 = (s_sum >= params["l_c"]) & (s_sum <= params["u_c"])
            else:
                c0 = np.all(x[:, : params["r"]], axis=1)
    elif mmode == "single_die":
        x = rng.integers(1, params["s"] + 1, size=batch_size)
        e0 = np.isin(x, params["e_set"])
        if qtype != "marginal_prob":
            c0 = np.isin(x, params["c_set"])
    else:
        idx = sample_categorical_batch(params["w"], batch_size, rng)
        i_u = idx < 2
        i_v = ((idx == 0) | (idx == 2)).astype(np.int64)
        e0 = i_u
        if qtype != "marginal_prob":
            c0 = i_v == params["c_v"]

    if qtype == "marginal_prob":
        return int(e0.sum()), batch_size
    if qtype == "joint_prob":
        return int((e0 & c0).sum()), batch_size
    return int((e0 & c0).sum()), int(c0.sum())


S02_G09_SPEC = SimulatorSpec(
    gen_id="S02-G09",
    section=2,
    title="Conditional Probability and Independence Verification on Discrete Binary Sequences and Weighted Strata",
    verification_mode="Exact",
    param_schema=S02_G09_SCHEMA,
    validate_fn=validate_s02_g09,
    batch_fn=batch_s02_g09,
    method_flags=["conditional"],
    anchor_tests=[
        AnchorCase(
            name="worked_q22_binary_seq_n3_cond",
            params={"model_mode": "binary_seq", "query_type": "cond_prob", "n": 3, "p": 0.5, "l_e": 1, "u_e": 2, "seq_cond_type": "sum_interval", "l_c": 0, "u_c": 1},
            expected=0.75,
        ),
        AnchorCase(
            name="example_2_6_prefix_ones_joint",
            params={"model_mode": "binary_seq", "query_type": "joint_prob", "n": 2, "p": 0.5, "l_e": 1, "u_e": 1, "seq_cond_type": "prefix_ones", "r": 1},
            expected=0.25,
        ),
        AnchorCase(
            name="single_die_marginal",
            params={"model_mode": "single_die", "query_type": "marginal_prob", "s": 6, "e_set": [2, 4, 6]},
            expected=0.5,
        ),
        AnchorCase(
            name="example_2_4_weighted_pair_strata",
            params={"model_mode": "weighted_pair_strata", "query_type": "cond_prob", "n_cand": 6, "k_sel": 3, "w": [5.0 / 60.0, 10.0 / 24.0, 10.0 / 24.0, 10.0 / 120.0], "c_v": 0},
            expected=0.8333333333333334,  # 5/6
        ),
        AnchorCase(
            name="example_2_4_weighted_pair_strata_cv1",
            params={"model_mode": "weighted_pair_strata", "query_type": "cond_prob", "n_cand": 6, "k_sel": 3, "w": [5.0 / 60.0, 10.0 / 24.0, 10.0 / 24.0, 10.0 / 120.0], "c_v": 1},
            expected=0.16666666666666666,  # 1/6
        ),
    ],
    invalid_param_cases=[
        {"model_mode": "binary_seq", "query_type": "cond_prob", "n": 3, "p": 0.5, "l_e": 1, "u_e": 4, "seq_cond_type": "sum_interval", "l_c": 0, "u_c": 1},
        {"model_mode": "weighted_pair_strata", "query_type": "cond_prob", "n_cand": 4, "k_sel": 3, "w": [0.25, 0.25, 0.25, 0.25], "c_v": 0},
    ],
)

SPECS: list[SimulatorSpec] = [
    S02_G01_SPEC,
    S02_G02_SPEC,
    S02_G03_SPEC,
    S02_G04_SPEC,
    S02_G05_SPEC,
    S02_G06_SPEC,
    S02_G07_SPEC,
    S02_G08_SPEC,
    S02_G09_SPEC,
]
