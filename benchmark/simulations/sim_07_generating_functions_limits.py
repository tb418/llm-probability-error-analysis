"""Monte Carlo simulators for Section 07: Generating Functions and Limit Theorems.

Covers S07-G01 through S07-G09 from `generalizations/gen_07_generating_functions_limits.md`.
All batch_* functions simulate ONLY the primitive random experiment using vectorized NumPy
and the provided `rng`, with no derived closed-form CDF/PMF/PDF/convolution shortcuts.
"""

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
# S07-G01: PGF-Defined Discrete Distributions, Moment-Defined Intervals & Transformed Events
# ---------------------------------------------------------------------------

S07_G01_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["pgf_family", "r", "a", "b", "query_mode"],
    "properties": {
        "pgf_family": {
            "type": "string",
            "enum": ["poly", "binom", "pois", "geom"],
            "description": "PGF family defining X (symbol: pgf_family).",
        },
        "m": {
            "type": ["integer", "null"],
            "minimum": 1,
            "maximum": 50,
            "description": "Polynomial degree or Binomial trial count (symbol: m). MC-safe: 2..20.",
        },
        "c": {
            "type": ["array", "null"],
            "items": {"type": "number", "minimum": 0.0},
            "minItems": 2,
            "description": "PMF coefficients (c_0, ..., c_m) summing to 1 for pgf_family='poly' (symbol: c).",
        },
        "p": {
            "type": ["number", "null"],
            "exclusiveMinimum": 0.0,
            "exclusiveMaximum": 1.0,
            "description": "Success probability for pgf_family='binom' or 'geom' (symbol: p). MC-safe: 0.15..0.85.",
        },
        "lam": {
            "type": ["number", "null"],
            "exclusiveMinimum": 0.0,
            "maximum": 50.0,
            "description": "Poisson rate parameter for pgf_family='pois' (symbol: lambda). MC-safe: 0.5..12.",
        },
        "r": {
            "type": "integer",
            "minimum": 1,
            "maximum": 3,
            "description": "Power exponent in Y = a * X^r + b (symbol: r).",
        },
        "a": {
            "type": "number",
            "exclusiveMinimum": 0.0,
            "description": "Positive scale factor in Y = a * X^r + b (symbol: a). MC-safe: 0.5..10.",
        },
        "b": {
            "type": "number",
            "description": "Additive shift in Y = a * X^r + b (symbol: b). MC-safe: -10..10.",
        },
        "query_mode": {
            "type": "string",
            "enum": ["interval", "moment_band"],
            "description": "Event query mode: interval on Y or moment_band around mu_X (symbol: query_mode).",
        },
        "u": {
            "type": ["number", "null"],
            "description": "Lower bound on Y for query_mode='interval' (null means -inf) (symbol: u).",
        },
        "v": {
            "type": ["number", "null"],
            "description": "Upper bound on Y for query_mode='interval' (null means +inf) (symbol: v).",
        },
        "kappa": {
            "type": ["number", "null"],
            "exclusiveMinimum": 0.0,
            "description": "Standard-deviation multiplier for query_mode='moment_band' (symbol: kappa).",
        },
    },
}


def validate_s07_g01(params: dict[str, Any]) -> None:
    fam = params["pgf_family"]
    if fam == "poly":
        m = params.get("m")
        c = params.get("c")
        if m is None or c is None:
            raise ValueError("pgf_family='poly' requires 'm' and 'c'")
        if len(c) != m + 1:
            raise ValueError(f"len(c)={len(c)} must equal m+1={m + 1}")
        if abs(sum(c) - 1.0) > 1e-6:
            raise ValueError(f"sum(c)={sum(c)} must equal 1.0")
    elif fam == "binom":
        if params.get("m") is None or params.get("p") is None:
            raise ValueError("pgf_family='binom' requires 'm' and 'p'")
    elif fam == "pois":
        if params.get("lam") is None:
            raise ValueError("pgf_family='pois' requires 'lam'")
    elif fam == "geom":
        if params.get("p") is None:
            raise ValueError("pgf_family='geom' requires 'p'")

    qmode = params["query_mode"]
    if qmode == "interval":
        u = params.get("u")
        v = params.get("v")
        if u is None and v is None:
            raise ValueError("query_mode='interval' requires at least one of 'u' or 'v'")
        if u is not None and v is not None and u > v:
            raise ValueError(f"u ({u}) must be <= v ({v})")
    elif qmode == "moment_band":
        if params.get("kappa") is None:
            raise ValueError("query_mode='moment_band' requires 'kappa'")


def batch_s07_g01(
    params: dict[str, Any], batch_size: int, rng: np.random.Generator
) -> tuple[int, int]:
    fam = params["pgf_family"]
    if fam == "poly":
        x = sample_categorical_batch(params["c"], batch_size, rng)
    elif fam == "binom":
        m = params["m"]
        p = params["p"]
        trials = rng.random((batch_size, m)) < p
        x = trials.sum(axis=1, dtype=np.int64)
    elif fam == "pois":
        x = rng.poisson(params["lam"], size=batch_size).astype(np.int64)
    else:  # geom: failures before 1st success
        x = (rng.geometric(params["p"], size=batch_size) - 1).astype(np.int64)

    if params["query_mode"] == "interval":
        y = params["a"] * (x.astype(np.float64) ** params["r"]) + params["b"]
        u = params.get("u")
        v = params.get("v")
        mask = np.ones(batch_size, dtype=bool)
        if u is not None:
            mask &= y >= u
        if v is not None:
            mask &= y <= v
        return int(mask.sum()), batch_size

    # moment_band: fixed problem-level moments from P_X'(1) and P_X''(1)
    if fam == "poly":
        c = params["c"]
        mu_x = sum(k * ck for k, ck in enumerate(c))
        second_fact = sum(k * (k - 1) * ck for k, ck in enumerate(c))
        var_x = max(0.0, second_fact + mu_x - mu_x * mu_x)
    elif fam == "binom":
        m = params["m"]
        p = params["p"]
        mu_x = m * p
        var_x = m * p * (1.0 - p)
    elif fam == "pois":
        lam = params["lam"]
        mu_x = lam
        var_x = lam
    else:  # geom
        p = params["p"]
        mu_x = (1.0 - p) / p
        var_x = (1.0 - p) / (p * p)

    sigma_x = math.sqrt(var_x)
    kappa = params["kappa"]
    mask = np.abs(x.astype(np.float64) - mu_x) <= kappa * sigma_x
    return int(mask.sum()), batch_size


S07_G01_SPEC = SimulatorSpec(
    gen_id="S07-G01",
    section=7,
    title="PGF-Defined Discrete Distributions, Moment-Defined Intervals & Transformed Events",
    verification_mode="Exact",
    param_schema=S07_G01_SCHEMA,
    validate_fn=validate_s07_g01,
    batch_fn=batch_s07_g01,
    method_flags=[],
    anchor_tests=[
        AnchorCase(
            name="q189_poly_interval",
            params={
                "pgf_family": "poly",
                "m": 3,
                "c": [0.3, 0.2, 0.1, 0.4],
                "r": 3,
                "a": 1.0,
                "b": 0.0,
                "query_mode": "interval",
                "u": 8.0,
                "v": 27.0,
            },
            expected=0.5,  # p(2) + p(3) = 0.1 + 0.4
        ),
        AnchorCase(
            name="q189_poly_moment_band",
            params={
                "pgf_family": "poly",
                "m": 3,
                "c": [0.3, 0.2, 0.1, 0.4],
                "r": 1,
                "a": 1.0,
                "b": 0.0,
                "query_mode": "moment_band",
                "kappa": 1.0,
            },
            expected=0.3,  # |X - 1.6| <= sqrt(1.64) -> X in {1, 2} -> 0.2 + 0.1
        ),
        AnchorCase(
            name="binom_interval",
            params={
                "pgf_family": "binom",
                "m": 6,
                "p": 0.4,
                "r": 1,
                "a": 2.0,
                "b": 1.0,
                "query_mode": "interval",
                "u": 5.0,
                "v": 9.0,
            },
            expected=0.72576,  # P(2 <= X <= 4) for Binom(6, 0.4)
        ),
        AnchorCase(
            name="pois_moment_band",
            params={
                "pgf_family": "pois",
                "lam": 3.0,
                "r": 1,
                "a": 1.0,
                "b": 0.0,
                "query_mode": "moment_band",
                "kappa": 1.0,
            },
            expected=0.6161149710523164,  # P(|X - 3| <= sqrt(3)) = P(2 <= X <= 4) for Pois(3)
        ),
        AnchorCase(
            name="geom_interval",
            params={
                "pgf_family": "geom",
                "p": 0.5,
                "r": 2,
                "a": 1.0,
                "b": 0.0,
                "query_mode": "interval",
                "u": 1.0,
                "v": 9.0,
            },
            expected=0.4375,  # P(1 <= X <= 3) for G(0.5) = 0.25 + 0.125 + 0.0625
        ),
    ],
    invalid_param_cases=[
        {
            "pgf_family": "poly",
            "m": 2,
            "c": [0.5, 0.5, 0.5],
            "r": 1,
            "a": 1.0,
            "b": 0.0,
            "query_mode": "interval",
            "u": 0.0,
            "v": 2.0,
        },
        {
            "pgf_family": "binom",
            "m": 5,
            "r": 1,
            "a": 1.0,
            "b": 0.0,
            "query_mode": "moment_band",
            "kappa": 1.0,
        },
    ],
)


# ---------------------------------------------------------------------------
# S07-G02: Sums of n Independent Discrete RVs via PGF Convolution
# ---------------------------------------------------------------------------

S07_G02_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["sum_family", "n", "a"],
    "properties": {
        "sum_family": {
            "type": "string",
            "enum": ["binom_sum", "nb_sum", "pois_sum"],
            "description": "Component distribution family for X_1, ..., X_n (symbol: sum_family).",
        },
        "n": {
            "type": "integer",
            "minimum": 2,
            "maximum": 50,
            "description": "Number of independent summands (symbol: n). MC-safe: 2..12.",
        },
        "p": {
            "type": ["number", "null"],
            "exclusiveMinimum": 0.0,
            "exclusiveMaximum": 1.0,
            "description": "Common success probability for binom_sum and nb_sum (symbol: p). MC-safe: 0.2..0.8.",
        },
        "m": {
            "type": ["array", "null"],
            "items": {"type": "integer", "minimum": 1},
            "description": "Trial counts (m_1, ..., m_n) for binom_sum (symbol: m).",
        },
        "r": {
            "type": ["array", "null"],
            "items": {"type": "number", "exclusiveMinimum": 0.0},
            "description": "Target success counts (r_1, ..., r_n) for nb_sum (symbol: r).",
        },
        "lam": {
            "type": ["array", "null"],
            "items": {"type": "number", "exclusiveMinimum": 0.0},
            "description": "Poisson rates (lambda_1, ..., lambda_n) for pois_sum (symbol: lambda).",
        },
        "a": {
            "type": "integer",
            "minimum": 0,
            "description": "Lower integer threshold for S_n (symbol: a).",
        },
        "b": {
            "type": ["integer", "null"],
            "minimum": 0,
            "description": "Upper integer threshold for S_n (null means +inf) (symbol: b).",
        },
    },
}


def validate_s07_g02(params: dict[str, Any]) -> None:
    fam = params["sum_family"]
    n = params["n"]
    a = params["a"]
    b = params.get("b")
    if b is not None and b < a:
        raise ValueError(f"b ({b}) must be >= a ({a})")

    if fam == "binom_sum":
        p = params.get("p")
        m = params.get("m")
        if p is None or m is None:
            raise ValueError("sum_family='binom_sum' requires 'p' and 'm'")
        if len(m) != n:
            raise ValueError(f"len(m)={len(m)} must equal n={n}")
        if a > sum(m):
            raise ValueError(f"a ({a}) cannot exceed sum(m)={sum(m)}")
    elif fam == "nb_sum":
        p = params.get("p")
        r = params.get("r")
        if p is None or r is None:
            raise ValueError("sum_family='nb_sum' requires 'p' and 'r'")
        if len(r) != n:
            raise ValueError(f"len(r)={len(r)} must equal n={n}")
    elif fam == "pois_sum":
        lam = params.get("lam")
        if lam is None:
            raise ValueError("sum_family='pois_sum' requires 'lam'")
        if len(lam) != n:
            raise ValueError(f"len(lam)={len(lam)} must equal n={n}")


def batch_s07_g02(
    params: dict[str, Any], batch_size: int, rng: np.random.Generator
) -> tuple[int, int]:
    fam = params["sum_family"]
    s_n = np.zeros(batch_size, dtype=np.int64)
    if fam == "binom_sum":
        p = params["p"]
        for m_i in params["m"]:
            s_n += rng.binomial(m_i, p, size=batch_size)
    elif fam == "nb_sum":
        p = params["p"]
        for r_i in params["r"]:
            s_n += rng.negative_binomial(r_i, p, size=batch_size)
    else:  # pois_sum
        for lam_i in params["lam"]:
            s_n += rng.poisson(lam_i, size=batch_size)

    a = params["a"]
    b = params.get("b")
    if b is None:
        mask = s_n >= a
    else:
        mask = (s_n >= a) & (s_n <= b)
    return int(mask.sum()), batch_size


S07_G02_SPEC = SimulatorSpec(
    gen_id="S07-G02",
    section=7,
    title="Sums of n Independent Discrete RVs via PGF Convolution",
    verification_mode="Exact",
    param_schema=S07_G02_SCHEMA,
    validate_fn=validate_s07_g02,
    batch_fn=batch_s07_g02,
    method_flags=[],
    anchor_tests=[
        AnchorCase(
            name="q190_nb_sum",
            params={
                "sum_family": "nb_sum",
                "n": 3,
                "p": 0.4,
                "r": [1, 2, 2],
                "a": 0,
                "b": 3,
            },
            expected=0.1736704,  # P(NB(5, 0.4) <= 3) = 108544 / 625000
        ),
        AnchorCase(
            name="binom_sum_upper_tail",
            params={
                "sum_family": "binom_sum",
                "n": 2,
                "p": 0.3,
                "m": [2, 3],
                "a": 2,
                "b": None,
            },
            expected=0.47178,  # P(Binom(5, 0.3) >= 2)
        ),
        AnchorCase(
            name="pois_sum_window",
            params={
                "sum_family": "pois_sum",
                "n": 2,
                "lam": [1.5, 2.5],
                "a": 2,
                "b": 5,
            },
            expected=0.6935521925867343,  # P(2 <= Pois(4) <= 5)
        ),
    ],
    invalid_param_cases=[
        {
            "sum_family": "nb_sum",
            "n": 3,
            "p": 0.4,
            "r": [1, 2],
            "a": 0,
            "b": 3,
        },
        {
            "sum_family": "binom_sum",
            "n": 2,
            "p": 0.3,
            "m": [2, 3],
            "a": 6,
            "b": 7,
        },
    ],
)


# ---------------------------------------------------------------------------
# S07-G03: Compound / Random Discrete Sums via Nested PGF
# ---------------------------------------------------------------------------

S07_G03_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["outer_family", "inner_family", "a"],
    "properties": {
        "outer_family": {
            "type": "string",
            "enum": ["binom", "pois", "geom", "nb"],
            "description": "Distribution family of random count N (symbol: outer_family).",
        },
        "inner_family": {
            "type": "string",
            "enum": ["binom", "pois", "geom", "bern"],
            "description": "Distribution family of i.i.d. summands X_i (symbol: inner_family).",
        },
        "n": {
            "type": ["integer", "null"],
            "minimum": 1,
            "maximum": 50,
            "description": "Binomial trial count for outer_family='binom' (symbol: n). MC-safe: 1..8.",
        },
        "p": {
            "type": ["number", "null"],
            "exclusiveMinimum": 0.0,
            "exclusiveMaximum": 1.0,
            "description": "Success probability for outer_family in {binom, geom, nb} (symbol: p). MC-safe: 0.25..0.75.",
        },
        "r": {
            "type": ["integer", "null"],
            "minimum": 1,
            "maximum": 20,
            "description": "Target success count for outer_family='nb' (symbol: r). MC-safe: 1..4.",
        },
        "lam_n": {
            "type": ["number", "null"],
            "exclusiveMinimum": 0.0,
            "maximum": 30.0,
            "description": "Poisson mean for outer_family='pois' (symbol: lambda_N). MC-safe: 0.5..5.",
        },
        "m": {
            "type": ["integer", "null"],
            "minimum": 1,
            "maximum": 50,
            "description": "Binomial trial count for inner_family='binom' (symbol: m). MC-safe: 1..6.",
        },
        "q": {
            "type": ["number", "null"],
            "exclusiveMinimum": 0.0,
            "exclusiveMaximum": 1.0,
            "description": "Success probability for inner_family in {binom, geom, bern} (symbol: q). MC-safe: 0.2..0.8.",
        },
        "lam_x": {
            "type": ["number", "null"],
            "exclusiveMinimum": 0.0,
            "maximum": 30.0,
            "description": "Poisson mean for inner_family='pois' (symbol: lambda_X). MC-safe: 0.3..4.",
        },
        "a": {
            "type": "integer",
            "minimum": 0,
            "description": "Lower integer threshold for S_N (symbol: a).",
        },
        "b": {
            "type": ["integer", "null"],
            "minimum": 0,
            "description": "Upper integer threshold for S_N (null means +inf) (symbol: b).",
        },
    },
}


def validate_s07_g03(params: dict[str, Any]) -> None:
    outer = params["outer_family"]
    inner = params["inner_family"]
    if outer == "binom":
        if params.get("n") is None or params.get("p") is None:
            raise ValueError("outer_family='binom' requires 'n' and 'p'")
    elif outer == "pois":
        if params.get("lam_n") is None:
            raise ValueError("outer_family='pois' requires 'lam_n'")
    elif outer == "geom":
        if params.get("p") is None:
            raise ValueError("outer_family='geom' requires 'p'")
    elif outer == "nb":
        if params.get("r") is None or params.get("p") is None:
            raise ValueError("outer_family='nb' requires 'r' and 'p'")

    if inner == "binom":
        if params.get("m") is None or params.get("q") is None:
            raise ValueError("inner_family='binom' requires 'm' and 'q'")
    elif inner == "pois":
        if params.get("lam_x") is None:
            raise ValueError("inner_family='pois' requires 'lam_x'")
    elif inner in ("geom", "bern"):
        if params.get("q") is None:
            raise ValueError(f"inner_family={inner!r} requires 'q'")

    a = params["a"]
    b = params.get("b")
    if b is not None and b < a:
        raise ValueError(f"b ({b}) must be >= a ({a})")
    if outer == "binom" and inner in ("binom", "bern"):
        max_sum = params["n"] * (params["m"] if inner == "binom" else 1)
        if a > max_sum:
            raise ValueError(f"a ({a}) cannot exceed maximum possible sum {max_sum}")


def batch_s07_g03(
    params: dict[str, Any], batch_size: int, rng: np.random.Generator
) -> tuple[int, int]:
    outer = params["outer_family"]
    if outer == "binom":
        n_arr = rng.binomial(params["n"], params["p"], size=batch_size)
    elif outer == "pois":
        n_arr = rng.poisson(params["lam_n"], size=batch_size)
    elif outer == "geom":
        n_arr = rng.geometric(params["p"], size=batch_size) - 1
    else:  # nb
        n_arr = rng.negative_binomial(params["r"], params["p"], size=batch_size)

    inner = params["inner_family"]
    s_n = np.zeros(batch_size, dtype=np.int64)
    n_max = int(n_arr.max()) if batch_size > 0 else 0
    for idx in range(n_max):
        active = n_arr > idx
        cnt = int(active.sum())
        if cnt == 0:
            break
        if inner == "binom":
            x_i = rng.binomial(params["m"], params["q"], size=cnt)
        elif inner == "bern":
            x_i = (rng.random(cnt) < params["q"]).astype(np.int64)
        elif inner == "pois":
            x_i = rng.poisson(params["lam_x"], size=cnt)
        else:  # geom: failures before 1st success
            x_i = rng.geometric(params["q"], size=cnt) - 1
        s_n[active] += x_i

    a = params["a"]
    b = params.get("b")
    if b is None:
        mask = s_n >= a
    else:
        mask = (s_n >= a) & (s_n <= b)
    return int(mask.sum()), batch_size


S07_G03_SPEC = SimulatorSpec(
    gen_id="S07-G03",
    section=7,
    title="Compound / Random Discrete Sums via Nested PGF",
    verification_mode="Exact",
    param_schema=S07_G03_SCHEMA,
    validate_fn=validate_s07_g03,
    batch_fn=batch_s07_g03,
    method_flags=[],
    anchor_tests=[
        AnchorCase(
            name="q192_binom_binom_le1",
            params={
                "outer_family": "binom",
                "inner_family": "binom",
                "n": 3,
                "p": 0.5,
                "m": 2,
                "q": 0.4,
                "a": 0,
                "b": 1,
            },
            expected=0.64736,  # 0.68^3 + 3 * 0.68^2 * 0.24
        ),
        AnchorCase(
            name="q192_binom_binom_ge2",
            params={
                "outer_family": "binom",
                "inner_family": "binom",
                "n": 3,
                "p": 0.5,
                "m": 2,
                "q": 0.4,
                "a": 2,
                "b": None,
            },
            expected=0.35264,  # 1 - 0.64736
        ),
        AnchorCase(
            name="pois_bern_compound",
            params={
                "outer_family": "pois",
                "inner_family": "bern",
                "lam_n": 2.0,
                "q": 0.5,
                "a": 1,
                "b": 2,
            },
            expected=0.5518191617571634,  # P(1 <= Pois(1.0) <= 2)
        ),
        AnchorCase(
            name="geom_pois_zero",
            params={
                "outer_family": "geom",
                "inner_family": "pois",
                "p": 0.5,
                "lam_x": 1.0,
                "a": 0,
                "b": 0,
            },
            expected=0.6126998367802821,  # 0.5 / (1 - 0.5 * exp(-1))
        ),
        AnchorCase(
            name="nb_geom_zero",
            params={
                "outer_family": "nb",
                "inner_family": "geom",
                "r": 2,
                "p": 0.6,
                "q": 0.5,
                "a": 0,
                "b": 0,
            },
            expected=0.5625,  # (0.6 / (1 - 0.4 * 0.5))^2 = (0.75)^2
        ),
    ],
    invalid_param_cases=[
        {
            "outer_family": "binom",
            "inner_family": "bern",
            "n": 3,
            "p": 0.5,
            "q": 0.5,
            "a": 4,
            "b": 5,
        },
        {
            "outer_family": "nb",
            "inner_family": "pois",
            "p": 0.5,
            "lam_x": 1.0,
            "a": 0,
            "b": 2,
        },
    ],
)


# ---------------------------------------------------------------------------
# S07-G04: MGF/CGF-Identified Distributions, Linear Transforms & Gamma Convolutions
# ---------------------------------------------------------------------------

S07_G04_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["dist_family", "n", "theta", "a", "b", "query_mode"],
    "properties": {
        "dist_family": {
            "type": "string",
            "enum": [
                "gamma_exp",
                "uniform",
                "power_beta",
                "binom",
                "geom",
                "pois",
                "sym_three_point",
            ],
            "description": "Base distribution family identified by MGF/CGF (symbol: dist_family).",
        },
        "n": {
            "type": "integer",
            "minimum": 1,
            "maximum": 20,
            "description": "Number of independent summands (n >= 1 for gamma_exp, n = 1 otherwise) (symbol: n).",
        },
        "theta": {
            "type": "array",
            "items": {"type": "number"},
            "minItems": 1,
            "description": (
                "Family parameter vector (symbol: theta): "
                "gamma_exp=[r_1,...,r_n, alpha] (shape r_i>0, rate alpha>0); "
                "uniform=[c, d] (c<d); power_beta=[beta] (beta>-1); "
                "binom=[m, p]; geom=[p]; pois=[lambda]; sym_three_point=[p_1] (0<p_1<0.5)."
            ),
        },
        "a": {
            "type": "number",
            "exclusiveMinimum": 0.0,
            "description": "Positive linear scale in Y = a * sum(X_i) + b (symbol: a).",
        },
        "b": {
            "type": "number",
            "description": "Additive shift in Y = a * sum(X_i) + b (symbol: b).",
        },
        "query_mode": {
            "type": "string",
            "enum": ["interval", "skew_threshold"],
            "description": "Query mode: interval [u, v] on Y or Y > mu_Y + kappa * sigma_Y (symbol: query_mode).",
        },
        "u": {
            "type": ["number", "null"],
            "description": "Lower bound on Y for query_mode='interval' (null means -inf) (symbol: u).",
        },
        "v": {
            "type": ["number", "null"],
            "description": "Upper bound on Y for query_mode='interval' (null means +inf) (symbol: v).",
        },
        "kappa": {
            "type": ["number", "null"],
            "description": "Standard-deviation multiplier for query_mode='skew_threshold' (symbol: kappa).",
        },
    },
}


def validate_s07_g04(params: dict[str, Any]) -> None:
    fam = params["dist_family"]
    n = params["n"]
    theta = params["theta"]
    if fam != "gamma_exp" and n != 1:
        raise ValueError(f"n must be 1 for dist_family={fam!r} (got {n})")

    if fam == "gamma_exp":
        if len(theta) != n + 1:
            raise ValueError(f"gamma_exp requires theta of length n+1={n + 1}, got {len(theta)}")
        if any(r_i <= 0.0 for r_i in theta[:-1]) or theta[-1] <= 0.0:
            raise ValueError("gamma_exp requires all r_i > 0 and alpha > 0")
    elif fam == "uniform":
        if len(theta) != 2 or theta[0] >= theta[1]:
            raise ValueError("uniform requires theta=[c, d] with c < d")
    elif fam == "power_beta":
        if len(theta) != 1 or theta[0] <= -1.0:
            raise ValueError("power_beta requires theta=[beta] with beta > -1")
    elif fam == "binom":
        if len(theta) != 2:
            raise ValueError("binom requires theta=[m, p]")
        m_val, p_val = theta[0], theta[1]
        if m_val < 1 or abs(m_val - round(m_val)) > 1e-9 or not (0.0 < p_val < 1.0):
            raise ValueError("binom requires integer m >= 1 and 0 < p < 1")
    elif fam == "geom":
        if len(theta) != 1 or not (0.0 < theta[0] < 1.0):
            raise ValueError("geom requires theta=[p] with 0 < p < 1")
    elif fam == "pois":
        if len(theta) != 1 or theta[0] <= 0.0:
            raise ValueError("pois requires theta=[lam] with lam > 0")
    elif fam == "sym_three_point":
        if len(theta) != 1 or not (0.0 < theta[0] < 0.5):
            raise ValueError("sym_three_point requires theta=[p_1] with 0 < p_1 < 0.5")

    qmode = params["query_mode"]
    if qmode == "interval":
        u = params.get("u")
        v = params.get("v")
        if u is None and v is None:
            raise ValueError("query_mode='interval' requires at least one of 'u' or 'v'")
        if u is not None and v is not None and u >= v:
            raise ValueError(f"u ({u}) must be < v ({v})")
    elif qmode == "skew_threshold":
        if params.get("kappa") is None:
            raise ValueError("query_mode='skew_threshold' requires 'kappa'")


def batch_s07_g04(
    params: dict[str, Any], batch_size: int, rng: np.random.Generator
) -> tuple[int, int]:
    fam = params["dist_family"]
    theta = params["theta"]
    if fam == "gamma_exp":
        alpha = float(theta[-1])
        s = np.zeros(batch_size, dtype=np.float64)
        for r_i in theta[:-1]:
            s += rng.gamma(float(r_i), 1.0 / alpha, size=batch_size)
        mu_s = sum(theta[:-1]) / alpha
        var_s = sum(theta[:-1]) / (alpha * alpha)
    elif fam == "uniform":
        c, d = float(theta[0]), float(theta[1])
        s = rng.uniform(c, d, size=batch_size)
        mu_s = 0.5 * (c + d)
        var_s = ((d - c) ** 2) / 12.0
    elif fam == "power_beta":
        beta = float(theta[0])
        u_draw = rng.random(batch_size)
        s = u_draw ** (1.0 / (beta + 1.0))
        mu_s = (beta + 1.0) / (beta + 2.0)
        var_s = (beta + 1.0) / (((beta + 2.0) ** 2) * (beta + 3.0))
    elif fam == "binom":
        m_int, p = int(round(theta[0])), float(theta[1])
        s = rng.binomial(m_int, p, size=batch_size).astype(np.float64)
        mu_s = m_int * p
        var_s = m_int * p * (1.0 - p)
    elif fam == "geom":
        p = float(theta[0])
        s = (rng.geometric(p, size=batch_size) - 1).astype(np.float64)
        mu_s = (1.0 - p) / p
        var_s = (1.0 - p) / (p * p)
    elif fam == "pois":
        lam = float(theta[0])
        s = rng.poisson(lam, size=batch_size).astype(np.float64)
        mu_s = lam
        var_s = lam
    else:  # sym_three_point
        p1 = float(theta[0])
        u_draw = rng.random(batch_size)
        s = np.where(u_draw < p1, -1.0, np.where(u_draw >= 1.0 - p1, 1.0, 0.0))
        mu_s = 0.0
        var_s = 2.0 * p1

    a = float(params["a"])
    b = float(params["b"])
    y = a * s + b

    if params["query_mode"] == "interval":
        u = params.get("u")
        v = params.get("v")
        mask = np.ones(batch_size, dtype=bool)
        if u is not None:
            mask &= y >= u
        if v is not None:
            mask &= y <= v
        return int(mask.sum()), batch_size

    mu_y = a * mu_s + b
    sigma_y = a * math.sqrt(var_s)
    thresh = mu_y + float(params["kappa"]) * sigma_y
    return int((y > thresh).sum()), batch_size


S07_G04_SPEC = SimulatorSpec(
    gen_id="S07-G04",
    section=7,
    title="MGF/CGF-Identified Distributions, Linear Transforms & Gamma Convolutions",
    verification_mode="Exact",
    param_schema=S07_G04_SCHEMA,
    validate_fn=validate_s07_g04,
    batch_fn=batch_s07_g04,
    method_flags=[],
    anchor_tests=[
        AnchorCase(
            name="q196_q200_gamma_skew_threshold",
            params={
                "dist_family": "gamma_exp",
                "n": 1,
                "theta": [1.0, 1.0],
                "a": 2.0,
                "b": 1.0,
                "query_mode": "skew_threshold",
                "kappa": 2.0,
            },
            expected=0.049787068367863944,  # exp(-3)
        ),
        AnchorCase(
            name="gamma_exp_convolution_interval",
            params={
                "dist_family": "gamma_exp",
                "n": 2,
                "theta": [1.0, 2.0, 0.5],
                "a": 2.0,
                "b": 1.0,
                "query_mode": "interval",
                "u": 5.0,
                "v": 15.0,
            },
            expected=0.5988514040664716,  # P(2 <= Gamma(3, 0.5) <= 7)
        ),
        AnchorCase(
            name="uniform_interval",
            params={
                "dist_family": "uniform",
                "n": 1,
                "theta": [1.0, 5.0],
                "a": 0.5,
                "b": 2.0,
                "query_mode": "interval",
                "u": 3.0,
                "v": 4.0,
            },
            expected=0.5,
        ),
        AnchorCase(
            name="power_beta_upper_tail",
            params={
                "dist_family": "power_beta",
                "n": 1,
                "theta": [1.0],
                "a": 1.0,
                "b": 0.0,
                "query_mode": "interval",
                "u": 0.5,
                "v": None,
            },
            expected=0.75,  # 1 - 0.5^2
        ),
        AnchorCase(
            name="binom_interval",
            params={
                "dist_family": "binom",
                "n": 1,
                "theta": [5.0, 0.4],
                "a": 1.0,
                "b": 0.0,
                "query_mode": "interval",
                "u": 2.0,
                "v": 4.0,
            },
            expected=0.6528,
        ),
        AnchorCase(
            name="geom_interval",
            params={
                "dist_family": "geom",
                "n": 1,
                "theta": [0.4],
                "a": 1.0,
                "b": 0.0,
                "query_mode": "interval",
                "u": 0.0,
                "v": 2.0,
            },
            expected=0.784,  # 1 - 0.6^3
        ),
        AnchorCase(
            name="pois_interval",
            params={
                "dist_family": "pois",
                "n": 1,
                "theta": [2.0],
                "a": 1.0,
                "b": 0.0,
                "query_mode": "interval",
                "u": 1.0,
                "v": 3.0,
            },
            expected=0.7217881772619343,
        ),
        AnchorCase(
            name="sym_three_point_interval",
            params={
                "dist_family": "sym_three_point",
                "n": 1,
                "theta": [0.25],
                "a": 2.0,
                "b": 1.0,
                "query_mode": "interval",
                "u": 0.0,
                "v": 3.0,
            },
            expected=0.75,  # X in {0, 1} -> 0.5 + 0.25
        ),
    ],
    invalid_param_cases=[
        {
            "dist_family": "uniform",
            "n": 2,
            "theta": [0.0, 1.0],
            "a": 1.0,
            "b": 0.0,
            "query_mode": "interval",
            "u": 0.2,
            "v": 0.8,
        },
        {
            "dist_family": "sym_three_point",
            "n": 1,
            "theta": [0.6],
            "a": 1.0,
            "b": 0.0,
            "query_mode": "interval",
            "u": -1.0,
            "v": 0.0,
        },
    ],
)


# ---------------------------------------------------------------------------
# S07-G05: Conditional Distribution of Independent Poissons Given Total Sum
# ---------------------------------------------------------------------------

S07_G05_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["k", "lam", "j_indices", "t", "a"],
    "properties": {
        "k": {
            "type": "integer",
            "minimum": 2,
            "maximum": 15,
            "description": "Number of independent Poisson RVs (symbol: k). MC-safe: 2..8.",
        },
        "lam": {
            "type": "array",
            "items": {"type": "number", "exclusiveMinimum": 0.0},
            "minItems": 2,
            "description": "Poisson rates (lambda_1, ..., lambda_k) (symbol: lambda). MC-safe: sum <= 18.",
        },
        "j_indices": {
            "type": "array",
            "items": {"type": "integer", "minimum": 1},
            "minItems": 1,
            "description": "1-indexed nonempty proper subset J of {1, ..., k} (symbol: J).",
        },
        "t": {
            "type": "integer",
            "minimum": 0,
            "description": "Conditioned total sum T = t (symbol: t). MC-safe: |t - Lambda| <= 2*sqrt(Lambda).",
        },
        "a": {
            "type": "integer",
            "minimum": 0,
            "description": "Lower integer threshold for partial sum S_J (symbol: a).",
        },
        "b": {
            "type": ["integer", "null"],
            "minimum": 0,
            "description": "Upper integer threshold for partial sum S_J (null means t) (symbol: b).",
        },
    },
}


def validate_s07_g05(params: dict[str, Any]) -> None:
    k = params["k"]
    lam = params["lam"]
    j_idx = params["j_indices"]
    t = params["t"]
    a = params["a"]
    b = params.get("b")

    if len(lam) != k:
        raise ValueError(f"len(lam)={len(lam)} must equal k={k}")
    if len(j_idx) >= k or len(set(j_idx)) != len(j_idx):
        raise ValueError("j_indices must be a nonempty proper subset of {1, ..., k} with distinct entries")
    if any(idx < 1 or idx > k for idx in j_idx):
        raise ValueError(f"j_indices entries must be in 1..{k}")
    b_eff = t if b is None else b
    if a > b_eff or b_eff > t:
        raise ValueError(f"Must satisfy 0 <= a ({a}) <= b ({b_eff}) <= t ({t})")


def batch_s07_g05(
    params: dict[str, Any], batch_size: int, rng: np.random.Generator
) -> tuple[int, int]:
    k = params["k"]
    lam = params["lam"]
    j_set = set(idx - 1 for idx in params["j_indices"])

    total = np.zeros(batch_size, dtype=np.int64)
    s_j = np.zeros(batch_size, dtype=np.int64)
    for i in range(k):
        x_i = rng.poisson(lam[i], size=batch_size)
        total += x_i
        if i in j_set:
            s_j += x_i

    t = params["t"]
    mask = total == t
    valid = int(mask.sum())
    if valid == 0:
        return 0, 0

    s_j_cond = s_j[mask]
    a = params["a"]
    b_eff = t if params.get("b") is None else params["b"]
    hits = int(((s_j_cond >= a) & (s_j_cond <= b_eff)).sum())
    return hits, valid


S07_G05_SPEC = SimulatorSpec(
    gen_id="S07-G05",
    section=7,
    title="Conditional Distribution of Independent Poissons Given Total Sum",
    verification_mode="Exact",
    param_schema=S07_G05_SCHEMA,
    validate_fn=validate_s07_g05,
    batch_fn=batch_s07_g05,
    method_flags=["conditional"],
    anchor_tests=[
        AnchorCase(
            name="q203_single_coord",
            params={
                "k": 3,
                "lam": [1.0, 2.0, 1.0],
                "j_indices": [2],
                "t": 4,
                "a": 2,
                "b": 2,
            },
            expected=0.375,  # C(4, 2) * (0.5)^4 = 6/16
        ),
        AnchorCase(
            name="multi_coord_interval",
            params={
                "k": 4,
                "lam": [1.0, 2.0, 1.0, 2.0],
                "j_indices": [1, 3],
                "t": 5,
                "a": 1,
                "b": 3,
            },
            expected=0.823045267489712,  # P(1 <= Binom(5, 1/3) <= 3)
        ),
    ],
    invalid_param_cases=[
        {
            "k": 3,
            "lam": [1.0, 2.0, 1.0],
            "j_indices": [1, 2, 3],
            "t": 4,
            "a": 1,
            "b": 2,
        },
        {
            "k": 3,
            "lam": [1.0, 2.0, 1.0],
            "j_indices": [2],
            "t": 4,
            "a": 3,
            "b": 5,
        },
    ],
)


# ---------------------------------------------------------------------------
# S07-G06: Laplace-Transform Exponential Mixtures & CDF Inversion
# ---------------------------------------------------------------------------

S07_G06_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["m", "w", "alpha", "a"],
    "properties": {
        "m": {
            "type": "integer",
            "minimum": 1,
            "maximum": 20,
            "description": "Number of exponential mixture components (symbol: m). MC-safe: 1..6.",
        },
        "w": {
            "type": "array",
            "items": {"type": "number", "exclusiveMinimum": 0.0},
            "minItems": 1,
            "description": "Mixture weights (w_1, ..., w_m) summing to 1 (symbol: w).",
        },
        "alpha": {
            "type": "array",
            "items": {"type": "number", "exclusiveMinimum": 0.0},
            "minItems": 1,
            "description": "Exponential component rates (alpha_1, ..., alpha_m) (symbol: alpha). MC-safe: 0.2..5.",
        },
        "a": {
            "type": "number",
            "minimum": 0.0,
            "description": "Lower threshold >= 0 (symbol: a).",
        },
        "b": {
            "type": ["number", "null"],
            "exclusiveMinimum": 0.0,
            "description": "Upper threshold > a (null means +inf) (symbol: b).",
        },
    },
}


def validate_s07_g06(params: dict[str, Any]) -> None:
    m = params["m"]
    w = params["w"]
    alpha = params["alpha"]
    if len(w) != m or len(alpha) != m:
        raise ValueError(f"len(w) and len(alpha) must equal m={m}")
    if abs(sum(w) - 1.0) > 1e-6:
        raise ValueError(f"sum(w)={sum(w)} must equal 1.0")
    b = params.get("b")
    if b is not None and b <= params["a"]:
        raise ValueError(f"b ({b}) must be > a ({params['a']})")


def batch_s07_g06(
    params: dict[str, Any], batch_size: int, rng: np.random.Generator
) -> tuple[int, int]:
    idx = sample_categorical_batch(params["w"], batch_size, rng)
    rates = np.asarray(params["alpha"], dtype=np.float64)[idx]
    x = rng.exponential(1.0 / rates)

    a = params["a"]
    b = params.get("b")
    if b is None:
        mask = x >= a
    else:
        mask = (x >= a) & (x <= b)
    return int(mask.sum()), batch_size


S07_G06_SPEC = SimulatorSpec(
    gen_id="S07-G06",
    section=7,
    title="Laplace-Transform Exponential Mixtures & CDF Inversion",
    verification_mode="Exact",
    param_schema=S07_G06_SCHEMA,
    validate_fn=validate_s07_g06,
    batch_fn=batch_s07_g06,
    method_flags=[],
    anchor_tests=[
        AnchorCase(
            name="q201_two_component_mixture",
            params={
                "m": 2,
                "w": [0.5, 0.5],
                "alpha": [1.0, 2.0],
                "a": 0.0,
                "b": 1.0,
            },
            expected=0.7483926377959724,  # 1 - 0.5*exp(-1) - 0.5*exp(-2)
        ),
        AnchorCase(
            name="single_exp_survival",
            params={
                "m": 1,
                "w": [1.0],
                "alpha": [0.5],
                "a": 2.0,
                "b": None,
            },
            expected=0.36787944117144233,  # exp(-1)
        ),
    ],
    invalid_param_cases=[
        {
            "m": 2,
            "w": [0.4, 0.4],
            "alpha": [1.0, 2.0],
            "a": 0.0,
            "b": 1.0,
        },
        {
            "m": 2,
            "w": [0.5, 0.5],
            "alpha": [1.0, 2.0],
            "a": 2.0,
            "b": 1.0,
        },
    ],
)


# ---------------------------------------------------------------------------
# S07-G07: Exact Linear Combinations & Sample Means of Independent Normal RVs
# ---------------------------------------------------------------------------

S07_G07_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["n", "mu", "var", "alpha", "beta"],
    "properties": {
        "n": {
            "type": "integer",
            "minimum": 1,
            "maximum": 100,
            "description": "Number of independent Normal RVs (symbol: n). MC-safe: 1..30.",
        },
        "mu": {
            "type": "array",
            "items": {"type": "number"},
            "minItems": 1,
            "description": "Means (mu_1, ..., mu_n) (symbol: mu).",
        },
        "var": {
            "type": "array",
            "items": {"type": "number", "exclusiveMinimum": 0.0},
            "minItems": 1,
            "description": "Variances (sigma_1^2, ..., sigma_n^2) > 0, MAST20004 second parameter of N(mu_i, sigma_i^2) (symbol: sigma^2).",
        },
        "alpha": {
            "type": "array",
            "items": {"type": "number"},
            "minItems": 1,
            "description": "Linear coefficients (alpha_1, ..., alpha_n), not all zero (symbol: alpha).",
        },
        "beta": {
            "type": "number",
            "description": "Additive constant shift in W = beta + sum(alpha_i * X_i) (symbol: beta).",
        },
        "a": {
            "type": ["number", "null"],
            "description": "Lower threshold on W (null means -inf) (symbol: a).",
        },
        "b": {
            "type": ["number", "null"],
            "description": "Upper threshold on W (null means +inf) (symbol: b).",
        },
    },
}


def validate_s07_g07(params: dict[str, Any]) -> None:
    n = params["n"]
    mu = params["mu"]
    var = params["var"]
    alpha = params["alpha"]
    if len(mu) != n or len(var) != n or len(alpha) != n:
        raise ValueError(f"mu, var, alpha must all have length n={n}")
    if sum(a_i * a_i for a_i in alpha) <= 0.0:
        raise ValueError("alpha must have at least one non-zero coefficient")
    a = params.get("a")
    b = params.get("b")
    if a is None and b is None:
        raise ValueError("At least one of 'a' or 'b' must be specified")
    if a is not None and b is not None and a >= b:
        raise ValueError(f"a ({a}) must be < b ({b})")


def batch_s07_g07(
    params: dict[str, Any], batch_size: int, rng: np.random.Generator
) -> tuple[int, int]:
    n = params["n"]
    mu = params["mu"]
    var = params["var"]
    alpha = params["alpha"]
    w = np.full(batch_size, float(params["beta"]), dtype=np.float64)
    for i in range(n):
        if alpha[i] != 0.0:
            x_i = rng.normal(mu[i], math.sqrt(var[i]), size=batch_size)
            w += alpha[i] * x_i

    a = params.get("a")
    b = params.get("b")
    mask = np.ones(batch_size, dtype=bool)
    if a is not None:
        mask &= w >= a
    if b is not None:
        mask &= w <= b
    return int(mask.sum()), batch_size


S07_G07_SPEC = SimulatorSpec(
    gen_id="S07-G07",
    section=7,
    title="Exact Linear Combinations & Sample Means of Independent Normal RVs",
    verification_mode="Exact",
    param_schema=S07_G07_SCHEMA,
    validate_fn=validate_s07_g07,
    batch_fn=batch_s07_g07,
    method_flags=[],
    anchor_tests=[
        AnchorCase(
            name="q205c_linear_combo",
            params={
                "n": 2,
                "mu": [1.0, 4.0],
                "var": [2.0, 7.0],
                "alpha": [3.0, 4.0],
                "beta": 0.0,
                "a": 20.0,
                "b": None,
            },
            expected=0.4650552540618027,  # 1 - Phi(1 / sqrt(130))
        ),
        AnchorCase(
            name="q206_sample_mean",
            params={
                "n": 10,
                "mu": [110.0] * 10,
                "var": [16.0] * 10,
                "alpha": [0.1] * 10,
                "beta": 0.0,
                "a": 112.0,
                "b": None,
            },
            expected=0.056923149003329065,  # 1 - Phi(2 / sqrt(1.6))
        ),
        AnchorCase(
            name="two_sided_standard",
            params={
                "n": 1,
                "mu": [0.0],
                "var": [1.0],
                "alpha": [1.0],
                "beta": 0.0,
                "a": -1.0,
                "b": 1.0,
            },
            expected=0.6826894921370859,  # Phi(1) - Phi(-1)
        ),
    ],
    invalid_param_cases=[
        {
            "n": 2,
            "mu": [1.0, 2.0],
            "var": [1.0, 1.0],
            "alpha": [0.0, 0.0],
            "beta": 0.0,
            "a": 0.0,
            "b": None,
        },
        {
            "n": 2,
            "mu": [1.0],
            "var": [1.0, 1.0],
            "alpha": [1.0, 1.0],
            "beta": 0.0,
            "a": 0.0,
            "b": 1.0,
        },
    ],
)


# ---------------------------------------------------------------------------
# S07-G08: Central Limit Theorem for Sums & Sample Means of n I.I.D. RVs
# ---------------------------------------------------------------------------

S07_G08_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["rv_family", "n", "stat_type"],
    "properties": {
        "rv_family": {
            "type": "string",
            "enum": ["bern", "exp", "unif", "discrete_pmf", "moment_matched"],
            "description": "Underlying i.i.d. distribution family (symbol: rv_family).",
        },
        "n": {
            "type": "integer",
            "minimum": 30,
            "maximum": 10000,
            "description": "Sample size n >= 30 (symbol: n). MC-safe: 30..2000.",
        },
        "p": {
            "type": ["number", "null"],
            "exclusiveMinimum": 0.0,
            "exclusiveMaximum": 1.0,
            "description": "Success probability for rv_family='bern' (symbol: p).",
        },
        "alpha": {
            "type": ["number", "null"],
            "exclusiveMinimum": 0.0,
            "description": "Exponential rate > 0 for rv_family='exp' (symbol: alpha).",
        },
        "c": {
            "type": ["number", "null"],
            "description": "Lower endpoint of Uniform(c, d) for rv_family='unif' (symbol: c).",
        },
        "d": {
            "type": ["number", "null"],
            "description": "Upper endpoint of Uniform(c, d) for rv_family='unif' (symbol: d).",
        },
        "v_supp": {
            "type": ["array", "null"],
            "items": {"type": "number"},
            "minItems": 2,
            "description": "Support values (v_1, ..., v_m) for rv_family='discrete_pmf' (symbol: v_supp).",
        },
        "p_supp": {
            "type": ["array", "null"],
            "items": {"type": "number", "exclusiveMinimum": 0.0},
            "minItems": 2,
            "description": "Probabilities (p_1, ..., p_m) summing to 1 for rv_family='discrete_pmf' (symbol: p_supp).",
        },
        "mu": {
            "type": ["number", "null"],
            "description": "Single-trial mean for rv_family='moment_matched' (symbol: mu).",
        },
        "sigma": {
            "type": ["number", "null"],
            "exclusiveMinimum": 0.0,
            "description": "Single-trial standard deviation > 0 for rv_family='moment_matched' (symbol: sigma).",
        },
        "stat_type": {
            "type": "string",
            "enum": ["sum", "mean"],
            "description": "Target statistic: total sum S_n ('sum') or sample mean X_bar ('mean') (symbol: stat_type).",
        },
        "a": {
            "type": ["number", "null"],
            "description": "Lower bound on T_n (null means -inf) (symbol: a).",
        },
        "b": {
            "type": ["number", "null"],
            "description": "Upper bound on T_n (null means +inf) (symbol: b).",
        },
    },
}


def validate_s07_g08(params: dict[str, Any]) -> None:
    fam = params["rv_family"]
    if fam == "bern":
        if params.get("p") is None:
            raise ValueError("rv_family='bern' requires 'p'")
    elif fam == "exp":
        if params.get("alpha") is None:
            raise ValueError("rv_family='exp' requires 'alpha'")
    elif fam == "unif":
        c, d = params.get("c"), params.get("d")
        if c is None or d is None or c >= d:
            raise ValueError("rv_family='unif' requires 'c' and 'd' with c < d")
    elif fam == "discrete_pmf":
        v_supp = params.get("v_supp")
        p_supp = params.get("p_supp")
        if v_supp is None or p_supp is None or len(v_supp) != len(p_supp):
            raise ValueError("rv_family='discrete_pmf' requires 'v_supp' and 'p_supp' of equal length")
        if len(set(v_supp)) != len(v_supp):
            raise ValueError("v_supp values must be distinct")
        if abs(sum(p_supp) - 1.0) > 1e-6:
            raise ValueError(f"sum(p_supp)={sum(p_supp)} must equal 1.0")
    elif fam == "moment_matched":
        if params.get("mu") is None or params.get("sigma") is None:
            raise ValueError("rv_family='moment_matched' requires 'mu' and 'sigma'")

    a = params.get("a")
    b = params.get("b")
    if a is None and b is None:
        raise ValueError("At least one of 'a' or 'b' must be specified")
    if a is not None and b is not None and a >= b:
        raise ValueError(f"a ({a}) must be < b ({b})")


def batch_s07_g08(
    params: dict[str, Any], batch_size: int, rng: np.random.Generator
) -> tuple[int, int]:
    fam = params["rv_family"]
    n = params["n"]
    stat_type = params["stat_type"]
    a = params.get("a")
    b = params.get("b")

    chunk_size = max(1, min(batch_size, 2_000_000 // n))
    hits = 0
    done = 0

    if fam == "discrete_pmf":
        v_arr = np.asarray(params["v_supp"], dtype=np.float64)
        p_supp = params["p_supp"]
    elif fam == "moment_matched":
        mu = float(params["mu"])
        half_w = math.sqrt(3.0) * float(params["sigma"])

    while done < batch_size:
        cur = min(chunk_size, batch_size - done)
        if fam == "bern":
            x = (rng.random((cur, n)) < params["p"]).astype(np.float64)
        elif fam == "exp":
            x = rng.exponential(1.0 / params["alpha"], size=(cur, n))
        elif fam == "unif":
            x = rng.uniform(params["c"], params["d"], size=(cur, n))
        elif fam == "discrete_pmf":
            idx = sample_categorical_batch(p_supp, cur * n, rng).reshape(cur, n)
            x = v_arr[idx]
        else:  # moment_matched: U(mu - sqrt(3)*sigma, mu + sqrt(3)*sigma)
            x = mu + half_w * (2.0 * rng.random((cur, n)) - 1.0)

        t_n = x.sum(axis=1) if stat_type == "sum" else x.mean(axis=1)
        mask = np.ones(cur, dtype=bool)
        if a is not None:
            mask &= t_n >= a
        if b is not None:
            mask &= t_n <= b
        hits += int(mask.sum())
        done += cur

    return hits, batch_size


S07_G08_SPEC = SimulatorSpec(
    gen_id="S07-G08",
    section=7,
    title="Central Limit Theorem for Sums & Sample Means of n I.I.D. RVs",
    verification_mode="Approximate (CLT)",
    param_schema=S07_G08_SCHEMA,
    validate_fn=validate_s07_g08,
    batch_fn=batch_s07_g08,
    method_flags=["approx_clt"],
    anchor_tests=[
        AnchorCase(
            name="q209_discrete_pmf_sum",
            params={
                "rv_family": "discrete_pmf",
                "n": 300,
                "v_supp": [0.0, 1.0, 2.0],
                "p_supp": [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
                "stat_type": "sum",
                "a": 320.0,
                "b": None,
            },
            expected=0.0786496035251425,  # 1 - Phi(sqrt(2))
            expected_true=0.08397370442480803,
            approx_tol=0.01,
        ),
        AnchorCase(
            name="q207_moment_matched_mean",
            params={
                "rv_family": "moment_matched",
                "n": 35,
                "mu": 500.0,
                "sigma": 100.0,
                "stat_type": "mean",
                "a": 460.0,
                "b": 540.0,
            },
            expected=0.9820395224739213,  # 2*Phi(40/(100/sqrt(35))) - 1
            approx_tol=0.01,
        ),
        AnchorCase(
            name="q208_unif_sum",
            params={
                "rv_family": "unif",
                "n": 300,
                "c": -0.5,
                "d": 0.5,
                "stat_type": "sum",
                "a": -10.0,
                "b": 10.0,
            },
            expected=0.9544997361036416,  # 2*Phi(2) - 1
            approx_tol=0.01,
        ),
        AnchorCase(
            name="bern_sum_clt",
            params={
                "rv_family": "bern",
                "n": 400,
                "p": 0.5,
                "stat_type": "sum",
                "a": 190.0,
                "b": None,
            },
            expected=0.8413447460685429,  # 1 - Phi(-1)
            expected_true=0.8531459409191088,  # 1 - binom.cdf(189, 400, 0.5)
            approx_tol=0.015,
        ),
        AnchorCase(
            name="exp_mean_clt",
            params={
                "rv_family": "exp",
                "n": 50,
                "alpha": 1.0,
                "stat_type": "mean",
                "a": 0.8,
                "b": 1.2,
            },
            expected=0.842700792949715,  # 2*Phi(0.2*sqrt(50)) - 1
            expected_true=0.8452582522469133,
            approx_tol=0.01,
        ),
    ],
    invalid_param_cases=[
        {
            "rv_family": "bern",
            "n": 20,
            "p": 0.5,
            "stat_type": "sum",
            "a": 10.0,
            "b": None,
        },
        {
            "rv_family": "discrete_pmf",
            "n": 50,
            "v_supp": [0.0, 1.0],
            "p_supp": [0.3, 0.3],
            "stat_type": "mean",
            "a": 0.2,
            "b": 0.8,
        },
    ],
)


# ---------------------------------------------------------------------------
# S07-G09: Central Limit Theorem for Renewal / Geometric-Sum Thresholds
# ---------------------------------------------------------------------------

S07_G09_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["p_a", "m", "k_1"],
    "properties": {
        "p_a": {
            "type": "number",
            "exclusiveMinimum": 0.0,
            "exclusiveMaximum": 1.0,
            "description": "Probability of an A-outcome per trial (symbol: p_A). MC-safe: 0.2..0.8.",
        },
        "m": {
            "type": "integer",
            "minimum": 30,
            "maximum": 2000,
            "description": "Number of stopping B-outcomes (symbol: m). MC-safe: 30..500.",
        },
        "k_1": {
            "type": "integer",
            "minimum": 0,
            "description": "Lower integer threshold on A-outcomes before m B-outcomes (symbol: k_1).",
        },
        "k_2": {
            "type": ["integer", "null"],
            "minimum": 0,
            "description": "Upper integer threshold on A-outcomes (null means +inf) (symbol: k_2).",
        },
    },
}


def validate_s07_g09(params: dict[str, Any]) -> None:
    k_1 = params["k_1"]
    k_2 = params.get("k_2")
    if k_2 is not None and k_2 < k_1:
        raise ValueError(f"k_2 ({k_2}) must be >= k_1 ({k_1})")


def batch_s07_g09(
    params: dict[str, Any], batch_size: int, rng: np.random.Generator
) -> tuple[int, int]:
    p_b = 1.0 - float(params["p_a"])
    m = params["m"]
    k_1 = params["k_1"]
    k_2 = params.get("k_2")

    chunk_size = max(1, min(batch_size, 2_000_000 // m))
    hits = 0
    done = 0
    while done < batch_size:
        cur = min(chunk_size, batch_size - done)
        # Sum m i.i.d. G(p_b) = (failures before 1st B-outcome)
        x_mat = rng.geometric(p_b, size=(cur, m)) - 1
        s_m = x_mat.sum(axis=1)
        if k_2 is None:
            mask = s_m >= k_1
        else:
            mask = (s_m >= k_1) & (s_m <= k_2)
        hits += int(mask.sum())
        done += cur

    return hits, batch_size


S07_G09_SPEC = SimulatorSpec(
    gen_id="S07-G09",
    section=7,
    title="Central Limit Theorem for Renewal / Geometric-Sum Thresholds",
    verification_mode="Approximate (CLT)",
    param_schema=S07_G09_SCHEMA,
    validate_fn=validate_s07_g09,
    batch_fn=batch_s07_g09,
    method_flags=["approx_clt"],
    anchor_tests=[
        AnchorCase(
            name="q210_fair_coin_renewal",
            params={
                "p_a": 0.5,
                "m": 50,
                "k_1": 25,
                "k_2": None,
            },
            expected=0.9937903346742238,  # Phi(2.5)
            expected_true=0.9983138833329259,
            approx_tol=0.01,
        ),
        AnchorCase(
            name="biased_bounded_window",
            params={
                "p_a": 0.4,
                "m": 40,
                "k_1": 20,
                "k_2": 35,
            },
            expected=0.7356949724016877,  # Phi((35 - 80/3)/(20/3)) - Phi((20 - 80/3)/(20/3))
            expected_true=0.7643548721496347,
            approx_tol=0.035,
        ),
    ],
    invalid_param_cases=[
        {"p_a": 0.5, "m": 20, "k_1": 10, "k_2": None},
        {"p_a": 0.5, "m": 50, "k_1": 30, "k_2": 20},
    ],
)


SPECS: list[SimulatorSpec] = [
    S07_G01_SPEC,
    S07_G02_SPEC,
    S07_G03_SPEC,
    S07_G04_SPEC,
    S07_G05_SPEC,
    S07_G06_SPEC,
    S07_G07_SPEC,
    S07_G08_SPEC,
    S07_G09_SPEC,
]
