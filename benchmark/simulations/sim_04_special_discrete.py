"""Monte Carlo simulators for Section 04: Special Distributions (Discrete Case).

Implements primitive non-circular DGP batch simulators for S04-G01..S04-G09
following MAST20004 conventions:
  - G(p): failures before 1st success {0, 1, 2, ...} -> rng.geometric(p) - 1
  - NB(r, p): failures before r-th success {0, 1, ...} -> rng.negative_binomial(r, p)
  - Hyp(N, D, n): rng.hypergeometric(D, N - D, n)
  - DU(a, b): rng.integers(a, b + 1)
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from simulations.base import AnchorCase, SimulatorSpec, compare_op


# ---------------------------------------------------------------------------
# S04-G01: Binomial Event Counts, Parity, System Reliability & Derived Indicators
# ---------------------------------------------------------------------------

S04_G01_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["m_trial", "n", "op"],
    "properties": {
        "m_trial": {
            "type": "string",
            "enum": ["bern", "unif_thresh", "unif_digit", "die_match"],
            "description": "Elementary trial generation mode (symbol: M_trial).",
        },
        "n": {
            "type": "integer",
            "minimum": 1,
            "maximum": 200,
            "description": "Number of independent elementary trials (symbol: n). MC-safe: 1..60.",
        },
        "p": {
            "type": ["number", "null"],
            "exclusiveMinimum": 0.0,
            "exclusiveMaximum": 1.0,
            "description": "Success probability per trial for bern/unif_thresh (symbol: p). MC-safe: 0.03..0.97.",
        },
        "d": {
            "type": ["integer", "null"],
            "minimum": 2,
            "maximum": 100,
            "description": "Radix or die sides for unif_digit/die_match (symbol: d). MC-safe: 2..20.",
        },
        "t": {
            "type": ["integer", "null"],
            "minimum": 0,
            "description": "Target digit 0..d-1 (unif_digit) or face 1..d (die_match) (symbol: t).",
        },
        "op": {
            "type": "string",
            "enum": ["eq", "le", "ge", "interval", "even", "odd", "payoff_eq", "payoff_ge"],
            "description": "Target event operator on X or payoff W (symbol: op).",
        },
        "a": {
            "type": ["integer", "null"],
            "minimum": 0,
            "description": "Lower integer threshold for eq/ge/interval (symbol: a).",
        },
        "b": {
            "type": ["integer", "null"],
            "minimum": 0,
            "description": "Upper integer threshold for le/interval (symbol: b).",
        },
        "l": {
            "type": ["integer", "null"],
            "minimum": 1,
            "description": "Stake lost when X = 0 in payoff modes (symbol: l). MC-safe: 1..5.",
        },
        "w": {
            "type": ["integer", "null"],
            "description": "Target payoff value in {-l, 1, ..., n} for payoff_eq/payoff_ge (symbol: w).",
        },
    },
}


def validate_s04_g01(params: dict[str, Any]) -> None:
    m_trial = params["m_trial"]
    n = params["n"]
    op = params["op"]

    if m_trial in ("bern", "unif_thresh"):
        if params.get("p") is None:
            raise ValueError(f"p is required when m_trial={m_trial!r}")
    else:
        d = params.get("d")
        t = params.get("t")
        if d is None or t is None:
            raise ValueError(f"d and t are required when m_trial={m_trial!r}")
        if m_trial == "unif_digit" and not (0 <= t <= d - 1):
            raise ValueError(f"t ({t}) must satisfy 0 <= t <= d - 1 ({d - 1}) for unif_digit")
        if m_trial == "die_match" and not (1 <= t <= d):
            raise ValueError(f"t ({t}) must satisfy 1 <= t <= d ({d}) for die_match")

    if op in ("eq", "ge"):
        a = params.get("a")
        if a is None or not (0 <= a <= n):
            raise ValueError(f"a must satisfy 0 <= a <= n ({n}) for op={op!r}")
    elif op == "le":
        b = params.get("b")
        if b is None or not (0 <= b <= n):
            raise ValueError(f"b must satisfy 0 <= b <= n ({n}) for op='le'")
    elif op == "interval":
        a, b = params.get("a"), params.get("b")
        if a is None or b is None or not (0 <= a <= b <= n):
            raise ValueError(f"a, b must satisfy 0 <= a <= b <= n ({n}) for op='interval'")
    elif op in ("payoff_eq", "payoff_ge"):
        l_val = params.get("l")
        w_val = params.get("w")
        if l_val is None or w_val is None:
            raise ValueError(f"l and w are required for op={op!r}")
        if not (w_val == -l_val or (1 <= w_val <= n)):
            raise ValueError(f"w ({w_val}) must be -l ({-l_val}) or in 1..{n}")


def batch_s04_g01(
    params: dict[str, Any], batch_size: int, rng: np.random.Generator
) -> tuple[int, int]:
    m_trial = params["m_trial"]
    n = params["n"]
    op = params["op"]

    if m_trial == "bern":
        p = float(params["p"])
        counts = (rng.random((batch_size, n)) < p).sum(axis=1)
    elif m_trial == "unif_thresh":
        p = float(params["p"])
        u = rng.random((batch_size, n))
        counts = (u < p).sum(axis=1)
    elif m_trial == "unif_digit":
        d = int(params["d"])
        t = int(params["t"])
        u = rng.random((batch_size, n))
        digits = np.floor(d * u).astype(np.int64)
        counts = (digits == t).sum(axis=1)
    else:  # die_match
        d = int(params["d"])
        t = int(params["t"])
        rolls = rng.integers(1, d + 1, size=(batch_size, n))
        counts = (rolls == t).sum(axis=1)

    if op == "payoff_eq":
        l_val = int(params["l"])
        w_val = int(params["w"])
        payoff = np.where(counts == 0, -l_val, counts)
        hits = int((payoff == w_val).sum())
    elif op == "payoff_ge":
        l_val = int(params["l"])
        w_val = int(params["w"])
        payoff = np.where(counts == 0, -l_val, counts)
        hits = int((payoff >= w_val).sum())
    elif op == "interval":
        hits = int(compare_op(counts, "between_cc", params["a"], params["b"]).sum())
    elif op in ("eq", "ge"):
        hits = int(compare_op(counts, op, params["a"]).sum())
    elif op == "le":
        hits = int(compare_op(counts, "le", params["b"]).sum())
    else:  # even, odd
        hits = int(compare_op(counts, op).sum())

    return hits, batch_size


S04_G01_SPEC = SimulatorSpec(
    gen_id="S04-G01",
    section=4,
    title="Binomial Event Counts, Parity, System Reliability & Derived Indicators",
    verification_mode="Exact",
    param_schema=S04_G01_SCHEMA,
    validate_fn=validate_s04_g01,
    batch_fn=batch_s04_g01,
    method_flags=[],
    anchor_tests=[
        AnchorCase(
            name="worked_q74_bern_ge",
            params={"m_trial": "bern", "n": 24, "p": 0.03, "op": "ge", "a": 2},
            expected=0.16124215976204828,  # 1 - (0.97)^24 - 24*(0.03)*(0.97)^23
        ),
        AnchorCase(
            name="unif_thresh_eq",
            params={"m_trial": "unif_thresh", "n": 10, "p": 0.4, "op": "eq", "a": 3},
            expected=0.21499084799999998,  # C(10,3)*0.4^3*0.6^7
        ),
        AnchorCase(
            name="unif_digit_le",
            params={"m_trial": "unif_digit", "n": 12, "d": 6, "t": 0, "op": "le", "b": 2},
            expected=0.6774261948990754,  # sum_{k=0}^2 C(12,k)*(1/6)^k*(5/6)^(12-k)
        ),
        AnchorCase(
            name="die_match_interval",
            params={"m_trial": "die_match", "n": 8, "d": 4, "t": 2, "op": "interval", "a": 1, "b": 4},
            expected=0.872589111328125,  # sum_{k=1}^4 C(8,k)*(1/4)^k*(3/4)^(8-k)
        ),
        AnchorCase(
            name="bern_even",
            params={"m_trial": "bern", "n": 10, "p": 0.3, "op": "even"},
            expected=0.5000524288,  # 0.5*(1 + 0.4^10)
        ),
        AnchorCase(
            name="bern_odd",
            params={"m_trial": "bern", "n": 10, "p": 0.3, "op": "odd"},
            expected=0.4999475712,  # 0.5*(1 - 0.4^10)
        ),
        AnchorCase(
            name="die_match_payoff_eq",
            params={"m_trial": "die_match", "n": 6, "d": 6, "t": 1, "op": "payoff_eq", "l": 2, "w": -2},
            expected=0.3348979766803842,  # (5/6)^6
        ),
        AnchorCase(
            name="die_match_payoff_ge",
            params={"m_trial": "die_match", "n": 6, "d": 6, "t": 1, "op": "payoff_ge", "l": 2, "w": 2},
            expected=0.263224451303155,  # P(X >= 2) for B(6, 1/6)
        ),
    ],
    invalid_param_cases=[
        {"m_trial": "bern", "n": 10, "op": "eq", "a": 2},  # missing p
        {"m_trial": "die_match", "n": 5, "d": 6, "t": 0, "op": "eq", "a": 1},  # t=0 invalid for die_match
    ],
)


# ---------------------------------------------------------------------------
# S04-G02: Single-Stream Geometric Waiting Time, Tails, Memoryless Conditioning & Parity
# ---------------------------------------------------------------------------

S04_G02_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["p", "op"],
    "properties": {
        "p": {
            "type": "number",
            "exclusiveMinimum": 0.0,
            "exclusiveMaximum": 1.0,
            "description": "Success probability per independent trial (symbol: p). MC-safe: 0.05..0.90.",
        },
        "op": {
            "type": "string",
            "enum": ["eq", "ge", "le", "interval", "even", "odd", "cond_ge"],
            "description": "Event mode on failures X ~ G(p) before first success (symbol: op).",
        },
        "a": {
            "type": ["integer", "null"],
            "minimum": 0,
            "description": "Nonnegative failure threshold for eq/ge/interval/cond_ge (symbol: a).",
        },
        "b": {
            "type": ["integer", "null"],
            "minimum": 0,
            "description": "Upper bound for le/interval or additional failures for cond_ge (symbol: b).",
        },
    },
}


def validate_s04_g02(params: dict[str, Any]) -> None:
    op = params["op"]
    a = params.get("a")
    b = params.get("b")
    if op in ("eq", "ge") and a is None:
        raise ValueError(f"a is required for op={op!r}")
    if op == "le" and b is None:
        raise ValueError("b is required for op='le'")
    if op == "interval":
        if a is None or b is None or b < a:
            raise ValueError("a and b with b >= a are required for op='interval'")
    if op == "cond_ge":
        if a is None or b is None:
            raise ValueError("a and b are required for op='cond_ge'")


def batch_s04_g02(
    params: dict[str, Any], batch_size: int, rng: np.random.Generator
) -> tuple[int, int]:
    p = float(params["p"])
    op = params["op"]
    # MAST20004 G(p): failures before 1st success in {0, 1, 2, ...}
    x = rng.geometric(p, size=batch_size) - 1

    if op == "cond_ge":
        a = int(params["a"])
        b = int(params["b"])
        mask = x >= a
        valid = int(mask.sum())
        hits = int((x[mask] >= a + b).sum())
        return hits, valid

    if op == "interval":
        hits = int(compare_op(x, "between_cc", params["a"], params["b"]).sum())
    elif op in ("eq", "ge"):
        hits = int(compare_op(x, op, params["a"]).sum())
    elif op == "le":
        hits = int(compare_op(x, "le", params["b"]).sum())
    else:  # even, odd
        hits = int(compare_op(x, op).sum())

    return hits, batch_size


S04_G02_SPEC = SimulatorSpec(
    gen_id="S04-G02",
    section=4,
    title="Single-Stream Geometric Waiting Time, Tails, Memoryless Conditioning & Parity",
    verification_mode="Exact",
    param_schema=S04_G02_SCHEMA,
    validate_fn=validate_s04_g02,
    batch_fn=batch_s04_g02,
    method_flags=["conditional"],
    anchor_tests=[
        AnchorCase(
            name="worked_q82a_eq",
            params={"p": 0.45, "op": "eq", "a": 5},
            expected=0.022647796875000008,  # (0.55)^5 * 0.45
        ),
        AnchorCase(
            name="geom_ge",
            params={"p": 0.3, "op": "ge", "a": 4},
            expected=0.24009999999999995,  # 0.7^4
        ),
        AnchorCase(
            name="geom_le",
            params={"p": 0.3, "op": "le", "b": 3},
            expected=0.7599,  # 1 - 0.7^4
        ),
        AnchorCase(
            name="geom_interval",
            params={"p": 0.3, "op": "interval", "a": 2, "b": 5},
            expected=0.372351,  # 0.7^2 - 0.7^6
        ),
        AnchorCase(
            name="geom_even",
            params={"p": 0.4, "op": "even"},
            expected=0.625,  # 1 / (2 - 0.4)
        ),
        AnchorCase(
            name="geom_odd",
            params={"p": 0.4, "op": "odd"},
            expected=0.37499999999999994,  # 0.6 / (2 - 0.4)
        ),
        AnchorCase(
            name="geom_cond_ge",
            params={"p": 0.35, "op": "cond_ge", "a": 3, "b": 4},
            expected=0.17850625000000003,  # 0.65^4
        ),
    ],
    invalid_param_cases=[
        {"p": 0.5, "op": "interval", "a": 5, "b": 2},  # b < a
        {"p": 0.5, "op": "cond_ge", "a": 2},  # missing b
    ],
)


# ---------------------------------------------------------------------------
# S04-G03: Compound-Round Geometric Waiting Time (Multi-Actor & Hypergeometric Rounds)
# ---------------------------------------------------------------------------

S04_G03_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["round_mode", "op"],
    "properties": {
        "round_mode": {
            "type": "string",
            "enum": ["multi_actor", "hypergeom_hand"],
            "description": "Round success mechanism (symbol: round_mode).",
        },
        "m": {
            "type": ["integer", "null"],
            "minimum": 1,
            "maximum": 20,
            "description": "Number of independent actors per round for multi_actor (symbol: m). MC-safe: 1..6.",
        },
        "p_vec": {
            "type": ["array", "null"],
            "items": {"type": "number", "exclusiveMinimum": 0.0, "exclusiveMaximum": 1.0},
            "minItems": 1,
            "description": "Actor success probabilities of length m for multi_actor (symbol: p).",
        },
        "s": {
            "type": ["integer", "null"],
            "minimum": 1,
            "description": "Minimum number of actor successes required per round for multi_actor (symbol: s).",
        },
        "pop_n": {
            "type": ["integer", "null"],
            "minimum": 1,
            "description": "Population size for hypergeom_hand (symbol: N). MC-safe: 10..100.",
        },
        "target_d": {
            "type": ["integer", "null"],
            "minimum": 0,
            "description": "Target items in population for hypergeom_hand (symbol: D).",
        },
        "n_h": {
            "type": ["integer", "null"],
            "minimum": 1,
            "description": "Items drawn without replacement per round for hypergeom_hand (symbol: n_h).",
        },
        "k_min": {
            "type": ["integer", "null"],
            "minimum": 0,
            "description": "Minimum target items in hand for round success (symbol: k_min).",
        },
        "k_max": {
            "type": ["integer", "null"],
            "minimum": 0,
            "description": "Maximum target items in hand for round success (symbol: k_max).",
        },
        "op": {
            "type": "string",
            "enum": ["eq", "le", "ge", "gt_mean"],
            "description": "Event operator on total rounds T until first successful round (symbol: op).",
        },
        "r0": {
            "type": ["integer", "null"],
            "minimum": 1,
            "description": "Round threshold >= 1 for eq/le/ge (symbol: r_0).",
        },
    },
}


def validate_s04_g03(params: dict[str, Any]) -> None:
    round_mode = params["round_mode"]
    op = params["op"]

    if round_mode == "multi_actor":
        m = params.get("m")
        p_vec = params.get("p_vec")
        s = params.get("s")
        if m is None or p_vec is None or s is None:
            raise ValueError("m, p_vec, and s are required for round_mode='multi_actor'")
        if len(p_vec) != m:
            raise ValueError(f"len(p_vec) ({len(p_vec)}) must equal m ({m})")
        if not (1 <= s <= m):
            raise ValueError(f"s ({s}) must satisfy 1 <= s <= m ({m})")
    else:
        pop_n = params.get("pop_n")
        target_d = params.get("target_d")
        n_h = params.get("n_h")
        k_min = params.get("k_min")
        k_max = params.get("k_max")
        if any(v is None for v in (pop_n, target_d, n_h, k_min, k_max)):
            raise ValueError("pop_n, target_d, n_h, k_min, k_max are required for hypergeom_hand")
        if target_d > pop_n or n_h > pop_n:
            raise ValueError("target_d and n_h must be <= pop_n")
        lo = max(0, n_h + target_d - pop_n)
        hi = min(n_h, target_d)
        if not (lo <= k_min <= k_max <= hi):
            raise ValueError(f"k_min, k_max must satisfy {lo} <= k_min <= k_max <= {hi}")

    if op != "gt_mean" and params.get("r0") is None:
        raise ValueError(f"r0 is required when op={op!r}")


def batch_s04_g03(
    params: dict[str, Any], batch_size: int, rng: np.random.Generator
) -> tuple[int, int, int]:
    round_mode = params["round_mode"]
    op = params["op"]

    if round_mode == "multi_actor":
        m = int(params["m"])
        p_arr = np.asarray(params["p_vec"], dtype=np.float64)
        s = int(params["s"])
    else:
        pop_n = int(params["pop_n"])
        target_d = int(params["target_d"])
        n_bad = pop_n - target_d
        n_h = int(params["n_h"])
        k_min = int(params["k_min"])
        k_max = int(params["k_max"])

    active = np.ones(batch_size, dtype=bool)
    rounds = np.zeros(batch_size, dtype=np.int64)
    step = 0
    max_steps = 2000

    while np.any(active) and step < max_steps:
        step += 1
        idx = np.flatnonzero(active)
        n_act = idx.size
        if round_mode == "multi_actor":
            succ = (rng.random((n_act, m)) < p_arr).sum(axis=1) >= s
        else:
            y = rng.hypergeometric(target_d, n_bad, n_h, size=n_act)
            succ = (y >= k_min) & (y <= k_max)
        done = idx[succ]
        if done.size:
            rounds[done] = step
            active[done] = False

    truncated = int(active.sum())
    valid = batch_size - truncated
    if valid == 0:
        return 0, 0, truncated

    t_valid = rounds[~active]
    if op == "gt_mean":
        cutoff = int(math.floor(float(t_valid.mean())))
        hits = int((t_valid > cutoff).sum())
    else:
        hits = int(compare_op(t_valid, op, int(params["r0"])).sum())

    return hits, valid, truncated


S04_G03_SPEC = SimulatorSpec(
    gen_id="S04-G03",
    section=4,
    title="Compound-Round Geometric Waiting Time (Multi-Actor & Hypergeometric Rounds)",
    verification_mode="Exact",
    param_schema=S04_G03_SCHEMA,
    validate_fn=validate_s04_g03,
    batch_fn=batch_s04_g03,
    method_flags=["infinite_horizon"],
    default_batch_size=100_000,
    anchor_tests=[
        AnchorCase(
            name="worked_q84_bridge_gt_mean",
            params={
                "round_mode": "hypergeom_hand",
                "pop_n": 52,
                "target_d": 4,
                "n_h": 13,
                "k_min": 3,
                "k_max": 3,
                "op": "gt_mean",
            },
            expected=0.36430689298992625,  # (1 - p_eff)^24 where p_eff = C(4,3)*C(48,10)/C(52,13)
        ),
        AnchorCase(
            name="multi_actor_eq",
            params={"round_mode": "multi_actor", "m": 2, "p_vec": [0.7, 0.6], "s": 2, "op": "eq", "r0": 3},
            expected=0.14128800000000002,  # (1 - 0.42)^2 * 0.42
        ),
        AnchorCase(
            name="multi_actor_le",
            params={"round_mode": "multi_actor", "m": 3, "p_vec": [0.4, 0.5, 0.2], "s": 1, "op": "le", "r0": 2},
            expected=0.9424,  # 1 - (0.6*0.5*0.8)^2
        ),
        AnchorCase(
            name="hypergeom_hand_ge",
            params={
                "round_mode": "hypergeom_hand",
                "pop_n": 20,
                "target_d": 6,
                "n_h": 5,
                "k_min": 2,
                "k_max": 3,
                "op": "ge",
                "r0": 4,
            },
            expected=0.1492512667502171,  # (1 - p_eff)^3
        ),
    ],
    invalid_param_cases=[
        {"round_mode": "multi_actor", "m": 2, "p_vec": [0.5], "s": 1, "op": "eq", "r0": 2},  # len(p_vec) != m
        {"round_mode": "hypergeom_hand", "pop_n": 10, "target_d": 4, "n_h": 5, "k_min": 0, "k_max": 2, "op": "eq"},  # missing r0
    ],
)


# ---------------------------------------------------------------------------
# S04-G04: Negative Binomial Failure Counts, Exact Milestone Timing & Joint Success Positions
# ---------------------------------------------------------------------------

S04_G04_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["p", "op"],
    "properties": {
        "p": {
            "type": "number",
            "exclusiveMinimum": 0.0,
            "exclusiveMaximum": 1.0,
            "description": "Success probability per independent trial (symbol: p). MC-safe: 0.10..0.90.",
        },
        "op": {
            "type": "string",
            "enum": ["eq", "le", "ge", "interval", "joint_two"],
            "description": "Event mode on Z ~ NB(r, p) or joint milestones (T_k1, T_k2) (symbol: op).",
        },
        "r": {
            "type": ["integer", "null"],
            "minimum": 1,
            "description": "Target success count for single-milestone modes (symbol: r). MC-safe: 1..12.",
        },
        "a": {
            "type": ["integer", "null"],
            "minimum": 0,
            "description": "Lower failure count bound on Z for eq/ge/interval (symbol: a).",
        },
        "b": {
            "type": ["integer", "null"],
            "minimum": 0,
            "description": "Upper failure count bound on Z for le/interval (symbol: b).",
        },
        "k1": {
            "type": ["integer", "null"],
            "minimum": 1,
            "description": "First milestone success index for joint_two (symbol: k_1).",
        },
        "k2": {
            "type": ["integer", "null"],
            "minimum": 2,
            "description": "Second milestone success index (> k1) for joint_two (symbol: k_2).",
        },
        "t1": {
            "type": ["integer", "null"],
            "minimum": 1,
            "description": "Trial index of k1-th success for joint_two (symbol: t_1).",
        },
        "t2": {
            "type": ["integer", "null"],
            "minimum": 2,
            "maximum": 200,
            "description": "Trial index of k2-th success for joint_two (symbol: t_2). MC-safe: <= 20.",
        },
    },
}


def validate_s04_g04(params: dict[str, Any]) -> None:
    op = params["op"]
    if op == "joint_two":
        k1, k2, t1, t2 = params.get("k1"), params.get("k2"), params.get("t1"), params.get("t2")
        if any(v is None for v in (k1, k2, t1, t2)):
            raise ValueError("k1, k2, t1, t2 are required for op='joint_two'")
        if not (1 <= k1 < k2):
            raise ValueError(f"Must satisfy 1 <= k1 < k2 (got k1={k1}, k2={k2})")
        if not (k1 <= t1 < t2) or (t2 - t1 < k2 - k1):
            raise ValueError(f"Must satisfy k1 <= t1 < t2 and t2 - t1 >= k2 - k1")
    else:
        if params.get("r") is None:
            raise ValueError(f"r is required for op={op!r}")
        a, b = params.get("a"), params.get("b")
        if op in ("eq", "ge") and a is None:
            raise ValueError(f"a is required for op={op!r}")
        if op == "le" and b is None:
            raise ValueError("b is required for op='le'")
        if op == "interval" and (a is None or b is None or b < a):
            raise ValueError("a, b with b >= a are required for op='interval'")


def batch_s04_g04(
    params: dict[str, Any], batch_size: int, rng: np.random.Generator
) -> tuple[int, int]:
    p = float(params["p"])
    op = params["op"]

    if op == "joint_two":
        k1 = int(params["k1"])
        k2 = int(params["k2"])
        t1 = int(params["t1"])
        t2 = int(params["t2"])
        trials = rng.random((batch_size, t2)) < p
        hit_t1 = trials[:, t1 - 1] & (trials[:, :t1].sum(axis=1) == k1)
        hit_t2 = trials[:, t2 - 1] & (trials.sum(axis=1) == k2)
        return int((hit_t1 & hit_t2).sum()), batch_size

    r = int(params["r"])
    # MAST20004 NB(r, p): failures before r-th success
    z = rng.negative_binomial(r, p, size=batch_size)
    if op == "interval":
        hits = int(compare_op(z, "between_cc", params["a"], params["b"]).sum())
    elif op in ("eq", "ge"):
        hits = int(compare_op(z, op, params["a"]).sum())
    else:  # le
        hits = int(compare_op(z, "le", params["b"]).sum())
    return hits, batch_size


S04_G04_SPEC = SimulatorSpec(
    gen_id="S04-G04",
    section=4,
    title="Negative Binomial Failure Counts, Exact Milestone Timing & Joint Success Positions",
    verification_mode="Exact",
    param_schema=S04_G04_SCHEMA,
    validate_fn=validate_s04_g04,
    batch_fn=batch_s04_g04,
    method_flags=[],
    anchor_tests=[
        AnchorCase(
            name="worked_q82b_joint_two",
            params={"p": 0.45, "op": "joint_two", "k1": 1, "t1": 4, "k2": 2, "t2": 8},
            expected=0.005605329726562503,  # (0.45)^2 * (0.55)^6
        ),
        AnchorCase(
            name="nb_eq",
            params={"p": 0.4, "r": 3, "op": "eq", "a": 4},
            expected=0.12441600000000003,  # C(6,2) * 0.6^4 * 0.4^3
        ),
        AnchorCase(
            name="nb_le",
            params={"p": 0.4, "r": 3, "op": "le", "b": 5},
            expected=0.6846054400000001,
        ),
        AnchorCase(
            name="nb_ge",
            params={"p": 0.4, "r": 3, "op": "ge", "a": 3},
            expected=0.68256,
        ),
        AnchorCase(
            name="nb_interval",
            params={"p": 0.4, "r": 3, "op": "interval", "a": 2, "b": 6},
            expected=0.589012992,
        ),
    ],
    invalid_param_cases=[
        {"p": 0.5, "op": "joint_two", "k1": 2, "k2": 2, "t1": 3, "t2": 5},  # k1 >= k2
        {"p": 0.5, "op": "eq", "a": 2},  # missing r
    ],
)


# ---------------------------------------------------------------------------
# S04-G05: Hypergeometric Sampling Without Replacement & Capture-Recapture
# ---------------------------------------------------------------------------

S04_G05_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["pop_n", "target_d", "n", "op"],
    "properties": {
        "pop_n": {
            "type": "integer",
            "minimum": 1,
            "description": "Finite population size (symbol: N). MC-safe: 10..2000.",
        },
        "target_d": {
            "type": "integer",
            "minimum": 0,
            "description": "Number of target items in population (symbol: D). MC-safe: 1..N-1.",
        },
        "n": {
            "type": "integer",
            "minimum": 1,
            "description": "Sample size drawn without replacement (symbol: n). MC-safe: 1..min(N, 200).",
        },
        "op": {
            "type": "string",
            "enum": ["eq", "le", "ge", "interval"],
            "description": "Comparison operator on target count X ~ Hyp(N, D, n) (symbol: op).",
        },
        "a": {
            "type": ["integer", "null"],
            "minimum": 0,
            "description": "Lower integer bound for eq/ge/interval (symbol: a).",
        },
        "b": {
            "type": ["integer", "null"],
            "minimum": 0,
            "description": "Upper integer bound for le/interval (symbol: b).",
        },
    },
}


def validate_s04_g05(params: dict[str, Any]) -> None:
    pop_n = params["pop_n"]
    target_d = params["target_d"]
    n = params["n"]
    op = params["op"]
    if target_d > pop_n or n > pop_n:
        raise ValueError("target_d and n must be <= pop_n")
    lo = max(0, n + target_d - pop_n)
    hi = min(n, target_d)
    a, b = params.get("a"), params.get("b")
    if op in ("eq", "ge"):
        if a is None or not (lo <= a <= hi):
            raise ValueError(f"a must satisfy {lo} <= a <= {hi}")
    elif op == "le":
        if b is None or not (lo <= b <= hi):
            raise ValueError(f"b must satisfy {lo} <= b <= {hi}")
    elif op == "interval":
        if a is None or b is None or not (lo <= a <= b <= hi):
            raise ValueError(f"a, b must satisfy {lo} <= a <= b <= {hi}")


def batch_s04_g05(
    params: dict[str, Any], batch_size: int, rng: np.random.Generator
) -> tuple[int, int]:
    pop_n = int(params["pop_n"])
    target_d = int(params["target_d"])
    n = int(params["n"])
    op = params["op"]

    x = rng.hypergeometric(target_d, pop_n - target_d, n, size=batch_size)
    if op == "interval":
        hits = int(compare_op(x, "between_cc", params["a"], params["b"]).sum())
    elif op in ("eq", "ge"):
        hits = int(compare_op(x, op, params["a"]).sum())
    else:
        hits = int(compare_op(x, "le", params["b"]).sum())
    return hits, batch_size


S04_G05_SPEC = SimulatorSpec(
    gen_id="S04-G05",
    section=4,
    title="Hypergeometric Sampling Without Replacement & Capture-Recapture",
    verification_mode="Exact",
    param_schema=S04_G05_SCHEMA,
    validate_fn=validate_s04_g05,
    batch_fn=batch_s04_g05,
    method_flags=[],
    anchor_tests=[
        AnchorCase(
            name="worked_q92_ge",
            params={"pop_n": 500, "target_d": 25, "n": 30, "op": "ge", "a": 2},
            expected=0.45124653219246175,
        ),
        AnchorCase(
            name="hyp_eq",
            params={"pop_n": 40, "target_d": 10, "n": 8, "op": "eq", "a": 3},
            expected=0.22236252576809853,
        ),
        AnchorCase(
            name="hyp_le",
            params={"pop_n": 40, "target_d": 10, "n": 8, "op": "le", "b": 2},
            expected=0.6882649607107811,
        ),
        AnchorCase(
            name="hyp_interval",
            params={"pop_n": 40, "target_d": 10, "n": 8, "op": "interval", "a": 1, "b": 3},
            expected=0.8345212648618222,
        ),
    ],
    invalid_param_cases=[
        {"pop_n": 20, "target_d": 5, "n": 25, "op": "eq", "a": 2},  # n > pop_n
        {"pop_n": 20, "target_d": 5, "n": 6, "op": "eq", "a": 6},  # a > min(n, D)
    ],
)


# ---------------------------------------------------------------------------
# S04-G06: Static Poisson Counts Across Independent Periods/Regions & Zero-Event Binomials
# ---------------------------------------------------------------------------

S04_G06_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["r", "m_blocks", "w", "mode"],
    "properties": {
        "r": {
            "type": "number",
            "exclusiveMinimum": 0.0,
            "description": "Constant event rate per unit width (symbol: r). MC-safe: 0.5..20.",
        },
        "m_blocks": {
            "type": "integer",
            "minimum": 1,
            "maximum": 50,
            "description": "Number of disjoint blocks/periods (symbol: M). MC-safe: 1..24.",
        },
        "w": {
            "type": "array",
            "items": {"type": "number", "exclusiveMinimum": 0.0},
            "minItems": 1,
            "description": "Block widths w_1..w_M (equal for threshold_blocks) (symbol: w).",
        },
        "mode": {
            "type": "string",
            "enum": ["block_joint", "cumulative_intervals", "threshold_blocks"],
            "description": "Query structure across the M independent Poisson blocks (symbol: mode).",
        },
        "a": {
            "type": ["array", "null"],
            "items": {"type": "integer", "minimum": 0},
            "description": "Lower bounds a_1..a_M for block_joint (symbol: a).",
        },
        "b": {
            "type": ["array", "null"],
            "items": {"type": "integer", "minimum": 0},
            "description": "Upper bounds b_1..b_M for block_joint (symbol: b).",
        },
        "c": {
            "type": ["array", "null"],
            "items": {"type": "integer", "minimum": 0},
            "description": "Non-decreasing cumulative targets c_1..c_M for cumulative_intervals (symbol: c).",
        },
        "k0": {
            "type": ["integer", "null"],
            "minimum": 0,
            "description": "Block count threshold X_j <= k0 for threshold_blocks (symbol: k_0).",
        },
        "y0": {
            "type": ["integer", "null"],
            "minimum": 0,
            "description": "Target number of blocks satisfying X_j <= k0 for threshold_blocks (symbol: y_0).",
        },
        "op": {
            "anyOf": [
                {"type": "string", "enum": ["eq", "le", "ge"]},
                {"type": "null"},
            ],
            "description": "Comparison operator on Y for threshold_blocks (symbol: op).",
        },
    },
}


def validate_s04_g06(params: dict[str, Any]) -> None:
    m_blocks = params["m_blocks"]
    w = params["w"]
    mode = params["mode"]
    if len(w) != m_blocks:
        raise ValueError(f"len(w) ({len(w)}) must equal m_blocks ({m_blocks})")

    if mode == "block_joint":
        a, b = params.get("a"), params.get("b")
        if a is None or b is None or len(a) != m_blocks or len(b) != m_blocks:
            raise ValueError("a and b of length m_blocks are required for mode='block_joint'")
        if any(aj > bj for aj, bj in zip(a, b)):
            raise ValueError("Each a_j must be <= b_j")
    elif mode == "cumulative_intervals":
        c = params.get("c")
        if c is None or len(c) != m_blocks:
            raise ValueError("c of length m_blocks is required for mode='cumulative_intervals'")
        if any(c[i] > c[i + 1] for i in range(m_blocks - 1)):
            raise ValueError("c must be non-decreasing")
    elif mode == "threshold_blocks":
        k0, y0, op = params.get("k0"), params.get("y0"), params.get("op")
        if k0 is None or y0 is None or op is None:
            raise ValueError("k0, y0, and op are required for mode='threshold_blocks'")
        if not (0 <= y0 <= m_blocks):
            raise ValueError(f"y0 ({y0}) must satisfy 0 <= y0 <= m_blocks ({m_blocks})")
        if any(abs(wj - w[0]) > 1e-9 for wj in w):
            raise ValueError("All block widths in w must be equal for mode='threshold_blocks'")


def batch_s04_g06(
    params: dict[str, Any], batch_size: int, rng: np.random.Generator
) -> tuple[int, int]:
    r = float(params["r"])
    m_blocks = int(params["m_blocks"])
    lams = np.asarray([r * float(wj) for wj in params["w"]], dtype=np.float64)
    mode = params["mode"]

    x = rng.poisson(lams, size=(batch_size, m_blocks))
    if mode == "block_joint":
        a_arr = np.asarray(params["a"], dtype=np.int64)
        b_arr = np.asarray(params["b"], dtype=np.int64)
        hits = int(((x >= a_arr) & (x <= b_arr)).all(axis=1).sum())
    elif mode == "cumulative_intervals":
        c_arr = np.asarray(params["c"], dtype=np.int64)
        s = np.cumsum(x, axis=1)
        hits = int((s == c_arr).all(axis=1).sum())
    else:  # threshold_blocks
        k0 = int(params["k0"])
        y0 = int(params["y0"])
        op = params["op"]
        y = (x <= k0).sum(axis=1)
        hits = int(compare_op(y, op, y0).sum())

    return hits, batch_size


S04_G06_SPEC = SimulatorSpec(
    gen_id="S04-G06",
    section=4,
    title="Static Poisson Counts Across Independent Periods/Regions & Zero-Event Binomials",
    verification_mode="Exact",
    param_schema=S04_G06_SCHEMA,
    validate_fn=validate_s04_g06,
    batch_fn=batch_s04_g06,
    method_flags=[],
    anchor_tests=[
        AnchorCase(
            name="worked_q97_cumulative_intervals",
            params={"r": 6.0, "m_blocks": 2, "w": [0.5, 2.0], "mode": "cumulative_intervals", "c": [1, 10]},
            expected=0.013048849065447482,  # exp(-15) * 3 * 12^9 / 9!
        ),
        AnchorCase(
            name="block_joint",
            params={"r": 2.0, "m_blocks": 2, "w": [1.0, 1.5], "mode": "block_joint", "a": [1, 2], "b": [3, 4]},
            expected=0.44470450193964095,
        ),
        AnchorCase(
            name="threshold_blocks_eq",
            params={"r": 1.5, "m_blocks": 6, "w": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0], "mode": "threshold_blocks", "k0": 1, "y0": 3, "op": "eq"},
            expected=0.30012780145691564,
        ),
        AnchorCase(
            name="threshold_blocks_le",
            params={"r": 1.5, "m_blocks": 6, "w": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0], "mode": "threshold_blocks", "k0": 1, "y0": 2, "op": "le"},
            expected=0.24247637055313004,
        ),
        AnchorCase(
            name="threshold_blocks_ge",
            params={"r": 1.5, "m_blocks": 6, "w": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0], "mode": "threshold_blocks", "k0": 1, "y0": 4, "op": "ge"},
            expected=0.4573958279899543,
        ),
    ],
    invalid_param_cases=[
        {"r": 2.0, "m_blocks": 2, "w": [1.0, 1.0], "mode": "cumulative_intervals", "c": [3, 1]},  # decreasing c
        {"r": 2.0, "m_blocks": 2, "w": [1.0, 2.0], "mode": "threshold_blocks", "k0": 0, "y0": 1, "op": "eq"},  # unequal w
    ],
)


# ---------------------------------------------------------------------------
# S04-G07: Poisson Approximation to Rare-Event Binomial & Hypergeometric Counts
# ---------------------------------------------------------------------------

S04_G07_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["sample_mode", "n", "op"],
    "properties": {
        "sample_mode": {
            "type": "string",
            "enum": ["binom", "hypergeom"],
            "description": "Exact underlying sampling DGP (symbol: sample_mode).",
        },
        "n": {
            "type": "integer",
            "minimum": 1,
            "description": "Sample size / number of trials (symbol: n). MC-safe: 100..25000.",
        },
        "p": {
            "type": ["number", "null"],
            "exclusiveMinimum": 0.0,
            "exclusiveMaximum": 1.0,
            "description": "Per-trial rare success probability for binom (symbol: p). MC-safe: <= 0.02.",
        },
        "pop_n": {
            "type": ["integer", "null"],
            "minimum": 2,
            "description": "Population size for hypergeom (symbol: N). MC-safe: >= 2000.",
        },
        "target_m": {
            "type": ["integer", "null"],
            "minimum": 1,
            "description": "Target items in population for hypergeom (symbol: M). MC-safe: M/N <= 0.02.",
        },
        "op": {
            "type": "string",
            "enum": ["eq", "le", "ge", "interval"],
            "description": "Comparison operator on observed rare-event count X (symbol: op).",
        },
        "a": {
            "type": ["integer", "null"],
            "minimum": 0,
            "description": "Lower integer threshold for eq/ge/interval (symbol: a).",
        },
        "b": {
            "type": ["integer", "null"],
            "minimum": 0,
            "description": "Upper integer threshold for le/interval (symbol: b).",
        },
    },
}


def validate_s04_g07(params: dict[str, Any]) -> None:
    sample_mode = params["sample_mode"]
    n = params["n"]
    op = params["op"]
    if sample_mode == "binom":
        if params.get("p") is None:
            raise ValueError("p is required for sample_mode='binom'")
    else:
        pop_n = params.get("pop_n")
        target_m = params.get("target_m")
        if pop_n is None or target_m is None:
            raise ValueError("pop_n and target_m are required for sample_mode='hypergeom'")
        if not (1 <= target_m < pop_n) or n > pop_n:
            raise ValueError("Must satisfy 1 <= target_m < pop_n and n <= pop_n")

    a, b = params.get("a"), params.get("b")
    if op in ("eq", "ge") and (a is None or a > n):
        raise ValueError(f"a must satisfy 0 <= a <= n ({n})")
    if op == "le" and (b is None or b > n):
        raise ValueError(f"b must satisfy 0 <= b <= n ({n})")
    if op == "interval" and (a is None or b is None or not (0 <= a <= b <= n)):
        raise ValueError(f"a, b must satisfy 0 <= a <= b <= n ({n})")


def batch_s04_g07(
    params: dict[str, Any], batch_size: int, rng: np.random.Generator
) -> tuple[int, int]:
    sample_mode = params["sample_mode"]
    n = int(params["n"])
    op = params["op"]

    if sample_mode == "binom":
        x = rng.binomial(n, float(params["p"]), size=batch_size)
    else:
        pop_n = int(params["pop_n"])
        target_m = int(params["target_m"])
        x = rng.hypergeometric(target_m, pop_n - target_m, n, size=batch_size)

    if op == "interval":
        hits = int(compare_op(x, "between_cc", params["a"], params["b"]).sum())
    elif op in ("eq", "ge"):
        hits = int(compare_op(x, op, params["a"]).sum())
    else:
        hits = int(compare_op(x, "le", params["b"]).sum())
    return hits, batch_size


S04_G07_SPEC = SimulatorSpec(
    gen_id="S04-G07",
    section=4,
    title="Poisson Approximation to Rare-Event Binomial & Hypergeometric Counts",
    verification_mode="Approximate (Poisson)",
    param_schema=S04_G07_SCHEMA,
    validate_fn=validate_s04_g07,
    batch_fn=batch_s04_g07,
    method_flags=["approx_poisson"],
    anchor_tests=[
        AnchorCase(
            name="worked_q111_binom_ge",
            params={"sample_mode": "binom", "n": 1095, "p": 1.0 / 365.0, "op": "ge", "a": 6},
            expected=0.08391794203130343,  # Pn(3) tail >= 6
            expected_true=0.0836412630370249,  # exact B(1095, 1/365) tail >= 6
            approx_tol=0.005,
        ),
        AnchorCase(
            name="hypergeom_eq",
            params={"sample_mode": "hypergeom", "n": 200, "pop_n": 4000, "target_m": 40, "op": "eq", "a": 2},
            expected=0.2706705664732254,  # Pn(2) at k=2
            expected_true=0.2790693767058918,  # exact Hyp(4000, 40, 200) at k=2
            approx_tol=0.015,
        ),
        AnchorCase(
            name="binom_le",
            params={"sample_mode": "binom", "n": 500, "p": 0.006, "op": "le", "b": 3},
            expected=0.6472318887822313,
            expected_true=0.647232564963013,
            approx_tol=0.005,
        ),
        AnchorCase(
            name="binom_interval",
            params={"sample_mode": "binom", "n": 500, "p": 0.006, "op": "interval", "a": 1, "b": 4},
            expected=0.7654761761559081,
            expected_true=0.7664309142242434,
            approx_tol=0.005,
        ),
    ],
    invalid_param_cases=[
        {"sample_mode": "binom", "n": 500, "op": "eq", "a": 2},  # missing p
        {"sample_mode": "hypergeom", "n": 200, "pop_n": 100, "target_m": 10, "op": "eq", "a": 1},  # n > pop_n
    ],
)


# ---------------------------------------------------------------------------
# S04-G08: Weakly Dependent k-Way Collisions & Birthday Approximation (Stein's Method)
# ---------------------------------------------------------------------------

S04_G08_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["n", "d", "k", "op", "c"],
    "properties": {
        "n": {
            "type": "integer",
            "minimum": 2,
            "maximum": 500,
            "description": "Number of items assigned uniformly to d categories (symbol: n). MC-safe: 5..150.",
        },
        "d": {
            "type": "integer",
            "minimum": 2,
            "description": "Number of equally likely categories (symbol: d). MC-safe: 50..1000.",
        },
        "k": {
            "type": "integer",
            "enum": [2, 3, 4],
            "description": "Collision multiplicity (symbol: k). MC-safe: 2 or 3.",
        },
        "op": {
            "type": "string",
            "enum": ["eq", "le", "ge"],
            "description": "Comparison operator on k-tuple collision count Y_k (symbol: op).",
        },
        "c": {
            "type": "integer",
            "minimum": 0,
            "description": "Integer threshold for Y_k (symbol: c).",
        },
    },
}


def validate_s04_g08(params: dict[str, Any]) -> None:
    if params["n"] < params["k"]:
        raise ValueError(f"n ({params['n']}) must be >= k ({params['k']})")


def batch_s04_g08(
    params: dict[str, Any], batch_size: int, rng: np.random.Generator
) -> tuple[int, int]:
    n = int(params["n"])
    d = int(params["d"])
    k = int(params["k"])
    op = params["op"]
    c = int(params["c"])

    b = np.sort(rng.integers(0, d, size=(batch_size, n)), axis=1)

    if op == "eq" and c == 0:
        # Y_k == 0 iff no category has >= k items (no sorted run of length >= k)
        no_coll = ~np.any(b[:, k - 1 :] == b[:, : n - k + 1], axis=1)
        return int(no_coll.sum()), batch_size

    # Count exact k-tuple collisions Y_k = sum_j C(N_j, k) via sorted run lengths
    is_diff = np.empty((batch_size, n + 1), dtype=bool)
    is_diff[:, 0] = True
    is_diff[:, -1] = True
    is_diff[:, 1:-1] = b[:, 1:] != b[:, :-1]
    rows, cols = np.nonzero(is_diff)
    same_row = rows[1:] == rows[:-1]
    run_len = cols[1:][same_row] - cols[:-1][same_row]
    run_row = rows[:-1][same_row]

    mask = run_len >= k
    y_k = np.zeros(batch_size, dtype=np.int64)
    if np.any(mask):
        rl = run_len[mask]
        rr = run_row[mask]
        if k == 2:
            contrib = rl * (rl - 1) // 2
        elif k == 3:
            contrib = rl * (rl - 1) * (rl - 2) // 6
        else:  # k == 4
            contrib = rl * (rl - 1) * (rl - 2) * (rl - 3) // 24
        np.add.at(y_k, rr, contrib)

    hits = int(compare_op(y_k, op, c).sum())
    return hits, batch_size


S04_G08_SPEC = SimulatorSpec(
    gen_id="S04-G08",
    section=4,
    title="Weakly Dependent k-Way Collisions & Birthday Approximation (Stein's Method)",
    verification_mode="Approximate (Poisson)",
    param_schema=S04_G08_SCHEMA,
    validate_fn=validate_s04_g08,
    batch_fn=batch_s04_g08,
    method_flags=["approx_poisson"],
    default_batch_size=100_000,
    anchor_tests=[
        AnchorCase(
            name="worked_ex4_10_triple_eq0",
            params={"n": 83, "d": 365, "k": 3, "op": "eq", "c": 0},
            expected=0.5017426926532123,  # exp(-C(83,3)/365^2)
            expected_true=0.5470803566975289,  # exact no-triple-collision prob
            approx_tol=0.05,
        ),
        AnchorCase(
            name="pair_ge1",
            params={"n": 23, "d": 365, "k": 2, "op": "ge", "c": 1},
            expected=0.5000017521827107,  # 1 - exp(-C(23,2)/365)
            expected_true=0.5072972343239857,  # exact birthday pair probability
            approx_tol=0.015,
        ),
        AnchorCase(
            name="pair_le2",
            params={"n": 30, "d": 365, "k": 2, "op": "le", "c": 2},
            expected=0.88126460610608,  # Pn(C(30,2)/365) <= 2
            approx_tol=0.015,
        ),
        AnchorCase(
            name="quad_eq0",
            params={"n": 150, "d": 365, "k": 4, "op": "eq", "c": 0},
            expected=0.6592545545732018,  # exp(-C(150,4)/365^3)
            expected_true=0.7353708760274124,  # exact no-quad-collision prob
            approx_tol=0.08,
        ),
    ],
    invalid_param_cases=[
        {"n": 2, "d": 365, "k": 3, "op": "eq", "c": 0},  # n < k
        {"n": 10, "d": 1, "k": 2, "op": "eq", "c": 0},  # d < 2
    ],
)


# ---------------------------------------------------------------------------
# S04-G09: Discrete Uniform Outcomes & Conditional Single-Success Trial Position
# ---------------------------------------------------------------------------

S04_G09_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["du_mode", "m", "n", "op"],
    "properties": {
        "du_mode": {
            "type": "string",
            "enum": ["direct", "cond_bernoulli"],
            "description": "Discrete uniform generation mode (symbol: du_mode).",
        },
        "m": {
            "type": "integer",
            "description": "Lower support endpoint (must be 1 for cond_bernoulli) (symbol: m).",
        },
        "n": {
            "type": "integer",
            "description": "Upper support endpoint (or trial count for cond_bernoulli) (symbol: n).",
        },
        "p": {
            "type": ["number", "null"],
            "exclusiveMinimum": 0.0,
            "exclusiveMaximum": 1.0,
            "description": "Per-trial success probability for cond_bernoulli (symbol: p).",
        },
        "op": {
            "type": "string",
            "enum": ["interval", "mod", "sd_band"],
            "description": "Query operator on X (symbol: op).",
        },
        "a": {
            "type": ["integer", "null"],
            "description": "Lower interval bound for op='interval' (symbol: a).",
        },
        "b": {
            "type": ["integer", "null"],
            "description": "Upper interval bound for op='interval' (symbol: b).",
        },
        "mod_m": {
            "type": ["integer", "null"],
            "minimum": 2,
            "description": "Modulus M >= 2 for op='mod' (symbol: M).",
        },
        "r": {
            "type": ["integer", "null"],
            "minimum": 0,
            "description": "Residue 0 <= r < M for op='mod' (symbol: r).",
        },
        "kappa": {
            "type": ["number", "null"],
            "exclusiveMinimum": 0.0,
            "description": "Standard deviation multiplier for op='sd_band' (symbol: kappa).",
        },
    },
}


def validate_s04_g09(params: dict[str, Any]) -> None:
    du_mode = params["du_mode"]
    m, n, op = params["m"], params["n"], params["op"]

    if du_mode == "direct":
        if m > n:
            raise ValueError(f"m ({m}) must be <= n ({n})")
    else:
        if m != 1 or n < 2:
            raise ValueError("cond_bernoulli requires m=1 and n >= 2")
        if params.get("p") is None:
            raise ValueError("p is required for du_mode='cond_bernoulli'")

    if op == "interval":
        a, b = params.get("a"), params.get("b")
        if a is None or b is None or not (m <= a <= b <= n):
            raise ValueError(f"a, b must satisfy {m} <= a <= b <= {n}")
    elif op == "mod":
        mod_m, r = params.get("mod_m"), params.get("r")
        if mod_m is None or r is None or not (0 <= r < mod_m):
            raise ValueError("mod_m >= 2 and 0 <= r < mod_m are required for op='mod'")
    elif op == "sd_band":
        if params.get("kappa") is None:
            raise ValueError("kappa > 0 is required for op='sd_band'")


def batch_s04_g09(
    params: dict[str, Any], batch_size: int, rng: np.random.Generator
) -> tuple[int, int]:
    du_mode = params["du_mode"]
    m = int(params["m"])
    n = int(params["n"])
    op = params["op"]

    if du_mode == "direct":
        x = rng.integers(m, n + 1, size=batch_size)
        valid = batch_size
    else:
        p = float(params["p"])
        trials = rng.random((batch_size, n)) < p
        mask = trials.sum(axis=1) == 1
        valid = int(mask.sum())
        if valid == 0:
            return 0, 0
        x = np.argmax(trials[mask], axis=1) + 1

    if op == "interval":
        hits = int(compare_op(x, "between_cc", params["a"], params["b"]).sum())
    elif op == "mod":
        hits = int(((x % int(params["mod_m"])) == int(params["r"])).sum())
    else:  # sd_band
        mu = 0.5 * (m + n)
        sigma = math.sqrt((n - m) * (n - m + 2) / 12.0)
        kappa = float(params["kappa"])
        hits = int((np.abs(x - mu) <= kappa * sigma).sum())

    return hits, valid


S04_G09_SPEC = SimulatorSpec(
    gen_id="S04-G09",
    section=4,
    title="Discrete Uniform Outcomes & Conditional Single-Success Trial Position",
    verification_mode="Exact",
    param_schema=S04_G09_SCHEMA,
    validate_fn=validate_s04_g09,
    batch_fn=batch_s04_g09,
    method_flags=["conditional"],
    anchor_tests=[
        AnchorCase(
            name="worked_sec4_7_cond_bern_mod",
            params={"du_mode": "cond_bernoulli", "m": 1, "n": 10, "p": 0.15, "op": "mod", "mod_m": 3, "r": 0},
            expected=0.3,  # |{3, 6, 9}| / 10
        ),
        AnchorCase(
            name="direct_interval",
            params={"du_mode": "direct", "m": 0, "n": 36, "op": "interval", "a": 1, "b": 18},
            expected=0.4864864864864865,  # 18 / 37
        ),
        AnchorCase(
            name="direct_sd_band",
            params={"du_mode": "direct", "m": 1, "n": 12, "op": "sd_band", "kappa": 1.0},
            expected=0.5,  # 6 / 12
        ),
    ],
    invalid_param_cases=[
        {"du_mode": "cond_bernoulli", "m": 2, "n": 10, "p": 0.2, "op": "mod", "mod_m": 3, "r": 0},  # m != 1
        {"du_mode": "direct", "m": 1, "n": 6, "op": "interval", "a": 2, "b": 8},  # b > n
    ],
)


SPECS: list[SimulatorSpec] = [
    S04_G01_SPEC,
    S04_G02_SPEC,
    S04_G03_SPEC,
    S04_G04_SPEC,
    S04_G05_SPEC,
    S04_G06_SPEC,
    S04_G07_SPEC,
    S04_G08_SPEC,
    S04_G09_SPEC,
]
