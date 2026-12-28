"""Monte Carlo simulators for Section 08: Stochastic Processes (S08-G01..S08-G09).

Implements primitive random experiments for discrete-time Markov chains
(m-step transitions, path-subset & Markov-property queries, absorbing chains,
stationary distributions via burn-in) and homogeneous / spatial Poisson
processes (interval counts & parity, n-th nearest neighbor in R^d, thinning &
superposition, waiting times & conditional order statistics, inspection paradox).
"""

from __future__ import annotations

import math
from collections import deque
from typing import Any

import numpy as np

from simulations.base import (
    AnchorCase,
    SimulatorSpec,
    sample_categorical_batch,
    sample_markov_chain_steps,
)

# ---------------------------------------------------------------------------
# Shared Validation Helpers
# ---------------------------------------------------------------------------


def _validate_prob_vector(vec: Any, length: int, name: str) -> None:
    if not isinstance(vec, list) or len(vec) != length:
        raise ValueError(f"{name} must be a list of length {length}")
    total = 0.0
    for idx, val in enumerate(vec):
        if not isinstance(val, (int, float)) or isinstance(val, bool):
            raise ValueError(f"{name}[{idx}] must be numeric")
        if not math.isfinite(val) or val < 0.0:
            raise ValueError(f"{name}[{idx}] must be >= 0 (got {val})")
        total += float(val)
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f"{name} must sum to 1.0 (got {total})")


def _validate_stochastic_matrix(mat: Any, k: int, name: str = "P") -> None:
    if not isinstance(mat, list) or len(mat) != k:
        raise ValueError(f"{name} must be a {k}x{k} list of lists")
    for r_idx, row in enumerate(mat):
        _validate_prob_vector(row, k, f"{name}[{r_idx}]")


def _validate_state_subset(
    subset: Any, k: int, name: str, allow_full: bool = False
) -> set[int]:
    if not isinstance(subset, list) or len(subset) == 0:
        raise ValueError(f"{name} must be a non-empty list of 1-indexed states")
    seen: set[int] = set()
    for val in subset:
        if not isinstance(val, int) or isinstance(val, bool) or val < 1 or val > k:
            raise ValueError(f"{name} contains invalid state {val!r}; expected 1..{k}")
        if val in seen:
            raise ValueError(f"{name} contains duplicate state {val}")
        seen.add(val)
    if not allow_full and len(seen) >= k:
        raise ValueError(f"{name} must be a proper subset of {{1, ..., {k}}}")
    return seen


# ---------------------------------------------------------------------------
# S08-G01: Finite-State Discrete-Time Markov Chain m-Step Transition
# ---------------------------------------------------------------------------

S08_G01_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["num_states", "model_type", "mu", "m", "target_states"],
    "properties": {
        "num_states": {
            "type": "integer",
            "minimum": 2,
            "maximum": 50,
            "description": "Number of states in S = {1, ..., K} (symbol: K). MC-safe: 2..30.",
        },
        "model_type": {
            "type": "string",
            "enum": ["general_matrix", "running_max", "symmetric_mutation"],
            "description": "Chain transition structure (symbol: model_type).",
        },
        "trans_matrix": {
            "type": ["array", "null"],
            "items": {"type": "array", "items": {"type": "number", "minimum": 0.0, "maximum": 1.0}},
            "description": "KxK stochastic transition matrix when model_type='general_matrix' (symbol: P).",
        },
        "alpha": {
            "type": ["number", "null"],
            "exclusiveMinimum": 0.0,
            "exclusiveMaximum": 1.0,
            "description": "Mutation probability in (0, 1) when model_type='symmetric_mutation' (symbol: alpha). MC-safe: 0.05..0.90.",
        },
        "mu": {
            "type": "array",
            "items": {"type": "number", "minimum": 0.0, "maximum": 1.0},
            "description": "Length-K initial probability vector on S={1..K} (symbol: mu).",
        },
        "m": {
            "type": "integer",
            "minimum": 1,
            "maximum": 200,
            "description": "Number of discrete transition steps (symbol: m). MC-safe: 1..25.",
        },
        "target_states": {
            "type": "array",
            "items": {"type": "integer", "minimum": 1},
            "description": "Non-empty proper subset of 1-indexed target states in {1, ..., K} (symbol: A).",
        },
    },
}


def validate_s08_g01(params: dict[str, Any]) -> None:
    k = params["num_states"]
    model_type = params["model_type"]
    _validate_prob_vector(params["mu"], k, "mu")
    _validate_state_subset(params["target_states"], k, "target_states", allow_full=False)

    if model_type == "general_matrix":
        if params.get("trans_matrix") is None:
            raise ValueError("trans_matrix is required when model_type='general_matrix'")
        _validate_stochastic_matrix(params["trans_matrix"], k, "trans_matrix")
    elif model_type == "symmetric_mutation":
        alpha = params.get("alpha")
        if alpha is None or not (0.0 < float(alpha) < 1.0):
            raise ValueError("alpha in (0, 1) is required when model_type='symmetric_mutation'")


def batch_s08_g01(
    params: dict[str, Any], batch_size: int, rng: np.random.Generator
) -> tuple[int, int]:
    k = params["num_states"]
    model_type = params["model_type"]
    m = params["m"]
    mu = params["mu"]

    states = sample_categorical_batch(mu, batch_size, rng)

    if model_type == "running_max":
        for _ in range(m):
            z = rng.integers(0, k, size=batch_size, dtype=np.int64)
            states = np.maximum(states, z)
    else:
        if model_type == "symmetric_mutation":
            alpha = float(params["alpha"])
            off = alpha / (k - 1.0)
            p_mat = np.full((k, k), off, dtype=np.float64)
            np.fill_diagonal(p_mat, 1.0 - alpha)
        else:
            p_mat = np.asarray(params["trans_matrix"], dtype=np.float64)
        states = sample_markov_chain_steps(p_mat, states, m, rng)

    a_mask = np.zeros(k, dtype=bool)
    a_mask[np.asarray(params["target_states"], dtype=np.int64) - 1] = True
    hits = int(a_mask[states].sum())
    return hits, batch_size


S08_G01_SPEC = SimulatorSpec(
    gen_id="S08-G01",
    section=8,
    title="Finite-State Discrete-Time Markov Chain m-Step Transition & Distribution",
    verification_mode="Exact",
    param_schema=S08_G01_SCHEMA,
    validate_fn=validate_s08_g01,
    batch_fn=batch_s08_g01,
    method_flags=[],
    anchor_tests=[
        AnchorCase(
            name="example_8_4_general_matrix",
            params={
                "num_states": 3,
                "model_type": "general_matrix",
                "trans_matrix": [[0.0, 0.5, 0.5], [0.25, 0.25, 0.5], [0.5, 0.5, 0.0]],
                "mu": [1.0, 0.0, 0.0],
                "m": 3,
                "target_states": [2],
            },
            expected=0.40625,  # 13/32
        ),
        AnchorCase(
            name="booklet_q218_running_max_die",
            params={
                "num_states": 6,
                "model_type": "running_max",
                "mu": [1.0 / 6.0] * 6,
                "m": 2,
                "target_states": [5, 6],
            },
            expected=0.7037037037037037,  # 1 - (4/6)^3 = 19/27
        ),
        AnchorCase(
            name="symmetric_mutation_4state",
            params={
                "num_states": 4,
                "model_type": "symmetric_mutation",
                "alpha": 0.3,
                "mu": [1.0, 0.0, 0.0, 0.0],
                "m": 3,
                "target_states": [1],
            },
            expected=0.412,  # 1/4 + (3/4)*(1 - 0.3*4/3)^3 = 0.25 + 0.75*0.216
        ),
    ],
    invalid_param_cases=[
        {
            "num_states": 2,
            "model_type": "general_matrix",
            "trans_matrix": [[0.5, 0.4], [0.3, 0.7]],
            "mu": [1.0, 0.0],
            "m": 2,
            "target_states": [1],
        },
        {
            "num_states": 3,
            "model_type": "symmetric_mutation",
            "alpha": None,
            "mu": [1.0, 0.0, 0.0],
            "m": 2,
            "target_states": [1],
        },
    ],
)


# ---------------------------------------------------------------------------
# S08-G02: Multi-Step Markov Chain Path-Subset & Markov-Property Queries
# ---------------------------------------------------------------------------

S08_G02_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["num_states", "trans_matrix", "mu_0", "n_0", "cond_mode", "m", "b_seq"],
    "properties": {
        "num_states": {
            "type": "integer",
            "minimum": 2,
            "maximum": 20,
            "description": "Number of states in S = {1, ..., K} (symbol: K). MC-safe: 2..10.",
        },
        "trans_matrix": {
            "type": "array",
            "items": {"type": "array", "items": {"type": "number", "minimum": 0.0, "maximum": 1.0}},
            "description": "KxK stochastic transition matrix (symbol: P).",
        },
        "mu_0": {
            "type": "array",
            "items": {"type": "number", "minimum": 0.0, "maximum": 1.0},
            "description": "Length-K initial distribution at time 0 (symbol: mu_0).",
        },
        "n_0": {
            "type": "integer",
            "minimum": 0,
            "maximum": 20,
            "description": "Index of present observation time (symbol: n_0). MC-safe: 0..5.",
        },
        "cond_mode": {
            "type": "string",
            "enum": ["fixed_history", "initial_subset"],
            "description": "Conditioning type: fixed past trajectory or initial subset X_0 in B_0 (symbol: cond_mode).",
        },
        "hist": {
            "type": ["array", "null"],
            "items": {"type": "integer", "minimum": 1},
            "description": "Length-(n_0+1) observed 1-indexed state trajectory when cond_mode='fixed_history' (symbol: hist).",
        },
        "b_0": {
            "type": ["array", "null"],
            "items": {"type": "integer", "minimum": 1},
            "description": "Non-empty 1-indexed initial allowed subset when cond_mode='initial_subset' (symbol: B_0).",
        },
        "m": {
            "type": "integer",
            "minimum": 1,
            "maximum": 20,
            "description": "Number of constrained future steps (symbol: m). MC-safe: 1..8.",
        },
        "b_seq": {
            "type": "array",
            "items": {"type": "array", "items": {"type": "integer", "minimum": 0, "maximum": 1}},
            "description": "m x K binary mask matrix where row k indicates allowed states B_{k+1} (symbol: B_seq).",
        },
    },
}


def validate_s08_g02(params: dict[str, Any]) -> None:
    k = params["num_states"]
    n_0 = params["n_0"]
    m = params["m"]
    cond_mode = params["cond_mode"]

    _validate_stochastic_matrix(params["trans_matrix"], k, "trans_matrix")
    _validate_prob_vector(params["mu_0"], k, "mu_0")

    b_seq = params["b_seq"]
    if not isinstance(b_seq, list) or len(b_seq) != m:
        raise ValueError(f"b_seq must be an {m}x{k} binary matrix")
    for r_idx, row in enumerate(b_seq):
        if not isinstance(row, list) or len(row) != k:
            raise ValueError(f"b_seq[{r_idx}] must have length {k}")
        if any(v not in (0, 1) or isinstance(v, bool) for v in row):
            raise ValueError(f"b_seq[{r_idx}] entries must be 0 or 1")
        if sum(row) == 0:
            raise ValueError(f"b_seq[{r_idx}] must allow at least one state")

    if cond_mode == "fixed_history":
        hist = params.get("hist")
        if not isinstance(hist, list) or len(hist) != n_0 + 1:
            raise ValueError(f"hist must be a list of length n_0 + 1 = {n_0 + 1}")
        for idx, s in enumerate(hist):
            if not isinstance(s, int) or isinstance(s, bool) or s < 1 or s > k:
                raise ValueError(f"hist[{idx}]={s!r} out of range 1..{k}")
        p_hist = float(params["mu_0"][hist[0] - 1])
        for t in range(n_0):
            p_hist *= float(params["trans_matrix"][hist[t] - 1][hist[t + 1] - 1])
        if p_hist <= 0.0:
            raise ValueError("Conditioning history hist has zero probability under mu_0 and trans_matrix")
    else:
        b_0 = params.get("b_0")
        b0_set = _validate_state_subset(b_0, k, "b_0", allow_full=True)
        prob_b0 = sum(float(params["mu_0"][s - 1]) for s in b0_set)
        if prob_b0 <= 0.0:
            raise ValueError("Initial subset b_0 has zero probability under mu_0")


def batch_s08_g02(
    params: dict[str, Any], batch_size: int, rng: np.random.Generator
) -> tuple[int, int]:
    k = params["num_states"]
    p_mat = np.asarray(params["trans_matrix"], dtype=np.float64)
    mu_0 = params["mu_0"]
    n_0 = params["n_0"]
    cond_mode = params["cond_mode"]
    m = params["m"]
    b_seq_mask = np.asarray(params["b_seq"], dtype=bool)

    if cond_mode == "initial_subset":
        states = sample_categorical_batch(mu_0, batch_size, rng)
        b0_mask = np.zeros(k, dtype=bool)
        b0_mask[np.asarray(params["b_0"], dtype=np.int64) - 1] = True
        valid_mask = b0_mask[states]
        if n_0 > 0:
            states = sample_markov_chain_steps(p_mat, states, n_0, rng)
        in_target = valid_mask.copy()
        for step in range(m):
            states = sample_markov_chain_steps(p_mat, states, 1, rng)
            in_target &= b_seq_mask[step, states]
        return int(in_target.sum()), int(valid_mask.sum())

    # fixed_history
    hist = params["hist"]
    p_hist = float(mu_0[hist[0] - 1])
    for t in range(n_0):
        p_hist *= float(p_mat[hist[t] - 1, hist[t + 1] - 1])

    if n_0 >= 1 and p_hist >= 0.02:
        states = sample_categorical_batch(mu_0, batch_size, rng)
        valid_mask = states == (hist[0] - 1)
        for t in range(1, n_0 + 1):
            states = sample_markov_chain_steps(p_mat, states, 1, rng)
            valid_mask &= states == (hist[t] - 1)
        in_target = valid_mask.copy()
        for step in range(m):
            states = sample_markov_chain_steps(p_mat, states, 1, rng)
            in_target &= b_seq_mask[step, states]
        return int(in_target.sum()), int(valid_mask.sum())

    # Rare/deep past history or n_0 == 0: start at X_{n_0} = hist[-1] (Markov property)
    states = np.full(batch_size, hist[-1] - 1, dtype=np.int64)
    in_target = np.ones(batch_size, dtype=bool)
    for step in range(m):
        states = sample_markov_chain_steps(p_mat, states, 1, rng)
        in_target &= b_seq_mask[step, states]
    return int(in_target.sum()), batch_size


S08_G02_SPEC = SimulatorSpec(
    gen_id="S08-G02",
    section=8,
    title="Multi-Step Markov Chain Path-Subset, State-Avoidance & Markov-Property Queries",
    verification_mode="Exact",
    param_schema=S08_G02_SCHEMA,
    validate_fn=validate_s08_g02,
    batch_fn=batch_s08_g02,
    method_flags=["conditional"],
    anchor_tests=[
        AnchorCase(
            name="booklet_q220a_emmett_long_history",
            params={
                "num_states": 3,
                "trans_matrix": [
                    [1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0],
                    [0.5, 1.0 / 3.0, 1.0 / 6.0],
                    [0.4, 0.5, 0.1],
                ],
                "mu_0": [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
                "n_0": 5,
                "cond_mode": "fixed_history",
                "hist": [2, 2, 2, 2, 2, 2],
                "m": 1,
                "b_seq": [[1, 0, 1]],
            },
            expected=0.6666666666666666,  # 2/3
        ),
        AnchorCase(
            name="booklet_q220b_emmett_2day_avoidance",
            params={
                "num_states": 3,
                "trans_matrix": [
                    [1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0],
                    [0.5, 1.0 / 3.0, 1.0 / 6.0],
                    [0.4, 0.5, 0.1],
                ],
                "mu_0": [0.0, 1.0, 0.0],
                "n_0": 0,
                "cond_mode": "fixed_history",
                "hist": [2],
                "m": 2,
                "b_seq": [[1, 0, 1], [1, 0, 1]],
            },
            expected=0.25,
        ),
        AnchorCase(
            name="booklet_q222_vacation_initial_subset",
            params={
                "num_states": 3,
                "trans_matrix": [
                    [0.20, 0.30, 0.50],
                    [0.32, 0.15, 0.53],
                    [0.60, 0.13, 0.27],
                ],
                "mu_0": [0.4, 0.4, 0.2],
                "n_0": 0,
                "cond_mode": "initial_subset",
                "b_0": [1, 2],
                "m": 2,
                "b_seq": [[1, 1, 0], [1, 1, 0]],
            },
            expected=0.23575,
        ),
        AnchorCase(
            name="fixed_history_rejection_n0_1",
            params={
                "num_states": 3,
                "trans_matrix": [[0.5, 0.5, 0.0], [0.2, 0.5, 0.3], [0.0, 0.4, 0.6]],
                "mu_0": [0.6, 0.4, 0.0],
                "n_0": 1,
                "cond_mode": "fixed_history",
                "hist": [1, 2],
                "m": 2,
                "b_seq": [[0, 1, 1], [0, 0, 1]],
            },
            expected=0.33,  # P_{22}*P_{23} + P_{23}*P_{33} = 0.15 + 0.18
        ),
    ],
    invalid_param_cases=[
        {
            "num_states": 2,
            "trans_matrix": [[0.5, 0.5], [0.5, 0.5]],
            "mu_0": [1.0, 0.0],
            "n_0": 1,
            "cond_mode": "fixed_history",
            "hist": [2, 1],  # mu_0[2-1] == 0 -> zero probability
            "m": 1,
            "b_seq": [[1, 0]],
        },
        {
            "num_states": 2,
            "trans_matrix": [[0.5, 0.5], [0.5, 0.5]],
            "mu_0": [1.0, 0.0],
            "n_0": 0,
            "cond_mode": "initial_subset",
            "b_0": [2],  # zero probability under mu_0
            "m": 1,
            "b_seq": [[1, 1]],
        },
    ],
)


# ---------------------------------------------------------------------------
# S08-G03: Absorbing Markov Chain Hitting, Absorption & Never-Entering
# ---------------------------------------------------------------------------

S08_G03_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["num_states", "trans_matrix", "mu", "hit_states", "forbid_states"],
    "properties": {
        "num_states": {
            "type": "integer",
            "minimum": 2,
            "maximum": 30,
            "description": "Number of states in S = {1, ..., K} (symbol: K). MC-safe: 3..20.",
        },
        "trans_matrix": {
            "type": "array",
            "items": {"type": "array", "items": {"type": "number", "minimum": 0.0, "maximum": 1.0}},
            "description": "KxK stochastic transition matrix (symbol: P).",
        },
        "mu": {
            "type": "array",
            "items": {"type": "number", "minimum": 0.0, "maximum": 1.0},
            "description": "Length-K initial probability vector (symbol: mu).",
        },
        "hit_states": {
            "type": "array",
            "items": {"type": "integer", "minimum": 1},
            "description": "Non-empty 1-indexed target hitting state set H (symbol: H).",
        },
        "forbid_states": {
            "type": "array",
            "items": {"type": "integer", "minimum": 1},
            "description": "Non-empty 1-indexed forbidden/competing state set F disjoint from H (symbol: F).",
        },
        "max_steps": {
            "type": ["integer", "null"],
            "minimum": 100,
            "maximum": 20000,
            "description": "Maximum trajectory horizon N_max before truncation (default: 5000).",
        },
    },
}


def validate_s08_g03(params: dict[str, Any]) -> None:
    k = params["num_states"]
    _validate_stochastic_matrix(params["trans_matrix"], k, "trans_matrix")
    _validate_prob_vector(params["mu"], k, "mu")
    h_set = _validate_state_subset(params["hit_states"], k, "hit_states", allow_full=False)
    f_set = _validate_state_subset(params["forbid_states"], k, "forbid_states", allow_full=False)
    if not h_set.isdisjoint(f_set):
        raise ValueError("hit_states and forbid_states must be disjoint")

    # Verify every transient state in U = S \ (H | F) can reach H | F
    stop_set = h_set | f_set
    p_mat = params["trans_matrix"]
    rev_adj: list[list[int]] = [[] for _ in range(k + 1)]
    for i in range(1, k + 1):
        for j in range(1, k + 1):
            if p_mat[i - 1][j - 1] > 0.0:
                rev_adj[j].append(i)
    reachable_to_stop = set(stop_set)
    queue: deque[int] = deque(stop_set)
    while queue:
        cur = queue.popleft()
        for prev in rev_adj[cur]:
            if prev not in reachable_to_stop:
                reachable_to_stop.add(prev)
                queue.append(prev)
    for idx, prob in enumerate(params["mu"], start=1):
        if prob > 0.0 and idx not in reachable_to_stop:
            raise ValueError(f"Initial state {idx} cannot reach hit_states union forbid_states")


def batch_s08_g03(
    params: dict[str, Any], batch_size: int, rng: np.random.Generator
) -> tuple[int, int, int]:
    k = params["num_states"]
    p_mat = np.asarray(params["trans_matrix"], dtype=np.float64)
    cdfs = np.cumsum(p_mat, axis=1)
    cdfs[:, -1] = 1.0

    states = sample_categorical_batch(params["mu"], batch_size, rng)

    is_h = np.zeros(k, dtype=bool)
    is_h[np.asarray(params["hit_states"], dtype=np.int64) - 1] = True
    is_f = np.zeros(k, dtype=bool)
    is_f[np.asarray(params["forbid_states"], dtype=np.int64) - 1] = True

    done = is_h[states] | is_f[states]
    active_idx = np.flatnonzero(~done)

    max_steps = params.get("max_steps") or 5000
    for _ in range(max_steps):
        if active_idx.size == 0:
            break
        cur = states[active_idx]
        u = rng.random(size=active_idx.size)[:, None]
        nxt = (u >= cdfs[cur]).sum(axis=1).astype(np.int64)
        states[active_idx] = nxt
        newly_done = is_h[nxt] | is_f[nxt]
        active_idx = active_idx[~newly_done]

    truncated = int(active_idx.size)
    valid = batch_size - truncated
    hits = int(is_h[states].sum())
    return hits, valid, truncated


S08_G03_SPEC = SimulatorSpec(
    gen_id="S08-G03",
    section=8,
    title="Absorbing Markov Chain Hitting, Absorption & Never-Entering Probabilities",
    verification_mode="Exact",
    param_schema=S08_G03_SCHEMA,
    validate_fn=validate_s08_g03,
    batch_fn=batch_s08_g03,
    method_flags=["infinite_horizon"],
    anchor_tests=[
        AnchorCase(
            name="booklet_q217_absorbing_chain",
            params={
                "num_states": 3,
                "trans_matrix": [
                    [0.5, 0.25, 0.25],
                    [2.0 / 3.0, 1.0 / 3.0, 0.0],
                    [0.0, 0.0, 1.0],
                ],
                "mu": [1.0, 0.0, 0.0],
                "hit_states": [3],
                "forbid_states": [2],
            },
            expected=0.5,
        ),
        AnchorCase(
            name="gamblers_ruin_4state",
            params={
                "num_states": 4,
                "trans_matrix": [
                    [1.0, 0.0, 0.0, 0.0],
                    [0.6, 0.0, 0.4, 0.0],
                    [0.0, 0.6, 0.0, 0.4],
                    [0.0, 0.0, 0.0, 1.0],
                ],
                "mu": [0.0, 1.0, 0.0, 0.0],
                "hit_states": [4],
                "forbid_states": [1],
            },
            expected=0.2105263157894737,  # (1 - 1.5) / (1 - 1.5^3) = 4/19
        ),
    ],
    invalid_param_cases=[
        {
            "num_states": 3,
            "trans_matrix": [[0.5, 0.5, 0.0], [0.5, 0.5, 0.0], [0.0, 0.0, 1.0]],
            "mu": [1.0, 0.0, 0.0],
            "hit_states": [2],
            "forbid_states": [2],  # Not disjoint
        },
        {
            "num_states": 3,
            "trans_matrix": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            "mu": [1.0, 0.0, 0.0],
            "hit_states": [3],
            "forbid_states": [2],  # State 1 cannot reach H | F
        },
    ],
)


# ---------------------------------------------------------------------------
# S08-G04: Regular Markov Chain Stationary Distribution & PageRank
# ---------------------------------------------------------------------------

S08_G04_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["num_states", "chain_type", "target_states"],
    "properties": {
        "num_states": {
            "type": "integer",
            "minimum": 2,
            "maximum": 30,
            "description": "Number of states in S = {1, ..., K} (symbol: K). MC-safe: 2..15.",
        },
        "chain_type": {
            "type": "string",
            "enum": ["general", "two_state", "symmetric_N", "pagerank_graph"],
            "description": "Regular Markov chain parameterization (symbol: chain_type).",
        },
        "trans_matrix": {
            "type": ["array", "null"],
            "items": {"type": "array", "items": {"type": "number", "minimum": 0.0, "maximum": 1.0}},
            "description": "KxK regular stochastic matrix when chain_type='general' (symbol: P).",
        },
        "a": {
            "type": ["number", "null"],
            "exclusiveMinimum": 0.0,
            "exclusiveMaximum": 1.0,
            "description": "Transition probability P_{12} in (0, 1) when chain_type='two_state' (symbol: a).",
        },
        "b": {
            "type": ["number", "null"],
            "exclusiveMinimum": 0.0,
            "exclusiveMaximum": 1.0,
            "description": "Transition probability P_{21} in (0, 1) when chain_type='two_state' (symbol: b).",
        },
        "alpha": {
            "type": ["number", "null"],
            "exclusiveMinimum": 0.0,
            "exclusiveMaximum": 1.0,
            "description": "Symmetric mutation probability in (0, 1) when chain_type='symmetric_N' (symbol: alpha).",
        },
        "weight_matrix": {
            "type": ["array", "null"],
            "items": {"type": "array", "items": {"type": "number", "minimum": 0.0}},
            "description": "KxK non-negative directed hyperlink weight matrix with positive row sums when chain_type='pagerank_graph' (symbol: W).",
        },
        "damping": {
            "type": ["number", "null"],
            "exclusiveMinimum": 0.0,
            "maximum": 1.0,
            "description": "Optional PageRank damping factor in (0, 1] (default 1.0: pure random surfer).",
        },
        "target_states": {
            "type": "array",
            "items": {"type": "integer", "minimum": 1},
            "description": "Non-empty proper subset of 1-indexed target states in {1, ..., K} (symbol: T).",
        },
        "burn_in": {
            "type": ["integer", "null"],
            "minimum": 50,
            "maximum": 5000,
            "description": "Number of burn-in transitions from deterministic initial state 1 (default: 300).",
        },
    },
}


def validate_s08_g04(params: dict[str, Any]) -> None:
    k = params["num_states"]
    chain_type = params["chain_type"]
    _validate_state_subset(params["target_states"], k, "target_states", allow_full=False)

    if chain_type == "general":
        if params.get("trans_matrix") is None:
            raise ValueError("trans_matrix is required when chain_type='general'")
        _validate_stochastic_matrix(params["trans_matrix"], k, "trans_matrix")
    elif chain_type == "two_state":
        if k != 2:
            raise ValueError("num_states must be 2 when chain_type='two_state'")
        a, b = params.get("a"), params.get("b")
        if a is None or b is None or not (0.0 < float(a) < 1.0) or not (0.0 < float(b) < 1.0):
            raise ValueError("a and b in (0, 1) are required when chain_type='two_state'")
    elif chain_type == "symmetric_N":
        alpha = params.get("alpha")
        if alpha is None or not (0.0 < float(alpha) < 1.0):
            raise ValueError("alpha in (0, 1) is required when chain_type='symmetric_N'")
    elif chain_type == "pagerank_graph":
        w = params.get("weight_matrix")
        if not isinstance(w, list) or len(w) != k:
            raise ValueError(f"weight_matrix must be a {k}x{k} matrix when chain_type='pagerank_graph'")
        for r_idx, row in enumerate(w):
            if not isinstance(row, list) or len(row) != k:
                raise ValueError(f"weight_matrix[{r_idx}] must have length {k}")
            if any(not isinstance(x, (int, float)) or isinstance(x, bool) or x < 0.0 for x in row):
                raise ValueError(f"weight_matrix[{r_idx}] entries must be >= 0")
            if sum(float(x) for x in row) <= 0.0:
                raise ValueError(f"weight_matrix[{r_idx}] must have positive out-degree (row sum > 0)")


def batch_s08_g04(
    params: dict[str, Any], batch_size: int, rng: np.random.Generator
) -> tuple[int, int]:
    k = params["num_states"]
    chain_type = params["chain_type"]
    burn_in = params.get("burn_in") or 300

    if chain_type == "general":
        p_mat = np.asarray(params["trans_matrix"], dtype=np.float64)
    elif chain_type == "two_state":
        a = float(params["a"])
        b = float(params["b"])
        p_mat = np.array([[1.0 - a, a], [b, 1.0 - b]], dtype=np.float64)
    elif chain_type == "symmetric_N":
        alpha = float(params["alpha"])
        off = alpha / (k - 1.0)
        p_mat = np.full((k, k), off, dtype=np.float64)
        np.fill_diagonal(p_mat, 1.0 - alpha)
    else:
        w = np.asarray(params["weight_matrix"], dtype=np.float64)
        row_sums = w.sum(axis=1, keepdims=True)
        p_mat = w / row_sums
        damping = params.get("damping")
        if damping is not None and float(damping) < 1.0:
            d_val = float(damping)
            p_mat = d_val * p_mat + (1.0 - d_val) / k

    init_states = np.zeros(batch_size, dtype=np.int64)
    final_states = sample_markov_chain_steps(p_mat, init_states, burn_in, rng)

    t_mask = np.zeros(k, dtype=bool)
    t_mask[np.asarray(params["target_states"], dtype=np.int64) - 1] = True
    hits = int(t_mask[final_states].sum())
    return hits, batch_size


S08_G04_SPEC = SimulatorSpec(
    gen_id="S08-G04",
    section=8,
    title="Regular Markov Chain Stationary Distribution & Symmetric / PageRank Chains",
    verification_mode="Exact",
    param_schema=S08_G04_SCHEMA,
    validate_fn=validate_s08_g04,
    batch_fn=batch_s08_g04,
    method_flags=["burn_in"],
    anchor_tests=[
        AnchorCase(
            name="example_8_8_general_stationary",
            params={
                "num_states": 3,
                "chain_type": "general",
                "trans_matrix": [[0.5, 0.4, 0.1], [0.2, 0.4, 0.4], [0.1, 0.3, 0.6]],
                "target_states": [1],
            },
            expected=0.22641509433962265,  # 12/53
        ),
        AnchorCase(
            name="booklet_q219_trout_two_state",
            params={
                "num_states": 2,
                "chain_type": "two_state",
                "a": 1.0 / 11.0,
                "b": 8.0 / 9.0,
                "target_states": [2],
            },
            expected=0.09278350515463918,  # 9/97
        ),
        AnchorCase(
            name="booklet_q223_another_vacation_two_state",
            params={
                "num_states": 2,
                "chain_type": "two_state",
                "a": 0.70,
                "b": 0.58,
                "target_states": [2],
            },
            expected=0.546875,  # 35/64
        ),
        AnchorCase(
            name="symmetric_N_5state",
            params={
                "num_states": 5,
                "chain_type": "symmetric_N",
                "alpha": 0.4,
                "target_states": [1, 2],
            },
            expected=0.4,  # 2/5
        ),
        AnchorCase(
            name="pagerank_graph_3node",
            params={
                "num_states": 3,
                "chain_type": "pagerank_graph",
                "weight_matrix": [[0.0, 1.0, 1.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0]],
                "target_states": [1],
            },
            expected=0.4444444444444444,  # 4/9
        ),
    ],
    invalid_param_cases=[
        {
            "num_states": 3,
            "chain_type": "two_state",  # num_states must be 2
            "a": 0.4,
            "b": 0.5,
            "target_states": [1],
        },
        {
            "num_states": 2,
            "chain_type": "pagerank_graph",
            "weight_matrix": [[0.0, 0.0], [1.0, 0.0]],  # Row 0 has zero sum
            "target_states": [1],
        },
    ],
)


# ---------------------------------------------------------------------------
# S08-G05: Homogeneous Poisson Process Interval Counts, Increments & Parity
# ---------------------------------------------------------------------------

S08_G05_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["r", "q", "t_vec", "k_hist", "query_mode"],
    "properties": {
        "r": {
            "type": "number",
            "exclusiveMinimum": 0.0,
            "description": "Base arrival/defect intensity per unit time or length (symbol: r). MC-safe: 0.01..10.",
        },
        "v": {
            "type": ["number", "null"],
            "exclusiveMinimum": 0.0,
            "description": "Speed/scaling multiplier so effective rate lambda = r*v (default 1.0, symbol: v).",
        },
        "q": {
            "type": "integer",
            "minimum": 1,
            "maximum": 10,
            "description": "Number of disjoint future observation intervals (symbol: q). MC-safe: 1..3.",
        },
        "t_vec": {
            "type": "array",
            "items": {"type": "number", "minimum": 0.0},
            "description": "Strictly increasing times [t_0, t_1, ..., t_q] with t_0 >= 0 (symbol: t_vec).",
        },
        "k_hist": {
            "type": "integer",
            "minimum": 0,
            "maximum": 10,
            "description": "Number of historical conditioning checkpoints (symbol: k_hist). MC-safe: 0..2.",
        },
        "s_vec": {
            "type": ["array", "null"],
            "items": {"type": "number", "exclusiveMinimum": 0.0},
            "description": "Strictly increasing checkpoint times 0 < s_1 < ... < s_{k_hist} <= t_0 (symbol: s_vec).",
        },
        "m_vec": {
            "type": ["array", "null"],
            "items": {"type": "integer", "minimum": 0},
            "description": "Non-decreasing observed counts at s_vec when k_hist >= 1 (symbol: m_vec).",
        },
        "query_mode": {
            "type": "string",
            "enum": ["interval_bounds", "parity"],
            "description": "Target query on increments Delta_j (symbol: query_mode).",
        },
        "a_vec": {
            "type": ["array", "null"],
            "items": {"type": "integer", "minimum": 0},
            "description": "Length-q integer lower bounds for interval_bounds (symbol: a_vec).",
        },
        "b_vec": {
            "type": ["array", "null"],
            "items": {"type": ["integer", "null"], "minimum": 0},
            "description": "Length-q upper bounds (null = infinity) for interval_bounds (symbol: b_vec).",
        },
        "c": {
            "type": ["integer", "null"],
            "enum": [0, 1, None],
            "description": "Parity remainder 0 (even) or 1 (odd) when query_mode='parity' and q=1 (symbol: c).",
        },
    },
}


def validate_s08_g05(params: dict[str, Any]) -> None:
    q = params["q"]
    t_vec = params["t_vec"]
    if len(t_vec) != q + 1:
        raise ValueError(f"t_vec must have length q + 1 = {q + 1}")
    for idx in range(q):
        if t_vec[idx + 1] <= t_vec[idx]:
            raise ValueError("t_vec must be strictly increasing")

    k_hist = params["k_hist"]
    if k_hist > 0:
        s_vec = params.get("s_vec")
        m_vec = params.get("m_vec")
        if not isinstance(s_vec, list) or len(s_vec) != k_hist:
            raise ValueError(f"s_vec must have length k_hist = {k_hist}")
        if not isinstance(m_vec, list) or len(m_vec) != k_hist:
            raise ValueError(f"m_vec must have length k_hist = {k_hist}")
        for idx in range(k_hist - 1):
            if s_vec[idx + 1] <= s_vec[idx]:
                raise ValueError("s_vec must be strictly increasing")
            if m_vec[idx + 1] < m_vec[idx]:
                raise ValueError("m_vec must be non-decreasing")
        if s_vec[-1] > t_vec[0]:
            raise ValueError("All checkpoint times in s_vec must be <= t_0")

    query_mode = params["query_mode"]
    if query_mode == "parity":
        if q != 1:
            raise ValueError("query_mode='parity' requires q == 1")
        if params.get("c") not in (0, 1):
            raise ValueError("c must be 0 or 1 when query_mode='parity'")
    else:
        a_vec = params.get("a_vec")
        b_vec = params.get("b_vec")
        if not isinstance(a_vec, list) or len(a_vec) != q:
            raise ValueError(f"a_vec must have length q = {q}")
        if not isinstance(b_vec, list) or len(b_vec) != q:
            raise ValueError(f"b_vec must have length q = {q}")
        for j in range(q):
            if b_vec[j] is not None and b_vec[j] < a_vec[j]:
                raise ValueError(f"b_vec[{j}] must be >= a_vec[{j}]")


def batch_s08_g05(
    params: dict[str, Any], batch_size: int, rng: np.random.Generator
) -> tuple[int, int]:
    r_val = float(params["r"])
    v_val = float(params["v"]) if params.get("v") is not None else 1.0
    lam = r_val * v_val

    t_arr = np.asarray(params["t_vec"], dtype=np.float64)
    t_max = float(t_arr[-1])
    q = params["q"]
    k_hist = params["k_hist"]

    if k_hist > 0:
        s_arr = np.asarray(params["s_vec"], dtype=np.float64)
        hist_counts = np.zeros((batch_size, k_hist), dtype=np.int64)
    else:
        s_arr = None
        hist_counts = None

    delta_counts = np.zeros((batch_size, q), dtype=np.int64)
    cur_t = np.zeros(batch_size, dtype=np.float64)
    active = np.arange(batch_size, dtype=np.int64)

    while active.size > 0:
        cur_t[active] += rng.exponential(1.0 / lam, size=active.size)
        still_in = cur_t[active] <= t_max
        if not np.any(still_in):
            break
        arr_idx = active[still_in]
        arr_t = cur_t[arr_idx]

        # Future interval bins: t_arr[j] < arr_t <= t_arr[j+1] -> bin j
        t_bins = np.searchsorted(t_arr, arr_t, side="left") - 1
        in_future = t_bins >= 0
        if np.any(in_future):
            np.add.at(delta_counts, (arr_idx[in_future], t_bins[in_future]), 1)

        if s_arr is not None:
            s_bins = np.searchsorted(s_arr, arr_t, side="left")
            in_hist = s_bins < k_hist
            if np.any(in_hist):
                np.add.at(hist_counts, (arr_idx[in_hist], s_bins[in_hist]), 1)

        active = arr_idx

    if k_hist > 0:
        n_s = np.cumsum(hist_counts, axis=1)
        m_arr = np.asarray(params["m_vec"], dtype=np.int64)
        valid_mask = np.all(n_s == m_arr, axis=1)
    else:
        valid_mask = np.ones(batch_size, dtype=bool)

    if params["query_mode"] == "parity":
        c_val = int(params["c"])
        target_mask = (delta_counts[:, 0] % 2) == c_val
    else:
        a_vec = params["a_vec"]
        b_vec = params["b_vec"]
        target_mask = np.ones(batch_size, dtype=bool)
        for j in range(q):
            target_mask &= delta_counts[:, j] >= int(a_vec[j])
            if b_vec[j] is not None:
                target_mask &= delta_counts[:, j] <= int(b_vec[j])

    hits = int((valid_mask & target_mask).sum())
    valid = int(valid_mask.sum())
    return hits, valid


S08_G05_SPEC = SimulatorSpec(
    gen_id="S08-G05",
    section=8,
    title="Homogeneous Poisson Process Interval Counts, Conditional Increments & Parity",
    verification_mode="Exact",
    param_schema=S08_G05_SCHEMA,
    validate_fn=validate_s08_g05,
    batch_fn=batch_s08_g05,
    method_flags=["conditional"],
    anchor_tests=[
        AnchorCase(
            name="booklet_q212_wire_fractures",
            params={
                "r": 1.0 / 60.0,
                "v": 7.0,
                "q": 1,
                "t_vec": [0.0, 10.0],
                "k_hist": 0,
                "query_mode": "interval_bounds",
                "a_vec": [2],
                "b_vec": [None],
            },
            expected=0.32529301485170503,  # 1 - (13/6)*exp(-7/6)
        ),
        AnchorCase(
            name="booklet_q213_parity_even",
            params={
                "r": 1.5,
                "v": 1.0,
                "q": 1,
                "t_vec": [1.0, 2.5],
                "k_hist": 0,
                "query_mode": "parity",
                "c": 0,
            },
            expected=0.5055544982691211,  # (1 + exp(-4.5)) / 2
        ),
        AnchorCase(
            name="booklet_q213_parity_odd_conditional",
            params={
                "r": 1.5,
                "v": 1.0,
                "q": 1,
                "t_vec": [1.0, 2.5],
                "k_hist": 1,
                "s_vec": [1.0],
                "m_vec": [1],
                "query_mode": "parity",
                "c": 1,
            },
            expected=0.49444550173087887,  # (1 - exp(-4.5)) / 2
        ),
        AnchorCase(
            name="multi_interval_conditional_q2",
            params={
                "r": 2.0,
                "v": 1.0,
                "q": 2,
                "t_vec": [1.0, 2.0, 3.0],
                "k_hist": 1,
                "s_vec": [1.0],
                "m_vec": [2],
                "query_mode": "interval_bounds",
                "a_vec": [1, 0],
                "b_vec": [3, 1],
            },
            expected=0.29305022221974697,
        ),
    ],
    invalid_param_cases=[
        {
            "r": 1.0,
            "q": 2,
            "t_vec": [0.0, 1.0, 2.0],
            "k_hist": 0,
            "query_mode": "parity",  # parity requires q == 1
            "c": 0,
        },
        {
            "r": 1.0,
            "q": 1,
            "t_vec": [1.0, 2.0],
            "k_hist": 1,
            "s_vec": [1.5],  # > t_0
            "m_vec": [1],
            "query_mode": "interval_bounds",
            "a_vec": [0],
            "b_vec": [2],
        },
    ],
)


# ---------------------------------------------------------------------------
# S08-G06: Spatial Poisson Point Process n-th Nearest-Neighbor Distance
# ---------------------------------------------------------------------------

S08_G06_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["d", "lam", "n", "r_1"],
    "properties": {
        "d": {
            "type": "integer",
            "enum": [1, 2, 3],
            "description": "Spatial dimension d in {1, 2, 3} (symbol: d).",
        },
        "lam": {
            "type": "number",
            "exclusiveMinimum": 0.0,
            "description": "Spatial Poisson point intensity per unit d-volume (symbol: lambda). MC-safe: 0.005..5.0.",
        },
        "n": {
            "type": "integer",
            "minimum": 1,
            "maximum": 20,
            "description": "Neighbor order n >= 1 (symbol: n). MC-safe: 1..8.",
        },
        "r_1": {
            "type": "number",
            "minimum": 0.0,
            "description": "Lower Euclidean distance threshold (symbol: r_1).",
        },
        "r_2": {
            "type": ["number", "null"],
            "exclusiveMinimum": 0.0,
            "description": "Upper distance threshold > r_1, or null for infinity (symbol: r_2).",
        },
    },
}


def validate_s08_g06(params: dict[str, Any]) -> None:
    r_1 = float(params["r_1"])
    r_2 = params.get("r_2")
    if r_2 is not None and float(r_2) <= r_1:
        raise ValueError(f"r_2 ({r_2}) must be > r_1 ({r_1})")
    if r_1 == 0.0 and r_2 is None:
        raise ValueError("Cannot have r_1 == 0 and r_2 is None (trivial probability 1)")


def batch_s08_g06(
    params: dict[str, Any], batch_size: int, rng: np.random.Generator
) -> tuple[int, int]:
    d = int(params["d"])
    lam = float(params["lam"])
    n = int(params["n"])
    r_1 = float(params["r_1"])
    r_2 = params.get("r_2")

    r_max = float(r_2) if r_2 is not None else r_1
    r_box = 1.05 * r_max if r_max > 0.0 else 1.0
    box_vol = (2.0 * r_box) ** d

    counts = rng.poisson(lam * box_vol, size=batch_size)
    total_pts = int(counts.sum())
    if total_pts == 0:
        c1 = np.zeros(batch_size, dtype=np.int64)
        c2 = np.zeros(batch_size, dtype=np.int64)
    else:
        pts = rng.uniform(-r_box, r_box, size=(total_pts, d))
        dists = np.sqrt(np.sum(pts * pts, axis=1))
        trial_ids = np.repeat(np.arange(batch_size, dtype=np.int64), counts)
        c1 = np.bincount(trial_ids[dists <= r_1], minlength=batch_size)
        if r_2 is not None:
            c2 = np.bincount(trial_ids[dists <= float(r_2)], minlength=batch_size)
        else:
            c2 = None

    if r_2 is None:
        hits = int((c1 < n).sum())
    else:
        hits = int(((c1 < n) & (c2 >= n)).sum())
    return hits, batch_size


S08_G06_SPEC = SimulatorSpec(
    gen_id="S08-G06",
    section=8,
    title="Spatial Poisson Point Process n-th Nearest-Neighbor Distance",
    verification_mode="Exact",
    param_schema=S08_G06_SCHEMA,
    validate_fn=validate_s08_g06,
    batch_fn=batch_s08_g06,
    method_flags=["spatial"],
    anchor_tests=[
        AnchorCase(
            name="booklet_q214_trees_2d",
            params={"d": 2, "lam": 0.02, "n": 2, "r_1": 5.0, "r_2": None},
            expected=0.534416051298218,  # exp(-0.5*pi)*(1 + 0.5*pi)
        ),
        AnchorCase(
            name="spatial_1d_annulus",
            params={"d": 1, "lam": 0.5, "n": 1, "r_1": 0.5, "r_2": 2.0},
            expected=0.4711953764760207,  # exp(-0.5) - exp(-2.0)
        ),
        AnchorCase(
            name="spatial_3d_second_nearest",
            params={"d": 3, "lam": 0.1, "n": 2, "r_1": 0.0, "r_2": 1.5},
            expected=0.4128934373223049,
        ),
    ],
    invalid_param_cases=[
        {"d": 2, "lam": 0.05, "n": 1, "r_1": 3.0, "r_2": 2.0},
        {"d": 2, "lam": 0.05, "n": 1, "r_1": 0.0, "r_2": None},
    ],
)


# ---------------------------------------------------------------------------
# S08-G07: Poisson Process Independent Thinning & Superposition
# ---------------------------------------------------------------------------

S08_G07_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["num_streams", "lam_vec", "num_types", "p_vec", "t", "query_mode"],
    "properties": {
        "num_streams": {
            "type": "integer",
            "minimum": 1,
            "maximum": 10,
            "description": "Number of independent Poisson input streams (symbol: L). MC-safe: 1..5.",
        },
        "lam_vec": {
            "type": "array",
            "items": {"type": "number", "exclusiveMinimum": 0.0},
            "description": "Length-L vector of positive stream rates (symbol: lam_vec).",
        },
        "num_types": {
            "type": "integer",
            "minimum": 1,
            "maximum": 8,
            "description": "Number of thinned arrival categories (symbol: K). MC-safe: 1..4.",
        },
        "p_vec": {
            "type": "array",
            "items": {"type": "number", "exclusiveMinimum": 0.0, "maximum": 1.0},
            "description": "Length-K thinning probability vector summing to 1 (symbol: p_vec).",
        },
        "t": {
            "type": "number",
            "exclusiveMinimum": 0.0,
            "description": "Observation horizon t > 0 (symbol: t). MC-safe: 0.5..10.",
        },
        "query_mode": {
            "type": "string",
            "enum": ["marginal_range", "joint_exact", "cond_total"],
            "description": "Target query mode (symbol: query_mode).",
        },
        "a_1": {
            "type": ["integer", "null"],
            "minimum": 0,
            "description": "Lower bound on M_1(t) for query_mode='marginal_range' (symbol: a_1).",
        },
        "b_1": {
            "type": ["integer", "null"],
            "minimum": 0,
            "description": "Upper bound on M_1(t) (null = infinity) for query_mode='marginal_range' (symbol: b_1).",
        },
        "k_vec": {
            "type": ["array", "null"],
            "items": {"type": "integer", "minimum": 0},
            "description": "Length-K exact count vector for query_mode='joint_exact' (symbol: k_vec).",
        },
        "n": {
            "type": ["integer", "null"],
            "minimum": 1,
            "description": "Conditioned total arrivals N(t)=n for query_mode='cond_total' (symbol: n).",
        },
        "k_1": {
            "type": ["integer", "null"],
            "minimum": 0,
            "description": "Target count M_1(t)=k_1 for query_mode='cond_total' (symbol: k_1).",
        },
    },
}


def validate_s08_g07(params: dict[str, Any]) -> None:
    l_cnt = params["num_streams"]
    k_cnt = params["num_types"]
    if len(params["lam_vec"]) != l_cnt:
        raise ValueError(f"lam_vec must have length num_streams = {l_cnt}")
    _validate_prob_vector(params["p_vec"], k_cnt, "p_vec")

    qmode = params["query_mode"]
    if qmode == "marginal_range":
        a_1 = params.get("a_1")
        b_1 = params.get("b_1")
        if a_1 is None:
            raise ValueError("a_1 is required for query_mode='marginal_range'")
        if b_1 is not None and b_1 < a_1:
            raise ValueError(f"b_1 ({b_1}) must be >= a_1 ({a_1})")
    elif qmode == "joint_exact":
        k_vec = params.get("k_vec")
        if not isinstance(k_vec, list) or len(k_vec) != k_cnt:
            raise ValueError(f"k_vec must have length num_types = {k_cnt}")
    elif qmode == "cond_total":
        n_val = params.get("n")
        k_1 = params.get("k_1")
        if n_val is None or k_1 is None or k_1 > n_val:
            raise ValueError("n >= 1 and 0 <= k_1 <= n are required for query_mode='cond_total'")


def _simulate_poisson_counts_exp(
    lam: float, t_horizon: float, batch_size: int, rng: np.random.Generator
) -> np.ndarray:
    counts = np.zeros(batch_size, dtype=np.int64)
    cur_t = np.zeros(batch_size, dtype=np.float64)
    active = np.arange(batch_size, dtype=np.int64)
    while active.size > 0:
        cur_t[active] += rng.exponential(1.0 / lam, size=active.size)
        still_in = cur_t[active] <= t_horizon
        if not np.any(still_in):
            break
        active = active[still_in]
        counts[active] += 1
    return counts


def batch_s08_g07(
    params: dict[str, Any], batch_size: int, rng: np.random.Generator
) -> tuple[int, int]:
    t_horizon = float(params["t"])
    k_cnt = params["num_types"]

    n_total = np.zeros(batch_size, dtype=np.int64)
    for lam_l in params["lam_vec"]:
        n_total += _simulate_poisson_counts_exp(float(lam_l), t_horizon, batch_size, rng)

    if k_cnt == 1:
        m_counts = n_total[:, None]
    else:
        tot_arrivals = int(n_total.sum())
        m_counts = np.zeros((batch_size, k_cnt), dtype=np.int64)
        if tot_arrivals > 0:
            cats = sample_categorical_batch(params["p_vec"], tot_arrivals, rng)
            trial_ids = np.repeat(np.arange(batch_size, dtype=np.int64), n_total)
            np.add.at(m_counts, (trial_ids, cats), 1)

    qmode = params["query_mode"]
    if qmode == "marginal_range":
        m1 = m_counts[:, 0]
        mask = m1 >= int(params["a_1"])
        if params.get("b_1") is not None:
            mask &= m1 <= int(params["b_1"])
        return int(mask.sum()), batch_size
    if qmode == "joint_exact":
        k_arr = np.asarray(params["k_vec"], dtype=np.int64)
        mask = np.all(m_counts == k_arr, axis=1)
        return int(mask.sum()), batch_size

    # cond_total
    valid_mask = n_total == int(params["n"])
    target_mask = m_counts[:, 0] == int(params["k_1"])
    return int((valid_mask & target_mask).sum()), int(valid_mask.sum())


S08_G07_SPEC = SimulatorSpec(
    gen_id="S08-G07",
    section=8,
    title="Poisson Process Independent Thinning & Superposition",
    verification_mode="Exact",
    param_schema=S08_G07_SCHEMA,
    validate_fn=validate_s08_g07,
    batch_fn=batch_s08_g07,
    method_flags=["conditional"],
    anchor_tests=[
        AnchorCase(
            name="bank_superposed_thinned_joint",
            params={
                "num_streams": 2,
                "lam_vec": [3.0, 2.0],
                "num_types": 2,
                "p_vec": [0.4, 0.6],
                "t": 1.5,
                "query_mode": "joint_exact",
                "k_vec": [2, 4],
            },
            expected=0.04252484241257738,
        ),
        AnchorCase(
            name="booklet_q216_marginal_thinned",
            params={
                "num_streams": 1,
                "lam_vec": [4.0],
                "num_types": 2,
                "p_vec": [0.3, 0.7],
                "t": 2.0,
                "query_mode": "marginal_range",
                "a_1": 2,
                "b_1": None,
            },
            expected=0.6915589588159975,  # 1 - 3.4*exp(-2.4)
        ),
        AnchorCase(
            name="cond_total_binomial_split",
            params={
                "num_streams": 2,
                "lam_vec": [2.0, 1.0],
                "num_types": 2,
                "p_vec": [0.4, 0.6],
                "t": 1.0,
                "query_mode": "cond_total",
                "n": 3,
                "k_1": 1,
            },
            expected=0.432,  # C(3,1) * 0.4 * 0.6^2
        ),
    ],
    invalid_param_cases=[
        {
            "num_streams": 2,
            "lam_vec": [3.0],  # length mismatch
            "num_types": 2,
            "p_vec": [0.5, 0.5],
            "t": 1.0,
            "query_mode": "marginal_range",
            "a_1": 1,
            "b_1": 3,
        },
        {
            "num_streams": 1,
            "lam_vec": [3.0],
            "num_types": 2,
            "p_vec": [0.5, 0.5],
            "t": 1.0,
            "query_mode": "cond_total",
            "n": 2,
            "k_1": 3,  # k_1 > n
        },
    ],
)


# ---------------------------------------------------------------------------
# S08-G08: Poisson Process Waiting Times & Conditional Arrival Order Stats
# ---------------------------------------------------------------------------

S08_G08_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["lam", "query_mode", "n", "a"],
    "properties": {
        "lam": {
            "type": "number",
            "exclusiveMinimum": 0.0,
            "description": "Poisson process rate lambda > 0 (symbol: lambda). MC-safe: 0.2..5.0.",
        },
        "query_mode": {
            "type": "string",
            "enum": ["unconditional_Sn", "conditional_order"],
            "description": "Waiting-time query mode (symbol: query_mode).",
        },
        "n": {
            "type": "integer",
            "minimum": 1,
            "maximum": 30,
            "description": "Arrival index (unconditional_Sn) or total arrivals N(t)=n (conditional_order) (symbol: n). MC-safe: 1..10.",
        },
        "t": {
            "type": ["number", "null"],
            "exclusiveMinimum": 0.0,
            "description": "Conditioning horizon t > 0 when query_mode='conditional_order' (symbol: t).",
        },
        "k": {
            "type": ["integer", "null"],
            "minimum": 1,
            "description": "Order statistic index 1 <= k <= n when query_mode='conditional_order' (symbol: k).",
        },
        "a": {
            "type": "number",
            "minimum": 0.0,
            "description": "Lower time bound a >= 0 (symbol: a).",
        },
        "b": {
            "type": ["number", "null"],
            "exclusiveMinimum": 0.0,
            "description": "Upper time bound b > a (null = infinity for unconditional_Sn; <= t for conditional_order) (symbol: b).",
        },
    },
}


def validate_s08_g08(params: dict[str, Any]) -> None:
    qmode = params["query_mode"]
    n_val = params["n"]
    a_val = float(params["a"])
    b_val = params.get("b")

    if b_val is not None and float(b_val) <= a_val:
        raise ValueError(f"b ({b_val}) must be > a ({a_val})")

    if qmode == "conditional_order":
        t_val = params.get("t")
        k_val = params.get("k")
        if t_val is None or k_val is None:
            raise ValueError("t and k are required for query_mode='conditional_order'")
        if not (1 <= int(k_val) <= n_val):
            raise ValueError(f"k ({k_val}) must satisfy 1 <= k <= n ({n_val})")
        if b_val is None or float(b_val) > float(t_val):
            raise ValueError(f"b ({b_val}) must be non-null and <= t ({t_val}) for conditional_order")


def batch_s08_g08(
    params: dict[str, Any], batch_size: int, rng: np.random.Generator
) -> tuple[int, int]:
    lam = float(params["lam"])
    qmode = params["query_mode"]
    n_val = int(params["n"])
    a_val = float(params["a"])
    b_val = params.get("b")

    if qmode == "unconditional_Sn":
        interarrivals = rng.exponential(1.0 / lam, size=(batch_size, n_val))
        s_n = interarrivals.sum(axis=1)
        mask = s_n >= a_val
        if b_val is not None:
            mask &= s_n <= float(b_val)
        return int(mask.sum()), batch_size

    # conditional_order: simulate raw Exp(lam) interarrivals up to t
    t_horizon = float(params["t"])
    k_val = int(params["k"])
    b_float = float(b_val)

    counts = np.zeros(batch_size, dtype=np.int64)
    s_k = np.zeros(batch_size, dtype=np.float64)
    cur_t = np.zeros(batch_size, dtype=np.float64)
    active = np.arange(batch_size, dtype=np.int64)

    while active.size > 0:
        cur_t[active] += rng.exponential(1.0 / lam, size=active.size)
        still_in = cur_t[active] <= t_horizon
        if not np.any(still_in):
            break
        active = active[still_in]
        counts[active] += 1
        at_k = counts[active] == k_val
        if np.any(at_k):
            s_k[active[at_k]] = cur_t[active[at_k]]

    valid_mask = counts == n_val
    target_mask = (s_k >= a_val) & (s_k <= b_float)
    return int((valid_mask & target_mask).sum()), int(valid_mask.sum())


S08_G08_SPEC = SimulatorSpec(
    gen_id="S08-G08",
    section=8,
    title="Poisson Process Waiting Times & Conditional Arrival Order Statistics",
    verification_mode="Exact",
    param_schema=S08_G08_SCHEMA,
    validate_fn=validate_s08_g08,
    batch_fn=batch_s08_g08,
    method_flags=["conditional"],
    anchor_tests=[
        AnchorCase(
            name="unconditional_S3_le_2",
            params={
                "lam": 2.0,
                "query_mode": "unconditional_Sn",
                "n": 3,
                "a": 0.0,
                "b": 2.0,
            },
            expected=0.7618966944464557,  # 1 - 13*exp(-4)
        ),
        AnchorCase(
            name="conditional_order_S2_given_N3_eq_4",
            params={
                "lam": 2.0,
                "query_mode": "conditional_order",
                "n": 4,
                "t": 3.0,
                "k": 2,
                "a": 0.0,
                "b": 1.5,
            },
            expected=0.6875,  # 11/16
        ),
    ],
    invalid_param_cases=[
        {
            "lam": 2.0,
            "query_mode": "conditional_order",
            "n": 4,
            "t": 3.0,
            "k": 5,  # k > n
            "a": 0.0,
            "b": 1.5,
        },
        {
            "lam": 2.0,
            "query_mode": "unconditional_Sn",
            "n": 3,
            "a": 2.0,
            "b": 1.0,  # b <= a
        },
    ],
)


# ---------------------------------------------------------------------------
# S08-G09: Bus-Stop / Inspection Paradox
# ---------------------------------------------------------------------------

S08_G09_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["lam", "t", "observable"],
    "properties": {
        "lam": {
            "type": "number",
            "exclusiveMinimum": 0.0,
            "description": "Poisson arrival rate lambda > 0 (symbol: lambda). MC-safe: 0.1..5.0.",
        },
        "t": {
            "type": "number",
            "exclusiveMinimum": 0.0,
            "description": "Fixed deterministic inspection time t > 0 (symbol: t). MC-safe: lambda*t in 0.5..20.",
        },
        "observable": {
            "type": "string",
            "enum": ["residual", "age", "total_interval", "joint_age_residual"],
            "description": "Inspection observable to query (symbol: observable).",
        },
        "x": {
            "type": ["number", "null"],
            "minimum": 0.0,
            "description": "Threshold x >= 0 for residual, age, or total_interval (symbol: x).",
        },
        "ell": {
            "type": ["number", "null"],
            "minimum": 0.0,
            "description": "Age threshold ell >= 0 for joint_age_residual (symbol: ell).",
        },
        "r": {
            "type": ["number", "null"],
            "minimum": 0.0,
            "description": "Residual threshold r >= 0 for joint_age_residual (symbol: r).",
        },
    },
}


def validate_s08_g09(params: dict[str, Any]) -> None:
    obs = params["observable"]
    if obs in ("residual", "age", "total_interval"):
        if params.get("x") is None or float(params["x"]) < 0.0:
            raise ValueError(f"x >= 0 is required for observable='{obs}'")
    else:
        if params.get("ell") is None or params.get("r") is None:
            raise ValueError("ell and r >= 0 are required for observable='joint_age_residual'")


def batch_s08_g09(
    params: dict[str, Any], batch_size: int, rng: np.random.Generator
) -> tuple[int, int]:
    lam = float(params["lam"])
    t_insp = float(params["t"])
    obs = params["observable"]

    s_prev = np.zeros(batch_size, dtype=np.float64)
    s_curr = np.zeros(batch_size, dtype=np.float64)
    active = np.arange(batch_size, dtype=np.int64)

    while active.size > 0:
        s_prev[active] = s_curr[active]
        s_curr[active] += rng.exponential(1.0 / lam, size=active.size)
        active = active[s_curr[active] <= t_insp]

    if obs == "residual":
        r_life = s_curr - t_insp
        hits = int((r_life > float(params["x"])).sum())
    elif obs == "age":
        l_age = t_insp - s_prev
        hits = int((l_age > float(params["x"])).sum())
    elif obs == "total_interval":
        w_len = s_curr - s_prev
        hits = int((w_len > float(params["x"])).sum())
    else:
        l_age = t_insp - s_prev
        r_life = s_curr - t_insp
        hits = int(((l_age > float(params["ell"])) & (r_life > float(params["r"]))).sum())

    return hits, batch_size


S08_G09_SPEC = SimulatorSpec(
    gen_id="S08-G09",
    section=8,
    title="Bus-Stop / Inspection Paradox (Residual Life, Age & Total Covering Interval)",
    verification_mode="Exact",
    param_schema=S08_G09_SCHEMA,
    validate_fn=validate_s08_g09,
    batch_fn=batch_s08_g09,
    method_flags=[],
    anchor_tests=[
        AnchorCase(
            name="total_interval_x_le_t",
            params={"lam": 0.5, "t": 3.0, "observable": "total_interval", "x": 2.0},
            expected=0.7357588823428847,  # 2 * exp(-1)
        ),
        AnchorCase(
            name="total_interval_x_gt_t",
            params={"lam": 0.5, "t": 3.0, "observable": "total_interval", "x": 4.0},
            expected=0.33833820809153176,  # 2.5 * exp(-2)
        ),
        AnchorCase(
            name="residual_wait_gt_2",
            params={"lam": 0.5, "t": 3.0, "observable": "residual", "x": 2.0},
            expected=0.36787944117144233,  # exp(-1)
        ),
        AnchorCase(
            name="elapsed_age_gt_2",
            params={"lam": 0.5, "t": 3.0, "observable": "age", "x": 2.0},
            expected=0.36787944117144233,  # exp(-1)
        ),
        AnchorCase(
            name="joint_age_and_residual",
            params={
                "lam": 0.5,
                "t": 3.0,
                "observable": "joint_age_residual",
                "ell": 1.0,
                "r": 2.0,
            },
            expected=0.22313016014842982,  # exp(-1.5)
        ),
    ],
    invalid_param_cases=[
        {"lam": 0.5, "t": 3.0, "observable": "residual", "x": None},
        {"lam": 0.5, "t": 3.0, "observable": "joint_age_residual", "ell": 1.0, "r": None},
    ],
)


SPECS: list[SimulatorSpec] = [
    S08_G01_SPEC,
    S08_G02_SPEC,
    S08_G03_SPEC,
    S08_G04_SPEC,
    S08_G05_SPEC,
    S08_G06_SPEC,
    S08_G07_SPEC,
    S08_G08_SPEC,
    S08_G09_SPEC,
]
