"""Shared contract, deterministic runner, and vectorized sampling helpers for MC simulators.

Every simulator module `simulations/sim_XX_<slug>.py` MUST define `SPECS: list[SimulatorSpec]`
whose `batch_fn` implements ONLY the primitive random experiment (never a derived closed-form
CDF/PMF/PDF). All MAST20004 conventions apply to user-facing `params`:
  - G(p): failures before 1st success, support {0, 1, 2, ...}  -> rng.geometric(p) - 1
  - NB(r, p): failures before r-th success, support {0, 1, ...} -> rng.negative_binomial(r, p)
  - Exp(alpha): rate alpha (mean 1/alpha)                       -> rng.exponential(1.0 / alpha)
  - Gamma(r, alpha): shape r, rate alpha                        -> rng.gamma(r, 1.0 / alpha)
  - N(mu, sigma^2): 2nd param is variance sigma^2               -> rng.normal(mu, sqrt(var))
  - Weibull(beta, gamma): P(X > x) = exp(-(x/beta)^gamma)       -> beta * rng.weibull(gamma)
  - Pareto(alpha, gamma): P(X > x) = (alpha/x)^gamma, x >= alpha-> alpha * (1.0 + rng.pareto(gamma))
"""

from __future__ import annotations

import hashlib
import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable

import jsonschema
import numpy as np

BatchFn = Callable[
    [dict[str, Any], int, np.random.Generator],
    tuple[int, int] | tuple[int, int, int],
]
ValidateFn = Callable[[dict[str, Any]], None]

VALID_VERIFICATION_MODES = frozenset(
    {"Exact", "Approximate (Poisson)", "Approximate (CLT)"}
)
VALID_METHOD_FLAGS = frozenset(
    {
        "conditional",
        "eps_band",
        "burn_in",
        "rejection_pdf",
        "inv_cdf",
        "infinite_horizon",
        "spatial",
        "approx_poisson",
        "approx_clt",
    }
)


@dataclass(frozen=True)
class AnchorCase:
    """One analytical ground-truth test case for a simulator."""

    name: str
    params: dict[str, Any]
    expected: float
    expected_true: float | None = None
    approx_tol: float | None = None
    notes: str = ""


@dataclass(frozen=True)
class SimulatorSpec:
    """Declarative specification + primitive batch simulator for one SXX-GYY family."""

    gen_id: str
    section: int
    title: str
    verification_mode: str
    param_schema: dict[str, Any]
    validate_fn: ValidateFn
    batch_fn: BatchFn
    anchor_tests: list[AnchorCase]
    invalid_param_cases: list[dict[str, Any]]
    method_flags: list[str] = field(default_factory=list)
    default_batch_size: int = 200_000
    max_raw: int = 5_000_000
    eps_band_bias_a: float = 0.0015
    eps_band_bias_b: float = 0.0008


@dataclass(frozen=True)
class SimResult:
    """Output of a deterministic adaptive-batch Monte Carlo simulation."""

    estimate: float
    se: float
    n_raw: int
    n_eff: int
    accept_rate: float
    hits: int
    truncated: int
    seed: int
    eps_scale: float
    method_flags: list[str]
    elapsed_sec: float


def seed_from_key(seed_key: str) -> int:
    """Deterministic 64-bit unsigned integer seed derived from an arbitrary string key."""
    digest = hashlib.sha256(seed_key.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], byteorder="little", signed=False)


def validate_params(spec: SimulatorSpec, params: dict[str, Any]) -> None:
    """Validate `params` against `spec.param_schema` and `spec.validate_fn`.

    Raises ValueError on any schema or mathematical domain violation.
    """
    if not isinstance(params, dict):
        raise ValueError(f"[{spec.gen_id}] params must be a dict, got {type(params).__name__}")
    bad_priv = [k for k in params if isinstance(k, str) and k.startswith("_")]
    if bad_priv:
        raise ValueError(f"[{spec.gen_id}] private keys not allowed in params: {bad_priv}")
    try:
        jsonschema.validate(instance=params, schema=spec.param_schema)
    except jsonschema.ValidationError as exc:
        raise ValueError(f"[{spec.gen_id}] schema violation: {exc.message}") from exc
    spec.validate_fn(params)


def run_simulation(
    spec: SimulatorSpec,
    params: dict[str, Any],
    seed_key: str,
    target_eff: int = 200_000,
    max_raw: int | None = None,
    batch_size: int | None = None,
    eps_scale: float = 1.0,
    skip_validate: bool = False,
) -> SimResult:
    """Execute deterministic vectorized batches until `target_eff` or `max_raw` is reached."""
    if not skip_validate:
        validate_params(spec, params)
    if target_eff <= 0:
        raise ValueError("target_eff must be positive")
    if eps_scale <= 0:
        raise ValueError("eps_scale must be positive")

    seed = seed_from_key(seed_key)
    rng = np.random.default_rng(seed)
    bsize = batch_size if batch_size is not None else spec.default_batch_size
    cap_raw = max_raw if max_raw is not None else spec.max_raw
    if bsize <= 0 or cap_raw <= 0:
        raise ValueError("batch_size and max_raw must be positive")

    run_params = dict(params)
    run_params["_eps_scale"] = float(eps_scale)

    total_hits = 0
    total_eff = 0
    total_raw = 0
    total_trunc = 0
    t0 = time.perf_counter()

    while total_eff < target_eff and total_raw < cap_raw:
        remaining_raw = cap_raw - total_raw
        cur_batch = min(bsize, remaining_raw)
        if total_eff > 0 and total_eff < target_eff:
            # Avoid massive overshooting once accept rate is well-estimated
            est_rate = max(total_eff / total_raw, 1e-6)
            needed_raw = int(math.ceil((target_eff - total_eff) / est_rate * 1.1))
            if needed_raw < cur_batch:
                cur_batch = max(min(needed_raw, remaining_raw), min(1_000, remaining_raw))

        out = spec.batch_fn(run_params, cur_batch, rng)
        if len(out) == 2:
            h, v = out
            tr = 0
        elif len(out) == 3:
            h, v, tr = out
        else:
            raise RuntimeError(f"[{spec.gen_id}] batch_fn must return (hits, valid[, truncated])")

        h_i, v_i, tr_i = int(h), int(v), int(tr)
        if v_i < 0 or h_i < 0 or h_i > v_i or tr_i < 0:
            raise RuntimeError(
                f"[{spec.gen_id}] invalid batch return: hits={h_i}, valid={v_i}, truncated={tr_i}"
            )
        total_hits += h_i
        total_eff += v_i
        total_raw += cur_batch
        total_trunc += tr_i

    elapsed = time.perf_counter() - t0
    if total_eff == 0:
        raise RuntimeError(
            f"[{spec.gen_id}] zero accepted trials out of {total_raw} raw trials "
            f"(conditioning event too rare or impossible)"
        )

    estimate = total_hits / total_eff
    if 0 < total_hits < total_eff:
        se = math.sqrt(estimate * (1.0 - estimate) / total_eff)
    else:
        se = 1.0 / (total_eff + 2.0)

    return SimResult(
        estimate=float(estimate),
        se=float(se),
        n_raw=total_raw,
        n_eff=total_eff,
        accept_rate=float(total_eff / total_raw),
        hits=total_hits,
        truncated=total_trunc,
        seed=seed,
        eps_scale=float(eps_scale),
        method_flags=list(spec.method_flags),
        elapsed_sec=float(elapsed),
    )


def _check_single_stage(
    spec: SimulatorSpec,
    res: SimResult,
    answer_numeric: float,
    answer_true_numeric: float | None,
    approx_tol: float | None,
    z_crit: float,
    is_stage_b: bool,
) -> tuple[bool, float, float | None, str]:
    """Return (passed, z_score, approx_diff, reason)."""
    if res.n_raw > 0 and (res.truncated / res.n_raw) > 1e-4:
        return False, float("inf"), None, f"truncation rate {res.truncated/res.n_raw:.5f} > 1e-4"

    is_eps = "eps_band" in spec.method_flags
    bias = (spec.eps_band_bias_b if is_stage_b else spec.eps_band_bias_a) if is_eps else 0.0

    if spec.verification_mode == "Exact":
        diff = abs(res.estimate - answer_numeric)
        z = (res.estimate - answer_numeric) / res.se if res.se > 0 else float("inf")
        limit = z_crit * res.se + bias
        ok = diff <= limit
        reason = "ok" if ok else f"|est-ans|={diff:.6f} > {limit:.6f} (z={z:.2f}, bias={bias})"
        return ok, z, None, reason

    # Approximate (Poisson) or Approximate (CLT)
    tol = approx_tol if approx_tol is not None else 0.015
    if answer_true_numeric is not None:
        diff_true = abs(res.estimate - answer_true_numeric)
        z = (res.estimate - answer_true_numeric) / res.se if res.se > 0 else float("inf")
        approx_diff = abs(answer_numeric - answer_true_numeric)
        limit_true = z_crit * res.se + bias
        ok_mc = diff_true <= limit_true
        ok_ap = approx_diff <= tol
        ok = ok_mc and ok_ap
        if ok:
            reason = "ok"
        elif not ok_mc:
            reason = f"|est-true|={diff_true:.6f} > {limit_true:.6f} (z={z:.2f})"
        else:
            reason = f"|approx-true|={approx_diff:.6f} > approx_tol={tol:.6f}"
        return ok, z, approx_diff, reason

    # Intractable exact discrete value: compare directly against MC with approx_tol + MC margin
    diff = abs(res.estimate - answer_numeric)
    z = (res.estimate - answer_numeric) / res.se if res.se > 0 else float("inf")
    limit = z_crit * res.se + tol + bias
    ok = diff <= limit
    reason = "ok" if ok else f"|est-approx|={diff:.6f} > {limit:.6f} (z={z:.2f}, tol={tol})"
    return ok, z, diff, reason


def evaluate_check(
    spec: SimulatorSpec,
    params: dict[str, Any],
    seed_prefix: str,
    answer_numeric: float,
    answer_true_numeric: float | None = None,
    approx_tol: float | None = None,
    stage_a_eff: int | None = None,
    stage_b_eff: int | None = None,
    min_accept_rate: float = 0.0,
) -> dict[str, Any]:
    """Run two-stage (A -> B escalation) deterministic MC verification.

    Stage A uses z_crit=3.5 (200k eff, or 25k for eps_band).
    Only on Stage A failure does Stage B escalate with an independent seed to
    z_crit=4.0 (2M eff, or 150k for eps_band with halved eps_scale=0.5).
    """
    is_eps = "eps_band" in spec.method_flags
    eff_a = stage_a_eff if stage_a_eff is not None else (25_000 if is_eps else 200_000)
    eff_b = stage_b_eff if stage_b_eff is not None else (150_000 if is_eps else 2_000_000)
    max_raw_a = max(spec.max_raw, 8_000_000) if is_eps else spec.max_raw
    max_raw_b = max(spec.max_raw * 6, 30_000_000) if is_eps else max(spec.max_raw * 4, 20_000_000)

    res_a = run_simulation(
        spec, params, seed_key=f"{seed_prefix}:A", target_eff=eff_a, max_raw=max_raw_a, eps_scale=1.0
    )
    ok_a, z_a, ap_a, reason_a = _check_single_stage(
        spec, res_a, answer_numeric, answer_true_numeric, approx_tol, z_crit=3.5, is_stage_b=False
    )
    if ok_a and res_a.accept_rate >= min_accept_rate:
        return {
            "estimate": round(res_a.estimate, 8),
            "se": round(res_a.se, 8),
            "n_raw": res_a.n_raw,
            "n_eff": res_a.n_eff,
            "accept_rate": round(res_a.accept_rate, 6),
            "truncated": res_a.truncated,
            "z_score": round(z_a, 4) if math.isfinite(z_a) else None,
            "stage": "A",
            "passed": True,
            "seed": res_a.seed,
            "eps_scale": res_a.eps_scale,
            "approx_diff": round(ap_a, 8) if ap_a is not None else None,
            "elapsed_sec": round(res_a.elapsed_sec, 4),
            "reason": reason_a,
        }

    # Escalate to Stage B with independent fresh seed
    eps_b = 0.5 if is_eps else 1.0
    res_b = run_simulation(
        spec,
        params,
        seed_key=f"{seed_prefix}:B",
        target_eff=eff_b,
        max_raw=max_raw_b,
        eps_scale=eps_b,
        skip_validate=True,
    )
    ok_b, z_b, ap_b, reason_b = _check_single_stage(
        spec, res_b, answer_numeric, answer_true_numeric, approx_tol, z_crit=4.0, is_stage_b=True
    )
    if ok_b and res_b.accept_rate < min_accept_rate:
        ok_b = False
        reason_b = f"accept_rate={res_b.accept_rate:.5f} < min_accept_rate={min_accept_rate}"

    return {
        "estimate": round(res_b.estimate, 8),
        "se": round(res_b.se, 8),
        "n_raw": res_b.n_raw,
        "n_eff": res_b.n_eff,
        "accept_rate": round(res_b.accept_rate, 6),
        "truncated": res_b.truncated,
        "z_score": round(z_b, 4) if math.isfinite(z_b) else None,
        "stage": "B",
        "passed": bool(ok_b),
        "seed": res_b.seed,
        "eps_scale": res_b.eps_scale,
        "approx_diff": round(ap_b, 8) if ap_b is not None else None,
        "elapsed_sec": round(res_a.elapsed_sec + res_b.elapsed_sec, 4),
        "reason": reason_b,
    }


# ---------------------------------------------------------------------------
# Shared Vectorized Sampling & Event Helpers
# ---------------------------------------------------------------------------

def compare_op(
    values: np.ndarray,
    op: str,
    a: float | int | None = None,
    b: float | int | None = None,
) -> np.ndarray:
    """Evaluate a canonical comparison operator elementwise on a NumPy array."""
    if op == "eq":
        return values == a
    if op == "ne":
        return values != a
    if op == "lt":
        return values < a
    if op == "le":
        return values <= a
    if op == "gt":
        return values > a
    if op == "ge":
        return values >= a
    if op in ("between_cc", "between", "interval_cc"):
        return (values >= a) & (values <= b)
    if op == "between_oc":
        return (values > a) & (values <= b)
    if op == "between_co":
        return (values >= a) & (values < b)
    if op == "between_oo":
        return (values > a) & (values < b)
    if op == "even":
        return (np.asarray(values, dtype=np.int64) % 2) == 0
    if op == "odd":
        return (np.asarray(values, dtype=np.int64) % 2) != 0
    raise ValueError(f"Unsupported comparison operator: {op!r}")


def eps_band_mask(y: np.ndarray, y0: float, eps: float) -> np.ndarray:
    """Return boolean mask for |y - y0| <= eps (continuous zero-prob conditioning)."""
    return np.abs(y - y0) <= eps


def rejection_sample_1d(
    unnorm_pdf_fn: Callable[[np.ndarray], np.ndarray],
    low: float,
    high: float,
    m_bound: float,
    size: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Vectorized uniform-envelope rejection sampler on [low, high]."""
    chunks: list[np.ndarray] = []
    collected = 0
    # Slight oversampling factor so usually 1-2 iterations suffice
    while collected < size:
        need = size - collected
        prop_n = max(int(need * 2.0), 1024)
        x = rng.uniform(low, high, size=prop_n)
        u = rng.uniform(0.0, m_bound, size=prop_n)
        fx = unnorm_pdf_fn(x)
        if np.any(fx > m_bound * (1.0 + 1e-9)):
            raise ValueError("rejection_sample_1d envelope m_bound exceeded by unnorm_pdf_fn")
        acc = x[u <= fx]
        if acc.size:
            chunks.append(acc)
            collected += acc.size
    return np.concatenate(chunks)[:size]


def rejection_sample_2d(
    unnorm_pdf_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
    x_low: float,
    x_high: float,
    y_low: float,
    y_high: float,
    m_bound: float,
    size: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized 2D box-envelope rejection sampler on [x_low, x_high] x [y_low, y_high]."""
    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    collected = 0
    while collected < size:
        need = size - collected
        prop_n = max(int(need * 2.5), 2048)
        x = rng.uniform(x_low, x_high, size=prop_n)
        y = rng.uniform(y_low, y_high, size=prop_n)
        u = rng.uniform(0.0, m_bound, size=prop_n)
        fxy = unnorm_pdf_fn(x, y)
        if np.any(fxy > m_bound * (1.0 + 1e-9)):
            raise ValueError("rejection_sample_2d envelope m_bound exceeded by unnorm_pdf_fn")
        mask = u <= fxy
        if np.any(mask):
            xs.append(x[mask])
            ys.append(y[mask])
            collected += int(mask.sum())
    return np.concatenate(xs)[:size], np.concatenate(ys)[:size]


def sample_categorical_batch(
    probs: np.ndarray | list[float],
    size: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Fast vectorized integer index draws in {0, ..., K-1} from probability vector `probs`."""
    p = np.asarray(probs, dtype=np.float64)
    cdf = np.cumsum(p)
    cdf[-1] = 1.0
    u = rng.random(size=size)
    return np.searchsorted(cdf, u, side="right").astype(np.int64)


def sample_markov_chain_steps(
    trans_matrix: np.ndarray | list[list[float]],
    init_states: np.ndarray,
    steps: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Advance `len(init_states)` Markov chain trajectories by `steps` discrete transitions."""
    P = np.asarray(trans_matrix, dtype=np.float64)
    cdfs = np.cumsum(P, axis=1)
    cdfs[:, -1] = 1.0
    states = np.asarray(init_states, dtype=np.int64).copy()
    n = states.size
    for _ in range(steps):
        u = rng.random(size=n)[:, None]
        states = (u >= cdfs[states]).sum(axis=1).astype(np.int64)
    return states
