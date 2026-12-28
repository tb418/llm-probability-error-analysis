"""Section 05: Special Distributions (Continuous Case & Univariate Transformations).

Primitive Monte Carlo simulators for S05-G01..S05-G09 following MAST20004 conventions:
  - Exp(alpha): rate alpha (mean 1/alpha) -> rng.exponential(1.0 / alpha)
  - Gamma(r, alpha): shape r, rate alpha -> rng.gamma(r, 1.0 / alpha) or sum of r Exp(alpha)
  - N(mu, sigma^2): mu and standard deviation sigma -> rng.normal(mu, sigma)
  - Weibull(beta, gamma): P(X > x) = exp(-(x/beta)^gamma) -> beta * rng.weibull(gamma)
  - Pareto(alpha, gamma): P(X > x) = (alpha/x)^gamma, x >= alpha -> alpha * (1.0 + rng.pareto(gamma))
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from simulations.base import (
    AnchorCase,
    SimulatorSpec,
    rejection_sample_1d,
)


# ---------------------------------------------------------------------------
# AST-clean numerical helpers (no forbidden scipy/math calls)
# ---------------------------------------------------------------------------

def _norm_quantile(p: float) -> float:
    """Rational approximation to standard normal quantile Phi^{-1}(p) for 0 < p < 1."""
    a = (
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    )
    b = (
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    )
    c = (
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    )
    d = (
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e00,
        3.754408661907416e00,
    )
    plow = 0.02425
    phigh = 1.0 - plow
    if p < plow:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    if p <= phigh:
        q = p - 0.5
        r = q * q
        return (
            (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q
            / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
        )
    q = math.sqrt(-2.0 * math.log(1.0 - p))
    return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
        (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
    )


def _lanczos_g_fn(z: float) -> float:
    """Lanczos approximation to Euler's Gamma(z) for z > 0."""
    coeffs = (
        676.5203681218851,
        -1259.1392167224028,
        771.32342877765313,
        -176.61502916214059,
        12.507343278686905,
        -0.13857109526572012,
        9.9843695780195716e-6,
        1.5056327351493116e-7,
    )
    z_m1 = z - 1.0
    x = 0.99999999999980993
    for idx, coeff in enumerate(coeffs):
        x += coeff / (z_m1 + idx + 1.0)
    t = z_m1 + len(coeffs) - 0.5
    return math.sqrt(2.0 * math.pi) * (t ** (z_m1 + 0.5)) * math.exp(-t) * x


def _int_prod(n: int) -> float:
    """Compute n! as float via multiplicative loop."""
    res = 1.0
    for i in range(2, n + 1):
        res *= float(i)
    return res


# ---------------------------------------------------------------------------
# S05-G01: Continuous Uniform Geometric Cutting & Bertrand's Chord Paradox
# ---------------------------------------------------------------------------

S05_G01_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["mode"],
    "properties": {
        "mode": {
            "type": "string",
            "enum": [
                "segment_ratio",
                "segment_min_length",
                "triangle_cut",
                "bertrand_radial",
                "bertrand_angle",
            ],
            "description": "Geometric configuration mode (symbol: mode). MC-safe: any valid mode.",
        },
        "seg_len": {
            "type": ["number", "null"],
            "exclusiveMinimum": 0.0,
            "description": "Segment length for segment_* and triangle_cut (symbol: L). MC-safe: 1..100.",
        },
        "a": {
            "type": ["number", "null"],
            "exclusiveMinimum": 0.0,
            "description": "Rigid third side length with 0 < a < L for triangle_cut (symbol: a). MC-safe: a/L in 0.05..0.95.",
        },
        "kappa": {
            "type": ["number", "null"],
            "minimum": 1.0,
            "description": "Ratio threshold kappa >= 1 for segment_ratio (symbol: kappa). MC-safe: 1..50.",
        },
        "rho": {
            "type": ["number", "null"],
            "exclusiveMinimum": 0.0,
            "exclusiveMaximum": 0.5,
            "description": "Minimum piece fraction 0 < rho < 0.5 for segment_min_length (symbol: rho). MC-safe: 0.02..0.48.",
        },
        "r": {
            "type": ["number", "null"],
            "exclusiveMinimum": 0.0,
            "description": "Circle radius r > 0 for bertrand_radial and bertrand_angle (symbol: r). MC-safe: 1..50.",
        },
        "lambda_chord": {
            "type": ["number", "null"],
            "exclusiveMinimum": 0.0,
            "exclusiveMaximum": 2.0,
            "description": "Chord-to-radius threshold 0 < lambda_chord < 2 for bertrand_* (symbol: lambda_chord). MC-safe: 0.2..1.98.",
        },
    },
}


def validate_s05_g01(params: dict[str, Any]) -> None:
    mode = params["mode"]
    if mode in ("segment_ratio", "segment_min_length", "triangle_cut"):
        seg_len = params.get("seg_len")
        if seg_len is None or seg_len <= 0.0:
            raise ValueError(f"seg_len must be > 0 for mode={mode}")
        if mode == "segment_ratio":
            kappa = params.get("kappa")
            if kappa is None or kappa < 1.0:
                raise ValueError("kappa must be >= 1.0 for segment_ratio")
        elif mode == "segment_min_length":
            rho = params.get("rho")
            if rho is None or not (0.0 < rho < 0.5):
                raise ValueError("rho must satisfy 0 < rho < 0.5 for segment_min_length")
        else:
            a = params.get("a")
            if a is None or not (0.0 < a < seg_len):
                raise ValueError(f"a must satisfy 0 < a < seg_len ({seg_len}) for triangle_cut")
    else:
        r = params.get("r")
        lam_c = params.get("lambda_chord")
        if r is None or r <= 0.0:
            raise ValueError(f"r must be > 0 for mode={mode}")
        if lam_c is None or not (0.0 < lam_c < 2.0):
            raise ValueError(f"lambda_chord must satisfy 0 < lambda_chord < 2 for mode={mode}")


def batch_s05_g01(
    params: dict[str, Any], batch_size: int, rng: np.random.Generator
) -> tuple[int, int]:
    mode = params["mode"]
    u = rng.random(batch_size)
    if mode in ("segment_ratio", "segment_min_length", "triangle_cut"):
        seg_len = float(params["seg_len"])
        x = seg_len * u
        s1 = x
        s2 = seg_len - x
        if mode == "segment_ratio":
            kappa = float(params["kappa"])
            mask = np.maximum(s1, s2) >= kappa * np.minimum(s1, s2)
        elif mode == "segment_min_length":
            rho = float(params["rho"])
            mask = np.minimum(s1, s2) >= rho * seg_len
        else:
            a = float(params["a"])
            mask = (s1 + s2 > a) & (s1 + a > s2) & (s2 + a > s1)
    elif mode == "bertrand_radial":
        r = float(params["r"])
        lam_c = float(params["lambda_chord"])
        d = r * u
        chord = 2.0 * np.sqrt(r * r - d * d)
        mask = chord > lam_c * r
    else:
        r = float(params["r"])
        lam_c = float(params["lambda_chord"])
        theta = math.pi * u
        chord = 2.0 * r * np.sin(theta)
        mask = chord > lam_c * r
    return int(mask.sum()), batch_size


S05_G01_SPEC = SimulatorSpec(
    gen_id="S05-G01",
    section=5,
    title="Continuous Uniform Geometric Cutting & Bertrand's Chord Paradox",
    verification_mode="Exact",
    param_schema=S05_G01_SCHEMA,
    validate_fn=validate_s05_g01,
    batch_fn=batch_s05_g01,
    method_flags=[],
    anchor_tests=[
        AnchorCase(
            name="q100a_segment_ratio",
            params={"mode": "segment_ratio", "seg_len": 1.0, "kappa": 2.0},
            expected=0.6666666667,  # 2 / (2 + 1)
        ),
        AnchorCase(
            name="q100b_segment_min_length",
            params={"mode": "segment_min_length", "seg_len": 1.0, "rho": 1.0 / 3.0},
            expected=0.3333333333,  # 1 - 2*(1/3)
        ),
        AnchorCase(
            name="q103_triangle_cut",
            params={"mode": "triangle_cut", "seg_len": 10.0, "a": 3.0},
            expected=0.3,  # a / L
        ),
        AnchorCase(
            name="bertrand_radial_sqrt3",
            params={"mode": "bertrand_radial", "r": 1.0, "lambda_chord": math.sqrt(3.0)},
            expected=0.5,  # sqrt(1 - 3/4)
        ),
        AnchorCase(
            name="bertrand_angle_sqrt3",
            params={"mode": "bertrand_angle", "r": 1.0, "lambda_chord": math.sqrt(3.0)},
            expected=0.3333333333,  # 1 - (2/pi)*asin(sqrt(3)/2)
        ),
    ],
    invalid_param_cases=[
        {"mode": "triangle_cut", "seg_len": 5.0, "a": 5.0},
        {"mode": "segment_min_length", "seg_len": 1.0, "rho": 0.6},
        {"mode": "bertrand_radial", "r": 1.0, "lambda_chord": 2.1},
    ],
)


# ---------------------------------------------------------------------------
# S05-G02: Exponential Survival, Memorylessness, Mixtures, Discretization & Laplace
# ---------------------------------------------------------------------------

S05_G02_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["mode", "use_quantile_calibration"],
    "properties": {
        "mode": {
            "type": "string",
            "enum": [
                "survival_memoryless",
                "instant_failure_mixture",
                "exp_moment_threshold",
                "floor_discretization",
                "laplace_threshold",
            ],
            "description": "Experiment mode (symbol: mode). MC-safe: any valid mode.",
        },
        "use_quantile_calibration": {
            "type": "boolean",
            "description": "If false, use alpha directly; if true, solve alpha = -ln(1-q_0)/t_0 (symbol: use_quantile_calibration).",
        },
        "alpha": {
            "type": ["number", "null"],
            "exclusiveMinimum": 0.0,
            "description": "Exponential rate parameter alpha > 0 when use_quantile_calibration=false (symbol: alpha; rate). MC-safe: 0.05..10.",
        },
        "t_0": {
            "type": ["number", "null"],
            "exclusiveMinimum": 0.0,
            "description": "Calibration time t_0 > 0 when use_quantile_calibration=true (symbol: t_0). MC-safe: 0.5..20.",
        },
        "q_0": {
            "type": ["number", "null"],
            "exclusiveMinimum": 0.0,
            "exclusiveMaximum": 1.0,
            "description": "Calibration CDF probability P(T <= t_0) = q_0 in (0, 1) (symbol: q_0). MC-safe: 0.05..0.95.",
        },
        "s": {
            "type": ["number", "null"],
            "minimum": 0.0,
            "description": "Conditioning survival age s >= 0 for survival_memoryless (symbol: s). MC-safe: alpha*s <= 3.5.",
        },
        "t": {
            "type": ["number", "null"],
            "exclusiveMinimum": 0.0,
            "description": "Additional survival horizon t > 0 for survival_memoryless (symbol: t). MC-safe: alpha*t in 0.02..5.0.",
        },
        "p_0": {
            "type": ["number", "null"],
            "minimum": 0.0,
            "exclusiveMaximum": 1.0,
            "description": "Instant-failure point-mass probability at 0 for instant_failure_mixture (symbol: p_0). MC-safe: 0.02..0.8.",
        },
        "u": {
            "type": ["number", "null"],
            "minimum": 0.0,
            "description": "Lower interval bound u >= 0 for instant_failure_mixture (symbol: u). MC-safe: alpha*u in 0..4.",
        },
        "v": {
            "type": ["number", "null"],
            "exclusiveMinimum": 0.0,
            "description": "Upper interval bound v > u for instant_failure_mixture; null means +infinity (symbol: v). MC-safe: alpha*v in 0.05..6.",
        },
        "h": {
            "type": ["number", "null"],
            "exclusiveMinimum": 0.0,
            "description": "Bin width h > 0 for floor_discretization (symbol: h). MC-safe: alpha*h in 0.05..3.0.",
        },
        "k_1": {
            "type": ["integer", "null"],
            "minimum": 0,
            "description": "Lower integer bin bound k_1 >= 0 for floor_discretization (symbol: k_1). MC-safe: alpha*h*k_1 <= 4.",
        },
        "k_2": {
            "type": ["integer", "null"],
            "minimum": 0,
            "description": "Upper integer bin bound k_2 >= k_1 for floor_discretization (symbol: k_2).",
        },
        "k_sd": {
            "type": ["number", "null"],
            "exclusiveMinimum": 0.0,
            "description": "Standard deviation multiplier k_sd > 0 for exp_moment_threshold and laplace_threshold (symbol: k_sd). MC-safe: 0.2..3.5.",
        },
    },
}


def validate_s05_g02(params: dict[str, Any]) -> None:
    if params["use_quantile_calibration"]:
        t_0, q_0 = params.get("t_0"), params.get("q_0")
        if t_0 is None or t_0 <= 0.0:
            raise ValueError("t_0 must be > 0 when use_quantile_calibration=true")
        if q_0 is None or not (0.0 < q_0 < 1.0):
            raise ValueError("q_0 must be in (0, 1) when use_quantile_calibration=true")
    else:
        alpha = params.get("alpha")
        if alpha is None or alpha <= 0.0:
            raise ValueError("alpha must be > 0 when use_quantile_calibration=false")

    mode = params["mode"]
    if mode == "survival_memoryless":
        s, t = params.get("s"), params.get("t")
        if s is None or s < 0.0:
            raise ValueError("s must be >= 0 for survival_memoryless")
        if t is None or t <= 0.0:
            raise ValueError("t must be > 0 for survival_memoryless")
    elif mode == "instant_failure_mixture":
        p_0, u, v = params.get("p_0"), params.get("u"), params.get("v")
        if p_0 is None or not (0.0 <= p_0 < 1.0):
            raise ValueError("p_0 must be in [0, 1) for instant_failure_mixture")
        if u is None or u < 0.0:
            raise ValueError("u must be >= 0 for instant_failure_mixture")
        if v is not None and v <= u:
            raise ValueError("v must be > u (or null for +inf) for instant_failure_mixture")
    elif mode == "floor_discretization":
        h, k_1, k_2 = params.get("h"), params.get("k_1"), params.get("k_2")
        if h is None or h <= 0.0:
            raise ValueError("h must be > 0 for floor_discretization")
        if k_1 is None or k_1 < 0 or k_2 is None or k_2 < k_1:
            raise ValueError("k_1, k_2 must satisfy 0 <= k_1 <= k_2 for floor_discretization")
    else:
        k_sd = params.get("k_sd")
        if k_sd is None or k_sd <= 0.0:
            raise ValueError(f"k_sd must be > 0 for mode={mode}")


def batch_s05_g02(
    params: dict[str, Any], batch_size: int, rng: np.random.Generator
) -> tuple[int, int]:
    if params["use_quantile_calibration"]:
        alpha = -math.log(1.0 - float(params["q_0"])) / float(params["t_0"])
    else:
        alpha = float(params["alpha"])

    t_draw = rng.exponential(1.0 / alpha, size=batch_size)
    mode = params["mode"]

    if mode == "survival_memoryless":
        s = float(params["s"])
        t = float(params["t"])
        if s > 0.0:
            cond_mask = t_draw > s
            valid = int(cond_mask.sum())
            hits = int((t_draw[cond_mask] > s + t).sum()) if valid > 0 else 0
            return hits, valid
        return int((t_draw > t).sum()), batch_size

    if mode == "instant_failure_mixture":
        p_0 = float(params["p_0"])
        u = float(params["u"])
        v = params.get("v")
        nonzero = rng.random(batch_size) > p_0
        x = np.where(nonzero, t_draw, 0.0)
        if v is None:
            mask = x >= u
        else:
            mask = (x >= u) & (x <= float(v))
        return int(mask.sum()), batch_size

    if mode == "floor_discretization":
        h = float(params["h"])
        k_1 = int(params["k_1"])
        k_2 = int(params["k_2"])
        x = np.floor(t_draw / h).astype(np.int64)
        mask = (x >= k_1) & (x <= k_2)
        return int(mask.sum()), batch_size

    k_sd = float(params["k_sd"])
    if mode == "exp_moment_threshold":
        mask = np.abs(t_draw - 1.0 / alpha) >= k_sd / alpha
        return int(mask.sum()), batch_size

    # laplace_threshold
    sgn = np.where(rng.random(batch_size) < 0.5, 1.0, -1.0)
    x = sgn * t_draw
    mask = np.abs(x) >= k_sd * math.sqrt(2.0) / alpha
    return int(mask.sum()), batch_size


S05_G02_SPEC = SimulatorSpec(
    gen_id="S05-G02",
    section=5,
    title="Exponential Survival, Memorylessness, Mixtures, Discretization & Laplace Thresholds",
    verification_mode="Exact",
    param_schema=S05_G02_SCHEMA,
    validate_fn=validate_s05_g02,
    batch_fn=batch_s05_g02,
    method_flags=["conditional"],
    anchor_tests=[
        AnchorCase(
            name="q104_survival_memoryless_calibrated",
            params={
                "mode": "survival_memoryless",
                "use_quantile_calibration": True,
                "t_0": 5.0,
                "q_0": 0.5,
                "s": 5.0,
                "t": 5.0,
            },
            expected=0.5,  # exp(-5 * ln(2)/5)
        ),
        AnchorCase(
            name="q105_exp_moment_threshold",
            params={
                "mode": "exp_moment_threshold",
                "use_quantile_calibration": False,
                "alpha": 1.0,
                "k_sd": 2.0,
            },
            expected=0.0497870684,  # exp(-3)
        ),
        AnchorCase(
            name="q107_laplace_threshold",
            params={
                "mode": "laplace_threshold",
                "use_quantile_calibration": False,
                "alpha": 1.0,
                "k_sd": 2.0,
            },
            expected=0.0591057466,  # exp(-2*sqrt(2))
        ),
        AnchorCase(
            name="q108_floor_discretization",
            params={
                "mode": "floor_discretization",
                "use_quantile_calibration": False,
                "alpha": 0.5,
                "h": 1.0,
                "k_1": 2,
                "k_2": 2,
            },
            expected=0.1447236998,  # exp(-1) * (1 - exp(-0.5))
        ),
        AnchorCase(
            name="ex5_2_instant_failure_mixture",
            params={
                "mode": "instant_failure_mixture",
                "use_quantile_calibration": False,
                "alpha": 0.5,
                "p_0": 0.1,
                "u": 0.0,
                "v": 2.0,
            },
            expected=0.6689085029,  # 1 - 0.9 * exp(-1)
        ),
    ],
    invalid_param_cases=[
        {"mode": "survival_memoryless", "use_quantile_calibration": True, "t_0": 5.0, "q_0": 1.0, "s": 1.0, "t": 1.0},
        {"mode": "floor_discretization", "use_quantile_calibration": False, "alpha": 1.0, "h": 1.0, "k_1": 3, "k_2": 2},
    ],
)


# ---------------------------------------------------------------------------
# S05-G03: Competing & Sequential Exponential Service Booths
# ---------------------------------------------------------------------------

S05_G03_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["m", "alpha", "alpha_p", "k"],
    "properties": {
        "m": {
            "type": "integer",
            "minimum": 2,
            "maximum": 50,
            "description": "Number of parallel service booths m >= 2 (symbol: m). MC-safe: 2..12.",
        },
        "alpha": {
            "type": "number",
            "exclusiveMinimum": 0.0,
            "description": "Service rate of the m initial occupants (symbol: alpha; rate). MC-safe: 0.05..5.0.",
        },
        "alpha_p": {
            "type": "number",
            "exclusiveMinimum": 0.0,
            "description": "Service rate of the waiting customer (symbol: alpha'; rate). MC-safe: alpha_p/alpha in 0.2..5.0.",
        },
        "k": {
            "type": "integer",
            "minimum": 1,
            "description": "Minimum number of initial occupants finishing after waiting customer, 1 <= k <= m-1 (symbol: k).",
        },
    },
}


def validate_s05_g03(params: dict[str, Any]) -> None:
    m, k = params["m"], params["k"]
    if k >= m:
        raise ValueError(f"k ({k}) must satisfy 1 <= k <= m - 1 ({m - 1})")


def batch_s05_g03(
    params: dict[str, Any], batch_size: int, rng: np.random.Generator
) -> tuple[int, int]:
    m = int(params["m"])
    alpha = float(params["alpha"])
    alpha_p = float(params["alpha_p"])
    k = int(params["k"])

    rem = rng.exponential(1.0 / alpha, size=(batch_size, m))
    t_new = rng.exponential(1.0 / alpha_p, size=batch_size)
    first_free = rem.min(axis=1)
    finish_new = first_free + t_new
    n_after = (rem > finish_new[:, None]).sum(axis=1)
    return int((n_after >= k).sum()), batch_size


S05_G03_SPEC = SimulatorSpec(
    gen_id="S05-G03",
    section=5,
    title="Competing & Sequential Exponential Service Booths (Memoryless Ordering)",
    verification_mode="Exact",
    param_schema=S05_G03_SCHEMA,
    validate_fn=validate_s05_g03,
    batch_fn=batch_s05_g03,
    method_flags=[],
    anchor_tests=[
        AnchorCase(
            name="q106_symmetric_two_booths",
            params={"m": 2, "alpha": 0.125, "alpha_p": 0.125, "k": 1},
            expected=0.5,  # (2 - 1) / 2
        ),
        AnchorCase(
            name="asymmetric_three_booths",
            params={"m": 3, "alpha": 1.0, "alpha_p": 2.0, "k": 2},
            expected=0.5,  # alpha_p / (alpha_p + 2*alpha) = 2 / 4
        ),
    ],
    invalid_param_cases=[
        {"m": 3, "alpha": 1.0, "alpha_p": 1.0, "k": 3},
        {"m": 1, "alpha": 1.0, "alpha_p": 1.0, "k": 1},
    ],
)


# ---------------------------------------------------------------------------
# S05-G04: Gamma / Erlang Waiting Times, Positive Scaling & Thinned Arrivals
# ---------------------------------------------------------------------------

S05_G04_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["mode", "r", "lambda_rate", "c", "query_mode"],
    "properties": {
        "mode": {
            "type": "string",
            "enum": ["direct_gamma", "thinned_arrivals"],
            "description": "Waiting-time DGP mode (symbol: mode). MC-safe: either.",
        },
        "r": {
            "type": "number",
            "exclusiveMinimum": 0.0,
            "description": "Gamma shape / target retained event count r > 0; must be integer >= 1 for thinned_arrivals (symbol: r). MC-safe: 1..30.",
        },
        "lambda_rate": {
            "type": "number",
            "exclusiveMinimum": 0.0,
            "description": "Base arrival rate lambda_rate > 0 (symbol: lambda_rate; rate). MC-safe: 0.01..250.",
        },
        "p": {
            "type": ["number", "null"],
            "exclusiveMinimum": 0.0,
            "maximum": 1.0,
            "description": "Retention probability p in (0, 1] for thinned_arrivals; 1.0 or null for direct_gamma (symbol: p). MC-safe: 0.01..1.0.",
        },
        "c": {
            "type": "number",
            "exclusiveMinimum": 0.0,
            "description": "Positive scaling factor c > 0 in Y = c*X (symbol: c). MC-safe: 0.1..20.",
        },
        "query_mode": {
            "type": "string",
            "enum": ["interval", "mean_multiple"],
            "description": "Target event query mode (symbol: query_mode).",
        },
        "u": {
            "type": ["number", "null"],
            "minimum": 0.0,
            "description": "Lower interval bound u >= 0 when query_mode='interval' (symbol: u).",
        },
        "v": {
            "type": ["number", "null"],
            "exclusiveMinimum": 0.0,
            "description": "Upper interval bound v > u when query_mode='interval'; null means +infinity (symbol: v).",
        },
        "k_mean": {
            "type": ["number", "null"],
            "exclusiveMinimum": 0.0,
            "description": "Mean multiplier k_mean > 0 for P(Y > k_mean * E[Y]) when query_mode='mean_multiple' (symbol: k_mean). MC-safe: 0.5..2.0.",
        },
    },
}


def validate_s05_g04(params: dict[str, Any]) -> None:
    mode = params["mode"]
    r = float(params["r"])
    if mode == "thinned_arrivals":
        if not r.is_integer() or r < 1.0:
            raise ValueError(f"r must be an integer >= 1 for thinned_arrivals (got {r})")
        p = params.get("p")
        if p is None or not (0.0 < p <= 1.0):
            raise ValueError("p must satisfy 0 < p <= 1 for thinned_arrivals")
    else:
        p = params.get("p")
        if p is not None and p != 1.0:
            raise ValueError("p must be 1.0 or null for direct_gamma")

    qmode = params["query_mode"]
    if qmode == "interval":
        u, v = params.get("u"), params.get("v")
        if u is None or u < 0.0:
            raise ValueError("u must be >= 0 when query_mode='interval'")
        if v is not None and v <= u:
            raise ValueError("v must be > u (or null for +inf) when query_mode='interval'")
    else:
        k_mean = params.get("k_mean")
        if k_mean is None or k_mean <= 0.0:
            raise ValueError("k_mean must be > 0 when query_mode='mean_multiple'")


def batch_s05_g04(
    params: dict[str, Any], batch_size: int, rng: np.random.Generator
) -> tuple[int, int]:
    mode = params["mode"]
    r = float(params["r"])
    lam = float(params["lambda_rate"])
    c = float(params["c"])

    if mode == "direct_gamma":
        p_eff = 1.0
        if r.is_integer() and int(r) <= 30:
            r_int = int(r)
            x = rng.exponential(1.0 / lam, size=(batch_size, r_int)).sum(axis=1)
        else:
            x = rng.gamma(r, 1.0 / lam, size=batch_size)
    else:
        r_int = int(r)
        p_eff = float(params["p"])
        if r_int / p_eff <= 300.0:
            # Primitive unthinned arrival stream with Bernoulli(p) acceptance
            x = np.zeros(batch_size, dtype=np.float64)
            cnt = np.zeros(batch_size, dtype=np.int64)
            active = np.arange(batch_size)
            while active.size > 0:
                m_act = active.size
                x[active] += rng.exponential(1.0 / lam, size=m_act)
                cnt[active] += rng.random(size=m_act) <= p_eff
                active = active[cnt[active] < r_int]
        else:
            # For very small p (e.g. Q110: r=25, p=0.015), sum r i.i.d. thinned interarrivals
            x = rng.exponential(1.0 / (lam * p_eff), size=(batch_size, r_int)).sum(axis=1)

    y = c * x
    if params["query_mode"] == "interval":
        u = float(params["u"])
        v = params.get("v")
        mask = (y >= u) if v is None else ((y >= u) & (y <= float(v)))
    else:
        k_mean = float(params["k_mean"])
        mean_y = c * r / (p_eff * lam)
        mask = y > k_mean * mean_y
    return int(mask.sum()), batch_size


S05_G04_SPEC = SimulatorSpec(
    gen_id="S05-G04",
    section=5,
    title="Gamma / Erlang Waiting Times, Positive Scaling & Thinned-Arrival Times",
    verification_mode="Exact",
    param_schema=S05_G04_SCHEMA,
    validate_fn=validate_s05_g04,
    batch_fn=batch_s05_g04,
    method_flags=[],
    anchor_tests=[
        AnchorCase(
            name="q110_thinned_mean_multiple",
            params={
                "mode": "thinned_arrivals",
                "r": 25,
                "lambda_rate": 200.0,
                "p": 0.015,
                "c": 1.0,
                "query_mode": "mean_multiple",
                "k_mean": 1.0,
            },
            expected=0.4733984686,  # P(Gamma(25, 3) > 25/3)
        ),
        AnchorCase(
            name="q110_thinned_interval",
            params={
                "mode": "thinned_arrivals",
                "r": 25,
                "lambda_rate": 200.0,
                "p": 0.015,
                "c": 1.0,
                "query_mode": "interval",
                "u": 0.0,
                "v": 10.0,
            },
            expected=0.8427579728,  # P(Gamma(25, 3) <= 10)
        ),
        AnchorCase(
            name="q109_direct_gamma_scaled",
            params={
                "mode": "direct_gamma",
                "r": 3,
                "lambda_rate": 2.0,
                "p": 1.0,
                "c": 4.0,
                "query_mode": "interval",
                "u": 0.0,
                "v": 6.0,
            },
            expected=0.5768099189,  # 1 - 8.5 * exp(-3)
        ),
        AnchorCase(
            name="thinned_small_r_moderate_p",
            params={
                "mode": "thinned_arrivals",
                "r": 2,
                "lambda_rate": 4.0,
                "p": 0.5,
                "c": 1.0,
                "query_mode": "interval",
                "u": 0.0,
                "v": 1.0,
            },
            expected=0.5939941503,  # 1 - 3 * exp(-2)
        ),
    ],
    invalid_param_cases=[
        {"mode": "thinned_arrivals", "r": 2.5, "lambda_rate": 10.0, "p": 0.5, "c": 1.0, "query_mode": "mean_multiple", "k_mean": 1.0},
        {"mode": "direct_gamma", "r": 3, "lambda_rate": 2.0, "p": 0.5, "c": 1.0, "query_mode": "interval", "u": 0.0, "v": 5.0},
    ],
)


# ---------------------------------------------------------------------------
# S05-G05: Normal Standardization, Density Identification & Multiple Exceedances
# ---------------------------------------------------------------------------

S05_G05_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["mode", "m", "k_1", "k_2"],
    "properties": {
        "mode": {
            "type": "string",
            "enum": [
                "direct_normal",
                "density_identification",
                "symmetric_quantile_interval",
            ],
            "description": "Normal parameterization mode (symbol: mode). MC-safe: any valid mode.",
        },
        "mu": {
            "type": ["number", "null"],
            "description": "Normal mean mu for direct_normal and symmetric_quantile_interval (symbol: mu). MC-safe: -200..200.",
        },
        "sigma": {
            "type": ["number", "null"],
            "exclusiveMinimum": 0.0,
            "description": "Normal standard deviation sigma > 0 (not variance) for direct_normal and symmetric_quantile_interval (symbol: sigma). MC-safe: 0.1..50.",
        },
        "a_quad": {
            "type": ["number", "null"],
            "exclusiveMinimum": 0.0,
            "description": "Quadratic coefficient a_quad > 0 in exp(-a_quad*x^2 - b_lin*x) for density_identification (symbol: A_quad). MC-safe: 0.2..20.",
        },
        "b_lin": {
            "type": ["number", "null"],
            "description": "Linear coefficient b_lin in exp(-a_quad*x^2 - b_lin*x) for density_identification (symbol: B_lin). MC-safe: |B_lin|/A_quad <= 10.",
        },
        "m": {
            "type": "integer",
            "minimum": 1,
            "maximum": 50,
            "description": "Number of i.i.d. Normal observations m >= 1 (symbol: m). MC-safe: 1..20.",
        },
        "u": {
            "type": ["number", "null"],
            "description": "Lower interval bound u for direct_normal and density_identification; null means -infinity (symbol: u).",
        },
        "v": {
            "type": ["number", "null"],
            "description": "Upper interval bound v for direct_normal and density_identification; null means +infinity (symbol: v).",
        },
        "p_0": {
            "type": ["number", "null"],
            "exclusiveMinimum": 0.0,
            "exclusiveMaximum": 1.0,
            "description": "Target central coverage p_0 in (0, 1) for symmetric_quantile_interval (symbol: p_0). MC-safe: 0.1..0.98.",
        },
        "k_1": {
            "type": "integer",
            "minimum": 0,
            "description": "Lower count bound k_1 >= 0 for K = #{i: u <= X_i <= v} (symbol: k_1).",
        },
        "k_2": {
            "type": "integer",
            "minimum": 0,
            "description": "Upper count bound k_2 >= k_1, k_2 <= m (symbol: k_2).",
        },
    },
}


def validate_s05_g05(params: dict[str, Any]) -> None:
    mode = params["mode"]
    m, k_1, k_2 = params["m"], params["k_1"], params["k_2"]
    if not (0 <= k_1 <= k_2 <= m):
        raise ValueError(f"k_1, k_2 must satisfy 0 <= k_1 <= k_2 <= m ({m})")

    if mode in ("direct_normal", "symmetric_quantile_interval"):
        mu, sigma = params.get("mu"), params.get("sigma")
        if mu is None:
            raise ValueError(f"mu is required for mode={mode}")
        if sigma is None or sigma <= 0.0:
            raise ValueError(f"sigma must be > 0 for mode={mode}")
    else:
        a_quad, b_lin = params.get("a_quad"), params.get("b_lin")
        if a_quad is None or a_quad <= 0.0:
            raise ValueError("a_quad must be > 0 for density_identification")
        if b_lin is None:
            raise ValueError("b_lin is required for density_identification")

    if mode == "symmetric_quantile_interval":
        p_0 = params.get("p_0")
        if p_0 is None or not (0.0 < p_0 < 1.0):
            raise ValueError("p_0 must be in (0, 1) for symmetric_quantile_interval")
    else:
        u, v = params.get("u"), params.get("v")
        if u is not None and v is not None and v <= u:
            raise ValueError("v must be > u when both are finite")


def _sample_quad_exp_kernel(
    a_quad: float, b_lin: float, total_n: int, rng: np.random.Generator
) -> np.ndarray:
    """Laplace-envelope rejection sampler for unnormalized exp(-a_quad*x^2 - b_lin*x)."""
    x0 = -b_lin / (2.0 * a_quad)
    lam = math.sqrt(2.0 * a_quad)
    chunks: list[np.ndarray] = []
    collected = 0
    while collected < total_n:
        need = total_n - collected
        prop_n = max(int(need * 1.45), 1024)
        sgn = np.where(rng.random(prop_n) < 0.5, 1.0, -1.0)
        dy = rng.exponential(1.0 / lam, size=prop_n)
        y = x0 + sgn * dy
        u3 = rng.random(prop_n)
        acc_prob = np.exp(-a_quad * (dy * dy) + lam * dy - 0.5)
        acc = y[u3 <= acc_prob]
        if acc.size:
            chunks.append(acc)
            collected += acc.size
    return np.concatenate(chunks)[:total_n]


def batch_s05_g05(
    params: dict[str, Any], batch_size: int, rng: np.random.Generator
) -> tuple[int, int]:
    mode = params["mode"]
    m = int(params["m"])
    k_1 = int(params["k_1"])
    k_2 = int(params["k_2"])

    if mode == "density_identification":
        a_quad = float(params["a_quad"])
        b_lin = float(params["b_lin"])
        x = _sample_quad_exp_kernel(a_quad, b_lin, batch_size * m, rng).reshape(batch_size, m)
        u_eff = params.get("u")
        v_eff = params.get("v")
    else:
        mu = float(params["mu"])
        sigma = float(params["sigma"])
        x = rng.normal(mu, sigma, size=(batch_size, m))
        if mode == "symmetric_quantile_interval":
            p_0 = float(params["p_0"])
            d = sigma * _norm_quantile(0.5 * (1.0 + p_0))
            u_eff = mu - d
            v_eff = mu + d
        else:
            u_eff = params.get("u")
            v_eff = params.get("v")

    in_int = np.ones((batch_size, m), dtype=bool)
    if u_eff is not None:
        in_int &= x >= float(u_eff)
    if v_eff is not None:
        in_int &= x <= float(v_eff)
    counts = in_int.sum(axis=1)
    hits = int(((counts >= k_1) & (counts <= k_2)).sum())
    return hits, batch_size


S05_G05_SPEC = SimulatorSpec(
    gen_id="S05-G05",
    section=5,
    title="Normal Standardization, Density Identification & Multiple i.i.d. Normal Exceedances",
    verification_mode="Exact",
    param_schema=S05_G05_SCHEMA,
    validate_fn=validate_s05_g05,
    batch_fn=batch_s05_g05,
    method_flags=["rejection_pdf"],
    anchor_tests=[
        AnchorCase(
            name="ex5_4_direct_normal",
            params={"mode": "direct_normal", "mu": 10.0, "sigma": 5.0, "m": 1, "u": None, "v": 8.0, "k_1": 1, "k_2": 1},
            expected=0.3445782584,  # Phi(-0.4)
        ),
        AnchorCase(
            name="q118b_direct_normal_interval",
            params={"mode": "direct_normal", "mu": 35.5, "sigma": 4.8, "m": 1, "u": 30.0, "v": 40.0, "k_1": 1, "k_2": 1},
            expected=0.6998172281,  # Phi(0.9375) - Phi(-1.145833)
        ),
        AnchorCase(
            name="q119_symmetric_quantile_interval",
            params={"mode": "symmetric_quantile_interval", "mu": 110.0, "sigma": 20.0, "m": 1, "p_0": 0.5, "k_1": 1, "k_2": 1},
            expected=0.5,
        ),
        AnchorCase(
            name="q121_density_identification",
            params={
                "mode": "density_identification",
                "a_quad": math.pi ** 2,
                "b_lin": 2.0 * math.pi,
                "m": 1,
                "u": None,
                "v": 0.0,
                "k_1": 1,
                "k_2": 1,
            },
            expected=0.9213503965,  # Phi(sqrt(2))
        ),
        AnchorCase(
            name="q124_multiple_exceedances",
            params={"mode": "direct_normal", "mu": 172.0, "sigma": 9.0, "m": 5, "u": 185.0, "v": None, "k_1": 3, "k_2": 3},
            expected=0.0035157915,  # C(5,3) * p^3 * (1-p)^2
        ),
    ],
    invalid_param_cases=[
        {"mode": "direct_normal", "mu": 0.0, "sigma": -1.0, "m": 1, "u": 0.0, "v": 1.0, "k_1": 1, "k_2": 1},
        {"mode": "density_identification", "a_quad": 1.0, "b_lin": 0.0, "m": 3, "u": 0.0, "v": 1.0, "k_1": 2, "k_2": 4},
    ],
)


# ---------------------------------------------------------------------------
# S05-G06: Beta Distribution Probabilities via Direct, Kernel & Moment Matching
# ---------------------------------------------------------------------------

S05_G06_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["mode", "query_mode"],
    "properties": {
        "mode": {
            "type": "string",
            "enum": ["direct", "kernel_moments", "mean_var_matched"],
            "description": "Beta parameter specification mode (symbol: mode). MC-safe: any valid mode.",
        },
        "alpha": {
            "type": ["number", "null"],
            "exclusiveMinimum": 0.0,
            "description": "First Beta shape parameter alpha > 0 when mode='direct' (symbol: alpha). MC-safe: 0.5..40.",
        },
        "beta": {
            "type": ["number", "null"],
            "exclusiveMinimum": 0.0,
            "description": "Second Beta shape parameter beta > 0 when mode='direct' (symbol: beta). MC-safe: 0.5..40.",
        },
        "p_1": {
            "type": ["number", "null"],
            "exclusiveMinimum": -1.0,
            "description": "Exponent p_1 > -1 in x^{p_1}(1-x)^{p_2} when mode='kernel_moments' (symbol: p_1). MC-safe: 0..25.",
        },
        "p_2": {
            "type": ["number", "null"],
            "exclusiveMinimum": -1.0,
            "description": "Exponent p_2 > -1 in x^{p_1}(1-x)^{p_2} when mode='kernel_moments' (symbol: p_2). MC-safe: 0..25.",
        },
        "mu_given": {
            "type": ["number", "null"],
            "exclusiveMinimum": 0.0,
            "exclusiveMaximum": 1.0,
            "description": "Target mean mu_given in (0, 1) when mode='mean_var_matched' (symbol: mu_given). MC-safe: 0.1..0.9.",
        },
        "var_given": {
            "type": ["number", "null"],
            "exclusiveMinimum": 0.0,
            "description": "Target variance 0 < var_given < mu_given*(1 - mu_given) when mode='mean_var_matched' (symbol: var_given).",
        },
        "query_mode": {
            "type": "string",
            "enum": ["interval", "moment_threshold"],
            "description": "Target event query mode (symbol: query_mode).",
        },
        "u": {
            "type": ["number", "null"],
            "minimum": 0.0,
            "maximum": 1.0,
            "description": "Lower interval bound 0 <= u < v <= 1 when query_mode='interval' (symbol: u).",
        },
        "v": {
            "type": ["number", "null"],
            "minimum": 0.0,
            "maximum": 1.0,
            "description": "Upper interval bound 0 <= u < v <= 1 when query_mode='interval' (symbol: v).",
        },
        "k_sd": {
            "type": ["number", "null"],
            "exclusiveMinimum": 0.0,
            "description": "Standard deviation multiplier k_sd > 0 when query_mode='moment_threshold' (symbol: k_sd). MC-safe: 0.3..2.5.",
        },
    },
}


def validate_s05_g06(params: dict[str, Any]) -> None:
    mode = params["mode"]
    if mode == "direct":
        alpha, beta = params.get("alpha"), params.get("beta")
        if alpha is None or alpha <= 0.0 or beta is None or beta <= 0.0:
            raise ValueError("alpha and beta must be > 0 for mode='direct'")
    elif mode == "kernel_moments":
        p_1, p_2 = params.get("p_1"), params.get("p_2")
        if p_1 is None or p_1 <= -1.0 or p_2 is None or p_2 <= -1.0:
            raise ValueError("p_1 and p_2 must be > -1 for mode='kernel_moments'")
    else:
        mu_g, var_g = params.get("mu_given"), params.get("var_given")
        if mu_g is None or not (0.0 < mu_g < 1.0):
            raise ValueError("mu_given must be in (0, 1) for mode='mean_var_matched'")
        if var_g is None or not (0.0 < var_g < mu_g * (1.0 - mu_g)):
            raise ValueError("var_given must satisfy 0 < var_given < mu_given*(1 - mu_given)")

    if params["query_mode"] == "interval":
        u, v = params.get("u"), params.get("v")
        if u is None or v is None or not (0.0 <= u < v <= 1.0):
            raise ValueError("u, v must satisfy 0 <= u < v <= 1 when query_mode='interval'")
    else:
        k_sd = params.get("k_sd")
        if k_sd is None or k_sd <= 0.0:
            raise ValueError("k_sd must be > 0 when query_mode='moment_threshold'")


def batch_s05_g06(
    params: dict[str, Any], batch_size: int, rng: np.random.Generator
) -> tuple[int, int]:
    mode = params["mode"]
    if mode == "direct":
        a_par = float(params["alpha"])
        b_par = float(params["beta"])
        x = rng.beta(a_par, b_par, size=batch_size)
    elif mode == "kernel_moments":
        p_1 = float(params["p_1"])
        p_2 = float(params["p_2"])
        a_par = p_1 + 1.0
        b_par = p_2 + 1.0
        if p_1 >= 0.0 and p_2 >= 0.0:
            if p_1 == 0.0 or p_2 == 0.0:
                m_bound = 1.0
            else:
                m_bound = ((p_1 / (p_1 + p_2)) ** p_1) * ((p_2 / (p_1 + p_2)) ** p_2)

            def unnorm_kernel(xs: np.ndarray) -> np.ndarray:
                return (xs ** p_1) * ((1.0 - xs) ** p_2)

            x = rejection_sample_1d(unnorm_kernel, 0.0, 1.0, m_bound, batch_size, rng)
        else:
            x = rng.beta(a_par, b_par, size=batch_size)
    else:
        mu_g = float(params["mu_given"])
        var_g = float(params["var_given"])
        s_sum = (mu_g * (1.0 - mu_g)) / var_g - 1.0
        a_par = mu_g * s_sum
        b_par = (1.0 - mu_g) * s_sum
        x = rng.beta(a_par, b_par, size=batch_size)

    if params["query_mode"] == "interval":
        u = float(params["u"])
        v = float(params["v"])
        mask = (x >= u) & (x <= v)
    else:
        k_sd = float(params["k_sd"])
        mu_x = a_par / (a_par + b_par)
        sd_x = math.sqrt(a_par * b_par / (((a_par + b_par) ** 2) * (a_par + b_par + 1.0)))
        mask = np.abs(x - mu_x) >= k_sd * sd_x
    return int(mask.sum()), batch_size


S05_G06_SPEC = SimulatorSpec(
    gen_id="S05-G06",
    section=5,
    title="Beta Distribution Probabilities via Direct Parameters, Kernel & Moment Matching",
    verification_mode="Exact",
    param_schema=S05_G06_SCHEMA,
    validate_fn=validate_s05_g06,
    batch_fn=batch_s05_g06,
    method_flags=["rejection_pdf"],
    anchor_tests=[
        AnchorCase(
            name="q114_direct_beta",
            params={"mode": "direct", "alpha": 20.0, "beta": 13.0, "query_mode": "interval", "u": 0.6, "v": 1.0},
            expected=0.5381934002,  # 1 - I_{0.6}(20, 13)
        ),
        AnchorCase(
            name="q115_mean_var_matched",
            params={
                "mode": "mean_var_matched",
                "mu_given": 1.0 / 3.0,
                "var_given": 1.0 / 18.0,
                "query_mode": "interval",
                "u": 7.0 / 12.0,
                "v": 1.0,
            },
            expected=0.1736111111,  # (5/12)^2
        ),
        AnchorCase(
            name="q113_kernel_moments",
            params={"mode": "kernel_moments", "p_1": 4.0, "p_2": 5.0, "query_mode": "interval", "u": 0.0, "v": 0.5},
            expected=0.623046875,  # 638 / 1024
        ),
        AnchorCase(
            name="beta_moment_threshold",
            params={"mode": "direct", "alpha": 2.0, "beta": 5.0, "query_mode": "moment_threshold", "k_sd": 1.5},
            expected=0.1156184809,  # P(|X - 2/7| >= 1.5*sd)
        ),
    ],
    invalid_param_cases=[
        {"mode": "mean_var_matched", "mu_given": 0.5, "var_given": 0.25, "query_mode": "interval", "u": 0.0, "v": 0.5},
        {"mode": "direct", "alpha": 2.0, "beta": 3.0, "query_mode": "interval", "u": 0.7, "v": 0.5},
    ],
)


# ---------------------------------------------------------------------------
# S05-G07: Weibull & Pareto Tail Probabilities, Moments & Censored min(X, M)
# ---------------------------------------------------------------------------

S05_G07_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["base_dist", "transform_mode", "query_mode"],
    "properties": {
        "base_dist": {
            "type": "string",
            "enum": ["weibull", "pareto", "exp"],
            "description": "Baseline nonnegative distribution (symbol: base_dist). MC-safe: any valid.",
        },
        "transform_mode": {
            "type": "string",
            "enum": ["raw", "power_scale", "capped"],
            "description": "Transformation mode: raw Y=X, power_scale Y=(X/beta)^gamma (weibull only), or capped Y=min(X, M) (symbol: transform_mode).",
        },
        "beta": {
            "type": ["number", "null"],
            "exclusiveMinimum": 0.0,
            "description": "Weibull scale parameter beta > 0 (symbol: beta). MC-safe: 0.5..100.",
        },
        "alpha": {
            "type": ["number", "null"],
            "exclusiveMinimum": 0.0,
            "description": "Pareto minimum threshold alpha > 0 (symbol: alpha). MC-safe: 1..500.",
        },
        "gamma": {
            "type": ["number", "null"],
            "exclusiveMinimum": 0.0,
            "description": "Shape parameter gamma > 0 for weibull or pareto (symbol: gamma). MC-safe: 0.5..6.0.",
        },
        "alpha_exp": {
            "type": ["number", "null"],
            "exclusiveMinimum": 0.0,
            "description": "Exponential rate alpha_exp > 0 for base_dist='exp' (symbol: alpha_exp; rate). MC-safe: 0.1..10.",
        },
        "cap_m": {
            "type": ["number", "null"],
            "exclusiveMinimum": 0.0,
            "description": "Capping threshold cap_m > 0 (cap_m > alpha for pareto) when transform_mode='capped' (symbol: M).",
        },
        "query_mode": {
            "type": "string",
            "enum": ["interval", "moment_threshold"],
            "description": "Target event query mode (symbol: query_mode).",
        },
        "u": {
            "type": ["number", "null"],
            "minimum": 0.0,
            "description": "Lower interval bound u >= 0 when query_mode='interval' (symbol: u).",
        },
        "v": {
            "type": ["number", "null"],
            "minimum": 0.0,
            "description": "Upper interval bound v when query_mode='interval' (u=v=cap_m allowed for capped; null means +inf) (symbol: v).",
        },
        "n": {
            "type": ["integer", "null"],
            "minimum": 1,
            "description": "Moment order n >= 1 (n < gamma for raw pareto) when query_mode='moment_threshold' (symbol: n). MC-safe: 1..2.",
        },
        "c_m": {
            "type": ["number", "null"],
            "exclusiveMinimum": 0.0,
            "description": "Moment-threshold multiplier c_m > 0 for P(Y > c_m * (E[Y^n])^(1/n)) (symbol: c_m). MC-safe: 0.5..3.0.",
        },
    },
}


def validate_s05_g07(params: dict[str, Any]) -> None:
    bdist = params["base_dist"]
    tmode = params["transform_mode"]
    if tmode == "power_scale" and bdist != "weibull":
        raise ValueError("transform_mode='power_scale' is only valid when base_dist='weibull'")

    if bdist == "weibull":
        beta, gamma = params.get("beta"), params.get("gamma")
        if beta is None or beta <= 0.0 or gamma is None or gamma <= 0.0:
            raise ValueError("beta > 0 and gamma > 0 are required for base_dist='weibull'")
    elif bdist == "pareto":
        alpha, gamma = params.get("alpha"), params.get("gamma")
        if alpha is None or alpha <= 0.0 or gamma is None or gamma <= 0.0:
            raise ValueError("alpha > 0 and gamma > 0 are required for base_dist='pareto'")
    else:
        alpha_exp = params.get("alpha_exp")
        if alpha_exp is None or alpha_exp <= 0.0:
            raise ValueError("alpha_exp > 0 is required for base_dist='exp'")

    if tmode == "capped":
        cap_m = params.get("cap_m")
        if cap_m is None or cap_m <= 0.0:
            raise ValueError("cap_m > 0 is required when transform_mode='capped'")
        if bdist == "pareto" and cap_m <= float(params["alpha"]):
            raise ValueError("cap_m must be > alpha when base_dist='pareto' and transform_mode='capped'")

    if params["query_mode"] == "interval":
        u, v = params.get("u"), params.get("v")
        if u is None or u < 0.0:
            raise ValueError("u >= 0 is required when query_mode='interval'")
        if v is not None:
            if tmode == "capped":
                if v < u:
                    raise ValueError("v must be >= u for capped interval")
            elif v <= u:
                raise ValueError("v must be > u for uncapped interval")
    else:
        n, c_m = params.get("n"), params.get("c_m")
        if n is None or n < 1:
            raise ValueError("n >= 1 is required when query_mode='moment_threshold'")
        if c_m is None or c_m <= 0.0:
            raise ValueError("c_m > 0 is required when query_mode='moment_threshold'")
        if bdist == "pareto" and tmode == "raw" and n >= float(params["gamma"]):
            raise ValueError("n < gamma is required for finite E[X^n] in raw Pareto")


def _capped_nth_moment(params: dict[str, Any], n: int) -> float:
    """Compute E[min(X, M)^n] via 64-point Gauss-Legendre tail integral."""
    cap_m = float(params["cap_m"])
    bdist = params["base_dist"]
    nodes, weights = np.polynomial.legendre.leggauss(64)
    if bdist == "pareto":
        alpha = float(params["alpha"])
        gamma = float(params["gamma"])
        half = 0.5 * (cap_m - alpha)
        mid = 0.5 * (cap_m + alpha)
        ys = mid + half * nodes
        surv = (alpha / ys) ** gamma
        integral = float(np.sum(weights * (ys ** (n - 1)) * surv)) * half
        return (alpha ** n) + n * integral
    half = 0.5 * cap_m
    ys = half * (nodes + 1.0)
    if bdist == "weibull":
        beta = float(params["beta"])
        gamma = float(params["gamma"])
        surv = np.exp(-((ys / beta) ** gamma))
    else:
        alpha_exp = float(params["alpha_exp"])
        surv = np.exp(-alpha_exp * ys)
    integral = float(np.sum(weights * (ys ** (n - 1)) * surv)) * half
    return n * integral


def batch_s05_g07(
    params: dict[str, Any], batch_size: int, rng: np.random.Generator
) -> tuple[int, int]:
    bdist = params["base_dist"]
    tmode = params["transform_mode"]

    if bdist == "weibull":
        beta = float(params["beta"])
        gamma = float(params["gamma"])
        x = beta * rng.weibull(gamma, size=batch_size)
    elif bdist == "pareto":
        alpha = float(params["alpha"])
        gamma = float(params["gamma"])
        x = alpha * (1.0 + rng.pareto(gamma, size=batch_size))
    else:
        alpha_exp = float(params["alpha_exp"])
        x = rng.exponential(1.0 / alpha_exp, size=batch_size)

    if tmode == "raw":
        y = x
    elif tmode == "power_scale":
        y = (x / float(params["beta"])) ** float(params["gamma"])
    else:
        y = np.minimum(x, float(params["cap_m"]))

    if params["query_mode"] == "interval":
        u = float(params["u"])
        v = params.get("v")
        mask = (y >= u) if v is None else ((y >= u) & (y <= float(v)))
    else:
        n = int(params["n"])
        c_m = float(params["c_m"])
        if tmode == "power_scale":
            eyn = _int_prod(n)
        elif tmode == "capped":
            eyn = _capped_nth_moment(params, n)
        elif bdist == "weibull":
            eyn = (float(params["beta"]) ** n) * _lanczos_g_fn(1.0 + n / float(params["gamma"]))
        elif bdist == "pareto":
            alpha = float(params["alpha"])
            gamma = float(params["gamma"])
            eyn = (gamma * (alpha ** n)) / (gamma - n)
        else:
            eyn = _int_prod(n) / (float(params["alpha_exp"]) ** n)
        thresh = c_m * (eyn ** (1.0 / n))
        mask = y > thresh
    return int(mask.sum()), batch_size


S05_G07_SPEC = SimulatorSpec(
    gen_id="S05-G07",
    section=5,
    title="Weibull & Pareto Tail Probabilities, Moments & Censored Minimum min(X, M)",
    verification_mode="Exact",
    param_schema=S05_G07_SCHEMA,
    validate_fn=validate_s05_g07,
    batch_fn=batch_s05_g07,
    method_flags=[],
    anchor_tests=[
        AnchorCase(
            name="ex5_8_pareto_capped_moment",
            params={
                "base_dist": "pareto",
                "transform_mode": "capped",
                "alpha": 100.0,
                "gamma": 1.5,
                "cap_m": 500.0,
                "query_mode": "moment_threshold",
                "n": 1,
                "c_m": 1.0,
            },
            expected=0.3272989444,  # (100 / 210.55728)^1.5
        ),
        AnchorCase(
            name="ex5_8_pareto_cap_mass",
            params={
                "base_dist": "pareto",
                "transform_mode": "capped",
                "alpha": 100.0,
                "gamma": 1.5,
                "cap_m": 500.0,
                "query_mode": "interval",
                "u": 500.0,
                "v": 500.0,
            },
            expected=0.0894427191,  # (100 / 500)^1.5
        ),
        AnchorCase(
            name="q132_exp_capped_moment",
            params={
                "base_dist": "exp",
                "transform_mode": "capped",
                "alpha_exp": 1.0,
                "cap_m": 5.0,
                "query_mode": "moment_threshold",
                "n": 1,
                "c_m": 1.0,
            },
            expected=0.3703665630,  # exp(-(1 - exp(-5)))
        ),
        AnchorCase(
            name="q126_weibull_power_scale",
            params={
                "base_dist": "weibull",
                "transform_mode": "power_scale",
                "beta": 10.0,
                "gamma": 2.0,
                "query_mode": "interval",
                "u": 0.5,
                "v": 2.0,
            },
            expected=0.4711953765,  # exp(-0.5) - exp(-2)
        ),
        AnchorCase(
            name="q117_pareto_raw_moment",
            params={
                "base_dist": "pareto",
                "transform_mode": "raw",
                "alpha": 2.0,
                "gamma": 3.0,
                "query_mode": "moment_threshold",
                "n": 2,
                "c_m": 1.0,
            },
            expected=0.1924500897,  # (2 / (2*sqrt(3)))^3
        ),
        AnchorCase(
            name="weibull_raw_moment",
            params={
                "base_dist": "weibull",
                "transform_mode": "raw",
                "beta": 2.0,
                "gamma": 1.5,
                "query_mode": "moment_threshold",
                "n": 2,
                "c_m": 1.2,
            },
            expected=0.2235034325,  # exp(-(1.2 * sqrt(4*Gamma(1 + 2/1.5)) / 2)^1.5)
        ),
    ],
    invalid_param_cases=[
        {"base_dist": "pareto", "transform_mode": "raw", "alpha": 2.0, "gamma": 2.0, "query_mode": "moment_threshold", "n": 2, "c_m": 1.0},
        {"base_dist": "exp", "transform_mode": "power_scale", "alpha_exp": 1.0, "query_mode": "interval", "u": 0.0, "v": 1.0},
    ],
)


# ---------------------------------------------------------------------------
# S05-G08: Monotone Univariate Transformations, Lognormal & Inverse-Transform
# ---------------------------------------------------------------------------

S05_G08_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["base_dist", "transform_mode", "query_mode"],
    "properties": {
        "base_dist": {
            "type": "string",
            "enum": ["uniform", "exp", "pareto", "normal"],
            "description": "Continuous base distribution for X (symbol: base_dist). MC-safe: any valid.",
        },
        "transform_mode": {
            "type": "string",
            "enum": ["tan", "exp", "log_base", "linear", "inv_cdf"],
            "description": "Strictly monotone transformation Y = psi(X) (symbol: transform_mode).",
        },
        "a": {
            "type": ["number", "null"],
            "description": "Lower Uniform bound a < b when base_dist='uniform' (symbol: a).",
        },
        "b": {
            "type": ["number", "null"],
            "description": "Upper Uniform bound b > a when base_dist='uniform' (symbol: b).",
        },
        "alpha": {
            "type": ["number", "null"],
            "exclusiveMinimum": 0.0,
            "description": "Rate for exp or minimum for pareto, alpha > 0 (symbol: alpha).",
        },
        "gamma": {
            "type": ["number", "null"],
            "exclusiveMinimum": 0.0,
            "description": "Pareto shape parameter gamma > 0 when base_dist='pareto' (symbol: gamma).",
        },
        "mu": {
            "type": ["number", "null"],
            "description": "Normal mean mu when base_dist='normal' in direct mode (symbol: mu).",
        },
        "sigma": {
            "type": ["number", "null"],
            "exclusiveMinimum": 0.0,
            "description": "Normal standard deviation sigma > 0 when base_dist='normal' in direct mode (symbol: sigma).",
        },
        "m_y": {
            "type": ["number", "null"],
            "exclusiveMinimum": 0.0,
            "description": "Lognormal target mean E[Y] = m_y > 0 for moment-matched normal+exp (symbol: m_Y).",
        },
        "s_y": {
            "type": ["number", "null"],
            "exclusiveMinimum": 0.0,
            "description": "Lognormal target sd(Y) = s_y > 0 for moment-matched normal+exp (symbol: s_Y).",
        },
        "b_log": {
            "type": ["number", "null"],
            "exclusiveMinimum": 0.0,
            "description": "Logarithm base b_log > 0, b_log != 1 when transform_mode='log_base' (use 1/e for -ln X) (symbol: b_log).",
        },
        "c_1": {
            "type": ["number", "null"],
            "description": "Linear slope c_1 != 0 in Y = c_1*X + c_0 when transform_mode='linear' (symbol: c_1).",
        },
        "c_0": {
            "type": ["number", "null"],
            "description": "Linear intercept c_0 in Y = c_1*X + c_0 when transform_mode='linear' (symbol: c_0).",
        },
        "inv_cdf_family": {
            "type": ["string", "null"],
            "enum": ["burr_lomax", "power_unit", None],
            "description": "Target inverse-CDF family when transform_mode='inv_cdf' (symbol: inv_cdf_family).",
        },
        "inv_beta": {
            "type": ["number", "null"],
            "exclusiveMinimum": 0.0,
            "description": "Scale beta > 0 for burr_lomax inverse-CDF F(y) = 1 - (1 + y/beta)^(-gamma) (symbol: beta).",
        },
        "inv_gamma": {
            "type": ["number", "null"],
            "exclusiveMinimum": 0.0,
            "description": "Shape gamma > 0 for burr_lomax inverse-CDF (symbol: gamma).",
        },
        "inv_p": {
            "type": ["number", "null"],
            "exclusiveMinimum": 0.0,
            "description": "Power exponent p > 0 for power_unit inverse-CDF F(y) = y^p on (0, 1) (symbol: p).",
        },
        "query_mode": {
            "type": "string",
            "enum": ["interval", "mean_multiple"],
            "description": "Target event query mode (symbol: query_mode).",
        },
        "u": {
            "type": ["number", "null"],
            "description": "Lower interval bound u when query_mode='interval'; null means -infinity (symbol: u).",
        },
        "v": {
            "type": ["number", "null"],
            "description": "Upper interval bound v when query_mode='interval'; null means +infinity (symbol: v).",
        },
        "k_m": {
            "type": ["number", "null"],
            "exclusiveMinimum": 0.0,
            "description": "Mean multiplier k_m > 0 for P(Y > k_m * E[Y]) when query_mode='mean_multiple' (symbol: k_m).",
        },
    },
}


def validate_s05_g08(params: dict[str, Any]) -> None:
    bdist = params["base_dist"]
    tmode = params["transform_mode"]

    if bdist == "uniform":
        a, b = params.get("a"), params.get("b")
        if a is None or b is None or a >= b:
            raise ValueError("a < b required for base_dist='uniform'")
        if tmode == "tan" and (a < -0.5 * math.pi - 1e-12 or b > 0.5 * math.pi + 1e-12):
            raise ValueError("uniform [a, b] must lie in [-pi/2, pi/2] for transform_mode='tan'")
        if tmode == "log_base" and a < 0.0:
            raise ValueError("a >= 0 required for uniform with transform_mode='log_base'")
    elif bdist == "exp":
        alpha = params.get("alpha")
        if alpha is None or alpha <= 0.0:
            raise ValueError("alpha > 0 required for base_dist='exp'")
    elif bdist == "pareto":
        alpha, gamma = params.get("alpha"), params.get("gamma")
        if alpha is None or alpha <= 0.0 or gamma is None or gamma <= 0.0:
            raise ValueError("alpha > 0 and gamma > 0 required for base_dist='pareto'")
    else:
        has_direct = params.get("mu") is not None and params.get("sigma") is not None
        has_mm = params.get("m_y") is not None and params.get("s_y") is not None
        if not (has_direct or has_mm):
            raise ValueError("Either (mu, sigma) or (m_y, s_y) must be provided for base_dist='normal'")
        if has_direct and float(params["sigma"]) <= 0.0:
            raise ValueError("sigma must be > 0")
        if has_mm and (float(params["m_y"]) <= 0.0 or float(params["s_y"]) <= 0.0):
            raise ValueError("m_y > 0 and s_y > 0 required")
        if has_mm and tmode != "exp":
            raise ValueError("(m_y, s_y) moment matching is only for Lognormal (transform_mode='exp')")
        if tmode == "log_base":
            raise ValueError("log_base requires positive X (cannot use base_dist='normal')")

    if tmode == "log_base":
        b_log = params.get("b_log")
        if b_log is None or b_log <= 0.0 or abs(b_log - 1.0) < 1e-12:
            raise ValueError("b_log > 0 and b_log != 1 required for transform_mode='log_base'")
    elif tmode == "linear":
        c_1, c_0 = params.get("c_1"), params.get("c_0")
        if c_1 is None or c_1 == 0.0 or c_0 is None:
            raise ValueError("c_1 != 0 and c_0 required for transform_mode='linear'")
    elif tmode == "inv_cdf":
        fam = params.get("inv_cdf_family")
        if fam == "burr_lomax":
            ib, ig = params.get("inv_beta"), params.get("inv_gamma")
            if ib is None or ib <= 0.0 or ig is None or ig <= 0.0:
                raise ValueError("inv_beta > 0 and inv_gamma > 0 required for burr_lomax")
        elif fam == "power_unit":
            ip = params.get("inv_p")
            if ip is None or ip <= 0.0:
                raise ValueError("inv_p > 0 required for power_unit")
        else:
            raise ValueError("inv_cdf_family must be 'burr_lomax' or 'power_unit' for inv_cdf")

    if params["query_mode"] == "interval":
        u, v = params.get("u"), params.get("v")
        if u is None and v is None:
            raise ValueError("At least one of u, v must be finite for interval query")
        if u is not None and v is not None and u >= v:
            raise ValueError("u < v required when both are finite")
    else:
        k_m = params.get("k_m")
        if k_m is None or k_m <= 0.0:
            raise ValueError("k_m > 0 required for mean_multiple")
        if tmode == "tan":
            raise ValueError("Cauchy (tan) has no finite mean for mean_multiple")


def batch_s05_g08(
    params: dict[str, Any], batch_size: int, rng: np.random.Generator
) -> tuple[int, int]:
    bdist = params["base_dist"]
    tmode = params["transform_mode"]

    if bdist == "uniform":
        a, b = float(params["a"]), float(params["b"])
        x = rng.uniform(a, b, size=batch_size)
        ex = 0.5 * (a + b)
    elif bdist == "exp":
        alpha = float(params["alpha"])
        x = rng.exponential(1.0 / alpha, size=batch_size)
        ex = 1.0 / alpha
    elif bdist == "pareto":
        alpha, gamma = float(params["alpha"]), float(params["gamma"])
        x = alpha * (1.0 + rng.pareto(gamma, size=batch_size))
        ex = (gamma * alpha / (gamma - 1.0)) if gamma > 1.0 else float("nan")
    else:
        if params.get("m_y") is not None and params.get("s_y") is not None:
            m_y, s_y = float(params["m_y"]), float(params["s_y"])
            var_x = math.log(1.0 + (s_y / m_y) ** 2)
            sigma_x = math.sqrt(var_x)
            mu_x = math.log(m_y) - 0.5 * var_x
        else:
            mu_x, sigma_x = float(params["mu"]), float(params["sigma"])
        x = rng.normal(mu_x, sigma_x, size=batch_size)
        ex = mu_x

    if tmode == "tan":
        y = np.tan(x)
        ey = float("nan")
    elif tmode == "exp":
        y = np.exp(x)
        ey = math.exp(mu_x + 0.5 * sigma_x * sigma_x) if bdist == "normal" else float("nan")
    elif tmode == "log_base":
        b_log = float(params["b_log"])
        y = np.log(x) / math.log(b_log)
        ey = 1.0 if (bdist == "uniform" and float(params["a"]) == 0.0 and float(params["b"]) == 1.0 and abs(b_log - math.exp(-1.0)) < 1e-9) else float("nan")
    elif tmode == "linear":
        c_1, c_0 = float(params["c_1"]), float(params["c_0"])
        y = c_1 * x + c_0
        ey = c_1 * ex + c_0
    else:
        u_draw = rng.random(batch_size)
        if params["inv_cdf_family"] == "burr_lomax":
            ib, ig = float(params["inv_beta"]), float(params["inv_gamma"])
            y = ib * ((1.0 - u_draw) ** (-1.0 / ig) - 1.0)
            ey = ib / (ig - 1.0) if ig > 1.0 else float("nan")
        else:
            ip = float(params["inv_p"])
            y = u_draw ** (1.0 / ip)
            ey = ip / (ip + 1.0)

    if params["query_mode"] == "interval":
        u, v = params.get("u"), params.get("v")
        mask = np.ones(batch_size, dtype=bool)
        if u is not None:
            mask &= y >= float(u)
        if v is not None:
            mask &= y <= float(v)
    else:
        if math.isnan(ey):
            raise ValueError("E[Y] is not available in closed form for this combination")
        mask = y > float(params["k_m"]) * ey
    return int(mask.sum()), batch_size


S05_G08_SPEC = SimulatorSpec(
    gen_id="S05-G08",
    section=5,
    title="Monotone Univariate Transformations, Lognormal & Inverse-Transform Sampling",
    verification_mode="Exact",
    param_schema=S05_G08_SCHEMA,
    validate_fn=validate_s05_g08,
    batch_fn=batch_s05_g08,
    method_flags=["inv_cdf"],
    anchor_tests=[
        AnchorCase(
            name="q134_lognormal_moment_matched",
            params={
                "base_dist": "normal",
                "transform_mode": "exp",
                "m_y": 120.0,
                "s_y": 36.0,
                "query_mode": "interval",
                "u": 0.0,
                "v": 100.0,
            },
            expected=0.3176466137,  # Phi((ln(100) - mu)/sigma)
        ),
        AnchorCase(
            name="q128_exp_log2",
            params={
                "base_dist": "exp",
                "alpha": 3.0,
                "transform_mode": "log_base",
                "b_log": 2.0,
                "query_mode": "interval",
                "u": 0.0,
                "v": 1.0,
            },
            expected=0.0473083162,  # exp(-3) - exp(-6)
        ),
        AnchorCase(
            name="q129_pareto_ln",
            params={
                "base_dist": "pareto",
                "alpha": 2.0,
                "gamma": 3.0,
                "transform_mode": "log_base",
                "b_log": math.e,
                "query_mode": "interval",
                "u": math.log(2.0),
                "v": math.log(4.0),
            },
            expected=0.875,  # 1 - (2/4)^3
        ),
        AnchorCase(
            name="q101_cauchy_tan",
            params={
                "base_dist": "uniform",
                "a": -0.5 * math.pi,
                "b": 0.5 * math.pi,
                "transform_mode": "tan",
                "query_mode": "interval",
                "u": -1.0,
                "v": 1.0,
            },
            expected=0.5,
        ),
        AnchorCase(
            name="q102_neg_ln_uniform_mean_mult",
            params={
                "base_dist": "uniform",
                "a": 0.0,
                "b": 1.0,
                "transform_mode": "log_base",
                "b_log": math.exp(-1.0),
                "query_mode": "mean_multiple",
                "k_m": 1.0,
            },
            expected=0.3678794412,  # exp(-1)
        ),
        AnchorCase(
            name="linear_uniform",
            params={
                "base_dist": "uniform",
                "a": 0.0,
                "b": 10.0,
                "transform_mode": "linear",
                "c_1": 2.0,
                "c_0": 5.0,
                "query_mode": "interval",
                "u": 7.0,
                "v": 15.0,
            },
            expected=0.4,
        ),
        AnchorCase(
            name="inv_cdf_burr_lomax",
            params={
                "base_dist": "uniform",
                "a": 0.0,
                "b": 1.0,
                "transform_mode": "inv_cdf",
                "inv_cdf_family": "burr_lomax",
                "inv_beta": 2.0,
                "inv_gamma": 3.0,
                "query_mode": "interval",
                "u": 1.0,
                "v": 3.0,
            },
            expected=0.2322962963,  # (1 - 2.5^-3) - (1 - 1.5^-3)
        ),
        AnchorCase(
            name="inv_cdf_power_unit",
            params={
                "base_dist": "uniform",
                "a": 0.0,
                "b": 1.0,
                "transform_mode": "inv_cdf",
                "inv_cdf_family": "power_unit",
                "inv_p": 2.0,
                "query_mode": "interval",
                "u": 0.0,
                "v": 0.5,
            },
            expected=0.25,  # 0.5^2
        ),
    ],
    invalid_param_cases=[
        {"base_dist": "uniform", "a": -2.0, "b": 2.0, "transform_mode": "tan", "query_mode": "interval", "u": -1.0, "v": 1.0},
        {"base_dist": "normal", "mu": 0.0, "sigma": 1.0, "transform_mode": "log_base", "b_log": 2.0, "query_mode": "interval", "u": 0.0, "v": 1.0},
    ],
)


# ---------------------------------------------------------------------------
# S05-G09: Non-Monotone & Piecewise Univariate Transformations
# ---------------------------------------------------------------------------

S05_G09_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["transform_mode", "base_dist", "u"],
    "properties": {
        "transform_mode": {
            "type": "string",
            "enum": ["square", "sqrt_abs", "folded_reciprocal"],
            "description": "Non-monotone or piecewise transformation Y = psi(X) (symbol: transform_mode).",
        },
        "base_dist": {
            "type": "string",
            "enum": ["normal", "uniform", "exp"],
            "description": "Base distribution for X (exp or non-negative uniform for folded_reciprocal) (symbol: base_dist).",
        },
        "mu": {
            "type": ["number", "null"],
            "description": "Normal mean mu when base_dist='normal' (symbol: mu). MC-safe: -3..3.",
        },
        "sigma": {
            "type": ["number", "null"],
            "exclusiveMinimum": 0.0,
            "description": "Normal standard deviation sigma > 0 when base_dist='normal' (symbol: sigma). MC-safe: 0.2..5.",
        },
        "a": {
            "type": ["number", "null"],
            "description": "Uniform lower bound a < b (a >= 0 for folded_reciprocal) when base_dist='uniform' (symbol: a).",
        },
        "b": {
            "type": ["number", "null"],
            "description": "Uniform upper bound b > a when base_dist='uniform' (symbol: b).",
        },
        "alpha": {
            "type": ["number", "null"],
            "exclusiveMinimum": 0.0,
            "description": "Exponential rate alpha > 0 when base_dist='exp' (symbol: alpha; rate). MC-safe: 0.1..5.0.",
        },
        "c": {
            "type": ["number", "null"],
            "exclusiveMinimum": 0.0,
            "description": "Folding threshold c > 0 in Y = X if X <= c else c^2/X when transform_mode='folded_reciprocal' (symbol: c).",
        },
        "u": {
            "type": "number",
            "minimum": 0.0,
            "description": "Lower interval bound u >= 0 (symbol: u).",
        },
        "v": {
            "type": ["number", "null"],
            "exclusiveMinimum": 0.0,
            "description": "Upper interval bound v > u (v <= c for folded_reciprocal; null means +inf for square/sqrt_abs) (symbol: v).",
        },
    },
}


def validate_s05_g09(params: dict[str, Any]) -> None:
    tmode = params["transform_mode"]
    bdist = params["base_dist"]
    u, v = float(params["u"]), params.get("v")

    if bdist == "normal":
        mu, sigma = params.get("mu"), params.get("sigma")
        if mu is None or sigma is None or sigma <= 0.0:
            raise ValueError("mu and sigma > 0 required for base_dist='normal'")
        if tmode == "folded_reciprocal":
            raise ValueError("folded_reciprocal requires positive X (cannot use base_dist='normal')")
    elif bdist == "uniform":
        a, b = params.get("a"), params.get("b")
        if a is None or b is None or a >= b:
            raise ValueError("a < b required for base_dist='uniform'")
        if tmode == "folded_reciprocal" and a < 0.0:
            raise ValueError("a >= 0 required for uniform with folded_reciprocal")
    else:
        alpha = params.get("alpha")
        if alpha is None or alpha <= 0.0:
            raise ValueError("alpha > 0 required for base_dist='exp'")

    if tmode == "folded_reciprocal":
        c = params.get("c")
        if c is None or c <= 0.0:
            raise ValueError("c > 0 required for folded_reciprocal")
        if v is not None and float(v) > float(c):
            raise ValueError("v <= c required for folded_reciprocal")

    if v is not None and float(v) <= u:
        raise ValueError("v must be > u")


def batch_s05_g09(
    params: dict[str, Any], batch_size: int, rng: np.random.Generator
) -> tuple[int, int]:
    tmode = params["transform_mode"]
    bdist = params["base_dist"]

    if bdist == "normal":
        x = rng.normal(float(params["mu"]), float(params["sigma"]), size=batch_size)
    elif bdist == "uniform":
        x = rng.uniform(float(params["a"]), float(params["b"]), size=batch_size)
    else:
        x = rng.exponential(1.0 / float(params["alpha"]), size=batch_size)

    if tmode == "square":
        y = x * x
    elif tmode == "sqrt_abs":
        y = np.sqrt(np.abs(x))
    else:
        c = float(params["c"])
        y = np.where(x <= c, x, (c * c) / x)

    u = float(params["u"])
    v = params.get("v")
    mask = (y >= u) if v is None else ((y >= u) & (y <= float(v)))
    return int(mask.sum()), batch_size


S05_G09_SPEC = SimulatorSpec(
    gen_id="S05-G09",
    section=5,
    title="Non-Monotone & Piecewise Univariate Transformations",
    verification_mode="Exact",
    param_schema=S05_G09_SCHEMA,
    validate_fn=validate_s05_g09,
    batch_fn=batch_s05_g09,
    method_flags=[],
    anchor_tests=[
        AnchorCase(
            name="ex5_7_q130_square_normal",
            params={"transform_mode": "square", "base_dist": "normal", "mu": 0.0, "sigma": 1.0, "u": 1.0, "v": 4.0},
            expected=0.2718102440,  # 2 * (Phi(2) - Phi(1))
        ),
        AnchorCase(
            name="q122_sqrt_abs_normal",
            params={"transform_mode": "sqrt_abs", "base_dist": "normal", "mu": 0.0, "sigma": 1.0, "u": 0.0, "v": 1.0},
            expected=0.6826894921,  # 2 * Phi(1) - 1
        ),
        AnchorCase(
            name="q131_folded_reciprocal_exp",
            params={"transform_mode": "folded_reciprocal", "base_dist": "exp", "alpha": 1.0, "c": 1.0, "u": 0.0, "v": 0.5},
            expected=0.5288046235,  # (1 - exp(-0.5)) + exp(-2)
        ),
        AnchorCase(
            name="square_uniform",
            params={"transform_mode": "square", "base_dist": "uniform", "a": -2.0, "b": 2.0, "u": 0.0, "v": 1.0},
            expected=0.5,  # P(-1 <= X <= 1) = 2 / 4
        ),
    ],
    invalid_param_cases=[
        {"transform_mode": "folded_reciprocal", "base_dist": "normal", "mu": 0.0, "sigma": 1.0, "c": 1.0, "u": 0.0, "v": 0.5},
        {"transform_mode": "folded_reciprocal", "base_dist": "exp", "alpha": 1.0, "c": 1.0, "u": 0.0, "v": 1.5},
    ],
)


SPECS: list[SimulatorSpec] = [
    S05_G01_SPEC,
    S05_G02_SPEC,
    S05_G03_SPEC,
    S05_G04_SPEC,
    S05_G05_SPEC,
    S05_G06_SPEC,
    S05_G07_SPEC,
    S05_G08_SPEC,
    S05_G09_SPEC,
]
