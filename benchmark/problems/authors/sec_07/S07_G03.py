"""S07-G03: Compound / Random Discrete Sums via Nested PGF."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
from scipy.stats import binom, nbinom, poisson

ROOT = str(Path(__file__).resolve().parents[3])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from templates.author_lib import ProblemBuilder, fmt_p


def _inner_pmf_trunc(inner_family: str, max_k: int, *, m: int | None = None, q: float | None = None, lam_x: float | None = None) -> np.ndarray:
    """Return [p_X(0), ..., p_X(max_k)] deterministically."""
    k = np.arange(max_k + 1)
    if inner_family == "binom":
        assert m is not None and q is not None
        return binom.pmf(k, m, q)
    if inner_family == "bern":
        assert q is not None
        arr = np.zeros(max_k + 1, dtype=float)
        arr[0] = 1.0 - q
        if max_k >= 1:
            arr[1] = q
        return arr
    if inner_family == "pois":
        assert lam_x is not None
        return poisson.pmf(k, lam_x)
    if inner_family == "geom":
        assert q is not None
        return ((1.0 - q) ** k) * q
    raise ValueError(f"Unknown inner_family: {inner_family}")


def _compound_pmf_upto(
    outer_family: str,
    inner_family: str,
    max_k: int,
    *,
    n: int | None = None,
    p: float | None = None,
    r: int | None = None,
    lam_n: float | None = None,
    m: int | None = None,
    q: float | None = None,
    lam_x: float | None = None,
) -> np.ndarray:
    """Compute exact P(S_N = k) for k = 0..max_k via truncated polynomial convolution."""
    px = _inner_pmf_trunc(inner_family, max_k, m=m, q=q, lam_x=lam_x)
    out = np.zeros(max_k + 1, dtype=float)

    if outer_family == "binom":
        assert n is not None and p is not None
        nu_max = n
        outer_probs = [binom.pmf(nu, n, p) for nu in range(nu_max + 1)]
    elif outer_family == "pois":
        assert lam_n is not None
        nu_max = 80
        outer_probs = [poisson.pmf(nu, lam_n) for nu in range(nu_max + 1)]
        assert 1.0 - sum(outer_probs) < 1e-14
    elif outer_family == "geom":
        assert p is not None
        nu_max = 120
        outer_probs = [((1.0 - p) ** nu) * p for nu in range(nu_max + 1)]
        assert 1.0 - sum(outer_probs) < 1e-14
    elif outer_family == "nb":
        assert r is not None and p is not None
        nu_max = 140
        outer_probs = [nbinom.pmf(nu, r, p) for nu in range(nu_max + 1)]
        assert 1.0 - sum(outer_probs) < 1e-14
    else:
        raise ValueError(f"Unknown outer_family: {outer_family}")

    # Power of truncated polynomial px: pwr_poly = [z^0..z^max_k] of (P_X(z))^nu
    pwr = np.zeros(max_k + 1, dtype=float)
    pwr[0] = 1.0
    for nu, w in enumerate(outer_probs):
        out += w * pwr
        if nu < nu_max:
            pwr = np.convolve(pwr, px)[: max_k + 1]
    return out


def build() -> list[dict]:
    pb = ProblemBuilder("S07-G03")

    # ------------------------------------------------------------------
    # 1. Baseline: binom + binom (0 <= S_N <= 2)
    # ------------------------------------------------------------------
    def _ans_1() -> float:
        pmf = _compound_pmf_upto("binom", "binom", 2, n=3, p=0.5, m=2, q=0.4)
        # Cross-check P_S(z) = (0.5 + 0.5(0.6 + 0.4z)^2)^3 = (0.68 + 0.24z + 0.08z^2)^3
        c0, c1, c2 = 0.68, 0.24, 0.08
        p0 = c0 ** 3
        p1 = 3 * (c0 ** 2) * c1
        p2 = 3 * (c0 ** 2) * c2 + 3 * c0 * (c1 ** 2)
        assert abs(pmf[0] - p0) < 1e-12 and abs(pmf[1] - p1) < 1e-12 and abs(pmf[2] - p2) < 1e-12
        return float(pmf.sum())

    v1 = _ans_1()
    pb.add(
        1,
        bucket="baseline",
        mode_tags=["binom", "binom"],
        params={
            "outer_family": "binom",
            "inner_family": "binom",
            "n": 3,
            "p": 0.5,
            "m": 2,
            "q": 0.4,
            "a": 0,
            "b": 2,
        },
        question=(
            r"Each of $3$ independent delivery vans arrives at a warehouse with probability $0.5$. "
            r"Each arriving van carries $2$ crates, and each crate is independently damaged with probability $0.4$. "
            r"Let $N \sim \mathrm{Bi}(3, 0.5)$ be the number of arriving vans and $S_N$ be the total number of damaged crates. "
            r"Find the exact probability $\mathbb{P}(S_N \le 2)$."
        ),
        answer_exact="[z^0 + z^1 + z^2](0.68 + 0.24z + 0.08z^2)^3 = 0.875840",
        compute_fn=_ans_1,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $N \sim \mathrm{Bi}(3, 0.5)$ and $X_i \stackrel{\text{i.i.d.}}{\sim} \mathrm{Bi}(2, 0.4)$ independent of $N$, "
            r"with $S_N = \sum_{i=1}^N X_i$. We seek $\mathbb{P}(S_N \le 2)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By the Nested PGF Theorem, $P_{S_N}(z) = P_N(P_X(z))$, where $P_N(w) = (0.5 + 0.5w)^3$ and $P_X(z) = (0.6 + 0.4z)^2$. "
            r"Recover $\mathbb{P}(S_N = k) = [z^k] P_{S_N}(z)$ for $k = 0, 1, 2$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"First expand $P_X(z) = 0.36 + 0.48z + 0.16z^2$, so:"
            "\n"
            r"$$P_N(P_X(z)) = \bigl(0.5 + 0.5(0.36 + 0.48z + 0.16z^2)\bigr)^3 = (0.68 + 0.24z + 0.08z^2)^3.$$"
            "\n"
            r"Extracting coefficients of $z^0, z^1, z^2$:"
            "\n"
            r"$$p_{S_N}(0) = 0.68^3 = 0.314432, \quad p_{S_N}(1) = 3(0.68)^2(0.24) = 0.332928,$$"
            "\n"
            r"$$p_{S_N}(2) = 3(0.68)^2(0.08) + 3(0.68)(0.24)^2 = 0.110976 + 0.117504 = 0.228480.$$"
            "\n"
            r"Summing gives $0.314432 + 0.332928 + 0.228480 = 0.875840$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$0.875840 = \frac{2737}{3125}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v1)}."
        ),
    )

    # ------------------------------------------------------------------
    # 2. Baseline: pois + bern (S_N >= 2)
    # ------------------------------------------------------------------
    def _ans_2() -> float:
        pmf = _compound_pmf_upto("pois", "bern", 1, lam_n=3.0, q=0.4)
        # Thinned Poisson: S_N ~ Pn(3.0 * 0.4) = Pn(1.2)
        exact = 1.0 - poisson.cdf(1, 1.2)
        assert abs((1.0 - pmf.sum()) - exact) < 1e-12
        return float(exact)

    v2 = _ans_2()
    pb.add(
        2,
        bucket="baseline",
        mode_tags=["pois", "bern"],
        params={
            "outer_family": "pois",
            "inner_family": "bern",
            "lam_n": 3.0,
            "q": 0.4,
            "a": 2,
            "b": None,
        },
        question=(
            r"The number of shoppers $N$ entering a boutique in an hour follows $\mathrm{Pn}(3.0)$. "
            r"Each shopper independently makes a purchase with probability $0.4$. "
            r"Let $S_N$ be the total number of shoppers who make a purchase. "
            r"Find the exact probability $\mathbb{P}(S_N \ge 2)$."
        ),
        answer_exact="1 - 2.2 e^{-1.2}",
        compute_fn=_ans_2,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $N \sim \mathrm{Pn}(3.0)$ and $X_i \stackrel{\text{i.i.d.}}{\sim} \mathrm{Bern}(0.4)$ independent of $N$, "
            r"with $S_N = \sum_{i=1}^N X_i$. We seek $\mathbb{P}(S_N \ge 2)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By the Nested PGF Theorem, $P_{S_N}(z) = P_N(P_X(z))$ where $P_N(w) = e^{\lambda_N(w-1)}$ "
            r"and $P_X(z) = 1 - q + qz$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Substituting $\lambda_N = 3.0$ and $q = 0.4$:"
            "\n"
            r"$$P_{S_N}(z) = \exp\bigl(3.0((0.6 + 0.4z) - 1)\bigr) = \exp\bigl(1.2(z - 1)\bigr).$$"
            "\n"
            r"By PGF uniqueness, $S_N \sim \mathrm{Pn}(1.2)$. Therefore:"
            "\n"
            r"$$\mathbb{P}(S_N \ge 2) = 1 - p_{S_N}(0) - p_{S_N}(1) = 1 - e^{-1.2} - 1.2e^{-1.2} = 1 - 2.2e^{-1.2}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$1 - 2.2e^{-1.2}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v2)}."
        ),
    )

    # ------------------------------------------------------------------
    # 3. edge_mode: geom + pois (1 <= S_N <= 3)
    # ------------------------------------------------------------------
    def _ans_3() -> float:
        pmf = _compound_pmf_upto("geom", "pois", 3, p=0.5, lam_x=1.2)
        return float(pmf[1] + pmf[2] + pmf[3])

    v3 = _ans_3()
    pb.add(
        3,
        bucket="edge_mode",
        mode_tags=["geom", "pois"],
        params={
            "outer_family": "geom",
            "inner_family": "pois",
            "p": 0.5,
            "lam_x": 1.2,
            "a": 1,
            "b": 3,
        },
        question=(
            r"During a monsoon, each day is sunny with probability $0.5$ independently. "
            r"Let $N \sim \mathrm{G}(0.5)$ be the number of rainy days before the first sunny day "
            r"(support $\{0, 1, 2, \dots\}$). Each rainy day independently causes $X_i \sim \mathrm{Pn}(1.2)$ "
            r"power outages. Let $S_N = \sum_{i=1}^N X_i$. Find the exact probability $\mathbb{P}(1 \le S_N \le 3)$."
        ),
        answer_exact="[z^1 + z^2 + z^3] 0.5 / (1 - 0.5 e^{1.2(z-1)})",
        compute_fn=_ans_3,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $N \sim \mathrm{G}(0.5)$ (support $\{0, 1, 2, \dots\}$) and $X_i \stackrel{\text{i.i.d.}}{\sim} \mathrm{Pn}(1.2)$ "
            r"independent of $N$, with $S_N = \sum_{i=1}^N X_i$. We seek $\mathbb{P}(1 \le S_N \le 3)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By the Nested PGF Theorem, $P_{S_N}(z) = P_N(P_X(z)) = \frac{p}{1 - (1-p)e^{\lambda_X(z-1)}}$. "
            r"Equivalently, $\mathbb{P}(S_N = k) = \sum_{\nu=0}^\infty \mathbb{P}(N = \nu)\, \mathbb{P}(\mathrm{Pn}(\nu\lambda_X) = k)$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Expanding $P_{S_N}(z) = \frac{0.5}{1 - 0.5 e^{1.2(z-1)}}$ in powers of $z$ (or summing $\sum_{\nu=0}^\infty (0.5)^{\nu+1} e^{-1.2\nu}\frac{(1.2\nu)^k}{k!}$):"
            "\n"
            r"$$p_{S_N}(1) \approx 0.130198, \qquad p_{S_N}(2) \approx 0.137168, \qquad p_{S_N}(3) \approx 0.112437.$$"
            "\n"
            r"Summing for $k \in \{1, 2, 3\}$ gives $\mathbb{P}(1 \le S_N \le 3) \approx 0.379803$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$[z^1 + z^2 + z^3]\,\frac{0.5}{1 - 0.5 e^{1.2(z-1)}}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v3)}."
        ),
    )

    # ------------------------------------------------------------------
    # 4. edge_mode: nb + geom (2 <= S_N <= 5)
    # ------------------------------------------------------------------
    def _ans_4() -> float:
        pmf = _compound_pmf_upto("nb", "geom", 5, r=2, p=0.6, q=0.5)
        return float(pmf[2:6].sum())

    v4 = _ans_4()
    pb.add(
        4,
        bucket="edge_mode",
        mode_tags=["nb", "geom"],
        params={
            "outer_family": "nb",
            "inner_family": "geom",
            "r": 2,
            "p": 0.6,
            "q": 0.5,
            "a": 2,
            "b": 5,
        },
        question=(
            r"An assembly line runs independent inspections that pass with probability $0.6$ until $2$ passes occur; "
            r"let $N \sim \mathrm{NB}(2, 0.6)$ be the number of failed inspections before the $2$nd pass (support $\{0, 1, 2, \dots\}$). "
            r"Each failed inspection requires $X_i \stackrel{\text{i.i.d.}}{\sim} \mathrm{G}(0.5)$ minor rework steps before a re-check passes "
            r"(support $\{0, 1, 2, \dots\}$). Let $S_N = \sum_{i=1}^N X_i$. Find $\mathbb{P}(2 \le S_N \le 5)$."
        ),
        answer_exact="[z^2 + ... + z^5] (0.6 / (1 - 0.4 * (0.5/(1-0.5z))))^2",
        compute_fn=_ans_4,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $N \sim \mathrm{NB}(2, 0.6)$ and $X_i \stackrel{\text{i.i.d.}}{\sim} \mathrm{G}(0.5)$ on $\{0, 1, 2, \dots\}$, "
            r"with $S_N = \sum_{i=1}^N X_i$. We seek $\mathbb{P}(2 \le S_N \le 5)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By the Nested PGF Theorem, $P_{S_N}(z) = P_N(P_X(z)) = \left(\frac{p}{1 - (1-p)P_X(z)}\right)^r$ "
            r"with $P_X(z) = \frac{q}{1 - (1-q)z}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Substituting $p = 0.6, r = 2, q = 0.5$:"
            "\n"
            r"$$P_{S_N}(z) = \left(\frac{0.6}{1 - 0.4 \cdot \frac{0.5}{1 - 0.5z}}\right)^2 = \left(\frac{0.6(1 - 0.5z)}{0.8 - 0.5z}\right)^2 = \left(\frac{3(2 - z)}{8 - 5z}\right)^2.$$"
            "\n"
            r"Expanding in powers of $z$ gives $p_{S_N}(2) \approx 0.105063$, $p_{S_N}(3) \approx 0.087891$, "
            r"$p_{S_N}(4) \approx 0.068665$, $p_{S_N}(5) \approx 0.051498$. Summing over $k \in \{2, 3, 4, 5\}$ yields $0.313116$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$[z^2 + z^3 + z^4 + z^5]\left(\frac{3(2 - z)}{8 - 5z}\right)^2$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v4)}."
        ),
    )

    # ------------------------------------------------------------------
    # 5. edge_mode: pois + pois (upper tail S_N >= 3)
    # ------------------------------------------------------------------
    def _ans_5() -> float:
        pmf = _compound_pmf_upto("pois", "pois", 2, lam_n=2.0, lam_x=1.5)
        return float(1.0 - pmf.sum())

    v5 = _ans_5()
    pb.add(
        5,
        bucket="edge_mode",
        mode_tags=["pois", "pois"],
        params={
            "outer_family": "pois",
            "inner_family": "pois",
            "lam_n": 2.0,
            "lam_x": 1.5,
            "a": 3,
            "b": None,
        },
        question=(
            r"The number of hailstorms $N$ hitting a county in a month follows $\mathrm{Pn}(2.0)$. "
            r"Each hailstorm independently generates $X_i \sim \mathrm{Pn}(1.5)$ roof insurance claims. "
            r"Let $S_N = \sum_{i=1}^N X_i$ be the total monthly claims. "
            r"Find the exact probability $\mathbb{P}(S_N \ge 3)$."
        ),
        answer_exact="1 - [z^0 + z^1 + z^2] exp(2(exp(1.5(z-1)) - 1))",
        compute_fn=_ans_5,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $N \sim \mathrm{Pn}(2.0)$ and $X_i \stackrel{\text{i.i.d.}}{\sim} \mathrm{Pn}(1.5)$ independent of $N$, "
            r"with $S_N = \sum_{i=1}^N X_i$. We seek $\mathbb{P}(S_N \ge 3)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By the Nested PGF Theorem, $P_{S_N}(z) = \exp\bigl(\lambda_N(e^{\lambda_X(z-1)} - 1)\bigr)$. "
            r"Use the complement rule $\mathbb{P}(S_N \ge 3) = 1 - \sum_{k=0}^{2} p_{S_N}(k)$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Here $P_{S_N}(z) = \exp\bigl(2(e^{1.5(z-1)} - 1)\bigr)$. Expanding to $z^2$:"
            "\n"
            r"$$p_{S_N}(0) = e^{2(e^{-1.5} - 1)} \approx 0.211457,$$"
            "\n"
            r"$$p_{S_N}(1) = p_{S_N}(0) \cdot 3 e^{-1.5} \approx 0.141547, \qquad p_{S_N}(2) = p_{S_N}(0)\left(\frac{4.5 e^{-1.5} + (3e^{-1.5})^2}{2}\right) \approx 0.153596.$$"
            "\n"
            r"Subtracting from $1$: $\mathbb{P}(S_N \ge 3) = 1 - (0.211457 + 0.141547 + 0.153596) = 0.493400$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$1 - [z^0 + z^1 + z^2]\exp\bigl(2(e^{1.5(z-1)} - 1)\bigr)$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v5)}."
        ),
    )

    # ------------------------------------------------------------------
    # 6. edge_mode: binom + geom (exact point S_N = 0)
    # ------------------------------------------------------------------
    def _ans_6() -> float:
        pmf = _compound_pmf_upto("binom", "geom", 0, n=4, p=0.5, q=0.6)
        exact = (0.5 + 0.5 * 0.6) ** 4  # 0.8^4 = 0.4096
        assert abs(pmf[0] - exact) < 1e-12
        return float(exact)

    v6 = _ans_6()
    pb.add(
        6,
        bucket="edge_mode",
        mode_tags=["binom", "geom"],
        params={
            "outer_family": "binom",
            "inner_family": "geom",
            "n": 4,
            "p": 0.5,
            "q": 0.6,
            "a": 0,
            "b": 0,
        },
        question=(
            r"Out of $4$ independent servers, each reboots during an update with probability $0.5$. "
            r"Each rebooting server experiences $X_i \sim \mathrm{G}(0.6)$ failed health-check pings before its first successful ping "
            r"(support $\{0, 1, 2, \dots\}$). Let $S_N = \sum_{i=1}^N X_i$ be the total failed pings. "
            r"Find the exact probability $\mathbb{P}(S_N = 0)$."
        ),
        answer_exact="0.8^4 = 256/625",
        compute_fn=_ans_6,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $N \sim \mathrm{Bi}(4, 0.5)$ and $X_i \stackrel{\text{i.i.d.}}{\sim} \mathrm{G}(0.6)$ independent of $N$, "
            r"with $S_N = \sum_{i=1}^N X_i$. We seek $\mathbb{P}(S_N = 0)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By the Nested PGF Theorem, $\mathbb{P}(S_N = 0) = P_{S_N}(0) = P_N(P_X(0))$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Here $P_N(w) = (0.5 + 0.5w)^4$ and $P_X(0) = \mathbb{P}(X_1 = 0) = q = 0.6$. Therefore:"
            "\n"
            r"$$\mathbb{P}(S_N = 0) = P_N(0.6) = (0.5 + 0.5 \times 0.6)^4 = 0.8^4 = 0.4096 = \frac{256}{625}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{256}{625}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v6)}."
        ),
    )

    # ------------------------------------------------------------------
    # 7. trap: pois + binom (S_N = 0 includes N > 0 with X_i = 0)
    # ------------------------------------------------------------------
    def _ans_7() -> float:
        lam_n, m, q = 1.8, 3, 0.5
        exact = math.exp(lam_n * ((1.0 - q) ** m - 1.0))  # exp(1.8 * (0.125 - 1)) = exp(-1.575)
        pmf = _compound_pmf_upto("pois", "binom", 0, lam_n=lam_n, m=m, q=q)
        assert abs(pmf[0] - exact) < 1e-12
        return float(exact)

    v7 = _ans_7()
    pb.add(
        7,
        bucket="trap",
        trap_tag="compound_n_zero_term",
        mode_tags=["pois", "binom"],
        params={
            "outer_family": "pois",
            "inner_family": "binom",
            "lam_n": 1.8,
            "m": 3,
            "q": 0.5,
            "a": 0,
            "b": 0,
        },
        question=(
            r"The number of crab boats $N$ returning to a pier on a given morning follows $\mathrm{Pn}(1.8)$. "
            r"Each returning boat carries $3$ traps, and each trap independently catches a crab with probability $0.5$. "
            r"Let $S_N$ be the total number of traps containing a crab across all returning boats. "
            r"What is the exact probability $\mathbb{P}(S_N = 0)$?"
        ),
        answer_exact="e^{-1.575}",
        compute_fn=_ans_7,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $N \sim \mathrm{Pn}(1.8)$ and $X_i \stackrel{\text{i.i.d.}}{\sim} \mathrm{Bi}(3, 0.5)$, with $S_N = \sum_{i=1}^N X_i$. "
            r"We seek $\mathbb{P}(S_N = 0)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Note that $S_N = 0$ can occur either when $N = 0$ or when $N \ge 1$ and every $X_i = 0$. "
            r"By the Nested PGF Theorem, $\mathbb{P}(S_N = 0) = P_{S_N}(0) = P_N(P_X(0))$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Here $P_N(w) = e^{1.8(w - 1)}$ and $P_X(0) = \mathbb{P}(X_1 = 0) = (0.5)^3 = 0.125$. Thus:"
            "\n"
            r"$$\mathbb{P}(S_N = 0) = e^{1.8(0.125 - 1)} = e^{1.8(-0.875)} = e^{-1.575}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$e^{-1.575}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v7)}."
        ),
    )

    # ------------------------------------------------------------------
    # 8. trap: geom + bern (1 <= S_N <= 2, modified geometric!)
    # ------------------------------------------------------------------
    def _ans_8() -> float:
        p, q = 0.4, 0.5
        # P_{S_N}(z) = 0.4 / (1 - 0.6(0.5 + 0.5z)) = 0.4 / (0.7 - 0.3z) = (4/7) / (1 - (3/7)z)
        p0 = 4.0 / 7.0
        p1 = p0 * (3.0 / 7.0)
        p2 = p0 * ((3.0 / 7.0) ** 2)
        pmf = _compound_pmf_upto("geom", "bern", 2, p=p, q=q)
        assert abs(pmf[1] - p1) < 1e-12 and abs(pmf[2] - p2) < 1e-12
        return float(p1 + p2)

    v8 = _ans_8()
    pb.add(
        8,
        bucket="trap",
        trap_tag="compound_geom_bern_not_standard_geom",
        mode_tags=["geom", "bern"],
        params={
            "outer_family": "geom",
            "inner_family": "bern",
            "p": 0.4,
            "q": 0.5,
            "a": 1,
            "b": 2,
        },
        question=(
            r"A support desk handles $N \sim \mathrm{G}(0.4)$ routine calls before the first escalated call "
            r"(support $\{0, 1, 2, \dots\}$). Each routine call independently results in a refund with probability $0.5$. "
            r"Let $S_N$ be the total number of refunds issued before the first escalated call. "
            r"Find the exact probability $\mathbb{P}(1 \le S_N \le 2)$."
        ),
        answer_exact="120/343",
        compute_fn=_ans_8,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $N \sim \mathrm{G}(0.4)$ on $\{0, 1, 2, \dots\}$ and $X_i \stackrel{\text{i.i.d.}}{\sim} \mathrm{Bern}(0.5)$, "
            r"with $S_N = \sum_{i=1}^N X_i$. We seek $\mathbb{P}(1 \le S_N \le 2)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By the Nested PGF Theorem, $P_{S_N}(z) = P_N(P_X(z))$ with $P_N(w) = \frac{p}{1 - (1-p)w}$ and $P_X(z) = 1 - q + qz$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Substituting $p = 0.4$ and $q = 0.5$:"
            "\n"
            r"$$P_{S_N}(z) = \frac{0.4}{1 - 0.6(0.5 + 0.5z)} = \frac{0.4}{0.7 - 0.3z} = \frac{4/7}{1 - \frac{3}{7}z} "
            r"= \sum_{k=0}^\infty \frac{4}{7}\left(\frac{3}{7}\right)^k z^k.$$"
            "\n"
            r"(Notice $S_N \sim \mathrm{G}(4/7)$, NOT $\mathrm{G}(p q) = \mathrm{G}(0.2)$.) Extracting $k = 1, 2$:"
            "\n"
            r"$$\mathbb{P}(1 \le S_N \le 2) = \frac{4}{7}\cdot\frac{3}{7} + \frac{4}{7}\left(\frac{3}{7}\right)^2 = \frac{12}{49} + \frac{36}{343} = \frac{120}{343}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{120}{343}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v8)}."
        ),
    )

    # ------------------------------------------------------------------
    # 9. twin of 001: binom + binom
    # ------------------------------------------------------------------
    def _ans_9() -> float:
        pmf = _compound_pmf_upto("binom", "binom", 2, n=4, p=0.4, m=2, q=0.5)
        return float(pmf.sum())

    v9 = _ans_9()
    pb.add(
        9,
        bucket="twin",
        twin_of="S07-G03-001",
        mode_tags=["binom", "binom"],
        params={
            "outer_family": "binom",
            "inner_family": "binom",
            "n": 4,
            "p": 0.4,
            "m": 2,
            "q": 0.5,
            "a": 0,
            "b": 2,
        },
        question=(
            r"Each of $4$ independent birdhouses is occupied with probability $0.4$. "
            r"Each occupied birdhouse contains $2$ eggs, and each egg hatches independently with probability $0.5$. "
            r"Let $N \sim \mathrm{Bi}(4, 0.4)$ be the number of occupied birdhouses and $S_N$ be the total number of hatched chicks. "
            r"Find the exact probability $\mathbb{P}(S_N \le 2)$."
        ),
        answer_exact="[z^0 + z^1 + z^2](0.7 + 0.2z + 0.1z^2)^4",
        compute_fn=_ans_9,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $N \sim \mathrm{Bi}(4, 0.4)$ and $X_i \stackrel{\text{i.i.d.}}{\sim} \mathrm{Bi}(2, 0.5)$ independent of $N$, "
            r"with $S_N = \sum_{i=1}^N X_i$. We seek $\mathbb{P}(S_N \le 2)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By the Nested PGF Theorem, $P_{S_N}(z) = P_N(P_X(z)) = \bigl(0.6 + 0.4(0.5 + 0.5z)^2\bigr)^4$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Expanding $P_X(z) = 0.25 + 0.5z + 0.25z^2$ gives $P_{S_N}(z) = (0.7 + 0.2z + 0.1z^2)^4$. "
            r"Extracting coefficients of $z^0, z^1, z^2$:"
            "\n"
            r"$$p_{S_N}(0) = 0.7^4 = 0.2401, \quad p_{S_N}(1) = 4(0.7)^3(0.2) = 0.2744,$$"
            "\n"
            r"$$p_{S_N}(2) = 4(0.7)^3(0.1) + 6(0.7)^2(0.2)^2 = 0.1372 + 0.1176 = 0.2548.$$"
            "\n"
            r"Summing gives $0.2401 + 0.2744 + 0.2548 = 0.7693$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$0.7693 = \frac{7693}{10000}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v9)}."
        ),
    )

    # ------------------------------------------------------------------
    # 10. twin of 007: pois + binom
    # ------------------------------------------------------------------
    def _ans_10() -> float:
        lam_n, m, q = 2.2, 2, 0.4
        exact = math.exp(lam_n * ((1.0 - q) ** m - 1.0))  # exp(2.2 * (0.36 - 1)) = exp(-1.408)
        pmf = _compound_pmf_upto("pois", "binom", 0, lam_n=lam_n, m=m, q=q)
        assert abs(pmf[0] - exact) < 1e-12
        return float(exact)

    v10 = _ans_10()
    pb.add(
        10,
        bucket="twin",
        twin_of="S07-G03-007",
        mode_tags=["pois", "binom"],
        params={
            "outer_family": "pois",
            "inner_family": "binom",
            "lam_n": 2.2,
            "m": 2,
            "q": 0.4,
            "a": 0,
            "b": 0,
        },
        question=(
            r"The number of software deployments $N$ in a week follows $\mathrm{Pn}(2.2)$. "
            r"Each deployment updates $2$ independent modules, and each module fails an integration test with probability $0.4$. "
            r"Let $S_N$ be the total number of failed module tests across the week. "
            r"What is the exact probability $\mathbb{P}(S_N = 0)$?"
        ),
        answer_exact="e^{-1.408}",
        compute_fn=_ans_10,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $N \sim \mathrm{Pn}(2.2)$ and $X_i \stackrel{\text{i.i.d.}}{\sim} \mathrm{Bi}(2, 0.4)$, with $S_N = \sum_{i=1}^N X_i$. "
            r"We seek $\mathbb{P}(S_N = 0)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By the Nested PGF Theorem, $\mathbb{P}(S_N = 0) = P_{S_N}(0) = P_N(P_X(0))$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Here $P_N(w) = e^{2.2(w - 1)}$ and $P_X(0) = \mathbb{P}(X_1 = 0) = (0.6)^2 = 0.36$. Thus:"
            "\n"
            r"$$\mathbb{P}(S_N = 0) = e^{2.2(0.36 - 1)} = e^{-1.408}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$e^{-1.408}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v10)}."
        ),
    )

    return pb.build_list()


if __name__ == "__main__":
    rows = build()
    print(f"Built {len(rows)} valid records for S07-G03.")
