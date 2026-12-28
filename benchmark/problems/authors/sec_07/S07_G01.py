"""S07-G01: PGF-Defined Discrete Distributions, Moment-Defined Intervals & Transformed Events."""

from __future__ import annotations

import math
import sys
from pathlib import Path
from fractions import Fraction

from scipy.stats import binom, geom, poisson

ROOT = str(Path(__file__).resolve().parents[3])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from templates.author_lib import ProblemBuilder, fmt_p


def _geom_pmf(k: int, p: float) -> float:
    """MAST20004 Geometric G(p): number of failures before 1st success (support 0, 1, 2, ...)."""
    return ((1.0 - p) ** k) * p


def build() -> list[dict]:
    pb = ProblemBuilder("S07-G01")

    # ------------------------------------------------------------------
    # 1. Baseline: poly + interval (linear transform Y = 2X + 3)
    # ------------------------------------------------------------------
    def _ans_1() -> float:
        c = [Fraction(1, 10), Fraction(1, 4), Fraction(7, 20), Fraction(1, 5), Fraction(1, 10)]
        assert sum(c) == 1
        # 5 <= 2X + 3 <= 9  <=>  1 <= X <= 3
        val = c[1] + c[2] + c[3]
        assert val == Fraction(4, 5)
        return float(val)

    v1 = _ans_1()
    pb.add(
        1,
        bucket="baseline",
        mode_tags=["poly", "interval"],
        params={
            "pgf_family": "poly",
            "m": 4,
            "c": [0.1, 0.25, 0.35, 0.2, 0.1],
            "r": 1,
            "a": 2.0,
            "b": 3.0,
            "query_mode": "interval",
            "u": 5.0,
            "v": 9.0,
        },
        question=(
            r"The number of defective welds $X$ on an inspected steel frame has probability generating "
            r"function $P_X(z) = 0.1 + 0.25z + 0.35z^2 + 0.2z^3 + 0.1z^4$. "
            r"A quality-score adjustment is defined by $Y = 2X + 3$. "
            r"What is the probability $\mathbb{P}(5 \le Y \le 9)$?"
        ),
        answer_exact="4/5",
        compute_fn=_ans_1,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X \in \{0, 1, 2, 3, 4\}$ have PGF $P_X(z) = 0.1 + 0.25z + 0.35z^2 + 0.2z^3 + 0.1z^4$, "
            r"and let $Y = 2X + 3$. We seek $\mathbb{P}(5 \le Y \le 9)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By the PGF Inversion Formula, $p_X(k) = \frac{1}{k!}P_X^{(k)}(0)$ is the coefficient of $z^k$ in $P_X(z)$. "
            r"Since $g(k) = 2k + 3$ is strictly increasing, $P_Y(z) = \sum_{k=0}^{4} p_X(k) z^{2k+3}$ and "
            r"$\mathbb{P}(u \le Y \le v) = \sum_{k :\, u \le 2k+3 \le v} p_X(k)$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Reading coefficients from $P_X(z)$ gives $p_X(0)=0.1$, $p_X(1)=0.25$, $p_X(2)=0.35$, $p_X(3)=0.2$, $p_X(4)=0.1$. "
            r"The condition $5 \le 2X + 3 \le 9$ is equivalent to $2 \le 2X \le 6$, i.e., $1 \le X \le 3$. Thus:"
            "\n"
            r"$$\mathbb{P}(5 \le Y \le 9) = p_X(1) + p_X(2) + p_X(3) = 0.25 + 0.35 + 0.20 = 0.80 = \frac{4}{5}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{4}{5}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v1)}."
        ),
    )

    # ------------------------------------------------------------------
    # 2. edge_mode: binom + moment_band
    # ------------------------------------------------------------------
    def _ans_2() -> float:
        m, p, kappa = 8, 0.35, 1.25
        mu_x = m * p  # 2.8
        var_x = m * p * (1.0 - p)  # 1.82
        sd_x = math.sqrt(var_x)
        lo = math.ceil(mu_x - kappa * sd_x)
        hi = math.floor(mu_x + kappa * sd_x)
        assert lo == 2 and hi == 4
        return float(binom.cdf(hi, m, p) - binom.cdf(lo - 1, m, p))

    v2 = _ans_2()
    pb.add(
        2,
        bucket="edge_mode",
        mode_tags=["binom", "moment_band"],
        params={
            "pgf_family": "binom",
            "m": 8,
            "p": 0.35,
            "r": 1,
            "a": 1.0,
            "b": 0.0,
            "query_mode": "moment_band",
            "kappa": 1.25,
        },
        question=(
            r"A network node sends $8$ independent data packets, and each packet requires retransmission "
            r"with probability $0.35$. Let $X$ be the number of retransmitted packets, with PGF "
            r"$P_X(z) = (0.65 + 0.35z)^8$, mean $\mu_X$, and standard deviation $\sigma_X$. "
            r"Find the exact probability $\mathbb{P}(|X - \mu_X| \le 1.25\sigma_X)$."
        ),
        answer_exact="sum_{k=2}^{4} C(8,k) (0.35)^k (0.65)^{8-k}",
        compute_fn=_ans_2,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X \sim \mathrm{Bi}(8, 0.35)$ with PGF $P_X(z) = (0.65 + 0.35z)^8$, mean $\mu_X = \mathbb{E}[X]$, "
            r"and standard deviation $\sigma_X = \sqrt{\mathrm{Var}(X)}$. We seek $\mathbb{P}(|X - \mu_X| \le 1.25\sigma_X)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Using the PGF moment formulas $\mu_X = P_X'(1)$ and $\sigma_X^2 = P_X''(1) + P_X'(1) - (P_X'(1))^2$, "
            r"we identify the integer interval $[\lceil \mu_X - \kappa\sigma_X \rceil_+, \lfloor \mu_X + \kappa\sigma_X \rfloor]$ "
            r"and sum the Binomial PMF $p_X(k) = \binom{m}{k} p^k (1-p)^{m-k}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Differentiating $P_X(z) = (0.65 + 0.35z)^8$ at $z = 1$:"
            "\n"
            r"$$P_X'(1) = 8(0.35) = 2.8, \qquad P_X''(1) = 8 \cdot 7 \cdot (0.35)^2 = 6.86.$$"
            "\n"
            r"Hence $\mu_X = 2.8$ and $\sigma_X^2 = 6.86 + 2.8 - 2.8^2 = 1.82$, so $\sigma_X = \sqrt{1.82} \approx 1.349074$. "
            r"The band endpoints are $\mu_X - 1.25\sigma_X \approx 1.113658$ and $\mu_X + 1.25\sigma_X \approx 4.486342$. "
            r"The integers in this band are $k \in \{2, 3, 4\}$. Summing the Binomial probabilities:"
            "\n"
            r"$$\mathbb{P}(2 \le X \le 4) = \sum_{k=2}^{4} \binom{8}{k} (0.35)^k (0.65)^{8-k} "
            r"\approx 0.258687 + 0.278586 + 0.187510 = 0.724782.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\sum_{k=2}^{4} \binom{8}{k} (0.35)^k (0.65)^{8-k}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v2)}."
        ),
    )

    # ------------------------------------------------------------------
    # 3. edge_mode: pois + interval (r=2, upper tail v=None)
    # ------------------------------------------------------------------
    def _ans_3() -> float:
        lam = 3.2
        # 3X^2 - 2 >= 10 <=> X^2 >= 4 <=> X >= 2
        return float(1.0 - poisson.cdf(1, lam))

    v3 = _ans_3()
    pb.add(
        3,
        bucket="edge_mode",
        mode_tags=["pois", "interval"],
        params={
            "pgf_family": "pois",
            "lam": 3.2,
            "r": 2,
            "a": 3.0,
            "b": -2.0,
            "query_mode": "interval",
            "u": 10.0,
            "v": None,
        },
        question=(
            r"The number of meteors $X$ detected per hour by an observatory follows a Poisson distribution "
            r"with PGF $P_X(z) = e^{3.2(z - 1)}$. An automated alert index is computed as $Y = 3X^2 - 2$. "
            r"Find the exact probability $\mathbb{P}(Y \ge 10)$."
        ),
        answer_exact="1 - e^{-3.2}(1 + 3.2) = 1 - 4.2 e^{-3.2}",
        compute_fn=_ans_3,
        working=(
            "**1. Setup & Random Variables**\n"
            r"From the PGF $P_X(z) = e^{3.2(z-1)}$, we have $X \sim \mathrm{Pn}(3.2)$ on $\{0, 1, 2, \dots\}$. "
            r"Let $Y = 3X^2 - 2$. We seek $\mathbb{P}(Y \ge 10)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By PGF uniqueness, $P_X(z) = e^{\lambda(z-1)}$ identifies $p_X(k) = e^{-\lambda}\frac{\lambda^k}{k!}$. "
            r"Using the transformed event $\{3X^2 - 2 \ge u\}$ and the complement rule $\mathbb{P}(X \ge k_0) = 1 - \sum_{k=0}^{k_0 - 1} p_X(k)$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"The event $3X^2 - 2 \ge 10$ is equivalent to $3X^2 \ge 12$, i.e., $X^2 \ge 4$. "
            r"Since $X \ge 0$, this holds if and only if $X \ge 2$. Taking the complement:"
            "\n"
            r"$$\mathbb{P}(Y \ge 10) = \mathbb{P}(X \ge 2) = 1 - p_X(0) - p_X(1) = 1 - e^{-3.2} - 3.2 e^{-3.2} = 1 - 4.2 e^{-3.2}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$1 - 4.2 e^{-3.2}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v3)}."
        ),
    )

    # ------------------------------------------------------------------
    # 4. edge_mode: geom + interval (r=3, lower tail u=None)
    # ------------------------------------------------------------------
    def _ans_4() -> float:
        p = 0.3
        # 0.5 X^3 + 1 <= 5 <=> X^3 <= 8 <=> X <= 2
        val = sum(_geom_pmf(k, p) for k in range(3))
        assert abs(val - (1.0 - (1.0 - p) ** 3)) < 1e-12
        return float(val)

    v4 = _ans_4()
    pb.add(
        4,
        bucket="edge_mode",
        mode_tags=["geom", "interval"],
        params={
            "pgf_family": "geom",
            "p": 0.3,
            "r": 3,
            "a": 0.5,
            "b": 1.0,
            "query_mode": "interval",
            "u": None,
            "v": 5.0,
        },
        question=(
            r"In independent authentication attempts, each attempt succeeds with probability $0.3$. "
            r"Let $X$ be the number of failed attempts before the first success "
            r"(support $\{0, 1, 2, \dots\}$, PMF $p_X(k) = 0.7^k \cdot 0.3$), and define $Y = 0.5X^3 + 1$. "
            r"What is the exact probability $\mathbb{P}(Y \le 5)$?"
        ),
        answer_exact="1 - 0.7^3 = 0.657",
        compute_fn=_ans_4,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Here $X \sim \mathrm{G}(0.3)$ counts failures before the first success, with $p_X(k) = (0.7)^k (0.3)$ "
            r"for $k \ge 0$ and PGF $P_X(z) = \frac{0.3}{1 - 0.7z}$. Let $Y = 0.5X^3 + 1$. We seek $\mathbb{P}(Y \le 5)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Invert the strictly increasing transformation $g(k) = 0.5k^3 + 1$ on $k \ge 0$ and sum the Geometric PMF "
            r"$\mathbb{P}(X \le k_0) = 1 - (1 - p)^{k_0 + 1}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"The inequality $0.5X^3 + 1 \le 5$ simplifies to $0.5X^3 \le 4$, i.e., $X^3 \le 8$, which for $X \ge 0$ "
            r"is equivalent to $X \le 2$. Therefore:"
            "\n"
            r"$$\mathbb{P}(Y \le 5) = \mathbb{P}(X \le 2) = p_X(0) + p_X(1) + p_X(2) = 1 - 0.7^3 = 1 - 0.343 = 0.657.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$1 - 0.7^3 = \frac{657}{1000}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v4)}."
        ),
    )

    # ------------------------------------------------------------------
    # 5. trap: geom + moment_band (failures vs trials)
    # ------------------------------------------------------------------
    def _ans_5() -> float:
        p, kappa = 0.4, 1.0
        mu_x = (1.0 - p) / p  # 1.5
        var_x = (1.0 - p) / (p * p)  # 3.75
        sd_x = math.sqrt(var_x)  # 1.93649
        lo = max(0, math.ceil(mu_x - kappa * sd_x))  # 0
        hi = math.floor(mu_x + kappa * sd_x)  # 3
        assert lo == 0 and hi == 3
        return float(1.0 - (1.0 - p) ** (hi + 1))

    v5 = _ans_5()
    pb.add(
        5,
        bucket="trap",
        trap_tag="geometric_failures_vs_trials",
        mode_tags=["geom", "moment_band"],
        params={
            "pgf_family": "geom",
            "p": 0.4,
            "r": 1,
            "a": 1.0,
            "b": 0.0,
            "query_mode": "moment_band",
            "kappa": 1.0,
        },
        question=(
            r"An automated wafer tester runs independent checks until a chip passes, with each check passing "
            r"with probability $0.4$. The number of failed checks $X$ before the first pass has PGF "
            r"$P_X(z) = \frac{0.4}{1 - 0.6z}$ (support $\{0, 1, 2, \dots\}$). Let $\mu_X = \mathbb{E}[X]$ and "
            r"$\sigma_X = \sqrt{\mathrm{Var}(X)}$. Find the exact probability $\mathbb{P}(|X - \mu_X| \le \sigma_X)$."
        ),
        answer_exact="1 - 0.6^4 = 0.8704",
        compute_fn=_ans_5,
        working=(
            "**1. Setup & Random Variables**\n"
            r"The PGF $P_X(z) = \frac{0.4}{1 - 0.6z}$ corresponds to $X \sim \mathrm{G}(0.4)$ counting failures "
            r"before the first success on $\{0, 1, 2, \dots\}$ (not total trials). We seek $\mathbb{P}(|X - \mu_X| \le \sigma_X)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Compute $\mu_X = P_X'(1)$ and $\sigma_X^2 = P_X''(1) + P_X'(1) - (P_X'(1))^2$, then sum $p_X(k) = (1-p)^k p$ "
            r"over integers $k \ge 0$ in $[\mu_X - \sigma_X, \mu_X + \sigma_X]$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Differentiating $P_X(z) = 0.4(1 - 0.6z)^{-1}$:"
            "\n"
            r"$$P_X'(z) = \frac{0.24}{(1 - 0.6z)^2} \implies \mu_X = P_X'(1) = \frac{0.24}{0.16} = 1.5,$$"
            "\n"
            r"$$P_X''(z) = \frac{0.288}{(1 - 0.6z)^3} \implies P_X''(1) = \frac{0.288}{0.064} = 4.5.$$"
            "\n"
            r"Thus $\sigma_X^2 = 4.5 + 1.5 - 1.5^2 = 3.75$ and $\sigma_X = \sqrt{3.75} \approx 1.936492$. "
            r"The interval $[\mu_X - \sigma_X, \mu_X + \sigma_X] \approx [-0.436492, 3.436492]$ contains non-negative integers "
            r"$k \in \{0, 1, 2, 3\}$. Hence:"
            "\n"
            r"$$\mathbb{P}(|X - \mu_X| \le \sigma_X) = \mathbb{P}(0 \le X \le 3) = 1 - 0.6^4 = 1 - 0.1296 = 0.8704.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$1 - 0.6^4 = \frac{544}{625}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v5)}."
        ),
    )

    # ------------------------------------------------------------------
    # 6. trap: poly + moment_band (P''(1) is factorial moment, c_0 = 0)
    # ------------------------------------------------------------------
    def _ans_6() -> float:
        c = [0.0, 0.2, 0.3, 0.1, 0.4]
        mu_x = sum(k * c[k] for k in range(5))  # 2.7
        f2 = sum(k * (k - 1) * c[k] for k in range(5))  # 0.6 + 0.6 + 4.8 = 6.0
        var_x = f2 + mu_x - mu_x ** 2  # 6.0 + 2.7 - 7.29 = 1.41
        sd_x = math.sqrt(var_x)  # 1.187434
        kappa = 0.8
        lo = max(0, math.ceil(mu_x - kappa * sd_x))  # ceil(1.75005) = 2
        hi = math.floor(mu_x + kappa * sd_x)  # floor(3.64995) = 3
        assert lo == 2 and hi == 3
        return float(c[2] + c[3])

    v6 = _ans_6()
    pb.add(
        6,
        bucket="trap",
        trap_tag="pgf_second_factorial_moment",
        mode_tags=["poly", "moment_band"],
        params={
            "pgf_family": "poly",
            "m": 4,
            "c": [0.0, 0.2, 0.3, 0.1, 0.4],
            "r": 1,
            "a": 1.0,
            "b": 0.0,
            "query_mode": "moment_band",
            "kappa": 0.8,
        },
        question=(
            r"A weighted four-sided game die produces score $X \in \{1, 2, 3, 4\}$ with probability generating "
            r"function $P_X(z) = 0.2z + 0.3z^2 + 0.1z^3 + 0.4z^4$. Let $\mu_X = \mathbb{E}[X]$ and "
            r"$\sigma_X = \sqrt{\mathrm{Var}(X)}$. What is the exact probability $\mathbb{P}(|X - \mu_X| \le 0.8\sigma_X)$?"
        ),
        answer_exact="2/5",
        compute_fn=_ans_6,
        working=(
            "**1. Setup & Random Variables**\n"
            r"From $P_X(z) = 0.2z + 0.3z^2 + 0.1z^3 + 0.4z^4$, $X$ has PMF $p_X(0)=0, p_X(1)=0.2, p_X(2)=0.3, p_X(3)=0.1, p_X(4)=0.4$. "
            r"We seek $\mathbb{P}(|X - \mu_X| \le 0.8\sigma_X)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Use $\mu_X = P_X'(1)$ and $\mathrm{Var}(X) = P_X''(1) + P_X'(1) - (P_X'(1))^2$ (noting $P_X''(1) = \mathbb{E}[X(X-1)]$, "
            r"not $\mathbb{E}[X^2]$)."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Computing derivatives at $z = 1$:"
            "\n"
            r"$$P_X'(1) = 0.2(1) + 0.3(2) + 0.1(3) + 0.4(4) = 2.7,$$"
            "\n"
            r"$$P_X''(1) = 0.3(2) + 0.1(6) + 0.4(12) = 0.6 + 0.6 + 4.8 = 6.0.$$"
            "\n"
            r"Therefore $\mu_X = 2.7$ and $\sigma_X^2 = 6.0 + 2.7 - 2.7^2 = 8.7 - 7.29 = 1.41$, giving $\sigma_X = \sqrt{1.41} \approx 1.187434$. "
            r"Then $0.8\sigma_X \approx 0.949947$, so the band is $[1.750053, 3.649947]$. "
            r"The integers in this band are $k \in \{2, 3\}$, so:"
            "\n"
            r"$$\mathbb{P}(|X - \mu_X| \le 0.8\sigma_X) = p_X(2) + p_X(3) = 0.3 + 0.1 = 0.4 = \frac{2}{5}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{2}{5}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v6)}."
        ),
    )

    # ------------------------------------------------------------------
    # 7. twin of 001: poly + interval
    # ------------------------------------------------------------------
    def _ans_7() -> float:
        c = [Fraction(3, 20), Fraction(1, 5), Fraction(3, 10), Fraction(1, 4), Fraction(1, 10)]
        assert sum(c) == 1
        # 2 <= 3X - 1 <= 8  <=>  1 <= X <= 3
        val = c[1] + c[2] + c[3]
        assert val == Fraction(3, 4)
        return float(val)

    v7 = _ans_7()
    pb.add(
        7,
        bucket="twin",
        twin_of="S07-G01-001",
        mode_tags=["poly", "interval"],
        params={
            "pgf_family": "poly",
            "m": 4,
            "c": [0.15, 0.2, 0.3, 0.25, 0.1],
            "r": 1,
            "a": 3.0,
            "b": -1.0,
            "query_mode": "interval",
            "u": 2.0,
            "v": 8.0,
        },
        question=(
            r"The number of minor service alerts $X$ triggered per day by a café espresso machine has PGF "
            r"$P_X(z) = 0.15 + 0.2z + 0.3z^2 + 0.25z^3 + 0.1z^4$. "
            r"A maintenance cost index is given by $Y = 3X - 1$. "
            r"Find the exact probability $\mathbb{P}(2 \le Y \le 8)$."
        ),
        answer_exact="3/4",
        compute_fn=_ans_7,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X \in \{0, 1, 2, 3, 4\}$ have PGF $P_X(z) = 0.15 + 0.2z + 0.3z^2 + 0.25z^3 + 0.1z^4$, "
            r"and let $Y = 3X - 1$. We seek $\mathbb{P}(2 \le Y \le 8)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By the PGF Inversion Formula, $p_X(k)$ is the coefficient of $z^k$ in $P_X(z)$. "
            r"Since $Y = 3X - 1$ is strictly increasing in $X$, $\mathbb{P}(u \le Y \le v) = \sum_{k :\, u \le 3k - 1 \le v} p_X(k)$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"The condition $2 \le 3X - 1 \le 8$ is equivalent to $3 \le 3X \le 9$, i.e., $1 \le X \le 3$. "
            r"Reading coefficients from $P_X(z)$:"
            "\n"
            r"$$\mathbb{P}(2 \le Y \le 8) = p_X(1) + p_X(2) + p_X(3) = 0.20 + 0.30 + 0.25 = 0.75 = \frac{3}{4}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{3}{4}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v7)}."
        ),
    )

    # ------------------------------------------------------------------
    # 8. twin of 005: geom + moment_band
    # ------------------------------------------------------------------
    def _ans_8() -> float:
        p, kappa = 0.25, 1.0
        mu_x = (1.0 - p) / p  # 3.0
        var_x = (1.0 - p) / (p * p)  # 12.0
        sd_x = math.sqrt(var_x)  # 3.4641016
        lo = max(0, math.ceil(mu_x - kappa * sd_x))  # 0
        hi = math.floor(mu_x + kappa * sd_x)  # 6
        assert lo == 0 and hi == 6
        return float(1.0 - (1.0 - p) ** (hi + 1))

    v8 = _ans_8()
    pb.add(
        8,
        bucket="twin",
        twin_of="S07-G01-005",
        mode_tags=["geom", "moment_band"],
        params={
            "pgf_family": "geom",
            "p": 0.25,
            "r": 1,
            "a": 1.0,
            "b": 0.0,
            "query_mode": "moment_band",
            "kappa": 1.0,
        },
        question=(
            r"A hydrogeology team drills independent test boreholes until hitting an aquifer, with each borehole "
            r"succeeding with probability $0.25$. The number of dry boreholes $X$ drilled before the first hit has PGF "
            r"$P_X(z) = \frac{0.25}{1 - 0.75z}$ (support $\{0, 1, 2, \dots\}$). Let $\mu_X = \mathbb{E}[X]$ and "
            r"$\sigma_X = \sqrt{\mathrm{Var}(X)}$. Find the exact probability $\mathbb{P}(|X - \mu_X| \le \sigma_X)$."
        ),
        answer_exact="1 - 0.75^7",
        compute_fn=_ans_8,
        working=(
            "**1. Setup & Random Variables**\n"
            r"From $P_X(z) = \frac{0.25}{1 - 0.75z}$, $X \sim \mathrm{G}(0.25)$ counts failures before the first success "
            r"on $\{0, 1, 2, \dots\}$. We seek $\mathbb{P}(|X - \mu_X| \le \sigma_X)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Use $\mu_X = P_X'(1)$ and $\sigma_X^2 = P_X''(1) + P_X'(1) - (P_X'(1))^2$, then sum $p_X(k) = (1-p)^k p$ "
            r"over integers $k \ge 0$ in $[\mu_X - \sigma_X, \mu_X + \sigma_X]$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"With $p = 0.25$, $\mu_X = \frac{1-p}{p} = \frac{0.75}{0.25} = 3$, and $\sigma_X^2 = \frac{1-p}{p^2} = \frac{0.75}{0.0625} = 12$, "
            r"so $\sigma_X = \sqrt{12} \approx 3.464102$. The interval $[\mu_X - \sigma_X, \mu_X + \sigma_X] \approx [-0.464102, 6.464102]$ "
            r"contains $k \in \{0, 1, \dots, 6\}$. Thus:"
            "\n"
            r"$$\mathbb{P}(|X - \mu_X| \le \sigma_X) = \mathbb{P}(0 \le X \le 6) = 1 - 0.75^7 = 1 - \frac{2187}{16384} = \frac{14197}{16384}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$1 - 0.75^7 = \frac{14197}{16384}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v8)}."
        ),
    )

    return pb.build_list()


if __name__ == "__main__":
    rows = build()
    print(f"Built {len(rows)} valid records for S07-G01.")
