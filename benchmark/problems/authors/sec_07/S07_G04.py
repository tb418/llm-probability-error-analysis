"""S07-G04: MGF/CGF-Identified Distributions, Linear Transforms & Gamma Convolutions."""

from __future__ import annotations

import math
import sys
from pathlib import Path

from scipy.stats import binom, gamma as gamma_dist, poisson

ROOT = str(Path(__file__).resolve().parents[3])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from templates.author_lib import ProblemBuilder, fmt_p


def build() -> list[dict]:
    pb = ProblemBuilder("S07-G04")

    # ------------------------------------------------------------------
    # 1. Baseline: gamma_exp + interval (n=3 Gamma convolution)
    # ------------------------------------------------------------------
    def _ans_1() -> float:
        R, alpha = 4, 2.0
        # S_3 ~ Gamma(R=4, rate=2.0), scale = 1/2.0 = 0.5
        return float(gamma_dist.cdf(3.0, a=R, scale=1.0 / alpha) - gamma_dist.cdf(1.0, a=R, scale=1.0 / alpha))

    v1 = _ans_1()
    pb.add(
        1,
        bucket="baseline",
        mode_tags=["gamma_exp", "interval"],
        params={
            "dist_family": "gamma_exp",
            "n": 3,
            "theta": [1, 2, 1, 2.0],
            "a": 1.0,
            "b": 0.0,
            "query_mode": "interval",
            "u": 1.0,
            "v": 3.0,
        },
        question=(
            r"A repair job consists of $3$ independent stages with durations $X_1 \sim \Gamma(1, 2)$, "
            r"$X_2 \sim \Gamma(2, 2)$, and $X_3 \sim \Gamma(1, 2)$, where $\Gamma(r, \alpha)$ denotes the Gamma "
            r"distribution with shape $r$ and rate $\alpha$ (density $f(x) = \frac{\alpha^r}{\Gamma(r)} x^{r-1} e^{-\alpha x}$ for $x \ge 0$). "
            r"Let $Y = X_1 + X_2 + X_3$ be the total repair time. Find $\mathbb{P}(1 \le Y \le 3)$."
        ),
        answer_exact="F_{Gamma(4,2)}(3) - F_{Gamma(4,2)}(1)",
        compute_fn=_ans_1,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X_1 \sim \Gamma(1, 2)$, $X_2 \sim \Gamma(2, 2)$, and $X_3 \sim \Gamma(1, 2)$ be independent, "
            r"and $Y = X_1 + X_2 + X_3$. We seek $\mathbb{P}(1 \le Y \le 3)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By the MGF Convolution Theorem, $M_Y(t) = \prod_{i=1}^3 \left(\frac{\alpha}{\alpha - t}\right)^{r_i} = \left(\frac{\alpha}{\alpha - t}\right)^R$ "
            r"for $t < \alpha$, where $R = \sum_{i=1}^3 r_i$. By MGF uniqueness, $Y \sim \Gamma(R, \alpha)$ with "
            r"$F_Y(y) = 1 - e^{-\alpha y}\sum_{j=0}^{R-1} \frac{(\alpha y)^j}{j!}$ for integer $R \ge 1$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Here $R = 1 + 2 + 1 = 4$ and $\alpha = 2$, so $Y \sim \Gamma(4, 2)$. Evaluating at $y = 3$ and $y = 1$:"
            "\n"
            r"$$F_Y(3) = 1 - e^{-6}\left(1 + 6 + \frac{36}{2} + \frac{216}{6}\right) = 1 - 61e^{-6} \approx 0.848796,$$"
            "\n"
            r"$$F_Y(1) = 1 - e^{-2}\left(1 + 2 + \frac{4}{2} + \frac{8}{6}\right) = 1 - \frac{19}{3}e^{-2} \approx 0.142877.$$"
            "\n"
            r"Subtracting gives $\mathbb{P}(1 \le Y \le 3) = \frac{19}{3}e^{-2} - 61e^{-6} \approx 0.705920$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{19}{3}e^{-2} - 61e^{-6}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v1)}."
        ),
    )

    # ------------------------------------------------------------------
    # 2. Baseline: uniform + interval
    # ------------------------------------------------------------------
    def _ans_2() -> float:
        # 8 <= 3X - 1 <= 14 <=> 3 <= X <= 5, X ~ U(2, 6)
        return float((5.0 - 3.0) / (6.0 - 2.0))

    v2 = _ans_2()
    pb.add(
        2,
        bucket="baseline",
        mode_tags=["uniform", "interval"],
        params={
            "dist_family": "uniform",
            "n": 1,
            "theta": [2.0, 6.0],
            "a": 3.0,
            "b": -1.0,
            "query_mode": "interval",
            "u": 8.0,
            "v": 14.0,
        },
        question=(
            r"A continuous random variable $X$ has moment generating function "
            r"$M_X(t) = \frac{e^{6t} - e^{2t}}{4t}$ for $t \neq 0$ (and $M_X(0) = 1$). "
            r"Define $Y = 3X - 1$. Find the exact probability $\mathbb{P}(8 \le Y \le 14)$."
        ),
        answer_exact="1/2",
        compute_fn=_ans_2,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X$ have MGF $M_X(t) = \frac{e^{6t} - e^{2t}}{4t}$ ($t \neq 0$) and $Y = 3X - 1$. "
            r"We seek $\mathbb{P}(8 \le Y \le 14)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Recall that $X \sim \mathrm{U}(c, d)$ has MGF $M_X(t) = \frac{e^{dt} - e^{ct}}{(d-c)t}$ ($t \neq 0$). "
            r"By MGF uniqueness, $X$ is identified, and we invert $Y = aX + b$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Comparing $M_X(t) = \frac{e^{6t} - e^{2t}}{(6-2)t}$ identifies $X \sim \mathrm{U}(2, 6)$. "
            r"The event $8 \le 3X - 1 \le 14$ is equivalent to $9 \le 3X \le 15$, i.e., $3 \le X \le 5$. Thus:"
            "\n"
            r"$$\mathbb{P}(8 \le Y \le 14) = \mathbb{P}(3 \le X \le 5) = \frac{5 - 3}{6 - 2} = \frac{2}{4} = \frac{1}{2}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{1}{2}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v2)}."
        ),
    )

    # ------------------------------------------------------------------
    # 3. edge_mode: power_beta + interval
    # ------------------------------------------------------------------
    def _ans_3() -> float:
        beta = 2.0
        # Y = 2X + 1 >= 2 <=> X >= 0.5
        return float(1.0 - (0.5 ** (beta + 1.0)))

    v3 = _ans_3()
    pb.add(
        3,
        bucket="edge_mode",
        mode_tags=["power_beta", "interval"],
        params={
            "dist_family": "power_beta",
            "n": 1,
            "theta": [2.0],
            "a": 2.0,
            "b": 1.0,
            "query_mode": "interval",
            "u": 2.0,
            "v": None,
        },
        question=(
            r"A continuous random variable $X$ on $[0, 1]$ has probability density $f_X(x) = 3x^2$ for $0 \le x \le 1$ "
            r"(and $0$ otherwise), with MGF $M_X(t) = 3\int_0^1 x^2 e^{tx}\,dx$. "
            r"Define $Y = 2X + 1$. Find the exact probability $\mathbb{P}(Y \ge 2)$."
        ),
        answer_exact="7/8",
        compute_fn=_ans_3,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Here $X$ has density $f_X(x) = (\beta + 1)x^\beta$ on $[0, 1]$ with $\beta = 2$, and $Y = 2X + 1$. "
            r"We seek $\mathbb{P}(Y \ge 2)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"The CDF of $X$ is $F_X(x) = x^{\beta + 1}$ for $x \in [0, 1]$. Invert $Y = 2X + 1 \ge 2$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"The condition $2X + 1 \ge 2$ is equivalent to $X \ge 0.5$. Thus:"
            "\n"
            r"$$\mathbb{P}(Y \ge 2) = 1 - F_X(0.5) = 1 - (0.5)^3 = 1 - \frac{1}{8} = \frac{7}{8}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{7}{8}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v3)}."
        ),
    )

    # ------------------------------------------------------------------
    # 4. edge_mode: binom + interval
    # ------------------------------------------------------------------
    def _ans_4() -> float:
        # 9 <= 2X + 5 <= 13 <=> 2 <= X <= 4
        return float(binom.cdf(4, 6, 0.4) - binom.cdf(1, 6, 0.4))

    v4 = _ans_4()
    pb.add(
        4,
        bucket="edge_mode",
        mode_tags=["binom", "interval"],
        params={
            "dist_family": "binom",
            "n": 1,
            "theta": [6, 0.4],
            "a": 2.0,
            "b": 5.0,
            "query_mode": "interval",
            "u": 9.0,
            "v": 13.0,
        },
        question=(
            r"A discrete random variable $X$ has moment generating function $M_X(t) = (0.6 + 0.4e^t)^6$. "
            r"Let $Y = 2X + 5$. Find the exact probability $\mathbb{P}(9 \le Y \le 13)$."
        ),
        answer_exact="sum_{k=2}^{4} C(6,k) (0.4)^k (0.6)^{6-k}",
        compute_fn=_ans_4,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X$ have MGF $M_X(t) = (0.6 + 0.4e^t)^6$, and $Y = 2X + 5$. We seek $\mathbb{P}(9 \le Y \le 13)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By MGF uniqueness, $M_X(t) = (1 - p + pe^t)^m$ identifies $X \sim \mathrm{Bi}(m, p)$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Here $m = 6$ and $p = 0.4$, so $X \sim \mathrm{Bi}(6, 0.4)$. The event $9 \le 2X + 5 \le 13$ "
            r"is equivalent to $2 \le X \le 4$. Summing the Binomial PMF:"
            "\n"
            r"$$\mathbb{P}(2 \le X \le 4) = \binom{6}{2}(0.4)^2(0.6)^4 + \binom{6}{3}(0.4)^3(0.6)^3 + \binom{6}{4}(0.4)^4(0.6)^2 "
            r"= 0.31104 + 0.27648 + 0.13824 = 0.72576.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{2268}{3125}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v4)}."
        ),
    )

    # ------------------------------------------------------------------
    # 5. edge_mode: geom + skew_threshold
    # ------------------------------------------------------------------
    def _ans_5() -> float:
        p = 0.5
        mu = (1.0 - p) / p  # 1.0
        sd = math.sqrt((1.0 - p) / (p * p))  # sqrt(2)
        skew = (2.0 - p) / math.sqrt(1.0 - p)  # 3 / sqrt(2)
        thresh = mu + skew * sd  # 4.0
        assert abs(thresh - 4.0) < 1e-12
        # P(X > 4) = P(X >= 5) = 0.5^5 = 0.03125
        return float((1.0 - p) ** 5)

    v5 = _ans_5()
    kappa_5 = 3.0 / math.sqrt(2.0)
    pb.add(
        5,
        bucket="edge_mode",
        mode_tags=["geom", "skew_threshold"],
        params={
            "dist_family": "geom",
            "n": 1,
            "theta": [0.5],
            "a": 1.0,
            "b": 0.0,
            "query_mode": "skew_threshold",
            "kappa": kappa_5,
        },
        question=(
            r"A discrete random variable $X$ on $\{0, 1, 2, \dots\}$ has MGF $M_X(t) = \frac{0.5}{1 - 0.5e^t}$ for $t < \ln 2$. "
            r"Let $\mu_X = \mathbb{E}[X]$, $\sigma_X = \sqrt{\mathrm{Var}(X)}$, and $\kappa = \operatorname{Skew}(X) = \frac{\mathbb{E}[(X - \mu_X)^3]}{\sigma_X^3}$. "
            r"Find the exact probability $\mathbb{P}(X > \mu_X + \kappa \sigma_X)$."
        ),
        answer_exact="1/32",
        compute_fn=_ans_5,
        working=(
            "**1. Setup & Random Variables**\n"
            r"The MGF $M_X(t) = \frac{0.5}{1 - 0.5e^t}$ identifies $X \sim \mathrm{G}(0.5)$ (number of failures before the 1st success). "
            r"We seek $\mathbb{P}(X > \mu_X + \operatorname{Skew}(X)\sigma_X)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Using the CGF $K_X(t) = \ln M_X(t) = \ln(0.5) - \ln(1 - 0.5e^t)$, the cumulants are $\kappa_j = K_X^{(j)}(0)$, "
            r"with $\mu_X = \kappa_1$, $\sigma_X^2 = \kappa_2$, and $\operatorname{Skew}(X) = \kappa_3 / \kappa_2^{3/2}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"For $X \sim \mathrm{G}(p)$ with $p = 0.5$, $\mu_X = \frac{1-p}{p} = 1$, $\sigma_X^2 = \frac{1-p}{p^2} = 2$ ($\sigma_X = \sqrt{2}$), "
            r"and $\kappa_3 = \frac{(1-p)(2-p)}{p^3} = 6$, so $\operatorname{Skew}(X) = \frac{6}{2\sqrt{2}} = \frac{3}{\sqrt{2}}$. "
            r"Thus the threshold is $\mu_X + \kappa \sigma_X = 1 + \frac{3}{\sqrt{2}}\sqrt{2} = 4$. Hence:"
            "\n"
            r"$$\mathbb{P}(X > 4) = \mathbb{P}(X \ge 5) = (0.5)^5 = \frac{1}{32} = 0.03125.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{1}{32}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v5)}."
        ),
    )

    # ------------------------------------------------------------------
    # 6. edge_mode: pois + skew_threshold
    # ------------------------------------------------------------------
    def _ans_6() -> float:
        lam = 4.0
        # Y = 3X + 2; mu_Y = 14, sd_Y = 6, skew = 0.5; thresh = 17 => X > 5
        return float(1.0 - poisson.cdf(5, lam))

    v6 = _ans_6()
    pb.add(
        6,
        bucket="edge_mode",
        mode_tags=["pois", "skew_threshold"],
        params={
            "dist_family": "pois",
            "n": 1,
            "theta": [4.0],
            "a": 3.0,
            "b": 2.0,
            "query_mode": "skew_threshold",
            "kappa": 0.5,
        },
        question=(
            r"A discrete random variable $X$ has cumulant generating function $K_X(t) = 4(e^t - 1)$, "
            r"and $Y = 3X + 2$. Let $\mu_Y = \mathbb{E}[Y]$, $\sigma_Y = \sqrt{\mathrm{Var}(Y)}$, and "
            r"$\kappa = \operatorname{Skew}(Y)$. Find the exact probability $\mathbb{P}(Y > \mu_Y + \kappa\sigma_Y)$."
        ),
        answer_exact="1 - e^{-4} sum_{k=0}^{5} 4^k / k!",
        compute_fn=_ans_6,
        working=(
            "**1. Setup & Random Variables**\n"
            r"From $K_X(t) = 4(e^t - 1)$, $M_X(t) = e^{4(e^t-1)}$, so $X \sim \mathrm{Pn}(4)$, and $Y = 3X + 2$. "
            r"We seek $\mathbb{P}(Y > \mu_Y + \operatorname{Skew}(Y)\sigma_Y)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Using $K_X^{(j)}(0) = \lambda = 4$ for all $j \ge 1$, $\operatorname{Skew}(X) = \lambda^{-1/2}$, "
            r"and skewness is invariant under positive affine scaling $Y = aX + b$ ($a > 0$)."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Here $\mu_X = 4$, $\sigma_X = 2$, and $\operatorname{Skew}(Y) = \operatorname{Skew}(X) = 4^{-1/2} = 0.5$. "
            r"Thus $\mu_Y = 3(4) + 2 = 14$, $\sigma_Y = 3(2) = 6$, and the threshold is $\mu_Y + 0.5\sigma_Y = 17$. "
            r"The event $3X + 2 > 17$ is equivalent to $X > 5$ (i.e., $X \ge 6$):"
            "\n"
            r"$$\mathbb{P}(Y > 17) = \mathbb{P}(X \ge 6) = 1 - \sum_{k=0}^{5} e^{-4}\frac{4^k}{k!} = 1 - \frac{643}{15}e^{-4}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$1 - \sum_{k=0}^{5} e^{-4}\frac{4^k}{k!}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v6)}."
        ),
    )

    # ------------------------------------------------------------------
    # 7. edge_mode: sym_three_point + interval
    # ------------------------------------------------------------------
    def _ans_7() -> float:
        p1 = 0.2
        # Y = 5X + 10 in [5, 10] <=> -1 <= X <= 0 => P(X=-1) + P(X=0) = 0.2 + 0.6 = 0.8
        return float(p1 + (1.0 - 2.0 * p1))

    v7 = _ans_7()
    pb.add(
        7,
        bucket="edge_mode",
        mode_tags=["sym_three_point", "interval"],
        params={
            "dist_family": "sym_three_point",
            "n": 1,
            "theta": [0.2],
            "a": 5.0,
            "b": 10.0,
            "query_mode": "interval",
            "u": 5.0,
            "v": 10.0,
        },
        question=(
            r"A discrete random variable $X$ has moment generating function $M_X(t) = 0.2e^{-t} + 0.6 + 0.2e^t$. "
            r"Define $Y = 5X + 10$. Find the exact probability $\mathbb{P}(5 \le Y \le 10)$."
        ),
        answer_exact="4/5",
        compute_fn=_ans_7,
        working=(
            "**1. Setup & Random Variables**\n"
            r"From $M_X(t) = 0.2e^{-t} + 0.6e^{0\cdot t} + 0.2e^t$, by MGF uniqueness $X$ takes values $\{-1, 0, 1\}$ "
            r"with probabilities $\{0.2, 0.6, 0.2\}$. Let $Y = 5X + 10$. We seek $\mathbb{P}(5 \le Y \le 10)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Invert the linear transformation $Y = 5X + 10$ and sum the identified PMF."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"The condition $5 \le 5X + 10 \le 10$ simplifies to $-5 \le 5X \le 0$, i.e., $-1 \le X \le 0$. Thus:"
            "\n"
            r"$$\mathbb{P}(5 \le Y \le 10) = \mathbb{P}(X = -1) + \mathbb{P}(X = 0) = 0.2 + 0.6 = 0.8 = \frac{4}{5}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{4}{5}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v7)}."
        ),
    )

    # ------------------------------------------------------------------
    # 8. trap: gamma_exp + skew_threshold (rate vs scale in MGF 1/(1-2t))
    # ------------------------------------------------------------------
    def _ans_8() -> float:
        # X ~ Exp(alpha=0.5), Y = 2X + 1, mu_Y = 5, sd_Y = 4, skew = 2 => Y > 13 <=> X > 6
        return float(math.exp(-0.5 * 6.0))

    v8 = _ans_8()
    pb.add(
        8,
        bucket="trap",
        trap_tag="gamma_rate_vs_scale_mgf",
        mode_tags=["gamma_exp", "skew_threshold"],
        params={
            "dist_family": "gamma_exp",
            "n": 1,
            "theta": [1, 0.5],
            "a": 2.0,
            "b": 1.0,
            "query_mode": "skew_threshold",
            "kappa": 2.0,
        },
        question=(
            r"A continuous random variable $X$ has MGF $M_X(t) = \frac{1}{1 - 2t}$ for $t < \frac{1}{2}$, "
            r"and $Y = 2X + 1$. Let $\mu_Y = \mathbb{E}[Y]$, $\sigma_Y = \sqrt{\mathrm{Var}(Y)}$, and "
            r"$\kappa = \operatorname{Skew}(Y)$. Find the exact probability $\mathbb{P}(Y > \mu_Y + \kappa\sigma_Y)$."
        ),
        answer_exact="e^{-3}",
        compute_fn=_ans_8,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Writing $M_X(t) = \frac{0.5}{0.5 - t}$ ($t < 0.5$) identifies $X \sim \mathrm{Exp}(0.5)$ (rate $\alpha = 0.5$, mean $2$). "
            r"Let $Y = 2X + 1$. We seek $\mathbb{P}(Y > \mu_Y + \operatorname{Skew}(Y)\sigma_Y)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"From $K_X(t) = -\ln(1 - 2t)$, $\kappa_1 = 2, \kappa_2 = 4, \kappa_3 = 16$, so $\operatorname{Skew}(X) = 16/4^{3/2} = 2$. "
            r"Under $Y = 2X + 1$, $\mu_Y = 2\mu_X + 1$, $\sigma_Y = 2\sigma_X$, and $\operatorname{Skew}(Y) = \operatorname{Skew}(X) = 2$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Here $\mu_Y = 2(2) + 1 = 5$ and $\sigma_Y = 2(2) = 4$, so $\mu_Y + 2\sigma_Y = 13$. "
            r"The event $2X + 1 > 13$ is equivalent to $X > 6$. Since $X \sim \mathrm{Exp}(0.5)$:"
            "\n"
            r"$$\mathbb{P}(Y > 13) = \mathbb{P}(X > 6) = e^{-0.5 \times 6} = e^{-3}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$e^{-3}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v8)}."
        ),
    )

    # ------------------------------------------------------------------
    # 9. trap: gamma_exp + skew_threshold (CGF convolution n=2)
    # ------------------------------------------------------------------
    def _ans_9() -> float:
        R, alpha = 4, 1.5
        # mu_Y = 4/1.5 = 8/3, sd_Y = 2/1.5 = 4/3, skew = 2/sqrt(4) = 1.0 => threshold = 8/3 + 4/3 = 4.0
        return float(1.0 - gamma_dist.cdf(4.0, a=R, scale=1.0 / alpha))

    v9 = _ans_9()
    pb.add(
        9,
        bucket="trap",
        trap_tag="cgf_cumulant_skewness",
        mode_tags=["gamma_exp", "skew_threshold"],
        params={
            "dist_family": "gamma_exp",
            "n": 2,
            "theta": [2, 2, 1.5],
            "a": 1.0,
            "b": 0.0,
            "query_mode": "skew_threshold",
            "kappa": 1.0,
        },
        question=(
            r"Two independent random variables $X_1, X_2$ each have cumulant generating function "
            r"$K_{X_i}(t) = -2\ln\left(1 - \frac{t}{1.5}\right)$ for $t < 1.5$. Let $Y = X_1 + X_2$, "
            r"with mean $\mu_Y$, standard deviation $\sigma_Y$, and skewness $\kappa = \operatorname{Skew}(Y)$. "
            r"Find the exact probability $\mathbb{P}(Y > \mu_Y + \kappa\sigma_Y)$."
        ),
        answer_exact="1 - F_{Gamma(4, 1.5)}(4) = (1 + 6 + 18 + 36) e^{-6} = 61 e^{-6}",
        compute_fn=_ans_9,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Since $K_{X_i}(t) = -2\ln(1 - t/1.5)$, $M_{X_i}(t) = \left(\frac{1.5}{1.5-t}\right)^2$, so $X_i \sim \Gamma(2, 1.5)$. "
            r"By CGF additivity, $K_Y(t) = -4\ln(1 - t/1.5)$, so $Y \sim \Gamma(4, 1.5)$. We seek $\mathbb{P}(Y > \mu_Y + \kappa\sigma_Y)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"For $Y \sim \Gamma(R, \alpha)$ with $R = 4, \alpha = 1.5$: $\mu_Y = R/\alpha$, $\sigma_Y = \sqrt{R}/\alpha$, "
            r"and $\operatorname{Skew}(Y) = 2/\sqrt{R}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Here $\mu_Y = \frac{4}{1.5} = \frac{8}{3}$, $\sigma_Y = \frac{2}{1.5} = \frac{4}{3}$, and $\kappa = \frac{2}{\sqrt{4}} = 1$. "
            r"Thus the threshold is $\mu_Y + \kappa\sigma_Y = \frac{8}{3} + \frac{4}{3} = 4$. Using the $\Gamma(4, 1.5)$ survival function:"
            "\n"
            r"$$\mathbb{P}(Y > 4) = e^{-1.5 \times 4}\sum_{j=0}^{3} \frac{(1.5 \times 4)^j}{j!} = e^{-6}\left(1 + 6 + \frac{36}{2} + \frac{216}{6}\right) = 61e^{-6}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$61 e^{-6}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v9)}."
        ),
    )

    # ------------------------------------------------------------------
    # 10. trap: uniform + interval (linear transform given via M_Y(t))
    # ------------------------------------------------------------------
    def _ans_10() -> float:
        # X ~ U(0, 4), Y = 2.5X - 3 <= 2 <=> X <= 2 => 0.5
        return 0.5

    v10 = _ans_10()
    pb.add(
        10,
        bucket="trap",
        trap_tag="mgf_linear_transform_shift",
        mode_tags=["uniform", "interval"],
        params={
            "dist_family": "uniform",
            "n": 1,
            "theta": [0.0, 4.0],
            "a": 2.5,
            "b": -3.0,
            "query_mode": "interval",
            "u": None,
            "v": 2.0,
        },
        question=(
            r"A continuous random variable $Y$ has moment generating function "
            r"$M_Y(t) = e^{-3t}\,\frac{e^{10t} - 1}{10t}$ for $t \neq 0$ (and $M_Y(0) = 1$). "
            r"Find the exact probability $\mathbb{P}(Y \le 2)$."
        ),
        answer_exact="1/2",
        compute_fn=_ans_10,
        working=(
            "**1. Setup & Random Variables**\n"
            r"We are given $M_Y(t) = e^{-3t}\,\frac{e^{10t} - 1}{10t}$ ($t \neq 0$) and seek $\mathbb{P}(Y \le 2)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Using $M_{aX+b}(t) = e^{bt} M_X(at)$ and the Uniform MGF $M_{\mathrm{U}(0, 4)}(s) = \frac{e^{4s} - 1}{4s}$, "
            r"or directly recognizing $M_{\mathrm{U}(c, d)}(t) = \frac{e^{dt} - e^{ct}}{(d-c)t}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Rewriting $M_Y(t) = \frac{e^{7t} - e^{-3t}}{10t} = \frac{e^{7t} - e^{-3t}}{(7 - (-3))t}$, we identify "
            r"$Y \sim \mathrm{U}(-3, 7)$ (equivalently $Y = 2.5X - 3$ with $X \sim \mathrm{U}(0, 4)$). Therefore:"
            "\n"
            r"$$\mathbb{P}(Y \le 2) = \frac{2 - (-3)}{7 - (-3)} = \frac{5}{10} = \frac{1}{2}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{1}{2}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v10)}."
        ),
    )

    # ------------------------------------------------------------------
    # 11. twin of 001: gamma_exp + interval
    # ------------------------------------------------------------------
    def _ans_11() -> float:
        R, alpha = 4, 1.5
        return float(gamma_dist.cdf(4.0, a=R, scale=1.0 / alpha) - gamma_dist.cdf(1.5, a=R, scale=1.0 / alpha))

    v11 = _ans_11()
    pb.add(
        11,
        bucket="twin",
        twin_of="S07-G04-001",
        mode_tags=["gamma_exp", "interval"],
        params={
            "dist_family": "gamma_exp",
            "n": 3,
            "theta": [1, 1, 2, 1.5],
            "a": 1.0,
            "b": 0.0,
            "query_mode": "interval",
            "u": 1.5,
            "v": 4.0,
        },
        question=(
            r"A blood-sample workflow has $3$ independent processing phases with durations $X_1 \sim \Gamma(1, 1.5)$, "
            r"$X_2 \sim \Gamma(1, 1.5)$, and $X_3 \sim \Gamma(2, 1.5)$, where $\Gamma(r, \alpha)$ denotes shape $r$ "
            r"and rate $\alpha$. Let $Y = X_1 + X_2 + X_3$ be the total processing time. Find $\mathbb{P}(1.5 \le Y \le 4)$."
        ),
        answer_exact="F_{Gamma(4,1.5)}(4) - F_{Gamma(4,1.5)}(1.5)",
        compute_fn=_ans_11,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X_1 \sim \Gamma(1, 1.5)$, $X_2 \sim \Gamma(1, 1.5)$, and $X_3 \sim \Gamma(2, 1.5)$ be independent, "
            r"and $Y = X_1 + X_2 + X_3$. We seek $\mathbb{P}(1.5 \le Y \le 4)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By the MGF Convolution Theorem, $M_Y(t) = \left(\frac{1.5}{1.5 - t}\right)^4$ for $t < 1.5$, so $Y \sim \Gamma(4, 1.5)$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Using $F_Y(y) = 1 - e^{-1.5y}\sum_{j=0}^{3} \frac{(1.5y)^j}{j!}$:"
            "\n"
            r"$$F_Y(4) = 1 - 61e^{-6} \approx 0.848796, \qquad F_Y(1.5) = 1 - e^{-2.25}\left(1 + 2.25 + \frac{2.25^2}{2} + \frac{2.25^3}{6}\right) \approx 0.190567.$$"
            "\n"
            r"Subtracting gives $\mathbb{P}(1.5 \le Y \le 4) \approx 0.658229$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$F_{\Gamma(4, 1.5)}(4) - F_{\Gamma(4, 1.5)}(1.5)$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v11)}."
        ),
    )

    # ------------------------------------------------------------------
    # 12. twin of 008: gamma_exp + skew_threshold
    # ------------------------------------------------------------------
    def _ans_12() -> float:
        # X ~ Exp(0.25), Y = 3X - 2, mu_Y = 10, sd_Y = 12, skew = 2 => Y > 34 <=> X > 12 => e^-3
        return float(math.exp(-0.25 * 12.0))

    v12 = _ans_12()
    pb.add(
        12,
        bucket="twin",
        twin_of="S07-G04-008",
        mode_tags=["gamma_exp", "skew_threshold"],
        params={
            "dist_family": "gamma_exp",
            "n": 1,
            "theta": [1, 0.25],
            "a": 3.0,
            "b": -2.0,
            "query_mode": "skew_threshold",
            "kappa": 2.0,
        },
        question=(
            r"A continuous random variable $X$ has MGF $M_X(t) = \frac{1}{1 - 4t}$ for $t < \frac{1}{4}$, "
            r"and $Y = 3X - 2$. Let $\mu_Y = \mathbb{E}[Y]$, $\sigma_Y = \sqrt{\mathrm{Var}(Y)}$, and "
            r"$\kappa = \operatorname{Skew}(Y)$. Find the exact probability $\mathbb{P}(Y > \mu_Y + \kappa\sigma_Y)$."
        ),
        answer_exact="e^{-3}",
        compute_fn=_ans_12,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Writing $M_X(t) = \frac{0.25}{0.25 - t}$ ($t < 0.25$) identifies $X \sim \mathrm{Exp}(0.25)$ (rate $\alpha = 0.25$, mean $4$). "
            r"Let $Y = 3X - 2$. We seek $\mathbb{P}(Y > \mu_Y + \operatorname{Skew}(Y)\sigma_Y)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Since $\operatorname{Skew}(X) = 2$ and skewness is invariant under positive affine scaling, $\operatorname{Skew}(Y) = 2$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Here $\mu_Y = 3(4) - 2 = 10$ and $\sigma_Y = 3(4) = 12$, so $\mu_Y + 2\sigma_Y = 34$. "
            r"The event $3X - 2 > 34$ is equivalent to $X > 12$. Since $X \sim \mathrm{Exp}(0.25)$:"
            "\n"
            r"$$\mathbb{P}(Y > 34) = \mathbb{P}(X > 12) = e^{-0.25 \times 12} = e^{-3}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$e^{-3}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v12)}."
        ),
    )

    return pb.build_list()


if __name__ == "__main__":
    rows = build()
    print(f"Built {len(rows)} valid records for S07-G04.")
