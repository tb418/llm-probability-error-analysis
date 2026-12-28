"""S07-G08: Central Limit Theorem for Sums & Sample Means of n I.I.D. RVs."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
from scipy.stats import binom, gamma as gamma_dist, norm

ROOT = str(Path(__file__).resolve().parents[3])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from templates.author_lib import ProblemBuilder, fmt_p


def _clt_prob(mu_t: float, sd_t: float, a: float | None, b: float | None) -> float:
    hi = 1.0 if b is None else float(norm.cdf((b - mu_t) / sd_t))
    lo = 0.0 if a is None else float(norm.cdf((a - mu_t) / sd_t))
    return float(hi - lo)


def _exact_discrete_sum_prob(n: int, v_supp: list[int], p_supp: list[float], a: int | None, b: int | None) -> float:
    """Exact PMF of S_n for nonnegative integer support via binary-exponentiated np.convolve."""
    max_v = max(v_supp)
    base = np.zeros(max_v + 1, dtype=float)
    for v, p in zip(v_supp, p_supp):
        base[v] += p

    # Binary exponentiation of polynomial `base` to power `n`
    res = np.array([1.0], dtype=float)
    pwr = base.copy()
    exp = n
    while exp > 0:
        if exp & 1:
            res = np.convolve(res, pwr)
        exp >>= 1
        if exp > 0:
            pwr = np.convolve(pwr, pwr)

    lo = 0 if a is None else a
    hi = len(res) - 1 if b is None else min(b, len(res) - 1)
    return float(res[lo : hi + 1].sum())


def build() -> list[dict]:
    pb = ProblemBuilder("S07-G08")

    # ------------------------------------------------------------------
    # 1. Baseline: bern + sum (n=400, p=0.4, S_400 >= 170)
    # ------------------------------------------------------------------
    def _ans_1() -> float:
        n, p = 400, 0.4
        mu_t = n * p  # 160.0
        sd_t = math.sqrt(n * p * (1.0 - p))  # sqrt(96)
        return _clt_prob(mu_t, sd_t, 170.0, None)

    def _true_1() -> float:
        return float(1.0 - binom.cdf(169, 400, 0.4))

    v1, t1 = _ans_1(), _true_1()
    pb.add(
        1,
        bucket="baseline",
        mode_tags=["bern", "sum"],
        params={
            "rv_family": "bern",
            "n": 400,
            "p": 0.4,
            "stat_type": "sum",
            "a": 170.0,
            "b": None,
        },
        question=(
            r"A factory inspects $400$ independently produced microchips, each passing quality control with probability $0.4$. "
            r"Let $S_{400}$ be the total number of passing microchips. "
            r"Using the Central Limit Theorem (without continuity correction), approximate the probability that $S_{400} \ge 170$."
        ),
        answer_exact="1 - Phi(10 / sqrt(96))",
        compute_fn=_ans_1,
        true_compute_fn=_true_1,
        approx_tol=0.02,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X_1, \dots, X_{400} \stackrel{\text{i.i.d.}}{\sim} \mathrm{Bern}(0.4)$ and $S_{400} = \sum_{i=1}^{400} X_i$. "
            r"We approximate $\mathbb{P}(S_{400} \ge 170)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By the Central Limit Theorem (without continuity correction), $S_n \stackrel{d}{\approx} \mathrm{N}(n\mu, n\sigma^2)$, "
            r"so $\mathbb{P}(S_n \ge a) \approx 1 - \Phi\!\left(\frac{a - n\mu}{\sqrt{n}\,\sigma}\right)$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Each $X_i$ has $\mu = 0.4$ and $\sigma^2 = 0.4(0.6) = 0.24$. Thus $\mu_T = 400(0.4) = 160$ "
            r"and $\sigma_T = \sqrt{400 \times 0.24} = \sqrt{96} \approx 9.797959$. Standardizing:"
            "\n"
            r"$$\mathbb{P}(S_{400} \ge 170) \approx 1 - \Phi\!\left(\frac{170 - 160}{\sqrt{96}}\right) = 1 - \Phi(1.020621).$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"Uncorrected CLT approximation: $1 - \Phi\!\left(\frac{10}{\sqrt{96}}\right)$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v1)} (exact Binomial probability: ${t1:.6f}$)."
        ),
    )

    # ------------------------------------------------------------------
    # 2. Baseline: exp + mean (n=80, alpha=0.5, 1.7 <= X_bar <= 2.3)
    # ------------------------------------------------------------------
    def _ans_2() -> float:
        n, alpha = 80, 0.5
        mu = 1.0 / alpha  # 2.0
        sd_t = (1.0 / alpha) / math.sqrt(n)  # 2 / sqrt(80)
        return _clt_prob(mu, sd_t, 1.7, 2.3)

    def _true_2() -> float:
        n, alpha = 80, 0.5
        return float(gamma_dist.cdf(n * 2.3, a=n, scale=1.0 / alpha) - gamma_dist.cdf(n * 1.7, a=n, scale=1.0 / alpha))

    v2, t2 = _ans_2(), _true_2()
    pb.add(
        2,
        bucket="baseline",
        mode_tags=["exp", "mean"],
        params={
            "rv_family": "exp",
            "n": 80,
            "alpha": 0.5,
            "stat_type": "mean",
            "a": 1.7,
            "b": 2.3,
        },
        question=(
            r"A sample of $80$ independent electronic components has lifetimes $X_1, \dots, X_{80}$ that are "
            r"exponentially distributed with rate $\alpha = 0.5$ hours$^{-1}$ (mean $1/\alpha = 2$ hours). "
            r"Let $\bar{X}_{80} = \frac{1}{80}\sum_{i=1}^{80} X_i$ be the sample mean. "
            r"Using the Central Limit Theorem (without continuity correction), approximate the probability that "
            r"$1.7 \le \bar{X}_{80} \le 2.3$."
        ),
        answer_exact="Phi(0.3 * sqrt(80) / 2) - Phi(-0.3 * sqrt(80) / 2)",
        compute_fn=_ans_2,
        true_compute_fn=_true_2,
        approx_tol=0.015,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X_1, \dots, X_{80} \stackrel{\text{i.i.d.}}{\sim} \mathrm{Exp}(0.5)$ and $\bar{X}_{80} = \frac{1}{80}\sum_{i=1}^{80} X_i$. "
            r"We approximate $\mathbb{P}(1.7 \le \bar{X}_{80} \le 2.3)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By the CLT, $\bar{X}_n \stackrel{d}{\approx} \mathrm{N}(\mu, \sigma^2 / n)$ where $\mu = 1/\alpha$ and $\sigma = 1/\alpha$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Here $\mu = 2$, $\sigma = 2$, and $\sigma_{\bar{X}} = \frac{2}{\sqrt{80}} \approx 0.223607$. Standardizing:"
            "\n"
            r"$$\mathbb{P}(1.7 \le \bar{X}_{80} \le 2.3) \approx \Phi\!\left(\frac{2.3 - 2}{0.223607}\right) - \Phi\!\left(\frac{1.7 - 2}{0.223607}\right) "
            r"= \Phi(1.341641) - \Phi(-1.341641).$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"Uncorrected CLT approximation: $2\Phi\!\left(\frac{0.3\sqrt{80}}{2}\right) - 1$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v2)} (exact Gamma probability: ${t2:.6f}$)."
        ),
    )

    # ------------------------------------------------------------------
    # 3. edge_mode: unif + sum (n=120, U(-0.5, 0.5), |S_120| <= 5)
    # ------------------------------------------------------------------
    def _ans_3() -> float:
        n, c, d = 120, -0.5, 0.5
        mu = 0.5 * (c + d)  # 0.0
        var = ((d - c) ** 2) / 12.0  # 1/12
        return _clt_prob(n * mu, math.sqrt(n * var), -5.0, 5.0)

    v3 = _ans_3()
    pb.add(
        3,
        bucket="edge_mode",
        mode_tags=["unif", "sum"],
        params={
            "rv_family": "unif",
            "n": 120,
            "c": -0.5,
            "d": 0.5,
            "stat_type": "sum",
            "a": -5.0,
            "b": 5.0,
        },
        question=(
            r"A billing system rounds $120$ independent transactions, producing i.i.d. rounding errors "
            r"$X_1, \dots, X_{120} \sim \mathrm{U}(-0.5, 0.5)$ cents. Let $S_{120} = \sum_{i=1}^{120} X_i$ be the total rounding error. "
            r"Using the Central Limit Theorem (without continuity correction), approximate the probability that "
            r"$-5 \le S_{120} \le 5$."
        ),
        answer_exact="2 * Phi(5 / sqrt(10)) - 1",
        compute_fn=_ans_3,
        true_compute_fn=None,
        approx_tol=0.015,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X_1, \dots, X_{120} \stackrel{\text{i.i.d.}}{\sim} \mathrm{U}(-0.5, 0.5)$ and $S_{120} = \sum_{i=1}^{120} X_i$. "
            r"We approximate $\mathbb{P}(-5 \le S_{120} \le 5)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"For $X_i \sim \mathrm{U}(c, d)$, $\mu = \frac{c+d}{2}$ and $\sigma^2 = \frac{(d-c)^2}{12}$. "
            r"By the CLT, $S_n \stackrel{d}{\approx} \mathrm{N}(n\mu, n\sigma^2)$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Here $\mu = 0$ and $\sigma^2 = \frac{1}{12}$, so $\mu_T = 0$ and $\sigma_T = \sqrt{120 \cdot \frac{1}{12}} = \sqrt{10} \approx 3.162278$. "
            r"Standardizing:"
            "\n"
            r"$$\mathbb{P}(-5 \le S_{120} \le 5) \approx \Phi\!\left(\frac{5}{\sqrt{10}}\right) - \Phi\!\left(-\frac{5}{\sqrt{10}}\right) "
            r"= 2\Phi(1.581139) - 1.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"Uncorrected CLT approximation: $2\Phi\!\left(\frac{5}{\sqrt{10}}\right) - 1$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v3)}."
        ),
    )

    # ------------------------------------------------------------------
    # 4. edge_mode: discrete_pmf + sum (n=240, v=[0,1,2], p=[0.25,0.5,0.25])
    # ------------------------------------------------------------------
    def _ans_4() -> float:
        n = 240
        v_s, p_s = [0.0, 1.0, 2.0], [0.25, 0.5, 0.25]
        mu = sum(v * p for v, p in zip(v_s, p_s))  # 1.0
        var = sum((v ** 2) * p for v, p in zip(v_s, p_s)) - mu ** 2  # 0.5
        return _clt_prob(n * mu, math.sqrt(n * var), 250.0, None)

    def _true_4() -> float:
        return _exact_discrete_sum_prob(240, [0, 1, 2], [0.25, 0.5, 0.25], 250, None)

    v4, t4 = _ans_4(), _true_4()
    pb.add(
        4,
        bucket="edge_mode",
        mode_tags=["discrete_pmf", "sum"],
        params={
            "rv_family": "discrete_pmf",
            "n": 240,
            "v_supp": [0.0, 1.0, 2.0],
            "p_supp": [0.25, 0.5, 0.25],
            "stat_type": "sum",
            "a": 250.0,
            "b": None,
        },
        question=(
            r"A tour operator books $240$ independent party reservations. Each reservation brings $X_i \in \{0, 1, 2\}$ "
            r"guests with probabilities $(0.25, 0.50, 0.25)$ respectively. Let $S_{240} = \sum_{i=1}^{240} X_i$ be the total number of guests. "
            r"Using the Central Limit Theorem (without continuity correction), approximate the probability that $S_{240} \ge 250$."
        ),
        answer_exact="1 - Phi(10 / sqrt(120))",
        compute_fn=_ans_4,
        true_compute_fn=_true_4,
        approx_tol=0.02,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X_1, \dots, X_{240}$ be i.i.d. with PMF $p(0)=0.25, p(1)=0.50, p(2)=0.25$, and $S_{240} = \sum_{i=1}^{240} X_i$. "
            r"We approximate $\mathbb{P}(S_{240} \ge 250)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Compute $\mu = \mathbb{E}[X_1]$ and $\sigma^2 = \mathbb{E}[X_1^2] - \mu^2$, then apply the CLT (without continuity correction): "
            r"$S_n \stackrel{d}{\approx} \mathrm{N}(n\mu, n\sigma^2)$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Here $\mu = 0(0.25) + 1(0.50) + 2(0.25) = 1$ and $\mathbb{E}[X_1^2] = 0 + 1(0.50) + 4(0.25) = 1.5$, "
            r"so $\sigma^2 = 1.5 - 1^2 = 0.5$. Thus $\mu_T = 240$ and $\sigma_T = \sqrt{240 \times 0.5} = \sqrt{120} \approx 10.954451$. "
            r"Standardizing:"
            "\n"
            r"$$\mathbb{P}(S_{240} \ge 250) \approx 1 - \Phi\!\left(\frac{250 - 240}{\sqrt{120}}\right) = 1 - \Phi(0.912871).$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"Uncorrected CLT approximation: $1 - \Phi\!\left(\frac{10}{\sqrt{120}}\right)$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v4)} (exact discrete convolution probability: ${t4:.6f}$)."
        ),
    )

    # ------------------------------------------------------------------
    # 5. edge_mode: moment_matched + mean (n=60, mu=75, sigma=12)
    # ------------------------------------------------------------------
    def _ans_5() -> float:
        n, mu, sigma = 60, 75.0, 12.0
        return _clt_prob(mu, sigma / math.sqrt(n), 72.0, 78.0)

    v5 = _ans_5()
    pb.add(
        5,
        bucket="edge_mode",
        mode_tags=["moment_matched", "mean"],
        params={
            "rv_family": "moment_matched",
            "n": 60,
            "mu": 75.0,
            "sigma": 12.0,
            "stat_type": "mean",
            "a": 72.0,
            "b": 78.0,
        },
        question=(
            r"Standardized exam scores $X_1, \dots, X_{60}$ are independent and identically distributed with mean $\mu = 75$ "
            r"and standard deviation $\sigma = 12$. Let $\bar{X}_{60} = \frac{1}{60}\sum_{i=1}^{60} X_i$ be the sample mean. "
            r"Using the Central Limit Theorem (without continuity correction), approximate the probability that "
            r"$72 \le \bar{X}_{60} \le 78$."
        ),
        answer_exact="2 * Phi(3 * sqrt(60) / 12) - 1",
        compute_fn=_ans_5,
        true_compute_fn=None,
        approx_tol=0.02,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X_1, \dots, X_{60}$ be i.i.d. with mean $\mu = 75$ and SD $\sigma = 12$, and $\bar{X}_{60} = \frac{1}{60}\sum_{i=1}^{60} X_i$. "
            r"We approximate $\mathbb{P}(72 \le \bar{X}_{60} \le 78)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By the CLT, $\bar{X}_n \stackrel{d}{\approx} \mathrm{N}(\mu, \sigma^2 / n)$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Here $\mu_{\bar{X}} = 75$ and $\sigma_{\bar{X}} = \frac{12}{\sqrt{60}} \approx 1.549193$. Standardizing:"
            "\n"
            r"$$\mathbb{P}(72 \le \bar{X}_{60} \le 78) \approx \Phi\!\left(\frac{78 - 75}{1.549193}\right) - \Phi\!\left(\frac{72 - 75}{1.549193}\right) "
            r"= 2\Phi(1.936492) - 1.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"Uncorrected CLT approximation: $2\Phi\!\left(\frac{\sqrt{60}}{4}\right) - 1$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v5)}."
        ),
    )

    # ------------------------------------------------------------------
    # 6. edge_mode: exp + sum (n=60, alpha=2.0, S_60 <= 32.0)
    # ------------------------------------------------------------------
    def _ans_6() -> float:
        n, alpha = 60, 2.0
        mu_t = n * (1.0 / alpha)  # 30.0
        sd_t = math.sqrt(n) * (1.0 / alpha)  # sqrt(60) / 2
        return _clt_prob(mu_t, sd_t, None, 32.0)

    def _true_6() -> float:
        return float(gamma_dist.cdf(32.0, a=60, scale=1.0 / 2.0))

    v6, t6 = _ans_6(), _true_6()
    pb.add(
        6,
        bucket="edge_mode",
        mode_tags=["exp", "sum"],
        params={
            "rv_family": "exp",
            "n": 60,
            "alpha": 2.0,
            "stat_type": "sum",
            "a": None,
            "b": 32.0,
        },
        question=(
            r"Inter-arrival times $X_1, \dots, X_{60}$ between $60$ consecutive calls at a helpdesk are i.i.d. "
            r"exponentially distributed with rate $\alpha = 2$ calls per minute (mean $1/\alpha = 0.5$ minutes). "
            r"Let $S_{60} = \sum_{i=1}^{60} X_i$ be the total time until the $60$th call arrives. "
            r"Using the Central Limit Theorem (without continuity correction), approximate the probability that $S_{60} \le 32$."
        ),
        answer_exact="Phi(4 / sqrt(60))",
        compute_fn=_ans_6,
        true_compute_fn=_true_6,
        approx_tol=0.015,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X_1, \dots, X_{60} \stackrel{\text{i.i.d.}}{\sim} \mathrm{Exp}(2)$ and $S_{60} = \sum_{i=1}^{60} X_i$. "
            r"We approximate $\mathbb{P}(S_{60} \le 32)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"For $X_i \sim \mathrm{Exp}(\alpha)$, $\mu = 1/\alpha$ and $\sigma = 1/\alpha$. By the CLT, $S_n \stackrel{d}{\approx} \mathrm{N}(n\mu, n\sigma^2)$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Here $\mu = 0.5, \sigma = 0.5$, so $\mu_T = 60(0.5) = 30$ and $\sigma_T = \sqrt{60}(0.5) \approx 3.872983$. "
            r"Standardizing:"
            "\n"
            r"$$\mathbb{P}(S_{60} \le 32) \approx \Phi\!\left(\frac{32 - 30}{\sqrt{60}/2}\right) = \Phi\!\left(\frac{4}{\sqrt{60}}\right) = \Phi(0.516398).$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"Uncorrected CLT approximation: $\Phi\!\left(\frac{4}{\sqrt{60}}\right)$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v6)} (exact Gamma probability: ${t6:.6f}$)."
        ),
    )

    # ------------------------------------------------------------------
    # 7. trap: moment_matched + mean (sample mean SD = sigma / sqrt(n))
    # ------------------------------------------------------------------
    def _ans_7() -> float:
        n, mu, sigma = 100, 50.0, 10.0
        return _clt_prob(mu, sigma / math.sqrt(n), 51.5, None)

    v7 = _ans_7()
    pb.add(
        7,
        bucket="trap",
        trap_tag="clt_sample_mean_vs_sum_sd",
        mode_tags=["moment_matched", "mean"],
        params={
            "rv_family": "moment_matched",
            "n": 100,
            "mu": 50.0,
            "sigma": 10.0,
            "stat_type": "mean",
            "a": 51.5,
            "b": None,
        },
        question=(
            r"A sample of $100$ independent measurements $X_1, \dots, X_{100}$ is drawn from a population with mean "
            r"$\mu = 50$ and standard deviation $\sigma = 10$. Let $\bar{X}_{100} = \frac{1}{100}\sum_{i=1}^{100} X_i$ be the sample mean. "
            r"Using the Central Limit Theorem (without continuity correction), approximate the probability that $\bar{X}_{100} \ge 51.5$."
        ),
        answer_exact="1 - Phi(1.5)",
        compute_fn=_ans_7,
        true_compute_fn=None,
        approx_tol=0.015,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X_1, \dots, X_{100}$ be i.i.d. with $\mu = 50$ and $\sigma = 10$, and $\bar{X}_{100} = \frac{1}{100}\sum_{i=1}^{100} X_i$. "
            r"We approximate $\mathbb{P}(\bar{X}_{100} \ge 51.5)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By the CLT, the sample mean satisfies $\bar{X}_n \stackrel{d}{\approx} \mathrm{N}(\mu, \sigma^2 / n)$, "
            r"with standard deviation $\sigma / \sqrt{n}$ (not $\sigma$)."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Here $\mu_{\bar{X}} = 50$ and $\sigma_{\bar{X}} = \frac{10}{\sqrt{100}} = 1$. Standardizing:"
            "\n"
            r"$$\mathbb{P}(\bar{X}_{100} \ge 51.5) \approx 1 - \Phi\!\left(\frac{51.5 - 50}{1}\right) = 1 - \Phi(1.5).$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"Uncorrected CLT approximation: $1 - \Phi(1.5)$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v7)}."
        ),
    )

    # ------------------------------------------------------------------
    # 8. trap: exp + sum (rate alpha=0.25 -> mean 4, not 0.25)
    # ------------------------------------------------------------------
    def _ans_8() -> float:
        n, alpha = 80, 0.25
        mu_t = n * (1.0 / alpha)  # 320.0
        sd_t = math.sqrt(n) * (1.0 / alpha)  # 4 * sqrt(80)
        return _clt_prob(mu_t, sd_t, 350.0, None)

    def _true_8() -> float:
        return float(1.0 - gamma_dist.cdf(350.0, a=80, scale=1.0 / 0.25))

    v8, t8 = _ans_8(), _true_8()
    pb.add(
        8,
        bucket="trap",
        trap_tag="clt_exp_rate_vs_mean",
        mode_tags=["exp", "sum"],
        params={
            "rv_family": "exp",
            "n": 80,
            "alpha": 0.25,
            "stat_type": "sum",
            "a": 350.0,
            "b": None,
        },
        question=(
            r"A machine performs $80$ sequential tasks whose durations $X_1, \dots, X_{80}$ are i.i.d. "
            r"exponentially distributed with rate $\alpha = 0.25$ minutes$^{-1}$ (mean $1/\alpha = 4$ minutes). "
            r"Let $S_{80} = \sum_{i=1}^{80} X_i$ be the total completion time. "
            r"Using the Central Limit Theorem (without continuity correction), approximate the probability that $S_{80} \ge 350$."
        ),
        answer_exact="1 - Phi(30 / (4 * sqrt(80)))",
        compute_fn=_ans_8,
        true_compute_fn=_true_8,
        approx_tol=0.02,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X_1, \dots, X_{80} \stackrel{\text{i.i.d.}}{\sim} \mathrm{Exp}(0.25)$ (rate $\alpha = 0.25$, so $\mu = \sigma = 1/0.25 = 4$), "
            r"and $S_{80} = \sum_{i=1}^{80} X_i$. We approximate $\mathbb{P}(S_{80} \ge 350)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By the CLT, $S_n \stackrel{d}{\approx} \mathrm{N}(n\mu, n\sigma^2) = \mathrm{N}(n/\alpha, n/\alpha^2)$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Here $\mu_T = 80(4) = 320$ and $\sigma_T = \sqrt{80}(4) \approx 35.777088$. Standardizing:"
            "\n"
            r"$$\mathbb{P}(S_{80} \ge 350) \approx 1 - \Phi\!\left(\frac{350 - 320}{4\sqrt{80}}\right) = 1 - \Phi(0.838525).$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"Uncorrected CLT approximation: $1 - \Phi\!\left(\frac{15}{2\sqrt{80}}\right)$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v8)} (exact Gamma probability: ${t8:.6f}$)."
        ),
    )

    # ------------------------------------------------------------------
    # 9. twin of 001: bern + sum (n=500, p=0.3, S_500 >= 160)
    # ------------------------------------------------------------------
    def _ans_9() -> float:
        n, p = 500, 0.3
        mu_t = n * p  # 150.0
        sd_t = math.sqrt(n * p * (1.0 - p))  # sqrt(105)
        return _clt_prob(mu_t, sd_t, 160.0, None)

    def _true_9() -> float:
        return float(1.0 - binom.cdf(159, 500, 0.3))

    v9, t9 = _ans_9(), _true_9()
    pb.add(
        9,
        bucket="twin",
        twin_of="S07-G08-001",
        mode_tags=["bern", "sum"],
        params={
            "rv_family": "bern",
            "n": 500,
            "p": 0.3,
            "stat_type": "sum",
            "a": 160.0,
            "b": None,
        },
        question=(
            r"A clinic administers a screening test to $500$ independent patients, each testing positive with probability $0.3$. "
            r"Let $S_{500}$ be the total number of positive tests. "
            r"Using the Central Limit Theorem (without continuity correction), approximate the probability that $S_{500} \ge 160$."
        ),
        answer_exact="1 - Phi(10 / sqrt(105))",
        compute_fn=_ans_9,
        true_compute_fn=_true_9,
        approx_tol=0.02,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X_1, \dots, X_{500} \stackrel{\text{i.i.d.}}{\sim} \mathrm{Bern}(0.3)$ and $S_{500} = \sum_{i=1}^{500} X_i$. "
            r"We approximate $\mathbb{P}(S_{500} \ge 160)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By the CLT (without continuity correction), $S_n \stackrel{d}{\approx} \mathrm{N}(np, np(1-p))$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Here $\mu_T = 500(0.3) = 150$ and $\sigma_T = \sqrt{500(0.3)(0.7)} = \sqrt{105} \approx 10.246951$. Standardizing:"
            "\n"
            r"$$\mathbb{P}(S_{500} \ge 160) \approx 1 - \Phi\!\left(\frac{160 - 150}{\sqrt{105}}\right) = 1 - \Phi(0.975900).$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"Uncorrected CLT approximation: $1 - \Phi\!\left(\frac{10}{\sqrt{105}}\right)$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v9)} (exact Binomial probability: ${t9:.6f}$)."
        ),
    )

    # ------------------------------------------------------------------
    # 10. twin of 007: moment_matched + mean (n=81, mu=120, sigma=18)
    # ------------------------------------------------------------------
    def _ans_10() -> float:
        n, mu, sigma = 81, 120.0, 18.0
        return _clt_prob(mu, sigma / math.sqrt(n), 123.0, None)

    v10 = _ans_10()
    pb.add(
        10,
        bucket="twin",
        twin_of="S07-G08-007",
        mode_tags=["moment_matched", "mean"],
        params={
            "rv_family": "moment_matched",
            "n": 81,
            "mu": 120.0,
            "sigma": 18.0,
            "stat_type": "mean",
            "a": 123.0,
            "b": None,
        },
        question=(
            r"A logistics hub records $81$ independent package weights $X_1, \dots, X_{81}$ from a distribution with mean "
            r"$\mu = 120$ g and standard deviation $\sigma = 18$ g. Let $\bar{X}_{81} = \frac{1}{81}\sum_{i=1}^{81} X_i$ be the sample mean. "
            r"Using the Central Limit Theorem (without continuity correction), approximate the probability that $\bar{X}_{81} \ge 123$."
        ),
        answer_exact="1 - Phi(1.5)",
        compute_fn=_ans_10,
        true_compute_fn=None,
        approx_tol=0.015,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X_1, \dots, X_{81}$ be i.i.d. with $\mu = 120$ and $\sigma = 18$, and $\bar{X}_{81} = \frac{1}{81}\sum_{i=1}^{81} X_i$. "
            r"We approximate $\mathbb{P}(\bar{X}_{81} \ge 123)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By the CLT, $\bar{X}_n \stackrel{d}{\approx} \mathrm{N}(\mu, \sigma^2 / n)$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Here $\mu_{\bar{X}} = 120$ and $\sigma_{\bar{X}} = \frac{18}{\sqrt{81}} = 2$. Standardizing:"
            "\n"
            r"$$\mathbb{P}(\bar{X}_{81} \ge 123) \approx 1 - \Phi\!\left(\frac{123 - 120}{2}\right) = 1 - \Phi(1.5).$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"Uncorrected CLT approximation: $1 - \Phi(1.5)$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v10)}."
        ),
    )

    return pb.build_list()


if __name__ == "__main__":
    rows = build()
    print(f"Built {len(rows)} valid records for S07-G08.")
