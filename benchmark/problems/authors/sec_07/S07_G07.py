"""S07-G07: Exact Linear Combinations & Sample Means of Independent Normal RVs."""

from __future__ import annotations

import math
import sys
from pathlib import Path

from scipy.stats import norm

ROOT = str(Path(__file__).resolve().parents[3])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from templates.author_lib import ProblemBuilder, fmt_p


def _normal_lincomb_prob(mu: list[float], var: list[float], alpha: list[float], beta: float, a: float | None, b: float | None) -> float:
    mu_w = beta + sum(al * m for al, m in zip(alpha, mu))
    var_w = sum((al ** 2) * v for al, v in zip(alpha, var))
    sd_w = math.sqrt(var_w)
    hi = 1.0 if b is None else float(norm.cdf((b - mu_w) / sd_w))
    lo = 0.0 if a is None else float(norm.cdf((a - mu_w) / sd_w))
    return float(hi - lo)


def build() -> list[dict]:
    pb = ProblemBuilder("S07-G07")

    # ------------------------------------------------------------------
    # 1. Baseline: n=2 linear combination W = 5 + 2X_1 - X_2
    # ------------------------------------------------------------------
    def _ans_1() -> float:
        return _normal_lincomb_prob([10.0, 20.0], [4.0, 9.0], [2.0, -1.0], 5.0, 2.0, 12.0)

    v1 = _ans_1()
    pb.add(
        1,
        bucket="baseline",
        mode_tags=["normal_lincomb"],
        params={
            "n": 2,
            "mu": [10.0, 20.0],
            "var": [4.0, 9.0],
            "alpha": [2.0, -1.0],
            "beta": 5.0,
            "a": 2.0,
            "b": 12.0,
        },
        question=(
            r"Let $X_1$ and $X_2$ be independent normal random variables with $X_1 \sim \mathrm{N}(10, 4)$ "
            r"and $X_2 \sim \mathrm{N}(20, 9)$, where the second parameter denotes the variance. "
            r"Define $W = 5 + 2X_1 - X_2$. Find the exact probability $\mathbb{P}(2 \le W \le 12)$."
        ),
        answer_exact="Phi(1.4) - Phi(-0.6)",
        compute_fn=_ans_1,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X_1 \sim \mathrm{N}(10, 4)$ and $X_2 \sim \mathrm{N}(20, 9)$ be independent (with variances $\sigma_1^2 = 4, \sigma_2^2 = 9$), "
            r"and $W = 5 + 2X_1 - X_2$. We seek $\mathbb{P}(2 \le W \le 12)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By the Normal MGF and MGF Convolution Theorem, $W \sim \mathrm{N}(\mu_W, \sigma_W^2)$ where "
            r"$\mu_W = \beta + \sum_{i=1}^n \alpha_i \mu_i$ and $\sigma_W^2 = \sum_{i=1}^n \alpha_i^2 \sigma_i^2$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Computing mean and variance:"
            "\n"
            r"$$\mu_W = 5 + 2(10) - 1(20) = 5, \qquad \sigma_W^2 = 2^2(4) + (-1)^2(9) = 16 + 9 = 25 \implies \sigma_W = 5.$$"
            "\n"
            r"Standardizing to $Z = \frac{W - 5}{5} \sim \mathrm{N}(0, 1)$:"
            "\n"
            r"$$\mathbb{P}(2 \le W \le 12) = \Phi\!\left(\frac{12 - 5}{5}\right) - \Phi\!\left(\frac{2 - 5}{5}\right) = \Phi(1.4) - \Phi(-0.6).$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\Phi(1.4) - \Phi(-0.6)$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v1)}."
        ),
    )

    # ------------------------------------------------------------------
    # 2. edge_mode: sample mean of n=10 i.i.d. Normals, upper tail
    # ------------------------------------------------------------------
    def _ans_2() -> float:
        return _normal_lincomb_prob([50.0] * 10, [25.0] * 10, [0.1] * 10, 0.0, 52.0, None)

    v2 = _ans_2()
    pb.add(
        2,
        bucket="edge_mode",
        mode_tags=["normal_lincomb"],
        params={
            "n": 10,
            "mu": [50.0] * 10,
            "var": [25.0] * 10,
            "alpha": [0.1] * 10,
            "beta": 0.0,
            "a": 52.0,
            "b": None,
        },
        question=(
            r"A random sample $X_1, \dots, X_{10}$ of $10$ independent measurements is drawn from $\mathrm{N}(50, 25)$, "
            r"where the second parameter denotes the variance. Let $\bar{X} = \frac{1}{10}\sum_{i=1}^{10} X_i$ be the sample mean. "
            r"Find the exact probability $\mathbb{P}(\bar{X} \ge 52)$."
        ),
        answer_exact="1 - Phi(2 / sqrt(2.5))",
        compute_fn=_ans_2,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X_1, \dots, X_{10} \stackrel{\text{i.i.d.}}{\sim} \mathrm{N}(50, 25)$ (variance $\sigma^2 = 25$), "
            r"and $\bar{X} = \sum_{i=1}^{10} 0.1 X_i$. We seek $\mathbb{P}(\bar{X} \ge 52)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By MGF convolution, $\bar{X} \sim \mathrm{N}(\mu, \sigma^2 / n)$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Here $\mu_{\bar{X}} = 50$ and $\sigma_{\bar{X}}^2 = \frac{25}{10} = 2.5$, so $\sigma_{\bar{X}} = \sqrt{2.5} \approx 1.581139$. "
            r"Standardizing:"
            "\n"
            r"$$\mathbb{P}(\bar{X} \ge 52) = 1 - \Phi\!\left(\frac{52 - 50}{\sqrt{2.5}}\right) = 1 - \Phi(1.264911).$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$1 - \Phi\left(\frac{2}{\sqrt{2.5}}\right)$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v2)}."
        ),
    )

    # ------------------------------------------------------------------
    # 3. trap: variance vs SD + difference X_1 - X_2 <= 0
    # ------------------------------------------------------------------
    def _ans_3() -> float:
        return _normal_lincomb_prob([12.0, 18.0], [16.0, 9.0], [1.0, -1.0], 0.0, None, 0.0)

    v3 = _ans_3()
    pb.add(
        3,
        bucket="trap",
        trap_tag="variance_vs_sd_normal",
        mode_tags=["normal_lincomb"],
        params={
            "n": 2,
            "mu": [12.0, 18.0],
            "var": [16.0, 9.0],
            "alpha": [1.0, -1.0],
            "beta": 0.0,
            "a": None,
            "b": 0.0,
        },
        question=(
            r"Two independent sensors produce readings $X_1 \sim \mathrm{N}(12, 16)$ and $X_2 \sim \mathrm{N}(18, 9)$, "
            r"where the second parameter denotes the variance. "
            r"Find the exact probability $\mathbb{P}(X_1 - X_2 \le 0)$."
        ),
        answer_exact="Phi(1.2)",
        compute_fn=_ans_3,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X_1 \sim \mathrm{N}(12, 16)$ ($\sigma_1^2 = 16$) and $X_2 \sim \mathrm{N}(18, 9)$ ($\sigma_2^2 = 9$) be independent, "
            r"and $W = X_1 - X_2$. We seek $\mathbb{P}(W \le 0)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By MGF convolution, $W \sim \mathrm{N}(\mu_1 - \mu_2, \sigma_1^2 + \sigma_2^2)$ (variances add for independent differences)."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Here $\mu_W = 12 - 18 = -6$ and $\sigma_W^2 = 16 + 9 = 25$ ($\sigma_W = 5$). Standardizing:"
            "\n"
            r"$$\mathbb{P}(W \le 0) = \Phi\!\left(\frac{0 - (-6)}{5}\right) = \Phi(1.2).$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\Phi(1.2)$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v3)}."
        ),
    )

    # ------------------------------------------------------------------
    # 4. trap: weighted difference 2X_1 - 1.5X_2 + 1 (variances add)
    # ------------------------------------------------------------------
    def _ans_4() -> float:
        return _normal_lincomb_prob([30.0, 25.0], [36.0, 64.0], [2.0, -1.5], 1.0, 20.0, None)

    v4 = _ans_4()
    pb.add(
        4,
        bucket="trap",
        trap_tag="normal_difference_variance_adds",
        mode_tags=["normal_lincomb"],
        params={
            "n": 2,
            "mu": [30.0, 25.0],
            "var": [36.0, 64.0],
            "alpha": [2.0, -1.5],
            "beta": 1.0,
            "a": 20.0,
            "b": None,
        },
        question=(
            r"Let $X_1 \sim \mathrm{N}(30, 36)$ and $X_2 \sim \mathrm{N}(25, 64)$ be independent normal random variables, "
            r"where the second parameter denotes the variance. Define $W = 1 + 2X_1 - 1.5X_2$. "
            r"Find the exact probability $\mathbb{P}(W \ge 20)$."
        ),
        answer_exact="1 - Phi(-3.5 / sqrt(288))",
        compute_fn=_ans_4,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X_1 \sim \mathrm{N}(30, 36)$ and $X_2 \sim \mathrm{N}(25, 64)$ be independent, and $W = 1 + 2X_1 - 1.5X_2$. "
            r"We seek $\mathbb{P}(W \ge 20)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By MGF convolution, $W \sim \mathrm{N}(\mu_W, \sigma_W^2)$ with $\mu_W = \beta + \alpha_1\mu_1 + \alpha_2\mu_2$ "
            r"and $\sigma_W^2 = \alpha_1^2 \sigma_1^2 + \alpha_2^2 \sigma_2^2$ (note $\alpha_2^2 > 0$, so variances add)."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Computing:"
            "\n"
            r"$$\mu_W = 1 + 2(30) - 1.5(25) = 23.5, \qquad \sigma_W^2 = 2^2(36) + (-1.5)^2(64) = 144 + 144 = 288.$$"
            "\n"
            r"With $\sigma_W = \sqrt{288} = 12\sqrt{2} \approx 16.970563$, standardizing gives:"
            "\n"
            r"$$\mathbb{P}(W \ge 20) = 1 - \Phi\!\left(\frac{20 - 23.5}{\sqrt{288}}\right) = 1 - \Phi(-0.206239) = \Phi(0.206239).$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\Phi\!\left(\frac{3.5}{12\sqrt{2}}\right)$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v4)}."
        ),
    )

    # ------------------------------------------------------------------
    # 5. twin of 001: n=2 linear combination W = 10 + 3X_1 - 2X_2
    # ------------------------------------------------------------------
    def _ans_5() -> float:
        return _normal_lincomb_prob([15.0, 25.0], [9.0, 16.0], [3.0, -2.0], 10.0, 0.0, 15.0)

    v5 = _ans_5()
    pb.add(
        5,
        bucket="twin",
        twin_of="S07-G07-001",
        mode_tags=["normal_lincomb"],
        params={
            "n": 2,
            "mu": [15.0, 25.0],
            "var": [9.0, 16.0],
            "alpha": [3.0, -2.0],
            "beta": 10.0,
            "a": 0.0,
            "b": 15.0,
        },
        question=(
            r"Two independent financial indices have daily returns $X_1 \sim \mathrm{N}(15, 9)$ and $X_2 \sim \mathrm{N}(25, 16)$, "
            r"where the second parameter denotes the variance. Define a hedged portfolio score $W = 10 + 3X_1 - 2X_2$. "
            r"Find the exact probability $\mathbb{P}(0 \le W \le 15)$."
        ),
        answer_exact="Phi(10 / sqrt(145)) - Phi(-5 / sqrt(145))",
        compute_fn=_ans_5,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X_1 \sim \mathrm{N}(15, 9)$ and $X_2 \sim \mathrm{N}(25, 16)$ be independent, and $W = 10 + 3X_1 - 2X_2$. "
            r"We seek $\mathbb{P}(0 \le W \le 15)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By the Normal MGF and Convolution Theorem, $W \sim \mathrm{N}(\mu_W, \sigma_W^2)$ with "
            r"$\mu_W = \beta + \alpha_1\mu_1 + \alpha_2\mu_2$ and $\sigma_W^2 = \alpha_1^2\sigma_1^2 + \alpha_2^2\sigma_2^2$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Here $\mu_W = 10 + 3(15) - 2(25) = 5$ and $\sigma_W^2 = 3^2(9) + (-2)^2(16) = 81 + 64 = 145$, "
            r"so $\sigma_W = \sqrt{145} \approx 12.041595$. Standardizing:"
            "\n"
            r"$$\mathbb{P}(0 \le W \le 15) = \Phi\!\left(\frac{15 - 5}{\sqrt{145}}\right) - \Phi\!\left(\frac{0 - 5}{\sqrt{145}}\right) "
            r"= \Phi(0.830455) - \Phi(-0.415227).$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\Phi\!\left(\frac{10}{\sqrt{145}}\right) - \Phi\!\left(-\frac{5}{\sqrt{145}}\right)$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v5)}."
        ),
    )

    return pb.build_list()


if __name__ == "__main__":
    rows = build()
    print(f"Built {len(rows)} valid records for S07-G07.")
