"""Pure-analytical problem builder for S05-G09: Non-Monotone & Piecewise Univariate Transformations."""

from __future__ import annotations

import math
from fractions import Fraction
import sys
from pathlib import Path
from scipy.stats import norm as scipy_norm

ROOT = str(Path(__file__).resolve().parents[3])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from templates.author_lib import ProblemBuilder, fmt_p


def build() -> list[dict]:
    pb = ProblemBuilder("S05-G09")

    # 1. baseline - square, normal (standard)
    def _ans_1() -> float:
        return float(2.0 * (scipy_norm.cdf(1.5) - scipy_norm.cdf(0.5)))

    v1 = _ans_1()
    pb.add(
        1,
        bucket="baseline",
        mode_tags=["square", "normal"],
        params={
            "transform_mode": "square",
            "base_dist": "normal",
            "mu": 0.0,
            "sigma": 1.0,
            "u": 0.25,
            "v": 2.25,
        },
        question=(
            r"Let $X \sim \mathrm{N}(0, 1)$ be a standard normal random variable (mean $\mu = 0$, standard deviation $\sigma = 1$, "
            r"variance $1$), and define the squared signal power $Y = X^2$. What is $\mathbb{P}(0.25 \le Y \le 2.25)$?"
        ),
        answer_exact="2*(Phi(1.5) - Phi(0.5))",
        compute_fn=_ans_1,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X \sim \mathrm{N}(0, 1)$ and $Y = X^2$. We seek $\mathbb{P}(0.25 \le Y \le 2.25)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"For $y > 0$, $F_Y(y) = \mathbb{P}(-\sqrt{y} \le X \le \sqrt{y}) = \Phi(\sqrt{y}) - \Phi(-\sqrt{y}) = 2\Phi(\sqrt{y}) - 1$. "
            r"Hence $\mathbb{P}(u \le Y \le v) = 2\bigl(\Phi(\sqrt{v}) - \Phi(\sqrt{u})\bigr)$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"With $u = 0.25$ ($\sqrt{u} = 0.5$) and $v = 2.25$ ($\sqrt{v} = 1.5$), "
            r"$\mathbb{P}(0.25 \le Y \le 2.25) = 2(\Phi(1.5) - \Phi(0.5))$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$2(\Phi(1.5) - \Phi(0.5))$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v1)}."
        ),
    )

    # 2. edge_mode - sqrt_abs, normal
    def _ans_2() -> float:
        sigma = 2.0
        return float(2.0 * (scipy_norm.cdf((1.5 ** 2) / sigma) - scipy_norm.cdf((0.5 ** 2) / sigma)))

    v2 = _ans_2()
    pb.add(
        2,
        bucket="edge_mode",
        mode_tags=["sqrt_abs", "normal"],
        params={
            "transform_mode": "sqrt_abs",
            "base_dist": "normal",
            "mu": 0.0,
            "sigma": 2.0,
            "u": 0.5,
            "v": 1.5,
        },
        question=(
            r"Let $X \sim \mathrm{N}(0, 2^2)$ (mean $\mu = 0$, standard deviation $\sigma = 2$, variance $\sigma^2 = 4$), "
            r"and define $Y = \sqrt{|X|}$. What is $\mathbb{P}(0.5 \le Y \le 1.5)$?"
        ),
        answer_exact="2*(Phi(1.125) - Phi(0.125))",
        compute_fn=_ans_2,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X \sim \mathrm{N}(0, 4)$ and $Y = \sqrt{|X|}$. We seek $\mathbb{P}(0.5 \le Y \le 1.5)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"For $y \ge 0$, $F_Y(y) = \mathbb{P}(\sqrt{|X|} \le y) = \mathbb{P}(-y^2 \le X \le y^2) = 2\Phi(y^2/\sigma) - 1$. "
            r"Thus $\mathbb{P}(u \le Y \le v) = 2\bigl(\Phi(v^2/\sigma) - \Phi(u^2/\sigma)\bigr)$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"With $u = 0.5$ ($u^2 = 0.25$), $v = 1.5$ ($v^2 = 2.25$), and $\sigma = 2$, "
            r"$u^2/\sigma = 0.125$ and $v^2/\sigma = 1.125$. "
            r"So $\mathbb{P}(0.5 \le Y \le 1.5) = 2(\Phi(1.125) - \Phi(0.125))$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$2(\Phi(1.125) - \Phi(0.125))$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v2)}."
        ),
    )

    # 3. edge_mode - folded_reciprocal, exp
    def _ans_3() -> float:
        alpha, c, u, v = 1.0, 2.0, 0.5, 1.5
        return (math.exp(-alpha * u) - math.exp(-alpha * v)) + (
            math.exp(-alpha * (c ** 2) / v) - math.exp(-alpha * (c ** 2) / u)
        )

    v3 = _ans_3()
    pb.add(
        3,
        bucket="edge_mode",
        mode_tags=["folded_reciprocal", "exp"],
        params={
            "transform_mode": "folded_reciprocal",
            "base_dist": "exp",
            "alpha": 1.0,
            "c": 2.0,
            "u": 0.5,
            "v": 1.5,
        },
        question=(
            r"Let $X$ be exponentially distributed with rate $\alpha = 1.0$ (mean $1$), and define the piecewise "
            r"folded-reciprocal transformation with threshold $c = 2$: "
            r"$Y = X$ if $X \le 2$, and $Y = 4/X$ if $X > 2$. What is $\mathbb{P}(0.5 \le Y \le 1.5)$?"
        ),
        answer_exact="e^(-0.5) - e^(-1.5) + e^(-8/3) - e^(-8)",
        compute_fn=_ans_3,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X \sim \mathrm{Exp}(1)$ and $Y = \psi(X)$ where $\psi(x) = x$ for $x \le 2$ and $4/x$ for $x > 2$. "
            r"We seek $\mathbb{P}(0.5 \le Y \le 1.5)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By the Law of Total Probability over $\{X \le c\}$ and $\{X > c\}$, for $0 \le u < v \le c$: "
            r"$\mathbb{P}(u \le Y \le v) = \mathbb{P}(u \le X \le v) + \mathbb{P}\!\left(\frac{c^2}{v} \le X \le \frac{c^2}{u}\right) "
            r"= (e^{-\alpha u} - e^{-\alpha v}) + (e^{-\alpha c^2/v} - e^{-\alpha c^2/u})$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"With $\alpha = 1$, $c^2 = 4$, $u = 0.5$, and $v = 1.5$, the two preimage intervals are $[0.5, 1.5]$ and $[4/1.5, 4/0.5] = [8/3, 8]$. "
            r"Hence $\mathbb{P}(0.5 \le Y \le 1.5) = (e^{-0.5} - e^{-1.5}) + (e^{-8/3} - e^{-8})$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$e^{-0.5} - e^{-1.5} + e^{-8/3} - e^{-8}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v3)}."
        ),
    )

    # 4. edge_mode - folded_reciprocal, uniform
    def _ans_4() -> float:
        val = Fraction(1, 6) + Fraction(2, 6)
        assert val == Fraction(1, 2)
        return float(val)

    v4 = _ans_4()
    pb.add(
        4,
        bucket="edge_mode",
        mode_tags=["folded_reciprocal", "uniform"],
        params={
            "transform_mode": "folded_reciprocal",
            "base_dist": "uniform",
            "a": 0.0,
            "b": 6.0,
            "c": 2.0,
            "u": 1.0,
            "v": 2.0,
        },
        question=(
            r"Let $X \sim \mathrm{U}(0, 6)$, and define the piecewise transformation with folding threshold $c = 2$: "
            r"$Y = X$ if $X \le 2$, and $Y = 4/X$ if $X > 2$. What is $\mathbb{P}(1.0 \le Y \le 2.0)$?"
        ),
        answer_exact="1/2",
        compute_fn=_ans_4,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X \sim \mathrm{U}(0, 6)$ and $Y = X$ if $X \le 2$ else $4/X$. We seek $\mathbb{P}(1.0 \le Y \le 2.0)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Splitting over $\{X \le 2\}$ and $\{X > 2\}$: "
            r"$1 \le Y \le 2 \iff (1 \le X \le 2) \text{ or } (1 \le 4/X \le 2, X > 2)$, i.e., $X \in [1, 2] \cup [2, 4] = [1, 4]$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Since $X \sim \mathrm{U}(0, 6)$, $\mathbb{P}(1 \le X \le 4) = \frac{4 - 1}{6} = \frac{3}{6} = \frac{1}{2}$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{1}{2}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v4)}."
        ),
    )

    # 5. trap - non_monotone_two_branches_asymmetric (square, uniform)
    def _ans_5() -> float:
        a, b = -1.0, 3.0
        def _cdf_u(x: float) -> float:
            if x <= a:
                return 0.0
            if x >= b:
                return 1.0
            return (x - a) / (b - a)
        return (_cdf_u(2.0) - _cdf_u(-2.0)) - (_cdf_u(0.5) - _cdf_u(-0.5))

    v5 = _ans_5()
    pb.add(
        5,
        bucket="trap",
        trap_tag="non_monotone_two_branches_asymmetric",
        mode_tags=["square", "uniform"],
        params={
            "transform_mode": "square",
            "base_dist": "uniform",
            "a": -1.0,
            "b": 3.0,
            "u": 0.25,
            "v": 4.0,
        },
        question=(
            r"Let $X \sim \mathrm{U}(-1, 3)$ on the asymmetric interval $(-1, 3)$, and define $Y = X^2$. "
            r"What is $\mathbb{P}(0.25 \le Y \le 4.0)$?"
        ),
        answer_exact="1/2",
        compute_fn=_ans_5,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X \sim \mathrm{U}(-1, 3)$ and $Y = X^2$. We seek $\mathbb{P}(0.25 \le Y \le 4.0)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"For $Y = X^2$, $\{0.25 \le X^2 \le 4\} = \{-2 \le X \le -0.5\} \cup \{0.5 \le X \le 2\}$. "
            r"Because the support of $X$ is $[-1, 3]$, the negative branch is clipped at $-1$!"
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Intersecting with $[-1, 3]$ gives $[-1, -0.5] \cup [0.5, 2]$. "
            r"The total length is $(-0.5 - (-1)) + (2 - 0.5) = 0.5 + 1.5 = 2.0$, out of support length $3 - (-1) = 4$. "
            r"Hence $\mathbb{P}(0.25 \le Y \le 4.0) = \frac{2}{4} = \frac{1}{2}$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{1}{2}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v5)}."
        ),
    )

    # 6. trap - non_monotone_nonzero_mean_normal (square, normal)
    def _ans_6() -> float:
        mu, sigma = 1.0, 1.0
        fy4 = scipy_norm.cdf((2.0 - mu) / sigma) - scipy_norm.cdf((-2.0 - mu) / sigma)
        fy1 = scipy_norm.cdf((1.0 - mu) / sigma) - scipy_norm.cdf((-1.0 - mu) / sigma)
        return float(fy4 - fy1)

    v6 = _ans_6()
    pb.add(
        6,
        bucket="trap",
        trap_tag="non_monotone_nonzero_mean_normal",
        mode_tags=["square", "normal"],
        params={
            "transform_mode": "square",
            "base_dist": "normal",
            "mu": 1.0,
            "sigma": 1.0,
            "u": 1.0,
            "v": 4.0,
        },
        question=(
            r"Let $X \sim \mathrm{N}(1.0, 1.0^2)$ be normally distributed with non-zero mean $\mu = 1.0$ and "
            r"standard deviation $\sigma = 1.0$ (variance $1.0$), and define $Y = X^2$. "
            r"What is $\mathbb{P}(1.0 \le Y \le 4.0)$?"
        ),
        answer_exact="(Phi(1) - Phi(-3)) - (Phi(0) - Phi(-2))",
        compute_fn=_ans_6,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X \sim \mathrm{N}(1, 1)$ and $Y = X^2$. We seek $\mathbb{P}(1 \le Y \le 4)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Using $F_Y(y) = F_X(\sqrt{y}) - F_X(-\sqrt{y})$ (since $\mu \neq 0$, $F_X(-\sqrt{y}) \neq 1 - F_X(\sqrt{y})$!), "
            r"$\mathbb{P}(1 \le Y \le 4) = \bigl(\Phi((2-\mu)/\sigma) - \Phi((-2-\mu)/\sigma)\bigr) - \bigl(\Phi((1-\mu)/\sigma) - \Phi((-1-\mu)/\sigma)\bigr)$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"With $\mu = 1, \sigma = 1$: "
            r"$F_Y(4) = \Phi(1) - \Phi(-3)$ and $F_Y(1) = \Phi(0) - \Phi(-2)$. "
            r"Subtracting gives $(\Phi(1) - \Phi(-3)) - (\Phi(0) - \Phi(-2))$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$(\Phi(1) - \Phi(-3)) - (\Phi(0) - \Phi(-2))$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v6)}."
        ),
    )

    # 7. twin of 001 - square, normal
    def _ans_7() -> float:
        sigma = 2.0
        return float(2.0 * (scipy_norm.cdf(3.0 / sigma) - scipy_norm.cdf(1.0 / sigma)))

    v7 = _ans_7()
    pb.add(
        7,
        bucket="twin",
        twin_of="S05-G09-001",
        mode_tags=["square", "normal"],
        params={
            "transform_mode": "square",
            "base_dist": "normal",
            "mu": 0.0,
            "sigma": 2.0,
            "u": 1.0,
            "v": 9.0,
        },
        question=(
            r"A velocity component $X \sim \mathrm{N}(0, 2^2)$ (mean $\mu = 0$, standard deviation $\sigma = 2$, variance $4$) "
            r"determines kinetic energy proportional to $Y = X^2$. What is $\mathbb{P}(1.0 \le Y \le 9.0)$?"
        ),
        answer_exact="2*(Phi(1.5) - Phi(0.5))",
        compute_fn=_ans_7,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X \sim \mathrm{N}(0, 4)$ and $Y = X^2$. We seek $\mathbb{P}(1 \le Y \le 9)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Since $\mu = 0$, $F_Y(y) = \mathbb{P}(-\sqrt{y} \le X \le \sqrt{y}) = 2\Phi(\sqrt{y}/\sigma) - 1$, so "
            r"$\mathbb{P}(u \le Y \le v) = 2\bigl(\Phi(\sqrt{v}/\sigma) - \Phi(\sqrt{u}/\sigma)\bigr)$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"With $u = 1$ ($\sqrt{u} = 1$), $v = 9$ ($\sqrt{v} = 3$), and $\sigma = 2$, "
            r"$\mathbb{P}(1 \le Y \le 9) = 2(\Phi(3/2) - \Phi(1/2)) = 2(\Phi(1.5) - \Phi(0.5))$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$2(\Phi(1.5) - \Phi(0.5))$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v7)}."
        ),
    )

    # 8. twin of 003 - folded_reciprocal, exp
    def _ans_8() -> float:
        alpha, c, u, v = 0.5, 3.0, 1.0, 2.5
        return (math.exp(-alpha * u) - math.exp(-alpha * v)) + (
            math.exp(-alpha * (c ** 2) / v) - math.exp(-alpha * (c ** 2) / u)
        )

    v8 = _ans_8()
    pb.add(
        8,
        bucket="twin",
        twin_of="S05-G09-003",
        mode_tags=["folded_reciprocal", "exp"],
        params={
            "transform_mode": "folded_reciprocal",
            "base_dist": "exp",
            "alpha": 0.5,
            "c": 3.0,
            "u": 1.0,
            "v": 2.5,
        },
        question=(
            r"Let $X$ be exponentially distributed with rate $\alpha = 0.5$ (mean $2$), and define the folded-reciprocal "
            r"variable with threshold $c = 3$: $Y = X$ if $X \le 3$, and $Y = 9/X$ if $X > 3$. "
            r"What is $\mathbb{P}(1.0 \le Y \le 2.5)$?"
        ),
        answer_exact="e^(-0.5) - e^(-1.25) + e^(-1.8) - e^(-4.5)",
        compute_fn=_ans_8,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X \sim \mathrm{Exp}(0.5)$ and $Y = X$ if $X \le 3$ else $9/X$. We seek $\mathbb{P}(1.0 \le Y \le 2.5)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By the Law of Total Probability, for $0 \le u < v \le c$: "
            r"$\mathbb{P}(u \le Y \le v) = (e^{-\alpha u} - e^{-\alpha v}) + (e^{-\alpha c^2/v} - e^{-\alpha c^2/u})$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"With $\alpha = 0.5$, $c^2 = 9$, $u = 1.0$, and $v = 2.5$, "
            r"$\alpha u = 0.5$, $\alpha v = 1.25$, $\alpha c^2/v = 0.5 \times 3.6 = 1.8$, and $\alpha c^2/u = 4.5$. "
            r"Thus $\mathbb{P}(1.0 \le Y \le 2.5) = e^{-0.5} - e^{-1.25} + e^{-1.8} - e^{-4.5}$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$e^{-0.5} - e^{-1.25} + e^{-1.8} - e^{-4.5}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v8)}."
        ),
    )

    return pb.build_list()


if __name__ == "__main__":
    rows = build()
    print(f"Built {len(rows)} valid records for S05-G09.")
