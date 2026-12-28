"""S03-G05: Continuous Uniform Nonlinear & Polynomial Transformation Probabilities."""

from __future__ import annotations

from fractions import Fraction
import math
import sys
from pathlib import Path

ROOT = str(Path(__file__).resolve().parents[3])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from templates.author_lib import ProblemBuilder, fmt_p


def build() -> list[dict]:
    pb = ProblemBuilder("S03-G05")

    # 1. baseline: power, gt
    def _ans_1() -> float:
        # X ~ U(1, 3), Y = 2X^2 > 8 <=> X > 2 => (3 - 2)/(3 - 1) = 1/2
        val = Fraction(3 - 2, 3 - 1)
        assert val == Fraction(1, 2)
        return float(val)

    v1 = _ans_1()
    pb.add(
        1,
        bucket="baseline",
        mode_tags=["power", "gt"],
        params={
            "a": 1,
            "b": 3,
            "func_mode": "power",
            "c": 2,
            "p": 2,
            "coef_a": None,
            "coef_b": None,
            "coef_c": None,
            "ineq": "gt",
            "t": 8,
            "t1": None,
            "t2": None,
        },
        question=(
            r"A square metal plate has side length $X$ uniformly distributed on $(1, 3)$ meters. "
            r"Two such plates are welded together so their combined area is $Y = 2X^2$ square meters. "
            r"What is the exact probability that $Y > 8$?"
        ),
        answer_exact="1/2",
        compute_fn=_ans_1,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X \sim \mathrm{U}(1, 3)$ and $Y = 2X^2$. We seek $\mathbb{P}(Y > 8)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Invert the monotone map $g(x) = 2x^2$ on $(1, 3)$ ($x > 0$) and apply the uniform length formula $\mathbb{P}(X \in S) = \frac{\mathrm{length}(S \cap (a, b))}{b - a}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Since $X > 0$, $2X^2 > 8 \iff X^2 > 4 \iff X > 2$. Intersecting with $(1, 3)$ gives $(2, 3)$, so:"
            "\n"
            r"$$\mathbb{P}(Y > 8) = \frac{3 - 2}{3 - 1} = \frac{1}{2}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{1}{2}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v1)}."
        ),
    )

    # 2. edge_mode: quadratic, between
    def _ans_2() -> float:
        # X ~ U(0, 4), Y = X^2 - 4X + 3, 0 < Y < 3
        # Y > 0 <=> x in (-inf, 1) U (3, inf)
        # Y < 3 <=> x^2 - 4x < 0 <=> x in (0, 4)
        # Intersection with (0, 4) is (0, 1) U (3, 4), total length 2 => 2/4 = 1/2
        val = Fraction(1 + 1, 4)
        assert val == Fraction(1, 2)
        return float(val)

    v2 = _ans_2()
    pb.add(
        2,
        bucket="edge_mode",
        mode_tags=["quadratic", "between"],
        params={
            "a": 0,
            "b": 4,
            "func_mode": "quadratic",
            "c": None,
            "p": None,
            "coef_a": 1,
            "coef_b": -4,
            "coef_c": 3,
            "ineq": "between",
            "t": None,
            "t1": 0,
            "t2": 3,
        },
        question=(
            r"Let $X \sim \mathrm{U}(0, 4)$ be a continuous uniform random variable, and define $Y = X^2 - 4X + 3$. "
            r"What is the exact probability that $0 < Y < 3$?"
        ),
        answer_exact="1/2",
        compute_fn=_ans_2,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X \sim \mathrm{U}(0, 4)$ and $Y = X^2 - 4X + 3$. We seek $\mathbb{P}(0 < Y < 3)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Find the preimage $S = \{x \in (0, 4) : 0 < x^2 - 4x + 3 < 3\}$ by solving both quadratic inequalities and taking their intersection, then divide total length by $b - a = 4$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"First, $x^2 - 4x + 3 > 0 \iff (x - 1)(x - 3) > 0 \iff x \in (-\infty, 1) \cup (3, \infty)$. "
            r"Second, $x^2 - 4x + 3 < 3 \iff x(x - 4) < 0 \iff x \in (0, 4)$. "
            r"Intersecting both with $(0, 4)$ gives $S = (0, 1) \cup (3, 4)$, which has total length $1 + 1 = 2$. Hence:"
            "\n"
            r"$$\mathbb{P}(0 < Y < 3) = \frac{2}{4} = \frac{1}{2}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{1}{2}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v2)}."
        ),
    )

    # 3. trap: power, lt (non_monotone_two_branches)
    def _ans_3() -> float:
        # X ~ U(-2, 3), Y = X^2 < 1 <=> -1 < X < 1 => length 2 / 5
        val = Fraction(1 - (-1), 3 - (-2))
        assert val == Fraction(2, 5)
        return float(val)

    v3 = _ans_3()
    pb.add(
        3,
        bucket="trap",
        trap_tag="non_monotone_two_branches",
        mode_tags=["power", "lt"],
        params={
            "a": -2,
            "b": 3,
            "func_mode": "power",
            "c": 1,
            "p": 2,
            "coef_a": None,
            "coef_b": None,
            "coef_c": None,
            "ineq": "lt",
            "t": 1,
            "t1": None,
            "t2": None,
        },
        question=(
            r"A calibration voltage offset $X$ is uniformly distributed on $(-2, 3)$ volts. "
            r"The power dissipation is proportional to $Y = X^2$. "
            r"What is the exact probability that $Y < 1$?"
        ),
        answer_exact="2/5",
        compute_fn=_ans_3,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X \sim \mathrm{U}(-2, 3)$ and $Y = X^2$. We seek $\mathbb{P}(Y < 1)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Because $g(x) = x^2$ is non-monotone on $(-2, 3)$, $X^2 < 1 \iff -1 < X < 1$ (both negative and positive branches)."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Intersecting $(-1, 1)$ with $(-2, 3)$ gives $(-1, 1)$, of length $1 - (-1) = 2$. Dividing by $b - a = 3 - (-2) = 5$:"
            "\n"
            r"$$\mathbb{P}(X^2 < 1) = \frac{2}{5}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{2}{5}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v3)}."
        ),
    )

    # 4. trap: quadratic, gt (quadratic_two_tail_union)
    def _ans_4() -> float:
        # X ~ U(-2, 4), Y = X^2 - 2X - 3 > 0 <=> (X - 3)(X + 1) > 0
        # Preimage in (-2, 4) is (-2, -1) U (3, 4), length = 1 + 1 = 2, div by 6 => 1/3
        val = Fraction(2, 6)
        assert val == Fraction(1, 3)
        return float(val)

    v4 = _ans_4()
    pb.add(
        4,
        bucket="trap",
        trap_tag="quadratic_two_tail_union",
        mode_tags=["quadratic", "gt"],
        params={
            "a": -2,
            "b": 4,
            "func_mode": "quadratic",
            "c": None,
            "p": None,
            "coef_a": 1,
            "coef_b": -2,
            "coef_c": -3,
            "ineq": "gt",
            "t": 0,
            "t1": None,
            "t2": None,
        },
        question=(
            r"Let $X \sim \mathrm{U}(-2, 4)$ be a continuous uniform random variable, and define $Y = X^2 - 2X - 3$. "
            r"What is the exact probability that $Y > 0$?"
        ),
        answer_exact="1/3",
        compute_fn=_ans_4,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X \sim \mathrm{U}(-2, 4)$ and $Y = X^2 - 2X - 3$. We seek $\mathbb{P}(Y > 0)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Factor $x^2 - 2x - 3 = (x + 1)(x - 3) > 0$, find the two-tail preimage union inside $(-2, 4)$, and divide its total length by $b - a = 6$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"The inequality $(x + 1)(x - 3) > 0$ holds on $(-\infty, -1) \cup (3, \infty)$. "
            r"Intersecting with $(-2, 4)$ yields $(-2, -1) \cup (3, 4)$, which has total length $1 + 1 = 2$. Therefore:"
            "\n"
            r"$$\mathbb{P}(Y > 0) = \frac{2}{6} = \frac{1}{3}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{1}{3}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v4)}."
        ),
    )

    # 5. twin of S03-G05-003: power, lt
    def _ans_5() -> float:
        # X ~ U(-3, 5), Y = X^2 < 4 <=> -2 < X < 2 => length 4 / 8 = 1/2
        val = Fraction(2 - (-2), 5 - (-3))
        assert val == Fraction(1, 2)
        return float(val)

    v5 = _ans_5()
    pb.add(
        5,
        bucket="twin",
        twin_of="S03-G05-003",
        mode_tags=["power", "lt"],
        params={
            "a": -3,
            "b": 5,
            "func_mode": "power",
            "c": 1,
            "p": 2,
            "coef_a": None,
            "coef_b": None,
            "coef_c": None,
            "ineq": "lt",
            "t": 4,
            "t1": None,
            "t2": None,
        },
        question=(
            r"A wind-tunnel sensor measures a lateral velocity error $X$ uniformly distributed on $(-3, 5)$ m/s. "
            r"The squared error is $Y = X^2$. What is the exact probability that $Y < 4$?"
        ),
        answer_exact="1/2",
        compute_fn=_ans_5,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X \sim \mathrm{U}(-3, 5)$ and $Y = X^2$. We seek $\mathbb{P}(Y < 4)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Since $X^2 < 4 \iff -2 < X < 2$, we intersect $(-2, 2)$ with $(-3, 5)$ and divide by $b - a = 8$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"The preimage is $(-2, 2) \subset (-3, 5)$ with length $2 - (-2) = 4$. Thus:"
            "\n"
            r"$$\mathbb{P}(X^2 < 4) = \frac{4}{8} = \frac{1}{2}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{1}{2}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v5)}."
        ),
    )

    return pb.build_list()


if __name__ == "__main__":
    rows = build()
    print(f"Built {len(rows)} valid records for S03-G05.")
