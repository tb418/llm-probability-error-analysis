"""S06-G06: Order Statistics (max(X,Y) and min(X,Y)) of Independent Random Variables."""

from __future__ import annotations

import math
from fractions import Fraction
import sys
from pathlib import Path

from scipy.stats import norm

ROOT = str(Path(__file__).resolve().parents[3])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from templates.author_lib import ProblemBuilder, fmt_p


def build() -> list[dict]:
    pb = ProblemBuilder("S06-G06")

    # 1. baseline: U(0,10), U(0,10), max, le (t=7)
    def _ans_1() -> float:
        return (7.0 / 10.0) ** 2

    v1 = _ans_1()
    pb.add(
        1,
        bucket="baseline",
        mode_tags=["U", "U", "max", "le"],
        params={
            "dist_x": "U",
            "params_x": [0.0, 10.0],
            "dist_y": "U",
            "params_y": [0.0, 10.0],
            "stat_type": "max",
            "op_e": "le",
            "t": 7.0,
        },
        question=(
            r"Two independent random numbers $X \sim \mathrm{U}(0, 10)$ and $Y \sim \mathrm{U}(0, 10)$ are generated. "
            r"Let $U = \max(X, Y)$. Find the exact probability $\mathbb{P}(U \le 7)$."
        ),
        answer_exact="49/100",
        compute_fn=_ans_1,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X, Y \stackrel{\text{i.i.d.}}{\sim} \mathrm{U}(0, 10)$ and $U = \max(X, Y)$. We seek $\mathbb{P}(U \le 7)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By independence, $\{U \le t\} = \{X \le t\} \cap \{Y \le t\}$, so $F_U(t) = F_X(t) F_Y(t)$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"For $t = 7 \in [0, 10]$, $F_X(7) = F_Y(7) = \frac{7}{10}$, so:"
            "\n"
            r"$$\mathbb{P}(U \le 7) = \left(\frac{7}{10}\right)^2 = \frac{49}{100}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{49}{100}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v1)}."
        ),
    )

    # 2. baseline: Exp(0.5), Exp(0.25), min, gt (t=2)
    def _ans_2() -> float:
        return math.exp(-(0.5 + 0.25) * 2.0)

    v2 = _ans_2()
    pb.add(
        2,
        bucket="baseline",
        mode_tags=["Exp", "Exp", "min", "gt"],
        params={
            "dist_x": "Exp",
            "params_x": [0.5],
            "dist_y": "Exp",
            "params_y": [0.25],
            "stat_type": "min",
            "op_e": "gt",
            "t": 2.0,
        },
        question=(
            r"A series system has two independent components whose lifetimes (in years) are exponentially "
            r"distributed: $X \sim \mathrm{Exp}(0.5)$ (rate $0.5\text{ yr}^{-1}$, mean $2$ years) and "
            r"$Y \sim \mathrm{Exp}(0.25)$ (rate $0.25\text{ yr}^{-1}$, mean $4$ years). "
            r"The system fails at time $V = \min(X, Y)$. Find the exact probability $\mathbb{P}(V > 2)$."
        ),
        answer_exact="exp(-1.5)",
        compute_fn=_ans_2,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X \sim \mathrm{Exp}(0.5)$ and $Y \sim \mathrm{Exp}(0.25)$ be independent, and $V = \min(X, Y)$. "
            r"We seek $\mathbb{P}(V > 2)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By independence, $\{V > t\} = \{X > t\} \cap \{Y > t\}$, so $\mathbb{P}(V > t) = \mathbb{P}(X > t)\mathbb{P}(Y > t) = e^{-(\alpha_1 + \alpha_2)t}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Substituting $\alpha_1 = 0.5$, $\alpha_2 = 0.25$, and $t = 2$:"
            "\n"
            r"$$\mathbb{P}(V > 2) = e^{-0.5(2)} e^{-0.25(2)} = e^{-1.5}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$e^{-1.5}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating $e^{{-1.5}}$ gives {fmt_p(v2)}."
        ),
    )

    # 3. edge_mode: N(10, 4), N(12, 9), max, gt (t=13)
    def _ans_3() -> float:
        fx = float(norm.cdf((13.0 - 10.0) / 2.0))
        fy = float(norm.cdf((13.0 - 12.0) / 3.0))
        return 1.0 - fx * fy

    v3 = _ans_3()
    pb.add(
        3,
        bucket="edge_mode",
        mode_tags=["N", "N", "max", "gt"],
        params={
            "dist_x": "N",
            "params_x": [10.0, 4.0],
            "dist_y": "N",
            "params_y": [12.0, 9.0],
            "stat_type": "max",
            "op_e": "gt",
            "t": 13.0,
        },
        question=(
            r"Two independent measurements are normally distributed: $X \sim \mathrm{N}(10, 4)$ (mean $10$, variance $4$) "
            r"and $Y \sim \mathrm{N}(12, 9)$ (mean $12$, variance $9$). Let $U = \max(X, Y)$. "
            r"Find the exact probability $\mathbb{P}(U > 13)$."
        ),
        answer_exact="1 - Phi(1.5)*Phi(1/3)",
        compute_fn=_ans_3,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X \sim \mathrm{N}(10, 2^2)$ and $Y \sim \mathrm{N}(12, 3^2)$ be independent, with $U = \max(X, Y)$. "
            r"We seek $\mathbb{P}(U > 13)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Using the complement of the maximum CDF, $\mathbb{P}(U > t) = 1 - F_X(t)F_Y(t)$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"At $t = 13$, $F_X(13) = \Phi\!\left(\frac{13 - 10}{2}\right) = \Phi(1.5)$ and "
            r"$F_Y(13) = \Phi\!\left(\frac{13 - 12}{3}\right) = \Phi\!\left(\frac{1}{3}\right)$. Thus:"
            "\n"
            r"$$\mathbb{P}(U > 13) = 1 - \Phi(1.5)\Phi\!\left(\frac{1}{3}\right).$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$1 - \Phi(1.5)\Phi(1/3)$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the expression gives {fmt_p(v3)}."
        ),
    )

    # 4. edge_mode: DU(1, 6), DU(1, 6), min, le (t=2)
    def _ans_4() -> float:
        # 1 - (4/6)^2 = 1 - 4/9 = 5/9
        return float(Fraction(5, 9))

    v4 = _ans_4()
    pb.add(
        4,
        bucket="edge_mode",
        mode_tags=["DU", "DU", "min", "le"],
        params={
            "dist_x": "DU",
            "params_x": [1, 6],
            "dist_y": "DU",
            "params_y": [1, 6],
            "stat_type": "min",
            "op_e": "le",
            "t": 2.0,
        },
        question=(
            r"Two fair six-sided dice are rolled independently, giving $X, Y \stackrel{\text{i.i.d.}}{\sim} \mathrm{DU}(1, 6)$ "
            r"on $\{1, 2, 3, 4, 5, 6\}$. Let $V = \min(X, Y)$. Find $\mathbb{P}(V \le 2)$."
        ),
        answer_exact="5/9",
        compute_fn=_ans_4,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X, Y \stackrel{\text{i.i.d.}}{\sim} \mathrm{DU}(1, 6)$ and $V = \min(X, Y)$. We seek $\mathbb{P}(V \le 2)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By independence, $\mathbb{P}(V \le t) = 1 - \mathbb{P}(X > t)\mathbb{P}(Y > t)$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"For $t = 2$, $\mathbb{P}(X > 2) = \mathbb{P}(Y > 2) = \frac{4}{6} = \frac{2}{3}$, so:"
            "\n"
            r"$$\mathbb{P}(V \le 2) = 1 - \left(\frac{2}{3}\right)^2 = 1 - \frac{4}{9} = \frac{5}{9}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{5}{9}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v4)}."
        ),
    )

    # 5. edge_mode: G(0.3), G(0.4), min, gt (t=2)
    def _ans_5() -> float:
        # X ~ G(0.3) failures before 1st success: P(X > 2) = (1-0.3)^3 = 0.7^3 = 0.343
        # Y ~ G(0.4): P(Y > 2) = 0.6^3 = 0.216
        return (0.7**3) * (0.6**3)

    v5 = _ans_5()
    pb.add(
        5,
        bucket="edge_mode",
        mode_tags=["G", "G", "min", "gt"],
        params={
            "dist_x": "G",
            "params_x": [0.3],
            "dist_y": "G",
            "params_y": [0.4],
            "stat_type": "min",
            "op_e": "gt",
            "t": 2.0,
        },
        question=(
            r"Let $X \sim \mathrm{G}(0.3)$ and $Y \sim \mathrm{G}(0.4)$ be independent geometric random variables, "
            r"each counting the number of failures before the first success (support $\{0, 1, 2, \dots\}$, "
            r"$p_X(k) = 0.7^k(0.3)$ and $p_Y(k) = 0.6^k(0.4)$). Let $V = \min(X, Y)$. "
            r"Find the exact probability $\mathbb{P}(V > 2)$."
        ),
        answer_exact="(0.7)^3 * (0.6)^3 = 9261/125000",
        compute_fn=_ans_5,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X \sim \mathrm{G}(0.3)$ and $Y \sim \mathrm{G}(0.4)$ on $\{0, 1, 2, \dots\}$ be independent, "
            r"and $V = \min(X, Y)$. We seek $\mathbb{P}(V > 2)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"For $X \sim \mathrm{G}(p)$ counting failures before the first success, $\mathbb{P}(X > k) = (1 - p)^{k+1}$ "
            r"for $k \in \mathbb{Z}_{\ge 0}$. By independence, $\mathbb{P}(V > 2) = \mathbb{P}(X > 2)\mathbb{P}(Y > 2)$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Here $\mathbb{P}(X > 2) = 0.7^3 = 0.343$ and $\mathbb{P}(Y > 2) = 0.6^3 = 0.216$, so:"
            "\n"
            r"$$\mathbb{P}(V > 2) = 0.7^3 \cdot 0.6^3 = 0.42^3 = 0.074088 = \frac{9261}{125000}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{9261}{125000}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v5)}."
        ),
    )

    # 6. edge_mode: U(0,4) and Exp(0.5), joint_range [1, 3]
    def _ans_6() -> float:
        px = (3.0 - 1.0) / 4.0  # 0.5
        py = math.exp(-0.5 * 1.0) - math.exp(-0.5 * 3.0)
        return px * py

    v6 = _ans_6()
    pb.add(
        6,
        bucket="edge_mode",
        mode_tags=["U", "Exp", "joint_range"],
        params={
            "dist_x": "U",
            "params_x": [0.0, 4.0],
            "dist_y": "Exp",
            "params_y": [0.5],
            "stat_type": "joint_range",
            "a0": 1.0,
            "b0": 3.0,
        },
        question=(
            r"Let $X \sim \mathrm{U}(0, 4)$ and $Y \sim \mathrm{Exp}(0.5)$ (rate $0.5$, mean $2$) be independent. "
            r"Define $V = \min(X, Y)$ and $U = \max(X, Y)$. Find the exact probability $\mathbb{P}(V \ge 1,\, U \le 3)$."
        ),
        answer_exact="0.5 * (exp(-0.5) - exp(-1.5))",
        compute_fn=_ans_6,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X \sim \mathrm{U}(0, 4)$ and $Y \sim \mathrm{Exp}(0.5)$ be independent, with $V = \min(X, Y)$ and $U = \max(X, Y)$. "
            r"We seek $\mathbb{P}(V \ge 1,\, U \le 3)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"The event $\{V \ge a_0,\, U \le b_0\}$ is equivalent to $\{a_0 \le X \le b_0\} \cap \{a_0 \le Y \le b_0\}$. "
            r"By independence, $\mathbb{P}(V \ge a_0,\, U \le b_0) = \mathbb{P}(a_0 \le X \le b_0)\mathbb{P}(a_0 \le Y \le b_0)$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"For $X \sim \mathrm{U}(0, 4)$, $\mathbb{P}(1 \le X \le 3) = \frac{3 - 1}{4} = \frac{1}{2}$. "
            r"For $Y \sim \mathrm{Exp}(0.5)$, $\mathbb{P}(1 \le Y \le 3) = e^{-0.5} - e^{-1.5}$. Multiplying gives:"
            "\n"
            r"$$\mathbb{P}(V \ge 1,\, U \le 3) = \frac{1}{2}\left(e^{-0.5} - e^{-1.5}\right).$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{1}{2}\left(e^{-0.5} - e^{-1.5}\right)$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the expression gives {fmt_p(v6)}."
        ),
    )

    # 7. edge_mode: DU(1, 8) and G(0.25), joint_range [2, 5]
    def _ans_7() -> float:
        px = 4.0 / 8.0  # {2,3,4,5} out of {1..8} = 0.5
        # Y ~ G(0.25): P(2 <= Y <= 5) = P(Y >= 2) - P(Y >= 6) = 0.75^2 - 0.75^6
        py = (0.75**2) - (0.75**6)
        return px * py

    v7 = _ans_7()
    pb.add(
        7,
        bucket="edge_mode",
        mode_tags=["DU", "G", "joint_range"],
        params={
            "dist_x": "DU",
            "params_x": [1, 8],
            "dist_y": "G",
            "params_y": [0.25],
            "stat_type": "joint_range",
            "a0": 2.0,
            "b0": 5.0,
        },
        question=(
            r"Let $X \sim \mathrm{DU}(1, 8)$ (uniform on $\{1, 2, \dots, 8\}$) and $Y \sim \mathrm{G}(0.25)$ "
            r"(number of failures before the first success, support $\{0, 1, 2, \dots\}$) be independent. "
            r"Let $V = \min(X, Y)$ and $U = \max(X, Y)$. Find $\mathbb{P}(V \ge 2,\, U \le 5)$."
        ),
        answer_exact="0.5 * (0.75^2 - 0.75^6)",
        compute_fn=_ans_7,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X \sim \mathrm{DU}(1, 8)$ and $Y \sim \mathrm{G}(0.25)$ be independent. We seek $\mathbb{P}(V \ge 2,\, U \le 5) = \mathbb{P}(2 \le X \le 5)\mathbb{P}(2 \le Y \le 5)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"For integer bounds $a_0 \le b_0$, $\mathbb{P}(a_0 \le Y \le b_0) = \mathbb{P}(Y \ge a_0) - \mathbb{P}(Y \ge b_0 + 1) = (1-p)^{a_0} - (1-p)^{b_0+1}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"For $X \sim \mathrm{DU}(1, 8)$, $\{2, 3, 4, 5\}$ has $4$ of $8$ outcomes, so $\mathbb{P}(2 \le X \le 5) = \frac{1}{2}$. "
            r"For $Y \sim \mathrm{G}(0.25)$, $\mathbb{P}(2 \le Y \le 5) = (0.75)^2 - (0.75)^6 = \frac{9}{16} - \frac{729}{4096} = \frac{1575}{4096}$. "
            r"Multiplying gives $\frac{1575}{8192}$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{1575}{8192}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v7)}."
        ),
    )

    # 8. trap: Exp(0.4), Exp(0.6), min, le (t=1.5)
    def _ans_8() -> float:
        return 1.0 - math.exp(-(0.4 + 0.6) * 1.5)

    v8 = _ans_8()
    pb.add(
        8,
        bucket="trap",
        trap_tag="min_cdf_confused_with_product",
        mode_tags=["Exp", "Exp", "min", "le"],
        params={
            "dist_x": "Exp",
            "params_x": [0.4],
            "dist_y": "Exp",
            "params_y": [0.6],
            "stat_type": "min",
            "op_e": "le",
            "t": 1.5,
        },
        question=(
            r"Two independent servers have exponentially distributed times to failure: $X \sim \mathrm{Exp}(0.4)$ "
            r"(rate $0.4\text{ hr}^{-1}$) and $Y \sim \mathrm{Exp}(0.6)$ (rate $0.6\text{ hr}^{-1}$). "
            r"Let $V = \min(X, Y)$ be the time of the first failure. Find $\mathbb{P}(V \le 1.5)$."
        ),
        answer_exact="1 - exp(-1.5)",
        compute_fn=_ans_8,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X \sim \mathrm{Exp}(0.4)$ and $Y \sim \mathrm{Exp}(0.6)$ be independent, and $V = \min(X, Y)$. "
            r"We seek $\mathbb{P}(V \le 1.5)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"The CDF of the minimum is $F_V(t) = 1 - (1 - F_X(t))(1 - F_Y(t))$ (NOT $F_X(t)F_Y(t)$, which is the CDF of $\max(X, Y)$)."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Since $\mathbb{P}(X > 1.5) = e^{-0.4(1.5)} = e^{-0.6}$ and $\mathbb{P}(Y > 1.5) = e^{-0.6(1.5)} = e^{-0.9}$:"
            "\n"
            r"$$\mathbb{P}(V \le 1.5) = 1 - e^{-0.6}e^{-0.9} = 1 - e^{-1.5}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$1 - e^{-1.5}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating $1 - e^{{-1.5}}$ gives {fmt_p(v8)}."
        ),
    )

    # 9. trap: G(0.4), G(0.5), joint_range [1, 3]
    def _ans_9() -> float:
        px = 0.6**1 - 0.6**4  # P(1 <= X <= 3)
        py = 0.5**1 - 0.5**4  # P(1 <= Y <= 3)
        return px * py

    v9 = _ans_9()
    pb.add(
        9,
        bucket="trap",
        trap_tag="discrete_inclusive_lower_bound",
        mode_tags=["G", "G", "joint_range"],
        params={
            "dist_x": "G",
            "params_x": [0.4],
            "dist_y": "G",
            "params_y": [0.5],
            "stat_type": "joint_range",
            "a0": 1.0,
            "b0": 3.0,
        },
        question=(
            r"Let $X \sim \mathrm{G}(0.4)$ and $Y \sim \mathrm{G}(0.5)$ be independent geometric random variables "
            r"counting the number of failures before the first success (support $\{0, 1, 2, \dots\}$). "
            r"Let $V = \min(X, Y)$ and $U = \max(X, Y)$. Find $\mathbb{P}(V \ge 1,\, U \le 3)$."
        ),
        answer_exact="(0.6 - 0.6^4) * (0.5 - 0.5^4) = 0.2058",
        compute_fn=_ans_9,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X \sim \mathrm{G}(0.4)$ and $Y \sim \mathrm{G}(0.5)$ on $\{0, 1, 2, \dots\}$ be independent. "
            r"We seek $\mathbb{P}(V \ge 1,\, U \le 3) = \mathbb{P}(1 \le X \le 3)\mathbb{P}(1 \le Y \le 3)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Because $X$ and $Y$ are discrete and the lower bound $a_0 = 1$ is inclusive, "
            r"$\mathbb{P}(1 \le X \le 3) = F_X(3) - F_X(0) = \mathbb{P}(X \ge 1) - \mathbb{P}(X \ge 4)$ (NOT $F_X(3) - F_X(1)$)."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"For $X \sim \mathrm{G}(0.4)$: $\mathbb{P}(1 \le X \le 3) = 0.6^1 - 0.6^4 = 0.6 - 0.1296 = 0.4704$. "
            r"For $Y \sim \mathrm{G}(0.5)$: $\mathbb{P}(1 \le Y \le 3) = 0.5^1 - 0.5^4 = 0.5 - 0.0625 = 0.4375$. "
            r"Multiplying gives $0.4704 \times 0.4375 = 0.2058 = \frac{1029}{5000}$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{1029}{5000}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v9)}."
        ),
    )

    # 10. trap: N(0, 1) and U(-2, 2), joint_range [-1, 1]
    def _ans_10() -> float:
        px = float(norm.cdf(1.0) - norm.cdf(-1.0))
        py = (1.0 - (-1.0)) / 4.0  # 0.5
        return px * py

    v10 = _ans_10()
    pb.add(
        10,
        bucket="trap",
        trap_tag="joint_range_product_vs_difference",
        mode_tags=["N", "U", "joint_range"],
        params={
            "dist_x": "N",
            "params_x": [0.0, 1.0],
            "dist_y": "U",
            "params_y": [-2.0, 2.0],
            "stat_type": "joint_range",
            "a0": -1.0,
            "b0": 1.0,
        },
        question=(
            r"Let $X \sim \mathrm{N}(0, 1)$ (mean $0$, variance $1$) and $Y \sim \mathrm{U}(-2, 2)$ be independent. "
            r"Define $V = \min(X, Y)$ and $U = \max(X, Y)$. Find the exact probability $\mathbb{P}(V \ge -1,\, U \le 1)$."
        ),
        answer_exact="0.5 * (Phi(1) - Phi(-1)) = Phi(1) - 0.5",
        compute_fn=_ans_10,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X \sim \mathrm{N}(0, 1)$ and $Y \sim \mathrm{U}(-2, 2)$ be independent, with $V = \min(X, Y)$ and $U = \max(X, Y)$. "
            r"We seek $\mathbb{P}(V \ge -1,\, U \le 1)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Notice $\{V \ge -1,\, U \le 1\} = \{-1 \le X \le 1\} \cap \{-1 \le Y \le 1\}$ (one cannot subtract $F_U(1) - F_V(-1)$ "
            r"because $U$ and $V$ are dependent). By independence of $X$ and $Y$, the probability factors as "
            r"$\mathbb{P}(-1 \le X \le 1)\mathbb{P}(-1 \le Y \le 1)$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Here $\mathbb{P}(-1 \le X \le 1) = \Phi(1) - \Phi(-1) = 2\Phi(1) - 1$, and "
            r"$\mathbb{P}(-1 \le Y \le 1) = \frac{1 - (-1)}{4} = \frac{1}{2}$. Multiplying gives:"
            "\n"
            r"$$\mathbb{P}(V \ge -1,\, U \le 1) = \frac{1}{2}\big(2\Phi(1) - 1\big) = \Phi(1) - \frac{1}{2}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\Phi(1) - \frac{1}{2}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating $\\Phi(1) - 0.5$ gives {fmt_p(v10)}."
        ),
    )

    # 11. twin of 001: U(0, 20), U(0, 20), max, le (t=12)
    def _ans_11() -> float:
        return (12.0 / 20.0) ** 2

    v11 = _ans_11()
    pb.add(
        11,
        bucket="twin",
        twin_of="S06-G06-001",
        mode_tags=["U", "U", "max", "le"],
        params={
            "dist_x": "U",
            "params_x": [0.0, 20.0],
            "dist_y": "U",
            "params_y": [0.0, 20.0],
            "stat_type": "max",
            "op_e": "le",
            "t": 12.0,
        },
        question=(
            r"Two bids $X \sim \mathrm{U}(0, 20)$ and $Y \sim \mathrm{U}(0, 20)$ (in thousands of dollars) are "
            r"submitted independently. Let $U = \max(X, Y)$ be the winning bid. Find $\mathbb{P}(U \le 12)$."
        ),
        answer_exact="9/25",
        compute_fn=_ans_11,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X, Y \stackrel{\text{i.i.d.}}{\sim} \mathrm{U}(0, 20)$ and $U = \max(X, Y)$. We seek $\mathbb{P}(U \le 12)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By independence, $F_U(t) = F_X(t)F_Y(t)$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"At $t = 12$, $F_X(12) = F_Y(12) = \frac{12}{20} = \frac{3}{5}$, so $\mathbb{P}(U \le 12) = \left(\frac{3}{5}\right)^2 = \frac{9}{25}$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{9}{25}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v11)}."
        ),
    )

    # 12. twin of 008: Exp(0.2), Exp(0.3), min, le (t=2.0)
    def _ans_12() -> float:
        return 1.0 - math.exp(-(0.2 + 0.3) * 2.0)

    v12 = _ans_12()
    pb.add(
        12,
        bucket="twin",
        twin_of="S06-G06-008",
        mode_tags=["Exp", "Exp", "min", "le"],
        params={
            "dist_x": "Exp",
            "params_x": [0.2],
            "dist_y": "Exp",
            "params_y": [0.3],
            "stat_type": "min",
            "op_e": "le",
            "t": 2.0,
        },
        question=(
            r"Two independent lightbulbs have lifetimes $X \sim \mathrm{Exp}(0.2)$ (rate $0.2\text{ yr}^{-1}$) and "
            r"$Y \sim \mathrm{Exp}(0.3)$ (rate $0.3\text{ yr}^{-1}$). Let $V = \min(X, Y)$ be the time until the "
            r"first bulb burns out. Find $\mathbb{P}(V \le 2)$."
        ),
        answer_exact="1 - exp(-1)",
        compute_fn=_ans_12,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X \sim \mathrm{Exp}(0.2)$ and $Y \sim \mathrm{Exp}(0.3)$ be independent, and $V = \min(X, Y)$. "
            r"We seek $\mathbb{P}(V \le 2)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By independence, $F_V(t) = 1 - \mathbb{P}(X > t)\mathbb{P}(Y > t) = 1 - e^{-(\alpha_1 + \alpha_2)t}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Substituting $\alpha_1 = 0.2$, $\alpha_2 = 0.3$, and $t = 2$ gives $\mathbb{P}(V \le 2) = 1 - e^{-(0.2+0.3)2} = 1 - e^{-1}$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$1 - e^{-1}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating $1 - e^{{-1}}$ gives {fmt_p(v12)}."
        ),
    )

    return pb.build_list()


if __name__ == "__main__":
    rows = build()
    print(f"Built {len(rows)} valid records for S06-G06.")
