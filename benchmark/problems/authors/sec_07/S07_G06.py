"""S07-G06: Laplace-Transform Exponential Mixtures & CDF Inversion."""

from __future__ import annotations

import math
import sys
from pathlib import Path

ROOT = str(Path(__file__).resolve().parents[3])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from templates.author_lib import ProblemBuilder, fmt_p


def _mix_prob(w: list[float], alpha: list[float], a: float, b: float | None) -> float:
    total = 0.0
    for wi, ai in zip(w, alpha):
        hi = 0.0 if b is None else math.exp(-ai * b)
        total += wi * (math.exp(-ai * a) - hi)
    return float(total)


def build() -> list[dict]:
    pb = ProblemBuilder("S07-G06")

    # ------------------------------------------------------------------
    # 1. Baseline: m=2 mixture, finite interval [0.5, 2.0]
    # ------------------------------------------------------------------
    def _ans_1() -> float:
        return _mix_prob([0.4, 0.6], [1.0, 2.0], 0.5, 2.0)

    v1 = _ans_1()
    pb.add(
        1,
        bucket="baseline",
        mode_tags=["laplace_mixture"],
        params={
            "m": 2,
            "w": [0.4, 0.6],
            "alpha": [1.0, 2.0],
            "a": 0.5,
            "b": 2.0,
        },
        question=(
            r"A component lifetime $X \ge 0$ is a mixture of two exponential distributions with PDF "
            r"$f_X(x) = 0.4(1)e^{-x} + 0.6(2)e^{-2x} = 0.4e^{-x} + 1.2e^{-2x}$ for $x \ge 0$ ($0$ otherwise). "
            r"Using its Laplace transform $L_X(t) = \mathbb{E}[e^{-tX}]$ and CDF inversion, find $\mathbb{P}(0.5 \le X \le 2)$."
        ),
        answer_exact="0.4(e^{-0.5} - e^{-2}) + 0.6(e^{-1} - e^{-4})",
        compute_fn=_ans_1,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X \ge 0$ have PDF $f_X(x) = 0.4(1)e^{-x} + 0.6(2)e^{-2x}$ ($w = (0.4, 0.6)$, $\alpha = (1, 2)$). "
            r"We seek $\mathbb{P}(0.5 \le X \le 2)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By linearity, $L_X(t) = \sum_{i=1}^m \frac{w_i \alpha_i}{t + \alpha_i}$. Inverting term-by-term via "
            r"$L_{\mathrm{Exp}(\alpha_i)}(t) = \frac{\alpha_i}{t + \alpha_i} \leftrightarrow F_{\mathrm{Exp}(\alpha_i)}(x) = 1 - e^{-\alpha_i x}$ "
            r"gives $F_X(x) = 1 - \sum_{i=1}^m w_i e^{-\alpha_i x}$ ($x \ge 0$), so $\mathbb{P}(a \le X \le b) = \sum_{i=1}^m w_i (e^{-\alpha_i a} - e^{-\alpha_i b})$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Here $L_X(t) = \frac{0.4}{t + 1} + \frac{1.2}{t + 2}$ and $F_X(x) = 1 - 0.4e^{-x} - 0.6e^{-2x}$. Thus:"
            "\n"
            r"$$\mathbb{P}(0.5 \le X \le 2) = 0.4\left(e^{-0.5} - e^{-2}\right) + 0.6\left(e^{-1} - e^{-4}\right) \approx 0.188478 + 0.209738 = 0.398216.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$0.4(e^{-0.5} - e^{-2}) + 0.6(e^{-1} - e^{-4})$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v1)}."
        ),
    )

    # ------------------------------------------------------------------
    # 2. edge_mode: m=3 mixture, survival tail b=None
    # ------------------------------------------------------------------
    def _ans_2() -> float:
        return _mix_prob([0.2, 0.5, 0.3], [0.5, 1.5, 3.0], 1.0, None)

    v2 = _ans_2()
    pb.add(
        2,
        bucket="edge_mode",
        mode_tags=["laplace_mixture"],
        params={
            "m": 3,
            "w": [0.2, 0.5, 0.3],
            "alpha": [0.5, 1.5, 3.0],
            "a": 1.0,
            "b": None,
        },
        question=(
            r"Customer service times $X \ge 0$ follow a three-component exponential mixture with weights "
            r"$w = (0.2, 0.5, 0.3)$ and exponential rates $\alpha = (0.5, 1.5, 3.0)$ "
            r"(i.e., $f_X(x) = 0.1e^{-0.5x} + 0.75e^{-1.5x} + 0.9e^{-3x}$ for $x \ge 0$). "
            r"Find the exact survival probability $\mathbb{P}(X \ge 1)$."
        ),
        answer_exact="0.2 e^{-0.5} + 0.5 e^{-1.5} + 0.3 e^{-3}",
        compute_fn=_ans_2,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X \ge 0$ have $m = 3$ exponential components with weights $w = (0.2, 0.5, 0.3)$ and rates $\alpha = (0.5, 1.5, 3.0)$. "
            r"We seek $\mathbb{P}(X \ge 1)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"From $L_X(t) = \sum_{i=1}^3 \frac{w_i \alpha_i}{t + \alpha_i}$, Laplace inversion gives $F_X(x) = 1 - \sum_{i=1}^3 w_i e^{-\alpha_i x}$, "
            r"so $\mathbb{P}(X \ge a) = 1 - F_X(a) = \sum_{i=1}^3 w_i e^{-\alpha_i a}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Evaluating at $a = 1$:"
            "\n"
            r"$$\mathbb{P}(X \ge 1) = 0.2e^{-0.5} + 0.5e^{-1.5} + 0.3e^{-3} \approx 0.121306 + 0.111565 + 0.014936 = 0.247807.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$0.2e^{-0.5} + 0.5e^{-1.5} + 0.3e^{-3}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v2)}."
        ),
    )

    # ------------------------------------------------------------------
    # 3. trap: unnormalized PDF coefficients c_i = w_i * alpha_i
    # ------------------------------------------------------------------
    def _ans_3() -> float:
        return _mix_prob([0.5, 0.5], [1.0, 3.0], 0.0, 1.0)

    v3 = _ans_3()
    pb.add(
        3,
        bucket="trap",
        trap_tag="unnormalized_pdf_weights",
        mode_tags=["laplace_mixture"],
        params={
            "m": 2,
            "w": [0.5, 0.5],
            "alpha": [1.0, 3.0],
            "a": 0.0,
            "b": 1.0,
        },
        question=(
            r"A nonnegative continuous random variable $X$ has probability density function "
            r"$f_X(x) = 0.5e^{-x} + 1.5e^{-3x}$ for $x \ge 0$ (and $0$ otherwise). "
            r"Using its Laplace transform $L_X(t) = \mathbb{E}[e^{-tX}]$ and CDF inversion, find $\mathbb{P}(X \le 1)$."
        ),
        answer_exact="1 - 0.5 e^{-1} - 0.5 e^{-3}",
        compute_fn=_ans_3,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X \ge 0$ have PDF $f_X(x) = 0.5e^{-x} + 1.5e^{-3x}$ ($x \ge 0$). We seek $\mathbb{P}(X \le 1)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Compute $L_X(t) = \int_0^\infty e^{-tx} f_X(x)\,dx$ and rewrite each term in the canonical form "
            r"$w_i \frac{\alpha_i}{t + \alpha_i}$ (so $w_i = c_i / \alpha_i$) before inverting."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Integrating term-by-term for $t > -1$:"
            "\n"
            r"$$L_X(t) = \frac{0.5}{t + 1} + \frac{1.5}{t + 3} = 0.5\left(\frac{1}{t + 1}\right) + 0.5\left(\frac{3}{t + 3}\right).$$"
            "\n"
            r"Thus the mixture weights are $w_1 = 0.5, w_2 = 0.5$ (not $0.5$ and $1.5$). Inverting gives "
            r"$F_X(x) = 0.5(1 - e^{-x}) + 0.5(1 - e^{-3x}) = 1 - 0.5e^{-x} - 0.5e^{-3x}$. At $x = 1$:"
            "\n"
            r"$$\mathbb{P}(X \le 1) = 1 - 0.5e^{-1} - 0.5e^{-3} \approx 1 - 0.183940 - 0.024894 = 0.791167.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$1 - 0.5e^{-1} - 0.5e^{-3}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v3)}."
        ),
    )

    # ------------------------------------------------------------------
    # 4. trap: given L_X(t) directly, invert to CDF
    # ------------------------------------------------------------------
    def _ans_4() -> float:
        return _mix_prob([0.25, 0.75], [0.5, 2.0], 0.5, None)

    v4 = _ans_4()
    pb.add(
        4,
        bucket="trap",
        trap_tag="laplace_rate_inversion",
        mode_tags=["laplace_mixture"],
        params={
            "m": 2,
            "w": [0.25, 0.75],
            "alpha": [0.5, 2.0],
            "a": 0.5,
            "b": None,
        },
        question=(
            r"A nonnegative continuous random variable $X$ has Laplace transform "
            r"$L_X(t) = \frac{1}{8(t + 0.5)} + \frac{3}{2(t + 2)}$ for $t > -0.5$. "
            r"Invert $L_X(t)$ to find the CDF $F_X(x)$, and compute $\mathbb{P}(X \ge 0.5)$."
        ),
        answer_exact="0.25 e^{-0.25} + 0.75 e^{-1}",
        compute_fn=_ans_4,
        working=(
            "**1. Setup & Random Variables**\n"
            r"We are given $L_X(t) = \frac{1}{8(t + 0.5)} + \frac{3}{2(t + 2)}$ for $t > -0.5$, and seek $\mathbb{P}(X \ge 0.5)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Factor each term as $w_i \frac{\alpha_i}{t + \alpha_i}$ to identify the weights $w_i$ and rates $\alpha_i$, "
            r"then invert to $F_X(x) = 1 - \sum w_i e^{-\alpha_i x}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Rewriting:"
            "\n"
            r"$$L_X(t) = \frac{1}{4}\cdot\frac{0.5}{t + 0.5} + \frac{3}{4}\cdot\frac{2}{t + 2}.$$"
            "\n"
            r"Hence $w = (0.25, 0.75)$ and $\alpha = (0.5, 2)$, giving $F_X(x) = 1 - 0.25e^{-0.5x} - 0.75e^{-2x}$ for $x \ge 0$. "
            r"Evaluating $\mathbb{P}(X \ge 0.5) = 1 - F_X(0.5)$:"
            "\n"
            r"$$\mathbb{P}(X \ge 0.5) = 0.25e^{-0.25} + 0.75e^{-1} \approx 0.194700 + 0.275910 = 0.470610.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$0.25e^{-0.25} + 0.75e^{-1}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v4)}."
        ),
    )

    # ------------------------------------------------------------------
    # 5. twin of 001: m=2 mixture, finite interval [0.4, 1.8]
    # ------------------------------------------------------------------
    def _ans_5() -> float:
        return _mix_prob([0.3, 0.7], [0.8, 2.5], 0.4, 1.8)

    v5 = _ans_5()
    pb.add(
        5,
        bucket="twin",
        twin_of="S07-G06-001",
        mode_tags=["laplace_mixture"],
        params={
            "m": 2,
            "w": [0.3, 0.7],
            "alpha": [0.8, 2.5],
            "a": 0.4,
            "b": 1.8,
        },
        question=(
            r"Insurance claim settlement times $X \ge 0$ follow a two-component exponential mixture with PDF "
            r"$f_X(x) = 0.3(0.8)e^{-0.8x} + 0.7(2.5)e^{-2.5x} = 0.24e^{-0.8x} + 1.75e^{-2.5x}$ for $x \ge 0$ ($0$ otherwise). "
            r"Using its Laplace transform and CDF inversion, find $\mathbb{P}(0.4 \le X \le 1.8)$."
        ),
        answer_exact="0.3(e^{-0.32} - e^{-1.44}) + 0.7(e^{-1.0} - e^{-4.5})",
        compute_fn=_ans_5,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X \ge 0$ have $w = (0.3, 0.7)$ and $\alpha = (0.8, 2.5)$. We seek $\mathbb{P}(0.4 \le X \le 1.8)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"From $L_X(t) = \frac{0.24}{t + 0.8} + \frac{1.75}{t + 2.5}$, Laplace inversion yields "
            r"$F_X(x) = 1 - 0.3e^{-0.8x} - 0.7e^{-2.5x}$ for $x \ge 0$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Evaluating $F_X(1.8) - F_X(0.4)$:"
            "\n"
            r"$$\mathbb{P}(0.4 \le X \le 1.8) = 0.3\left(e^{-0.32} - e^{-1.44}\right) + 0.7\left(e^{-1.0} - e^{-4.5}\right) "
            r"\approx 0.146757 + 0.249740 = 0.396497.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$0.3(e^{-0.32} - e^{-1.44}) + 0.7(e^{-1.0} - e^{-4.5})$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v5)}."
        ),
    )

    return pb.build_list()


if __name__ == "__main__":
    rows = build()
    print(f"Built {len(rows)} valid records for S07-G06.")
