"""S03-G06: Continuous PDF/CDF Normalization, Conditional Intervals & LOTUS-Threshold Probabilities."""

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
    pb = ProblemBuilder("S03-G06")

    # 1. baseline: pareto_tail, interval, identity
    def _ans_1() -> float:
        val = Fraction(3, 4) ** 2 - Fraction(3, 6) ** 2
        assert val == Fraction(5, 16)
        return float(val)

    v1 = _ans_1()
    pb.add(
        1,
        bucket="baseline",
        mode_tags=["pareto_tail", "interval", "identity"],
        params={
            "dist_family": "pareto_tail",
            "x0": 3,
            "gamma": 2,
            "a": None,
            "b": None,
            "c0": None,
            "c1": None,
            "c2": None,
            "lam": None,
            "query_mode": "interval",
            "c_l": None,
            "c_r": None,
            "t_l": 4,
            "t_r": 6,
            "transform": "identity",
            "theta": None,
            "kappa": None,
        },
        question=(
            r"An insurance claim size $X$ (in thousands of dollars) follows a Pareto distribution with minimum value $\alpha = 3$ and shape $\gamma = 2$, "
            r"i.e., $F_X(x) = 1 - (3/x)^2$ for $x \ge 3$ and $F_X(x) = 0$ for $x < 3$. "
            r"What is the exact probability $\mathbb{P}(4 < X < 6)$?"
        ),
        answer_exact="5/16",
        compute_fn=_ans_1,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X \sim \mathrm{Pareto}(3, 2)$ with CDF $F_X(x) = 1 - (3/x)^2$ for $x \ge 3$. We seek $\mathbb{P}(4 < X < 6)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Because $X$ is continuous, $\mathbb{P}(4 < X < 6) = F_X(6) - F_X(4)$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Evaluating at $x = 6$ and $x = 4$:"
            "\n"
            r"$$\mathbb{P}(4 < X < 6) = \left(1 - \left(\frac{3}{6}\right)^2\right) - \left(1 - \left(\frac{3}{4}\right)^2\right) = \frac{9}{16} - \frac{1}{4} = \frac{5}{16}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{5}{16}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v1)}."
        ),
    )

    # 2. baseline: exp_rate, lotus_threshold, exp_theta
    def _ans_2() -> float:
        val = Fraction(3, 4) ** 4
        assert val == Fraction(81, 256)
        return float(val)

    v2 = _ans_2()
    pb.add(
        2,
        bucket="baseline",
        mode_tags=["exp_rate", "lotus_threshold", "exp_theta"],
        params={
            "dist_family": "exp_rate",
            "x0": None,
            "gamma": None,
            "a": None,
            "b": None,
            "c0": None,
            "c1": None,
            "c2": None,
            "lam": 4,
            "query_mode": "lotus_threshold",
            "c_l": None,
            "c_r": None,
            "t_l": None,
            "t_r": None,
            "transform": "exp_theta",
            "theta": 1,
            "kappa": 1.0,
        },
        question=(
            r"Let $X$ be exponentially distributed with rate $\lambda = 4$ (mean $1/4$, density $f_X(x) = 4e^{-4x}$ for $x \ge 0$). "
            r"Define $Y = e^X$. What is the exact probability $\mathbb{P}(e^X > \mathbb{E}[e^X])$?"
        ),
        answer_exact="81/256",
        compute_fn=_ans_2,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X \sim \mathrm{Exp}(4)$ with $f_X(x) = 4e^{-4x}$ ($x \ge 0$) and $F_X(x) = 1 - e^{-4x}$. We seek $\mathbb{P}(e^X > \mathbb{E}[e^X])$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By continuous LOTUS, $\mathbb{E}[e^{\theta X}] = \int_0^\infty e^{\theta x} \lambda e^{-\lambda x}\,dx = \frac{\lambda}{\lambda - \theta}$ for $\theta < \lambda$. "
            r"Then invert the strictly increasing exponential function."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"With $\lambda = 4$ and $\theta = 1 < 4$, $\mathbb{E}[e^X] = \frac{4}{4 - 1} = \frac{4}{3}$. Therefore:"
            "\n"
            r"$$\mathbb{P}\!\left(e^X > \frac{4}{3}\right) = \mathbb{P}\!\left(X > \ln\frac{4}{3}\right) = e^{-4 \ln(4/3)} = \left(\frac{3}{4}\right)^4 = \frac{81}{256}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{81}{256}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v2)}."
        ),
    )

    # 3. edge_mode: trunc_power, interval, identity (conditional)
    def _ans_3() -> float:
        def f_cdf(x: Fraction) -> Fraction:
            return Fraction(3, 2) * (1 - Fraction(1) / x)

        val = (f_cdf(Fraction(5, 2)) - f_cdf(Fraction(3, 2))) / f_cdf(Fraction(5, 2))
        assert val == Fraction(4, 9)
        return float(val)

    v3 = _ans_3()
    pb.add(
        3,
        bucket="edge_mode",
        mode_tags=["trunc_power", "interval", "identity"],
        params={
            "dist_family": "trunc_power",
            "x0": None,
            "gamma": 2,
            "a": 1,
            "b": 3,
            "c0": None,
            "c1": None,
            "c2": None,
            "lam": None,
            "query_mode": "interval",
            "c_l": None,
            "c_r": 2.5,
            "t_l": 1.5,
            "t_r": 2.5,
            "transform": "identity",
            "theta": None,
            "kappa": None,
        },
        question=(
            r"A component lifetime $X$ (in years) has density $f_X(x) = k x^{-2}$ on $(1, 3)$ and $0$ elsewhere, "
            r"where $k > 0$ is a normalization constant. "
            r"Given that $X < 2.5$, what is the exact conditional probability $\mathbb{P}(1.5 < X < 2.5 \mid X < 2.5)$?"
        ),
        answer_exact="4/9",
        compute_fn=_ans_3,
        working=(
            "**1. Setup & Random Variables**\n"
            r"$X$ has PDF $f_X(x) = k x^{-2}$ on $(1, 3)$. We seek $\mathbb{P}(1.5 < X < 2.5 \mid X < 2.5)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Normalize $\int_1^3 k x^{-2}\,dx = 1$, find $F_X(x) = \int_1^x f_X(t)\,dt$, and apply $\mathbb{P}(A \mid B) = \frac{\mathbb{P}(A \cap B)}{\mathbb{P}(B)}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Integrating $\int_1^3 x^{-2}\,dx = 1 - \frac{1}{3} = \frac{2}{3} \implies k = \frac{3}{2}$, so $F_X(x) = \frac{3}{2}\left(1 - \frac{1}{x}\right)$ on $[1, 3]$. "
            r"Evaluating at $x = 2.5 = \frac{5}{2}$ and $x = 1.5 = \frac{3}{2}$:"
            "\n"
            r"$$F_X(2.5) = \frac{3}{2}\left(1 - \frac{2}{5}\right) = \frac{9}{10}, \qquad F_X(1.5) = \frac{3}{2}\left(1 - \frac{2}{3}\right) = \frac{1}{2}.$$"
            "\n"
            r"Hence $\mathbb{P}(1.5 < X < 2.5 \mid X < 2.5) = \frac{9/10 - 1/2}{9/10} = \frac{4/10}{9/10} = \frac{4}{9}$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{4}{9}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v3)}."
        ),
    )

    # 4. edge_mode: trunc_power, lotus_threshold, ln (gamma = 1)
    def _ans_4() -> float:
        val = 1.0 - math.log(2.0) / math.log(4.0)
        assert abs(val - 0.5) < 1e-12
        return val

    v4 = _ans_4()
    pb.add(
        4,
        bucket="edge_mode",
        mode_tags=["trunc_power", "lotus_threshold", "ln"],
        params={
            "dist_family": "trunc_power",
            "x0": None,
            "gamma": 1,
            "a": 1,
            "b": 4,
            "c0": None,
            "c1": None,
            "c2": None,
            "lam": None,
            "query_mode": "lotus_threshold",
            "c_l": None,
            "c_r": None,
            "t_l": None,
            "t_r": None,
            "transform": "ln",
            "theta": None,
            "kappa": 1.0,
        },
        question=(
            r"A continuous random variable $X$ has density $f_X(x) = k x^{-1}$ on $(1, 4)$ and $0$ elsewhere, "
            r"where $k > 0$ is a normalization constant. "
            r"What is the exact probability $\mathbb{P}(\ln X > \mathbb{E}[\ln X])$?"
        ),
        answer_exact="1/2",
        compute_fn=_ans_4,
        working=(
            "**1. Setup & Random Variables**\n"
            r"$X$ has PDF $f_X(x) = \frac{k}{x}$ on $(1, 4)$. We seek $\mathbb{P}(\ln X > \mathbb{E}[\ln X])$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Normalize via $\int_1^4 \frac{k}{x}\,dx = 1$, compute $\mathbb{E}[\ln X] = \int_1^4 \ln(x) f_X(x)\,dx$ by LOTUS, and invert $\ln X > \mathbb{E}[\ln X]$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"First, $\int_1^4 \frac{dx}{x} = \ln 4 \implies k = \frac{1}{\ln 4}$, and $F_X(x) = \frac{\ln x}{\ln 4}$ for $x \in [1, 4]$. "
            r"Next, substituting $u = \ln x$ ($du = dx/x$):"
            "\n"
            r"$$\mathbb{E}[\ln X] = \frac{1}{\ln 4} \int_1^4 \frac{\ln x}{x}\,dx = \frac{1}{\ln 4} \left[\frac{(\ln x)^2}{2}\right]_1^4 = \frac{\ln 4}{2} = \ln 2.$$"
            "\n"
            r"Therefore $\mathbb{P}(\ln X > \ln 2) = \mathbb{P}(X > 2) = 1 - F_X(2) = 1 - \frac{\ln 2}{\ln 4} = 1 - \frac{1}{2} = \frac{1}{2}$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{1}{2}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the expression gives {fmt_p(v4)}."
        ),
    )

    # 5. edge_mode: poly_bounded, interval, identity (conditional)
    def _ans_5() -> float:
        def f5(x: Fraction) -> Fraction:
            return (x + x ** 2) / 6

        val = (f5(Fraction(2)) - f5(Fraction(1))) / (1 - f5(Fraction(1, 2)))
        assert val == Fraction(16, 21)
        return float(val)

    v5 = _ans_5()
    pb.add(
        5,
        bucket="edge_mode",
        mode_tags=["poly_bounded", "interval", "identity"],
        params={
            "dist_family": "poly_bounded",
            "x0": None,
            "gamma": None,
            "a": 0,
            "b": 2,
            "c0": 1,
            "c1": 2,
            "c2": 0,
            "lam": None,
            "query_mode": "interval",
            "c_l": 0.5,
            "c_r": None,
            "t_l": 1.0,
            "t_r": 2.0,
            "transform": "identity",
            "theta": None,
            "kappa": None,
        },
        question=(
            r"A continuous random variable $X$ has density $f_X(x) = k(1 + 2x)$ for $0 < x < 2$ and $0$ elsewhere, "
            r"where $k > 0$ is a normalization constant. "
            r"Given that $X > 0.5$, what is the exact conditional probability $\mathbb{P}(1 < X < 2 \mid X > 0.5)$?"
        ),
        answer_exact="16/21",
        compute_fn=_ans_5,
        working=(
            "**1. Setup & Random Variables**\n"
            r"$X$ has PDF $f_X(x) = k(1 + 2x)$ on $(0, 2)$. We seek $\mathbb{P}(1 < X < 2 \mid X > 0.5)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Normalize $\int_0^2 k(1 + 2x)\,dx = 1$ to obtain $F_X(x)$, then compute $\frac{F_X(2) - F_X(1)}{1 - F_X(0.5)}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Since $\int_0^2 (1 + 2x)\,dx = [x + x^2]_0^2 = 6$, we have $k = \frac{1}{6}$ and $F_X(x) = \frac{x + x^2}{6}$ on $[0, 2]$. "
            r"Then $F_X(1) = \frac{2}{6} = \frac{1}{3}$ and $F_X(0.5) = \frac{0.5 + 0.25}{6} = \frac{1}{8}$. Thus:"
            "\n"
            r"$$\mathbb{P}(1 < X < 2 \mid X > 0.5) = \frac{1 - 1/3}{1 - 1/8} = \frac{2/3}{7/8} = \frac{16}{21}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{16}{21}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v5)}."
        ),
    )

    # 6. edge_mode: trunc_power, lotus_threshold, inv
    def _ans_6() -> float:
        # a=1, b=3, gamma=-1 => f(x) = x/4 on (1, 3), E[1/X] = 1/2, P(1/X > 1/2) = P(X < 2) = (4 - 1)/8 = 3/8
        val = Fraction(3, 8)
        return float(val)

    v6 = _ans_6()
    pb.add(
        6,
        bucket="edge_mode",
        mode_tags=["trunc_power", "lotus_threshold", "inv"],
        params={
            "dist_family": "trunc_power",
            "x0": None,
            "gamma": -1,
            "a": 1,
            "b": 3,
            "c0": None,
            "c1": None,
            "c2": None,
            "lam": None,
            "query_mode": "lotus_threshold",
            "c_l": None,
            "c_r": None,
            "t_l": None,
            "t_r": None,
            "transform": "inv",
            "theta": None,
            "kappa": 1.0,
        },
        question=(
            r"A continuous random variable $X$ has density $f_X(x) = k x$ (i.e., $k x^{-(-1)}$) on $(1, 3)$ and $0$ elsewhere, "
            r"where $k > 0$ is a normalization constant. "
            r"What is the exact probability $\mathbb{P}(1/X > \mathbb{E}[1/X])$?"
        ),
        answer_exact="3/8",
        compute_fn=_ans_6,
        working=(
            "**1. Setup & Random Variables**\n"
            r"$X$ has PDF $f_X(x) = kx$ on $(1, 3)$. We seek $\mathbb{P}(1/X > \mathbb{E}[1/X])$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Normalize $\int_1^3 kx\,dx = 1$, compute $\mathbb{E}[1/X] = \int_1^3 \frac{1}{x} f_X(x)\,dx$ by LOTUS, and invert $1/X > \mu_\psi$ (note $1/x$ is decreasing on $(1, 3)$)."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Integrating $\int_1^3 x\,dx = \frac{9 - 1}{2} = 4 \implies k = \frac{1}{4}$, so $F_X(x) = \frac{x^2 - 1}{8}$ on $[1, 3]$. "
            r"By LOTUS:"
            "\n"
            r"$$\mathbb{E}\!\left[\frac{1}{X}\right] = \int_1^3 \frac{1}{x} \cdot \frac{x}{4}\,dx = \frac{3 - 1}{4} = \frac{1}{2}.$$"
            "\n"
            r"Thus $\frac{1}{X} > \frac{1}{2} \iff X < 2$, giving $\mathbb{P}(X < 2) = F_X(2) = \frac{2^2 - 1}{8} = \frac{3}{8}$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{3}{8}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v6)}."
        ),
    )

    # 7. edge_mode: pareto_tail, lotus_threshold, inv
    def _ans_7() -> float:
        val = Fraction(1) - Fraction(3, 4) ** 3
        assert val == Fraction(37, 64)
        return float(val)

    v7 = _ans_7()
    pb.add(
        7,
        bucket="edge_mode",
        mode_tags=["pareto_tail", "lotus_threshold", "inv"],
        params={
            "dist_family": "pareto_tail",
            "x0": 2,
            "gamma": 3,
            "a": None,
            "b": None,
            "c0": None,
            "c1": None,
            "c2": None,
            "lam": None,
            "query_mode": "lotus_threshold",
            "c_l": None,
            "c_r": None,
            "t_l": None,
            "t_r": None,
            "transform": "inv",
            "theta": None,
            "kappa": 1.0,
        },
        question=(
            r"Let $X$ follow a Pareto distribution with minimum value $\alpha = 2$ and shape $\gamma = 3$, "
            r"i.e., $F_X(x) = 1 - (2/x)^3$ for $x \ge 2$ and $0$ for $x < 2$. "
            r"What is the exact probability $\mathbb{P}(1/X > \mathbb{E}[1/X])$?"
        ),
        answer_exact="37/64",
        compute_fn=_ans_7,
        working=(
            "**1. Setup & Random Variables**\n"
            r"$X \sim \mathrm{Pareto}(2, 3)$ has PDF $f_X(x) = 3 \cdot 2^3 x^{-4} = 24 x^{-4}$ for $x \ge 2$. We seek $\mathbb{P}(1/X > \mathbb{E}[1/X])$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Compute $\mathbb{E}[1/X] = \int_2^\infty x^{-1} f_X(x)\,dx$ by LOTUS, then invert $1/X > \mathbb{E}[1/X]$ onto $X$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Computing the integral:"
            "\n"
            r"$$\mathbb{E}\!\left[\frac{1}{X}\right] = \int_2^\infty 24 x^{-5}\,dx = \left[-6x^{-4}\right]_2^\infty = \frac{6}{16} = \frac{3}{8}.$$"
            "\n"
            r"Hence $\frac{1}{X} > \frac{3}{8} \iff X < \frac{8}{3}$, so:"
            "\n"
            r"$$\mathbb{P}\!\left(X < \frac{8}{3}\right) = 1 - \left(\frac{2}{8/3}\right)^3 = 1 - \left(\frac{3}{4}\right)^3 = 1 - \frac{27}{64} = \frac{37}{64}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{37}{64}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v7)}."
        ),
    )

    # 8. trap: poly_bounded, interval, identity (negative_support_poly_sign)
    def _ans_8() -> float:
        def g8(x: Fraction) -> Fraction:
            return (x ** 2) / 2 - Fraction(2, 3) * (x ** 3)

        val = (g8(Fraction(0)) - g8(Fraction(-1))) / (g8(Fraction(0)) - g8(Fraction(-2)))
        assert val == Fraction(7, 44)
        return float(val)

    v8 = _ans_8()
    pb.add(
        8,
        bucket="trap",
        trap_tag="negative_support_poly_sign",
        mode_tags=["poly_bounded", "interval", "identity"],
        params={
            "dist_family": "poly_bounded",
            "x0": None,
            "gamma": None,
            "a": -2,
            "b": 0,
            "c0": 0,
            "c1": 1,
            "c2": -2,
            "lam": None,
            "query_mode": "interval",
            "c_l": None,
            "c_r": None,
            "t_l": -1,
            "t_r": 0,
            "transform": "identity",
            "theta": None,
            "kappa": None,
        },
        question=(
            r"A continuous random variable $X$ modeling a negative financial return has density "
            r"$f_X(x) = k(x - 2x^2)$ for $-2 < x < 0$ and $0$ elsewhere, where $k$ is a real normalization constant. "
            r"What is the exact probability $\mathbb{P}(-1 < X < 0)$?"
        ),
        answer_exact="7/44",
        compute_fn=_ans_8,
        working=(
            "**1. Setup & Random Variables**\n"
            r"$X$ has PDF $f_X(x) = k(x - 2x^2)$ on $(-2, 0)$. Note that on $(-2, 0)$, $x < 0$ and $-2x^2 < 0$, so $x - 2x^2 < 0$ and therefore $k < 0$ to make $f_X(x) > 0$. We seek $\mathbb{P}(-1 < X < 0)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Normalize $\int_{-2}^0 k(x - 2x^2)\,dx = 1$, then integrate $f_X(x)$ over $(-1, 0)$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Let $G(x) = \frac{x^2}{2} - \frac{2x^3}{3}$. Then:"
            "\n"
            r"$$\int_{-2}^0 (x - 2x^2)\,dx = G(0) - G(-2) = 0 - \left(2 + \frac{16}{3}\right) = -\frac{22}{3} \implies k = -\frac{3}{22}.$$"
            "\n"
            r"Over $(-1, 0)$, $G(0) - G(-1) = 0 - \left(\frac{1}{2} + \frac{2}{3}\right) = -\frac{7}{6}$, so:"
            "\n"
            r"$$\mathbb{P}(-1 < X < 0) = \left(-\frac{3}{22}\right)\left(-\frac{7}{6}\right) = \frac{7}{44}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{7}{44}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v8)}."
        ),
    )

    # 9. trap: pareto_tail, interval, identity (conditional_truncation_upper)
    def _ans_9() -> float:
        def f9(x: Fraction) -> Fraction:
            return 1 - (Fraction(5) / x) ** 2

        val = (f9(Fraction(10)) - f9(Fraction(6))) / f9(Fraction(10))
        assert val == Fraction(16, 27)
        return float(val)

    v9 = _ans_9()
    pb.add(
        9,
        bucket="trap",
        trap_tag="conditional_truncation_upper",
        mode_tags=["pareto_tail", "interval", "identity"],
        params={
            "dist_family": "pareto_tail",
            "x0": 5,
            "gamma": 2,
            "a": None,
            "b": None,
            "c0": None,
            "c1": None,
            "c2": None,
            "lam": None,
            "query_mode": "interval",
            "c_l": None,
            "c_r": 10,
            "t_l": 6,
            "t_r": 12,
            "transform": "identity",
            "theta": None,
            "kappa": None,
        },
        question=(
            r"A file transfer size $X$ (in MB) follows a Pareto distribution with minimum value $\alpha = 5$ and shape $\gamma = 2$, "
            r"i.e., $F_X(x) = 1 - (5/x)^2$ for $x \ge 5$ and $0$ for $x < 5$. "
            r"Given that $X < 10$, what is the exact conditional probability $\mathbb{P}(6 < X < 12 \mid X < 10)$?"
        ),
        answer_exact="16/27",
        compute_fn=_ans_9,
        working=(
            "**1. Setup & Random Variables**\n"
            r"$X \sim \mathrm{Pareto}(5, 2)$ with $F_X(x) = 1 - (5/x)^2$ ($x \ge 5$). We seek $\mathbb{P}(6 < X < 12 \mid X < 10)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Intersect the target interval $(6, 12)$ with the conditioning interval $(-\infty, 10)$ to obtain $(6, 10)$, then apply $\frac{F_X(10) - F_X(6)}{F_X(10)}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Computing $F_X(10) = 1 - \left(\frac{5}{10}\right)^2 = \frac{3}{4}$ and $F_X(6) = 1 - \left(\frac{5}{6}\right)^2 = \frac{11}{36}$:"
            "\n"
            r"$$\mathbb{P}(6 < X < 12 \mid X < 10) = \frac{F_X(10) - F_X(6)}{F_X(10)} = \frac{3/4 - 11/36}{3/4} = \frac{16/36}{27/36} = \frac{16}{27}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{16}{27}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v9)}."
        ),
    )

    # 10. trap: exp_rate, lotus_threshold, exp_theta (decreasing_transform_inversion)
    def _ans_10() -> float:
        val = Fraction(1) - Fraction(2, 3) ** 2
        assert val == Fraction(5, 9)
        return float(val)

    v10 = _ans_10()
    pb.add(
        10,
        bucket="trap",
        trap_tag="decreasing_transform_inversion",
        mode_tags=["exp_rate", "lotus_threshold", "exp_theta"],
        params={
            "dist_family": "exp_rate",
            "x0": None,
            "gamma": None,
            "a": None,
            "b": None,
            "c0": None,
            "c1": None,
            "c2": None,
            "lam": 2,
            "query_mode": "lotus_threshold",
            "c_l": None,
            "c_r": None,
            "t_l": None,
            "t_r": None,
            "transform": "exp_theta",
            "theta": -1,
            "kappa": 1.0,
        },
        question=(
            r"Let $X$ be exponentially distributed with rate $\lambda = 2$ (mean $1/2$, density $f_X(x) = 2e^{-2x}$ for $x \ge 0$). "
            r"Define the discount factor $Y = e^{-X}$. What is the exact probability $\mathbb{P}(e^{-X} > \mathbb{E}[e^{-X}])$?"
        ),
        answer_exact="5/9",
        compute_fn=_ans_10,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X \sim \mathrm{Exp}(2)$ and $Y = e^{-X}$. We seek $\mathbb{P}(e^{-X} > \mathbb{E}[e^{-X}])$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By LOTUS, $\mathbb{E}[e^{-X}] = \int_0^\infty e^{-x} \cdot 2e^{-2x}\,dx = \frac{2}{3}$. Because $x \mapsto e^{-x}$ is strictly decreasing, the inequality reverses when solving for $X$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Since $\mathbb{E}[e^{-X}] = \frac{2}{3}$, we have:"
            "\n"
            r"$$e^{-X} > \frac{2}{3} \iff -X > \ln\frac{2}{3} \iff X < \ln\frac{3}{2}.$$"
            "\n"
            r"Applying $F_X(x) = 1 - e^{-2x}$:"
            "\n"
            r"$$\mathbb{P}\!\left(X < \ln\frac{3}{2}\right) = 1 - e^{-2\ln(3/2)} = 1 - \left(\frac{2}{3}\right)^2 = 1 - \frac{4}{9} = \frac{5}{9}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{5}{9}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v10)}."
        ),
    )

    # 11. twin of S03-G06-001: pareto_tail, interval, identity
    def _ans_11() -> float:
        val = Fraction(2, 3) ** 3 - Fraction(2, 5) ** 3
        assert val == Fraction(784, 3375)
        return float(val)

    v11 = _ans_11()
    pb.add(
        11,
        bucket="twin",
        twin_of="S03-G06-001",
        mode_tags=["pareto_tail", "interval", "identity"],
        params={
            "dist_family": "pareto_tail",
            "x0": 2,
            "gamma": 3,
            "a": None,
            "b": None,
            "c0": None,
            "c1": None,
            "c2": None,
            "lam": None,
            "query_mode": "interval",
            "c_l": None,
            "c_r": None,
            "t_l": 3,
            "t_r": 5,
            "transform": "identity",
            "theta": None,
            "kappa": None,
        },
        question=(
            r"A river flood peak $X$ (in meters) follows a Pareto distribution with minimum value $\alpha = 2$ and shape $\gamma = 3$, "
            r"i.e., $F_X(x) = 1 - (2/x)^3$ for $x \ge 2$ and $F_X(x) = 0$ for $x < 2$. "
            r"What is the exact probability $\mathbb{P}(3 < X < 5)$?"
        ),
        answer_exact="784/3375",
        compute_fn=_ans_11,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X \sim \mathrm{Pareto}(2, 3)$ with $F_X(x) = 1 - (2/x)^3$ for $x \ge 2$. We seek $\mathbb{P}(3 < X < 5)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By continuity, $\mathbb{P}(3 < X < 5) = F_X(5) - F_X(3) = (2/3)^3 - (2/5)^3$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Evaluating both powers:"
            "\n"
            r"$$\mathbb{P}(3 < X < 5) = \frac{8}{27} - \frac{8}{125} = \frac{1000 - 216}{3375} = \frac{784}{3375}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{784}{3375}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v11)}."
        ),
    )

    # 12. twin of S03-G06-008: poly_bounded, interval, identity
    def _ans_12() -> float:
        def g12(x: Fraction) -> Fraction:
            return Fraction(3, 2) * (x ** 2) - Fraction(1, 3) * (x ** 3)

        val = (g12(Fraction(0)) - g12(Fraction(-1, 2))) / (g12(Fraction(0)) - g12(Fraction(-1)))
        assert val == Fraction(5, 22)
        return float(val)

    v12 = _ans_12()
    pb.add(
        12,
        bucket="twin",
        twin_of="S03-G06-008",
        mode_tags=["poly_bounded", "interval", "identity"],
        params={
            "dist_family": "poly_bounded",
            "x0": None,
            "gamma": None,
            "a": -1,
            "b": 0,
            "c0": 0,
            "c1": 3,
            "c2": -1,
            "lam": None,
            "query_mode": "interval",
            "c_l": None,
            "c_r": None,
            "t_l": -0.5,
            "t_r": 0,
            "transform": "identity",
            "theta": None,
            "kappa": None,
        },
        question=(
            r"A continuous random variable $X$ modeling a sub-zero temperature anomaly has density "
            r"$f_X(x) = k(3x - x^2)$ for $-1 < x < 0$ and $0$ elsewhere, where $k$ is a real normalization constant. "
            r"What is the exact probability $\mathbb{P}(-0.5 < X < 0)$?"
        ),
        answer_exact="5/22",
        compute_fn=_ans_12,
        working=(
            "**1. Setup & Random Variables**\n"
            r"$X$ has PDF $f_X(x) = k(3x - x^2)$ on $(-1, 0)$. Since $3x - x^2 < 0$ on $(-1, 0)$, $k < 0$. We seek $\mathbb{P}(-0.5 < X < 0)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Normalize $\int_{-1}^0 k(3x - x^2)\,dx = 1$, then integrate $f_X(x)$ over $(-0.5, 0)$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Let $G(x) = \frac{3x^2}{2} - \frac{x^3}{3}$. Then:"
            "\n"
            r"$$\int_{-1}^0 (3x - x^2)\,dx = G(0) - G(-1) = 0 - \left(\frac{3}{2} + \frac{1}{3}\right) = -\frac{11}{6} \implies k = -\frac{6}{11}.$$"
            "\n"
            r"Over $(-0.5, 0)$, $G(0) - G(-0.5) = 0 - \left(\frac{3}{8} + \frac{1}{24}\right) = -\frac{5}{12}$, so:"
            "\n"
            r"$$\mathbb{P}(-0.5 < X < 0) = \left(-\frac{6}{11}\right)\left(-\frac{5}{12}\right) = \frac{5}{22}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{5}{22}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v12)}."
        ),
    )

    return pb.build_list()


if __name__ == "__main__":
    rows = build()
    print(f"Built {len(rows)} valid records for S03-G06.")
