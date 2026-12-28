"""S06-G04: Continuous Conditional Densities & Sequential Hierarchical Sampling."""

from __future__ import annotations

import math
import sys
from pathlib import Path

from scipy import integrate

ROOT = str(Path(__file__).resolve().parents[3])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from templates.author_lib import ProblemBuilder, fmt_p


def build() -> list[dict]:
    pb = ProblemBuilder("S06-G04")

    # 1. baseline: hierarchical_given, conditional_interval, unit_square, quad_sum
    # f_{X|Y}(x|y) = 3(x^2+y^2)/(3y^2+1) on (0,1)^2, y0=0.6, alpha=0.2, beta=0.7
    def _ans_1() -> float:
        y0, a, b = 0.6, 0.2, 0.7
        denom = 3 * y0**2 + 1.0  # 2.08
        val = ((b**3 + 3 * y0**2 * b) - (a**3 + 3 * y0**2 * a)) / denom
        num, _ = integrate.quad(lambda x: 3.0 * (x**2 + y0**2) / denom, a, b)
        assert abs(val - num) < 1e-10
        return val

    v1 = _ans_1()
    pb.add(
        1,
        bucket="baseline",
        mode_tags=["hierarchical_given", "conditional_interval", "unit_square", "quad_sum"],
        params={
            "dgp_mode": "hierarchical_given",
            "query_type": "conditional_interval",
            "support_type": "unit_square",
            "kernel_spec": "quad_sum",
            "y0": 0.6,
            "alpha": 0.2,
            "beta": 0.7,
        },
        question=(
            r"Let $Y \sim \mathrm{U}(0, 1)$, and suppose that given $Y = y \in (0, 1)$, the conditional PDF of $X$ "
            r"is $f_{X \mid Y}(x \mid y) = \frac{3(x^2 + y^2)}{3y^2 + 1}$ for $0 < x < 1$. "
            r"Find the exact conditional probability $\mathbb{P}(0.2 < X < 0.7 \mid Y = 0.6)$."
        ),
        answer_exact="175/416",
        compute_fn=_ans_1,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $Y \sim \mathrm{U}(0, 1)$ and $X \mid \{Y = y\}$ have PDF $f_{X \mid Y}(x \mid y) = \frac{3(x^2 + y^2)}{3y^2 + 1}$ "
            r"on $(0, 1)$. We seek $\mathbb{P}(0.2 < X < 0.7 \mid Y = 0.6)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Integrate the conditional PDF at $y_0 = 0.6 = \frac{3}{5}$ over $(\alpha, \beta) = (0.2, 0.7)$:"
            "\n"
            r"$$\mathbb{P}(\alpha < X < \beta \mid Y = y_0) = \int_\alpha^\beta f_{X \mid Y}(x \mid y_0)\,dx.$$"
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"At $y_0 = 0.6$, $3y_0^2 + 1 = 3(0.36) + 1 = 2.08 = \frac{52}{25}$, so "
            r"$f_{X \mid Y}(x \mid 0.6) = \frac{3x^2 + 1.08}{2.08}$. Integrating from $0.2$ to $0.7$:"
            "\n"
            r"$$\int_{0.2}^{0.7} \frac{3x^2 + 1.08}{2.08}\,dx = \frac{\big[x^3 + 1.08x\big]_{0.2}^{0.7}}{2.08} "
            r"= \frac{(0.343 + 0.756) - (0.008 + 0.216)}{2.08} = \frac{1.099 - 0.224}{2.08} = \frac{0.875}{2.08} = \frac{175}{416}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{175}{416}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v1)}."
        ),
    )

    # 2. baseline: joint_kernel, conditional_interval, triangle_upper (0<x<y<1), uniform_slice
    def _ans_2() -> float:
        y0, a, b = 0.6, 0.15, 0.45
        val = (b - a) / y0
        num, _ = integrate.quad(lambda x: 1.0 / y0, a, b)
        assert abs(val - num) < 1e-10
        return val

    v2 = _ans_2()
    pb.add(
        2,
        bucket="baseline",
        mode_tags=["joint_kernel", "conditional_interval", "triangle_upper", "uniform_slice"],
        params={
            "dgp_mode": "joint_kernel",
            "query_type": "conditional_interval",
            "support_type": "triangle_upper",
            "kernel_spec": "uniform_slice",
            "y0": 0.6,
            "alpha": 0.15,
            "beta": 0.45,
            "eps": 0.02,
        },
        question=(
            r"A continuous pair $(X, Y)$ is uniformly distributed on the triangle "
            r"$D = \{(x, y) : 0 < x < y < 1\}$ with joint PDF $f_{X,Y}(x, y) = 2$ on $D$. "
            r"Find the exact conditional probability $\mathbb{P}(0.15 < X < 0.45 \mid Y = 0.6)$."
        ),
        answer_exact="1/2",
        compute_fn=_ans_2,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $(X, Y)$ be uniform on $D = \{0 < x < y < 1\}$ with $f_{X,Y}(x, y) = 2$. "
            r"We seek $\mathbb{P}(0.15 < X < 0.45 \mid Y = 0.6)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Compute the marginal $f_Y(y) = \int_0^y 2\,dx = 2y$ for $y \in (0, 1)$, so "
            r"$f_{X \mid Y}(x \mid y) = \frac{f_{X,Y}(x, y)}{f_Y(y)} = \frac{1}{y}$ on $(0, y)$, i.e., $X \mid \{Y = y\} \sim \mathrm{U}(0, y)$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"At $y_0 = 0.6$, $X \mid \{Y = 0.6\} \sim \mathrm{U}(0, 0.6)$, so:"
            "\n"
            r"$$\mathbb{P}(0.15 < X < 0.45 \mid Y = 0.6) = \frac{0.45 - 0.15}{0.6} = \frac{0.30}{0.60} = \frac{1}{2}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{1}{2}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v2)}."
        ),
    )

    # 3. edge_mode: hierarchical_given, marginal_interval, triangle_lower (0<y<x<1), uniform_slice
    def _ans_3() -> float:
        a, b = 0.2, 0.6
        # Y ~ U(0,1), X|Y=y ~ U(y,1) => f_X(x) = -ln(1-x)
        # int_a^b -ln(1-x) dx = [(1-x)(ln(1-x) - 1)]_a^b
        val = (1 - b) * (math.log(1 - b) - 1) - (1 - a) * (math.log(1 - a) - 1)
        num, _ = integrate.quad(lambda x: -math.log(1.0 - x), a, b)
        assert abs(val - num) < 1e-10
        return val

    v3 = _ans_3()
    pb.add(
        3,
        bucket="edge_mode",
        mode_tags=["hierarchical_given", "marginal_interval", "triangle_lower", "uniform_slice"],
        params={
            "dgp_mode": "hierarchical_given",
            "query_type": "marginal_interval",
            "support_type": "triangle_lower",
            "kernel_spec": "uniform_slice",
            "alpha": 0.2,
            "beta": 0.6,
        },
        question=(
            r"A stick of length $1$ is cut at a point $Y \sim \mathrm{U}(0, 1)$, and then a second cut $X$ is made "
            r"uniformly on the remaining segment $(Y, 1)$, so $X \mid \{Y = y\} \sim \mathrm{U}(y, 1)$. "
            r"Find the exact unconditional probability $\mathbb{P}(0.2 < X < 0.6)$."
        ),
        answer_exact="0.8*(1 - ln(0.8)) - 0.4*(1 - ln(0.4))",
        compute_fn=_ans_3,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $Y \sim \mathrm{U}(0, 1)$ and $X \mid \{Y = y\} \sim \mathrm{U}(y, 1)$ on $0 < y < x < 1$. "
            r"We seek the marginal probability $\mathbb{P}(0.2 < X < 0.6)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By the Law of Total Probability for densities, $f_X(x) = \int_0^x f_{X \mid Y}(x \mid y) f_Y(y)\,dy = \int_0^x \frac{1}{1-y}\,dy = -\ln(1-x)$ "
            r"for $x \in (0, 1)$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Using the antiderivative $\int -\ln(1 - x)\,dx = (1 - x)\big(\ln(1 - x) - 1\big)$:"
            "\n"
            r"$$\mathbb{P}(0.2 < X < 0.6) = \int_{0.2}^{0.6} -\ln(1 - x)\,dx = \Big[(1-x)\big(\ln(1-x) - 1\big)\Big]_{0.2}^{0.6}$$"
            "\n"
            r"$$= 0.8(1 - \ln 0.8) - 0.4(1 - \ln 0.4).$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$0.8(1 - \ln 0.8) - 0.4(1 - \ln 0.4)$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the expression gives {fmt_p(v3)}."
        ),
    )

    # 4. edge_mode: joint_kernel, conditional_interval, unit_square, linear_sum
    def _ans_4() -> float:
        y0, a, b = 0.5, 0.4, 0.9
        # k(x,y) = x + y on [0,1]^2 => f_{X|Y}(x|0.5) = (x + 0.5) / 1.0 = x + 0.5
        val = (b**2 / 2.0 + 0.5 * b) - (a**2 / 2.0 + 0.5 * a)
        num, _ = integrate.quad(lambda x: x + y0, a, b)
        assert abs(val - num) < 1e-10
        return val

    v4 = _ans_4()
    pb.add(
        4,
        bucket="edge_mode",
        mode_tags=["joint_kernel", "conditional_interval", "unit_square", "linear_sum"],
        params={
            "dgp_mode": "joint_kernel",
            "query_type": "conditional_interval",
            "support_type": "unit_square",
            "kernel_spec": "linear_sum",
            "y0": 0.5,
            "alpha": 0.4,
            "beta": 0.9,
            "eps": 0.02,
        },
        question=(
            r"A continuous pair $(X, Y)$ has joint PDF $f_{X,Y}(x, y) = x + y$ on the unit square $[0, 1]^2$. "
            r"Find the exact conditional probability $\mathbb{P}(0.4 < X < 0.9 \mid Y = 0.5)$."
        ),
        answer_exact="23/40",
        compute_fn=_ans_4,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $(X, Y)$ have joint PDF $f_{X,Y}(x, y) = x + y$ on $[0, 1]^2$. "
            r"We seek $\mathbb{P}(0.4 < X < 0.9 \mid Y = 0.5)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Compute $f_Y(y) = \int_0^1 (x + y)\,dx = \frac{1}{2} + y$, so $f_{X \mid Y}(x \mid y) = \frac{x + y}{\frac{1}{2} + y}$ for $x \in (0, 1)$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"At $y_0 = 0.5$, $f_Y(0.5) = 1$, so $f_{X \mid Y}(x \mid 0.5) = x + 0.5$. Integrating over $(0.4, 0.9)$:"
            "\n"
            r"$$\mathbb{P}(0.4 < X < 0.9 \mid Y = 0.5) = \int_{0.4}^{0.9} (x + 0.5)\,dx = \left[\frac{x^2}{2} + 0.5x\right]_{0.4}^{0.9} = 0.855 - 0.280 = 0.575 = \frac{23}{40}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{23}{40}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v4)}."
        ),
    )

    # 5. edge_mode: joint_kernel, conditional_interval, diamond (|x|+|y|<=2), uniform_slice
    def _ans_5() -> float:
        R, y0, a, b = 2.0, 0.5, -0.3, 0.9
        half_len = R - abs(y0)  # 1.5
        val = (b - a) / (2.0 * half_len)  # 1.2 / 3.0 = 0.4
        return val

    v5 = _ans_5()
    pb.add(
        5,
        bucket="edge_mode",
        mode_tags=["joint_kernel", "conditional_interval", "diamond", "uniform_slice"],
        params={
            "dgp_mode": "joint_kernel",
            "query_type": "conditional_interval",
            "support_type": "diamond",
            "kernel_spec": "uniform_slice",
            "radius": 2.0,
            "y0": 0.5,
            "alpha": -0.3,
            "beta": 0.9,
            "eps": 0.04,
        },
        question=(
            r"A point $(X, Y)$ is uniformly distributed on the diamond $D = \{(x, y) : |x| + |y| \le 2\}$. "
            r"Find the exact conditional probability $\mathbb{P}(-0.3 < X < 0.9 \mid Y = 0.5)$."
        ),
        answer_exact="2/5",
        compute_fn=_ans_5,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $(X, Y)$ be uniformly distributed on $D = \{(x, y) : |x| + |y| \le 2\}$. "
            r"We seek $\mathbb{P}(-0.3 < X < 0.9 \mid Y = 0.5)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Since the joint density is constant on $D$, for any fixed $y \in (-2, 2)$, the conditional "
            r"distribution $X \mid \{Y = y\}$ is uniform on $[-(2 - |y|),\, 2 - |y|]$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"At $y_0 = 0.5$, the conditional support of $X$ is $[-1.5, 1.5]$, which has length $3.0$. "
            r"Since $(-0.3, 0.9) \subset [-1.5, 1.5]$ has length $1.2$:"
            "\n"
            r"$$\mathbb{P}(-0.3 < X < 0.9 \mid Y = 0.5) = \frac{0.9 - (-0.3)}{3.0} = \frac{1.2}{3.0} = \frac{2}{5}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{2}{5}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v5)}."
        ),
    )

    # 6. edge_mode: joint_kernel, conditional_interval, exp_wedge, exp_wedge
    def _ans_6() -> float:
        y0, a, b = 0.5, 0.8, 2.0
        val = math.exp(-(a - abs(y0))) - math.exp(-(b - abs(y0)))
        num, _ = integrate.quad(lambda x: math.exp(-(x - abs(y0))), a, b)
        assert abs(val - num) < 1e-10
        return val

    v6 = _ans_6()
    pb.add(
        6,
        bucket="edge_mode",
        mode_tags=["joint_kernel", "conditional_interval", "exp_wedge", "exp_wedge"],
        params={
            "dgp_mode": "joint_kernel",
            "query_type": "conditional_interval",
            "support_type": "exp_wedge",
            "kernel_spec": "exp_wedge",
            "y0": 0.5,
            "alpha": 0.8,
            "beta": 2.0,
            "eps": 0.04,
        },
        question=(
            r"A continuous pair $(X, Y)$ is supported on the wedge $D = \{(x, y) : x > 0,\, |y| < x\}$ "
            r"with joint PDF $f_{X,Y}(x, y) = \frac{1}{2} e^{-x}$ for $(x, y) \in D$. "
            r"Find the exact conditional probability $\mathbb{P}(0.8 < X < 2.0 \mid Y = 0.5)$."
        ),
        answer_exact="exp(-0.3) - exp(-1.5)",
        compute_fn=_ans_6,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $(X, Y)$ have joint PDF $f_{X,Y}(x, y) = \frac{1}{2} e^{-x}$ on $\{x > 0, |y| < x\}$. "
            r"We seek $\mathbb{P}(0.8 < X < 2.0 \mid Y = 0.5)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Find the marginal $f_Y(y) = \int_{|y|}^\infty \frac{1}{2} e^{-x}\,dx = \frac{1}{2} e^{-|y|}$ for $y \in \mathbb{R}$, "
            r"so $f_{X \mid Y}(x \mid y) = \frac{\frac{1}{2}e^{-x}}{\frac{1}{2}e^{-|y|}} = e^{-(x - |y|)}$ for $x > |y|$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"At $y_0 = 0.5$, $f_{X \mid Y}(x \mid 0.5) = e^{-(x - 0.5)}$ for $x > 0.5$. Integrating over $(0.8, 2.0)$:"
            "\n"
            r"$$\mathbb{P}(0.8 < X < 2.0 \mid Y = 0.5) = \int_{0.8}^{2.0} e^{-(x - 0.5)}\,dx = e^{-0.3} - e^{-1.5}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$e^{-0.3} - e^{-1.5}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the expression gives {fmt_p(v6)}."
        ),
    )

    # 7. edge_mode: joint_kernel, marginal_interval, triangle_upper (0<x<y<1), linear_sum (x+y)
    def _ans_7() -> float:
        # int_0^1 int_x^1 (x+y) dy dx = int_0^1 (x(1-x) + (1-x^2)/2) dx = 1/6 + 1/3 = 1/2 => c = 2
        norm_num, _ = integrate.dblquad(lambda y, x: x + y, 0.0, 1.0, lambda x: x, 1.0)
        assert abs(norm_num - 0.5) < 1e-9
        # f_X(x) = 2 * (x(1-x) + (1-x^2)/2) = 2x - 2x^2 + 1 - x^2 = 1 + 2x - 3x^2 on (0,1)
        a, b = 0.2, 0.6
        val = (b + b**2 - b**3) - (a + a**2 - a**3)
        num, _ = integrate.quad(lambda x: 1.0 + 2.0 * x - 3.0 * x**2, a, b)
        assert abs(val - num) < 1e-10
        return val

    v7 = _ans_7()
    pb.add(
        7,
        bucket="edge_mode",
        mode_tags=["joint_kernel", "marginal_interval", "triangle_upper", "linear_sum"],
        params={
            "dgp_mode": "joint_kernel",
            "query_type": "marginal_interval",
            "support_type": "triangle_upper",
            "kernel_spec": "linear_sum",
            "alpha": 0.2,
            "beta": 0.6,
        },
        question=(
            r"A continuous pair $(X, Y)$ is supported on the triangle $D = \{(x, y) : 0 < x < y < 1\}$ "
            r"with joint PDF $f_{X,Y}(x, y) = c(x + y)$ for $(x, y) \in D$, where $c > 0$ is a normalizing constant. "
            r"Find the exact marginal probability $\mathbb{P}(0.2 < X < 0.6)$."
        ),
        answer_exact="64/125",
        compute_fn=_ans_7,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $(X, Y)$ have joint PDF $f_{X,Y}(x, y) = c(x + y)$ on $D = \{0 < x < y < 1\}$. "
            r"We seek $\mathbb{P}(0.2 < X < 0.6)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Find $c$, compute the marginal density $f_X(x) = \int_x^1 c(x + y)\,dy$, and integrate $f_X(x)$ over $(0.2, 0.6)$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"For $x \in (0, 1)$, $\int_x^1 (x + y)\,dy = x(1 - x) + \frac{1 - x^2}{2} = \frac{1 + 2x - 3x^2}{2}$. "
            r"Integrating over $x \in (0, 1)$ gives $\frac{1}{2}\big[x + x^2 - x^3\big]_0^1 = \frac{1}{2}$, so $c = 2$ and "
            r"$f_X(x) = 1 + 2x - 3x^2$. Therefore:"
            "\n"
            r"$$\mathbb{P}(0.2 < X < 0.6) = \int_{0.2}^{0.6} (1 + 2x - 3x^2)\,dx = \big[x + x^2 - x^3\big]_{0.2}^{0.6} "
            r"= 0.744 - 0.232 = 0.512 = \frac{64}{125}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{64}{125}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v7)}."
        ),
    )

    # 8. trap: joint_kernel, conditional_interval, unit_square, quad_sum (forgetting to renormalize by f_Y(y0))
    def _ans_8() -> float:
        y0, a, b = 0.5, 0.2, 0.8
        # k(x,y) = x^2 + y^2 on [0,1]^2 -> c = 3/2. f_Y(0.5) = (3/2)*(1/3 + 0.25) = (3/2)*(7/12) = 7/8.
        # f_{X|Y}(x|0.5) = (x^2 + 0.25) / (1/3 + 0.25) = 12/7 * (x^2 + 0.25).
        denom = 1.0 / 3.0 + y0**2  # 7/12
        val = ((b**3 / 3.0 + y0**2 * b) - (a**3 / 3.0 + y0**2 * a)) / denom
        num, _ = integrate.quad(lambda x: (x**2 + y0**2) / denom, a, b)
        assert abs(val - num) < 1e-10
        return val

    v8 = _ans_8()
    pb.add(
        8,
        bucket="trap",
        trap_tag="unnormalized_conditional_slice",
        mode_tags=["joint_kernel", "conditional_interval", "unit_square", "quad_sum"],
        params={
            "dgp_mode": "joint_kernel",
            "query_type": "conditional_interval",
            "support_type": "unit_square",
            "kernel_spec": "quad_sum",
            "y0": 0.5,
            "alpha": 0.2,
            "beta": 0.8,
            "eps": 0.02,
        },
        question=(
            r"A continuous pair $(X, Y)$ has joint PDF $f_{X,Y}(x, y) = \frac{3}{2}(x^2 + y^2)$ on $[0, 1]^2$. "
            r"Find the exact conditional probability $\mathbb{P}(0.2 < X < 0.8 \mid Y = 0.5)$."
        ),
        answer_exact="477/875",
        compute_fn=_ans_8,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $(X, Y)$ have joint PDF $f_{X,Y}(x, y) = \frac{3}{2}(x^2 + y^2)$ on $[0, 1]^2$. "
            r"We seek $\mathbb{P}(0.2 < X < 0.8 \mid Y = 0.5)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"A common error is integrating $f_{X,Y}(x, y_0)$ directly without dividing by $f_Y(y_0) = \int_0^1 f_{X,Y}(x, y_0)\,dx$. "
            r"The true conditional PDF is $f_{X \mid Y}(x \mid y_0) = \frac{f_{X,Y}(x, y_0)}{f_Y(y_0)}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"At $y_0 = 0.5$, $\int_0^1 (x^2 + 0.25)\,dx = \frac{1}{3} + \frac{1}{4} = \frac{7}{12}$, so "
            r"$f_{X \mid Y}(x \mid 0.5) = \frac{12}{7}(x^2 + 0.25)$. Integrating from $0.2$ to $0.8$:"
            "\n"
            r"$$\mathbb{P}(0.2 < X < 0.8 \mid Y = 0.5) = \frac{12}{7}\left[\frac{x^3}{3} + \frac{x}{4}\right]_{0.2}^{0.8} "
            r"= \frac{12}{7}\left(\frac{0.512 - 0.008}{3} + \frac{0.6}{4}\right) = \frac{12}{7}(0.168 + 0.15) = \frac{12}{7} \cdot \frac{159}{500} = \frac{477}{875}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{477}{875}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v8)}."
        ),
    )

    # 9. trap: hierarchical_given, marginal_interval, triangle_upper (0<x<y<1), uniform_slice
    def _ans_9() -> float:
        a, b = 0.3, 0.7
        # Y ~ U(0,1), X|Y=y ~ U(0,y) => f_X(x) = -ln(x)
        # int_a^b -ln(x) dx = [x(1 - ln(x))]_a^b
        val = b * (1.0 - math.log(b)) - a * (1.0 - math.log(a))
        num, _ = integrate.quad(lambda x: -math.log(x), a, b)
        assert abs(val - num) < 1e-10
        return val

    v9 = _ans_9()
    pb.add(
        9,
        bucket="trap",
        trap_tag="hierarchical_support_order_reversal",
        mode_tags=["hierarchical_given", "marginal_interval", "triangle_upper", "uniform_slice"],
        params={
            "dgp_mode": "hierarchical_given",
            "query_type": "marginal_interval",
            "support_type": "triangle_upper",
            "kernel_spec": "uniform_slice",
            "alpha": 0.3,
            "beta": 0.7,
        },
        question=(
            r"A random threshold $Y \sim \mathrm{U}(0, 1)$ is drawn first, and then $X \mid \{Y = y\} \sim \mathrm{U}(0, y)$. "
            r"Find the exact unconditional probability $\mathbb{P}(0.3 < X < 0.7)$."
        ),
        answer_exact="0.7*(1 - ln(0.7)) - 0.3*(1 - ln(0.3))",
        compute_fn=_ans_9,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $Y \sim \mathrm{U}(0, 1)$ and $X \mid \{Y = y\} \sim \mathrm{U}(0, y)$, so $0 < x < y < 1$. "
            r"We seek $\mathbb{P}(0.3 < X < 0.7)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"For a fixed $x \in (0, 1)$, the constraint $0 < x < y < 1$ requires $y \in (x, 1)$ (not $(0, x)$), so:"
            "\n"
            r"$$f_X(x) = \int_x^1 \frac{1}{y}\,dy = -\ln x, \qquad 0 < x < 1.$$"
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Integrating $f_X(x) = -\ln x$ over $(0.3, 0.7)$:"
            "\n"
            r"$$\mathbb{P}(0.3 < X < 0.7) = \big[x(1 - \ln x)\big]_{0.3}^{0.7} = 0.7(1 - \ln 0.7) - 0.3(1 - \ln 0.3).$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$0.7(1 - \ln 0.7) - 0.3(1 - \ln 0.3)$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the expression gives {fmt_p(v9)}."
        ),
    )

    # 10. trap: joint_kernel, conditional_interval, exp_wedge, exp_wedge (alpha < |y0|)
    def _ans_10() -> float:
        y0, a, b = -0.6, 0.2, 1.5
        lo = max(a, abs(y0))  # 0.6
        val = 1.0 - math.exp(-(b - lo))
        num, _ = integrate.quad(lambda x: math.exp(-(x - abs(y0))), lo, b)
        assert abs(val - num) < 1e-10
        return val

    v10 = _ans_10()
    pb.add(
        10,
        bucket="trap",
        trap_tag="exp_wedge_shifted_support_bound",
        mode_tags=["joint_kernel", "conditional_interval", "exp_wedge", "exp_wedge"],
        params={
            "dgp_mode": "joint_kernel",
            "query_type": "conditional_interval",
            "support_type": "exp_wedge",
            "kernel_spec": "exp_wedge",
            "y0": -0.6,
            "alpha": 0.2,
            "beta": 1.5,
            "eps": 0.04,
        },
        question=(
            r"A continuous pair $(X, Y)$ has joint PDF $f_{X,Y}(x, y) = \frac{1}{2} e^{-x}$ on the wedge "
            r"$D = \{(x, y) : x > 0,\, |y| < x\}$. Find the exact conditional probability "
            r"$\mathbb{P}(0.2 < X < 1.5 \mid Y = -0.6)$."
        ),
        answer_exact="1 - exp(-0.9)",
        compute_fn=_ans_10,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $(X, Y)$ have joint PDF $f_{X,Y}(x, y) = \frac{1}{2}e^{-x}$ on $\{x > 0, |y| < x\}$. "
            r"We seek $\mathbb{P}(0.2 < X < 1.5 \mid Y = -0.6)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Given $Y = -0.6$, the condition $|y| < x$ restricts $X$ to $x > 0.6$. Since $f_Y(-0.6) = \frac{1}{2}e^{-0.6}$, "
            r"$f_{X \mid Y}(x \mid -0.6) = e^{-(x - 0.6)}$ for $x > 0.6$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Because $X > 0.6$ almost surely given $Y = -0.6$, the lower integration limit is $\max(0.2, 0.6) = 0.6$:"
            "\n"
            r"$$\mathbb{P}(0.2 < X < 1.5 \mid Y = -0.6) = \int_{0.6}^{1.5} e^{-(x - 0.6)}\,dx = 1 - e^{-0.9}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$1 - e^{-0.9}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the expression gives {fmt_p(v10)}."
        ),
    )

    # 11. twin of 001: hierarchical_given, conditional_interval, unit_square, quad_sum
    def _ans_11() -> float:
        y0, a, b = 0.5, 0.3, 0.8
        denom = 3 * y0**2 + 1.0  # 1.75
        val = ((b**3 + 3 * y0**2 * b) - (a**3 + 3 * y0**2 * a)) / denom
        num, _ = integrate.quad(lambda x: 3.0 * (x**2 + y0**2) / denom, a, b)
        assert abs(val - num) < 1e-10
        return val

    v11 = _ans_11()
    pb.add(
        11,
        bucket="twin",
        twin_of="S06-G04-001",
        mode_tags=["hierarchical_given", "conditional_interval", "unit_square", "quad_sum"],
        params={
            "dgp_mode": "hierarchical_given",
            "query_type": "conditional_interval",
            "support_type": "unit_square",
            "kernel_spec": "quad_sum",
            "y0": 0.5,
            "alpha": 0.3,
            "beta": 0.8,
        },
        question=(
            r"In a stress-testing pipeline, ambient humidity $Y \sim \mathrm{U}(0, 1)$ is drawn first, and "
            r"given $Y = y$, normalized voltage drift $X \in (0, 1)$ has conditional PDF "
            r"$f_{X \mid Y}(x \mid y) = \frac{3(x^2 + y^2)}{3y^2 + 1}$. "
            r"Find the exact conditional probability $\mathbb{P}(0.3 < X < 0.8 \mid Y = 0.5)$."
        ),
        answer_exact="172/350 = 86/175",
        compute_fn=_ans_11,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $Y \sim \mathrm{U}(0, 1)$ and $X \mid \{Y = y\}$ have PDF $f_{X \mid Y}(x \mid y) = \frac{3(x^2 + y^2)}{3y^2 + 1}$ "
            r"on $(0, 1)$. We seek $\mathbb{P}(0.3 < X < 0.8 \mid Y = 0.5)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Integrate $f_{X \mid Y}(x \mid 0.5)$ over $(0.3, 0.8)$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"At $y_0 = 0.5$, $3y_0^2 + 1 = 1.75 = \frac{7}{4}$, so $f_{X \mid Y}(x \mid 0.5) = \frac{12}{7}(x^2 + 0.25)$. Integrating:"
            "\n"
            r"$$\mathbb{P}(0.3 < X < 0.8 \mid Y = 0.5) = \frac{12}{7}\left[\frac{x^3}{3} + \frac{x}{4}\right]_{0.3}^{0.8} "
            r"= \frac{12}{7}\left(\frac{0.512 - 0.027}{3} + \frac{0.5}{4}\right) = \frac{12}{7}(0.161667\dots + 0.125) = \frac{12}{7} \cdot \frac{43}{150} = \frac{86}{175}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{86}{175}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v11)}."
        ),
    )

    # 12. twin of 009: hierarchical_given, marginal_interval, triangle_upper, uniform_slice
    def _ans_12() -> float:
        a, b = 0.1, 0.5
        val = b * (1.0 - math.log(b)) - a * (1.0 - math.log(a))
        num, _ = integrate.quad(lambda x: -math.log(x), a, b)
        assert abs(val - num) < 1e-10
        return val

    v12 = _ans_12()
    pb.add(
        12,
        bucket="twin",
        twin_of="S06-G04-009",
        mode_tags=["hierarchical_given", "marginal_interval", "triangle_upper", "uniform_slice"],
        params={
            "dgp_mode": "hierarchical_given",
            "query_type": "marginal_interval",
            "support_type": "triangle_upper",
            "kernel_spec": "uniform_slice",
            "alpha": 0.1,
            "beta": 0.5,
        },
        question=(
            r"A cloud server allocates a random memory cap $Y \sim \mathrm{U}(0, 1)$ GB, and a job then uses "
            r"a uniform amount $X \mid \{Y = y\} \sim \mathrm{U}(0, y)$ GB. "
            r"Find the exact unconditional probability $\mathbb{P}(0.1 < X < 0.5)$."
        ),
        answer_exact="0.5*(1 - ln(0.5)) - 0.1*(1 - ln(0.1))",
        compute_fn=_ans_12,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $Y \sim \mathrm{U}(0, 1)$ and $X \mid \{Y = y\} \sim \mathrm{U}(0, y)$, so $0 < x < y < 1$. "
            r"We seek $\mathbb{P}(0.1 < X < 0.5)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"The marginal PDF of $X$ is $f_X(x) = \int_x^1 \frac{1}{y}\,dy = -\ln x$ for $x \in (0, 1)$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Integrating $-\ln x$ over $(0.1, 0.5)$:"
            "\n"
            r"$$\mathbb{P}(0.1 < X < 0.5) = \big[x(1 - \ln x)\big]_{0.1}^{0.5} = 0.5(1 - \ln 0.5) - 0.1(1 - \ln 0.1).$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$0.5(1 - \ln 0.5) - 0.1(1 - \ln 0.1)$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the expression gives {fmt_p(v12)}."
        ),
    )

    return pb.build_list()


if __name__ == "__main__":
    rows = build()
    print(f"Built {len(rows)} valid records for S06-G04.")
