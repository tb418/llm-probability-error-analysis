"""S06-G03: Continuous Bivariate Joint PDFs over Geometric Regions & Functional Events."""

from __future__ import annotations

import math
from fractions import Fraction
import sys
from pathlib import Path

from scipy import integrate

ROOT = str(Path(__file__).resolve().parents[3])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from templates.author_lib import ProblemBuilder, fmt_p


def build() -> list[dict]:
    pb = ProblemBuilder("S06-G03")

    # 1. baseline: rectangle [0,1]^2, uniform, linear (le): X + Y <= 0.8
    def _ans_1() -> float:
        val = 0.8**2 / 2.0
        num, _ = integrate.dblquad(lambda y, x: 1.0, 0.0, 0.8, 0.0, lambda x: 0.8 - x)
        assert abs(val - num) < 1e-9
        return val

    v1 = _ans_1()
    pb.add(
        1,
        bucket="baseline",
        mode_tags=["rectangle", "uniform", "linear", "le"],
        params={
            "domain_type": "rectangle",
            "a_x": 0.0,
            "b_x": 1.0,
            "a_y": 0.0,
            "b_y": 1.0,
            "kernel_type": "uniform",
            "m_bound": 1.0,
            "event_type": "linear",
            "op_e": "le",
            "c1": 1.0,
            "c2": 1.0,
            "tau": 0.8,
        },
        question=(
            r"Two independent sensors produce readings $X$ and $Y$, each uniformly distributed on $[0, 1]$, "
            r"so $(X, Y)$ has joint PDF $f_{X,Y}(x, y) = 1$ on $[0, 1]^2$. "
            r"Find the exact probability $\mathbb{P}(X + Y \le 0.8)$."
        ),
        answer_exact="8/25",
        compute_fn=_ans_1,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $(X, Y)$ be uniformly distributed on $D = [0, 1]^2$ with $f_{X,Y}(x, y) = 1$. "
            r"We seek $\mathbb{P}(X + Y \le 0.8)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Integrate $f_{X,Y}(x, y) = 1$ over the triangular region $\{(x, y) \in [0, 1]^2 : x + y \le 0.8\}$:"
            "\n"
            r"$$\mathbb{P}(X + Y \le \tau) = \int_0^\tau \int_0^{\tau - x} 1\,dy\,dx = \frac{\tau^2}{2}, \qquad 0 \le \tau \le 1.$$"
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Substituting $\tau = 0.8 = \frac{4}{5}$:"
            "\n"
            r"$$\mathbb{P}(X + Y \le 0.8) = \frac{(4/5)^2}{2} = \frac{16}{50} = \frac{8}{25}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{8}{25}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v1)}."
        ),
    )

    # 2. baseline: triangle_lower (0 <= y <= x <= 1), monomial (x*y), linear (ge): X + Y >= 1
    def _ans_2() -> float:
        norm_num, _ = integrate.dblquad(lambda y, x: x * y, 0.0, 1.0, 0.0, lambda x: x)
        assert abs(norm_num - 1.0 / 8.0) < 1e-9
        ev_num, _ = integrate.dblquad(lambda y, x: 8.0 * x * y, 0.5, 1.0, lambda x: 1.0 - x, lambda x: x)
        val = 5.0 / 6.0
        assert abs(val - ev_num) < 1e-9
        return val

    v2 = _ans_2()
    pb.add(
        2,
        bucket="baseline",
        mode_tags=["triangle_lower", "monomial", "linear", "ge"],
        params={
            "domain_type": "triangle_lower",
            "a_x": 0.0,
            "b_x": 1.0,
            "a_y": 0.0,
            "b_y": 1.0,
            "kernel_type": "monomial",
            "p1": 1,
            "p2": 1,
            "m_bound": 1.0,
            "event_type": "linear",
            "op_e": "ge",
            "c1": 1.0,
            "c2": 1.0,
            "tau": 1.0,
        },
        question=(
            r"A continuous pair $(X, Y)$ is supported on the triangle $D = \{(x, y) : 0 \le y \le x \le 1\}$ "
            r"with joint PDF $f_{X,Y}(x, y) = c\,xy$ for $(x, y) \in D$, where $c > 0$ is a normalizing constant. "
            r"Find the exact probability $\mathbb{P}(X + Y \ge 1)$."
        ),
        answer_exact="5/6",
        compute_fn=_ans_2,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $(X, Y)$ have joint PDF $f_{X,Y}(x, y) = c\,xy$ on $D = \{0 \le y \le x \le 1\}$. "
            r"We seek $\mathbb{P}(X + Y \ge 1)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Determine $c = \left(\iint_D xy\,dy\,dx\right)^{-1}$, then integrate $f_{X,Y}(x,y)$ over "
            r"$D \cap \{x + y \ge 1\} = \{(x, y) : \frac{1}{2} \le x \le 1,\; 1 - x \le y \le x\}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"First, normalize:"
            "\n"
            r"$$\int_0^1 \int_0^x xy\,dy\,dx = \int_0^1 \frac{x^3}{2}\,dx = \frac{1}{8} \implies c = 8.$$"
            "\n"
            r"Next, integrate over $D \cap \{x + y \ge 1\}$:"
            "\n"
            r"$$\mathbb{P}(X + Y \ge 1) = 8 \int_{1/2}^1 \int_{1-x}^x xy\,dy\,dx "
            r"= 4 \int_{1/2}^1 x\big(x^2 - (1-x)^2\big)\,dx = 4 \int_{1/2}^1 (2x^2 - x)\,dx.$$"
            "\n"
            r"Evaluating gives $4\left[\frac{2}{3}x^3 - \frac{1}{2}x^2\right]_{1/2}^1 = "
            r"4\left(\frac{1}{6} - \left(\frac{1}{12} - \frac{1}{8}\right)\right) = 4 \cdot \frac{5}{24} = \frac{5}{6}$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{5}{6}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v2)}."
        ),
    )

    # 3. edge_mode: triangle_sum (x>0, y>0, x+y<2), sum_power (x+y), rectangle (X <= 1, Y <= 0.8)
    def _ans_3() -> float:
        norm_num, _ = integrate.dblquad(lambda y, x: x + y, 0.0, 2.0, 0.0, lambda x: 2.0 - x)
        # int_0^2 int_0^{2-x} (x+y) dy dx = int_0^2 (x(2-x) + (2-x)^2/2) dx = int_0^2 (2 - x^2/2) dx = 4 - 4/3 = 8/3
        assert abs(norm_num - 8.0 / 3.0) < 1e-9
        c = 3.0 / 8.0
        # On [0,1] x [0,0.8], x+y <= 1.8 < 2, so the whole rectangle [0,1]x[0,0.8] lies inside x+y < 2!
        ev_num, _ = integrate.dblquad(lambda y, x: c * (x + y), 0.0, 1.0, 0.0, 0.8)
        # c * int_0^1 int_0^{0.8} (x+y) dy dx = (3/8) * (0.8 * 0.5 + 1 * 0.32) = (3/8) * 0.72 = 0.27 = 27/100
        val = 27.0 / 100.0
        assert abs(val - ev_num) < 1e-9
        return val

    v3 = _ans_3()
    pb.add(
        3,
        bucket="edge_mode",
        mode_tags=["triangle_sum", "sum_power", "rectangle"],
        params={
            "domain_type": "triangle_sum",
            "a_x": 0.0,
            "b_x": 2.0,
            "a_y": 0.0,
            "b_y": 2.0,
            "length": 2.0,
            "kernel_type": "sum_power",
            "p1": 1,
            "p2": 1,
            "m_bound": 2.0,
            "event_type": "rectangle",
            "x0": 1.0,
            "y0": 0.8,
        },
        question=(
            r"A continuous pair $(X, Y)$ has support on the simplex $D = \{(x, y) : x > 0,\, y > 0,\, x + y < 2\}$ "
            r"with joint PDF $f_{X,Y}(x, y) = c(x + y)$ for $(x, y) \in D$, where $c > 0$ is a normalizing constant. "
            r"Find the exact probability $\mathbb{P}(X \le 1,\, Y \le 0.8)$."
        ),
        answer_exact="27/100",
        compute_fn=_ans_3,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $(X, Y)$ have joint PDF $f_{X,Y}(x, y) = c(x + y)$ on $D = \{x > 0, y > 0, x + y < 2\}$. "
            r"We seek $\mathbb{P}(X \le 1,\, Y \le 0.8)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Find $c$ by integrating $x + y$ over $D$, then integrate $c(x + y)$ over $D \cap ([0, 1] \times [0, 0.8])$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"For normalization:"
            "\n"
            r"$$\int_0^2 \int_0^{2-x} (x + y)\,dy\,dx = \int_0^2 \left[xy + \frac{y^2}{2}\right]_0^{2-x} dx "
            r"= \int_0^2 \left(2 - \frac{x^2}{2}\right)dx = 4 - \frac{4}{3} = \frac{8}{3} \implies c = \frac{3}{8}.$$"
            "\n"
            r"Since $1 + 0.8 = 1.8 < 2$, the entire rectangle $[0, 1] \times [0, 0.8]$ lies inside $D$. Thus:"
            "\n"
            r"$$\mathbb{P}(X \le 1,\, Y \le 0.8) = \frac{3}{8} \int_0^1 \int_0^{0.8} (x + y)\,dy\,dx "
            r"= \frac{3}{8}\left(0.8 \cdot \frac{1}{2} + 1 \cdot \frac{0.64}{2}\right) = \frac{3}{8} \cdot 0.72 = \frac{27}{100}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{27}{100}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v3)}."
        ),
    )

    # 4. edge_mode: diamond (|x|+|y|<=2), uniform, radial (le): X^2 + Y^2 <= 1
    def _ans_4() -> float:
        val = math.pi / 8.0
        ev_num, _ = integrate.dblquad(
            lambda y, x: 1.0 / 8.0, -1.0, 1.0, lambda x: -math.sqrt(1 - x * x), lambda x: math.sqrt(1 - x * x)
        )
        assert abs(val - ev_num) < 1e-7
        return val

    v4 = _ans_4()
    pb.add(
        4,
        bucket="edge_mode",
        mode_tags=["diamond", "uniform", "radial", "le"],
        params={
            "domain_type": "diamond",
            "a_x": -2.0,
            "b_x": 2.0,
            "a_y": -2.0,
            "b_y": 2.0,
            "radius": 2.0,
            "kernel_type": "uniform",
            "m_bound": 1.0,
            "event_type": "radial",
            "op_e": "le",
            "r0": 1.0,
        },
        question=(
            r"A point $(X, Y)$ is chosen uniformly at random from the diamond region "
            r"$D = \{(x, y) : |x| + |y| \le 2\}$. Find the exact probability that it falls inside "
            r"the unit disk $X^2 + Y^2 \le 1$."
        ),
        answer_exact="pi/8",
        compute_fn=_ans_4,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $(X, Y)$ be uniformly distributed on $D = \{(x, y) : |x| + |y| \le 2\}$. "
            r"We seek $\mathbb{P}(X^2 + Y^2 \le 1)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"For a uniform distribution on $D$, $\mathbb{P}(E) = \frac{\mathrm{Area}(D \cap E)}{\mathrm{Area}(D)}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"The diamond $|x| + |y| \le 2$ is a square of side $2\sqrt{2}$ (diagonals of length $4$), so "
            r"$\mathrm{Area}(D) = \frac{1}{2}(4)(4) = 8$. "
            r"For any point in the unit disk $x^2 + y^2 \le 1$, Cauchy–Schwarz gives $|x| + |y| \le \sqrt{2(x^2+y^2)} \le \sqrt{2} < 2$, "
            r"so the unit disk lies completely inside $D$ and has area $\pi (1)^2 = \pi$. Hence:"
            "\n"
            r"$$\mathbb{P}(X^2 + Y^2 \le 1) = \frac{\pi}{8}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{\pi}{8}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating $\\pi/8$ gives {fmt_p(v4)}."
        ),
    )

    # 5. edge_mode: disk (x^2+y^2<=4), sum_power (x^2+y^2), radial (le): X^2+Y^2 <= 1.5^2
    def _ans_5() -> float:
        val = (1.5 / 2.0) ** 4  # 81/256
        norm_num, _ = integrate.dblquad(
            lambda y, x: x * x + y * y, -2.0, 2.0, lambda x: -math.sqrt(4 - x * x), lambda x: math.sqrt(4 - x * x)
        )
        assert abs(norm_num - 8.0 * math.pi) < 1e-6
        ev_num, _ = integrate.dblquad(
            lambda y, x: (x * x + y * y) / (8.0 * math.pi),
            -1.5,
            1.5,
            lambda x: -math.sqrt(2.25 - x * x),
            lambda x: math.sqrt(2.25 - x * x),
        )
        assert abs(val - ev_num) < 1e-6
        return val

    v5 = _ans_5()
    pb.add(
        5,
        bucket="edge_mode",
        mode_tags=["disk", "sum_power", "radial", "le"],
        params={
            "domain_type": "disk",
            "a_x": -2.0,
            "b_x": 2.0,
            "a_y": -2.0,
            "b_y": 2.0,
            "radius": 2.0,
            "kernel_type": "sum_power",
            "p1": 2,
            "p2": 2,
            "m_bound": 4.0,
            "event_type": "radial",
            "op_e": "le",
            "r0": 1.5,
        },
        question=(
            r"A random pair $(X, Y)$ is supported on the disk $D = \{(x, y) : x^2 + y^2 \le 4\}$ "
            r"with joint PDF $f_{X,Y}(x, y) = c(x^2 + y^2)$ for $(x, y) \in D$, where $c > 0$ is a normalizing constant. "
            r"Find the exact probability $\mathbb{P}(X^2 + Y^2 \le 2.25)$."
        ),
        answer_exact="81/256",
        compute_fn=_ans_5,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $(X, Y)$ have joint PDF $f_{X,Y}(x, y) = c(x^2 + y^2)$ on $D = \{x^2 + y^2 \le 4\}$. "
            r"We seek $\mathbb{P}(X^2 + Y^2 \le (1.5)^2)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Convert to polar coordinates $x = r\cos\theta$, $y = r\sin\theta$ with $dx\,dy = r\,dr\,d\theta$ and $x^2 + y^2 = r^2$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Normalizing over $r \in [0, 2]$, $\theta \in [0, 2\pi)$:"
            "\n"
            r"$$\int_0^{2\pi} \int_0^2 r^2 \cdot r\,dr\,d\theta = 2\pi \left[\frac{r^4}{4}\right]_0^2 = 8\pi \implies c = \frac{1}{8\pi}.$$"
            "\n"
            r"Integrating over $r \in [0, 1.5]$:"
            "\n"
            r"$$\mathbb{P}(X^2 + Y^2 \le 2.25) = \frac{1}{8\pi} \int_0^{2\pi} \int_0^{1.5} r^3\,dr\,d\theta "
            r"= \frac{2\pi}{8\pi} \cdot \frac{(3/2)^4}{4} = \left(\frac{3}{4}\right)^4 = \frac{81}{256}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{81}{256}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v5)}."
        ),
    )

    # 6. edge_mode: rectangle [0, pi/2]^2, sin_sum, linear (le): X + Y <= pi/3
    def _ans_6() -> float:
        norm_num, _ = integrate.dblquad(
            lambda y, x: math.sin(x + y), 0.0, math.pi / 2.0, 0.0, math.pi / 2.0
        )
        assert abs(norm_num - 2.0) < 1e-9
        val = math.sqrt(3.0) / 4.0 - math.pi / 12.0
        ev_num, _ = integrate.dblquad(
            lambda y, x: 0.5 * math.sin(x + y), 0.0, math.pi / 3.0, 0.0, lambda x: math.pi / 3.0 - x
        )
        assert abs(val - ev_num) < 1e-9
        return val

    v6 = _ans_6()
    pb.add(
        6,
        bucket="edge_mode",
        mode_tags=["rectangle", "sin_sum", "linear", "le"],
        params={
            "domain_type": "rectangle",
            "a_x": 0.0,
            "b_x": math.pi / 2.0,
            "a_y": 0.0,
            "b_y": math.pi / 2.0,
            "kernel_type": "sin_sum",
            "m_bound": 1.0,
            "event_type": "linear",
            "op_e": "le",
            "c1": 1.0,
            "c2": 1.0,
            "tau": math.pi / 3.0,
        },
        question=(
            r"A continuous bivariate pair $(X, Y)$ is supported on the square $D = [0, \pi/2] \times [0, \pi/2]$ "
            r"with joint PDF $f_{X,Y}(x, y) = c\sin(x + y)$ for $(x, y) \in D$, where $c > 0$ is a normalizing constant. "
            r"Find the exact probability $\mathbb{P}(X + Y \le \pi/3)$."
        ),
        answer_exact="sqrt(3)/4 - pi/12",
        compute_fn=_ans_6,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $(X, Y)$ have joint PDF $f_{X,Y}(x, y) = c\sin(x + y)$ on $D = [0, \pi/2]^2$. "
            r"We seek $\mathbb{P}(X + Y \le \pi/3)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Find $c$ by integrating $\sin(x + y)$ over $[0, \pi/2]^2$, then integrate $c\sin(x + y)$ over "
            r"$0 \le x \le \pi/3$, $0 \le y \le \pi/3 - x$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"First, normalize:"
            "\n"
            r"$$\int_0^{\pi/2}\int_0^{\pi/2} \sin(x+y)\,dy\,dx = \int_0^{\pi/2} \big(\cos x - \cos(x+\pi/2)\big)\,dx "
            r"= \int_0^{\pi/2} (\cos x + \sin x)\,dx = 2 \implies c = \frac{1}{2}.$$"
            "\n"
            r"Now integrate over $\{x + y \le \pi/3\}$:"
            "\n"
            r"$$\mathbb{P}(X + Y \le \pi/3) = \frac{1}{2} \int_0^{\pi/3} \int_0^{\pi/3 - x} \sin(x+y)\,dy\,dx "
            r"= \frac{1}{2} \int_0^{\pi/3} \big(\cos x - \cos(\pi/3)\big)\,dx.$$"
            "\n"
            r"Since $\cos(\pi/3) = \frac{1}{2}$ and $\sin(\pi/3) = \frac{\sqrt{3}}{2}$, this gives:"
            "\n"
            r"$$\frac{1}{2}\left(\sin(\pi/3) - \frac{\pi}{6}\right) = \frac{\sqrt{3}}{4} - \frac{\pi}{12}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{\sqrt{3}}{4} - \frac{\pi}{12}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the expression gives {fmt_p(v6)}."
        ),
    )

    # 7. edge_mode: stick_pair (L=10), uniform, piece_diff (tau=3)
    def _ans_7() -> float:
        return 3.0 / 10.0

    v7 = _ans_7()
    pb.add(
        7,
        bucket="edge_mode",
        mode_tags=["stick_pair", "uniform", "piece_diff", "le"],
        params={
            "domain_type": "stick_pair",
            "length": 10.0,
            "kernel_type": "uniform",
            "event_type": "piece_diff",
            "op_e": "le",
            "tau": 3.0,
        },
        question=(
            r"A rod of length $L = 10$ is broken at a point $X \sim \mathrm{U}(0, 10)$, producing two pieces "
            r"of lengths $X$ and $Y = 10 - X$. Find the exact probability that the two piece lengths differ "
            r"by at most $3$, i.e., $\mathbb{P}(|X - Y| \le 3)$."
        ),
        answer_exact="3/10",
        compute_fn=_ans_7,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X \sim \mathrm{U}(0, 10)$ and $Y = 10 - X$. We seek $\mathbb{P}(|X - Y| \le 3)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Express $|X - Y|$ in terms of $X$ alone: $|X - (10 - X)| = |2X - 10| \le 3$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Solving $|2X - 10| \le 3$ gives $-3 \le 2X - 10 \le 3$, or $3.5 \le X \le 6.5$. "
            r"Since $X \sim \mathrm{U}(0, 10)$, the probability is:"
            "\n"
            r"$$\mathbb{P}(3.5 \le X \le 6.5) = \frac{6.5 - 3.5}{10} = \frac{3}{10}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{3}{10}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v7)}."
        ),
    )

    # 8. trap: rectangle [0,1]^2, copula_mix (theta=0.8), product (le, tau=0.25)
    # FGM copula: f(x,y) = 1 + theta*(2x-1)*(2y-1)
    # Marginals are U(0,1), yet X and Y are dependent!
    def _ans_8() -> float:
        theta = 0.8
        # Integral over xy <= tau: tau + int_tau^1 (tau/x) dx for the 1 term = tau*(1 - ln(tau)).
        # For (2x-1)(2y-1) term:
        # int_0^tau (2x-1) [int_0^1 (2y-1) dy] dx + int_tau^1 (2x-1) [int_0^{tau/x} (2y-1) dy] dx
        # First part = 0 since int_0^1 (2y-1) dy = 0!
        # Second part: int_0^{tau/x} (2y-1) dy = (tau/x)^2 - (tau/x).
        # Integrate (2x-1)*(tau^2/x^2 - tau/x) from tau to 1:
        # = int_tau^1 (2 tau^2 / x - tau^2 / x^2 - 2 tau + tau / x) dx
        # = (2 tau^2 + tau) (-ln tau) - tau^2 (1/tau - 1) - 2 tau (1 - tau)
        # = -(2 tau^2 + tau) ln(tau) - tau + tau^2 - 2 tau + 2 tau^2
        # = 3 tau^2 - 3 tau - tau(1 + 2 tau) ln(tau).
        tau = 0.25
        indep_part = tau * (1.0 - math.log(tau))
        corr_part = 3 * tau**2 - 3 * tau - tau * (1 + 2 * tau) * math.log(tau)
        val = indep_part + theta * corr_part
        ev_num, _ = integrate.dblquad(
            lambda y, x: 1.0 + theta * (2 * x - 1) * (2 * y - 1),
            0.0,
            1.0,
            0.0,
            lambda x: 1.0 if x <= tau else tau / x,
        )
        assert abs(val - ev_num) < 1e-8
        return val

    v8 = _ans_8()
    pb.add(
        8,
        bucket="trap",
        trap_tag="copula_dependence_ignored",
        mode_tags=["rectangle", "copula_mix", "product", "le"],
        params={
            "domain_type": "rectangle",
            "a_x": 0.0,
            "b_x": 1.0,
            "a_y": 0.0,
            "b_y": 1.0,
            "kernel_type": "copula_mix",
            "theta": 0.8,
            "m_bound": 1.8,
            "event_type": "product",
            "op_e": "le",
            "tau": 0.25,
        },
        question=(
            r"A continuous pair $(X, Y)$ on $[0, 1]^2$ has joint PDF "
            r"$f_{X,Y}(x, y) = 1 + 0.8(2x - 1)(2y - 1)$ for $(x, y) \in [0, 1]^2$. "
            r"Find the exact probability $\mathbb{P}(XY \le 1/4)$."
        ),
        answer_exact="1/4*(1 + ln(4)) + 0.8*(-9/16 + 3/8*ln(4)) = -1/5 + (11/20)*ln(4)",
        compute_fn=_ans_8,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $(X, Y)$ have the Farlie–Gumbel–Morgenstern joint PDF "
            r"$f_{X,Y}(x, y) = 1 + \theta(2x - 1)(2y - 1)$ on $[0, 1]^2$ with $\theta = 0.8$. "
            r"Although both marginals are $\mathrm{U}(0, 1)$, $X$ and $Y$ are NOT independent. We seek $\mathbb{P}(XY \le 1/4)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Integrate $f_{X,Y}(x, y)$ over $\{xy \le \tau\}$ for $\tau = 1/4$: for $x \in [0, \tau]$, $y \in [0, 1]$; "
            r"for $x \in [\tau, 1]$, $y \in [0, \tau/x]$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Splitting the integral into the constant term $1$ and the $\theta$-term:"
            "\n"
            r"- Constant term: $\tau + \int_\tau^1 \frac{\tau}{x}\,dx = \tau(1 - \ln \tau) = \frac{1 + \ln 4}{4}$."
            "\n"
            r"- Coupling term: since $\int_0^1 (2y - 1)\,dy = 0$, the strip $x \in [0, \tau]$ contributes $0$. "
            r"For $x \in [\tau, 1]$, $\int_0^{\tau/x}(2y - 1)\,dy = \frac{\tau^2}{x^2} - \frac{\tau}{x}$, so:"
            "\n"
            r"$$\int_\tau^1 (2x - 1)\left(\frac{\tau^2}{x^2} - \frac{\tau}{x}\right)dx "
            r"= 3\tau^2 - 3\tau - \tau(1 + 2\tau)\ln\tau = -\frac{9}{16} + \frac{3}{8}\ln 4.$$"
            "\n"
            r"Combining with $\theta = \frac{4}{5}$ gives $\frac{1 + \ln 4}{4} + \frac{4}{5}\left(-\frac{9}{16} + \frac{3}{8}\ln 4\right) "
            r"= -\frac{1}{5} + \frac{11}{20}\ln 4$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$-\frac{1}{5} + \frac{11}{20}\ln 4$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the expression gives {fmt_p(v8)}."
        ),
    )

    # 9. trap: rectangle [0,1]^2, uniform, closer_to_partner: |X - Y| < X
    def _ans_9() -> float:
        val = 0.75
        ev_num, _ = integrate.dblquad(lambda y, x: 1.0, 0.0, 1.0, 0.0, lambda x: min(1.0, 2.0 * x))
        assert abs(val - ev_num) < 1e-9
        return val

    v9 = _ans_9()
    pb.add(
        9,
        bucket="trap",
        trap_tag="closer_to_partner_asymmetric_wedge",
        mode_tags=["rectangle", "uniform", "closer_to_partner"],
        params={
            "domain_type": "rectangle",
            "a_x": 0.0,
            "b_x": 1.0,
            "a_y": 0.0,
            "b_y": 1.0,
            "kernel_type": "uniform",
            "m_bound": 1.0,
            "event_type": "closer_to_partner",
        },
        question=(
            r"Two drones land at independent uniform positions $X \sim \mathrm{U}(0, 1)$ and $Y \sim \mathrm{U}(0, 1)$ "
            r"along a $1$-km runway $[0, 1]$. Find the exact probability that the second drone lands closer to the "
            r"first drone than the first drone is to the origin $0$, i.e., $\mathbb{P}(|X - Y| < X)$."
        ),
        answer_exact="3/4",
        compute_fn=_ans_9,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X, Y \stackrel{\text{i.i.d.}}{\sim} \mathrm{U}(0, 1)$, so $(X, Y)$ is uniform on $[0, 1]^2$. "
            r"We seek $\mathbb{P}(|X - Y| < X)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"For $X > 0$, $|X - Y| < X \iff -X < Y - X < X \iff 0 < Y < 2X$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"The complement inside $[0, 1]^2$ is the triangle $\{Y \ge 2X,\; 0 \le X \le \frac{1}{2},\; Y \le 1\}$, "
            r"which has base $\frac{1}{2}$ and height $1$, hence area $\frac{1}{2} \cdot \frac{1}{2} \cdot 1 = \frac{1}{4}$. "
            r"Therefore:"
            "\n"
            r"$$\mathbb{P}(|X - Y| < X) = 1 - \frac{1}{4} = \frac{3}{4}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{3}{4}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v9)}."
        ),
    )

    # 10. trap: rectangle [0,1]^2, uniform, wallet_payoff (w=0.4)
    def _ans_10() -> float:
        w = 0.4
        val = (1.0 - w**2) / 2.0
        ev_num, _ = integrate.dblquad(lambda y, x: 1.0, 0.0, 1.0, lambda x: max(x, w), 1.0)
        assert abs(val - ev_num) < 1e-9
        return val

    v10 = _ans_10()
    pb.add(
        10,
        bucket="trap",
        trap_tag="wallet_payoff_asymmetric_win",
        mode_tags=["rectangle", "uniform", "wallet_payoff"],
        params={
            "domain_type": "rectangle",
            "a_x": 0.0,
            "b_x": 1.0,
            "a_y": 0.0,
            "b_y": 1.0,
            "kernel_type": "uniform",
            "m_bound": 1.0,
            "event_type": "wallet_payoff",
            "w": 0.4,
        },
        question=(
            r"Players A and B receive independent uniform amounts $X \sim \mathrm{U}(0, 1)$ and $Y \sim \mathrm{U}(0, 1)$ "
            r"in a sealed-wallet game: the player with the smaller amount wins the other player's amount "
            r"(so Player A's net payoff is $W_A = Y\mathbf{1}_{\{X < Y\}} - X\mathbf{1}_{\{X \ge Y\}}$). "
            r"Find the exact probability $\mathbb{P}(W_A > 0.4)$."
        ),
        answer_exact="21/50",
        compute_fn=_ans_10,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $(X, Y)$ be uniform on $[0, 1]^2$. Since $W_A \le 0$ whenever $X \ge Y$, the event $\{W_A > 0.4\}$ "
            r"is $\{X < Y \text{ and } Y > 0.4\}$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Integrate $f_{X,Y}(x, y) = 1$ over $\{(x, y) \in [0, 1]^2 : 0 \le x < y,\; y > w\}$:"
            "\n"
            r"$$\mathbb{P}(W_A > w) = \int_w^1 \int_0^y 1\,dx\,dy = \frac{1 - w^2}{2}.$$"
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Substituting $w = 0.4 = \frac{2}{5}$:"
            "\n"
            r"$$\mathbb{P}(W_A > 0.4) = \frac{1 - 0.16}{2} = \frac{0.84}{2} = 0.42 = \frac{21}{50}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{21}{50}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v10)}."
        ),
    )

    # 11. twin of 002: triangle_lower (0 <= y <= x <= 2), monomial (x^2 y), linear (ge): X + Y >= 2
    def _ans_11() -> float:
        norm_num, _ = integrate.dblquad(lambda y, x: (x**2) * y, 0.0, 2.0, 0.0, lambda x: x)
        # int_0^2 x^2 * (x^2/2) dx = (1/2) * 32/5 = 16/5 => c = 5/16
        assert abs(norm_num - 16.0 / 5.0) < 1e-9
        c = 5.0 / 16.0
        ev_num, _ = integrate.dblquad(
            lambda y, x: c * (x**2) * y, 1.0, 2.0, lambda x: 2.0 - x, lambda x: x
        )
        # int_1^2 x^2 * (x^2 - (2-x)^2)/2 dx = 0.5 * int_1^2 x^2 (4x - 4) dx = 2 * int_1^2 (x^3 - x^2) dx
        # = 2 * ([x^4/4 - x^3/3]_1^2) = 2 * ((4 - 8/3) - (1/4 - 1/3)) = 2 * (4/3 + 1/12) = 2 * 17/12 = 17/6
        # Multiply by c = 5/16: 85/96
        val = 85.0 / 96.0
        assert abs(val - ev_num) < 1e-9
        return val

    v11 = _ans_11()
    pb.add(
        11,
        bucket="twin",
        twin_of="S06-G03-002",
        mode_tags=["triangle_lower", "monomial", "linear", "ge"],
        params={
            "domain_type": "triangle_lower",
            "a_x": 0.0,
            "b_x": 2.0,
            "a_y": 0.0,
            "b_y": 2.0,
            "kernel_type": "monomial",
            "p1": 2,
            "p2": 1,
            "m_bound": 8.0,
            "event_type": "linear",
            "op_e": "ge",
            "c1": 1.0,
            "c2": 1.0,
            "tau": 2.0,
        },
        question=(
            r"In a hydraulic stress model, peak load $X$ and sustained load $Y$ are supported on "
            r"$D = \{(x, y) : 0 \le y \le x \le 2\}$ with joint PDF $f_{X,Y}(x, y) = c\,x^2 y$ for $(x, y) \in D$, "
            r"where $c > 0$ is a normalizing constant. Find the exact probability $\mathbb{P}(X + Y \ge 2)$."
        ),
        answer_exact="85/96",
        compute_fn=_ans_11,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $(X, Y)$ have joint PDF $f_{X,Y}(x, y) = c\,x^2 y$ on $D = \{0 \le y \le x \le 2\}$. "
            r"We seek $\mathbb{P}(X + Y \ge 2)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Normalize $f_{X,Y}$ over $D$, then integrate over $D \cap \{x + y \ge 2\} = \{1 \le x \le 2,\; 2 - x \le y \le x\}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"For normalization:"
            "\n"
            r"$$\int_0^2 \int_0^x x^2 y\,dy\,dx = \int_0^2 \frac{x^4}{2}\,dx = \frac{16}{5} \implies c = \frac{5}{16}.$$"
            "\n"
            r"Integrating over $\{1 \le x \le 2,\; 2 - x \le y \le x\}$:"
            "\n"
            r"$$\mathbb{P}(X + Y \ge 2) = \frac{5}{16} \int_1^2 \frac{x^2}{2}\big(x^2 - (2-x)^2\big)\,dx "
            r"= \frac{5}{8} \int_1^2 (x^3 - x^2)\,dx = \frac{5}{8}\left(\frac{4}{3} + \frac{1}{12}\right) = \frac{5}{8} \cdot \frac{17}{12} = \frac{85}{96}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{85}{96}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v11)}."
        ),
    )

    # 12. twin of 009: rectangle [0, 4]^2, uniform, closer_to_partner
    def _ans_12() -> float:
        val = 0.75
        ev_num, _ = integrate.dblquad(lambda y, x: 1.0 / 16.0, 0.0, 4.0, 0.0, lambda x: min(4.0, 2.0 * x))
        assert abs(val - ev_num) < 1e-9
        return val

    v12 = _ans_12()
    pb.add(
        12,
        bucket="twin",
        twin_of="S06-G03-009",
        mode_tags=["rectangle", "uniform", "closer_to_partner"],
        params={
            "domain_type": "rectangle",
            "a_x": 0.0,
            "b_x": 4.0,
            "a_y": 0.0,
            "b_y": 4.0,
            "kernel_type": "uniform",
            "m_bound": 1.0,
            "event_type": "closer_to_partner",
        },
        question=(
            r"Two hikers start at milepost $0$ and independently choose uniform rest stops "
            r"$X \sim \mathrm{U}(0, 4)$ and $Y \sim \mathrm{U}(0, 4)$ along a $4$-mile trail. "
            r"Find the exact probability that the distance between them $|X - Y|$ is strictly less than $X$, "
            r"i.e., $\mathbb{P}(|X - Y| < X)$."
        ),
        answer_exact="3/4",
        compute_fn=_ans_12,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $(X, Y)$ be uniform on $[0, 4]^2$. We seek $\mathbb{P}(|X - Y| < X)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Since $X > 0$ almost surely, $|X - Y| < X \iff 0 < Y < 2X$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"In $[0, 4]^2$, the complement $\{Y \ge 2X\}$ is the triangle with vertices $(0, 0), (0, 4), (2, 4)$, "
            r"which has area $\frac{1}{2} \cdot 2 \cdot 4 = 4$ out of total area $16$. Thus:"
            "\n"
            r"$$\mathbb{P}(|X - Y| < X) = 1 - \frac{4}{16} = \frac{3}{4}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{3}{4}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v12)}."
        ),
    )

    return pb.build_list()


if __name__ == "__main__":
    rows = build()
    print(f"Built {len(rows)} valid records for S06-G03.")
