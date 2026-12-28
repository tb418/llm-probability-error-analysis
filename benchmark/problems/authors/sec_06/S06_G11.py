"""S06-G11: Bivariate Jacobian Transformations — Linear & Sum-Ratio Families."""

from __future__ import annotations

import math
import sys
from pathlib import Path

from scipy import integrate
from scipy.stats import beta, gamma

ROOT = str(Path(__file__).resolve().parents[3])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from templates.author_lib import ProblemBuilder, fmt_p


def build() -> list[dict]:
    pb = ProblemBuilder("S06-G11")

    # 1. baseline: sum_ratio, Gamma (r1=1, r2=1, alpha=1, u in [0,2], v in [0.2,0.7])
    def _ans_1() -> float:
        fu = 1.0 - (1.0 + 2.0) * math.exp(-2.0)
        fv = 0.7 - 0.2
        val = fu * fv
        num, _ = integrate.dblquad(
            lambda v, u: u * math.exp(-u), 0.0, 2.0, 0.2, 0.7
        )
        assert abs(val - num) < 1e-8
        return val

    v1 = _ans_1()
    pb.add(
        1,
        bucket="baseline",
        mode_tags=["sum_ratio", "Gamma"],
        params={
            "transform_mode": "sum_ratio",
            "source_dist": "Gamma",
            "r1": 1,
            "r2": 1,
            "alpha": 1.0,
            "u1": 0.0,
            "u2": 2.0,
            "v1": 0.2,
            "v2": 0.7,
        },
        question=(
            r"Let $X \sim \Gamma(1, 1) = \mathrm{Exp}(1)$ and $Y \sim \Gamma(1, 1) = \mathrm{Exp}(1)$ be independent "
            r"(rate $\alpha = 1$, mean $1$). Define $U = X + Y$ and $V = \frac{X}{X + Y}$. "
            r"Using the bivariate Jacobian transformation, find $\mathbb{P}(0 \le U \le 2,\, 0.2 \le V \le 0.7)$."
        ),
        answer_exact="(1 - 3*exp(-2)) / 2",
        compute_fn=_ans_1,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X, Y \stackrel{\text{i.i.d.}}{\sim} \mathrm{Exp}(1)$ on $(0, \infty)^2$ with $f_{X,Y}(x, y) = e^{-(x+y)}$. "
            r"Let $U = X + Y$ and $V = \frac{X}{X + Y}$. We seek $\mathbb{P}(0 \le U \le 2,\, 0.2 \le V \le 0.7)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By the bivariate Jacobian transformation formula, $f_{U,V}(u, v) = f_{X,Y}\big(x(u,v), y(u,v)\big) \left|\det \frac{\partial(x,y)}{\partial(u,v)}\right|$ on $S_{U,V}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Inverting $u = x + y, v = \frac{x}{x+y}$ gives the inverse map $x(u, v) = uv$, $y(u, v) = u(1 - v)$, "
            r"mapping $(0, \infty)^2$ bijectively onto $S_{U,V} = (0, \infty) \times (0, 1)$. The Jacobian determinant is:"
            "\n"
            r"$$\det\frac{\partial(x,y)}{\partial(u,v)} = \det\begin{pmatrix} v & u \\ 1 - v & -u \end{pmatrix} = -uv - u(1-v) = -u \implies \left|\det J\right| = u.$$"
            "\n"
            r"Hence $f_{U,V}(u, v) = u e^{-u}$ on $(0, \infty) \times (0, 1)$, so $U \sim \Gamma(2, 1)$ and $V \sim \mathrm{U}(0, 1)$ are independent. "
            r"Integrating over $[0, 2] \times [0.2, 0.7]$:"
            "\n"
            r"$$\mathbb{P}(0 \le U \le 2,\, 0.2 \le V \le 0.7) = \left(\int_0^2 u e^{-u}\,du\right)\left(\int_{0.2}^{0.7} 1\,dv\right) = (1 - 3e^{-2})(0.5) = \frac{1 - 3e^{-2}}{2}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{1 - 3e^{-2}}{2}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the expression gives {fmt_p(v1)}."
        ),
    )

    # 2. edge_mode: sum_ratio, Gamma (r1=2, r2=1, alpha=2, u in [0.5, 2.0], v in [0.3, 0.8])
    def _ans_2() -> float:
        fu = float(gamma.cdf(2.0, a=3, scale=0.5) - gamma.cdf(0.5, a=3, scale=0.5))
        fv = 0.8**2 - 0.3**2  # 0.64 - 0.09 = 0.55
        val = fu * fv
        num, _ = integrate.dblquad(
            lambda v, u: (4.0 * u**2 * math.exp(-2.0 * u)) * (2.0 * v), 0.5, 2.0, 0.3, 0.8
        )
        assert abs(val - num) < 1e-8
        return val

    v2 = _ans_2()
    pb.add(
        2,
        bucket="edge_mode",
        mode_tags=["sum_ratio", "Gamma"],
        params={
            "transform_mode": "sum_ratio",
            "source_dist": "Gamma",
            "r1": 2,
            "r2": 1,
            "alpha": 2.0,
            "u1": 0.5,
            "u2": 2.0,
            "v1": 0.3,
            "v2": 0.8,
        },
        question=(
            r"Let $X \sim \Gamma(2, 2)$ (shape $2$, rate $2$) and $Y \sim \Gamma(1, 2) = \mathrm{Exp}(2)$ "
            r"(shape $1$, rate $2$) be independent. Define $U = X + Y$ and $V = \frac{X}{X + Y}$. "
            r"Find the exact probability $\mathbb{P}(0.5 \le U \le 2.0,\, 0.3 \le V \le 0.8)$."
        ),
        answer_exact="0.55 * (2.5*exp(-1) - 13*exp(-4))",
        compute_fn=_ans_2,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X \sim \Gamma(2, 2)$ and $Y \sim \Gamma(1, 2)$ be independent on $(0, \infty)^2$, with "
            r"$f_{X,Y}(x, y) = 4x e^{-2x} \cdot 2e^{-2y} = 8x e^{-2(x+y)}$. We seek $\mathbb{P}(0.5 \le U \le 2.0,\, 0.3 \le V \le 0.8)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"With $x(u, v) = uv$, $y(u, v) = u(1 - v)$, and $|\det J| = u$ on $S_{U,V} = (0, \infty) \times (0, 1)$, "
            r"we apply $f_{U,V}(u, v) = f_{X,Y}(uv, u(1-v)) \cdot u$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Substituting gives:"
            "\n"
            r"$$f_{U,V}(u, v) = 8(uv)e^{-2u} \cdot u = \big(4u^2 e^{-2u}\big)\big(2v\big), \qquad (u, v) \in (0, \infty) \times (0, 1).$$"
            "\n"
            r"Thus $U \sim \Gamma(3, 2)$ and $V \sim \mathrm{Beta}(2, 1)$ ($f_V(v) = 2v$) are independent. Integrating:"
            "\n"
            r"- $\mathbb{P}(0.5 \le U \le 2.0) = e^{-1}\left(1 + 1 + \frac{1}{2}\right) - e^{-4}\left(1 + 4 + \frac{16}{2}\right) = 2.5e^{-1} - 13e^{-4}$."
            "\n"
            r"- $\mathbb{P}(0.3 \le V \le 0.8) = \int_{0.3}^{0.8} 2v\,dv = 0.8^2 - 0.3^2 = 0.55$."
            "\n"
            r"Multiplying gives $0.55\big(2.5e^{-1} - 13e^{-4}\big)$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$0.55\big(2.5e^{-1} - 13e^{-4}\big)$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the expression gives {fmt_p(v2)}."
        ),
    )

    # 3. edge_mode: linear, U (U(0,1)^2, U = X+Y, V = X-Y, u in [0.5, 1.5], v in [-0.4, 0.4])
    def _ans_3() -> float:
        # In (x,y) space: 0.5 <= x+y <= 1.5 and -0.4 <= x-y <= 0.4 on [0,1]^2
        num_uv, _ = integrate.dblquad(
            lambda v, u: 0.5 if (0.0 <= (u + v) / 2.0 <= 1.0 and 0.0 <= (u - v) / 2.0 <= 1.0) else 0.0,
            0.5,
            1.5,
            -0.4,
            0.4,
        )
        # Exact: on v in [-0.4, 0.4], u ranges from 0.5 to 1.5.
        # Constraints: |v| <= u <= 2 - |v|. Since |v| <= 0.4 < 0.5 and 2 - |v| >= 1.6 > 1.5,
        # the ENTIRE rectangle [0.5, 1.5] x [-0.4, 0.4] lies inside S_{U,V}!
        # So P = 0.5 * (1.5 - 0.5) * (0.4 - (-0.4)) = 0.5 * 1.0 * 0.8 = 0.4!
        val = 0.4
        assert abs(val - num_uv) < 1e-4
        return val

    v3 = _ans_3()
    pb.add(
        3,
        bucket="edge_mode",
        mode_tags=["linear", "U"],
        params={
            "transform_mode": "linear",
            "source_dist": "U",
            "a": 1.0,
            "b": 1.0,
            "c": 1.0,
            "d": -1.0,
            "u1": 0.5,
            "u2": 1.5,
            "v1": -0.4,
            "v2": 0.4,
        },
        question=(
            r"Let $X, Y \stackrel{\text{i.i.d.}}{\sim} \mathrm{U}(0, 1)$, and define $U = X + Y$ and $V = X - Y$. "
            r"Using the bivariate Jacobian transformation, find $\mathbb{P}(0.5 \le U \le 1.5,\, -0.4 \le V \le 0.4)$."
        ),
        answer_exact="2/5",
        compute_fn=_ans_3,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $(X, Y)$ be uniform on $[0, 1]^2$, and let $U = X + Y$, $V = X - Y$. "
            r"We seek $\mathbb{P}(0.5 \le U \le 1.5,\, -0.4 \le V \le 0.4)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Use the bivariate linear Jacobian formula $f_{U,V}(u, v) = |\det J|\,f_{X,Y}(x(u,v), y(u,v))\mathbf{1}_{S_{U,V}}(u, v)$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"The inverse map is $x(u, v) = \frac{u + v}{2}$, $y(u, v) = \frac{u - v}{2}$, with Jacobian determinant:"
            "\n"
            r"$$\det\frac{\partial(x, y)}{\partial(u, v)} = \det\begin{pmatrix} 1/2 & 1/2 \\ 1/2 & -1/2 \end{pmatrix} = -\frac{1}{2} \implies |\det J| = \frac{1}{2}.$$"
            "\n"
            r"The transformed support $S_{U,V}$ is $\{0 \le u + v \le 2,\; 0 \le u - v \le 2\} = \{|v| \le u \le 2 - |v|,\; -1 \le v \le 1\}$, "
            r"on which $f_{U,V}(u, v) = \frac{1}{2}$. "
            r"For $(u, v) \in [0.5, 1.5] \times [-0.4, 0.4]$, we have $|v| \le 0.4 < 0.5 \le u \le 1.5 < 1.6 \le 2 - |v|$, "
            r"so the entire query rectangle lies inside $S_{U,V}$. Therefore:"
            "\n"
            r"$$\mathbb{P}(0.5 \le U \le 1.5,\, -0.4 \le V \le 0.4) = \int_{-0.4}^{0.4}\int_{0.5}^{1.5} \frac{1}{2}\,du\,dv = \frac{1}{2}(1.0)(0.8) = \frac{2}{5}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{2}{5}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v3)}."
        ),
    )

    # 4. edge_mode: linear, Exp (X ~ Exp(1), Y ~ Exp(2), U = X+Y, V = 2X-Y, u in [0.5, 2.5], v in [0, 2])
    def _ans_4() -> float:
        # x = (u+v)/3, y = (2u-v)/3, |det J| = 1/3
        # f_{X,Y}(x,y) = 2 * exp(-x - 2y) = 2 * exp(-(u+v)/3 - 2(2u-v)/3) = 2 * exp((-5u + v)/3)
        # On [0.5, 2.5] x [0, 2]: need x > 0 (u+v > 0, always true) and y > 0 (v < 2u).
        # At u = 0.5, v < 1.0; at u = 1.0, v < 2.0; for u >= 1.0, v in [0, 2] is all valid!
        num, _ = integrate.dblquad(
            lambda v, u: (2.0 / 3.0) * math.exp((-5.0 * u + v) / 3.0),
            0.5,
            2.5,
            0.0,
            lambda u: min(2.0, 2.0 * u),
        )
        # Exact:
        # Part 1: u in [0.5, 1.0], v in [0, 2u]:
        # int_{0.5}^1 (2/3) e^{-5u/3} * 3(e^{2u/3} - 1) du = 2 int_{0.5}^1 (e^{-u} - e^{-5u/3}) du
        p1 = 2.0 * ((math.exp(-0.5) - math.exp(-1.0)) - (3.0 / 5.0) * (math.exp(-5.0 / 6.0) - math.exp(-5.0 / 3.0)))
        # Part 2: u in [1.0, 2.5], v in [0, 2]:
        # int_1^{2.5} (2/3) e^{-5u/3} * 3(e^{2/3} - 1) du = 2(e^{2/3} - 1) * (3/5)(e^{-5/3} - e^{-25/6})
        p2 = 2.0 * (math.exp(2.0 / 3.0) - 1.0) * (3.0 / 5.0) * (math.exp(-5.0 / 3.0) - math.exp(-25.0 / 6.0))
        val = p1 + p2
        assert abs(val - num) < 1e-8
        return val

    v4 = _ans_4()
    pb.add(
        4,
        bucket="edge_mode",
        mode_tags=["linear", "Exp"],
        params={
            "transform_mode": "linear",
            "source_dist": "Exp",
            "alpha1": 1.0,
            "alpha2": 2.0,
            "a": 1.0,
            "b": 1.0,
            "c": 2.0,
            "d": -1.0,
            "u1": 0.5,
            "u2": 2.5,
            "v1": 0.0,
            "v2": 2.0,
        },
        question=(
            r"Let $X \sim \mathrm{Exp}(1)$ (rate $1$) and $Y \sim \mathrm{Exp}(2)$ (rate $2$) be independent. "
            r"Define $U = X + Y$ and $V = 2X - Y$. Using the bivariate Jacobian transformation, "
            r"find $\mathbb{P}(0.5 \le U \le 2.5,\, 0 \le V \le 2)$."
        ),
        answer_exact="2*(e^(-1/2) - e^(-1)) - (6/5)*(e^(-5/6) - e^(-5/3)) + (6/5)*(e^(2/3) - 1)*(e^(-5/3) - e^(-25/6))",
        compute_fn=_ans_4,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X \sim \mathrm{Exp}(1)$ and $Y \sim \mathrm{Exp}(2)$ be independent on $(0, \infty)^2$ with "
            r"$f_{X,Y}(x, y) = 2e^{-x - 2y}$, and let $U = X + Y$, $V = 2X - Y$. We seek $\mathbb{P}(0.5 \le U \le 2.5,\, 0 \le V \le 2)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Apply the bivariate Jacobian formula $f_{U,V}(u, v) = |\det J|\,f_{X,Y}(x(u,v), y(u,v))\mathbf{1}_{S_{U,V}}(u, v)$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Inverting $u = x + y$, $v = 2x - y$ gives $x(u, v) = \frac{u + v}{3}$ and $y(u, v) = \frac{2u - v}{3}$, with Jacobian:"
            "\n"
            r"$$\det\frac{\partial(x,y)}{\partial(u,v)} = \det\begin{pmatrix} 1/3 & 1/3 \\ 2/3 & -1/3 \end{pmatrix} = -\frac{1}{3} \implies |\det J| = \frac{1}{3}.$$"
            "\n"
            r"The transformed support $x > 0, y > 0$ becomes $S_{U,V} = \{u > 0,\; -u < v < 2u\}$, on which:"
            "\n"
            r"$$f_{U,V}(u, v) = \frac{2}{3}\exp\!\left(-\frac{u+v}{3} - \frac{2(2u-v)}{3}\right) = \frac{2}{3}e^{(-5u + v)/3}.$$"
            "\n"
            r"Intersecting $[0.5, 2.5] \times [0, 2]$ with $v < 2u$ splits at $u = 1$:"
            "\n"
            r"$$\mathbb{P}(E) = \int_{0.5}^{1}\int_{0}^{2u} \frac{2}{3}e^{(-5u+v)/3}\,dv\,du + \int_{1}^{2.5}\int_{0}^{2} \frac{2}{3}e^{(-5u+v)/3}\,dv\,du.$$"
            "\n"
            r"Evaluating both integrals gives $2(e^{-1/2} - e^{-1}) - \frac{6}{5}(e^{-5/6} - e^{-5/3}) + \frac{6}{5}(e^{2/3} - 1)(e^{-5/3} - e^{-25/6})$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$2(e^{-1/2} - e^{-1}) - \frac{6}{5}(e^{-5/6} - e^{-5/3}) + \frac{6}{5}(e^{2/3} - 1)(e^{-5/3} - e^{-25/6})$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the expression gives {fmt_p(v4)}."
        ),
    )

    # 5. trap: linear, U (U = 2X + Y, V = X + 2Y on [0,1]^2, u in [1,2], v in [1,2])
    def _ans_5() -> float:
        # x = (2u - v)/3, y = (-u + 2v)/3, |det J| = 1/3.
        # On [1,2]^2: 2u - v in [0, 3] (min 2(1)-2=0, max 2(2)-1=3) and -u + 2v in [0, 3] (min -2+2=0, max -1+4=3).
        # So the ENTIRE square [1, 2] x [1, 2] lies inside S_{U,V}!
        # Area = 1, density = 1/3 => probability = 1/3!
        num, _ = integrate.dblquad(
            lambda v, u: (1.0 / 3.0) if (0.0 <= (2*u - v)/3.0 <= 1.0 and 0.0 <= (-u + 2*v)/3.0 <= 1.0) else 0.0,
            1.0,
            2.0,
            1.0,
            2.0,
        )
        val = 1.0 / 3.0
        assert abs(val - num) < 1e-4
        return val

    v5 = _ans_5()
    pb.add(
        5,
        bucket="trap",
        trap_tag="missing_jacobian_determinant",
        mode_tags=["linear", "U"],
        params={
            "transform_mode": "linear",
            "source_dist": "U",
            "a": 2.0,
            "b": 1.0,
            "c": 1.0,
            "d": 2.0,
            "u1": 1.0,
            "u2": 2.0,
            "v1": 1.0,
            "v2": 2.0,
        },
        question=(
            r"Let $X, Y \stackrel{\text{i.i.d.}}{\sim} \mathrm{U}(0, 1)$, and define $U = 2X + Y$ and $V = X + 2Y$. "
            r"Using the bivariate Jacobian transformation, find $\mathbb{P}(1 \le U \le 2,\, 1 \le V \le 2)$."
        ),
        answer_exact="1/3",
        compute_fn=_ans_5,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $(X, Y)$ be uniform on $[0, 1]^2$, and let $U = 2X + Y$, $V = X + 2Y$. "
            r"We seek $\mathbb{P}(1 \le U \le 2,\, 1 \le V \le 2)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By the bivariate Jacobian formula, $f_{U,V}(u, v) = |\det J|\,f_{X,Y}(x(u,v), y(u,v))\mathbf{1}_{S_{U,V}}(u, v)$ "
            r"(forgetting $|\det J| = \frac{1}{|ad - bc|}$ would falsely give $1$)."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Inverting gives $x(u, v) = \frac{2u - v}{3}$ and $y(u, v) = \frac{-u + 2v}{3}$, with Jacobian determinant:"
            "\n"
            r"$$\det\frac{\partial(x,y)}{\partial(u,v)} = \det\begin{pmatrix} 2/3 & -1/3 \\ -1/3 & 2/3 \end{pmatrix} = \frac{4}{9} - \frac{1}{9} = \frac{1}{3}.$$"
            "\n"
            r"For $(u, v) \in [1, 2]^2$, we have $0 \le 2u - v \le 3$ and $0 \le -u + 2v \le 3$, so $0 \le x(u,v) \le 1$ "
            r"and $0 \le y(u,v) \le 1$ hold throughout $[1, 2]^2$. Thus $[1, 2]^2 \subset S_{U,V}$ and:"
            "\n"
            r"$$\mathbb{P}(1 \le U \le 2,\, 1 \le V \le 2) = \int_1^2 \int_1^2 \frac{1}{3}\,du\,dv = \frac{1}{3}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{1}{3}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v5)}."
        ),
    )

    # 6. trap: sum_ratio, Gamma (r1=2, r2=2, alpha=1, u in [1, 3], v in [0, 0.5])
    def _ans_6() -> float:
        fu = float(gamma.cdf(3.0, a=4, scale=1.0) - gamma.cdf(1.0, a=4, scale=1.0))
        fv = float(beta.cdf(0.5, 2, 2))  # 0.5 by symmetry
        assert abs(fv - 0.5) < 1e-12
        return fu * fv

    v6 = _ans_6()
    pb.add(
        6,
        bucket="trap",
        trap_tag="sum_ratio_independence_underappreciated",
        mode_tags=["sum_ratio", "Gamma"],
        params={
            "transform_mode": "sum_ratio",
            "source_dist": "Gamma",
            "r1": 2,
            "r2": 2,
            "alpha": 1.0,
            "u1": 1.0,
            "u2": 3.0,
            "v1": 0.0,
            "v2": 0.5,
        },
        question=(
            r"Let $X \sim \Gamma(2, 1)$ and $Y \sim \Gamma(2, 1)$ be independent (each with shape $2$, rate $1$). "
            r"Define $U = X + Y$ and $V = \frac{X}{X + Y}$. Using the bivariate Jacobian transformation, "
            r"find $\mathbb{P}(1 \le U \le 3,\, 0 \le V \le 0.5)$."
        ),
        answer_exact="0.5 * ((1 + 1 + 1/2 + 1/6)*e^(-1) - (1 + 3 + 9/2 + 27/6)*e^(-3)) = 0.5*((8/3)*e^(-1) - 13*e^(-3))",
        compute_fn=_ans_6,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X, Y \stackrel{\text{i.i.d.}}{\sim} \Gamma(2, 1)$ on $(0, \infty)^2$ with $f_{X,Y}(x, y) = xy\,e^{-(x+y)}$. "
            r"Let $U = X + Y$ and $V = \frac{X}{X + Y}$. We seek $\mathbb{P}(1 \le U \le 3,\, 0 \le V \le 0.5)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"With $x(u,v) = uv$, $y(u,v) = u(1-v)$, and $|\det J| = u$, the transformed joint PDF factors as "
            r"$U \sim \Gamma(4, 1)$ independent of $V \sim \mathrm{Beta}(2, 2)$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Substituting into the Jacobian formula:"
            "\n"
            r"$$f_{U,V}(u, v) = (uv)(u(1-v))e^{-u} \cdot u = \left(\frac{u^3 e^{-u}}{6}\right)\big(6v(1-v)\big), \qquad (u, v) \in (0, \infty) \times (0, 1).$$"
            "\n"
            r"By symmetry of $\mathrm{Beta}(2, 2)$, $\mathbb{P}(0 \le V \le 0.5) = \frac{1}{2}$. "
            r"For $U \sim \Gamma(4, 1)$, $\mathbb{P}(1 \le U \le 3) = e^{-1}\left(1 + 1 + \frac{1}{2} + \frac{1}{6}\right) - e^{-3}\left(1 + 3 + \frac{9}{2} + \frac{27}{6}\right) = \frac{8}{3}e^{-1} - 13e^{-3}$. "
            r"Multiplying gives $\frac{1}{2}\left(\frac{8}{3}e^{-1} - 13e^{-3}\right)$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{4}{3}e^{-1} - \frac{13}{2}e^{-3}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the expression gives {fmt_p(v6)}."
        ),
    )

    # 7. twin of 001: sum_ratio, Gamma (r1=1, r2=1, alpha=2, u in [0, 1.5], v in [0.1, 0.6])
    def _ans_7() -> float:
        fu = 1.0 - (1.0 + 2.0 * 1.5) * math.exp(-2.0 * 1.5)  # 1 - 4*exp(-3)
        fv = 0.6 - 0.1  # 0.5
        val = fu * fv
        num, _ = integrate.dblquad(
            lambda v, u: 4.0 * u * math.exp(-2.0 * u), 0.0, 1.5, 0.1, 0.6
        )
        assert abs(val - num) < 1e-8
        return val

    v7 = _ans_7()
    pb.add(
        7,
        bucket="twin",
        twin_of="S06-G11-001",
        mode_tags=["sum_ratio", "Gamma"],
        params={
            "transform_mode": "sum_ratio",
            "source_dist": "Gamma",
            "r1": 1,
            "r2": 1,
            "alpha": 2.0,
            "u1": 0.0,
            "u2": 1.5,
            "v1": 0.1,
            "v2": 0.6,
        },
        question=(
            r"Two independent repair phases have durations $X \sim \Gamma(1, 2) = \mathrm{Exp}(2)$ and "
            r"$Y \sim \Gamma(1, 2) = \mathrm{Exp}(2)$ (rate $\alpha = 2$). Let $U = X + Y$ be the total repair time "
            r"and $V = \frac{X}{X + Y}$ be the fraction of time spent in Phase 1. "
            r"Find $\mathbb{P}(0 \le U \le 1.5,\, 0.1 \le V \le 0.6)$."
        ),
        answer_exact="(1 - 4*exp(-3)) / 2",
        compute_fn=_ans_7,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X, Y \stackrel{\text{i.i.d.}}{\sim} \mathrm{Exp}(2)$ on $(0, \infty)^2$ with $f_{X,Y}(x, y) = 4e^{-2(x+y)}$. "
            r"Let $U = X + Y$ and $V = \frac{X}{X + Y}$. We seek $\mathbb{P}(0 \le U \le 1.5,\, 0.1 \le V \le 0.6)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Using $x(u, v) = uv$, $y(u, v) = u(1 - v)$, and $|\det J| = u$, we obtain $f_{U,V}(u, v) = 4u e^{-2u}$ on $(0, \infty) \times (0, 1)$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Thus $U \sim \Gamma(2, 2)$ and $V \sim \mathrm{U}(0, 1)$ are independent:"
            "\n"
            r"$$\mathbb{P}(0 \le U \le 1.5) = 1 - (1 + 2(1.5))e^{-2(1.5)} = 1 - 4e^{-3}, \qquad \mathbb{P}(0.1 \le V \le 0.6) = 0.5.$$"
            "\n"
            r"Multiplying gives $\frac{1 - 4e^{-3}}{2}$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{1 - 4e^{-3}}{2}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the expression gives {fmt_p(v7)}."
        ),
    )

    # 8. twin of 005: linear, U (U = 3X + Y, V = X + 2Y on [0,1]^2, u in [1,3], v in [0.5, 2.0])
    def _ans_8() -> float:
        # ad - bc = 6 - 1 = 5. x = (2u - v)/5, y = (-u + 3v)/5.
        # Check if [1, 3] x [0.5, 2.0] is inside S_{U,V}:
        # 2u - v: min 2(1)-2 = 0, max 2(3)-0.5 = 5.5 -> wait: 5.5 > 5! So NOT all inside S_{U,V}!
        # Let's pick u in [1, 2.5], v in [1, 2.0]:
        # 2u - v: min 2(1)-2=0, max 2(2.5)-1=4 <= 5!
        # -u + 3v: min -2.5+3(1)=0.5 >= 0, max -1+3(2)=5 <= 5!
        # Then ALL of [1, 2.5] x [1, 2.0] is inside S_{U,V}! Area = 1.5 * 1.0 = 1.5, times 1/5 = 0.3!
        num, _ = integrate.dblquad(
            lambda v, u: (1.0 / 5.0) if (0.0 <= (2*u - v)/5.0 <= 1.0 and 0.0 <= (-u + 3*v)/5.0 <= 1.0) else 0.0,
            1.0,
            2.5,
            1.0,
            2.0,
        )
        val = 1.5 / 5.0  # 3/10
        assert abs(val - num) < 1e-4
        return val

    v8 = _ans_8()
    pb.add(
        8,
        bucket="twin",
        twin_of="S06-G11-005",
        mode_tags=["linear", "U"],
        params={
            "transform_mode": "linear",
            "source_dist": "U",
            "a": 3.0,
            "b": 1.0,
            "c": 1.0,
            "d": 2.0,
            "u1": 1.0,
            "u2": 2.5,
            "v1": 1.0,
            "v2": 2.0,
        },
        question=(
            r"Two independent calibration offsets $X, Y \stackrel{\text{i.i.d.}}{\sim} \mathrm{U}(0, 1)$ are combined into "
            r"$U = 3X + Y$ and $V = X + 2Y$. Using the bivariate Jacobian transformation, "
            r"find $\mathbb{P}(1 \le U \le 2.5,\, 1 \le V \le 2)$."
        ),
        answer_exact="3/10",
        compute_fn=_ans_8,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $(X, Y)$ be uniform on $[0, 1]^2$, and let $U = 3X + Y$, $V = X + 2Y$. "
            r"We seek $\mathbb{P}(1 \le U \le 2.5,\, 1 \le V \le 2)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Use the bivariate linear Jacobian formula $f_{U,V}(u, v) = |\det J|\,f_{X,Y}(x(u,v), y(u,v))\mathbf{1}_{S_{U,V}}(u, v)$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Inverting gives $x(u, v) = \frac{2u - v}{5}$ and $y(u, v) = \frac{-u + 3v}{5}$, with Jacobian determinant:"
            "\n"
            r"$$\det\frac{\partial(x,y)}{\partial(u,v)} = \det\begin{pmatrix} 2/5 & -1/5 \\ -1/5 & 3/5 \end{pmatrix} = \frac{6}{25} - \frac{1}{25} = \frac{1}{5}.$$"
            "\n"
            r"On $[1, 2.5] \times [1, 2]$, $0 \le 2u - v \le 4 \le 5$ and $0.5 \le -u + 3v \le 5$, so the entire "
            r"query rectangle lies inside $S_{U,V}$, where $f_{U,V}(u, v) = \frac{1}{5}$. Integrating gives:"
            "\n"
            r"$$\mathbb{P}(1 \le U \le 2.5,\, 1 \le V \le 2) = \int_1^2 \int_1^{2.5} \frac{1}{5}\,du\,dv = \frac{1.5}{5} = \frac{3}{10}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{3}{10}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v8)}."
        ),
    )

    return pb.build_list()


if __name__ == "__main__":
    rows = build()
    print(f"Built {len(rows)} valid records for S06-G11.")
