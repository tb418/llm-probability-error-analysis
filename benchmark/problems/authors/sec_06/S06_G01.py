"""S06-G01: Discrete Bivariate Joint PMF, CDF Table, Conditionals & Event Inequalities."""

from __future__ import annotations

from fractions import Fraction
import sys
from pathlib import Path

ROOT = str(Path(__file__).resolve().parents[3])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from templates.author_lib import ProblemBuilder, fmt_p


def _pmf_from_kernel(kernel: list[list[int | float]]) -> list[list[Fraction]]:
    frac_k = [[Fraction(v) for v in row] for row in kernel]
    total = sum(sum(row) for row in frac_k)
    return [[v / total for v in row] for row in frac_k]


def _pmf_from_cdf(cdf: list[list[Fraction]]) -> list[list[Fraction]]:
    mx, my = len(cdf), len(cdf[0])
    pmf = [[Fraction(0) for _ in range(my)] for _ in range(mx)]
    for i in range(mx):
        for j in range(my):
            f11 = cdf[i][j]
            f01 = cdf[i - 1][j] if i > 0 else Fraction(0)
            f10 = cdf[i][j - 1] if j > 0 else Fraction(0)
            f00 = cdf[i - 1][j - 1] if (i > 0 and j > 0) else Fraction(0)
            val = f11 - f01 - f10 + f00
            assert val >= 0, f"Negative cell mass at ({i},{j}): {val}"
            pmf[i][j] = val
    assert sum(sum(row) for row in pmf) == 1
    return pmf


def _eval_op(lhs: Fraction, op: str, rhs: Fraction) -> bool:
    if op == "lt":
        return lhs < rhs
    if op == "le":
        return lhs <= rhs
    if op == "eq":
        return lhs == rhs
    if op == "ge":
        return lhs >= rhs
    if op == "gt":
        return lhs > rhs
    raise ValueError(f"Unknown op: {op}")


def _solve_g01(
    x_grid: list[int],
    y_grid: list[int],
    pmf: list[list[Fraction]],
    event_mode: str,
    cond_mode: str,
    *,
    a: float | None = None,
    b: float | None = None,
    op_e: str | None = None,
    t: float | None = None,
    x_lo: float | None = None,
    x_hi: float | None = None,
    y_lo: float | None = None,
    y_hi: float | None = None,
    e_x: Fraction | None = None,
    e_y: Fraction | None = None,
    y0: int | None = None,
    a_c: float | None = None,
    b_c: float | None = None,
    t_c: float | None = None,
) -> tuple[Fraction, Fraction, Fraction]:
    num = Fraction(0)
    den = Fraction(0)
    for i, x in enumerate(x_grid):
        for j, y in enumerate(y_grid):
            p = pmf[i][j]
            if cond_mode == "none":
                in_c = True
            elif cond_mode == "Y_eq":
                in_c = (y == y0)
            elif cond_mode == "linear_cond":
                in_c = (Fraction(str(a_c)) * x + Fraction(str(b_c)) * y <= Fraction(str(t_c)))
            else:
                raise ValueError(cond_mode)
            if not in_c:
                continue
            den += p
            if event_mode == "linear":
                in_e = _eval_op(Fraction(str(a)) * x + Fraction(str(b)) * y, str(op_e), Fraction(str(t)))
            elif event_mode == "rectangle":
                in_e = (Fraction(str(x_lo)) < x <= Fraction(str(x_hi))) and (
                    Fraction(str(y_lo)) < y <= Fraction(str(y_hi))
                )
            elif event_mode == "product_vs_indep":
                assert e_x is not None and e_y is not None
                in_e = Fraction(x * y) > e_x * e_y
            else:
                raise ValueError(event_mode)
            if in_e:
                num += p
    assert den >= Fraction(3, 100), f"P(C)={float(den)} < 0.03"
    return num, den, num / den


def _moments(x_grid: list[int], y_grid: list[int], pmf: list[list[Fraction]]) -> tuple[Fraction, Fraction]:
    ex = sum(Fraction(x) * sum(pmf[i]) for i, x in enumerate(x_grid))
    ey = sum(Fraction(y) * sum(pmf[i][j] for i in range(len(x_grid))) for j, y in enumerate(y_grid))
    return ex, ey


def build() -> list[dict]:
    pb = ProblemBuilder("S06-G01")

    # 1. baseline: pmf_kernel, linear (ge), Y_eq
    xg1 = [1, 2, 3]
    yg1 = [1, 2]
    k1 = [[3, 5], [4, 6], [5, 7]]  # K(x,y) = x + 2y, sum = 30
    pmf1 = _pmf_from_kernel(k1)
    num1, den1, ans1 = _solve_g01(xg1, yg1, pmf1, "linear", "Y_eq", a=1, b=0, op_e="ge", t=2, y0=1)
    assert ans1 == Fraction(9, 12)  # (4+5)/12 = 3/4
    v1 = float(ans1)
    pb.add(
        1,
        bucket="baseline",
        mode_tags=["pmf_kernel", "linear", "ge", "Y_eq"],
        params={
            "spec_mode": "pmf_kernel",
            "x_grid": xg1,
            "y_grid": yg1,
            "kernel_matrix": k1,
            "event_mode": "linear",
            "a": 1,
            "b": 0,
            "op_e": "ge",
            "t": 2,
            "cond_mode": "Y_eq",
            "y0": 1,
        },
        question=(
            r"A discrete bivariate random pair $(X, Y)$ has support $\mathcal{X} \times \mathcal{Y} = "
            r"\{1, 2, 3\} \times \{1, 2\}$ with joint PMF $p_{X,Y}(x, y) = c(x + 2y)$ for $(x, y) \in "
            r"\mathcal{X} \times \mathcal{Y}$, where $c > 0$ is a normalizing constant. "
            r"Find the conditional probability $\mathbb{P}(X \ge 2 \mid Y = 1)$."
        ),
        answer_exact="3/4",
        compute_fn=lambda: v1,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $(X, Y)$ be a discrete bivariate random pair on $\{1, 2, 3\} \times \{1, 2\}$ with "
            r"$p_{X,Y}(x, y) = c(x + 2y)$. We seek $\mathbb{P}(X \ge 2 \mid Y = 1)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"First normalize the joint PMF via $\sum_{x,y} p_{X,Y}(x,y) = 1$. Then use the conditional "
            r"probability formula $\mathbb{P}(E \mid C) = \frac{\mathbb{P}(E \cap C)}{\mathbb{P}(C)}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Summing the kernel $K(x, y) = x + 2y$ over all six pairs:"
            "\n"
            r"$$\sum_{x=1}^3 \sum_{y=1}^2 (x + 2y) = (3+5) + (4+6) + (5+7) = 30 \implies c = \frac{1}{30}.$$"
            "\n"
            r"For $Y = 1$, $p_Y(1) = \frac{3 + 4 + 5}{30} = \frac{12}{30}$. The numerator event $\{X \ge 2, Y = 1\}$ "
            r"has probability $\frac{4 + 5}{30} = \frac{9}{30}$. Thus:"
            "\n"
            r"$$\mathbb{P}(X \ge 2 \mid Y = 1) = \frac{9/30}{12/30} = \frac{9}{12} = \frac{3}{4}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{3}{4}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v1)}."
        ),
    )

    # 2. baseline: cdf_table, rectangle, none
    xg2 = [0, 1, 2]
    yg2 = [0, 1, 2]
    cdf2_frac = [
        [Fraction(1, 10), Fraction(2, 10), Fraction(3, 10)],
        [Fraction(2, 10), Fraction(5, 10), Fraction(7, 10)],
        [Fraction(3, 10), Fraction(7, 10), Fraction(1, 1)],
    ]
    pmf2 = _pmf_from_cdf(cdf2_frac)
    num2, den2, ans2 = _solve_g01(
        xg2, yg2, pmf2, "rectangle", "none", x_lo=0, x_hi=2, y_lo=0, y_hi=1
    )
    assert ans2 == Fraction(3, 10)
    v2 = float(ans2)
    cdf2_num = [[float(c) for c in row] for row in cdf2_frac]
    pb.add(
        2,
        bucket="baseline",
        mode_tags=["cdf_table", "rectangle", "none"],
        params={
            "spec_mode": "cdf_table",
            "x_grid": xg2,
            "y_grid": yg2,
            "cdf_matrix": cdf2_num,
            "event_mode": "rectangle",
            "x_lo": 0,
            "x_hi": 2,
            "y_lo": 0,
            "y_hi": 1,
            "cond_mode": "none",
        },
        question=(
            r"A discrete bivariate random pair $(X, Y)$ has support $\{0, 1, 2\} \times \{0, 1, 2\}$ and "
            r"joint CDF $F(x, y) = \mathbb{P}(X \le x, Y \le y)$ given by the table with rows $x = 0, 1, 2$ "
            r"and columns $y = 0, 1, 2$: row $x=0$: $(0.1, 0.2, 0.3)$; row $x=1$: $(0.2, 0.5, 0.7)$; "
            r"row $x=2$: $(0.3, 0.7, 1.0)$. Find $\mathbb{P}(0 < X \le 2,\, 0 < Y \le 1)$."
        ),
        answer_exact="3/10",
        compute_fn=lambda: v2,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $(X, Y)$ be a discrete bivariate random pair on $\{0, 1, 2\}^2$ with joint CDF $F(x, y)$. "
            r"We seek the rectangular event probability $\mathbb{P}(0 < X \le 2,\, 0 < Y \le 1)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By the rectangular difference property of the joint CDF:"
            "\n"
            r"$$\mathbb{P}(x_{\text{lo}} < X \le x_{\text{hi}},\, y_{\text{lo}} < Y \le y_{\text{hi}}) = "
            r"F(x_{\text{hi}}, y_{\text{hi}}) - F(x_{\text{lo}}, y_{\text{hi}}) - F(x_{\text{hi}}, y_{\text{lo}}) + F(x_{\text{lo}}, y_{\text{lo}}).$$"
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Substituting $x_{\text{lo}} = 0, x_{\text{hi}} = 2, y_{\text{lo}} = 0, y_{\text{hi}} = 1$:"
            "\n"
            r"$$\mathbb{P}(0 < X \le 2,\, 0 < Y \le 1) = F(2, 1) - F(0, 1) - F(2, 0) + F(0, 0) = 0.7 - 0.2 - 0.3 + 0.1 = 0.3.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{3}{10}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v2)}."
        ),
    )

    # 3. edge_mode: pmf_kernel, linear (lt), linear_cond
    xg3 = [0, 1, 2]
    yg3 = [1, 2, 3]
    k3 = [[1, 2, 3], [2, 3, 4], [5, 6, 7]]  # K(x,y) = x^2 + y, sum = 6 + 9 + 18 = 33
    pmf3 = _pmf_from_kernel(k3)
    num3, den3, ans3 = _solve_g01(
        xg3, yg3, pmf3, "linear", "linear_cond", a=1, b=-1, op_e="lt", t=0, a_c=1, b_c=1, t_c=3
    )
    # C = {X+Y <= 3}: (0,1):1, (0,2):2, (0,3):3, (1,1):2, (1,2):3, (2,1):5 -> sum = 16
    # E = {X - Y < 0} = {X < Y} in C: (0,1):1, (0,2):2, (0,3):3, (1,2):3 -> sum = 9
    assert ans3 == Fraction(9, 16)
    v3 = float(ans3)
    pb.add(
        3,
        bucket="edge_mode",
        mode_tags=["pmf_kernel", "linear", "lt", "linear_cond"],
        params={
            "spec_mode": "pmf_kernel",
            "x_grid": xg3,
            "y_grid": yg3,
            "kernel_matrix": k3,
            "event_mode": "linear",
            "a": 1,
            "b": -1,
            "op_e": "lt",
            "t": 0,
            "cond_mode": "linear_cond",
            "a_c": 1,
            "b_c": 1,
            "t_c": 3,
        },
        question=(
            r"Two discrete packet-error counters $(X, Y)$ take values in $\{0, 1, 2\} \times \{1, 2, 3\}$ "
            r"with joint PMF $p_{X,Y}(x, y) = c(x^2 + y)$ for a normalizing constant $c > 0$. "
            r"Find the conditional probability $\mathbb{P}(X - Y < 0 \mid X + Y \le 3)$."
        ),
        answer_exact="9/16",
        compute_fn=lambda: v3,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $(X, Y)$ have support $\{0, 1, 2\} \times \{1, 2, 3\}$ and $p_{X,Y}(x, y) = c(x^2 + y)$. "
            r"Let $E = \{X - Y < 0\}$ and $C = \{X + Y \le 3\}$; we seek $\mathbb{P}(E \mid C)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Using conditional probability on the discrete joint PMF, $\mathbb{P}(E \mid C) = \frac{\sum_{(x,y)\in E \cap C} K(x,y)}{\sum_{(x,y)\in C} K(x,y)}$, "
            r"where the normalizing constant $c$ cancels between numerator and denominator."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"The pairs in $C = \{X + Y \le 3\}$ and their kernel values $K(x,y) = x^2 + y$ are: "
            r"$(0,1): 1$, $(0,2): 2$, $(0,3): 3$, $(1,1): 2$, $(1,2): 3$, $(2,1): 5$, summing to $16$ "
            r"(with total kernel sum $33$, so $\mathbb{P}(C) = 16/33$). "
            r"Of these, the pairs satisfying $X - Y < 0$ are $(0,1), (0,2), (0,3), (1,2)$, with kernel sum "
            r"$1 + 2 + 3 + 3 = 9$. Hence:"
            "\n"
            r"$$\mathbb{P}(X - Y < 0 \mid X + Y \le 3) = \frac{9}{16}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{9}{16}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v3)}."
        ),
    )

    # 4. edge_mode: cdf_table, linear (eq), Y_eq
    xg4 = [1, 2, 3]
    yg4 = [1, 2, 3]
    cdf4_frac = [
        [Fraction(1, 20), Fraction(3, 20), Fraction(5, 20)],
        [Fraction(3, 20), Fraction(8, 20), Fraction(13, 20)],
        [Fraction(5, 20), Fraction(12, 20), Fraction(1, 1)],
    ]
    pmf4 = _pmf_from_cdf(cdf4_frac)
    num4, den4, ans4 = _solve_g01(
        xg4, yg4, pmf4, "linear", "Y_eq", a=1, b=1, op_e="eq", t=4, y0=2
    )
    # Y=2 column masses: i=0: 3/20 - 1/20 = 2/20; i=1: 8/20 - 3/20 - 3/20 + 1/20 = 3/20; i=2: 12/20 - 8/20 - 5/20 + 3/20 = 2/20.
    # Total P(Y=2) = 7/20. X+Y=4 with Y=2 => X=2 => pmf4[1][1] = 3/20. Ratio = 3/7.
    assert ans4 == Fraction(3, 7)
    v4 = float(ans4)
    cdf4_num = [[float(c) for c in row] for row in cdf4_frac]
    pb.add(
        4,
        bucket="edge_mode",
        mode_tags=["cdf_table", "linear", "eq", "Y_eq"],
        params={
            "spec_mode": "cdf_table",
            "x_grid": xg4,
            "y_grid": yg4,
            "cdf_matrix": cdf4_num,
            "event_mode": "linear",
            "a": 1,
            "b": 1,
            "op_e": "eq",
            "t": 4,
            "cond_mode": "Y_eq",
            "y0": 2,
        },
        question=(
            r"A discrete bivariate pair $(X, Y)$ on $\{1, 2, 3\} \times \{1, 2, 3\}$ has joint CDF $F(x, y)$ "
            r"given by rows $x = 1, 2, 3$ and columns $y = 1, 2, 3$: "
            r"row $x=1$: $(0.05, 0.15, 0.25)$; row $x=2$: $(0.15, 0.40, 0.65)$; row $x=3$: $(0.25, 0.60, 1.00)$. "
            r"Find $\mathbb{P}(X + Y = 4 \mid Y = 2)$."
        ),
        answer_exact="3/7",
        compute_fn=lambda: v4,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $(X, Y)$ be supported on $\{1, 2, 3\}^2$ with the given joint CDF $F(x, y)$. "
            r"We seek $\mathbb{P}(X + Y = 4 \mid Y = 2) = \mathbb{P}(X = 2 \mid Y = 2)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Recover the cell probabilities in the $Y = 2$ column via $p_{X,Y}(x_i, y_j) = F_{i,j} - F_{i-1,j} - F_{i,j-1} + F_{i-1,j-1}$, "
            r"then divide $p_{X,Y}(2, 2)$ by $p_Y(2) = \sum_{x=1}^3 p_{X,Y}(x, 2) = F(3, 2) - F(3, 1)$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"First, $p_Y(2) = F(3, 2) - F(3, 1) = 0.60 - 0.25 = 0.35 = \frac{7}{20}$. "
            r"Next, $p_{X,Y}(2, 2) = F(2, 2) - F(1, 2) - F(2, 1) + F(1, 1) = 0.40 - 0.15 - 0.15 + 0.05 = 0.15 = \frac{3}{20}$. "
            r"Therefore:"
            "\n"
            r"$$\mathbb{P}(X + Y = 4 \mid Y = 2) = \frac{0.15}{0.35} = \frac{3}{7}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{3}{7}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v4)}."
        ),
    )

    # 5. edge_mode: pmf_kernel, product_vs_indep, none
    xg5 = [1, 2, 3]
    yg5 = [1, 2, 3]
    k5 = [[2, 3, 4], [6, 8, 10], [12, 15, 18]]  # K(x,y) = x(x+y), sum = 9 + 24 + 45 = 78
    pmf5 = _pmf_from_kernel(k5)
    ex5, ey5 = _moments(xg5, yg5, pmf5)
    # ex5 = (1*9 + 2*24 + 3*45)/78 = (9+48+135)/78 = 192/78 = 32/13
    # ey5 = (1*20 + 2*26 + 3*32)/78 = (20+52+96)/78 = 168/78 = 28/13
    # ex5*ey5 = 896/169 = 5.301775...
    # Pairs with x*y > 5.301775: (2,3)=6, (3,2)=6, (3,3)=9 -> kernel sum 10 + 15 + 18 = 43. Ans = 43/78.
    num5, den5, ans5 = _solve_g01(
        xg5, yg5, pmf5, "product_vs_indep", "none", e_x=ex5, e_y=ey5
    )
    assert ans5 == Fraction(43, 78)
    v5 = float(ans5)
    pb.add(
        5,
        bucket="edge_mode",
        mode_tags=["pmf_kernel", "product_vs_indep", "none"],
        params={
            "spec_mode": "pmf_kernel",
            "x_grid": xg5,
            "y_grid": yg5,
            "kernel_matrix": k5,
            "event_mode": "product_vs_indep",
            "e_x": float(ex5),
            "e_y": float(ey5),
            "cond_mode": "none",
        },
        question=(
            r"Let $(X, Y)$ be a discrete bivariate random pair on $\{1, 2, 3\} \times \{1, 2, 3\}$ with "
            r"joint PMF $p_{X,Y}(x, y) = c\,x(x + y)$ for a normalizing constant $c > 0$. "
            r"Find the exact probability $\mathbb{P}\big(XY > \mathbb{E}[X]\,\mathbb{E}[Y]\big)$."
        ),
        answer_exact="43/78",
        compute_fn=lambda: v5,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $(X, Y)$ have support $\{1, 2, 3\}^2$ and $p_{X,Y}(x, y) = c\,x(x+y)$. "
            r"We first find $c$, $\mathbb{E}[X]$, and $\mathbb{E}[Y]$, and then evaluate $\mathbb{P}(XY > \mathbb{E}[X]\mathbb{E}[Y])$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Compute marginals $p_X(x) = \sum_y p_{X,Y}(x, y)$ and $p_Y(y) = \sum_x p_{X,Y}(x, y)$, "
            r"then $\mathbb{E}[X] = \sum_x x\,p_X(x)$, $\mathbb{E}[Y] = \sum_y y\,p_Y(y)$, and sum $p_{X,Y}(x,y)$ over all $(x,y)$ with $xy > \mathbb{E}[X]\mathbb{E}[Y]$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Row sums of $K(x,y) = x(x+y)$ are $2+3+4 = 9$ ($x=1$), $6+8+10 = 24$ ($x=2$), and $12+15+18 = 45$ ($x=3$), "
            r"giving total $78$ and $c = \frac{1}{78}$. Column sums are $20, 26, 32$ for $y=1,2,3$. Hence:"
            "\n"
            r"$$\mathbb{E}[X] = \frac{1(9) + 2(24) + 3(45)}{78} = \frac{192}{78} = \frac{32}{13}, \qquad "
            r"\mathbb{E}[Y] = \frac{1(20) + 2(26) + 3(32)}{78} = \frac{168}{78} = \frac{28}{13}.$$"
            "\n"
            r"Their product is $\mathbb{E}[X]\mathbb{E}[Y] = \frac{896}{169} \approx 5.301775$. "
            r"Among integer products $xy \in \{1, 2, 3, 4, 6, 9\}$, only $xy \in \{6, 9\}$ exceed $\frac{896}{169}$, "
            r"corresponding to $(2,3), (3,2), (3,3)$. Their kernel sum is $10 + 15 + 18 = 43$, so $\mathbb{P}(XY > \mathbb{E}[X]\mathbb{E}[Y]) = \frac{43}{78}$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{43}{78}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v5)}."
        ),
    )

    # 6. edge_mode: cdf_table, linear (gt), linear_cond
    xg6 = [0, 1, 2]
    yg6 = [0, 1, 2]
    cdf6_frac = [
        [Fraction(1, 12), Fraction(3, 12), Fraction(4, 12)],
        [Fraction(3, 12), Fraction(7, 12), Fraction(9, 12)],
        [Fraction(4, 12), Fraction(9, 12), Fraction(1, 1)],
    ]
    pmf6 = _pmf_from_cdf(cdf6_frac)
    num6, den6, ans6 = _solve_g01(
        xg6, yg6, pmf6, "linear", "linear_cond", a=1, b=1, op_e="gt", t=1, a_c=1, b_c=1, t_c=2
    )
    # pmf6: row0: 1,2,1; row1: 2,2,1; row2: 1,1,1 (all /12).
    # C = {X+Y <= 2}: (0,0):1, (0,1):2, (0,2):1, (1,0):2, (1,1):2, (2,0):1 -> sum = 9/12.
    # E = {X+Y > 1} in C => X+Y = 2: (0,2):1, (1,1):2, (2,0):1 -> sum = 4/12.
    # Ans = 4/9.
    assert ans6 == Fraction(4, 9)
    v6 = float(ans6)
    cdf6_num = [[float(c) for c in row] for row in cdf6_frac]
    pb.add(
        6,
        bucket="edge_mode",
        mode_tags=["cdf_table", "linear", "gt", "linear_cond"],
        params={
            "spec_mode": "cdf_table",
            "x_grid": xg6,
            "y_grid": yg6,
            "cdf_matrix": cdf6_num,
            "event_mode": "linear",
            "a": 1,
            "b": 1,
            "op_e": "gt",
            "t": 1,
            "cond_mode": "linear_cond",
            "a_c": 1,
            "b_c": 1,
            "t_c": 2,
        },
        question=(
            r"A discrete bivariate pair $(X, Y)$ on $\{0, 1, 2\} \times \{0, 1, 2\}$ has joint CDF $F(x, y)$ "
            r"given by rows $x = 0, 1, 2$ and columns $y = 0, 1, 2$: "
            r"row $x=0$: $(1/12, 3/12, 4/12)$; row $x=1$: $(3/12, 7/12, 9/12)$; row $x=2$: $(4/12, 9/12, 1)$. "
            r"Find $\mathbb{P}(X + Y > 1 \mid X + Y \le 2)$."
        ),
        answer_exact="4/9",
        compute_fn=lambda: v6,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $(X, Y)$ be supported on $\{0, 1, 2\}^2$ with the given joint CDF $F(x, y)$. "
            r"We seek $\mathbb{P}(X + Y > 1 \mid X + Y \le 2)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Recover the joint PMF via $p_{X,Y}(x_i, y_j) = F_{i,j} - F_{i-1,j} - F_{i,j-1} + F_{i-1,j-1}$, "
            r"and apply $\mathbb{P}(E \mid C) = \frac{\mathbb{P}(E \cap C)}{\mathbb{P}(C)}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Differencing $F$ yields the PMF table (in twelfths): row $x=0$: $(1, 2, 1)$; row $x=1$: $(2, 2, 1)$; "
            r"row $x=2$: $(1, 1, 1)$. "
            r"The conditioning event $C = \{X + Y \le 2\}$ contains $(0,0), (0,1), (0,2), (1,0), (1,1), (2,0)$, with "
            r"$\mathbb{P}(C) = \frac{1 + 2 + 1 + 2 + 2 + 1}{12} = \frac{9}{12}$. "
            r"The intersection $E \cap C = \{X + Y = 2\}$ consists of $(0,2), (1,1), (2,0)$, with "
            r"$\mathbb{P}(E \cap C) = \frac{1 + 2 + 1}{12} = \frac{4}{12}$. Thus:"
            "\n"
            r"$$\mathbb{P}(X + Y > 1 \mid X + Y \le 2) = \frac{4/12}{9/12} = \frac{4}{9}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{4}{9}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v6)}."
        ),
    )

    # 7. trap: cdf_table, linear (le), Y_eq (trap: using F(x,y0) instead of F(x,y0)-F(x,y0-1))
    xg7 = [1, 2, 3]
    yg7 = [1, 2, 3]
    cdf7_frac = [
        [Fraction(1, 10), Fraction(2, 10), Fraction(4, 10)],
        [Fraction(2, 10), Fraction(5, 10), Fraction(8, 10)],
        [Fraction(3, 10), Fraction(7, 10), Fraction(1, 1)],
    ]
    pmf7 = _pmf_from_cdf(cdf7_frac)
    # row0: 1,1,2; row1: 1,2,1; row2: 1,1,1 (in tenths).
    # P(X <= 2 | Y = 2): P(Y=2) = F(3,2)-F(3,1) = 0.7 - 0.3 = 0.4.
    # P(X <= 2, Y = 2) = F(2,2) - F(2,1) = 0.5 - 0.2 = 0.3. Ratio = 3/4.
    # (Trap: using F(2,2)/F(3,2) = 5/7 instead of (F(2,2)-F(2,1))/(F(3,2)-F(3,1)) = 3/4).
    num7, den7, ans7 = _solve_g01(
        xg7, yg7, pmf7, "linear", "Y_eq", a=1, b=0, op_e="le", t=2, y0=2
    )
    assert ans7 == Fraction(3, 4)
    v7 = float(ans7)
    cdf7_num = [[float(c) for c in row] for row in cdf7_frac]
    pb.add(
        7,
        bucket="trap",
        trap_tag="wrong_cdf_slice_differencing",
        mode_tags=["cdf_table", "linear", "le", "Y_eq"],
        params={
            "spec_mode": "cdf_table",
            "x_grid": xg7,
            "y_grid": yg7,
            "cdf_matrix": cdf7_num,
            "event_mode": "linear",
            "a": 1,
            "b": 0,
            "op_e": "le",
            "t": 2,
            "cond_mode": "Y_eq",
            "y0": 2,
        },
        question=(
            r"A discrete pair $(X, Y)$ on $\{1, 2, 3\}^2$ has joint CDF $F(x, y)$ given by rows $x = 1, 2, 3$ "
            r"and columns $y = 1, 2, 3$: row $x=1$: $(0.1, 0.2, 0.4)$; row $x=2$: $(0.2, 0.5, 0.8)$; "
            r"row $x=3$: $(0.3, 0.7, 1.0)$. Find $\mathbb{P}(X \le 2 \mid Y = 2)$."
        ),
        answer_exact="3/4",
        compute_fn=lambda: v7,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $(X, Y)$ be supported on $\{1, 2, 3\}^2$ with joint CDF $F(x, y)$. "
            r"We seek the conditional probability $\mathbb{P}(X \le 2 \mid Y = 2)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Because $F(x, y) = \mathbb{P}(X \le x, Y \le y)$ is cumulative in $Y$ as well as $X$, we must "
            r"difference in $Y$ to isolate $\{Y = 2\}$:"
            "\n"
            r"$$\mathbb{P}(X \le 2, Y = 2) = F(2, 2) - F(2, 1), \qquad \mathbb{P}(Y = 2) = F(3, 2) - F(3, 1).$$"
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Using the table values:"
            "\n"
            r"$$\mathbb{P}(X \le 2, Y = 2) = 0.5 - 0.2 = 0.3, \qquad \mathbb{P}(Y = 2) = 0.7 - 0.3 = 0.4.$$"
            "\n"
            r"Dividing gives $\mathbb{P}(X \le 2 \mid Y = 2) = \frac{0.3}{0.4} = \frac{3}{4}$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{3}{4}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v7)}."
        ),
    )

    # 8. trap: pmf_kernel, product_vs_indep, none (correlated pair where E[XY] != E[X]E[Y])
    xg8 = [1, 2, 3]
    yg8 = [1, 2, 3]
    k8 = [[6, 1, 1], [1, 2, 1], [1, 1, 6]]  # sum = 20, strong positive correlation, symmetric!
    pmf8 = _pmf_from_kernel(k8)
    ex8, ey8 = _moments(xg8, yg8, pmf8)
    # By symmetry, E[X] = E[Y] = 2, so E[X]E[Y] = 4.
    # Pairs with xy > 4: (2,3):1, (3,2):1, (3,3):6 -> sum = 8/20 = 2/5.
    num8, den8, ans8 = _solve_g01(
        xg8, yg8, pmf8, "product_vs_indep", "none", e_x=ex8, e_y=ey8
    )
    assert ex8 == 2 and ey8 == 2 and ans8 == Fraction(2, 5)
    v8 = float(ans8)
    pb.add(
        8,
        bucket="trap",
        trap_tag="independence_assumed_for_product",
        mode_tags=["pmf_kernel", "product_vs_indep", "none"],
        params={
            "spec_mode": "pmf_kernel",
            "x_grid": xg8,
            "y_grid": yg8,
            "kernel_matrix": k8,
            "event_mode": "product_vs_indep",
            "e_x": float(ex8),
            "e_y": float(ey8),
            "cond_mode": "none",
        },
        question=(
            r"Two correlated discrete scores $(X, Y)$ on $\{1, 2, 3\} \times \{1, 2, 3\}$ have unnormalized "
            r"joint PMF kernel $K(x, y)$ given by rows $x = 1, 2, 3$: row $x=1$: $(6, 1, 1)$; "
            r"row $x=2$: $(1, 2, 1)$; row $x=3$: $(1, 1, 6)$, so $p_{X,Y}(x, y) = c\,K(x, y)$. "
            r"Find $\mathbb{P}\big(XY > \mathbb{E}[X]\,\mathbb{E}[Y]\big)$."
        ),
        answer_exact="2/5",
        compute_fn=lambda: v8,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $(X, Y)$ be supported on $\{1, 2, 3\}^2$ with $p_{X,Y}(x, y) = c\,K(x, y)$. "
            r"We seek $\mathbb{P}(XY > \mathbb{E}[X]\mathbb{E}[Y])$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Normalize the kernel, compute the marginal means $\mathbb{E}[X]$ and $\mathbb{E}[Y]$, and sum "
            r"the true joint probabilities $p_{X,Y}(x, y)$ over all pairs with $xy > \mathbb{E}[X]\mathbb{E}[Y]$ "
            r"(not assuming independence)."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"The kernel entries sum to $8 + 4 + 8 = 20$, so $c = \frac{1}{20}$. The marginal PMFs are both "
            r"$p_X(1) = p_X(3) = \frac{8}{20} = \frac{2}{5}$ and $p_X(2) = \frac{4}{20} = \frac{1}{5}$ "
            r"(and identically for $Y$), so $\mathbb{E}[X] = \mathbb{E}[Y] = 2$ and $\mathbb{E}[X]\mathbb{E}[Y] = 4$. "
            r"The pairs with $xy > 4$ are $(2, 3)$, $(3, 2)$, and $(3, 3)$, whose kernel values sum to $1 + 1 + 6 = 8$. "
            r"Hence:"
            "\n"
            r"$$\mathbb{P}(XY > 4) = \frac{8}{20} = \frac{2}{5}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{2}{5}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v8)}."
        ),
    )

    # 9. twin of 001: pmf_kernel, linear (ge), Y_eq
    xg9 = [2, 3, 4]
    yg9 = [1, 2]
    k9 = [[4, 5], [6, 7], [8, 9]]  # K(x,y) = 2x + y - 1? Wait: 2(2)+1-1=4, 2(2)+2-1=5, 2(3)+1-1=6, 2(3)+2-1=7, 2(4)+1-1=8, 2(4)+2-1=9!
    # Or simpler: K(x,y) = 2x + y: [[5,6],[7,8],[9,10]], sum = 45.
    k9 = [[5, 6], [7, 8], [9, 10]]
    pmf9 = _pmf_from_kernel(k9)
    num9, den9, ans9 = _solve_g01(xg9, yg9, pmf9, "linear", "Y_eq", a=1, b=0, op_e="ge", t=3, y0=2)
    # Y=2: 6 + 8 + 10 = 24. X >= 3 and Y=2: 8 + 10 = 18. Ratio = 18/24 = 3/4? Let's make y0=1 so 16/21!
    num9, den9, ans9 = _solve_g01(xg9, yg9, pmf9, "linear", "Y_eq", a=1, b=0, op_e="ge", t=3, y0=1)
    assert ans9 == Fraction(16, 21)
    v9 = float(ans9)
    pb.add(
        9,
        bucket="twin",
        twin_of="S06-G01-001",
        mode_tags=["pmf_kernel", "linear", "ge", "Y_eq"],
        params={
            "spec_mode": "pmf_kernel",
            "x_grid": xg9,
            "y_grid": yg9,
            "kernel_matrix": k9,
            "event_mode": "linear",
            "a": 1,
            "b": 0,
            "op_e": "ge",
            "t": 3,
            "cond_mode": "Y_eq",
            "y0": 1,
        },
        question=(
            r"In a logistics hub, daily crane requests $X \in \{2, 3, 4\}$ and forklift requests $Y \in \{1, 2\}$ "
            r"have joint PMF $p_{X,Y}(x, y) = c(2x + y)$ for a normalizing constant $c > 0$. "
            r"Find the conditional probability $\mathbb{P}(X \ge 3 \mid Y = 1)$."
        ),
        answer_exact="16/21",
        compute_fn=lambda: v9,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $(X, Y)$ be a discrete bivariate random pair on $\{2, 3, 4\} \times \{1, 2\}$ with "
            r"$p_{X,Y}(x, y) = c(2x + y)$. We seek $\mathbb{P}(X \ge 3 \mid Y = 1)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Normalize the joint PMF via $\sum_{x,y} p_{X,Y}(x, y) = 1$ and apply "
            r"$\mathbb{P}(X \ge 3 \mid Y = 1) = \frac{\mathbb{P}(X \ge 3, Y = 1)}{\mathbb{P}(Y = 1)}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Summing $K(x, y) = 2x + y$ over all six pairs gives $(5+6) + (7+8) + (9+10) = 45$, so $c = \frac{1}{45}$. "
            r"For $Y = 1$, $p_Y(1) = \frac{5 + 7 + 9}{45} = \frac{21}{45}$. "
            r"For $\{X \ge 3, Y = 1\}$, $\mathbb{P}(X \ge 3, Y = 1) = \frac{7 + 9}{45} = \frac{16}{45}$. Thus:"
            "\n"
            r"$$\mathbb{P}(X \ge 3 \mid Y = 1) = \frac{16/45}{21/45} = \frac{16}{21}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{16}{21}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v9)}."
        ),
    )

    # 10. twin of 007: cdf_table, linear (le), Y_eq
    xg10 = [0, 1, 2]
    yg10 = [0, 1, 2]
    cdf10_frac = [
        [Fraction(1, 20), Fraction(4, 20), Fraction(6, 20)],
        [Fraction(2, 20), Fraction(7, 20), Fraction(13, 20)],
        [Fraction(4, 20), Fraction(11, 20), Fraction(1, 1)],
    ]
    pmf10 = _pmf_from_cdf(cdf10_frac)
    num10, den10, ans10 = _solve_g01(
        xg10, yg10, pmf10, "linear", "Y_eq", a=1, b=0, op_e="le", t=1, y0=1
    )
    # P(X <= 1, Y = 1) = F(1,1) - F(1,0) = 0.35 - 0.10 = 0.25.
    # P(Y = 1) = F(2,1) - F(2,0) = 0.55 - 0.20 = 0.35. Ratio = 25/35 = 5/7.
    assert ans10 == Fraction(5, 7)
    v10 = float(ans10)
    cdf10_num = [[float(c) for c in row] for row in cdf10_frac]
    pb.add(
        10,
        bucket="twin",
        twin_of="S06-G01-007",
        mode_tags=["cdf_table", "linear", "le", "Y_eq"],
        params={
            "spec_mode": "cdf_table",
            "x_grid": xg10,
            "y_grid": yg10,
            "cdf_matrix": cdf10_num,
            "event_mode": "linear",
            "a": 1,
            "b": 0,
            "op_e": "le",
            "t": 1,
            "cond_mode": "Y_eq",
            "y0": 1,
        },
        question=(
            r"The numbers of minor flaws $X \in \{0, 1, 2\}$ and major flaws $Y \in \{0, 1, 2\}$ on a circuit board "
            r"have joint CDF $F(x, y)$ given by rows $x = 0, 1, 2$ and columns $y = 0, 1, 2$: "
            r"row $x=0$: $(0.05, 0.20, 0.30)$; row $x=1$: $(0.10, 0.35, 0.65)$; row $x=2$: $(0.20, 0.55, 1.00)$. "
            r"Find $\mathbb{P}(X \le 1 \mid Y = 1)$."
        ),
        answer_exact="5/7",
        compute_fn=lambda: v10,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $(X, Y)$ be supported on $\{0, 1, 2\}^2$ with the given joint CDF $F(x, y)$. "
            r"We seek $\mathbb{P}(X \le 1 \mid Y = 1)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Difference $F$ along $Y$ to isolate the event $\{Y = 1\}$:"
            "\n"
            r"$$\mathbb{P}(X \le 1, Y = 1) = F(1, 1) - F(1, 0), \qquad \mathbb{P}(Y = 1) = F(2, 1) - F(2, 0).$$"
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Substituting the table values:"
            "\n"
            r"$$\mathbb{P}(X \le 1, Y = 1) = 0.35 - 0.10 = 0.25, \qquad \mathbb{P}(Y = 1) = 0.55 - 0.20 = 0.35.$$"
            "\n"
            r"Hence $\mathbb{P}(X \le 1 \mid Y = 1) = \frac{0.25}{0.35} = \frac{5}{7}$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{5}{7}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v10)}."
        ),
    )

    return pb.build_list()


if __name__ == "__main__":
    rows = build()
    print(f"Built {len(rows)} valid records for S06-G01.")
