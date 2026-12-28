"""S06-G02: Multivariate Hypergeometric Sampling Without Replacement."""

from __future__ import annotations

import math
from fractions import Fraction
import sys
from pathlib import Path

ROOT = str(Path(__file__).resolve().parents[3])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from templates.author_lib import ProblemBuilder, fmt_p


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


def _solve_g02(
    pop_n: int,
    d1: int,
    d2: int,
    n: int,
    a: float,
    b: float,
    op_e: str,
    t: float,
    cond_mode: str,
    y0: int | None = None,
    m: int | None = None,
) -> tuple[Fraction, Fraction, Fraction]:
    d3 = pop_n - d1 - d2
    total_ways = math.comb(pop_n, n)
    num = 0
    den = 0
    fa = Fraction(str(a))
    fb = Fraction(str(b))
    ft = Fraction(str(t))
    for x in range(min(n, d1) + 1):
        for y in range(min(n - x, d2) + 1):
            z = n - x - y
            if z > d3:
                continue
            ways = math.comb(d1, x) * math.comb(d2, y) * math.comb(d3, z)
            if cond_mode == "none":
                in_c = True
            elif cond_mode == "Y_eq":
                in_c = (y == y0)
            elif cond_mode == "sum_le":
                in_c = (x + y <= int(m))  # type: ignore[arg-type]
            else:
                raise ValueError(cond_mode)
            if not in_c:
                continue
            den += ways
            if _eval_op(fa * x + fb * y, op_e, ft):
                num += ways
    p_c = Fraction(den, total_ways)
    assert p_c >= Fraction(3, 100), f"P(C)={float(p_c)} < 0.03"
    ans = Fraction(num, den)
    assert Fraction(1, 100) <= ans <= Fraction(99, 100), f"ans={float(ans)} out of [0.01,0.99]"
    return Fraction(num, total_ways), p_c, ans


def build() -> list[dict]:
    pb = ProblemBuilder("S06-G02")

    # 1. baseline: none, ge (X >= Y)
    _, _, ans1 = _solve_g02(20, 6, 5, 5, 1, -1, "ge", 0, "none")
    v1 = float(ans1)
    pb.add(
        1,
        bucket="baseline",
        mode_tags=["none", "ge"],
        params={
            "pop_n": 20,
            "d1": 6,
            "d2": 5,
            "n": 5,
            "a": 1,
            "b": -1,
            "op_e": "ge",
            "t": 0,
            "cond_mode": "none",
        },
        question=(
            r"A warehouse bin contains $20$ microcontrollers: $6$ Type A, $5$ Type B, and $9$ Type C. "
            r"An inspector selects $5$ microcontrollers uniformly at random without replacement. "
            r"Let $X$ and $Y$ be the numbers of Type A and Type B microcontrollers in the sample, respectively. "
            r"Find the exact probability $\mathbb{P}(X \ge Y)$."
        ),
        answer_exact=f"{ans1.numerator}/{ans1.denominator}",
        compute_fn=lambda: v1,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X$ and $Y$ be the counts of Type A and Type B items in a sample of size $n = 5$ drawn "
            r"without replacement from $N = 20$ items ($D_1 = 6$, $D_2 = 5$, $D_3 = 9$). We seek $\mathbb{P}(X - Y \ge 0)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"$(X, Y)$ follows a Multivariate Hypergeometric distribution:"
            "\n"
            r"$$p_{X,Y}(x, y) = \frac{\binom{6}{x}\binom{5}{y}\binom{9}{5 - x - y}}{\binom{20}{5}}, "
            r"\qquad x \le 6,\; y \le 5,\; x + y \le 5.$$"
            "\n"
            r"We sum $p_{X,Y}(x, y)$ over all feasible $(x, y)$ with $x \ge y$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"The total number of samples is $\binom{20}{5} = 15504$. Partitioning by $y \in \{0, 1, 2\}$ "
            r"(since $x \ge y$ and $x + y \le 5$ forces $y \le 2$):"
            "\n"
            r"- $y = 0$: $\sum_{x=0}^5 \binom{6}{x}\binom{9}{5-x} = 126 + 756 + 1260 + 720 + 135 + 6 = 3003$."
            "\n"
            r"- $y = 1$: $5\sum_{x=1}^4 \binom{6}{x}\binom{9}{4-x} = 5(504 + 540 + 180 + 15) = 5 \cdot 1239 = 6195$."
            "\n"
            r"- $y = 2$: $10\sum_{x=2}^3 \binom{6}{x}\binom{9}{3-x} = 10(15 \cdot 9 + 20 \cdot 1) = 1550$."
            "\n"
            r"Summing gives $3003 + 6195 + 1550 = 10748$ favorable samples, so $\mathbb{P}(X \ge Y) = \frac{10748}{15504} = \frac{2687}{3876}$."
            "\n\n"
            "**4. Exact Answer**\n"
            rf"$\frac{{{ans1.numerator}}}{{{ans1.denominator}}}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v1)}."
        ),
    )

    # 2. edge_mode: Y_eq, lt
    _, pc2, ans2 = _solve_g02(24, 8, 6, 6, 1, 0, "lt", 2, "Y_eq", y0=2)
    v2 = float(ans2)
    pb.add(
        2,
        bucket="edge_mode",
        mode_tags=["Y_eq", "lt"],
        params={
            "pop_n": 24,
            "d1": 8,
            "d2": 6,
            "n": 6,
            "a": 1,
            "b": 0,
            "op_e": "lt",
            "t": 2,
            "cond_mode": "Y_eq",
            "y0": 2,
        },
        question=(
            r"A deck of $24$ cards consists of $8$ red, $6$ blue, and $10$ green cards. "
            r"A hand of $6$ cards is dealt uniformly at random without replacement. "
            r"Let $X$ be the number of red cards and $Y$ the number of blue cards in the hand. "
            r"Find the conditional probability $\mathbb{P}(X < 2 \mid Y = 2)$."
        ),
        answer_exact=f"{ans2.numerator}/{ans2.denominator}",
        compute_fn=lambda: v2,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X$ and $Y$ be the numbers of red and blue cards in a hand of $n = 6$ drawn without replacement "
            r"from $N = 24$ cards ($D_1 = 8$, $D_2 = 6$, $D_3 = 10$). We seek $\mathbb{P}(X < 2 \mid Y = 2)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Conditioned on $\{Y = 2\}$, the remaining $n - 2 = 4$ cards are drawn without replacement from the "
            r"$N - D_2 = 18$ non-blue cards ($8$ red and $10$ green), so $X \mid \{Y = 2\} \sim \mathrm{Hyp}(18, 8, 4)$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"For $X < 2$, i.e. $X \in \{0, 1\}$:"
            "\n"
            r"$$\mathbb{P}(X < 2 \mid Y = 2) = \frac{\binom{8}{0}\binom{10}{4} + \binom{8}{1}\binom{10}{3}}{\binom{18}{4}} "
            r"= \frac{1 \cdot 210 + 8 \cdot 120}{3060} = \frac{1170}{3060} = \frac{13}{34}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            rf"$\frac{{{ans2.numerator}}}{{{ans2.denominator}}}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v2)}."
        ),
    )

    # 3. edge_mode: sum_le, eq (X - Y = 0 given X + Y <= 4)
    _, pc3, ans3 = _solve_g02(18, 6, 6, 5, 1, -1, "eq", 0, "sum_le", m=4)
    v3 = float(ans3)
    pb.add(
        3,
        bucket="edge_mode",
        mode_tags=["sum_le", "eq"],
        params={
            "pop_n": 18,
            "d1": 6,
            "d2": 6,
            "n": 5,
            "a": 1,
            "b": -1,
            "op_e": "eq",
            "t": 0,
            "cond_mode": "sum_le",
            "m": 4,
        },
        question=(
            r"An ecological survey tags $18$ fish in a pond: $6$ trout, $6$ perch, and $6$ carp. "
            r"A net captures $5$ fish uniformly at random without replacement. Let $X$ be the number of trout "
            r"and $Y$ the number of perch captured. Given that at most $4$ of the captured fish are trout or perch "
            r"($X + Y \le 4$), find the conditional probability that equal numbers of trout and perch are captured ($\mathbb{P}(X = Y \mid X + Y \le 4)$)."
        ),
        answer_exact=f"{ans3.numerator}/{ans3.denominator}",
        compute_fn=lambda: v3,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $(X, Y)$ be the counts of trout and perch in $n = 5$ draws without replacement from $N = 18$ "
            r"fish ($D_1 = 6, D_2 = 6, D_3 = 6$). We seek $\mathbb{P}(X - Y = 0 \mid X + Y \le 4)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Using the Multivariate Hypergeometric PMF, $\mathbb{P}(X = Y \mid X + Y \le 4) = \frac{\mathbb{P}(X = Y,\, X + Y \le 4)}{\mathbb{P}(X + Y \le 4)}$, "
            r"where $\mathbb{P}(X + Y \le 4) = 1 - \mathbb{P}(X + Y = 5) = 1 - \frac{\binom{12}{5}}{\binom{18}{5}}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"The total number of $5$-fish samples is $\binom{18}{5} = 8568$. "
            r"The number of samples with $X + Y = 5$ (no carp) is $\binom{12}{5} = 792$, so the conditioning event "
            r"$C = \{X + Y \le 4\}$ has $8568 - 792 = 7776$ equiprobable samples. "
            r"For $X = Y$ with $X + Y \le 4$, we need $x = y \in \{0, 1, 2\}$:"
            "\n"
            r"- $x = y = 0$: $\binom{6}{0}\binom{6}{0}\binom{6}{5} = 6$."
            "\n"
            r"- $x = y = 1$: $\binom{6}{1}\binom{6}{1}\binom{6}{3} = 36 \cdot 20 = 720$."
            "\n"
            r"- $x = y = 2$: $\binom{6}{2}\binom{6}{2}\binom{6}{1} = 225 \cdot 6 = 1350$."
            "\n"
            r"Summing gives $6 + 720 + 1350 = 2076$ favorable samples, so $\mathbb{P}(X = Y \mid X + Y \le 4) = \frac{2076}{7776} = \frac{173}{648}$."
            "\n\n"
            "**4. Exact Answer**\n"
            rf"$\frac{{{ans3.numerator}}}{{{ans3.denominator}}}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v3)}."
        ),
    )

    # 4. edge_mode: none, gt (2X - Y > 2)
    _, _, ans4 = _solve_g02(15, 5, 4, 4, 2, -1, "gt", 2, "none")
    v4 = float(ans4)
    pb.add(
        4,
        bucket="edge_mode",
        mode_tags=["none", "gt"],
        params={
            "pop_n": 15,
            "d1": 5,
            "d2": 4,
            "n": 4,
            "a": 2,
            "b": -1,
            "op_e": "gt",
            "t": 2,
            "cond_mode": "none",
        },
        question=(
            r"A committee of $4$ people is chosen uniformly at random without replacement from $15$ applicants: "
            r"$5$ engineers, $4$ designers, and $6$ analysts. Let $X$ and $Y$ denote the numbers of engineers "
            r"and designers on the committee, respectively. Find $\mathbb{P}(2X - Y > 2)$."
        ),
        answer_exact=f"{ans4.numerator}/{ans4.denominator}",
        compute_fn=lambda: v4,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $(X, Y)$ be the counts of engineers and designers in a sample of size $n = 4$ drawn without "
            r"replacement from $N = 15$ ($D_1 = 5, D_2 = 4, D_3 = 6$). We seek $\mathbb{P}(2X - Y > 2)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Sum the Multivariate Hypergeometric probabilities $\frac{\binom{5}{x}\binom{4}{y}\binom{6}{4-x-y}}{\binom{15}{4}}$ "
            r"over all integer pairs $(x, y)$ with $x + y \le 4$ and $2x - y > 2$ (equivalently $2x - y \ge 3$)."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Here $\binom{15}{4} = 1365$. The feasible pairs $(x, y)$ satisfying $2x - y \ge 3$ and $x + y \le 4$ are:"
            "\n"
            r"- $x = 2, y = 0$: $\binom{5}{2}\binom{4}{0}\binom{6}{2} = 10 \cdot 1 \cdot 15 = 150$."
            "\n"
            r"- $x = 2, y = 1$: $\binom{5}{2}\binom{4}{1}\binom{6}{1} = 10 \cdot 4 \cdot 6 = 240$."
            "\n"
            r"- $x = 3, y = 0$: $\binom{5}{3}\binom{4}{0}\binom{6}{1} = 10 \cdot 1 \cdot 6 = 60$."
            "\n"
            r"- $x = 3, y = 1$: $\binom{5}{3}\binom{4}{1}\binom{6}{0} = 10 \cdot 4 \cdot 1 = 40$."
            "\n"
            r"- $x = 4, y = 0$: $\binom{5}{4}\binom{4}{0}\binom{6}{0} = 5 \cdot 1 \cdot 1 = 5$."
            "\n"
            r"Total favorable committees: $150 + 240 + 60 + 40 + 5 = 495$, so $\mathbb{P}(2X - Y > 2) = \frac{495}{1365} = \frac{33}{91}$."
            "\n\n"
            "**4. Exact Answer**\n"
            rf"$\frac{{{ans4.numerator}}}{{{ans4.denominator}}}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v4)}."
        ),
    )

    # 5. trap: none, le (X + Y <= 1 in small N=16 without replacement; trap: using Multinomial with-replacement)
    _, _, ans5 = _solve_g02(16, 5, 5, 4, 1, 1, "le", 1, "none")
    v5 = float(ans5)
    pb.add(
        5,
        bucket="trap",
        trap_tag="with_replacement_multinomial",
        mode_tags=["none", "le"],
        params={
            "pop_n": 16,
            "d1": 5,
            "d2": 5,
            "n": 4,
            "a": 1,
            "b": 1,
            "op_e": "le",
            "t": 1,
            "cond_mode": "none",
        },
        question=(
            r"A box holds $16$ batteries: $5$ lithium, $5$ alkaline, and $6$ nickel-cadmium. "
            r"Four batteries are drawn at random without replacement. Let $X$ be the number of lithium "
            r"batteries and $Y$ the number of alkaline batteries drawn. Find $\mathbb{P}(X + Y \le 1)$."
        ),
        answer_exact=f"{ans5.numerator}/{ans5.denominator}",
        compute_fn=lambda: v5,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $(X, Y)$ be the counts of lithium and alkaline batteries in $n = 4$ draws without replacement "
            r"from $N = 16$ batteries ($D_1 = 5, D_2 = 5, D_3 = 6$). We seek $\mathbb{P}(X + Y \le 1)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Because sampling is without replacement from a small finite lot, we must use the Hypergeometric "
            r"distribution (not the Multinomial with-replacement approximation). Since $X + Y \le 1$ depends only "
            r"on the total count $W = X + Y$ from the $D_1 + D_2 = 10$ non-NiCd batteries, $W \sim \mathrm{Hyp}(16, 10, 4)$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Here $\binom{16}{4} = 1820$. Counting outcomes with $W = X + Y \in \{0, 1\}$:"
            "\n"
            r"- $X + Y = 0$ (all $4$ NiCd): $\binom{10}{0}\binom{6}{4} = 15$."
            "\n"
            r"- $X + Y = 1$ ($1$ lithium or alkaline, $3$ NiCd): $\binom{10}{1}\binom{6}{3} = 10 \cdot 20 = 200$."
            "\n"
            r"Thus $\mathbb{P}(X + Y \le 1) = \frac{15 + 200}{1820} = \frac{215}{1820} = \frac{43}{364}$."
            "\n\n"
            "**4. Exact Answer**\n"
            rf"$\frac{{{ans5.numerator}}}{{{ans5.denominator}}}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v5)}."
        ),
    )

    # 6. trap: Y_eq, ge (X >= 2 | Y = 3 with N=18, D1=6, D2=5, n=5)
    _, pc6, ans6 = _solve_g02(18, 6, 5, 5, 1, 0, "ge", 2, "Y_eq", y0=3)
    v6 = float(ans6)
    pb.add(
        6,
        bucket="trap",
        trap_tag="ignored_dependence_in_hypergeometric",
        mode_tags=["Y_eq", "ge"],
        params={
            "pop_n": 18,
            "d1": 6,
            "d2": 5,
            "n": 5,
            "a": 1,
            "b": 0,
            "op_e": "ge",
            "t": 2,
            "cond_mode": "Y_eq",
            "y0": 3,
        },
        question=(
            r"A batch of $18$ vials contains $6$ Type I, $5$ Type II, and $7$ Type III vials. "
            r"A technician draws $5$ vials uniformly at random without replacement. Let $X$ be the count of "
            r"Type I vials and $Y$ the count of Type II vials in the sample. Find $\mathbb{P}(X \ge 2 \mid Y = 3)$."
        ),
        answer_exact=f"{ans6.numerator}/{ans6.denominator}",
        compute_fn=lambda: v6,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $(X, Y)$ be the counts of Type I and Type II vials in $n = 5$ draws without replacement "
            r"from $N = 18$ vials ($D_1 = 6, D_2 = 5, D_3 = 7$). We seek $\mathbb{P}(X \ge 2 \mid Y = 3)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Conditioned on $\{Y = 3\}$, $X$ and $Y$ are dependent because $X + Y \le 5$: only $n - 3 = 2$ "
            r"slots remain in the sample, drawn without replacement from the $N - D_2 = 13$ non-Type-II vials "
            r"($6$ Type I and $7$ Type III). Hence $X \mid \{Y = 3\} \sim \mathrm{Hyp}(13, 6, 2)$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Since at most $2$ slots remain, $\{X \ge 2\} \cap \{Y = 3\} = \{X = 2, Y = 3\}$, so:"
            "\n"
            r"$$\mathbb{P}(X \ge 2 \mid Y = 3) = \mathbb{P}(X = 2 \mid Y = 3) = \frac{\binom{6}{2}\binom{7}{0}}{\binom{13}{2}} = \frac{15}{78} = \frac{5}{26}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            rf"$\frac{{{ans6.numerator}}}{{{ans6.denominator}}}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v6)}."
        ),
    )

    # 7. twin of 001: none, ge
    _, _, ans7 = _solve_g02(22, 7, 6, 5, 1, -1, "ge", 0, "none")
    v7 = float(ans7)
    pb.add(
        7,
        bucket="twin",
        twin_of="S06-G02-001",
        mode_tags=["none", "ge"],
        params={
            "pop_n": 22,
            "d1": 7,
            "d2": 6,
            "n": 5,
            "a": 1,
            "b": -1,
            "op_e": "ge",
            "t": 0,
            "cond_mode": "none",
        },
        question=(
            r"A university library shelf holds $22$ statistics books: $7$ hardcover, $6$ paperback, and $9$ spiral-bound. "
            r"A student selects $5$ books uniformly at random without replacement. Let $X$ be the number of hardcover "
            r"books and $Y$ the number of paperback books chosen. Find $\mathbb{P}(X \ge Y)$."
        ),
        answer_exact=f"{ans7.numerator}/{ans7.denominator}",
        compute_fn=lambda: v7,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $(X, Y)$ be the counts of hardcover and paperback books in $n = 5$ draws without replacement "
            r"from $N = 22$ books ($D_1 = 7, D_2 = 6, D_3 = 9$). We seek $\mathbb{P}(X - Y \ge 0)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Using the Multivariate Hypergeometric PMF, $\mathbb{P}(X \ge Y) = \sum_{y=0}^2 \sum_{x=y}^{5-y} "
            r"\frac{\binom{7}{x}\binom{6}{y}\binom{9}{5-x-y}}{\binom{22}{5}}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Here $\binom{22}{5} = 26334$. Summing by $y$:"
            "\n"
            r"- $y = 0$: $\sum_{x=0}^5 \binom{7}{x}\binom{9}{5-x} = \binom{16}{5} = 4368$."
            "\n"
            r"- $y = 1$: $6\sum_{x=1}^4 \binom{7}{x}\binom{9}{4-x} = 6(588 + 756 + 315 + 35) = 6 \cdot 1694 = 10164$."
            "\n"
            r"- $y = 2$: $15\sum_{x=2}^3 \binom{7}{x}\binom{9}{3-x} = 15(21 \cdot 9 + 35 \cdot 1) = 15 \cdot 224 = 3360$."
            "\n"
            r"Total favorable outcomes: $4368 + 10164 + 3360 = 17892$, giving $\frac{17892}{26334} = \frac{2982}{4389} = \frac{994}{1463} = \frac{142}{209}$."
            "\n\n"
            "**4. Exact Answer**\n"
            rf"$\frac{{{ans7.numerator}}}{{{ans7.denominator}}}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v7)}."
        ),
    )

    # 8. twin of 006: Y_eq, ge
    _, pc8, ans8 = _solve_g02(20, 7, 5, 5, 1, 0, "ge", 2, "Y_eq", y0=2)
    v8 = float(ans8)
    pb.add(
        8,
        bucket="twin",
        twin_of="S06-G02-006",
        mode_tags=["Y_eq", "ge"],
        params={
            "pop_n": 20,
            "d1": 7,
            "d2": 5,
            "n": 5,
            "a": 1,
            "b": 0,
            "op_e": "ge",
            "t": 2,
            "cond_mode": "Y_eq",
            "y0": 2,
        },
        question=(
            r"A blood bank stores $20$ units: $7$ Type O, $5$ Type A, and $8$ Type B. "
            r"Five units are selected uniformly at random without replacement. Let $X$ be the number of Type O units "
            r"and $Y$ the number of Type A units selected. Find $\mathbb{P}(X \ge 2 \mid Y = 2)$."
        ),
        answer_exact=f"{ans8.numerator}/{ans8.denominator}",
        compute_fn=lambda: v8,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $(X, Y)$ be the counts of Type O and Type A units in $n = 5$ draws without replacement "
            r"from $N = 20$ units ($D_1 = 7, D_2 = 5, D_3 = 8$). We seek $\mathbb{P}(X \ge 2 \mid Y = 2)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Conditioned on $\{Y = 2\}$, the remaining $n - 2 = 3$ units are drawn without replacement from the "
            r"$N - D_2 = 15$ non-Type-A units ($7$ Type O and $8$ Type B), so $X \mid \{Y = 2\} \sim \mathrm{Hyp}(15, 7, 3)$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Summing over $X \in \{2, 3\}$:"
            "\n"
            r"$$\mathbb{P}(X \ge 2 \mid Y = 2) = \frac{\binom{7}{2}\binom{8}{1} + \binom{7}{3}\binom{8}{0}}{\binom{15}{3}} "
            r"= \frac{21 \cdot 8 + 35 \cdot 1}{455} = \frac{203}{455} = \frac{29}{65}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            rf"$\frac{{{ans8.numerator}}}{{{ans8.denominator}}}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v8)}."
        ),
    )

    return pb.build_list()


if __name__ == "__main__":
    rows = build()
    print(f"Built {len(rows)} valid records for S06-G02.")
