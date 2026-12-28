"""S02-G01: Conditional Sample-Space Filtering on Discrete Die Rolls and Tuples."""

from __future__ import annotations

from fractions import Fraction
from itertools import product
import sys
from pathlib import Path

ROOT = str(Path(__file__).resolve().parents[3])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from templates.author_lib import ProblemBuilder, fmt_p


def _solve_g01(
    n: int,
    s: int,
    w: list[Fraction] | None,
    cond_mode: str,
    target_mode: str,
    *,
    d: int | None = None,
    r: int | None = None,
    a_c: int | None = None,
    b_c: int | None = None,
    x_0: int | None = None,
    t: int | None = None,
    delta: int | None = None,
    k_e: int | None = None,
) -> tuple[Fraction, Fraction, Fraction]:
    """Return (P(E and C), P(C), P(E | C)) as exact Fractions."""
    weights = [Fraction(1, s)] * s if w is None else w
    assert sum(weights) == 1

    p_c = Fraction(0, 1)
    p_ec = Fraction(0, 1)

    for tup in product(range(1, s + 1), repeat=n):
        prob = Fraction(1, 1)
        for x in tup:
            prob *= weights[x - 1]
        total = sum(tup)

        if cond_mode == "sum_mod":
            in_c = (total % d) == r
        elif cond_mode == "sum_range":
            in_c = a_c <= total <= b_c
        elif cond_mode == "coord_eq":
            in_c = tup[0] == x_0
        else:
            raise ValueError(cond_mode)

        if not in_c:
            continue
        p_c += prob

        if target_mode == "all_eq":
            in_e = all(x == t for x in tup)
        elif target_mode == "abs_diff_eq":
            in_e = abs(tup[0] - tup[1]) == delta
        elif target_mode == "sum_ge":
            in_e = total >= k_e
        else:
            raise ValueError(target_mode)

        if in_e:
            p_ec += prob

    assert p_c >= Fraction(3, 100), f"P(C)={float(p_c)} < 0.03"
    ans = p_ec / p_c
    assert Fraction(1, 100) <= ans <= Fraction(99, 100), f"ans={float(ans)} out of [0.01, 0.99]"
    return p_ec, p_c, ans


def build() -> list[dict]:
    pb = ProblemBuilder("S02-G01")

    # 1. baseline: sum_mod + all_eq
    pec1, pc1, ans1 = _solve_g01(2, 6, None, "sum_mod", "all_eq", d=4, r=0, t=2)
    assert (pec1, pc1, ans1) == (Fraction(1, 36), Fraction(9, 36), Fraction(1, 9))
    v1 = float(ans1)
    pb.add(
        1,
        bucket="baseline",
        mode_tags=["sum_mod", "all_eq"],
        params={
            "n": 2, "s": 6, "w": None,
            "cond_mode": "sum_mod", "d": 4, "r": 0,
            "target_mode": "all_eq", "t": 2,
        },
        question=(
            r"In a tabletop board game, two fair $6$-sided dice are rolled independently, "
            r"producing outcomes $(X_1, X_2) \in \{1, \dots, 6\}^2$. Given that the sum $S = X_1 + X_2$ "
            r"is divisible by $4$ (i.e., $S \equiv 0 \pmod 4$), what is the conditional probability "
            r"that both dice show $2$?"
        ),
        answer_exact="1/9",
        compute_fn=lambda v=v1: v,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X_1, X_2 \stackrel{\text{i.i.d.}}{\sim} \mathrm{DU}(1, 6)$ be the outcomes of the two fair dice, "
            r"with $S = X_1 + X_2$. Let $C = \{S \equiv 0 \pmod 4\} = \{S \in \{4, 8, 12\}\}$ and "
            r"$E = \{X_1 = 2, X_2 = 2\}$. We seek $\mathbb{P}(E \mid C)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By Definition 2.1 of Conditional Probability in the classical uniform sample space $\Omega = \{1,\dots,6\}^2$ ($|\Omega|=36$):"
            "\n"
            r"$$\mathbb{P}(E \mid C) = \frac{\#(E \cap C)}{\#C}.$$"
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"The outcomes in $C$ are those with $S = 4$ ($\{(1,3),(2,2),(3,1)\}$, count $3$), "
            r"$S = 8$ ($\{(2,6),(3,5),(4,4),(5,3),(6,2)\}$, count $5$), and $S = 12$ ($\{(6,6)\}$, count $1$). "
            r"Thus $\#C = 3 + 5 + 1 = 9$. The intersection is $E \cap C = \{(2, 2)\}$, so $\#(E \cap C) = 1$."
            "\n"
            r"$$\mathbb{P}(E \mid C) = \frac{1}{9}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{1}{9}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v1)}."
        ),
    )

    # 2. edge_mode: sum_range + abs_diff_eq
    pec2, pc2, ans2 = _solve_g01(2, 8, None, "sum_range", "abs_diff_eq", a_c=7, b_c=11, delta=3)
    assert (pec2, pc2, ans2) == (Fraction(6, 64), Fraction(34, 64), Fraction(3, 17))
    v2 = float(ans2)
    pb.add(
        2,
        bucket="edge_mode",
        mode_tags=["sum_range", "abs_diff_eq"],
        params={
            "n": 2, "s": 8, "w": None,
            "cond_mode": "sum_range", "a_c": 7, "b_c": 11,
            "target_mode": "abs_diff_eq", "delta": 3,
        },
        question=(
            r"An RPG player rolls two fair $8$-sided dice independently, yielding $(X_1, X_2) \in \{1, \dots, 8\}^2$. "
            r"Given that their sum $S = X_1 + X_2$ lies between $7$ and $11$ inclusive ($7 \le S \le 11$), "
            r"what is the conditional probability that the two dice differ by exactly $3$ (i.e., $|X_1 - X_2| = 3$)?"
        ),
        answer_exact="3/17",
        compute_fn=lambda v=v2: v,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X_1, X_2 \stackrel{\text{i.i.d.}}{\sim} \mathrm{DU}(1, 8)$ and $S = X_1 + X_2$. "
            r"Define $C = \{7 \le S \le 11\}$ and $E = \{|X_1 - X_2| = 3\}$. We seek $\mathbb{P}(E \mid C)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Since all $8^2 = 64$ ordered pairs are equally likely, $\mathbb{P}(E \mid C) = \frac{\#(E \cap C)}{\#C}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"For $s \in \{7, 8, 9, 10, 11\}$ on $\{1, \dots, 8\}^2$, the number of ordered pairs summing to $s$ is "
            r"$6, 7, 8, 7, 6$ respectively, giving $\#C = 6 + 7 + 8 + 7 + 6 = 34$. "
            r"The ordered pairs with $|X_1 - X_2| = 3$ and $7 \le X_1 + X_2 \le 11$ are "
            r"$(2,5), (5,2)$ (sum $7$), $(3,6), (6,3)$ (sum $9$), and $(4,7), (7,4)$ (sum $11$), so $\#(E \cap C) = 6$."
            "\n"
            r"$$\mathbb{P}(E \mid C) = \frac{6}{34} = \frac{3}{17}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{3}{17}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v2)}."
        ),
    )

    # 3. edge_mode: coord_eq + sum_ge (n=3)
    pec3, pc3, ans3 = _solve_g01(3, 6, None, "coord_eq", "sum_ge", x_0=4, k_e=13)
    assert (pec3, pc3, ans3) == (Fraction(10, 216), Fraction(36, 216), Fraction(5, 18))
    v3 = float(ans3)
    pb.add(
        3,
        bucket="edge_mode",
        mode_tags=["coord_eq", "sum_ge"],
        params={
            "n": 3, "s": 6, "w": None,
            "cond_mode": "coord_eq", "x_0": 4,
            "target_mode": "sum_ge", "k_e": 13,
        },
        question=(
            r"Three independent fair $6$-sided dice are rolled, producing $(X_1, X_2, X_3) \in \{1, \dots, 6\}^3$ "
            r"with total sum $S = X_1 + X_2 + X_3$. Given that the first die shows $X_1 = 4$, "
            r"what is the conditional probability that the total sum is at least $13$ ($S \ge 13$)?"
        ),
        answer_exact="5/18",
        compute_fn=lambda v=v3: v,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X_1, X_2, X_3 \stackrel{\text{i.i.d.}}{\sim} \mathrm{DU}(1, 6)$ and $S = X_1 + X_2 + X_3$. "
            r"Let $C = \{X_1 = 4\}$ and $E = \{S \ge 13\}$. We seek $\mathbb{P}(E \mid C)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By independence of $X_1$ from $(X_2, X_3)$, conditioning on $X_1 = 4$ reduces $S \ge 13$ to $X_2 + X_3 \ge 9$, "
            r"evaluated over the $6^2 = 36$ equally likely pairs $(X_2, X_3) \in \{1, \dots, 6\}^2$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Among the $36$ pairs $(X_2, X_3)$, the counts for $X_2 + X_3 = 9, 10, 11, 12$ are $4, 3, 2, 1$ respectively, "
            r"giving $4 + 3 + 2 + 1 = 10$ favorable outcomes."
            "\n"
            r"$$\mathbb{P}(S \ge 13 \mid X_1 = 4) = \mathbb{P}(X_2 + X_3 \ge 9) = \frac{10}{36} = \frac{5}{18}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{5}{18}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v3)}."
        ),
    )

    # 4. edge_mode: non-uniform weighted die, sum_mod + sum_ge
    w4 = [Fraction(1, 10), Fraction(2, 10), Fraction(3, 10), Fraction(4, 10)]
    pec4, pc4, ans4 = _solve_g01(3, 4, w4, "sum_mod", "sum_ge", d=3, r=1, k_e=10)
    v4 = float(ans4)
    pb.add(
        4,
        bucket="edge_mode",
        mode_tags=["sum_mod", "sum_ge"],
        params={
            "n": 3, "s": 4, "w": [0.1, 0.2, 0.3, 0.4],
            "cond_mode": "sum_mod", "d": 3, "r": 1,
            "target_mode": "sum_ge", "k_e": 10,
        },
        question=(
            r"A weighted $4$-sided prize spinner lands on faces $1, 2, 3, 4$ with probabilities "
            r"$0.1, 0.2, 0.3, 0.4$ respectively. It is spun $3$ times independently, giving $(X_1, X_2, X_3)$ "
            r"and total score $S = X_1 + X_2 + X_3$. Given that $S \equiv 1 \pmod 3$, what is the conditional "
            r"probability that $S \ge 10$?"
        ),
        answer_exact=f"{ans4.numerator}/{ans4.denominator}",
        compute_fn=lambda v=v4: v,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X_1, X_2, X_3$ be i.i.d. on $\{1, 2, 3, 4\}$ with PMF $w = (0.1, 0.2, 0.3, 0.4)$, "
            r"and $S = X_1 + X_2 + X_3$. Let $C = \{S \equiv 1 \pmod 3\} = \{S \in \{4, 7, 10\}\}$ and "
            r"$E = \{S \ge 10\}$. We seek $\mathbb{P}(E \mid C)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By Definition 2.1 and independence, $\mathbb{P}(E \mid C) = \frac{\mathbb{P}(E \cap C)}{\mathbb{P}(C)}$, "
            r"where each tuple $(x_1, x_2, x_3)$ has probability $w_{x_1} w_{x_2} w_{x_3}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Computing the exact sum probabilities for $S \in \{4, 7, 10\}$:"
            "\n"
            r"- $S = 4$: permutations of $(1,1,2)$ give $3(0.1)^2(0.2) = 0.006$."
            "\n"
            r"- $S = 7$: permutations of $(1,2,4)$ give $6(0.1)(0.2)(0.4) = 0.048$; "
            r"permutations of $(1,3,3)$ give $3(0.1)(0.3)^2 = 0.027$; "
            r"permutations of $(2,2,3)$ give $3(0.2)^2(0.3) = 0.036$. Total $\mathbb{P}(S=7) = 0.111$."
            "\n"
            r"- $S = 10$: permutations of $(2,4,4)$ give $3(0.2)(0.4)^2 = 0.096$; "
            r"permutations of $(3,3,4)$ give $3(0.3)^2(0.4) = 0.108$. Total $\mathbb{P}(S=10) = 0.204$."
            "\n"
            r"Hence $\mathbb{P}(C) = 0.006 + 0.111 + 0.204 = 0.321 = \frac{321}{1000}$, and "
            r"$\mathbb{P}(E \cap C) = \mathbb{P}(S = 10) = 0.204 = \frac{204}{1000}$."
            "\n"
            r"$$\mathbb{P}(E \mid C) = \frac{204}{321} = \frac{68}{107}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            rf"$\frac{{{ans4.numerator}}}{{{ans4.denominator}}}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v4)}."
        ),
    )

    # 5. trap: ordered_vs_unordered_pairs
    pec5, pc5, ans5 = _solve_g01(2, 6, None, "sum_range", "abs_diff_eq", a_c=6, b_c=8, delta=0)
    assert (pec5, pc5, ans5) == (Fraction(2, 36), Fraction(16, 36), Fraction(1, 8))
    v5 = float(ans5)
    pb.add(
        5,
        bucket="trap",
        trap_tag="ordered_vs_unordered_pairs",
        mode_tags=["sum_range", "abs_diff_eq"],
        params={
            "n": 2, "s": 6, "w": None,
            "cond_mode": "sum_range", "a_c": 6, "b_c": 8,
            "target_mode": "abs_diff_eq", "delta": 0,
        },
        question=(
            r"Two fair $6$-sided dice are rolled independently, giving $(X_1, X_2) \in \{1, \dots, 6\}^2$. "
            r"Given that the sum $S = X_1 + X_2$ satisfies $6 \le S \le 8$, what is the conditional probability "
            r"that the two dice show the same number (i.e., $|X_1 - X_2| = 0$)?"
        ),
        answer_exact="1/8",
        compute_fn=lambda v=v5: v,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X_1, X_2 \stackrel{\text{i.i.d.}}{\sim} \mathrm{DU}(1, 6)$ and $S = X_1 + X_2$. "
            r"Let $C = \{6 \le S \le 8\}$ and $E = \{|X_1 - X_2| = 0\} = \{X_1 = X_2\}$. We seek $\mathbb{P}(E \mid C)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Ordered pairs $(X_1, X_2)$ are equally likely (not unordered multisets), so $\mathbb{P}(E \mid C) = \frac{\#(E \cap C)}{\#C}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Counting ordered pairs in $C$: $S = 6$ has $5$ pairs, $S = 7$ has $6$ pairs, and $S = 8$ has $5$ pairs, "
            r"so $\#C = 5 + 6 + 5 = 16$. "
            r"The doubles in $C$ are $(3, 3)$ (sum $6$) and $(4, 4)$ (sum $8$), so $\#(E \cap C) = 2$."
            "\n"
            r"$$\mathbb{P}(E \mid C) = \frac{2}{16} = \frac{1}{8}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{1}{8}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v5)}."
        ),
    )

    # 6. trap: loaded_die_uniform_fallacy
    w6 = [Fraction(10, 100), Fraction(15, 100), Fraction(20, 100), Fraction(25, 100), Fraction(30, 100)]
    pec6, pc6, ans6 = _solve_g01(2, 5, w6, "coord_eq", "all_eq", x_0=5, t=5)
    assert (pec6, pc6, ans6) == (Fraction(9, 100), Fraction(30, 100), Fraction(3, 10))
    v6 = float(ans6)
    pb.add(
        6,
        bucket="trap",
        trap_tag="loaded_die_uniform_fallacy",
        mode_tags=["coord_eq", "all_eq"],
        params={
            "n": 2, "s": 5, "w": [0.1, 0.15, 0.2, 0.25, 0.3],
            "cond_mode": "coord_eq", "x_0": 5,
            "target_mode": "all_eq", "t": 5,
        },
        question=(
            r"A loaded $5$-sided die lands on faces $1, 2, 3, 4, 5$ with probabilities $0.10, 0.15, 0.20, 0.25, 0.30$ "
            r"respectively. It is rolled twice independently, giving $(X_1, X_2)$. Given that the first roll is $X_1 = 5$, "
            r"what is the conditional probability that both rolls equal $5$?"
        ),
        answer_exact="3/10",
        compute_fn=lambda v=v6: v,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X_1, X_2$ be i.i.d. on $\{1, \dots, 5\}$ with PMF $w = (0.10, 0.15, 0.20, 0.25, 0.30)$. "
            r"Let $C = \{X_1 = 5\}$ and $E = \{X_1 = 5, X_2 = 5\}$. We seek $\mathbb{P}(E \mid C)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By Definition 2.1 and independence of $X_1$ and $X_2$, "
            r"$\mathbb{P}(X_1 = 5, X_2 = 5 \mid X_1 = 5) = \frac{\mathbb{P}(X_1 = 5)\mathbb{P}(X_2 = 5)}{\mathbb{P}(X_1 = 5)} = \mathbb{P}(X_2 = 5)$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Because the die is loaded (not uniform $1/5$), $\mathbb{P}(X_2 = 5) = w_5 = 0.30 = \frac{3}{10}$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{3}{10}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v6)}."
        ),
    )

    # 7. twin of 001: sum_mod + all_eq
    pec7, pc7, ans7 = _solve_g01(2, 8, None, "sum_mod", "all_eq", d=5, r=2, t=6)
    assert (pec7, pc7, ans7) == (Fraction(1, 64), Fraction(12, 64), Fraction(1, 12))
    v7 = float(ans7)
    pb.add(
        7,
        bucket="twin",
        twin_of="S02-G01-001",
        mode_tags=["sum_mod", "all_eq"],
        params={
            "n": 2, "s": 8, "w": None,
            "cond_mode": "sum_mod", "d": 5, "r": 2,
            "target_mode": "all_eq", "t": 6,
        },
        question=(
            r"Two balls are drawn independently with replacement from a bin of balls numbered $1$ through $8$, "
            r"producing outcomes $(X_1, X_2) \in \{1, \dots, 8\}^2$. Given that the sum $S = X_1 + X_2$ leaves "
            r"remainder $2$ when divided by $5$ (i.e., $S \equiv 2 \pmod 5$), what is the conditional probability "
            r"that both balls are numbered $6$?"
        ),
        answer_exact="1/12",
        compute_fn=lambda v=v7: v,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X_1, X_2 \stackrel{\text{i.i.d.}}{\sim} \mathrm{DU}(1, 8)$ and $S = X_1 + X_2$. "
            r"Let $C = \{S \equiv 2 \pmod 5\} = \{S \in \{2, 7, 12\}\}$ and $E = \{X_1 = 6, X_2 = 6\}$. "
            r"We seek $\mathbb{P}(E \mid C)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"In the uniform sample space $\{1, \dots, 8\}^2$, $\mathbb{P}(E \mid C) = \frac{\#(E \cap C)}{\#C}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Counting pairs in $C$: $S = 2$ has $1$ pair ($(1,1)$), $S = 7$ has $6$ pairs ($(1,6),\dots,(6,1)$), "
            r"and $S = 12$ has $5$ pairs ($(4,8),\dots,(8,4)$), so $\#C = 1 + 6 + 5 = 12$. "
            r"Since $(6, 6)$ has sum $12 \equiv 2 \pmod 5$, $\#(E \cap C) = 1$."
            "\n"
            r"$$\mathbb{P}(E \mid C) = \frac{1}{12}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{1}{12}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v7)}."
        ),
    )

    # 8. twin of 005: sum_range + abs_diff_eq
    pec8, pc8, ans8 = _solve_g01(2, 8, None, "sum_range", "abs_diff_eq", a_c=8, b_c=10, delta=2)
    assert (pec8, pc8, ans8) == (Fraction(4, 64), Fraction(22, 64), Fraction(2, 11))
    v8 = float(ans8)
    pb.add(
        8,
        bucket="twin",
        twin_of="S02-G01-005",
        mode_tags=["sum_range", "abs_diff_eq"],
        params={
            "n": 2, "s": 8, "w": None,
            "cond_mode": "sum_range", "a_c": 8, "b_c": 10,
            "target_mode": "abs_diff_eq", "delta": 2,
        },
        question=(
            r"A digital sensor takes two independent integer readings $(X_1, X_2)$ uniformly from $\{1, \dots, 8\}$. "
            r"Given that the sum $S = X_1 + X_2$ lies between $8$ and $10$ inclusive ($8 \le S \le 10$), "
            r"what is the conditional probability that the two readings differ by exactly $2$ ($|X_1 - X_2| = 2$)?"
        ),
        answer_exact="2/11",
        compute_fn=lambda v=v8: v,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X_1, X_2 \stackrel{\text{i.i.d.}}{\sim} \mathrm{DU}(1, 8)$ and $S = X_1 + X_2$. "
            r"Let $C = \{8 \le S \le 10\}$ and $E = \{|X_1 - X_2| = 2\}$. We seek $\mathbb{P}(E \mid C)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Because ordered pairs $(X_1, X_2) \in \{1,\dots,8\}^2$ are equally likely, $\mathbb{P}(E \mid C) = \frac{\#(E \cap C)}{\#C}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"The counts of ordered pairs with $S = 8, 9, 10$ are $7, 8, 7$ respectively, so $\#C = 7 + 8 + 7 = 22$. "
            r"The pairs in $E \cap C$ are $(3,5), (5,3)$ (sum $8$) and $(4,6), (6,4)$ (sum $10$), giving $\#(E \cap C) = 4$."
            "\n"
            r"$$\mathbb{P}(E \mid C) = \frac{4}{22} = \frac{2}{11}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{2}{11}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v8)}."
        ),
    )

    return pb.build_list()


if __name__ == "__main__":
    rows = build()
    print(f"Built {len(rows)} valid records for S02-G01.")
