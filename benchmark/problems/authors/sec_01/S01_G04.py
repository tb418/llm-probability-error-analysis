"""Author module for S01-G04: Divisibility & Multi-Set Inclusion-Exclusion over Integer Intervals."""

from __future__ import annotations

import math
from fractions import Fraction
import sys
from pathlib import Path

ROOT = str(Path(__file__).resolve().parents[3])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from templates.author_lib import ProblemBuilder, fmt_p


def _count_div(low: int, high: int, divs: list[int]) -> int:
    if not divs:
        return high - low + 1
    l_val = math.lcm(*divs)
    return (high // l_val) - ((low - 1) // l_val)


def build() -> list[dict]:
    pb = ProblemBuilder("S01-G04")

    # 1. baseline: at_least_one (L=1, U=120, d=[3, 4])
    def _ans_1() -> float:
        n_tot = 120
        cnt = _count_div(1, 120, [3]) + _count_div(1, 120, [4]) - _count_div(1, 120, [3, 4])
        val = Fraction(cnt, n_tot)
        assert val == Fraction(1, 2)
        return float(val)

    v1 = _ans_1()
    pb.add(
        1,
        bucket="baseline",
        mode_tags=["at_least_one"],
        params={"low": 1, "high": 120, "d": [3, 4], "query_mode": "at_least_one"},
        question=(
            r"An integer is selected uniformly at random from $\{1, 2, \dots, 120\}$. "
            r"What is the probability that it is divisible by at least one of $3$ or $4$?"
        ),
        answer_exact="1/2",
        compute_fn=_ans_1,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X \sim \mathrm{DU}(1, 120)$ ($N = 120$). Define $D_1 = \{3 \mid X\}$ and $D_2 = \{4 \mid X\}$. "
            r"We seek $\mathbb{P}(D_1 \cup D_2)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By the Inclusion–Exclusion Principle (Addition Theorem) and $c(S) = \lfloor U / L_S \rfloor - \lfloor (L - 1) / L_S \rfloor$:"
            "\n"
            r"$$\mathbb{P}(D_1 \cup D_2) = \frac{|D_1| + |D_2| - |D_1 \cap D_2|}{N}.$$"
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Since $\operatorname{lcm}(3, 4) = 12$, we have $|D_1| = \lfloor 120/3 \rfloor = 40$, $|D_2| = \lfloor 120/4 \rfloor = 30$, "
            r"and $|D_1 \cap D_2| = \lfloor 120/12 \rfloor = 10$:"
            "\n"
            r"$$\mathbb{P}(D_1 \cup D_2) = \frac{40 + 30 - 10}{120} = \frac{60}{120} = \frac{1}{2}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{1}{2}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v1)}."
        ),
    )

    # 2. baseline: none (L=1, U=300, d=[2, 5])
    def _ans_2() -> float:
        n_tot = 300
        union_cnt = _count_div(1, 300, [2]) + _count_div(1, 300, [5]) - _count_div(1, 300, [2, 5])
        val = Fraction(n_tot - union_cnt, n_tot)
        assert val == Fraction(2, 5)
        return float(val)

    v2 = _ans_2()
    pb.add(
        2,
        bucket="baseline",
        mode_tags=["none"],
        params={"low": 1, "high": 300, "d": [2, 5], "query_mode": "none"},
        question=(
            r"A raffle ticket is drawn uniformly at random from the integers $\{1, 2, \dots, 300\}$. "
            r"What is the probability that the ticket number is divisible by neither $2$ nor $5$?"
        ),
        answer_exact="2/5",
        compute_fn=_ans_2,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X \sim \mathrm{DU}(1, 300)$ ($N = 300$). Define $D_1 = \{2 \mid X\}$ and $D_2 = \{5 \mid X\}$. "
            r"We seek $\mathbb{P}(D_1^c \cap D_2^c) = 1 - \mathbb{P}(D_1 \cup D_2)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By De Morgan's law, Property 3 (complement), and Inclusion–Exclusion:"
            "\n"
            r"$$\mathbb{P}(D_1^c \cap D_2^c) = 1 - \frac{|D_1| + |D_2| - |D_1 \cap D_2|}{N}.$$"
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"With $\operatorname{lcm}(2, 5) = 10$, $|D_1| = 150$, $|D_2| = 60$, and $|D_1 \cap D_2| = 30$:"
            "\n"
            r"$$\mathbb{P}(D_1^c \cap D_2^c) = 1 - \frac{150 + 60 - 30}{300} = 1 - \frac{180}{300} = \frac{120}{300} = \frac{2}{5}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{2}{5}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v2)}."
        ),
    )

    # 3. edge_mode: first_only (L=1, U=600, d=[4, 6, 10])
    def _ans_3() -> float:
        n_tot = 600
        cnt = (
            _count_div(1, 600, [4])
            - _count_div(1, 600, [4, 6])
            - _count_div(1, 600, [4, 10])
            + _count_div(1, 600, [4, 6, 10])
        )
        val = Fraction(cnt, n_tot)
        assert val == Fraction(2, 15)
        return float(val)

    v3 = _ans_3()
    pb.add(
        3,
        bucket="edge_mode",
        mode_tags=["first_only"],
        params={"low": 1, "high": 600, "d": [4, 6, 10], "query_mode": "first_only"},
        question=(
            r"An integer $X$ is chosen uniformly at random from $\{1, 2, \dots, 600\}$. "
            r"What is the probability that $X$ is divisible by $4$, but divisible by neither $6$ nor $10$?"
        ),
        answer_exact="2/15",
        compute_fn=_ans_3,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X \sim \mathrm{DU}(1, 600)$ ($N = 600$), and let $D_1 = \{4 \mid X\}$, $D_2 = \{6 \mid X\}$, $D_3 = \{10 \mid X\}$. "
            r"We seek $\mathbb{P}(D_1 \cap D_2^c \cap D_3^c)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By Inclusion–Exclusion restricted to $D_1$:"
            "\n"
            r"$$|D_1 \cap D_2^c \cap D_3^c| = |D_1| - |D_1 \cap D_2| - |D_1 \cap D_3| + |D_1 \cap D_2 \cap D_3|.$$"
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Using $\operatorname{lcm}(4, 6) = 12$, $\operatorname{lcm}(4, 10) = 20$, and $\operatorname{lcm}(4, 6, 10) = 60$:"
            "\n"
            r"$$|D_1| = 150, \quad |D_1 \cap D_2| = \lfloor 600/12 \rfloor = 50, \quad |D_1 \cap D_3| = \lfloor 600/20 \rfloor = 30, \quad |D_1 \cap D_2 \cap D_3| = \lfloor 600/60 \rfloor = 10.$$"
            "\n"
            r"$$\mathbb{P}(D_1 \cap D_2^c \cap D_3^c) = \frac{150 - 50 - 30 + 10}{600} = \frac{80}{600} = \frac{2}{15}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{2}{15}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v3)}."
        ),
    )

    # 4. edge_mode: exact_mask (L=1, U=240, d=[2, 3, 5], z=[1, 0, 1])
    def _ans_4() -> float:
        n_tot = 240
        cnt = _count_div(1, 240, [2, 5]) - _count_div(1, 240, [2, 3, 5])
        val = Fraction(cnt, n_tot)
        assert val == Fraction(1, 15)
        return float(val)

    v4 = _ans_4()
    pb.add(
        4,
        bucket="edge_mode",
        mode_tags=["exact_mask"],
        params={"low": 1, "high": 240, "d": [2, 3, 5], "query_mode": "exact_mask", "z": [1, 0, 1]},
        question=(
            r"An integer $X$ is drawn uniformly at random from $\{1, 2, \dots, 240\}$. "
            r"What is the probability that $X$ is divisible by both $2$ and $5$, but not divisible by $3$?"
        ),
        answer_exact="1/15",
        compute_fn=_ans_4,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X \sim \mathrm{DU}(1, 240)$ ($N = 240$), with $D_1 = \{2 \mid X\}$, $D_2 = \{3 \mid X\}$, $D_3 = \{5 \mid X\}$. "
            r"The target event corresponds to mask $\mathbf{z} = (1, 0, 1)$, i.e., $E = D_1 \cap D_2^c \cap D_3$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"With $P = \{1, 3\}$ and $Q = \{2\}$, Inclusion–Exclusion gives $|E| = c(P) - c(P \cup \{2\}) = |D_1 \cap D_3| - |D_1 \cap D_2 \cap D_3|$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Since $\operatorname{lcm}(2, 5) = 10$ and $\operatorname{lcm}(2, 3, 5) = 30$:"
            "\n"
            r"$$|D_1 \cap D_3| = \lfloor 240/10 \rfloor = 24, \qquad |D_1 \cap D_2 \cap D_3| = \lfloor 240/30 \rfloor = 8.$$"
            "\n"
            r"$$\mathbb{P}(E) = \frac{24 - 8}{240} = \frac{16}{240} = \frac{1}{15}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{1}{15}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v4)}."
        ),
    )

    # 5. edge_mode: at_least_r (L=1, U=420, d=[2, 3, 5, 7], r=2)

    def _ans_5_fixed() -> float:
        divs = [2, 3, 5, 7]
        m = len(divs)
        r = 2
        total = 0
        for mask in range(1, 1 << m):
            sub = [divs[i] for i in range(m) if (mask >> i) & 1]
            k = len(sub)
            if k >= r:
                sign = (-1) ** (k - r)
                coeff = math.comb(k - 1, r - 1)
                total += sign * coeff * _count_div(1, 420, sub)
        val = Fraction(total, 420)
        assert val == Fraction(1, 3)
        return float(val)

    v5 = _ans_5_fixed()
    pb.add(
        5,
        bucket="edge_mode",
        mode_tags=["at_least_r"],
        params={"low": 1, "high": 420, "d": [2, 3, 5, 7], "query_mode": "at_least_r", "r": 2},
        question=(
            r"An integer $X$ is selected uniformly at random from $\{1, 2, \dots, 420\}$. "
            r"What is the probability that $X$ is divisible by at least $2$ of the four primes $2, 3, 5, 7$?"
        ),
        answer_exact="1/3",
        compute_fn=_ans_5_fixed,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X \sim \mathrm{DU}(1, 420)$ ($N = 420$), and let $D_1, D_2, D_3, D_4$ be the divisibility events for $2, 3, 5, 7$ ($m = 4$). "
            r"We seek the probability that at least $r = 2$ of these events occur."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By the generalized Inclusion–Exclusion formula for at least $r = 2$ events:"
            "\n"
            r"$$\mathbb{P}(E) = \frac{1}{N} \sum_{|S| \ge 2} (-1)^{|S|-2} \binom{|S|-1}{1} c(S) = \frac{1}{N}\left(\sum_{|S|=2} c(S) - 2\sum_{|S|=3} c(S) + 3\,c(\{1,2,3,4\})\right).$$"
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Since $420$ is divisible by every pairwise, triple, and quadruple product of $\{2,3,5,7\}$:"
            "\n"
            r"$$\sum_{|S|=2} c(S) = 70 + 42 + 30 + 28 + 20 + 12 = 202, \qquad \sum_{|S|=3} c(S) = 14 + 10 + 6 + 4 = 34, \qquad c(\{1,2,3,4\}) = 2.$$"
            "\n"
            r"$$\mathbb{P}(E) = \frac{202 - 2(34) + 3(2)}{420} = \frac{140}{420} = \frac{1}{3}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{1}{3}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v5)}."
        ),
    )

    # 6. edge_mode: none with L > 1 (L=101, U=500, d=[3, 7])
    def _ans_6() -> float:
        n_tot = 500 - 101 + 1
        union_cnt = _count_div(101, 500, [3]) + _count_div(101, 500, [7]) - _count_div(101, 500, [3, 7])
        val = Fraction(n_tot - union_cnt, n_tot)
        assert val == Fraction(229, 400)
        return float(val)

    v6 = _ans_6()
    pb.add(
        6,
        bucket="edge_mode",
        mode_tags=["none"],
        params={"low": 101, "high": 500, "d": [3, 7], "query_mode": "none"},
        question=(
            r"A serial number is drawn uniformly at random from the integers $\{101, 102, \dots, 500\}$. "
            r"What is the probability that the serial number is divisible by neither $3$ nor $7$?"
        ),
        answer_exact="229/400",
        compute_fn=_ans_6,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X \sim \mathrm{DU}(101, 500)$ ($N = 500 - 101 + 1 = 400$). "
            r"Define $D_1 = \{3 \mid X\}$ and $D_2 = \{7 \mid X\}$. We seek $\mathbb{P}(D_1^c \cap D_2^c)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"For an interval $\{L, \dots, U\}$, $c(S) = \lfloor U / L_S \rfloor - \lfloor (L - 1) / L_S \rfloor$. "
            r"By complement and Inclusion–Exclusion:"
            "\n"
            r"$$\mathbb{P}(D_1^c \cap D_2^c) = 1 - \frac{|D_1| + |D_2| - |D_1 \cap D_2|}{N}.$$"
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Using $L - 1 = 100$ and $\operatorname{lcm}(3, 7) = 21$:"
            "\n"
            r"$$|D_1| = \lfloor 500/3 \rfloor - \lfloor 100/3 \rfloor = 166 - 33 = 133, \quad |D_2| = 71 - 14 = 57, \quad |D_1 \cap D_2| = 23 - 4 = 19.$$"
            "\n"
            r"$$\mathbb{P}(D_1^c \cap D_2^c) = 1 - \frac{133 + 57 - 19}{400} = 1 - \frac{171}{400} = \frac{229}{400}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{229}{400}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v6)}."
        ),
    )

    # 7. trap: non_coprime_lcm_vs_product (L=1, U=360, d=[6, 9, 12], at_least_one)
    def _ans_7() -> float:
        # Note: 6 | X => 12 | X is redundant? No, 12 | X => 6 | X! So D_3 subset D_1!
        # Let's verify: lcm(6,9)=18, lcm(6,12)=12, lcm(9,12)=36, lcm(6,9,12)=36.
        cnt = (
            _count_div(1, 360, [6])
            + _count_div(1, 360, [9])
            + _count_div(1, 360, [12])
            - _count_div(1, 360, [6, 9])
            - _count_div(1, 360, [6, 12])
            - _count_div(1, 360, [9, 12])
            + _count_div(1, 360, [6, 9, 12])
        )
        val = Fraction(cnt, 360)
        assert val == Fraction(2, 9)
        return float(val)

    v7 = _ans_7()
    pb.add(
        7,
        bucket="trap",
        trap_tag="non_coprime_lcm_vs_product",
        mode_tags=["at_least_one"],
        params={"low": 1, "high": 360, "d": [6, 9, 12], "query_mode": "at_least_one"},
        question=(
            r"An integer $X$ is drawn uniformly at random from $\{1, 2, \dots, 360\}$. "
            r"What is the probability that $X$ is divisible by at least one of $6, 9,$ or $12$?"
        ),
        answer_exact="2/9",
        compute_fn=_ans_7,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X \sim \mathrm{DU}(1, 360)$ ($N = 360$), with $D_1 = \{6 \mid X\}$, $D_2 = \{9 \mid X\}$, $D_3 = \{12 \mid X\}$. "
            r"We seek $\mathbb{P}(D_1 \cup D_2 \cup D_3)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Because $6, 9, 12$ are NOT pairwise coprime, intersections must use $\operatorname{lcm}$ rather than products (in fact $D_3 \subseteq D_1$):"
            "\n"
            r"$$|D_1 \cup D_2 \cup D_3| = |D_1| + |D_2| + |D_3| - |D_1 \cap D_2| - |D_1 \cap D_3| - |D_2 \cap D_3| + |D_1 \cap D_2 \cap D_3|.$$"
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Using $\operatorname{lcm}(6,9)=18$, $\operatorname{lcm}(6,12)=12$, $\operatorname{lcm}(9,12)=36$, and $\operatorname{lcm}(6,9,12)=36$:"
            "\n"
            r"$$|D_1|=60, \quad |D_2|=40, \quad |D_3|=30, \quad |D_1 \cap D_2|=20, \quad |D_1 \cap D_3|=30, \quad |D_2 \cap D_3|=10, \quad |D_1 \cap D_2 \cap D_3|=10.$$"
            "\n"
            r"$$\mathbb{P}(D_1 \cup D_2 \cup D_3) = \frac{60 + 40 + 30 - 20 - 30 - 10 + 10}{360} = \frac{80}{360} = \frac{2}{9}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{2}{9}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v7)}."
        ),
    )

    # 8. trap: nonzero_lower_bound_off_by_one (L=50, U=250, d=[5, 8], first_only)
    def _ans_8() -> float:
        n_tot = 250 - 50 + 1  # 201
        cnt = _count_div(50, 250, [5]) - _count_div(50, 250, [5, 8])
        # div by 5: 250//5 - 49//5 = 50 - 9 = 41
        # div by 40: 250//40 - 49//40 = 6 - 1 = 5
        val = Fraction(cnt, n_tot)
        assert val == Fraction(36, 201) == Fraction(12, 67)
        return float(val)

    v8 = _ans_8()
    pb.add(
        8,
        bucket="trap",
        trap_tag="nonzero_lower_bound_off_by_one",
        mode_tags=["first_only"],
        params={"low": 50, "high": 250, "d": [5, 8], "query_mode": "first_only"},
        question=(
            r"An integer $X$ is chosen uniformly at random from the inclusive range $\{50, 51, \dots, 250\}$. "
            r"What is the probability that $X$ is divisible by $5$ but not divisible by $8$?"
        ),
        answer_exact="12/67",
        compute_fn=_ans_8,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X \sim \mathrm{DU}(50, 250)$, which has $N = 250 - 50 + 1 = 201$ integers (note the inclusive endpoints). "
            r"Let $D_1 = \{5 \mid X\}$ and $D_2 = \{8 \mid X\}$. We seek $\mathbb{P}(D_1 \cap D_2^c)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Using $c(S) = \lfloor U / L_S \rfloor - \lfloor (L - 1) / L_S \rfloor$ with $L - 1 = 49$ (NOT $50$, since $50$ is included in the range):"
            "\n"
            r"$$\mathbb{P}(D_1 \cap D_2^c) = \frac{|D_1| - |D_1 \cap D_2|}{N}.$$"
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Since $\operatorname{lcm}(5, 8) = 40$:"
            "\n"
            r"$$|D_1| = \lfloor 250/5 \rfloor - \lfloor 49/5 \rfloor = 50 - 9 = 41, \qquad |D_1 \cap D_2| = \lfloor 250/40 \rfloor - \lfloor 49/40 \rfloor = 6 - 1 = 5.$$"
            "\n"
            r"$$\mathbb{P}(D_1 \cap D_2^c) = \frac{41 - 5}{201} = \frac{36}{201} = \frac{12}{67}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{12}{67}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v8)}."
        ),
    )

    # 9. twin of 001: at_least_one (L=1, U=180, d=[4, 5])
    def _ans_9() -> float:
        cnt = _count_div(1, 180, [4]) + _count_div(1, 180, [5]) - _count_div(1, 180, [4, 5])
        val = Fraction(cnt, 180)
        assert val == Fraction(2, 5)
        return float(val)

    v9 = _ans_9()
    pb.add(
        9,
        bucket="twin",
        twin_of="S01-G04-001",
        mode_tags=["at_least_one"],
        params={"low": 1, "high": 180, "d": [4, 5], "query_mode": "at_least_one"},
        question=(
            r"A badge ID is assigned uniformly at random from the integers $\{1, 2, \dots, 180\}$. "
            r"What is the probability that the badge ID is divisible by at least one of $4$ or $5$?"
        ),
        answer_exact="2/5",
        compute_fn=_ans_9,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X \sim \mathrm{DU}(1, 180)$ ($N = 180$), with $D_1 = \{4 \mid X\}$ and $D_2 = \{5 \mid X\}$. "
            r"We seek $\mathbb{P}(D_1 \cup D_2)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By the Inclusion–Exclusion Principle:"
            "\n"
            r"$$\mathbb{P}(D_1 \cup D_2) = \frac{|D_1| + |D_2| - |D_1 \cap D_2|}{N}.$$"
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Since $\operatorname{lcm}(4, 5) = 20$, we have $|D_1| = 45$, $|D_2| = 36$, and $|D_1 \cap D_2| = 9$:"
            "\n"
            r"$$\mathbb{P}(D_1 \cup D_2) = \frac{45 + 36 - 9}{180} = \frac{72}{180} = \frac{2}{5}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{2}{5}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v9)}."
        ),
    )

    # 10. twin of 007: non-coprime at_least_one (L=1, U=480, d=[8, 12, 16])
    def _ans_10() -> float:
        cnt = (
            _count_div(1, 480, [8])
            + _count_div(1, 480, [12])
            + _count_div(1, 480, [16])
            - _count_div(1, 480, [8, 12])
            - _count_div(1, 480, [8, 16])
            - _count_div(1, 480, [12, 16])
            + _count_div(1, 480, [8, 12, 16])
        )
        val = Fraction(cnt, 480)
        assert val == Fraction(1, 6)
        return float(val)

    v10 = _ans_10()
    pb.add(
        10,
        bucket="twin",
        twin_of="S01-G04-007",
        mode_tags=["at_least_one"],
        params={"low": 1, "high": 480, "d": [8, 12, 16], "query_mode": "at_least_one"},
        question=(
            r"A maintenance cycle day is chosen uniformly at random from $\{1, 2, \dots, 480\}$. "
            r"What is the probability that the chosen day is a multiple of at least one of $8, 12,$ or $16$?"
        ),
        answer_exact="1/6",
        compute_fn=_ans_10,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X \sim \mathrm{DU}(1, 480)$ ($N = 480$), with $D_1 = \{8 \mid X\}$, $D_2 = \{12 \mid X\}$, $D_3 = \{16 \mid X\}$. "
            r"We seek $\mathbb{P}(D_1 \cup D_2 \cup D_3)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Using $\operatorname{lcm}$ for non-coprime divisors in the 3-set Inclusion–Exclusion formula:"
            "\n"
            r"$$|D_1 \cup D_2 \cup D_3| = |D_1| + |D_2| + |D_3| - |D_1 \cap D_2| - |D_1 \cap D_3| - |D_2 \cap D_3| + |D_1 \cap D_2 \cap D_3|.$$"
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"With $\operatorname{lcm}(8,12)=24$, $\operatorname{lcm}(8,16)=16$, $\operatorname{lcm}(12,16)=48$, $\operatorname{lcm}(8,12,16)=48$:"
            "\n"
            r"$$|D_1|=60, \quad |D_2|=40, \quad |D_3|=30, \quad |D_1 \cap D_2|=20, \quad |D_1 \cap D_3|=30, \quad |D_2 \cap D_3|=10, \quad |D_1 \cap D_2 \cap D_3|=10.$$"
            "\n"
            r"$$\mathbb{P}(D_1 \cup D_2 \cup D_3) = \frac{60 + 40 + 30 - 20 - 30 - 10 + 10}{480} = \frac{80}{480} = \frac{1}{6}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{1}{6}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v10)}."
        ),
    )

    return pb.build_list()


if __name__ == "__main__":
    rows = build()
    print(f"Built {len(rows)} valid records for S01-G04.")
