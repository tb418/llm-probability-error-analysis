"""S02-G07: Repeated Independent Trials With Replacement and Positional Matching."""

from __future__ import annotations

from fractions import Fraction
import math
import sys
from pathlib import Path

ROOT = str(Path(__file__).resolve().parents[3])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from templates.author_lib import ProblemBuilder, fmt_p


def _solve_g07(n: int, p: Fraction, a: int, b: int, c_0: int) -> tuple[Fraction, Fraction]:
    def binom_pmf(k: int) -> Fraction:
        return math.comb(n, k) * (p ** k) * ((1 - p) ** (n - k))

    p_c = sum((binom_pmf(k) for k in range(c_0, n + 1)), Fraction(0, 1)) if c_0 > 0 else Fraction(1, 1)
    assert p_c >= Fraction(3, 100), f"P(C)={float(p_c)} < 0.03"
    p_ec = sum((binom_pmf(k) for k in range(a, b + 1)), Fraction(0, 1))
    ans = p_ec / p_c
    assert Fraction(1, 100) <= ans <= Fraction(99, 100), f"ans={float(ans)} out of [0.01, 0.99]"
    return p_c, ans


def build() -> list[dict]:
    pb = ProblemBuilder("S02-G07")

    # 1. baseline: urn_replacement unconditional
    _, ans1 = _solve_g07(5, Fraction(3, 10), 2, 3, 0)
    v1 = float(ans1)
    pb.add(
        1,
        bucket="baseline",
        mode_tags=["urn_replacement"],
        params={
            "n": 5, "trial_mode": "urn_replacement",
            "r_balls": 3, "b_balls": 7,
            "a": 2, "b": 3, "c_0": 0,
        },
        question=(
            r"An urn contains $3$ red balls and $7$ blue balls. Five balls are drawn one by one uniformly at random "
            r"with replacement (each drawn ball is returned before the next draw). What is the probability that "
            r"between $2$ and $3$ red balls inclusive ($2$ or $3$ red balls) are drawn?"
        ),
        answer_exact=f"{ans1.numerator}/{ans1.denominator}",
        compute_fn=lambda v=v1: v,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Each draw is an independent $\mathrm{Bern}(p)$ trial with $p = \frac{3}{3+7} = 0.3$. "
            r"Let $K \sim \mathrm{B}(5, 0.3)$ be the total number of red balls drawn. We seek $\mathbb{P}(2 \le K \le 3)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By the Binomial PMF, $\mathbb{P}(2 \le K \le 3) = \binom{5}{2}p^2(1-p)^3 + \binom{5}{3}p^3(1-p)^2$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"With $p = 0.3$ and $1 - p = 0.7$:"
            "\n"
            r"- $\mathbb{P}(K = 2) = 10(0.09)(0.343) = 0.3087$;"
            "\n"
            r"- $\mathbb{P}(K = 3) = 10(0.027)(0.49) = 0.1323$."
            "\n"
            rf"Summing gives $0.3087 + 0.1323 = 0.4410 = \frac{{{ans1.numerator}}}{{{ans1.denominator}}}$."
            "\n\n"
            "**4. Exact Answer**\n"
            rf"$\frac{{{ans1.numerator}}}{{{ans1.denominator}}}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v1)}."
        ),
    )

    # 2. edge_mode: die_match (at least one match)
    _, ans2 = _solve_g07(5, Fraction(1, 5), 1, 5, 0)
    v2 = float(ans2)
    pb.add(
        2,
        bucket="edge_mode",
        mode_tags=["die_match"],
        params={
            "n": 5, "trial_mode": "die_match",
            "s": 5, "t": [1, 2, 3, 4, 5],
            "a": 1, "b": 5, "c_0": 0,
        },
        question=(
            r"A fair $5$-sided die is rolled $5$ times independently, producing $(X_1, \dots, X_5) \in \{1, \dots, 5\}^5$. "
            r"What is the probability that at least one roll matches its position index (i.e., $X_i = i$ for at least one "
            r"$i \in \{1, 2, 3, 4, 5\}$)?"
        ),
        answer_exact=f"{ans2.numerator}/{ans2.denominator}",
        compute_fn=lambda v=v2: v,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $I_i = \mathbf{1}\{X_i = i\}$ for $i = 1, \dots, 5$. Since the rolls are independent and fair, "
            r"$I_1, \dots, I_5 \stackrel{\text{i.i.d.}}{\sim} \mathrm{Bern}(1/5)$, so $K = \sum_{i=1}^5 I_i \sim \mathrm{B}(5, 1/5)$. "
            r"We seek $\mathbb{P}(K \ge 1)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By the complement rule and independence, $\mathbb{P}(K \ge 1) = 1 - \mathbb{P}(K = 0) = 1 - (1 - 1/5)^5$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"We have $(4/5)^5 = \frac{1024}{3125}$, so"
            "\n"
            rf"$$\mathbb{{P}}(K \ge 1) = 1 - \frac{{1024}}{{3125}} = \frac{{{ans2.numerator}}}{{{ans2.denominator}}}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            rf"$\frac{{{ans2.numerator}}}{{{ans2.denominator}}}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v2)}."
        ),
    )

    # 3. trap: conditional_binomial_floor (urn_replacement with c_0 = 1)
    pc3, ans3 = _solve_g07(4, Fraction(1, 3), 2, 4, 1)
    v3 = float(ans3)
    pb.add(
        3,
        bucket="trap",
        trap_tag="conditional_binomial_floor",
        mode_tags=["urn_replacement"],
        params={
            "n": 4, "trial_mode": "urn_replacement",
            "r_balls": 2, "b_balls": 4,
            "a": 2, "b": 4, "c_0": 1,
        },
        question=(
            r"A jar contains $2$ gold beads and $4$ silver beads. Four beads are drawn one by one uniformly at random "
            r"with replacement. Given that at least $1$ gold bead is drawn, what is the conditional probability that "
            r"at least $2$ gold beads are drawn?"
        ),
        answer_exact=f"{ans3.numerator}/{ans3.denominator}",
        compute_fn=lambda v=v3: v,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Each draw has gold probability $p = \frac{2}{6} = \frac{1}{3}$, so the gold count $K \sim \mathrm{B}(4, 1/3)$. "
            r"We seek $\mathbb{P}(K \ge 2 \mid K \ge 1)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Since $\{K \ge 2\} \subseteq \{K \ge 1\}$, Definition 2.1 gives"
            "\n"
            r"$$\mathbb{P}(K \ge 2 \mid K \ge 1) = \frac{\mathbb{P}(K \ge 2)}{\mathbb{P}(K \ge 1)} = \frac{1 - \mathbb{P}(K=0) - \mathbb{P}(K=1)}{1 - \mathbb{P}(K=0)}.$$"
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"With $p = 1/3$: $\mathbb{P}(K=0) = (2/3)^4 = \frac{16}{81}$ and $\mathbb{P}(K=1) = 4(1/3)(2/3)^3 = \frac{32}{81}$. "
            r"Thus $\mathbb{P}(K \ge 1) = 1 - \frac{16}{81} = \frac{65}{81}$ and $\mathbb{P}(K \ge 2) = 1 - \frac{48}{81} = \frac{33}{81}$."
            "\n"
            rf"$$\mathbb{{P}}(K \ge 2 \mid K \ge 1) = \frac{{33}}{{65}}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            rf"$\frac{{{ans3.numerator}}}{{{ans3.denominator}}}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v3)}."
        ),
    )

    # 4. trap: arbitrary_target_sequence_invariance (die_match with c_0=1)
    pc4, ans4 = _solve_g07(6, Fraction(1, 4), 2, 3, 1)
    v4 = float(ans4)
    pb.add(
        4,
        bucket="trap",
        trap_tag="arbitrary_target_sequence_invariance",
        mode_tags=["die_match"],
        params={
            "n": 6, "trial_mode": "die_match",
            "s": 4, "t": [2, 2, 4, 1, 3, 2],
            "a": 2, "b": 3, "c_0": 1,
        },
        question=(
            r"A fair $4$-sided die is rolled $6$ times independently, producing $(X_1, \dots, X_6) \in \{1, 2, 3, 4\}^6$. "
            r"A roll $i$ is called a match if $X_i = t_i$, where the target sequence is $\mathbf{t} = (2, 2, 4, 1, 3, 2)$. "
            r"Given that at least $1$ match occurs, what is the conditional probability that either $2$ or $3$ matches occur?"
        ),
        answer_exact=f"{ans4.numerator}/{ans4.denominator}",
        compute_fn=lambda v=v4: v,
        working=(
            "**1. Setup & Random Variables**\n"
            r"For each $i \in \{1, \dots, 6\}$, $\mathbb{P}(X_i = t_i) = \frac{1}{4}$ regardless of $t_i$, "
            r"so the total match count $K \sim \mathrm{B}(6, 1/4)$. We seek $\mathbb{P}(2 \le K \le 3 \mid K \ge 1)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"$\mathbb{P}(2 \le K \le 3 \mid K \ge 1) = \frac{\mathbb{P}(K=2) + \mathbb{P}(K=3)}{1 - \mathbb{P}(K=0)}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"With denominator $4^6 = 4096$:"
            "\n"
            r"- $\mathbb{P}(K=0) = \frac{3^6}{4096} = \frac{729}{4096}$, so $\mathbb{P}(K \ge 1) = \frac{3367}{4096}$."
            "\n"
            r"- $\mathbb{P}(K=2) = \frac{\binom{6}{2} \cdot 3^4}{4096} = \frac{15 \cdot 81}{4096} = \frac{1215}{4096}$."
            "\n"
            r"- $\mathbb{P}(K=3) = \frac{\binom{6}{3} \cdot 3^3}{4096} = \frac{20 \cdot 27}{4096} = \frac{540}{4096}$."
            "\n"
            rf"Hence $\mathbb{{P}}(2 \le K \le 3 \mid K \ge 1) = \frac{{1215 + 540}}{{3367}} = \frac{{1755}}{{3367}} = \frac{{{ans4.numerator}}}{{{ans4.denominator}}}$."
            "\n\n"
            "**4. Exact Answer**\n"
            rf"$\frac{{{ans4.numerator}}}{{{ans4.denominator}}}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v4)}."
        ),
    )

    # 5. twin of 001: urn_replacement unconditional
    _, ans5 = _solve_g07(6, Fraction(2, 5), 2, 4, 0)
    v5 = float(ans5)
    pb.add(
        5,
        bucket="twin",
        twin_of="S02-G07-001",
        mode_tags=["urn_replacement"],
        params={
            "n": 6, "trial_mode": "urn_replacement",
            "r_balls": 4, "b_balls": 6,
            "a": 2, "b": 4, "c_0": 0,
        },
        question=(
            r"A raffle drum holds $4$ winning tickets and $6$ non-winning tickets. Six tickets are drawn one by one "
            r"uniformly at random with replacement (each ticket is returned and the drum is mixed before the next draw). "
            r"What is the probability that between $2$ and $4$ winning tickets inclusive are drawn?"
        ),
        answer_exact=f"{ans5.numerator}/{ans5.denominator}",
        compute_fn=lambda v=v5: v,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Each draw is an independent $\mathrm{Bern}(0.4)$ trial, so the winning count $K \sim \mathrm{B}(6, 0.4)$. "
            r"We seek $\mathbb{P}(2 \le K \le 4)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By the Binomial PMF, $\mathbb{P}(2 \le K \le 4) = \sum_{k=2}^4 \binom{6}{k}(0.4)^k(0.6)^{6-k}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Evaluating each term:"
            "\n"
            r"- $k=2$: $15(0.16)(0.1296) = 0.31104$;"
            "\n"
            r"- $k=3$: $20(0.064)(0.216) = 0.27648$;"
            "\n"
            r"- $k=4$: $15(0.0256)(0.36) = 0.13824$."
            "\n"
            rf"Summing gives $0.72576 = \frac{{{ans5.numerator}}}{{{ans5.denominator}}}$."
            "\n\n"
            "**4. Exact Answer**\n"
            rf"$\frac{{{ans5.numerator}}}{{{ans5.denominator}}}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v5)}."
        ),
    )

    return pb.build_list()


if __name__ == "__main__":
    rows = build()
    print(f"Built {len(rows)} valid records for S02-G07.")
