"""S02-G02: Sequential Sampling Without Replacement: Conditional Subsequences and Positional Hitting."""

from __future__ import annotations

from fractions import Fraction
import math
import sys
from pathlib import Path

ROOT = str(Path(__file__).resolve().parents[3])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from templates.author_lib import ProblemBuilder, fmt_p


def _hyp_pmf(N: int, D: int, n: int, y: int) -> Fraction:
    if y < 0 or y > D or (n - y) < 0 or (n - y) > (N - D):
        return Fraction(0, 1)
    return Fraction(math.comb(D, y) * math.comb(N - D, n - y), math.comb(N, n))


def _solve_count_in_set(
    n_pop: int, d_target: int, i_c: list[int] | None, k_c: int | None, i_e: list[int], a_e: int, b_e: int
) -> tuple[Fraction, Fraction]:
    m_c = 0 if i_c is None else len(i_c)
    if m_c == 0:
        p_c = Fraction(1, 1)
        n_rem, d_rem = n_pop, d_target
    else:
        assert k_c is not None
        p_c = _hyp_pmf(n_pop, d_target, m_c, k_c)
        n_rem, d_rem = n_pop - m_c, d_target - k_c
    assert p_c >= Fraction(3, 100), f"P(C)={float(p_c)} < 0.03"
    m_e = len(i_e)
    ans = sum((_hyp_pmf(n_rem, d_rem, m_e, y) for y in range(a_e, b_e + 1)), Fraction(0, 1))
    assert Fraction(1, 100) <= ans <= Fraction(99, 100), f"ans={float(ans)} out of [0.01, 0.99]"
    return p_c, ans


def _solve_positional_hit(n_pop: int, d_target: int, hit_op: str, r: int, k: int) -> Fraction:
    if hit_op == "eq":
        ans = Fraction(math.comb(k - 1, r - 1) * math.comb(n_pop - k, d_target - r), math.comb(n_pop, d_target))
    elif hit_op == "le":
        ans = sum((_hyp_pmf(n_pop, d_target, k, y) for y in range(r, min(k, d_target) + 1)), Fraction(0, 1))
    else:
        raise ValueError(hit_op)
    assert Fraction(1, 100) <= ans <= Fraction(99, 100), f"ans={float(ans)} out of [0.01, 0.99]"
    return ans


def build() -> list[dict]:
    pb = ProblemBuilder("S02-G02")

    # 1. baseline: count_in_set with conditioning
    pc1, ans1 = _solve_count_in_set(20, 7, [1, 2], 1, [3, 4, 5], 2, 3)
    assert ans1 == Fraction(25, 102)
    v1 = float(ans1)
    pb.add(
        1,
        bucket="baseline",
        mode_tags=["count_in_set"],
        params={
            "n_pop": 20, "d_target": 7, "query_mode": "count_in_set",
            "i_c": [1, 2], "k_c": 1, "i_e": [3, 4, 5], "a_e": 2, "b_e": 3,
            "hit_op": None,
        },
        question=(
            r"A batch of $20$ manufactured circuit boards contains $7$ defective boards and $13$ good boards. "
            r"Boards are inspected one by one uniformly at random without replacement. Given that the first $2$ "
            r"inspected boards contain exactly $1$ defective board, what is the conditional probability that "
            r"draws $3, 4,$ and $5$ contain at least $2$ defective boards (i.e., $2$ or $3$ defective boards)?"
        ),
        answer_exact="25/102",
        compute_fn=lambda v=v1: v,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $Z_i \in \{0, 1\}$ indicate whether the $i$-th board drawn without replacement is defective "
            r"($N = 20$, $D = 7$). Let $C = \{Z_1 + Z_2 = 1\}$ and $Y_E = Z_3 + Z_4 + Z_5$ with $E = \{2 \le Y_E \le 3\}$. "
            r"We seek $\mathbb{P}(E \mid C)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By exchangeability of sampling without replacement, conditioning on $Z_1 + Z_2 = 1$ leaves "
            r"$N' = 20 - 2 = 18$ remaining boards containing $D' = 7 - 1 = 6$ defectives, so "
            r"$Y_E \mid C \sim \mathrm{Hyp}(18, 6, 3)$:"
            "\n"
            r"$$\mathbb{P}(Y_E \in \{2, 3\} \mid C) = \sum_{y=2}^3 \frac{\binom{6}{y}\binom{12}{3-y}}{\binom{18}{3}}.$$"
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Since $\binom{18}{3} = 816$:"
            "\n"
            r"$$\mathbb{P}(Y_E = 2 \mid C) = \frac{\binom{6}{2}\binom{12}{1}}{816} = \frac{15 \cdot 12}{816} = \frac{180}{816}, \qquad "
            r"\mathbb{P}(Y_E = 3 \mid C) = \frac{\binom{6}{3}\binom{12}{0}}{816} = \frac{20}{816}.$$"
            "\n"
            r"Summing gives $\frac{180 + 20}{816} = \frac{200}{816} = \frac{25}{102}$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{25}{102}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v1)}."
        ),
    )

    # 2. edge_mode: positional_hit + eq
    ans2 = _solve_positional_hit(30, 8, "eq", 3, 9)
    v2 = float(ans2)
    pb.add(
        2,
        bucket="edge_mode",
        mode_tags=["positional_hit", "eq"],
        params={
            "n_pop": 30, "d_target": 8, "query_mode": "positional_hit",
            "i_c": None, "k_c": None, "i_e": None, "a_e": None, "b_e": None,
            "hit_op": "eq", "r": 3, "k": 9,
        },
        question=(
            r"A custom deck of $30$ cards contains $8$ gold cards and $22$ silver cards. "
            r"The deck is shuffled uniformly at random and cards are dealt one by one without replacement. "
            r"What is the probability that the $3$rd gold card is dealt on exactly the $9$th draw?"
        ),
        answer_exact=f"{ans2.numerator}/{ans2.denominator}",
        compute_fn=lambda v=v2: v,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $Z_i \in \{0, 1\}$ indicate whether the $i$-th card is gold ($N = 30, D = 8$). "
            r"We seek the probability that the $r = 3$-rd gold card occurs on draw $k = 9$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"The $r$-th target occurs on draw $k$ if and only if the first $k-1$ draws contain $r-1$ targets "
            r"and the $k$-th draw is a target (Multiplication Theorem, Remark 2.1), equivalently:"
            "\n"
            r"$$\mathbb{P}(E) = \frac{\binom{k-1}{r-1}\binom{N-k}{D-r}}{\binom{N}{D}}.$$"
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Substituting $N = 30$, $D = 8$, $r = 3$, $k = 9$:"
            "\n"
            rf"$$\mathbb{{P}}(E) = \frac{{\binom{{8}}{{2}}\binom{{21}}{{5}}}}{{\binom{{30}}{{8}}}} = \frac{{28 \cdot 20349}}{{5852925}} = \frac{{569772}}{{5852925}} = \frac{{{ans2.numerator}}}{{{ans2.denominator}}}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            rf"$\frac{{{ans2.numerator}}}{{{ans2.denominator}}}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v2)}."
        ),
    )

    # 3. edge_mode: positional_hit + le
    ans3 = _solve_positional_hit(24, 6, "le", 2, 6)
    v3 = float(ans3)
    pb.add(
        3,
        bucket="edge_mode",
        mode_tags=["positional_hit", "le"],
        params={
            "n_pop": 24, "d_target": 6, "query_mode": "positional_hit",
            "i_c": None, "k_c": None, "i_e": None, "a_e": None, "b_e": None,
            "hit_op": "le", "r": 2, "k": 6,
        },
        question=(
            r"A box of $24$ batteries contains $6$ dead batteries and $18$ working batteries. "
            r"Batteries are tested one by one uniformly at random without replacement. "
            r"What is the probability that the $2$nd dead battery is found on or before the $6$th test?"
        ),
        answer_exact=f"{ans3.numerator}/{ans3.denominator}",
        compute_fn=lambda v=v3: v,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $Z_i \in \{0, 1\}$ indicate whether the $i$-th tested battery is dead ($N = 24, D = 6$). "
            r"The $2$nd dead battery is found on or before draw $6$ iff $Y_6 = \sum_{i=1}^6 Z_i \ge 2$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Here $Y_6 \sim \mathrm{Hyp}(24, 6, 6)$. By the complement rule,"
            "\n"
            r"$$\mathbb{P}(Y_6 \ge 2) = 1 - \mathbb{P}(Y_6 = 0) - \mathbb{P}(Y_6 = 1) = 1 - \frac{\binom{18}{6} + \binom{6}{1}\binom{18}{5}}{\binom{24}{6}}.$$"
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"We have $\binom{24}{6} = 134596$, $\binom{18}{6} = 18564$, and $6\binom{18}{5} = 6 \cdot 8568 = 51408$. "
            r"Thus"
            "\n"
            rf"$$\mathbb{{P}}(Y_6 \ge 2) = 1 - \frac{{18564 + 51408}}{{134596}} = \frac{{64624}}{{134596}} = \frac{{{ans3.numerator}}}{{{ans3.denominator}}}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            rf"$\frac{{{ans3.numerator}}}{{{ans3.denominator}}}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v3)}."
        ),
    )

    # 4. edge_mode: count_in_set unconditional
    pc4, ans4 = _solve_count_in_set(18, 6, None, None, [1, 2, 3, 4], 2, 4)
    v4 = float(ans4)
    pb.add(
        4,
        bucket="edge_mode",
        mode_tags=["count_in_set"],
        params={
            "n_pop": 18, "d_target": 6, "query_mode": "count_in_set",
            "i_c": None, "k_c": None, "i_e": [1, 2, 3, 4], "a_e": 2, "b_e": 4,
            "hit_op": None,
        },
        question=(
            r"An audit team selects $4$ files uniformly at random without replacement from a cabinet of $18$ files, "
            r"of which $6$ contain billing errors and $12$ do not. What is the probability that at least $2$ of the "
            r"$4$ selected files contain billing errors?"
        ),
        answer_exact=f"{ans4.numerator}/{ans4.denominator}",
        compute_fn=lambda v=v4: v,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $Y_E = \sum_{i=1}^4 Z_i$ be the number of error files in the first $4$ draws without replacement "
            r"from $N = 18$ files ($D = 6$ with errors). We seek $\mathbb{P}(2 \le Y_E \le 4)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Since $Y_E \sim \mathrm{Hyp}(18, 6, 4)$,"
            "\n"
            r"$$\mathbb{P}(Y_E \ge 2) = \sum_{y=2}^4 \frac{\binom{6}{y}\binom{12}{4-y}}{\binom{18}{4}}.$$"
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"With $\binom{18}{4} = 3060$: $\binom{6}{2}\binom{12}{2} = 15 \cdot 66 = 990$, "
            r"$\binom{6}{3}\binom{12}{1} = 20 \cdot 12 = 240$, and $\binom{6}{4}\binom{12}{0} = 15$. "
            r"Summing gives $\frac{990 + 240 + 15}{3060} = \frac{1245}{3060} = \frac{83}{204}$."
            "\n\n"
            "**4. Exact Answer**\n"
            rf"$\frac{{{ans4.numerator}}}{{{ans4.denominator}}}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v4)}."
        ),
    )

    # 5. trap: backward_conditioning
    pc5, ans5 = _solve_count_in_set(15, 6, [3, 4, 5], 3, [1], 1, 1)
    assert ans5 == Fraction(1, 4)
    v5 = float(ans5)
    pb.add(
        5,
        bucket="trap",
        trap_tag="backward_conditioning",
        mode_tags=["count_in_set"],
        params={
            "n_pop": 15, "d_target": 6, "query_mode": "count_in_set",
            "i_c": [3, 4, 5], "k_c": 3, "i_e": [1], "a_e": 1, "b_e": 1,
            "hit_op": None,
        },
        question=(
            r"A warehouse pallet holds $15$ crates, of which $6$ are priority crates and $9$ are standard crates. "
            r"Crates are unloaded one by one in a uniformly random order without replacement. "
            r"Given that the $3$rd, $4$th, and $5$th crates unloaded are all priority crates, what is the "
            r"conditional probability that the $1$st crate unloaded was a priority crate?"
        ),
        answer_exact="1/4",
        compute_fn=lambda v=v5: v,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $Z_i \in \{0, 1\}$ indicate whether the $i$-th crate unloaded is a priority crate ($N = 15, D = 6$). "
            r"Let $C = \{Z_3 = Z_4 = Z_5 = 1\}$ and $E = \{Z_1 = 1\}$. We seek $\mathbb{P}(E \mid C)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By exchangeability of a uniform random permutation, conditioning on any $m_C = 3$ positions being "
            r"priority crates leaves $D' = D - 3$ priority crates distributed uniformly among the remaining $N' = N - 3$ positions:"
            "\n"
            r"$$\mathbb{P}(Z_1 = 1 \mid Z_3 = Z_4 = Z_5 = 1) = \frac{D - 3}{N - 3}.$$"
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Substituting $N = 15$ and $D = 6$ gives"
            "\n"
            r"$$\mathbb{P}(E \mid C) = \frac{6 - 3}{15 - 3} = \frac{3}{12} = \frac{1}{4}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{1}{4}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v5)}."
        ),
    )

    # 6. trap: lost_item_invariance
    pc6, ans6 = _solve_count_in_set(25, 9, None, None, [6], 1, 1)
    assert ans6 == Fraction(9, 25)
    v6 = float(ans6)
    pb.add(
        6,
        bucket="trap",
        trap_tag="lost_item_invariance",
        mode_tags=["count_in_set"],
        params={
            "n_pop": 25, "d_target": 9, "query_mode": "count_in_set",
            "i_c": None, "k_c": None, "i_e": [6], "a_e": 1, "b_e": 1,
            "hit_op": None,
        },
        question=(
            r"A rack holds $25$ medical vials, of which $9$ contain active reagent and $16$ contain saline. "
            r"Vials are drawn one by one uniformly at random without replacement. The first $5$ vials drawn are "
            r"misplaced without being inspected. What is the probability that the $6$th vial drawn contains active reagent?"
        ),
        answer_exact="9/25",
        compute_fn=lambda v=v6: v,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $Z_i \in \{0, 1\}$ indicate whether the $i$-th vial drawn without replacement contains active reagent "
            r"($N = 25, D = 9$). Since the first $5$ draws are unobserved ($I_C = \emptyset$), we seek the marginal "
            r"probability $\mathbb{P}(Z_6 = 1)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By exchangeability of sampling without replacement, every position $i \in \{1, \dots, N\}$ has the same "
            r"unconditional marginal probability $\mathbb{P}(Z_i = 1) = \frac{D}{N}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Substituting $D = 9$ and $N = 25$ gives"
            "\n"
            r"$$\mathbb{P}(Z_6 = 1) = \frac{9}{25}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{9}{25}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v6)}."
        ),
    )

    # 7. twin of 001: count_in_set with conditioning
    pc7, ans7 = _solve_count_in_set(16, 6, [1, 2, 3], 1, [4, 5], 1, 2)
    assert ans7 == Fraction(25, 39)
    v7 = float(ans7)
    pb.add(
        7,
        bucket="twin",
        twin_of="S02-G02-001",
        mode_tags=["count_in_set"],
        params={
            "n_pop": 16, "d_target": 6, "query_mode": "count_in_set",
            "i_c": [1, 2, 3], "k_c": 1, "i_e": [4, 5], "a_e": 1, "b_e": 2,
            "hit_op": None,
        },
        question=(
            r"A shelf holds $16$ books, of which $6$ are hardcovers and $10$ are paperbacks. "
            r"Books are selected one by one uniformly at random without replacement. Given that the first $3$ "
            r"books selected include exactly $1$ hardcover, what is the conditional probability that the $4$th and $5$th "
            r"books selected include at least $1$ hardcover?"
        ),
        answer_exact="25/39",
        compute_fn=lambda v=v7: v,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $Z_i \in \{0, 1\}$ indicate whether the $i$-th selected book is a hardcover ($N = 16, D = 6$). "
            r"Let $C = \{Z_1 + Z_2 + Z_3 = 1\}$ and $Y_E = Z_4 + Z_5$. We seek $\mathbb{P}(Y_E \ge 1 \mid C)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Given $C$, the remaining $N' = 16 - 3 = 13$ books contain $D' = 6 - 1 = 5$ hardcovers, so "
            r"$Y_E \mid C \sim \mathrm{Hyp}(13, 5, 2)$. By the complement rule,"
            "\n"
            r"$$\mathbb{P}(Y_E \ge 1 \mid C) = 1 - \frac{\binom{8}{2}}{\binom{13}{2}}.$$"
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Computing $\binom{8}{2} = 28$ and $\binom{13}{2} = 78$:"
            "\n"
            r"$$\mathbb{P}(Y_E \ge 1 \mid C) = 1 - \frac{28}{78} = \frac{50}{78} = \frac{25}{39}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{25}{39}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v7)}."
        ),
    )

    # 8. twin of 005: backward_conditioning
    pc8, ans8 = _solve_count_in_set(14, 8, [2, 3, 4, 5], 4, [1], 1, 1)
    assert ans8 == Fraction(2, 5)
    v8 = float(ans8)
    pb.add(
        8,
        bucket="twin",
        twin_of="S02-G02-005",
        mode_tags=["count_in_set"],
        params={
            "n_pop": 14, "d_target": 8, "query_mode": "count_in_set",
            "i_c": [2, 3, 4, 5], "k_c": 4, "i_e": [1], "a_e": 1, "b_e": 1,
            "hit_op": None,
        },
        question=(
            r"An urn contains $14$ marbles: $8$ emerald and $6$ amber. Marbles are drawn one by one uniformly "
            r"at random without replacement. Given that the $2$nd, $3$rd, $4$th, and $5$th marbles drawn are all emerald, "
            r"what is the conditional probability that the $1$st marble drawn was emerald?"
        ),
        answer_exact="2/5",
        compute_fn=lambda v=v8: v,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $Z_i \in \{0, 1\}$ indicate whether the $i$-th marble drawn is emerald ($N = 14, D = 8$). "
            r"Let $C = \{Z_2 = Z_3 = Z_4 = Z_5 = 1\}$ and $E = \{Z_1 = 1\}$. We seek $\mathbb{P}(E \mid C)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By exchangeability of sampling without replacement, conditioning on $4$ specified draws being emerald "
            r"leaves $D - 4$ emerald marbles uniformly distributed among the remaining $N - 4$ positions:"
            "\n"
            r"$$\mathbb{P}(E \mid C) = \frac{D - 4}{N - 4}.$$"
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Substituting $N = 14$ and $D = 8$ gives"
            "\n"
            r"$$\mathbb{P}(E \mid C) = \frac{8 - 4}{14 - 4} = \frac{4}{10} = \frac{2}{5}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{2}{5}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v8)}."
        ),
    )

    return pb.build_list()


if __name__ == "__main__":
    rows = build()
    print(f"Built {len(rows)} valid records for S02-G02.")
