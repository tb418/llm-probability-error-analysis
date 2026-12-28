"""Author module for S01-G08: Classical Multi-Category & Rank-Suit Combinatorial Hand Counting."""

from __future__ import annotations

from collections import Counter
import math
from fractions import Fraction
import sys
from pathlib import Path

ROOT = str(Path(__file__).resolve().parents[3])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from templates.author_lib import ProblemBuilder, fmt_p


def build() -> list[dict]:
    pb = ProblemBuilder("S01-G08")

    # 1. baseline: multi_category_urn, exact_vector (m=[6,8,6], k=[2,2,1], n=5)
    def _ans_1() -> float:
        num = math.comb(6, 2) * math.comb(8, 2) * math.comb(6, 1)
        den = math.comb(20, 5)
        val = Fraction(num, den)
        assert val == Fraction(105, 646)
        return float(val)

    v1 = _ans_1()
    pb.add(
        1,
        bucket="baseline",
        mode_tags=["multi_category_urn", "exact_vector"],
        params={
            "structure": "multi_category_urn",
            "n_cats": 3,
            "m": [6, 8, 6],
            "k": [2, 2, 1],
            "n": 5,
            "hand_pattern": "exact_vector",
        },
        question=(
            r"An urn contains $20$ balls: $6$ red, $8$ blue, and $6$ green. Five balls are drawn uniformly at random "
            r"without replacement. What is the probability that the sample contains exactly $2$ red balls, $2$ blue balls, "
            r"and $1$ green ball?"
        ),
        answer_exact="105/646",
        compute_fn=_ans_1,
        working=(
            "**1. Setup & Random Variables**\n"
            r"The population has $N = 6 + 8 + 6 = 20$ balls across $C = 3$ categories with sizes $\mathbf{m} = (6, 8, 6)$. "
            r"A sample of size $n = 5$ is drawn uniformly without replacement, and we seek the probability of $\mathbf{k} = (2, 2, 1)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Under the classical uniform model over all $\binom{N}{n}$ subsets:"
            "\n"
            r"$$\mathbb{P}(E) = \frac{\prod_{c=1}^C \binom{m_c}{k_c}}{\binom{N}{n}}.$$"
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Computing the combinations:"
            "\n"
            r"$$\binom{6}{2}\binom{8}{2}\binom{6}{1} = 15 \cdot 28 \cdot 6 = 2520, \qquad \binom{20}{5} = 15504.$$"
            "\n"
            r"$$\mathbb{P}(E) = \frac{2520}{15504} = \frac{105}{646}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{105}{646}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v1)}."
        ),
    )

    # 2. edge_mode: rank_suit_deck, all_distinct_ranks (R=10, S=4, n=4)
    def _ans_2() -> float:
        num = math.comb(10, 4) * (4 ** 4)
        den = math.comb(40, 4)
        val = Fraction(num, den)
        assert val == Fraction(5376, 9139)
        return float(val)

    v2 = _ans_2()
    pb.add(
        2,
        bucket="edge_mode",
        mode_tags=["rank_suit_deck", "all_distinct_ranks"],
        params={
            "structure": "rank_suit_deck",
            "n_ranks": 10,
            "n_suits": 4,
            "n": 4,
            "hand_pattern": "all_distinct_ranks",
        },
        question=(
            r"A custom $40$-card deck has $10$ ranks and $4$ suits ($1$ card per rank-suit pair). A hand of $4$ cards "
            r"is dealt uniformly at random without replacement. What is the probability that all $4$ cards have distinct ranks?"
        ),
        answer_exact="5376/9139",
        compute_fn=_ans_2,
        working=(
            "**1. Setup & Random Variables**\n"
            r"The deck has $R = 10$ ranks and $S = 4$ suits ($N = RS = 40$ cards), and $n = 4$ cards are drawn without replacement. "
            r"Let $E$ be the event that all $4$ drawn cards have distinct ranks."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Choose $n$ distinct ranks in $\binom{R}{n}$ ways and $1$ of $S$ suits for each rank:"
            "\n"
            r"$$\mathbb{P}(E) = \frac{\binom{R}{n} S^n}{\binom{RS}{n}}.$$"
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Substituting $R = 10$, $S = 4$, and $n = 4$:"
            "\n"
            r"$$\binom{10}{4} \cdot 4^4 = 210 \cdot 256 = 53760, \qquad \binom{40}{4} = 91390.$$"
            "\n"
            r"$$\mathbb{P}(E) = \frac{53760}{91390} = \frac{5376}{9139}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{5376}{9139}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v2)}."
        ),
    )

    # 3. edge_mode: rank_suit_deck, single_suit_flush (R=8, S=3, n=4)
    def _ans_3() -> float:
        num = 3 * math.comb(8, 4)
        den = math.comb(24, 4)
        val = Fraction(num, den)
        assert val == Fraction(5, 253)
        return float(val)

    v3 = _ans_3()
    pb.add(
        3,
        bucket="edge_mode",
        mode_tags=["rank_suit_deck", "single_suit_flush"],
        params={
            "structure": "rank_suit_deck",
            "n_ranks": 8,
            "n_suits": 3,
            "n": 4,
            "hand_pattern": "single_suit_flush",
        },
        question=(
            r"A $24$-card deck consists of $8$ ranks and $3$ suits. Four cards are drawn uniformly at random without "
            r"replacement. What is the probability that all $4$ cards belong to the same suit?"
        ),
        answer_exact="5/253",
        compute_fn=_ans_3,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Here $R = 8$, $S = 3$ ($N = 24$), and $n = 4$. Let $E$ be the event that all $4$ drawn cards share the same suit."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Choose $1$ of the $S$ suits and $n$ of the $R$ ranks within that suit:"
            "\n"
            r"$$\mathbb{P}(E) = \frac{S \binom{R}{n}}{\binom{RS}{n}}.$$"
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Substituting $R = 8$, $S = 3$, and $n = 4$:"
            "\n"
            r"$$3 \binom{8}{4} = 3 \cdot 70 = 210, \qquad \binom{24}{4} = 10626.$$"
            "\n"
            r"$$\mathbb{P}(E) = \frac{210}{10626} = \frac{5}{253}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{5}{253}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v3)}."
        ),
    )

    # 4. edge_mode: rank_suit_deck, rank_multiplicity_signature (R=13, S=4, n=5, lam=[2,2,1])
    def _ans_4() -> float:
        lam = [2, 2, 1]
        d = len(lam)
        counts = Counter(lam)
        rank_ways = math.perm(13, d) // math.prod(math.factorial(a) for a in counts.values())
        suit_ways = math.prod(math.comb(4, v) for v in lam)
        val = Fraction(rank_ways * suit_ways, math.comb(52, 5))
        assert val == Fraction(198, 4165)
        return float(val)

    v4 = _ans_4()
    pb.add(
        4,
        bucket="edge_mode",
        mode_tags=["rank_suit_deck", "rank_multiplicity_signature"],
        params={
            "structure": "rank_suit_deck",
            "n_ranks": 13,
            "n_suits": 4,
            "n": 5,
            "hand_pattern": "rank_multiplicity_signature",
            "lam": [2, 2, 1],
        },
        question=(
            r"From a standard $52$-card deck ($13$ ranks, $4$ suits), a $5$-card poker hand is dealt uniformly at random "
            r"without replacement. What is the probability of obtaining a Two Pair hand (two cards of one rank, two cards "
            r"of a second rank, and one card of a third rank)?"
        ),
        answer_exact="198/4165",
        compute_fn=_ans_4,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Here $R = 13$, $S = 4$, $n = 5$, and the rank multiplicity signature is $\boldsymbol{\lambda} = (2, 2, 1)$ ($d = 3$ distinct ranks, $a_2 = 2$, $a_1 = 1$)."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By the rank-multiplicity formula:"
            "\n"
            r"$$\mathbb{P}(E) = \frac{\dfrac{R^{\underline{d}}}{\prod_v a_v!} \prod_{i=1}^d \binom{S}{\lambda_i}}{\binom{RS}{n}}.$$"
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Choose $2$ ranks for the pairs in $\binom{13}{2} = 78$ ways, $1$ rank for the singleton in $11$ ways, and suits in $\binom{4}{2}\binom{4}{2}\binom{4}{1} = 6 \cdot 6 \cdot 4 = 144$ ways:"
            "\n"
            r"$$\#E = 78 \cdot 11 \cdot 144 = 123552, \qquad \binom{52}{5} = 2598960.$$"
            "\n"
            r"$$\mathbb{P}(E) = \frac{123552}{2598960} = \frac{198}{4165}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{198}{4165}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v4)}."
        ),
    )

    # 5. trap: ordered_vs_unordered_signature (R=13, S=4, n=5, lam=[2,1,1,1])
    def _ans_5() -> float:
        lam = [2, 1, 1, 1]
        d = len(lam)
        counts = Counter(lam)
        rank_ways = math.perm(13, d) // math.prod(math.factorial(a) for a in counts.values())
        suit_ways = math.prod(math.comb(4, v) for v in lam)
        val = Fraction(rank_ways * suit_ways, math.comb(52, 5))
        assert val == Fraction(352, 833)
        return float(val)

    v5 = _ans_5()
    pb.add(
        5,
        bucket="trap",
        trap_tag="ordered_vs_unordered_signature",
        mode_tags=["rank_suit_deck", "rank_multiplicity_signature"],
        params={
            "structure": "rank_suit_deck",
            "n_ranks": 13,
            "n_suits": 4,
            "n": 5,
            "hand_pattern": "rank_multiplicity_signature",
            "lam": [2, 1, 1, 1],
        },
        question=(
            r"Five cards are dealt uniformly at random without replacement from a standard $52$-card deck ($13$ ranks, $4$ suits). "
            r"What is the probability of obtaining **exactly one pair** (rank multiplicity signature $(2, 1, 1, 1)$)?"
        ),
        answer_exact="352/833",
        compute_fn=_ans_5,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Here $R = 13$, $S = 4$, $n = 5$, and $\boldsymbol{\lambda} = (2, 1, 1, 1)$ ($d = 4$, $a_2 = 1$, $a_1 = 3$)."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Because the $3$ singleton ranks are unordered, we divide $R^{\underline{4}}$ by $a_1! = 3!$ (equivalent to $13 \binom{12}{3}$):"
            "\n"
            r"$$\mathbb{P}(E) = \frac{13 \binom{12}{3} \binom{4}{2} 4^3}{\binom{52}{5}}.$$"
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Computing the numerator and denominator:"
            "\n"
            r"$$\#E = 13 \cdot 220 \cdot 6 \cdot 64 = 1098240, \qquad \binom{52}{5} = 2598960.$$"
            "\n"
            r"$$\mathbb{P}(E) = \frac{1098240}{2598960} = \frac{352}{833}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{352}{833}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v5)}."
        ),
    )

    # 6. trap: flush_all_suits_vs_specific_suit (R=13, S=4, n=3)
    def _ans_6() -> float:
        val = Fraction(4 * math.comb(13, 3), math.comb(52, 3))
        assert val == Fraction(22, 425)
        return float(val)

    v6 = _ans_6()
    pb.add(
        6,
        bucket="trap",
        trap_tag="flush_all_suits_vs_specific_suit",
        mode_tags=["rank_suit_deck", "single_suit_flush"],
        params={
            "structure": "rank_suit_deck",
            "n_ranks": 13,
            "n_suits": 4,
            "n": 3,
            "hand_pattern": "single_suit_flush",
        },
        question=(
            r"Three cards are drawn uniformly at random without replacement from a standard $52$-card deck ($13$ ranks, $4$ suits). "
            r"What is the probability that all $3$ cards have the same suit?"
        ),
        answer_exact="22/425",
        compute_fn=_ans_6,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Here $R = 13$, $S = 4$, and $n = 3$. We seek the probability that all $3$ cards share any single suit."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Any of the $S = 4$ suits can be the shared suit (do not forget the factor of $S$):"
            "\n"
            r"$$\mathbb{P}(E) = \frac{S \binom{R}{n}}{\binom{RS}{n}}.$$"
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Substituting $R = 13$, $S = 4$, and $n = 3$:"
            "\n"
            r"$$4 \binom{13}{3} = 4 \cdot 286 = 1144, \qquad \binom{52}{3} = 22100.$$"
            "\n"
            r"$$\mathbb{P}(E) = \frac{1144}{22100} = \frac{22}{425}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{22}{425}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v6)}."
        ),
    )

    # 7. twin of 001: multi_category_urn, exact_vector (m=[5,7,4,4], k=[1,2,1,1], n=5)
    def _ans_7() -> float:
        num = math.comb(5, 1) * math.comb(7, 2) * math.comb(4, 1) * math.comb(4, 1)
        den = math.comb(20, 5)
        val = Fraction(num, den)
        assert val == Fraction(35, 323)
        return float(val)

    v7 = _ans_7()
    pb.add(
        7,
        bucket="twin",
        twin_of="S01-G08-001",
        mode_tags=["multi_category_urn", "exact_vector"],
        params={
            "structure": "multi_category_urn",
            "n_cats": 4,
            "m": [5, 7, 4, 4],
            "k": [1, 2, 1, 1],
            "n": 5,
            "hand_pattern": "exact_vector",
        },
        question=(
            r"A university committee of $5$ members is selected uniformly at random without replacement from $20$ eligible "
            r"faculty: $5$ from Mathematics, $7$ from Physics, $4$ from Chemistry, and $4$ from Biology. "
            r"What is the probability that the committee consists of exactly $1$ from Mathematics, $2$ from Physics, "
            r"$1$ from Chemistry, and $1$ from Biology?"
        ),
        answer_exact="35/323",
        compute_fn=_ans_7,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Here $C = 4$ categories with sizes $\mathbf{m} = (5, 7, 4, 4)$ ($N = 20$) and target sample counts $\mathbf{k} = (1, 2, 1, 1)$ ($n = 5$)."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By the multi-category hypergeometric counting formula:"
            "\n"
            r"$$\mathbb{P}(E) = \frac{\prod_{c=1}^4 \binom{m_c}{k_c}}{\binom{N}{n}}.$$"
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Computing the numerator and denominator:"
            "\n"
            r"$$\binom{5}{1}\binom{7}{2}\binom{4}{1}\binom{4}{1} = 5 \cdot 21 \cdot 4 \cdot 4 = 1680, \qquad \binom{20}{5} = 15504.$$"
            "\n"
            r"$$\mathbb{P}(E) = \frac{1680}{15504} = \frac{35}{323}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{35}{323}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v7)}."
        ),
    )

    # 8. twin of 005: rank_suit_deck, rank_multiplicity_signature (R=10, S=4, n=4, lam=[2,1,1])
    def _ans_8() -> float:
        lam = [2, 1, 1]
        d = len(lam)
        counts = Counter(lam)
        rank_ways = math.perm(10, d) // math.prod(math.factorial(a) for a in counts.values())
        suit_ways = math.prod(math.comb(4, v) for v in lam)
        val = Fraction(rank_ways * suit_ways, math.comb(40, 4))
        assert val == Fraction(3456, 9139)
        return float(val)

    v8 = _ans_8()
    pb.add(
        8,
        bucket="twin",
        twin_of="S01-G08-005",
        mode_tags=["rank_suit_deck", "rank_multiplicity_signature"],
        params={
            "structure": "rank_suit_deck",
            "n_ranks": 10,
            "n_suits": 4,
            "n": 4,
            "hand_pattern": "rank_multiplicity_signature",
            "lam": [2, 1, 1],
        },
        question=(
            r"Four cards are dealt uniformly at random without replacement from a $40$-card deck ($10$ ranks, $4$ suits). "
            r"What is the probability of obtaining **exactly one pair** (i.e., two cards of one rank and two cards of "
            r"two other distinct ranks, multiplicity signature $(2, 1, 1)$)?"
        ),
        answer_exact="3456/9139",
        compute_fn=_ans_8,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Here $R = 10$, $S = 4$, $n = 4$, and $\boldsymbol{\lambda} = (2, 1, 1)$ ($d = 3$, $a_2 = 1$, $a_1 = 2$)."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Dividing by $a_1! = 2!$ for the two unordered singleton ranks:"
            "\n"
            r"$$\mathbb{P}(E) = \frac{10 \binom{9}{2} \binom{4}{2} 4^2}{\binom{40}{4}}.$$"
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Computing the numerator and denominator:"
            "\n"
            r"$$\#E = 10 \cdot 36 \cdot 6 \cdot 16 = 34560, \qquad \binom{40}{4} = 91390.$$"
            "\n"
            r"$$\mathbb{P}(E) = \frac{34560}{91390} = \frac{3456}{9139}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{3456}{9139}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v8)}."
        ),
    )

    return pb.build_list()


if __name__ == "__main__":
    rows = build()
    print(f"Built {len(rows)} valid records for S01-G08.")
