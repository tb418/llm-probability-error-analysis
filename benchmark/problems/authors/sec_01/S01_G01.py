"""Author module for S01-G01: Constrained Permutations, Adjacency & Podium Ordering."""

from __future__ import annotations

import math
from fractions import Fraction
import sys
from pathlib import Path

ROOT = str(Path(__file__).resolve().parents[3])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from templates.author_lib import ProblemBuilder, fmt_p


def build() -> list[dict]:
    pb = ProblemBuilder("S01-G01")

    # 1. baseline: adjacent_ordered (N=6, m=2)
    def _ans_1() -> float:
        val = Fraction(math.factorial(6 - 2 + 1), math.factorial(6))
        assert val == Fraction(1, 6)
        return float(val)

    v1 = _ans_1()
    pb.add(
        1,
        bucket="baseline",
        mode_tags=["adjacent_ordered"],
        params={"n": 6, "m": 2, "mode": "adjacent_ordered"},
        question=(
            r"Six distinct hardcover books are placed in a uniformly random order from left to right on a shelf. "
            r"Two of the books form a two-volume reference set (Volume 1 and Volume 2). What is the probability that "
            r"Volume 1 and Volume 2 stand immediately next to each other with Volume 1 directly to the left of Volume 2?"
        ),
        answer_exact="1/6",
        compute_fn=_ans_1,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $\Omega$ be the set of all $N! = 6! = 720$ equally likely linear orderings of the $N = 6$ distinct books. "
            r"Let $S = \{1, 2\}$ ($m = 2$) represent Volume 1 and Volume 2, and let $E$ be the event that Volume 1 is immediately to the left of Volume 2. "
            r"We seek $\mathbb{P}(E)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Under the classical uniform probability model, $\mathbb{P}(E) = \frac{|E|}{|\Omega|}$. "
            r"Binding $(1, 2, \dots, m)$ into a single ordered block leaves $N - m + 1$ blocks to permute, giving "
            r"$\mathbb{P}(E) = \frac{(N - m + 1)!}{N!}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Substituting $N = 6$ and $m = 2$, the ordered block $(1, 2)$ and the remaining $4$ books give $6 - 2 + 1 = 5$ blocks, "
            r"which can be arranged in $5! = 120$ ways:"
            "\n"
            r"$$\mathbb{P}(E) = \frac{(6 - 2 + 1)!}{6!} = \frac{5!}{6!} = \frac{1}{6}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{1}{6}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v1)}."
        ),
    )

    # 2. baseline: top_r_unordered (N=8, m=3, r=3)
    def _ans_2() -> float:
        val = Fraction(1, math.comb(8, 3))
        assert val == Fraction(1, 56)
        return float(val)

    v2 = _ans_2()
    pb.add(
        2,
        bucket="baseline",
        mode_tags=["top_r_unordered"],
        params={"n": 8, "m": 3, "r": 3, "mode": "top_r_unordered"},
        question=(
            r"Eight sprinters compete in a final, and all $8!$ finishing orders are equally likely (with no ties). "
            r"Three of the sprinters belong to the same athletics club. What is the probability that the top $3$ "
            r"finishing positions (1st, 2nd, and 3rd, in any order) are occupied entirely by those $3$ clubmates?"
        ),
        answer_exact="1/56",
        compute_fn=_ans_2,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $\Omega$ be the set of all $N! = 8!$ equally likely permutations of the $N = 8$ sprinters. "
            r"Let $S = \{1, 2, 3\}$ ($m = 3$) be the three clubmates, and let $E$ be the event that the first $r = 3$ positions "
            r"are occupied by $S$ in any order. We seek $\mathbb{P}(E)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Under the classical uniform probability model, the $r$ podium positions can be filled by the $r$ clubmates in $r!$ ways, "
            r"and the remaining $N - r$ positions in $(N - r)!$ ways:"
            "\n"
            r"$$\mathbb{P}(E) = \frac{r!\,(N - r)!}{N!} = \frac{1}{\binom{N}{r}}.$$"
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Substituting $N = 8$ and $r = m = 3$:"
            "\n"
            r"$$\mathbb{P}(E) = \frac{1}{\binom{8}{3}} = \frac{1}{56}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{1}{56}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v2)}."
        ),
    )

    # 3. edge_mode: adjacent_any_order (N=7, m=3)
    def _ans_3() -> float:
        val = Fraction(math.factorial(3) * math.factorial(7 - 3 + 1), math.factorial(7))
        assert val == Fraction(1, 7)
        return float(val)

    v3 = _ans_3()
    pb.add(
        3,
        bucket="edge_mode",
        mode_tags=["adjacent_any_order"],
        params={"n": 7, "m": 3, "mode": "adjacent_any_order"},
        question=(
            r"Seven distinct server blades are mounted into $7$ consecutive slots in a rack in a uniformly random order. "
            r"Three of the blades are database nodes. What is the probability that the $3$ database nodes occupy $3$ "
            r"adjacent slots (in any internal order)?"
        ),
        answer_exact="1/7",
        compute_fn=_ans_3,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $\Omega$ be the $N! = 7!$ equally likely linear arrangements of the $N = 7$ server blades. "
            r"Let $S$ ($m = 3$) be the set of $3$ database nodes, and let $E$ be the event that the positions of $S$ form a contiguous block of length $3$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Treating $S$ as a single block of size $m$, there are $N - m + 1$ blocks to permute in $(N - m + 1)!$ ways, "
            r"and $m!$ internal permutations of $S$ within the block:"
            "\n"
            r"$$\mathbb{P}(E) = \frac{m!\,(N - m + 1)!}{N!}.$$"
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Substituting $N = 7$ and $m = 3$:"
            "\n"
            r"$$\mathbb{P}(E) = \frac{3!\,(7 - 3 + 1)!}{7!} = \frac{6 \cdot 5!}{7!} = \frac{6}{7 \cdot 6} = \frac{1}{7}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{1}{7}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v3)}."
        ),
    )

    # 4. edge_mode: relative_order (N=10, m=4)
    def _ans_4() -> float:
        val = Fraction(1, math.factorial(4))
        assert val == Fraction(1, 24)
        return float(val)

    v4 = _ans_4()
    pb.add(
        4,
        bucket="edge_mode",
        mode_tags=["relative_order"],
        params={"n": 10, "m": 4, "mode": "relative_order"},
        question=(
            r"Ten distinct jobs are queued for execution in a uniformly random order. Four of the jobs are labeled "
            r"$J_1, J_2, J_3, J_4$. What is the probability that $J_1$ runs before $J_2$, $J_2$ runs before $J_3$, and "
            r"$J_3$ runs before $J_4$ (not necessarily consecutively)?"
        ),
        answer_exact="1/24",
        compute_fn=_ans_4,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $\Omega$ be the $N! = 10!$ equally likely permutations of the $N = 10$ jobs. "
            r"Let $p_j$ denote the position of job $J_j$ for $j \in \{1, 2, 3, 4\}$ ($m = 4$), and let $E = \{p_1 < p_2 < p_3 < p_4\}$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By symmetry across the $m!$ relative orderings of $\{J_1, \dots, J_m\}$ (choosing the $m$ slots and permuting the remaining $N - m$ jobs in $\binom{N}{m}(N-m)! = \frac{N!}{m!}$ ways), "
            r"$\mathbb{P}(E) = \frac{1}{m!}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Substituting $m = 4$:"
            "\n"
            r"$$\mathbb{P}(E) = \frac{1}{4!} = \frac{1}{24}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{1}{24}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v4)}."
        ),
    )

    # 5. edge_mode: all_separated (N=9, m=3)
    def _ans_5() -> float:
        val = Fraction(math.comb(9 - 3 + 1, 3), math.comb(9, 3))
        assert val == Fraction(5, 12)
        return float(val)

    v5 = _ans_5()
    pb.add(
        5,
        bucket="edge_mode",
        mode_tags=["all_separated"],
        params={"n": 9, "m": 3, "mode": "all_separated"},
        question=(
            r"Nine guests are seated in a single row of $9$ chairs in a uniformly random order. Three of the guests are "
            r"keynote speakers. What is the probability that no two of the $3$ keynote speakers sit in adjacent chairs?"
        ),
        answer_exact="5/12",
        compute_fn=_ans_5,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $\Omega$ be the $N! = 9!$ equally likely seating permutations of the $N = 9$ guests. "
            r"Let $S$ ($m = 3$) be the set of keynote speakers, and let $E$ be the event that no two speakers in $S$ occupy adjacent chairs."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Using gap insertion, arrange the $N - m$ non-speakers in $(N - m)!$ ways, creating $N - m + 1$ gaps (including both ends). "
            r"Choose $m$ distinct gaps in $\binom{N - m + 1}{m}$ ways and place the $m$ speakers in $m!$ ways:"
            "\n"
            r"$$\mathbb{P}(E) = \frac{(N - m)!\,\binom{N - m + 1}{m}\,m!}{N!} = \frac{\binom{N - m + 1}{m}}{\binom{N}{m}}.$$"
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Substituting $N = 9$ and $m = 3$:"
            "\n"
            r"$$\mathbb{P}(E) = \frac{\binom{9 - 3 + 1}{3}}{\binom{9}{3}} = \frac{\binom{7}{3}}{\binom{9}{3}} = \frac{35}{84} = \frac{5}{12}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{5}{12}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v5)}."
        ),
    )

    # 6. edge_mode: top_r_exact_order (N=5, m=3, r=3)
    def _ans_6() -> float:
        val = Fraction(math.factorial(5 - 3), math.factorial(5))
        assert val == Fraction(1, 60)
        return float(val)

    v6 = _ans_6()
    pb.add(
        6,
        bucket="edge_mode",
        mode_tags=["top_r_exact_order"],
        params={"n": 5, "m": 3, "r": 3, "mode": "top_r_exact_order"},
        question=(
            r"Five horses numbered $1$ through $5$ run a race in which all $5!$ finishing orders are equally likely. "
            r"What is the probability that Horse $1$ finishes 1st, Horse $2$ finishes 2nd, and Horse $3$ finishes 3rd?"
        ),
        answer_exact="1/60",
        compute_fn=_ans_6,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $\Omega$ be the $N! = 5! = 120$ equally likely permutations of the $N = 5$ horses. "
            r"Let $E$ be the event that the first $r = 3$ positions are $(\pi_1, \pi_2, \pi_3) = (1, 2, 3)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Fixing the first $r$ positions leaves $(N - r)!$ permutations for the remaining $N - r$ horses:"
            "\n"
            r"$$\mathbb{P}(E) = \frac{(N - r)!}{N!} = \frac{1}{N^{\underline{r}}}.$$"
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Substituting $N = 5$ and $r = 3$:"
            "\n"
            r"$$\mathbb{P}(E) = \frac{(5 - 3)!}{5!} = \frac{2!}{120} = \frac{2}{120} = \frac{1}{60}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{1}{60}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v6)}."
        ),
    )

    # 7. edge_mode: top_r_at_least_t (N=10, m=4, r=4, t=2)
    def _ans_7() -> float:
        num = sum(math.comb(4, j) * math.comb(10 - 4, 4 - j) for j in range(2, 5))
        val = Fraction(num, math.comb(10, 4))
        assert val == Fraction(23, 42)
        return float(val)

    v7 = _ans_7()
    pb.add(
        7,
        bucket="edge_mode",
        mode_tags=["top_r_at_least_t"],
        params={"n": 10, "m": 4, "r": 4, "t": 2, "mode": "top_r_at_least_t"},
        question=(
            r"Ten finalists in a coding competition are ranked from $1$st to $10$th in a uniformly random order. "
            r"Four of the finalists are from the host university. What is the probability that at least $2$ of the $4$ "
            r"host-university finalists finish in the top $4$ places?"
        ),
        answer_exact="23/42",
        compute_fn=_ans_7,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $\Omega$ be the $N! = 10!$ equally likely rankings of the $N = 10$ finalists. "
            r"Let $S$ ($m = 4$) be the host-university finalists, $r = 4$ be the top-4 prefix, and $E$ be the event that at least $t = 2$ members of $S$ appear in the top $4$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Since all $\binom{N}{r}$ subsets of size $r$ in the top $r$ positions are equally likely, we sum the hypergeometric counts for $j = t, \dots, \min(m, r)$:"
            "\n"
            r"$$\mathbb{P}(E) = \sum_{j=t}^{\min(m, r)} \frac{\binom{m}{j}\binom{N-m}{r-j}}{\binom{N}{r}}.$$"
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Substituting $N = 10$, $m = 4$, $r = 4$, and $t = 2$:"
            "\n"
            r"$$\binom{10}{4} = 210, \quad \binom{4}{2}\binom{6}{2} = 6 \cdot 15 = 90, \quad \binom{4}{3}\binom{6}{1} = 4 \cdot 6 = 24, \quad \binom{4}{4}\binom{6}{0} = 1.$$"
            "\n"
            r"$$\mathbb{P}(E) = \frac{90 + 24 + 1}{210} = \frac{115}{210} = \frac{23}{42}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{23}{42}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v7)}."
        ),
    )

    # 8. trap: ordered_vs_unordered_adjacency (N=5, m=3)
    def _ans_8() -> float:
        val = Fraction(math.factorial(5 - 3 + 1), math.factorial(5))
        assert val == Fraction(1, 20)
        return float(val)

    v8 = _ans_8()
    pb.add(
        8,
        bucket="trap",
        trap_tag="ordered_vs_unordered_adjacency",
        mode_tags=["adjacent_ordered"],
        params={"n": 5, "m": 3, "mode": "adjacent_ordered"},
        question=(
            r"Five distinct laboratory samples, including three numbered Batch 1, Batch 2, and Batch 3, are arranged "
            r"in a single row in a uniformly random order from left to right. What is the probability that Batch 1, "
            r"Batch 2, and Batch 3 stand immediately side by side in the exact left-to-right order "
            r"(Batch 1, Batch 2, Batch 3)?"
        ),
        answer_exact="1/20",
        compute_fn=_ans_8,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $\Omega$ be the $N! = 5! = 120$ equally likely linear orderings of the $N = 5$ samples. "
            r"Let $S = \{1, 2, 3\}$ ($m = 3$) be Batches 1, 2, and 3, and let $E$ be the event that they appear consecutively in the exact order $(1, 2, 3)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Because the internal order of the block is fixed as $(1, 2, 3)$ (we do NOT multiply by $m!$), binding $(1, 2, 3)$ into one ordered block yields $N - m + 1$ blocks:"
            "\n"
            r"$$\mathbb{P}(E) = \frac{(N - m + 1)!}{N!}.$$"
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Substituting $N = 5$ and $m = 3$:"
            "\n"
            r"$$\mathbb{P}(E) = \frac{(5 - 3 + 1)!}{5!} = \frac{3!}{5!} = \frac{6}{120} = \frac{1}{20}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{1}{20}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v8)}."
        ),
    )

    # 9. trap: non_adjacent_vs_block (N=6, m=3)
    def _ans_9() -> float:
        val = Fraction(math.comb(6 - 3 + 1, 3), math.comb(6, 3))
        assert val == Fraction(1, 5)
        return float(val)

    v9 = _ans_9()
    pb.add(
        9,
        bucket="trap",
        trap_tag="non_adjacent_vs_block",
        mode_tags=["all_separated"],
        params={"n": 6, "m": 3, "mode": "all_separated"},
        question=(
            r"Six sensors are placed in a uniformly random linear sequence along a corridor. Three of the sensors are "
            r"thermal detectors. What is the probability that no two thermal detectors are placed in adjacent positions?"
        ),
        answer_exact="1/5",
        compute_fn=_ans_9,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $\Omega$ be the $N! = 6! = 720$ equally likely permutations of the $N = 6$ sensors. "
            r"Let $S$ ($m = 3$) be the thermal detectors, and let $E$ be the event that no two detectors in $S$ are adjacent."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Note that $E$ is NOT the complement of all $3$ detectors forming a single block (since having exactly $2$ adjacent detectors also violates $E$). "
            r"By gap insertion into the $N - m + 1$ gaps around the $N - m$ non-thermal sensors:"
            "\n"
            r"$$\mathbb{P}(E) = \frac{\binom{N - m + 1}{m}}{\binom{N}{m}}.$$"
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Substituting $N = 6$ and $m = 3$:"
            "\n"
            r"$$\mathbb{P}(E) = \frac{\binom{6 - 3 + 1}{3}}{\binom{6}{3}} = \frac{\binom{4}{3}}{\binom{6}{3}} = \frac{4}{20} = \frac{1}{5}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{1}{5}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v9)}."
        ),
    )

    # 10. trap: relative_order_depends_on_n (N=12, m=3)
    def _ans_10() -> float:
        val = Fraction(1, math.factorial(3))
        assert val == Fraction(1, 6)
        return float(val)

    v10 = _ans_10()
    pb.add(
        10,
        bucket="trap",
        trap_tag="relative_order_depends_on_n",
        mode_tags=["relative_order"],
        params={"n": 12, "m": 3, "mode": "relative_order"},
        question=(
            r"Twelve distinct files are downloaded in a uniformly random sequence. Three of the files are labeled "
            r"Alpha, Beta, and Gamma. What is the probability that Alpha is downloaded before Beta, and Beta is "
            r"downloaded before Gamma (with any number of other files possibly downloaded in between)?"
        ),
        answer_exact="1/6",
        compute_fn=_ans_10,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $\Omega$ be the $N! = 12!$ equally likely permutations of the $N = 12$ files. "
            r"Let $E$ be the event that the $m = 3$ distinguished files (Alpha, Beta, Gamma) appear in that relative order."
            "\n\n"
            "**2. Method & Formula**\n"
            r"The total number of files $N = 12$ cancels out by symmetry: for any choice of $m$ positions out of $N$, "
            r"all $m!$ relative orderings of the $m$ files are equally likely, so:"
            "\n"
            r"$$\mathbb{P}(E) = \frac{1}{m!}.$$"
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Substituting $m = 3$:"
            "\n"
            r"$$\mathbb{P}(E) = \frac{1}{3!} = \frac{1}{6}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{1}{6}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v10)}."
        ),
    )

    # 11. twin of 001: adjacent_ordered (N=8, m=2)
    def _ans_11() -> float:
        val = Fraction(math.factorial(8 - 2 + 1), math.factorial(8))
        assert val == Fraction(1, 8)
        return float(val)

    v11 = _ans_11()
    pb.add(
        11,
        bucket="twin",
        twin_of="S01-G01-001",
        mode_tags=["adjacent_ordered"],
        params={"n": 8, "m": 2, "mode": "adjacent_ordered"},
        question=(
            r"Eight distinct rail cars are coupled together in a single train in a uniformly random order from front to back. "
            r"Two of the cars are Locomotive A and Locomotive B. What is the probability that Locomotive A and Locomotive B "
            r"are coupled directly next to each other with Locomotive A immediately ahead of Locomotive B?"
        ),
        answer_exact="1/8",
        compute_fn=_ans_11,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $\Omega$ be the $N! = 8!$ equally likely orderings of the $N = 8$ rail cars. "
            r"Let $S = \{1, 2\}$ ($m = 2$) represent Locomotive A and Locomotive B, and let $E$ be the event that they appear consecutively in the exact order $(1, 2)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Binding $(1, 2)$ into a single ordered block leaves $N - m + 1$ blocks to permute:"
            "\n"
            r"$$\mathbb{P}(E) = \frac{(N - m + 1)!}{N!}.$$"
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Substituting $N = 8$ and $m = 2$:"
            "\n"
            r"$$\mathbb{P}(E) = \frac{(8 - 2 + 1)!}{8!} = \frac{7!}{8!} = \frac{1}{8}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{1}{8}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v11)}."
        ),
    )

    # 12. twin of 009: all_separated (N=8, m=3)
    def _ans_12() -> float:
        val = Fraction(math.comb(8 - 3 + 1, 3), math.comb(8, 3))
        assert val == Fraction(5, 14)
        return float(val)

    v12 = _ans_12()
    pb.add(
        12,
        bucket="twin",
        twin_of="S01-G01-009",
        mode_tags=["all_separated"],
        params={"n": 8, "m": 3, "mode": "all_separated"},
        question=(
            r"Eight distinct surgical procedures are scheduled into $8$ consecutive time slots in a uniformly random order. "
            r"Three of the procedures are high-isolation cases. What is the probability that no two high-isolation cases "
            r"are scheduled in back-to-back time slots?"
        ),
        answer_exact="5/14",
        compute_fn=_ans_12,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $\Omega$ be the $N! = 8!$ equally likely schedules of the $N = 8$ procedures. "
            r"Let $S$ ($m = 3$) be the high-isolation cases, and let $E$ be the event that no two cases in $S$ occupy adjacent slots."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By gap insertion around the $N - m$ remaining procedures, there are $N - m + 1$ available gaps:"
            "\n"
            r"$$\mathbb{P}(E) = \frac{\binom{N - m + 1}{m}}{\binom{N}{m}}.$$"
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Substituting $N = 8$ and $m = 3$:"
            "\n"
            r"$$\mathbb{P}(E) = \frac{\binom{8 - 3 + 1}{3}}{\binom{8}{3}} = \frac{\binom{6}{3}}{\binom{8}{3}} = \frac{20}{56} = \frac{5}{14}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{5}{14}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v12)}."
        ),
    )

    return pb.build_list()


if __name__ == "__main__":
    rows = build()
    print(f"Built {len(rows)} valid records for S01-G01.")
