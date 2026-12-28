"""Author module for S01-G02: Sequential First-Hitting Race (Target vs. Hazard, With or Without Replacement)."""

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
    pb = ProblemBuilder("S01-G02")

    # 1. baseline: with replacement, unbounded K=None (N=20, a=3, b=5)
    def _ans_1() -> float:
        val = Fraction(3, 3 + 5)
        assert val == Fraction(3, 8)
        return float(val)

    v1 = _ans_1()
    pb.add(
        1,
        bucket="baseline",
        mode_tags=["with"],
        params={"n_total": 20, "a": 3, "b": 5, "k_max": None, "replacement": "with"},
        question=(
            r"An urn contains $20$ chips: $3$ gold (target), $5$ black (hazard), and $12$ white (neutral). "
            r"Chips are drawn one by one uniformly at random with replacement until a non-white chip is drawn. "
            r"What is the probability that the first non-white chip drawn is gold?"
        ),
        answer_exact="3/8",
        compute_fn=_ans_1,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Here $N = 20$, $a = 3$ gold (Type A), $b = 5$ black (Type B), and $N - a - b = 12$ white (neutral) chips, drawn with replacement ($K = \infty$). "
            r"Let $A_n$ be the event that draws $1, \dots, n - 1$ are white and draw $n$ is gold. We seek $\mathbb{P}\left(\bigcup_{n=1}^\infty A_n\right)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Since $\{A_n\}_{n \ge 1}$ are pairwise disjoint, by Axiom 3 (countable additivity) and the geometric series:"
            "\n"
            r"$$\mathbb{P}\left(\bigcup_{n=1}^\infty A_n\right) = \sum_{n=1}^\infty \left(\frac{N - a - b}{N}\right)^{n-1}\frac{a}{N} = \frac{a/N}{1 - (N - a - b)/N} = \frac{a}{a + b}.$$"
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Substituting $N = 20$, $a = 3$, and $b = 5$:"
            "\n"
            r"$$\mathbb{P}\left(\bigcup_{n=1}^\infty A_n\right) = \sum_{n=1}^\infty \left(\frac{12}{20}\right)^{n-1}\frac{3}{20} = \frac{3/20}{1 - 12/20} = \frac{3}{8}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{3}{8}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v1)}."
        ),
    )

    # 2. edge_mode: without replacement, finite K=4 (N=15, a=3, b=4)
    def _ans_2() -> float:
        val = Fraction(3, 3 + 4) * (1 - Fraction(math.comb(15 - 3 - 4, 4), math.comb(15, 4)))
        assert val == Fraction(37, 91)
        return float(val)

    v2 = _ans_2()
    pb.add(
        2,
        bucket="edge_mode",
        mode_tags=["without"],
        params={"n_total": 15, "a": 3, "b": 4, "k_max": 4, "replacement": "without"},
        question=(
            r"A warehouse shelf holds $15$ sealed crates: $3$ contain priority sensors, $4$ contain damaged units, and "
            r"$8$ contain standard stock. An inspector opens up to $4$ crates sequentially, chosen uniformly at random "
            r"without replacement. What is the probability that a priority-sensor crate is opened within the first $4$ "
            r"inspections and strictly before any damaged-unit crate is opened?"
        ),
        answer_exact="37/91",
        compute_fn=_ans_2,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Here $N = 15$, $a = 3$ priority (Type A), $b = 4$ damaged (Type B), and $N - a - b = 8$ standard (neutral) crates, "
            r"sampled without replacement up to $K = 4$ draws. Let $E$ be the event that a Type-A crate appears among the first $4$ draws and before any Type-B crate."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By exchangeability of the $a + b$ non-neutral crates, whether the first non-neutral crate is Type A (probability $\frac{a}{a+b}$) "
            r"is independent of whether at least one non-neutral crate appears in the first $K_{\text{eff}} = \min(K, N - a - b + 1)$ draws:"
            "\n"
            r"$$\mathbb{P}(E) = \frac{a}{a + b}\left(1 - \frac{\binom{N - a - b}{K_{\text{eff}}}}{\binom{N}{K_{\text{eff}}}}\right).$$"
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Here $K_{\text{eff}} = \min(4, 8 + 1) = 4$, $\binom{8}{4} = 70$, and $\binom{15}{4} = 1365$:"
            "\n"
            r"$$\mathbb{P}(E) = \frac{3}{3 + 4}\left(1 - \frac{70}{1365}\right) = \frac{3}{7} \cdot \frac{1295}{1365} = \frac{3}{7} \cdot \frac{37}{39} = \frac{37}{91}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{37}{91}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v2)}."
        ),
    )

    # 3. trap: finite horizon with replacement (N=10, a=2, b=2, k_max=3)
    def _ans_3() -> float:
        val = Fraction(2, 4) * (1 - Fraction(6, 10) ** 3)
        assert val == Fraction(49, 125)
        return float(val)

    v3 = _ans_3()
    pb.add(
        3,
        bucket="trap",
        trap_tag="infinite_vs_finite_horizon",
        mode_tags=["with"],
        params={"n_total": 10, "a": 2, "b": 2, "k_max": 3, "replacement": "with"},
        question=(
            r"A ten-sided fair die has $2$ green faces, $2$ red faces, and $6$ gray faces. The die is rolled independently "
            r"at most $3$ times. What is the probability that a green face is rolled within the first $3$ rolls and "
            r"strictly before any red face appears?"
        ),
        answer_exact="49/125",
        compute_fn=_ans_3,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Each roll is an independent draw with replacement from $N = 10$ faces: $a = 2$ green (Type A), $b = 2$ red (Type B), "
            r"and $N - a - b = 6$ gray (neutral), with finite horizon $K = 3$. Let $A_n$ be the event that rolls $1, \dots, n - 1$ are gray and roll $n$ is green."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Unlike the unbounded horizon ($K = \infty$), the finite geometric sum stops at $n = K$:"
            "\n"
            r"$$\mathbb{P}\left(\bigcup_{n=1}^K A_n\right) = \sum_{n=1}^K \left(\frac{N - a - b}{N}\right)^{n-1}\frac{a}{N} = \frac{a}{a + b}\left[1 - \left(\frac{N - a - b}{N}\right)^K\right].$$"
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Substituting $N = 10$, $a = 2$, $b = 2$, and $K = 3$:"
            "\n"
            r"$$\mathbb{P}\left(\bigcup_{n=1}^3 A_n\right) = \frac{2}{2 + 2}\left[1 - \left(\frac{6}{10}\right)^3\right] = \frac{1}{2}\left(1 - \frac{27}{125}\right) = \frac{1}{2} \cdot \frac{98}{125} = \frac{49}{125}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{49}{125}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v3)}."
        ),
    )

    # 4. trap: without replacement unbounded symmetry (N=30, a=5, b=10, k_max=None)
    def _ans_4() -> float:
        val = Fraction(5, 5 + 10)
        assert val == Fraction(1, 3)
        return float(val)

    v4 = _ans_4()
    pb.add(
        4,
        bucket="trap",
        trap_tag="without_replacement_unbounded_symmetry",
        mode_tags=["without"],
        params={"n_total": 30, "a": 5, "b": 10, "k_max": None, "replacement": "without"},
        question=(
            r"A deck of $30$ cards contains $5$ bonus cards, $10$ penalty cards, and $15$ blank cards. Cards are drawn "
            r"one by one uniformly at random without replacement until either a bonus card or a penalty card appears. "
            r"What is the probability that the first non-blank card drawn is a bonus card?"
        ),
        answer_exact="1/3",
        compute_fn=_ans_4,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Here $N = 30$, $a = 5$ bonus (Type A), $b = 10$ penalty (Type B), and $N - a - b = 15$ blank (neutral) cards, "
            r"drawn without replacement until a non-blank card appears ($K = \infty$, effective max $N - a - b + 1 = 16$). "
            r"Let $E$ be the event that the first non-blank card is a bonus card."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Because all $(a + b)!$ relative orderings of the $a + b$ non-blank cards in the full shuffled deck are equally likely, "
            r"the first non-blank card is Type A with probability:"
            "\n"
            r"$$\mathbb{P}(E) = \frac{a}{a + b}.$$"
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Substituting $a = 5$ and $b = 10$:"
            "\n"
            r"$$\mathbb{P}(E) = \frac{5}{5 + 10} = \frac{5}{15} = \frac{1}{3}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{1}{3}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v4)}."
        ),
    )

    # 5. twin of 003: finite horizon with replacement (N=12, a=3, b=1, k_max=4)
    def _ans_5() -> float:
        val = Fraction(3, 3 + 1) * (1 - Fraction(8, 12) ** 4)
        assert val == Fraction(65, 108)
        return float(val)

    v5 = _ans_5()
    pb.add(
        5,
        bucket="twin",
        twin_of="S01-G02-003",
        mode_tags=["with"],
        params={"n_total": 12, "a": 3, "b": 1, "k_max": 4, "replacement": "with"},
        question=(
            r"A load balancer routes each incoming request independently and uniformly at random to one of $12$ servers: "
            r"$3$ are fast-cache nodes, $1$ is a deprecated node, and $8$ are standard nodes. Over a burst of at most "
            r"$4$ requests, what is the probability that a fast-cache node is hit within the first $4$ requests and "
            r"strictly before the deprecated node is hit?"
        ),
        answer_exact="65/108",
        compute_fn=_ans_5,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Each request is an independent draw with replacement from $N = 12$ nodes: $a = 3$ fast-cache (Type A), $b = 1$ deprecated (Type B), "
            r"and $N - a - b = 8$ standard (neutral), with horizon $K = 4$. Let $A_n$ be the event that requests $1, \dots, n - 1$ hit standard nodes and request $n$ hits a fast-cache node."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By countable/finite additivity over the disjoint events $A_1, \dots, A_K$:"
            "\n"
            r"$$\mathbb{P}\left(\bigcup_{n=1}^K A_n\right) = \frac{a}{a + b}\left[1 - \left(\frac{N - a - b}{N}\right)^K\right].$$"
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Substituting $N = 12$, $a = 3$, $b = 1$, and $K = 4$:"
            "\n"
            r"$$\mathbb{P}\left(\bigcup_{n=1}^4 A_n\right) = \frac{3}{3 + 1}\left[1 - \left(\frac{8}{12}\right)^4\right] = \frac{3}{4}\left(1 - \frac{16}{81}\right) = \frac{3}{4} \cdot \frac{65}{81} = \frac{65}{108}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{65}{108}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v5)}."
        ),
    )

    return pb.build_list()


if __name__ == "__main__":
    rows = build()
    print(f"Built {len(rows)} valid records for S01-G02.")
