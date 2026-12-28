"""S06-G10: Indicator-Method Symmetric Matching & Occupancy Probabilities."""

from __future__ import annotations

import math
from fractions import Fraction
import sys
from pathlib import Path

ROOT = str(Path(__file__).resolve().parents[3])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from templates.author_lib import ProblemBuilder, fmt_p


def _perm_match_pmf(n: int, k: int) -> Fraction:
    # P(X = k) = (1/k!) * sum_{j=0}^{n-k} (-1)^j / j!
    s = sum(Fraction((-1) ** j, math.factorial(j)) for j in range(n - k + 1))
    return s / math.factorial(k)


def _balls_in_bins_pmf(n: int, m: int, k: int) -> Fraction:
    # P(X = k) = C(n, k) * sum_{j=0}^{n-k} (-1)^j * C(n-k, j) * ((n - k - j)/n)^m
    s = Fraction(0)
    for j in range(n - k + 1):
        term = ((-1) ** j) * math.comb(n - k, j) * Fraction(n - k - j, n) ** m
        s += term
    return math.comb(n, k) * s


def build() -> list[dict]:
    pb = ProblemBuilder("S06-G10")

    # 1. baseline: permutation_matching, n=8, k_lo=0, k_hi=0
    ans1 = _perm_match_pmf(8, 0)
    assert ans1 == Fraction(14833, 40320)
    v1 = float(ans1)
    pb.add(
        1,
        bucket="baseline",
        mode_tags=["permutation_matching"],
        params={"model_type": "permutation_matching", "n": 8, "k_lo": 0, "k_hi": 0},
        question=(
            r"An absentminded secretary places $8$ distinct letters uniformly at random into $8$ addressed envelopes "
            r"(one letter per envelope, a uniformly random permutation of $\{1, \dots, 8\}$). "
            r"Let $X$ be the number of letters placed in their correct envelopes. Find $\mathbb{P}(X = 0)$."
        ),
        answer_exact="14833/40320",
        compute_fn=lambda: v1,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $\pi$ be a uniformly random permutation of $\{1, \dots, 8\}$, and $X = \sum_{i=1}^8 \mathbf{1}_{\{\pi(i)=i\}}$. "
            r"We seek $\mathbb{P}(X = 0)$ (no fixed points)."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By the Principle of Inclusion–Exclusion:"
            "\n"
            r"$$\mathbb{P}(X = 0) = \sum_{j=0}^{n} \frac{(-1)^j}{j!}.$$"
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"For $n = 8$:"
            "\n"
            r"$$\mathbb{P}(X = 0) = 1 - 1 + \frac{1}{2!} - \frac{1}{3!} + \frac{1}{4!} - \frac{1}{5!} + \frac{1}{6!} - \frac{1}{7!} + \frac{1}{8!} = \frac{14833}{40320}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{14833}{40320}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v1)}."
        ),
    )

    # 2. edge_mode: balls_in_bins, n=12, m=25, k_lo=0, k_hi=2
    ans2 = sum(_balls_in_bins_pmf(12, 25, k) for k in range(0, 3))
    v2 = float(ans2)
    pb.add(
        2,
        bucket="edge_mode",
        mode_tags=["balls_in_bins"],
        params={"model_type": "balls_in_bins", "n": 12, "m": 25, "k_lo": 0, "k_hi": 2},
        question=(
            r"Twenty-five distinguishable balls ($m = 25$) are placed independently and uniformly at random into "
            r"$n = 12$ labeled boxes. Let $X$ be the number of empty boxes. Find the exact probability $\mathbb{P}(0 \le X \le 2)$."
        ),
        answer_exact=f"{ans2.numerator}/{ans2.denominator}",
        compute_fn=lambda: v2,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $m = 25$ balls be placed independently and uniformly into $n = 12$ boxes, and let $X$ be the number "
            r"of empty boxes. We seek $\mathbb{P}(0 \le X \le 2)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By the Principle of Inclusion–Exclusion, the exact PMF of $X$ is:"
            "\n"
            r"$$\mathbb{P}(X = k) = \binom{n}{k} \sum_{j=0}^{n-k} (-1)^j \binom{n-k}{j} \left(1 - \frac{k+j}{n}\right)^m.$$"
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"With $n = 12$ and $m = 25$, evaluating for $k = 0, 1, 2$:"
            "\n"
            rf"- $\mathbb{{P}}(X = 0) = {float(_balls_in_bins_pmf(12, 25, 0)):.6f}$,"
            "\n"
            rf"- $\mathbb{{P}}(X = 1) = {float(_balls_in_bins_pmf(12, 25, 1)):.6f}$,"
            "\n"
            rf"- $\mathbb{{P}}(X = 2) = {float(_balls_in_bins_pmf(12, 25, 2)):.6f}$."
            "\n"
            rf"Summing these three probabilities gives $\frac{{{ans2.numerator}}}{{{ans2.denominator}}} \approx {v2:.6f}$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\sum_{k=0}^{2} \binom{12}{k} \sum_{j=0}^{12-k} (-1)^j \binom{12-k}{j} \left(1 - \frac{k+j}{12}\right)^{25}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the exact sum gives {fmt_p(v2)}."
        ),
    )

    # 3. trap: permutation_matching, n=6, k_lo=2, k_hi=6 (dependent indicators, not Binomial(6, 1/6))
    ans3 = sum(_perm_match_pmf(6, k) for k in range(2, 7))
    assert ans3 == Fraction(191, 720)
    v3 = float(ans3)
    pb.add(
        3,
        bucket="trap",
        trap_tag="matching_indicators_assumed_independent",
        mode_tags=["permutation_matching"],
        params={"model_type": "permutation_matching", "n": 6, "k_lo": 2, "k_hi": 6},
        question=(
            r"Six guests each hand their hat to a coat-check attendant, who returns the $6$ hats in a uniformly random "
            r"permutation. Let $X$ be the number of guests who receive their own hat back. "
            r"Find the exact probability $\mathbb{P}(2 \le X \le 6)$."
        ),
        answer_exact="191/720",
        compute_fn=lambda: v3,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X = \sum_{i=1}^6 I_i$ be the number of fixed points in a uniformly random permutation of $6$ items. "
            r"We seek $\mathbb{P}(X \ge 2) = 1 - \mathbb{P}(X = 0) - \mathbb{P}(X = 1)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Although $\mathbb{E}[X] = 1$, the indicators $I_i$ are dependent (for example, $\mathbb{P}(X = 5) = 0$). "
            r"Using the exact matching PMF $\mathbb{P}(X = k) = \frac{1}{k!}\sum_{j=0}^{n-k} \frac{(-1)^j}{j!}$:"
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"For $n = 6$:"
            "\n"
            r"- $\mathbb{P}(X = 0) = \sum_{j=0}^6 \frac{(-1)^j}{j!} = \frac{265}{720} = \frac{53}{144}$."
            "\n"
            r"- $\mathbb{P}(X = 1) = \sum_{j=0}^5 \frac{(-1)^j}{j!} = \frac{44}{120} = \frac{11}{30}$."
            "\n"
            r"Therefore $\mathbb{P}(X \ge 2) = 1 - \frac{265}{720} - \frac{264}{720} = \frac{191}{720}$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{191}{720}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v3)}."
        ),
    )

    # 4. trap: balls_in_bins, n=6, m=10, k_lo=0, k_hi=0 (coupon collector / all bins occupied)
    ans4 = _balls_in_bins_pmf(6, 10, 0)
    v4 = float(ans4)
    pb.add(
        4,
        bucket="trap",
        trap_tag="balls_in_bins_binomial_independence_fallacy",
        mode_tags=["balls_in_bins"],
        params={"model_type": "balls_in_bins", "n": 6, "m": 10, "k_lo": 0, "k_hi": 0},
        question=(
            r"Ten distinguishable tasks ($m = 10$) are assigned independently and uniformly at random to $n = 6$ servers. "
            r"Let $X$ be the number of servers that receive zero tasks. Find the exact probability $\mathbb{P}(X = 0)$ "
            r"(that every server receives at least one task)."
        ),
        answer_exact=f"{ans4.numerator}/{ans4.denominator}",
        compute_fn=lambda: v4,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $m = 10$ tasks be assigned independently and uniformly to $n = 6$ servers, and let $X$ be the number of "
            r"empty servers. We seek $\mathbb{P}(X = 0)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Because the server-empty indicators are negatively correlated, $\big(1 - (5/6)^{10}\big)^6$ is incorrect. "
            r"By Inclusion–Exclusion:"
            "\n"
            r"$$\mathbb{P}(X = 0) = \sum_{j=0}^{6} (-1)^j \binom{6}{j} \left(1 - \frac{j}{6}\right)^{10}.$$"
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Expanding the sum:"
            "\n"
            r"$$\mathbb{P}(X = 0) = 1 - 6\left(\frac{5}{6}\right)^{10} + 15\left(\frac{4}{6}\right)^{10} "
            r"- 20\left(\frac{3}{6}\right)^{10} + 15\left(\frac{2}{6}\right)^{10} - 6\left(\frac{1}{6}\right)^{10} "
            rf"= \frac{{{ans4.numerator}}}{{{ans4.denominator}}}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            rf"$\frac{{{ans4.numerator}}}{{{ans4.denominator}}}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v4)}."
        ),
    )

    # 5. twin of 001: permutation_matching, n=6, k_lo=0, k_hi=0
    ans5 = _perm_match_pmf(6, 0)
    assert ans5 == Fraction(53, 144)
    v5 = float(ans5)
    pb.add(
        5,
        bucket="twin",
        twin_of="S06-G10-001",
        mode_tags=["permutation_matching"],
        params={"model_type": "permutation_matching", "n": 6, "k_lo": 0, "k_hi": 0},
        question=(
            r"In a Secret Santa exchange with $6$ participants, names are drawn in a uniformly random permutation "
            r"of $\{1, \dots, 6\}$. Let $X$ be the number of participants who draw their own name. "
            r"Find the exact probability $\mathbb{P}(X = 0)$."
        ),
        answer_exact="53/144",
        compute_fn=lambda: v5,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X$ be the number of fixed points in a uniformly random permutation of $6$ elements. "
            r"We seek $\mathbb{P}(X = 0)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By Inclusion–Exclusion, $\mathbb{P}(X = 0) = \sum_{j=0}^{6} \frac{(-1)^j}{j!}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Evaluating for $n = 6$:"
            "\n"
            r"$$\mathbb{P}(X = 0) = 1 - 1 + \frac{1}{2} - \frac{1}{6} + \frac{1}{24} - \frac{1}{120} + \frac{1}{720} = \frac{265}{720} = \frac{53}{144}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{53}{144}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v5)}."
        ),
    )

    return pb.build_list()


if __name__ == "__main__":
    rows = build()
    print(f"Built {len(rows)} valid records for S06-G10.")
