"""Author module for S01-G07: Generalized Birthday & Multi-Way Collision Problem."""

from __future__ import annotations

import math
from fractions import Fraction
import sys
from pathlib import Path

ROOT = str(Path(__file__).resolve().parents[3])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from templates.author_lib import ProblemBuilder, fmt_p


def _count_no_r_collision(n: int, n_bins: int, r: int) -> int:
    """Exact DP for number of tuples in {1,...,M}^n with max bin occupancy < r."""
    dp = [0] * (n + 1)
    dp[0] = 1
    for _ in range(n_bins):
        new_dp = [0] * (n + 1)
        for s in range(n + 1):
            if dp[s] == 0:
                continue
            for j in range(min(r, n - s + 1)):
                new_dp[s + j] += dp[s] * math.comb(n - s, j)
        dp = new_dp
    return dp[n]


def build() -> list[dict]:
    pb = ProblemBuilder("S01-G07")

    # 1. baseline: at_least_one_r_collision (n=15, M=365, r=2)
    def _ans_1() -> float:
        no_coll = 1
        for i in range(15):
            no_coll *= (365 - i)
        val = 1 - Fraction(no_coll, 365 ** 15)
        return float(val)

    v1 = _ans_1()
    pb.add(
        1,
        bucket="baseline",
        mode_tags=["at_least_one_r_collision"],
        params={"n": 15, "n_bins": 365, "r": 2, "mode": "at_least_one_r_collision"},
        question=(
            r"Fifteen people are in a room, and each person's birthday is independently and uniformly distributed across "
            r"$365$ equally likely days of the year. What is the probability that at least $2$ people share the same birthday?"
        ),
        answer_exact="1 - 365! / ((365 - 15)! * 365^15)",
        compute_fn=_ans_1,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $B_1, \dots, B_{15} \stackrel{\text{i.i.d.}}{\sim} \mathrm{DU}(1, 365)$ ($n = 15$, $M = 365$, $r = 2$). "
            r"We seek $\mathbb{P}(\max_j C_j \ge 2) = 1 - \mathbb{P}(\text{all } 15 \text{ birthdays distinct})$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Under the classical uniform model on $\Omega = \{1, \dots, M\}^n$ with $|\Omega| = M^n$, the number of collision-free tuples for $r = 2$ is $M^{\underline{n}} = \prod_{i=0}^{n-1}(M - i)$:"
            "\n"
            r"$$\mathbb{P}(\max_j C_j \ge 2) = 1 - \prod_{i=0}^{n-1}\left(1 - \frac{i}{M}\right).$$"
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Substituting $n = 15$ and $M = 365$:"
            "\n"
            r"$$\mathbb{P}(\max_j C_j \ge 2) = 1 - \frac{365 \cdot 364 \cdots 351}{365^{15}}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$1 - \frac{365^{\underline{15}}}{365^{15}}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the product gives {fmt_p(v1)}."
        ),
    )

    # 2. edge_mode: no_r_collision with r=3 (n=10, M=12, r=3)
    def _ans_2() -> float:
        cnt = _count_no_r_collision(10, 12, 3)
        # Cross-check with closed form for r=3
        cf = 0
        for k in range(10 // 2 + 1):
            if 12 - 10 + k >= 0:
                cf += (math.factorial(12) * math.factorial(10)) // (
                    math.factorial(12 - 10 + k) * math.factorial(k) * math.factorial(10 - 2 * k) * (2 ** k)
                )
        assert cnt == cf
        val = Fraction(cnt, 12 ** 10)
        return float(val)

    v2 = _ans_2()
    pb.add(
        2,
        bucket="edge_mode",
        mode_tags=["no_r_collision"],
        params={"n": 10, "n_bins": 12, "r": 3, "mode": "no_r_collision"},
        question=(
            r"Ten employees each independently have their birth month chosen uniformly at random from the $12$ months "
            r"of the year. What is the probability that no month contains $3$ or more of these employees (i.e., every month "
            r"has at most $2$ employees)?"
        ),
        answer_exact="517825/995328",
        compute_fn=_ans_2,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $B_1, \dots, B_{10} \stackrel{\text{i.i.d.}}{\sim} \mathrm{DU}(1, 12)$ ($n = 10$, $M = 12$, $r = 3$). "
            r"We seek $\mathbb{P}(\max_j C_j < 3)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"For $r = 3$, a tuple has at most $2$ items per bin if $k$ bins receive $2$ items and $n - 2k$ bins receive $1$ item ($0 \le k \le \lfloor n/2 \rfloor$):"
            "\n"
            r"$$N(n, M, < 3) = \sum_{k=0}^{\lfloor n/2 \rfloor} \frac{M!\, n!}{(M - n + k)!\, k!\, (n - 2k)!\, 2^k}, \qquad \mathbb{P}(\max_j C_j < 3) = \frac{N(n, M, < 3)}{M^n}.$$"
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Summing over $k = 0, 1, 2, 3, 4, 5$ with $n = 10, M = 12$ yields $N(10, 12, < 3) = 32{,}212{,}857{,}600$, and $12^{10} = 61{,}917{,}364{,}224$:"
            "\n"
            r"$$\mathbb{P}(\max_j C_j < 3) = \frac{32{,}212{,}857{,}600}{61{,}917{,}364{,}224} = \frac{517825}{995328}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{517825}{995328}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the exact ratio gives {fmt_p(v2)}."
        ),
    )

    # 3. trap: birthday_complement_confusion (n=8, M=20, r=2, no_r_collision)
    def _ans_3() -> float:
        no_coll = 1
        for i in range(8):
            no_coll *= (20 - i)
        val = Fraction(no_coll, 20 ** 8)
        return float(val)

    v3 = _ans_3()
    pb.add(
        3,
        bucket="trap",
        trap_tag="birthday_complement_confusion",
        mode_tags=["no_r_collision"],
        params={"n": 8, "n_bins": 20, "r": 2, "mode": "no_r_collision"},
        question=(
            r"Eight independent requests are each assigned uniformly at random to one of $20$ hash buckets. "
            r"What is the probability that **all $8$ requests land in distinct buckets** (i.e., there are no collisions)?"
        ),
        answer_exact="20! / (12! * 20^8)",
        compute_fn=_ans_3,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $B_1, \dots, B_8 \stackrel{\text{i.i.d.}}{\sim} \mathrm{DU}(1, 20)$ ($n = 8$, $M = 20$, $r = 2$). "
            r"We seek $\mathbb{P}(\max_j C_j < 2)$, the probability of NO collision."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Unlike the standard birthday query (which asks for at least one collision), here we directly compute the collision-free probability:"
            "\n"
            r"$$\mathbb{P}(\text{no collision}) = \frac{M^{\underline{n}}}{M^n} = \prod_{i=0}^{n-1}\left(1 - \frac{i}{M}\right).$$"
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Substituting $n = 8$ and $M = 20$:"
            "\n"
            r"$$\mathbb{P}(\text{no collision}) = \frac{20 \cdot 19 \cdot 18 \cdot 17 \cdot 16 \cdot 15 \cdot 14 \cdot 13}{20^8}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{20^{\underline{8}}}{20^8}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the exact ratio gives {fmt_p(v3)}."
        ),
    )

    # 4. trap: triple_vs_pair_collision (n=12, M=30, r=3, at_least_one_r_collision)
    def _ans_4() -> float:
        cnt = _count_no_r_collision(12, 30, 3)
        val = 1 - Fraction(cnt, 30 ** 12)
        return float(val)

    v4 = _ans_4()
    pb.add(
        4,
        bucket="trap",
        trap_tag="triple_vs_pair_collision",
        mode_tags=["at_least_one_r_collision"],
        params={"n": 12, "n_bins": 30, "r": 3, "mode": "at_least_one_r_collision"},
        question=(
            r"Twelve balls are dropped independently and uniformly at random into $30$ numbered bins. "
            r"What is the probability that at least one bin receives **$3$ or more** balls?"
        ),
        answer_exact="1 - N(12, 30, < 3) / 30^12",
        compute_fn=_ans_4,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $B_1, \dots, B_{12} \stackrel{\text{i.i.d.}}{\sim} \mathrm{DU}(1, 30)$ ($n = 12$, $M = 30$, $r = 3$). "
            r"We seek $\mathbb{P}(\max_j C_j \ge 3) = 1 - \mathbb{P}(\max_j C_j < 3)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"This is a triple-collision ($r = 3$) threshold, NOT a pairwise ($r = 2$) collision. Using the exact count of tuples with max occupancy $< 3$:"
            "\n"
            r"$$N(n, M, < 3) = \sum_{k=0}^{\lfloor n/2 \rfloor} \frac{M!\, n!}{(M - n + k)!\, k!\, (n - 2k)!\, 2^k}, \qquad \mathbb{P}(\max_j C_j \ge 3) = 1 - \frac{N(n, M, < 3)}{M^n}.$$"
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Evaluating $N(12, 30, < 3)$ across $k = 0, \dots, 6$ and dividing by $30^{12}$, then subtracting from $1$, gives the exact collision probability."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$1 - \frac{N(12, 30, < 3)}{30^{12}}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the exact expression gives {fmt_p(v4)}."
        ),
    )

    # 5. twin of 001: at_least_one_r_collision (n=18, M=365, r=2)
    def _ans_5() -> float:
        no_coll = 1
        for i in range(18):
            no_coll *= (365 - i)
        val = 1 - Fraction(no_coll, 365 ** 18)
        return float(val)

    v5 = _ans_5()
    pb.add(
        5,
        bucket="twin",
        twin_of="S01-G07-001",
        mode_tags=["at_least_one_r_collision"],
        params={"n": 18, "n_bins": 365, "r": 2, "mode": "at_least_one_r_collision"},
        question=(
            r"Eighteen microservices are each independently assigned a random shard ID uniformly from $\{1, 2, \dots, 365\}$. "
            r"What is the probability that at least $2$ microservices are assigned the same shard ID?"
        ),
        answer_exact="1 - 365! / ((365 - 18)! * 365^18)",
        compute_fn=_ans_5,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $B_1, \dots, B_{18} \stackrel{\text{i.i.d.}}{\sim} \mathrm{DU}(1, 365)$ ($n = 18$, $M = 365$, $r = 2$). "
            r"We seek $\mathbb{P}(\max_j C_j \ge 2)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By the complement rule and pairwise collision-free counting:"
            "\n"
            r"$$\mathbb{P}(\max_j C_j \ge 2) = 1 - \prod_{i=0}^{n-1}\left(1 - \frac{i}{M}\right).$$"
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Substituting $n = 18$ and $M = 365$:"
            "\n"
            r"$$\mathbb{P}(\max_j C_j \ge 2) = 1 - \frac{365^{\underline{18}}}{365^{18}}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$1 - \frac{365^{\underline{18}}}{365^{18}}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the product gives {fmt_p(v5)}."
        ),
    )

    return pb.build_list()


if __name__ == "__main__":
    rows = build()
    print(f"Built {len(rows)} valid records for S01-G07.")
