"""S02-G06: Independent Non-Identical Events and Series-Parallel System Reliability."""

from __future__ import annotations

from fractions import Fraction
import sys
from pathlib import Path

ROOT = str(Path(__file__).resolve().parents[3])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from templates.author_lib import ProblemBuilder, fmt_p


def _solve_g06(
    p_matrix: list[list[Fraction]], query_mode: str, k: int | None = None
) -> Fraction:
    if query_mode == "series_parallel_up":
        ans = Fraction(1, 1)
        for row in p_matrix:
            fail_all = Fraction(1, 1)
            for p in row:
                fail_all *= 1 - p
            ans *= 1 - fail_all
    elif query_mode == "none":
        ans = Fraction(1, 1)
        for p in p_matrix[0]:
            ans *= 1 - p
    elif query_mode == "at_least_one":
        fail_all = Fraction(1, 1)
        for p in p_matrix[0]:
            fail_all *= 1 - p
        ans = 1 - fail_all
    elif query_mode == "exact_k":
        assert k is not None
        dp = [Fraction(1, 1)] + [Fraction(0, 1)] * len(p_matrix[0])
        for p in p_matrix[0]:
            new_dp = [Fraction(0, 1)] * len(dp)
            for j, val in enumerate(dp):
                if val == 0:
                    continue
                new_dp[j] += val * (1 - p)
                if j + 1 < len(dp):
                    new_dp[j + 1] += val * p
            dp = new_dp
        ans = dp[k]
    else:
        raise ValueError(query_mode)

    assert Fraction(1, 100) <= ans <= Fraction(99, 100), f"ans={float(ans)} out of [0.01, 0.99]"
    return ans


def build() -> list[dict]:
    pb = ProblemBuilder("S02-G06")

    # 1. baseline: series_parallel_up (2x2)
    ans1 = _solve_g06(
        [[Fraction(4, 5), Fraction(4, 5)], [Fraction(7, 10), Fraction(7, 10)]],
        "series_parallel_up",
    )
    assert ans1 == Fraction(24, 25) * Fraction(91, 100)
    v1 = float(ans1)
    pb.add(
        1,
        bucket="baseline",
        mode_tags=["series_parallel_up"],
        params={
            "m_stages": 2, "m_widths": [2, 2],
            "p_matrix": [[0.8, 0.8], [0.7, 0.7]],
            "query_mode": "series_parallel_up",
        },
        question=(
            r"A network routing path consists of $2$ stages connected in series. Stage $1$ has $2$ parallel links, "
            r"each working with probability $0.8$, and Stage $2$ has $2$ parallel links, each working with probability $0.7$. "
            r"All $4$ links operate mutually independently, and the path is operational if and only if every stage has "
            r"at least one working link. What is the probability that the routing path is operational?"
        ),
        answer_exact=f"{ans1.numerator}/{ans1.denominator}",
        compute_fn=lambda v=v1: v,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $A_{j,l}$ be the event that link $l$ in stage $j$ works ($j \in \{1, 2\}, l \in \{1, 2\}$), "
            r"with $p_{1,1}=p_{1,2}=0.8$ and $p_{2,1}=p_{2,2}=0.7$. All $A_{j,l}$ are mutually independent."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By mutual independence and complement preservation, the system reliability is"
            "\n"
            r"$$\mathbb{P}(E) = \prod_{j=1}^2 \left(1 - \prod_{l=1}^2 (1 - p_{j,l})\right).$$"
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Stage $1$ works with probability $1 - (1 - 0.8)^2 = 1 - 0.04 = 0.96$. "
            r"Stage $2$ works with probability $1 - (1 - 0.7)^2 = 1 - 0.09 = 0.91$. "
            r"Multiplying gives $0.96 \times 0.91 = 0.8736 = \frac{546}{625}$."
            "\n\n"
            "**4. Exact Answer**\n"
            rf"$\frac{{{ans1.numerator}}}{{{ans1.denominator}}}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v1)}."
        ),
    )

    # 2. edge_mode: at_least_one
    ans2 = _solve_g06(
        [[Fraction(2, 10), Fraction(3, 10), Fraction(4, 10), Fraction(5, 10)]],
        "at_least_one",
    )
    v2 = float(ans2)
    pb.add(
        2,
        bucket="edge_mode",
        mode_tags=["at_least_one"],
        params={
            "m_stages": 1, "m_widths": [4],
            "p_matrix": [[0.2, 0.3, 0.4, 0.5]],
            "query_mode": "at_least_one",
        },
        question=(
            r"Four independent motion sensors monitor a warehouse entrance, with individual detection probabilities "
            r"$0.2, 0.3, 0.4,$ and $0.5$. What is the probability that at least one sensor detects an intruder?"
        ),
        answer_exact=f"{ans2.numerator}/{ans2.denominator}",
        compute_fn=lambda v=v2: v,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $A_1, A_2, A_3, A_4$ be the mutually independent detection events with $p = (0.2, 0.3, 0.4, 0.5)$. "
            r"We seek $\mathbb{P}\!\left(\bigcup_{l=1}^4 A_l\right)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By the complement rule and mutual independence of $A_1^c, \dots, A_4^c$:"
            "\n"
            r"$$\mathbb{P}\!\left(\bigcup_{l=1}^4 A_l\right) = 1 - \prod_{l=1}^4 (1 - p_l).$$"
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"The product of failure probabilities is $(0.8)(0.7)(0.6)(0.5) = 0.168$, so "
            rf"$\mathbb{{P}}(\bigcup_{{l=1}}^4 A_l) = 1 - 0.168 = 0.832 = \frac{{{ans2.numerator}}}{{{ans2.denominator}}}$."
            "\n\n"
            "**4. Exact Answer**\n"
            rf"$\frac{{{ans2.numerator}}}{{{ans2.denominator}}}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v2)}."
        ),
    )

    # 3. edge_mode: none
    ans3 = _solve_g06(
        [[Fraction(15, 100), Fraction(25, 100), Fraction(30, 100), Fraction(20, 100)]],
        "none",
    )
    v3 = float(ans3)
    pb.add(
        3,
        bucket="edge_mode",
        mode_tags=["none"],
        params={
            "m_stages": 1, "m_widths": [4],
            "p_matrix": [[0.15, 0.25, 0.3, 0.2]],
            "query_mode": "none",
        },
        question=(
            r"A software release faces $4$ mutually independent risk events occurring with probabilities "
            r"$0.15, 0.25, 0.30,$ and $0.20$. What is the probability that none of the $4$ risk events occur?"
        ),
        answer_exact=f"{ans3.numerator}/{ans3.denominator}",
        compute_fn=lambda v=v3: v,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $A_1, \dots, A_4$ be the mutually independent risk events with probabilities $(0.15, 0.25, 0.30, 0.20)$. "
            r"We seek $\mathbb{P}\!\left(\bigcap_{l=1}^4 A_l^c\right)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Since complements preserve mutual independence, $\mathbb{P}\!\left(\bigcap_{l=1}^4 A_l^c\right) = \prod_{l=1}^4 (1 - p_l)$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Multiplying gives $(0.85)(0.75)(0.70)(0.80) = 0.357 = \frac{357}{1000}$."
            "\n\n"
            "**4. Exact Answer**\n"
            rf"$\frac{{{ans3.numerator}}}{{{ans3.denominator}}}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v3)}."
        ),
    )

    # 4. edge_mode: exact_k
    ans4 = _solve_g06(
        [[Fraction(2, 10), Fraction(4, 10), Fraction(5, 10), Fraction(6, 10)]],
        "exact_k",
        k=2,
    )
    v4 = float(ans4)
    pb.add(
        4,
        bucket="edge_mode",
        mode_tags=["exact_k"],
        params={
            "m_stages": 1, "m_widths": [4],
            "p_matrix": [[0.2, 0.4, 0.5, 0.6]],
            "query_mode": "exact_k", "k": 2,
        },
        question=(
            r"Four mutually independent backup generators start on demand with probabilities $0.2, 0.4, 0.5,$ and $0.6$ "
            r"respectively. What is the probability that exactly $2$ of the $4$ generators start?"
        ),
        answer_exact=f"{ans4.numerator}/{ans4.denominator}",
        compute_fn=lambda v=v4: v,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $I_l \sim \mathrm{Bern}(p_l)$ be independent indicators for $p = (0.2, 0.4, 0.5, 0.6)$, and $K = \sum_{l=1}^4 I_l$. "
            r"We seek $\mathbb{P}(K = 2)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Summing over all $\binom{4}{2} = 6$ subsets $S \subset \{1,2,3,4\}$ of size $2$:"
            "\n"
            r"$$\mathbb{P}(K = 2) = \sum_{|S|=2} \left(\prod_{l \in S} p_l\right)\left(\prod_{l \notin S} (1 - p_l)\right).$$"
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Evaluating the $6$ subsets:"
            "\n"
            r"- $\{1,2\}$: $(0.2)(0.4)(0.5)(0.4) = 0.016$;"
            "\n"
            r"- $\{1,3\}$: $(0.2)(0.5)(0.6)(0.4) = 0.024$;"
            "\n"
            r"- $\{1,4\}$: $(0.2)(0.6)(0.6)(0.5) = 0.036$;"
            "\n"
            r"- $\{2,3\}$: $(0.4)(0.5)(0.8)(0.4) = 0.064$;"
            "\n"
            r"- $\{2,4\}$: $(0.4)(0.6)(0.8)(0.5) = 0.096$;"
            "\n"
            r"- $\{3,4\}$: $(0.5)(0.6)(0.8)(0.6) = 0.144$."
            "\n"
            rf"Summing gives $0.016 + 0.024 + 0.036 + 0.064 + 0.096 + 0.144 = 0.380 = \frac{{{ans4.numerator}}}{{{ans4.denominator}}}$."
            "\n\n"
            "**4. Exact Answer**\n"
            rf"$\frac{{{ans4.numerator}}}{{{ans4.denominator}}}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v4)}."
        ),
    )

    # 5. trap: failure_vs_reliability_inversion
    ans5 = _solve_g06(
        [[Fraction(85, 100), Fraction(85, 100)], [Fraction(9, 10), Fraction(9, 10), Fraction(9, 10)]],
        "series_parallel_up",
    )
    v5 = float(ans5)
    pb.add(
        5,
        bucket="trap",
        trap_tag="failure_vs_reliability_inversion",
        mode_tags=["series_parallel_up"],
        params={
            "m_stages": 2, "m_widths": [2, 3],
            "p_matrix": [[0.85, 0.85], [0.9, 0.9, 0.9]],
            "query_mode": "series_parallel_up",
        },
        question=(
            r"A power subsystem has $2$ stages connected in series. Stage $1$ has $2$ parallel switches, each failing "
            r"with probability $0.15$, and Stage $2$ has $3$ parallel relays, each failing with probability $0.10$. "
            r"All $5$ components fail mutually independently, and the subsystem works iff every stage has at least one "
            r"non-failing component. What is the probability that the subsystem works?"
        ),
        answer_exact=f"{ans5.numerator}/{ans5.denominator}",
        compute_fn=lambda v=v5: v,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Stage $1$ has failure probability $f_1 = 0.15$ (working probability $p_1 = 0.85$, width $m_1 = 2$) and "
            r"Stage $2$ has failure probability $f_2 = 0.10$ (working probability $p_2 = 0.90$, width $m_2 = 3$)."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Stage $j$ fails only if all $m_j$ parallel components fail, so $\mathbb{P}(\text{system works}) = (1 - f_1^2)(1 - f_2^3)$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"We have $1 - 0.15^2 = 1 - 0.0225 = 0.9775$ and $1 - 0.10^3 = 1 - 0.001 = 0.999$. "
            rf"Multiplying gives $0.9775 \times 0.999 = 0.9765225 = \frac{{{ans5.numerator}}}{{{ans5.denominator}}}$."
            "\n\n"
            "**4. Exact Answer**\n"
            rf"$\frac{{{ans5.numerator}}}{{{ans5.denominator}}}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v5)}."
        ),
    )

    # 6. trap: series_vs_parallel_confusion (single-point-of-failure stages)
    ans6 = _solve_g06(
        [[Fraction(9, 10)], [Fraction(6, 10), Fraction(6, 10)], [Fraction(8, 10)]],
        "series_parallel_up",
    )
    v6 = float(ans6)
    pb.add(
        6,
        bucket="trap",
        trap_tag="series_vs_parallel_confusion",
        mode_tags=["series_parallel_up"],
        params={
            "m_stages": 3, "m_widths": [1, 2, 1],
            "p_matrix": [[0.9], [0.6, 0.6], [0.8]],
            "query_mode": "series_parallel_up",
        },
        question=(
            r"A data pipeline has $3$ stages in series. Stage $1$ consists of a single gateway working with probability $0.9$; "
            r"Stage $2$ consists of $2$ parallel workers, each working with probability $0.6$; and Stage $3$ consists of a single "
            r"database working with probability $0.8$. All $4$ components operate mutually independently. What is the probability "
            r"that the pipeline is operational?"
        ),
        answer_exact=f"{ans6.numerator}/{ans6.denominator}",
        compute_fn=lambda v=v6: v,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Stage widths are $(1, 2, 1)$ with component working probabilities $p_{1,1}=0.9$, $p_{2,1}=p_{2,2}=0.6$, $p_{3,1}=0.8$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By independence across stages and parallel redundancy in Stage $2$:"
            "\n"
            r"$$\mathbb{P}(E) = p_{1,1} \cdot \left(1 - (1 - p_{2,1})(1 - p_{2,2})\right) \cdot p_{3,1}.$$"
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Stage $2$ works with probability $1 - 0.4^2 = 0.84$. "
            rf"Thus $\mathbb{{P}}(E) = 0.9 \times 0.84 \times 0.8 = 0.6048 = \frac{{{ans6.numerator}}}{{{ans6.denominator}}}$."
            "\n\n"
            "**4. Exact Answer**\n"
            rf"$\frac{{{ans6.numerator}}}{{{ans6.denominator}}}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v6)}."
        ),
    )

    # 7. twin of 001: series_parallel_up
    ans7 = _solve_g06(
        [[Fraction(3, 4), Fraction(4, 5)], [Fraction(6, 10), Fraction(7, 10), Fraction(5, 10)]],
        "series_parallel_up",
    )
    v7 = float(ans7)
    pb.add(
        7,
        bucket="twin",
        twin_of="S02-G06-001",
        mode_tags=["series_parallel_up"],
        params={
            "m_stages": 2, "m_widths": [2, 3],
            "p_matrix": [[0.75, 0.8], [0.6, 0.7, 0.5]],
            "query_mode": "series_parallel_up",
        },
        question=(
            r"A water filtration plant uses $2$ stages in series. Stage $1$ has $2$ parallel pre-filters working independently "
            r"with probabilities $0.75$ and $0.80$. Stage $2$ has $3$ parallel membranes working independently with probabilities "
            r"$0.60, 0.70,$ and $0.50$. All $5$ components are mutually independent. What is the probability that the plant "
            r"functions (at least one working unit in each stage)?"
        ),
        answer_exact=f"{ans7.numerator}/{ans7.denominator}",
        compute_fn=lambda v=v7: v,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $p_{1} = (0.75, 0.80)$ and $p_{2} = (0.60, 0.70, 0.50)$ be the working probabilities in Stages $1$ and $2$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"$\mathbb{P}(E) = \left(1 - (1 - 0.75)(1 - 0.80)\right)\left(1 - (1 - 0.60)(1 - 0.70)(1 - 0.50)\right)$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Stage $1$ reliability: $1 - (0.25)(0.20) = 1 - 0.05 = 0.95$. "
            r"Stage $2$ reliability: $1 - (0.40)(0.30)(0.50) = 1 - 0.06 = 0.94$. "
            rf"Multiplying gives $0.95 \times 0.94 = 0.893 = \frac{{{ans7.numerator}}}{{{ans7.denominator}}}$."
            "\n\n"
            "**4. Exact Answer**\n"
            rf"$\frac{{{ans7.numerator}}}{{{ans7.denominator}}}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v7)}."
        ),
    )

    # 8. twin of 005: failure_vs_reliability_inversion
    ans8 = _solve_g06(
        [[Fraction(4, 5), Fraction(4, 5), Fraction(4, 5)], [Fraction(9, 10), Fraction(9, 10)]],
        "series_parallel_up",
    )
    v8 = float(ans8)
    pb.add(
        8,
        bucket="twin",
        twin_of="S02-G06-005",
        mode_tags=["series_parallel_up"],
        params={
            "m_stages": 2, "m_widths": [3, 2],
            "p_matrix": [[0.8, 0.8, 0.8], [0.9, 0.9]],
            "query_mode": "series_parallel_up",
        },
        question=(
            r"An avionics relay assembly has $2$ stages in series. Stage $1$ has $3$ parallel channels, each failing "
            r"with probability $0.20$, and Stage $2$ has $2$ parallel channels, each failing with probability $0.10$. "
            r"All $5$ channels fail mutually independently. What is the probability that the assembly operates (at least "
            r"one non-failing channel in each stage)?"
        ),
        answer_exact=f"{ans8.numerator}/{ans8.denominator}",
        compute_fn=lambda v=v8: v,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Stage $1$ has $3$ parallel channels with failure probability $f_1 = 0.20$ ($p_1 = 0.80$), "
            r"and Stage $2$ has $2$ parallel channels with failure probability $f_2 = 0.10$ ($p_2 = 0.90$)."
            "\n\n"
            "**2. Method & Formula**\n"
            r"$\mathbb{P}(E) = (1 - 0.20^3)(1 - 0.10^2)$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"We have $1 - 0.008 = 0.992$ and $1 - 0.01 = 0.99$, so "
            rf"$\mathbb{{P}}(E) = 0.992 \times 0.99 = 0.98208 = \frac{{{ans8.numerator}}}{{{ans8.denominator}}}$."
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
    print(f"Built {len(rows)} valid records for S02-G06.")
