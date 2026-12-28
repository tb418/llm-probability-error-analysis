"""S04-G06: Static Poisson Counts Across Independent Periods/Regions & Zero-Event Binomials."""

from __future__ import annotations

import math
import sys
from pathlib import Path

ROOT = str(Path(__file__).resolve().parents[3])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from templates.author_lib import ProblemBuilder, fmt_p


def _pois_pmf(lam: float, k: int) -> float:
    return math.exp(-lam) * (lam ** k) / math.factorial(k)


def build() -> list[dict]:
    pb = ProblemBuilder("S04-G06")

    # 1. baseline: block_joint
    def _ans_1() -> float:
        p1 = sum(_pois_pmf(3.0, k) for k in range(1, 4))
        p2 = sum(_pois_pmf(4.0, k) for k in range(2, 6))
        return p1 * p2

    v1 = _ans_1()
    pb.add(
        1,
        bucket="baseline",
        mode_tags=["block_joint"],
        params={"r": 2.0, "m_blocks": 2, "w": [1.5, 2.0], "mode": "block_joint", "a": [1, 2], "b": [3, 5]},
        question=(
            r"Support emails arrive at a helpdesk according to a Poisson model at a constant rate of $r = 2.0$ emails per hour, "
            r"with independent counts across disjoint time intervals. Consider two disjoint intervals of lengths $1.5$ hours and $2.0$ hours, "
            r"with counts $X_1 \sim \mathrm{Pn}(3.0)$ and $X_2 \sim \mathrm{Pn}(4.0)$. "
            r"What is the probability that $1 \le X_1 \le 3$ and $2 \le X_2 \le 5$?"
        ),
        answer_exact="e^(-7) * (3 + 9/2 + 27/6) * (16/2 + 64/6 + 256/24 + 1024/120)",
        compute_fn=_ans_1,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X_1 \sim \mathrm{Pn}(2.0 \times 1.5) = \mathrm{Pn}(3.0)$ and $X_2 \sim \mathrm{Pn}(2.0 \times 2.0) = \mathrm{Pn}(4.0)$ be independent. "
            r"We seek $\mathbb{P}(1 \le X_1 \le 3 \text{ and } 2 \le X_2 \le 5)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By independence of disjoint intervals, $\mathbb{P}(a_1 \le X_1 \le b_1, a_2 \le X_2 \le b_2) = \mathbb{P}(a_1 \le X_1 \le b_1)\mathbb{P}(a_2 \le X_2 \le b_2)$, "
            r"where $\mathbb{P}(X_j = k) = e^{-\lambda_j} \frac{\lambda_j^k}{k!}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"For $X_1 \sim \mathrm{Pn}(3)$ and $X_2 \sim \mathrm{Pn}(4)$:"
            "\n"
            r"$$\mathbb{P}(1 \le X_1 \le 3) = e^{-3}\left(3 + \frac{9}{2} + \frac{27}{6}\right) = 12 e^{-3} \approx 0.597445,$$"
            "\n"
            r"$$\mathbb{P}(2 \le X_2 \le 5) = e^{-4}\left(8 + \frac{32}{3} + \frac{32}{3} + \frac{128}{15}\right) = \frac{568}{15} e^{-4} \approx 0.693552.$$"
            "\n"
            r"Multiplying the two independent probabilities yields $\frac{2272}{5} e^{-7}$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{2272}{5} e^{-7}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the expression gives {fmt_p(v1)}."
        ),
    )

    # 2. edge_mode: cumulative_intervals
    def _ans_2() -> float:
        return _pois_pmf(2.0, 2) ** 3

    v2 = _ans_2()
    pb.add(
        2,
        bucket="edge_mode",
        mode_tags=["cumulative_intervals"],
        params={"r": 2.0, "m_blocks": 3, "w": [1.0, 1.0, 1.0], "mode": "cumulative_intervals", "c": [2, 4, 6]},
        question=(
            r"Customers enter a bakery independently across disjoint intervals at a constant rate of $r = 2.0$ per hour. "
            r"Let $S_1, S_2, S_3$ denote the cumulative customer counts after $1, 2,$ and $3$ hours respectively (so the $3$ hourly increments "
            r"$X_1, X_2, X_3$ are independent $\mathrm{Pn}(2.0)$ random variables). "
            r"What is the probability that $S_1 = 2$, $S_2 = 4$, and $S_3 = 6$?"
        ),
        answer_exact="8 * e^(-6)",
        compute_fn=_ans_2,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X_1 = S_1$, $X_2 = S_2 - S_1$, and $X_3 = S_3 - S_2$ be the customer counts in hours $1, 2,$ and $3$. "
            r"Each $X_j \stackrel{\text{i.i.d.}}{\sim} \mathrm{Pn}(2.0)$. We seek $\mathbb{P}(S_1 = 2, S_2 = 4, S_3 = 6)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Rewriting the cumulative event in terms of independent increments gives $\{X_1 = 2, X_2 = 2, X_3 = 2\}$, "
            r"so $\mathbb{P}(S_1 = 2, S_2 = 4, S_3 = 6) = \prod_{j=1}^{3} \mathbb{P}(X_j = 2)$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Since $\mathbb{P}(X_j = 2) = e^{-2} \frac{2^2}{2!} = 2 e^{-2}$:"
            "\n"
            r"$$\mathbb{P}(S_1 = 2, S_2 = 4, S_3 = 6) = (2 e^{-2})^3 = 8 e^{-6}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$8 e^{-6}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the expression gives {fmt_p(v2)}."
        ),
    )

    # 3. edge_mode: threshold_blocks, ge
    def _ans_3() -> float:
        q = _pois_pmf(1.5, 0) + _pois_pmf(1.5, 1)
        return sum(math.comb(5, y) * (q ** y) * ((1 - q) ** (5 - y)) for y in range(3, 6))

    v3 = _ans_3()
    pb.add(
        3,
        bucket="edge_mode",
        mode_tags=["threshold_blocks", "ge"],
        params={
            "r": 1.5,
            "m_blocks": 5,
            "w": [1.0, 1.0, 1.0, 1.0, 1.0],
            "mode": "threshold_blocks",
            "k0": 1,
            "y0": 3,
            "op": "ge",
        },
        question=(
            r"Server timeouts occur independently across $5$ disjoint $1$-hour shifts at a constant rate of $r = 1.5$ timeouts per hour, "
            r"so the timeout count in shift $j$ is $X_j \stackrel{\text{i.i.d.}}{\sim} \mathrm{Pn}(1.5)$. "
            r"What is the probability that at least $3$ of the $5$ shifts experience at most $1$ timeout ($X_j \le 1$)?"
        ),
        answer_exact="sum_{y=3}^{5} C(5,y) q^y (1-q)^(5-y), q = 2.5 * e^(-1.5)",
        compute_fn=_ans_3,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X_1, \dots, X_5 \stackrel{\text{i.i.d.}}{\sim} \mathrm{Pn}(1.5)$, and let $Y = \sum_{j=1}^{5} \mathbb{I}(X_j \le 1)$ "
            r"count the shifts with at most $1$ timeout. We seek $\mathbb{P}(Y \ge 3)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Each shift satisfies $\mathbb{I}(X_j \le 1) \stackrel{\text{i.i.d.}}{\sim} \mathrm{Bern}(q)$ with $q = \mathbb{P}(X_j \le 1) = e^{-\lambda}(1 + \lambda)$, "
            r"so $Y \sim \mathrm{B}(5, q)$ and $\mathbb{P}(Y \ge 3) = \sum_{y=3}^{5} \binom{5}{y} q^y (1 - q)^{5 - y}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"With $\lambda = 1.5$, $q = e^{-1.5}(1 + 1.5) = 2.5 e^{-1.5} \approx 0.557825$, and $1 - q \approx 0.442175$. "
            r"Summing the Binomial probabilities for $y = 3, 4, 5$:"
            "\n"
            r"$$\mathbb{P}(Y \ge 3) = 10 q^3 (1-q)^2 + 5 q^4 (1-q) + q^5.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\sum_{y=3}^{5} \binom{5}{y} q^y (1 - q)^{5 - y}$ with $q = \frac{5}{2} e^{-3/2}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the expression gives {fmt_p(v3)}."
        ),
    )

    # 4. edge_mode: threshold_blocks, le
    def _ans_4() -> float:
        q = _pois_pmf(0.8, 0)
        return sum(math.comb(6, y) * (q ** y) * ((1 - q) ** (6 - y)) for y in range(3))

    v4 = _ans_4()
    pb.add(
        4,
        bucket="edge_mode",
        mode_tags=["threshold_blocks", "le"],
        params={
            "r": 0.8,
            "m_blocks": 6,
            "w": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            "mode": "threshold_blocks",
            "k0": 0,
            "y0": 2,
            "op": "le",
        },
        question=(
            r"Welding defects occur independently along $6$ disjoint $1$-meter pipe segments at a constant rate of $r = 0.8$ defects per meter, "
            r"so the defect count on segment $j$ is $X_j \stackrel{\text{i.i.d.}}{\sim} \mathrm{Pn}(0.8)$. "
            r"What is the probability that at most $2$ of the $6$ segments have zero defects ($X_j = 0$)?"
        ),
        answer_exact="sum_{y=0}^{2} C(6,y) (e^(-0.8))^y (1 - e^(-0.8))^(6-y)",
        compute_fn=_ans_4,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X_1, \dots, X_6 \stackrel{\text{i.i.d.}}{\sim} \mathrm{Pn}(0.8)$, and let $Y = \sum_{j=1}^{6} \mathbb{I}(X_j = 0)$ "
            r"count the defect-free segments. We seek $\mathbb{P}(Y \le 2)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Each segment is defect-free with probability $q = \mathbb{P}(X_j = 0) = e^{-0.8}$, so $Y \sim \mathrm{B}(6, q)$ "
            r"and $\mathbb{P}(Y \le 2) = \sum_{y=0}^{2} \binom{6}{y} q^y (1 - q)^{6 - y}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Here $q = e^{-0.8} \approx 0.449329$ and $1 - q \approx 0.550671$. Summing $y = 0, 1, 2$:"
            "\n"
            r"$$\mathbb{P}(Y \le 2) = (1 - q)^6 + 6 q (1 - q)^5 + 15 q^2 (1 - q)^4.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\sum_{y=0}^{2} \binom{6}{y} e^{-0.8 y} (1 - e^{-0.8})^{6 - y}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the expression gives {fmt_p(v4)}."
        ),
    )

    # 5. trap: cumulative_intervals (non-independent cumulative counts!)
    def _ans_5() -> float:
        return _pois_pmf(2.0, 2) * _pois_pmf(4.0, 3)

    v5 = _ans_5()
    pb.add(
        5,
        bucket="trap",
        trap_tag="cumulative_not_independent",
        mode_tags=["cumulative_intervals"],
        params={"r": 4.0, "m_blocks": 2, "w": [0.5, 1.0], "mode": "cumulative_intervals", "c": [2, 5]},
        question=(
            r"Calls arrive at a dispatch center according to a Poisson model at a constant rate of $r = 4.0$ calls per hour, "
            r"with independent counts over disjoint intervals. Let $S_1$ be the number of calls in the first $0.5$ hours, "
            r"and let $S_2$ be the cumulative number of calls in the first $1.5$ hours (so the second interval has width $1.0$ hour). "
            r"What is the probability that $S_1 = 2$ and $S_2 = 5$?"
        ),
        answer_exact="(64/3) * e^(-6)",
        compute_fn=_ans_5,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Note that $S_1$ and $S_2$ are NOT independent because they overlap. Let $X_1 = S_1 \sim \mathrm{Pn}(4.0 \times 0.5) = \mathrm{Pn}(2.0)$ "
            r"and $X_2 = S_2 - S_1 \sim \mathrm{Pn}(4.0 \times 1.0) = \mathrm{Pn}(4.0)$, which ARE independent. "
            r"The event $\{S_1 = 2, S_2 = 5\}$ equals $\{X_1 = 2, X_2 = 3\}$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By independence of disjoint intervals, $\mathbb{P}(S_1 = 2, S_2 = 5) = \mathbb{P}(X_1 = 2)\mathbb{P}(X_2 = 3)$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Evaluating each Poisson PMF:"
            "\n"
            r"$$\mathbb{P}(X_1 = 2) = e^{-2} \frac{2^2}{2!} = 2 e^{-2}, \qquad \mathbb{P}(X_2 = 3) = e^{-4} \frac{4^3}{3!} = \frac{32}{3} e^{-4}.$$"
            "\n"
            r"Multiplying gives $\frac{64}{3} e^{-6}$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{64}{3} e^{-6}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the expression gives {fmt_p(v5)}."
        ),
    )

    # 6. trap: threshold_blocks, eq (zero-event blocks)
    def _ans_6() -> float:
        q = _pois_pmf(1.2, 0)
        return math.comb(4, 2) * (q ** 2) * ((1 - q) ** 2)

    v6 = _ans_6()
    pb.add(
        6,
        bucket="trap",
        trap_tag="poisson_zero_block_binomial",
        mode_tags=["threshold_blocks", "eq"],
        params={
            "r": 1.2,
            "m_blocks": 4,
            "w": [1.0, 1.0, 1.0, 1.0],
            "mode": "threshold_blocks",
            "k0": 0,
            "y0": 2,
            "op": "eq",
        },
        question=(
            r"Minor power fluctuations occur independently across $4$ disjoint $1$-week periods at a constant rate of $r = 1.2$ fluctuations per week, "
            r"so each week's count is $X_j \stackrel{\text{i.i.d.}}{\sim} \mathrm{Pn}(1.2)$. "
            r"What is the probability that exactly $2$ of the $4$ weeks have zero fluctuations?"
        ),
        answer_exact="6 * e^(-2.4) * (1 - e^(-1.2))^2",
        compute_fn=_ans_6,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X_1, \dots, X_4 \stackrel{\text{i.i.d.}}{\sim} \mathrm{Pn}(1.2)$, and let $Y = \sum_{j=1}^{4} \mathbb{I}(X_j = 0)$ "
            r"be the number of zero-fluctuation weeks. We seek $\mathbb{P}(Y = 2)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Each week has zero fluctuations independently with probability $q = \mathbb{P}(X_j = 0) = e^{-1.2}$, "
            r"so $Y \sim \mathrm{B}(4, q)$ and $\mathbb{P}(Y = 2) = \binom{4}{2} q^2 (1 - q)^2$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"With $q = e^{-1.2} \approx 0.301194$ and $1 - q \approx 0.698806$:"
            "\n"
            r"$$\mathbb{P}(Y = 2) = 6 e^{-2.4} (1 - e^{-1.2})^2.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$6 e^{-2.4} (1 - e^{-1.2})^2$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the expression gives {fmt_p(v6)}."
        ),
    )

    # 7. twin of 001: block_joint
    def _ans_7() -> float:
        p1 = sum(_pois_pmf(3.0, k) for k in range(2, 5))
        p2 = sum(_pois_pmf(4.5, k) for k in range(3, 7))
        return p1 * p2

    v7 = _ans_7()
    pb.add(
        7,
        bucket="twin",
        twin_of="S04-G06-001",
        mode_tags=["block_joint"],
        params={"r": 3.0, "m_blocks": 2, "w": [1.0, 1.5], "mode": "block_joint", "a": [2, 3], "b": [4, 6]},
        question=(
            r"Meteor sightings during a shower occur independently across disjoint intervals at a constant rate of $r = 3.0$ meteors per hour. "
            r"Over two disjoint observation windows of lengths $1.0$ hour and $1.5$ hours, with counts $X_1 \sim \mathrm{Pn}(3.0)$ and $X_2 \sim \mathrm{Pn}(4.5)$, "
            r"what is the probability that $2 \le X_1 \le 4$ and $3 \le X_2 \le 6$?"
        ),
        answer_exact="P(2 <= Pn(3) <= 4) * P(3 <= Pn(4.5) <= 6)",
        compute_fn=_ans_7,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X_1 \sim \mathrm{Pn}(3.0)$ and $X_2 \sim \mathrm{Pn}(4.5)$ be independent. We seek $\mathbb{P}(2 \le X_1 \le 4, 3 \le X_2 \le 6)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By independence, $\mathbb{P}(2 \le X_1 \le 4, 3 \le X_2 \le 6) = \left(\sum_{k=2}^{4} e^{-3}\frac{3^k}{k!}\right)\left(\sum_{k=3}^{6} e^{-4.5}\frac{4.5^k}{k!}\right)$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Computing each factor: $\mathbb{P}(2 \le X_1 \le 4) \approx 0.616115$ and $\mathbb{P}(3 \le X_2 \le 6) \approx 0.659854$. "
            r"Multiplying gives the joint probability."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\left(\sum_{k=2}^{4} e^{-3}\frac{3^k}{k!}\right)\left(\sum_{k=3}^{6} e^{-4.5}\frac{4.5^k}{k!}\right)$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the expression gives {fmt_p(v7)}."
        ),
    )

    # 8. twin of 005: cumulative_intervals
    def _ans_8() -> float:
        return _pois_pmf(2.0, 2) * _pois_pmf(3.0, 4)

    v8 = _ans_8()
    pb.add(
        8,
        bucket="twin",
        twin_of="S04-G06-005",
        mode_tags=["cumulative_intervals"],
        params={"r": 2.5, "m_blocks": 2, "w": [0.8, 1.2], "mode": "cumulative_intervals", "c": [2, 6]},
        question=(
            r"Emergency ambulance dispatches occur independently across disjoint intervals at a constant rate of $r = 2.5$ dispatches per hour. "
            r"Let $S_1$ be the cumulative dispatches in the first $0.8$ hours, and $S_2$ be the cumulative dispatches in the first $2.0$ hours "
            r"(so the second interval has width $1.2$ hours). What is the probability that $S_1 = 2$ and $S_2 = 6$?"
        ),
        answer_exact="(27/4) * e^(-5)",
        compute_fn=_ans_8,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X_1 = S_1 \sim \mathrm{Pn}(2.5 \times 0.8) = \mathrm{Pn}(2.0)$ and $X_2 = S_2 - S_1 \sim \mathrm{Pn}(2.5 \times 1.2) = \mathrm{Pn}(3.0)$, "
            r"which are independent. Then $\{S_1 = 2, S_2 = 6\} = \{X_1 = 2, X_2 = 4\}$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By independence, $\mathbb{P}(X_1 = 2, X_2 = 4) = \mathbb{P}(X_1 = 2)\mathbb{P}(X_2 = 4)$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Substituting $\lambda_1 = 2$ and $\lambda_2 = 3$:"
            "\n"
            r"$$\mathbb{P}(X_1 = 2) = e^{-2} \frac{2^2}{2!} = 2 e^{-2}, \qquad \mathbb{P}(X_2 = 4) = e^{-3} \frac{3^4}{4!} = \frac{27}{8} e^{-3}.$$"
            "\n"
            r"Multiplying gives $2 \cdot \frac{27}{8} e^{-5} = \frac{27}{4} e^{-5}$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{27}{4} e^{-5}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the expression gives {fmt_p(v8)}."
        ),
    )

    return pb.build_list()


if __name__ == "__main__":
    rows = build()
    print(f"Built {len(rows)} valid records for S04-G06.")
