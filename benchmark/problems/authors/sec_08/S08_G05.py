"""S08-G05: Homogeneous Poisson Process Interval Counts, Conditional Increments & Parity."""

from __future__ import annotations

import math
import sys
from pathlib import Path

ROOT = str(Path(__file__).resolve().parents[3])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from templates.author_lib import ProblemBuilder, fmt_p


def _pois_pmf(mu: float, k: int) -> float:
    return math.exp(-mu) * (mu ** k) / math.factorial(k)


def _pois_range(mu: float, a: int, b: int | None) -> float:
    if b is None:
        return 1.0 - sum(_pois_pmf(mu, k) for k in range(a))
    return sum(_pois_pmf(mu, k) for k in range(a, b + 1))


def build() -> list[dict]:
    pb = ProblemBuilder("S08-G05")

    # 1. Baseline: interval_bounds, unconditional, Delta_1 >= 2
    def _ans_1() -> float:
        mu = 0.4 * 5.0  # 2.0
        val = 1.0 - math.exp(-mu) * (1.0 + mu)
        assert abs(val - _pois_range(mu, 2, None)) < 1e-12
        return val

    v1 = _ans_1()
    pb.add(
        1,
        bucket="baseline",
        mode_tags=["interval_bounds"],
        params={
            "r": 0.4,
            "v": 1.0,
            "q": 1,
            "t_vec": [0.0, 5.0],
            "k_hist": 0,
            "query_mode": "interval_bounds",
            "a_vec": [2],
            "b_vec": [None],
        },
        question=(
            r"Support tickets arrive at a help desk according to a homogeneous Poisson process $\{N(t) : t \ge 0\}$ "
            r"with rate $\lambda = 0.4\text{ min}^{-1}$. What is the exact probability that at least $2$ tickets "
            r"arrive during the first $5$ minutes?"
        ),
        answer_exact="1 - 3 e^{-2}",
        compute_fn=_ans_1,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $N(t)$ be the number of arrivals in $(0, t]$, so $\Delta_1 = N(5) - N(0) \sim \mathrm{Pn}(\lambda t)$ "
            r"with $\lambda = 0.4$, $t = 5$, and mean $\mu = \lambda t = 2$. We seek $\mathbb{P}(N(5) \ge 2)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Using the Poisson PMF $\mathbb{P}(N(t) = k) = e^{-\mu}\frac{\mu^k}{k!}$ and the complement rule, "
            r"$\mathbb{P}(N(5) \ge 2) = 1 - \mathbb{P}(N(5) = 0) - \mathbb{P}(N(5) = 1)$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"With $\mu = 2$:"
            "\n"
            r"$$\mathbb{P}(N(5) \ge 2) = 1 - e^{-2}\left(1 + 2\right) = 1 - 3e^{-2}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$1 - 3e^{-2}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v1)}."
        ),
    )

    # 2. Edge mode: parity (even count in (2, 4])
    def _ans_2() -> float:
        mu = 0.75 * 2.0  # 1.5
        val = 0.5 * (1.0 + math.exp(-2.0 * mu))
        return val

    v2 = _ans_2()
    pb.add(
        2,
        bucket="edge_mode",
        mode_tags=["parity"],
        params={
            "r": 0.75,
            "v": 1.0,
            "q": 1,
            "t_vec": [2.0, 4.0],
            "k_hist": 0,
            "query_mode": "parity",
            "c": 0,
        },
        question=(
            r"Cosmic-ray muons strike a detector according to a homogeneous Poisson process with rate "
            r"$\lambda = 0.75\text{ s}^{-1}$. What is the exact probability that an even number of muons "
            r"($0, 2, 4, \dots$) strike the detector during the time interval $(2, 4]$ seconds?"
        ),
        answer_exact="(1 + e^{-3})/2",
        compute_fn=_ans_2,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $\Delta_1 = N(4) - N(2)$ be the number of arrivals in $(2, 4]$. By stationary increments, "
            r"$\Delta_1 \sim \mathrm{Pn}(\lambda(4 - 2)) = \mathrm{Pn}(1.5)$. We seek $\mathbb{P}(\Delta_1 \text{ is even})$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Summing even terms of the Poisson PMF via $\cosh(\mu) = \frac{e^\mu + e^{-\mu}}{2}$:"
            "\n"
            r"$$\mathbb{P}(\Delta_1 \text{ is even}) = e^{-\mu}\sum_{k=0}^\infty \frac{\mu^{2k}}{(2k)!} = \frac{1 + e^{-2\mu}}{2}.$$"
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Substituting $\mu = 0.75 \times 2 = 1.5$, so $2\mu = 3$:"
            "\n"
            r"$$\mathbb{P}(\Delta_1 \text{ is even}) = \frac{1 + e^{-3}}{2}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{1 + e^{-3}}{2}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v2)}."
        ),
    )

    # 3. Trap: poisson_past_history_irrelevant (k_hist=2 checkpoints)
    def _ans_3() -> float:
        mu = 1.5 * 2.0  # 3.0
        val = _pois_range(mu, 0, 2)
        assert abs(val - math.exp(-3.0) * (1.0 + 3.0 + 4.5)) < 1e-12
        return val

    v3 = _ans_3()
    pb.add(
        3,
        bucket="trap",
        trap_tag="poisson_past_history_irrelevant",
        mode_tags=["interval_bounds"],
        params={
            "r": 1.5,
            "v": 1.0,
            "q": 1,
            "t_vec": [3.0, 5.0],
            "k_hist": 2,
            "s_vec": [1.0, 3.0],
            "m_vec": [2, 5],
            "query_mode": "interval_bounds",
            "a_vec": [0],
            "b_vec": [2],
        },
        question=(
            r"Customers enter a pharmacy according to a homogeneous Poisson process $\{N(t) : t \ge 0\}$ with "
            r"rate $\lambda = 1.5\text{ h}^{-1}$. Given that $N(1) = 2$ customers had arrived by hour $1$ and "
            r"$N(3) = 5$ customers had arrived by hour $3$, what is the exact conditional probability that "
            r"at most $2$ customers arrive in the next two hours $(3, 5]$, i.e., $N(5) - N(3) \le 2$?"
        ),
        answer_exact="17/2 e^{-3}",
        compute_fn=_ans_3,
        working=(
            "**1. Setup & Random Variables**\n"
            r"We condition on $C = \{N(1) = 2, N(3) = 5\}$ and seek $\mathbb{P}(N(5) - N(3) \le 2 \mid C)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By the independent and stationary increments property of the Poisson process, $\Delta_1 = N(5) - N(3)$ "
            r"is independent of the past history $C$ and follows $\mathrm{Pn}(\lambda(5 - 3))$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"With $\mu = 1.5 \times 2 = 3$:"
            "\n"
            r"$$\mathbb{P}(\Delta_1 \le 2 \mid C) = \mathbb{P}(\Delta_1 \le 2) = e^{-3}\left(1 + 3 + \frac{3^2}{2}\right) = \frac{17}{2}e^{-3}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{17}{2}e^{-3}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v3)}."
        ),
    )

    # 4. Trap: rate_speed_scaling_confusion (r=0.25/m, v=4.0 m/min -> lambda=1.0/min)
    def _ans_4() -> float:
        lam = 0.25 * 4.0  # 1.0
        mu = lam * 2.0  # 2.0
        val = 0.5 * (1.0 - math.exp(-2.0 * mu))
        return val

    v4 = _ans_4()
    pb.add(
        4,
        bucket="trap",
        trap_tag="rate_speed_scaling_confusion",
        mode_tags=["parity"],
        params={
            "r": 0.25,
            "v": 4.0,
            "q": 1,
            "t_vec": [0.0, 2.0],
            "k_hist": 0,
            "query_mode": "parity",
            "c": 1,
        },
        question=(
            r"Microscopic flaws occur along a fiber-optic cable as a spatial Poisson process with rate "
            r"$r = 0.25\text{ m}^{-1}$. An inspection scanner moves along the cable at constant speed "
            r"$v = 4\text{ m/min}$. What is the exact probability that the scanner detects an odd number of "
            r"flaws ($1, 3, 5, \dots$) during a $2$-minute scan?"
        ),
        answer_exact="(1 - e^{-4})/2",
        compute_fn=_ans_4,
        working=(
            "**1. Setup & Random Variables**\n"
            r"In $t = 2$ minutes at speed $v = 4\text{ m/min}$, the scanner inspects $L = v t = 8\text{ m}$ of cable "
            r"(equivalently, the temporal arrival rate is $\lambda = r v = 0.25 \times 4 = 1\text{ min}^{-1}$). "
            r"Thus $\Delta_1 \sim \mathrm{Pn}(\mu)$ with $\mu = \lambda t = 2$. We seek $\mathbb{P}(\Delta_1 \text{ is odd})$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Using the odd-parity Poisson identity $\mathbb{P}(\Delta_1 \text{ is odd}) = \frac{1 - e^{-2\mu}}{2}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"With $\mu = 2$, $2\mu = 4$, so:"
            "\n"
            r"$$\mathbb{P}(\Delta_1 \text{ is odd}) = \frac{1 - e^{-4}}{2}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{1 - e^{-4}}{2}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v4)}."
        ),
    )

    # 5. Twin of 001: interval_bounds, unconditional, Delta_1 <= 3
    def _ans_5() -> float:
        mu = 0.6 * 4.0  # 2.4
        val = _pois_range(mu, 0, 3)
        return val

    v5 = _ans_5()
    pb.add(
        5,
        bucket="twin",
        twin_of="S08-G05-001",
        mode_tags=["interval_bounds"],
        params={
            "r": 0.6,
            "v": 1.0,
            "q": 1,
            "t_vec": [0.0, 4.0],
            "k_hist": 0,
            "query_mode": "interval_bounds",
            "a_vec": [0],
            "b_vec": [3],
        },
        question=(
            r"Alerts arrive at a network operations center according to a homogeneous Poisson process "
            r"$\{N(t) : t \ge 0\}$ with rate $\lambda = 0.6\text{ h}^{-1}$. What is the exact probability that "
            r"at most $3$ alerts arrive during the first $4$ hours?"
        ),
        answer_exact="(1 + 2.4 + 2.4^2/2 + 2.4^3/6) e^{-2.4}",
        compute_fn=_ans_5,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $\Delta_1 = N(4) \sim \mathrm{Pn}(\lambda t)$ with $\lambda = 0.6$, $t = 4$, and $\mu = 2.4$. "
            r"We seek $\mathbb{P}(N(4) \le 3)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Sum the Poisson PMF for $k \in \{0, 1, 2, 3\}$: $\mathbb{P}(N(4) \le 3) = \sum_{k=0}^3 e^{-\mu}\frac{\mu^k}{k!}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"With $\mu = 2.4 = \frac{12}{5}$:"
            "\n"
            r"$$\mathbb{P}(N(4) \le 3) = e^{-2.4}\left(1 + 2.4 + \frac{2.4^2}{2} + \frac{2.4^3}{6}\right) = e^{-2.4}(1 + 2.4 + 2.88 + 2.304) = 8.584\,e^{-2.4}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{1073}{125}e^{-12/5}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v5)}."
        ),
    )

    return pb.build_list()


if __name__ == "__main__":
    rows = build()
    print(f"Built {len(rows)} valid records for S08-G05.")
