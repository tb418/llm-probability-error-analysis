"""S08-G08: Poisson Process Waiting Times & Conditional Arrival Order Statistics."""

from __future__ import annotations

from fractions import Fraction
import math
import sys
from pathlib import Path

ROOT = str(Path(__file__).resolve().parents[3])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from templates.author_lib import ProblemBuilder, fmt_p


def _gamma_cdf(n: int, lam: float, u: float | None) -> float:
    if u is None:
        return 1.0
    if u <= 0.0:
        return 0.0
    mu = lam * u
    return 1.0 - math.exp(-mu) * sum((mu ** j) / math.factorial(j) for j in range(n))


def _cond_order_cdf(n: int, k: int, t: float, u: float) -> float:
    p = u / t
    return sum(math.comb(n, j) * (p ** j) * ((1.0 - p) ** (n - j)) for j in range(k, n + 1))


def build() -> list[dict]:
    pb = ProblemBuilder("S08-G08")

    # 1. Baseline: unconditional_Sn, lam=1.5, n=3, [0, 2.0]
    def _ans_1() -> float:
        return _gamma_cdf(3, 1.5, 2.0) - _gamma_cdf(3, 1.5, 0.0)

    v1 = _ans_1()
    pb.add(
        1,
        bucket="baseline",
        mode_tags=["unconditional_Sn"],
        params={
            "lam": 1.5,
            "query_mode": "unconditional_Sn",
            "n": 3,
            "a": 0.0,
            "b": 2.0,
        },
        question=(
            r"Buses arrive at a terminal according to a homogeneous Poisson process with rate $\lambda = 1.5\text{ h}^{-1}$ "
            r"(i.e., i.i.d. $\mathrm{Exp}(1.5)$ interarrival times). Let $S_3$ be the waiting time until the $3$-rd "
            r"bus arrives. What is the exact probability $\mathbb{P}(0 \le S_3 \le 2)$?"
        ),
        answer_exact="1 - 8.5 e^{-3}",
        compute_fn=_ans_1,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $S_3 = X_1 + X_2 + X_3$ where $X_i \stackrel{\text{i.i.d.}}{\sim} \mathrm{Exp}(1.5)$. "
            r"Thus $S_3 \sim \Gamma(3, 1.5)$ (shape $3$, rate $1.5$). We seek $\mathbb{P}(S_3 \le 2)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By Poisson--Gamma duality, $\{S_n \le u\} \iff \{N(u) \ge n\}$, so "
            r"$\mathbb{P}(S_n \le u) = 1 - \sum_{j=0}^{n-1} e^{-\lambda u}\frac{(\lambda u)^j}{j!}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"With $n = 3$, $\lambda = 1.5$, and $u = 2$, $\lambda u = 3$:"
            "\n"
            r"$$\mathbb{P}(S_3 \le 2) = 1 - e^{-3}\left(1 + 3 + \frac{3^2}{2}\right) = 1 - \frac{17}{2}e^{-3}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$1 - \frac{17}{2}e^{-3}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v1)}."
        ),
    )

    # 2. Edge mode: conditional_order, lam=2.0, n=4, t=3.0, k=2, [0, 1.5]
    def _ans_2() -> float:
        p = Fraction(1, 2)
        val = sum(math.comb(4, j) * (p ** j) * ((1 - p) ** (4 - j)) for j in range(2, 5))
        assert val == Fraction(11, 16)
        return float(val)

    v2 = _ans_2()
    pb.add(
        2,
        bucket="edge_mode",
        mode_tags=["conditional_order"],
        params={
            "lam": 2.0,
            "query_mode": "conditional_order",
            "n": 4,
            "t": 3.0,
            "k": 2,
            "a": 0.0,
            "b": 1.5,
        },
        question=(
            r"Goals in a hockey game occur according to a homogeneous Poisson process with rate $\lambda = 2.0\text{ h}^{-1}$. "
            r"Given that $N(3) = 4$ goals are scored during the $t = 3.0$-hour match, what is the exact conditional "
            r"probability that the $2$-nd goal is scored at or before $1.5$ hours ($0 \le S_2 \le 1.5$)?"
        ),
        answer_exact="11/16",
        compute_fn=_ans_2,
        working=(
            "**1. Setup & Random Variables**\n"
            r"We condition on $N(3) = 4$ and seek $\mathbb{P}(S_2 \le 1.5 \mid N(3) = 4)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Given $N(t) = n$, the arrival times $(S_1, \dots, S_n)$ have the same distribution as the order "
            r"statistics of $n$ i.i.d. $\mathrm{U}(0, t)$ random variables, so $N(u) \mid \{N(t) = n\} \sim \mathrm{B}(n, u/t)$ "
            r"and $\mathbb{P}(S_k \le u \mid N(t) = n) = \sum_{j=k}^n \binom{n}{j}(u/t)^j (1 - u/t)^{n-j}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"With $n = 4$, $k = 2$, and $u/t = 1.5 / 3.0 = \frac{1}{2}$:"
            "\n"
            r"$$\mathbb{P}(S_2 \le 1.5 \mid N(3) = 4) = \sum_{j=2}^4 \binom{4}{j}\left(\frac{1}{2}\right)^4 = \frac{6 + 4 + 1}{16} = \frac{11}{16}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{11}{16}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v2)}."
        ),
    )

    # 3. Trap: conditional_order_rate_independence (last arrival S_5 in [1.2, 2.0] given N(2)=5)
    def _ans_3() -> float:
        p = Fraction(3, 5)
        val = Fraction(1) - p ** 5
        assert val == Fraction(2882, 3125)
        return float(val)

    v3 = _ans_3()
    pb.add(
        3,
        bucket="trap",
        trap_tag="conditional_order_rate_independence",
        mode_tags=["conditional_order"],
        params={
            "lam": 3.0,
            "query_mode": "conditional_order",
            "n": 5,
            "t": 2.0,
            "k": 5,
            "a": 1.2,
            "b": 2.0,
        },
        question=(
            r"Data packets arrive at a switch as a Poisson process with rate $\lambda = 3.0\text{ s}^{-1}$. "
            r"Given that exactly $N(2) = 5$ packets arrive in the interval $(0, 2.0]$, what is the exact "
            r"conditional probability that the $5$-th (last) packet arrives in $[1.2, 2.0]$?"
        ),
        answer_exact="2882/3125",
        compute_fn=_ans_3,
        working=(
            "**1. Setup & Random Variables**\n"
            r"We condition on $N(2) = 5$ and seek $\mathbb{P}(1.2 \le S_5 \le 2.0 \mid N(2) = 5)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Conditional on $N(2) = 5$, the arrival times $S_1, \dots, S_5$ are distributed as the order statistics "
            r"of $5$ i.i.d. $\mathrm{U}(0, 2)$ random variables (independent of $\lambda = 3.0$). "
            r"In particular, $S_5 \le 2.0$ with probability $1$, and $S_5 < 1.2$ if and only if all $5$ uniform points fall in $(0, 1.2)$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"With $1.2 / 2.0 = \frac{3}{5}$:"
            "\n"
            r"$$\mathbb{P}(1.2 \le S_5 \le 2.0 \mid N(2) = 5) = 1 - \left(\frac{3}{5}\right)^5 = 1 - \frac{243}{3125} = \frac{2882}{3125}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{2882}{3125}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v3)}."
        ),
    )

    # 4. Trap: gamma_poisson_duality_two_sided (unconditional_Sn, lam=2, n=2, [0.5, 1.5])
    def _ans_4() -> float:
        return _gamma_cdf(2, 2.0, 1.5) - _gamma_cdf(2, 2.0, 0.5)

    v4 = _ans_4()
    pb.add(
        4,
        bucket="trap",
        trap_tag="gamma_poisson_duality_two_sided",
        mode_tags=["unconditional_Sn"],
        params={
            "lam": 2.0,
            "query_mode": "unconditional_Sn",
            "n": 2,
            "a": 0.5,
            "b": 1.5,
        },
        question=(
            r"Server requests arrive according to a homogeneous Poisson process with rate $\lambda = 2.0\text{ s}^{-1}$. "
            r"Let $S_2$ be the arrival time of the $2$-nd request. What is the exact probability $\mathbb{P}(0.5 \le S_2 \le 1.5)$?"
        ),
        answer_exact="2 e^{-1} - 4 e^{-3}",
        compute_fn=_ans_4,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Here $S_2 \sim \Gamma(2, 2)$ (shape $2$, rate $2$). We seek $\mathbb{P}(0.5 \le S_2 \le 1.5) = F_{S_2}(1.5) - F_{S_2}(0.5)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By Poisson--Gamma duality, $1 - F_{S_2}(u) = \mathbb{P}(S_2 > u) = \mathbb{P}(N(u) \le 1) = (1 + \lambda u)e^{-\lambda u}$. "
            r"Thus $\mathbb{P}(a \le S_2 \le b) = \mathbb{P}(S_2 > a) - \mathbb{P}(S_2 > b)$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"At $a = 0.5$, $\lambda a = 1$; at $b = 1.5$, $\lambda b = 3$. Therefore:"
            "\n"
            r"$$\mathbb{P}(0.5 \le S_2 \le 1.5) = (1 + 1)e^{-1} - (1 + 3)e^{-3} = 2e^{-1} - 4e^{-3}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$2e^{-1} - 4e^{-3}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v4)}."
        ),
    )

    # 5. Twin of 001: unconditional_Sn, lam=0.5, n=4, [0, 6.0]
    def _ans_5() -> float:
        return _gamma_cdf(4, 0.5, 6.0) - _gamma_cdf(4, 0.5, 0.0)

    v5 = _ans_5()
    pb.add(
        5,
        bucket="twin",
        twin_of="S08-G08-001",
        mode_tags=["unconditional_Sn"],
        params={
            "lam": 0.5,
            "query_mode": "unconditional_Sn",
            "n": 4,
            "a": 0.0,
            "b": 6.0,
        },
        question=(
            r"Spare-part orders arrive at a warehouse according to a homogeneous Poisson process with rate "
            r"$\lambda = 0.5\text{ day}^{-1}$ (i.e., i.i.d. $\mathrm{Exp}(0.5)$ interarrival times). "
            r"Let $S_4$ be the waiting time until the $4$-th order arrives. What is the exact probability "
            r"$\mathbb{P}(0 \le S_4 \le 6)$?"
        ),
        answer_exact="1 - 13 e^{-3}",
        compute_fn=_ans_5,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Here $S_4 \sim \Gamma(4, 0.5)$ (shape $4$, rate $0.5$). We seek $\mathbb{P}(S_4 \le 6)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By Poisson--Gamma duality, $\mathbb{P}(S_4 \le u) = 1 - \sum_{j=0}^{3} e^{-\lambda u}\frac{(\lambda u)^j}{j!}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"With $\lambda = 0.5$ and $u = 6$, $\lambda u = 3$:"
            "\n"
            r"$$\mathbb{P}(S_4 \le 6) = 1 - e^{-3}\left(1 + 3 + \frac{9}{2} + \frac{27}{6}\right) = 1 - 13e^{-3}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$1 - 13e^{-3}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v5)}."
        ),
    )

    return pb.build_list()


if __name__ == "__main__":
    rows = build()
    print(f"Built {len(rows)} valid records for S08-G08.")
