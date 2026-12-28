"""S04-G07: Poisson Approximation to Rare-Event Binomial & Hypergeometric Counts."""

from __future__ import annotations

import math
import sys
from pathlib import Path
from scipy.stats import binom, hypergeom

ROOT = str(Path(__file__).resolve().parents[3])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from templates.author_lib import ProblemBuilder, fmt_p


def _pois_pmf(lam: float, k: int) -> float:
    return math.exp(-lam) * (lam ** k) / math.factorial(k)


def build() -> list[dict]:
    pb = ProblemBuilder("S04-G07")

    # 1. baseline: binom, ge
    def _ans_1() -> float:
        lam = 500 * 0.004
        return 1.0 - sum(_pois_pmf(lam, k) for k in range(3))

    def _true_1() -> float:
        return float(1.0 - binom.cdf(2, 500, 0.004))

    v1, t1 = _ans_1(), _true_1()
    pb.add(
        1,
        bucket="baseline",
        mode_tags=["binom", "ge"],
        params={"sample_mode": "binom", "n": 500, "p": 0.004, "op": "ge", "a": 3},
        approx_tol=0.01,
        true_compute_fn=_true_1,
        question=(
            r"A blood bank screens $500$ mutually independent donors, each having a rare antibody with probability $0.004$. "
            r"Using the Poisson approximation, approximate the probability that at least $3$ donors have the rare antibody."
        ),
        answer_exact="1 - 5 * e^(-2)",
        compute_fn=_ans_1,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X \sim \mathrm{B}(500, 0.004)$ be the number of donors with the rare antibody. We seek $\mathbb{P}(X \ge 3)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By the Poisson approximation to the Binomial distribution with large $n$ and small $p$, $X \stackrel{d}{\approx} \mathrm{Pn}(\lambda)$ "
            r"where $\lambda = np$, so $\mathbb{P}(X \ge a) \approx 1 - \sum_{k=0}^{a-1} e^{-\lambda}\frac{\lambda^k}{k!}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Here $\lambda = 500 \times 0.004 = 2$. Approximating $\mathbb{P}(X \ge 3)$:"
            "\n"
            r"$$\mathbb{P}(X \ge 3) \approx 1 - e^{-2}\left(1 + 2 + \frac{2^2}{2!}\right) = 1 - 5 e^{-2}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$1 - 5 e^{-2}$ (Poisson approximation)."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the Poisson approximation gives {fmt_p(v1)} (exact Binomial value: ${t1:.6f}$)."
        ),
    )

    # 2. edge_mode: hypergeom, interval
    def _ans_2() -> float:
        lam = 200 * (150 / 10000)
        return sum(_pois_pmf(lam, k) for k in range(2, 5))

    def _true_2() -> float:
        return float(hypergeom.cdf(4, 10000, 150, 200) - hypergeom.cdf(1, 10000, 150, 200))

    v2, t2 = _ans_2(), _true_2()
    pb.add(
        2,
        bucket="edge_mode",
        mode_tags=["hypergeom", "interval"],
        params={"sample_mode": "hypergeom", "n": 200, "pop_n": 10000, "target_m": 150, "op": "interval", "a": 2, "b": 4},
        approx_tol=0.01,
        true_compute_fn=_true_2,
        question=(
            r"A warehouse holds $10000$ sealed boxes, of which $150$ contain a promotional voucher. "
            r"An auditor selects $200$ boxes uniformly at random without replacement. "
            r"Using the Poisson approximation, approximate the probability that between $2$ and $4$ selected boxes inclusive contain a voucher."
        ),
        answer_exact="e^(-3) * (9/2 + 27/6 + 81/24)",
        compute_fn=_ans_2,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X \sim \mathrm{Hyp}(10000, 150, 200)$ be the number of voucher boxes in the sample. We seek $\mathbb{P}(2 \le X \le 4)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Since $n = 200 \ll N = 10000$ and $p = M/N = 150/10000 = 0.015 \ll 1$, the Hypergeometric distribution is approximated by "
            r"$\mathrm{Pn}(\lambda)$ with $\lambda = n \cdot \frac{M}{N}$, giving $\mathbb{P}(2 \le X \le 4) \approx \sum_{k=2}^{4} e^{-\lambda}\frac{\lambda^k}{k!}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Here $\lambda = 200 \times 0.015 = 3$. Summing $k = 2, 3, 4$:"
            "\n"
            r"$$\mathbb{P}(2 \le X \le 4) \approx e^{-3}\left(\frac{3^2}{2!} + \frac{3^3}{3!} + \frac{3^4}{4!}\right) = e^{-3}\left(4.5 + 4.5 + 3.375\right) = 12.375 e^{-3}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$12.375 e^{-3} = \frac{99}{8} e^{-3}$ (Poisson approximation)."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the Poisson approximation gives {fmt_p(v2)} (exact Hypergeometric value: ${t2:.6f}$)."
        ),
    )

    # 3. trap: binom, le
    def _ans_3() -> float:
        lam = 1000 * 0.0025
        return sum(_pois_pmf(lam, k) for k in range(2))

    def _true_3() -> float:
        return float(binom.cdf(1, 1000, 0.0025))

    v3, t3 = _ans_3(), _true_3()
    pb.add(
        3,
        bucket="trap",
        trap_tag="poisson_approx_complement_rare",
        mode_tags=["binom", "le"],
        params={"sample_mode": "binom", "n": 1000, "p": 0.0025, "op": "le", "b": 1},
        approx_tol=0.01,
        true_compute_fn=_true_3,
        question=(
            r"A semiconductor fab produces $1000$ mutually independent microchips, each defective with probability $0.0025$. "
            r"Using the Poisson approximation, approximate the probability that at most $1$ microchip is defective."
        ),
        answer_exact="3.5 * e^(-2.5)",
        compute_fn=_ans_3,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X \sim \mathrm{B}(1000, 0.0025)$ be the number of defective microchips. We seek $\mathbb{P}(X \le 1)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Approximating $X \stackrel{d}{\approx} \mathrm{Pn}(\lambda)$ with $\lambda = np$, "
            r"$\mathbb{P}(X \le 1) \approx e^{-\lambda}(1 + \lambda)$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"With $\lambda = 1000 \times 0.0025 = 2.5$:"
            "\n"
            r"$$\mathbb{P}(X \le 1) \approx e^{-2.5}(1 + 2.5) = 3.5 e^{-2.5}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$3.5 e^{-2.5} = \frac{7}{2} e^{-5/2}$ (Poisson approximation)."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the Poisson approximation gives {fmt_p(v3)} (exact Binomial value: ${t3:.6f}$)."
        ),
    )

    # 4. trap: hypergeom, eq
    def _ans_4() -> float:
        lam = 150 * (50 / 5000)
        return _pois_pmf(lam, 2)

    def _true_4() -> float:
        return float(hypergeom.pmf(2, 5000, 50, 150))

    v4, t4 = _ans_4(), _true_4()
    pb.add(
        4,
        bucket="trap",
        trap_tag="hypergeom_to_poisson_rate",
        mode_tags=["hypergeom", "eq"],
        params={"sample_mode": "hypergeom", "n": 150, "pop_n": 5000, "target_m": 50, "op": "eq", "a": 2},
        approx_tol=0.01,
        true_compute_fn=_true_4,
        question=(
            r"A city raffle prints $5000$ tickets, of which $50$ are prize-winning tickets. "
            r"A club buys $150$ tickets uniformly at random without replacement. "
            r"Using the Poisson approximation, approximate the probability that the club wins exactly $2$ prizes."
        ),
        answer_exact="1.125 * e^(-1.5)",
        compute_fn=_ans_4,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X \sim \mathrm{Hyp}(5000, 50, 150)$ be the number of winning tickets among the $150$ purchased. We seek $\mathbb{P}(X = 2)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Since $n = 150 \ll N = 5000$ and $p = M/N = 50/5000 = 0.01 \ll 1$, we approximate $X \stackrel{d}{\approx} \mathrm{Pn}(\lambda)$ "
            r"with $\lambda = n \cdot \frac{M}{N}$, giving $\mathbb{P}(X = 2) \approx e^{-\lambda}\frac{\lambda^2}{2!}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Here $\lambda = 150 \times \frac{50}{5000} = 1.5$, so:"
            "\n"
            r"$$\mathbb{P}(X = 2) \approx e^{-1.5} \frac{1.5^2}{2} = 1.125 e^{-1.5}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{9}{8} e^{-3/2}$ (Poisson approximation)."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the Poisson approximation gives {fmt_p(v4)} (exact Hypergeometric value: ${t4:.6f}$)."
        ),
    )

    # 5. twin of 001: binom, ge
    def _ans_5() -> float:
        lam = 800 * 0.005
        return 1.0 - sum(_pois_pmf(lam, k) for k in range(5))

    def _true_5() -> float:
        return float(1.0 - binom.cdf(4, 800, 0.005))

    v5, t5 = _ans_5(), _true_5()
    pb.add(
        5,
        bucket="twin",
        twin_of="S04-G07-001",
        mode_tags=["binom", "ge"],
        params={"sample_mode": "binom", "n": 800, "p": 0.005, "op": "ge", "a": 5},
        approx_tol=0.01,
        true_compute_fn=_true_5,
        question=(
            r"A logistics hub inspects $800$ mutually independent shipping containers, each having a customs hold with probability $0.005$. "
            r"Using the Poisson approximation, approximate the probability that at least $5$ containers are placed on hold."
        ),
        answer_exact="1 - (103/3) * e^(-4)",
        compute_fn=_ans_5,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X \sim \mathrm{B}(800, 0.005)$ be the number of containers placed on hold. We seek $\mathbb{P}(X \ge 5)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Approximating $X \stackrel{d}{\approx} \mathrm{Pn}(\lambda)$ with $\lambda = np$, "
            r"$\mathbb{P}(X \ge 5) \approx 1 - \sum_{k=0}^{4} e^{-\lambda}\frac{\lambda^k}{k!}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"With $\lambda = 800 \times 0.005 = 4$:"
            "\n"
            r"$$\mathbb{P}(X \ge 5) \approx 1 - e^{-4}\left(1 + 4 + \frac{16}{2} + \frac{64}{6} + \frac{256}{24}\right) = 1 - \frac{103}{3} e^{-4}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$1 - \frac{103}{3} e^{-4}$ (Poisson approximation)."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the Poisson approximation gives {fmt_p(v5)} (exact Binomial value: ${t5:.6f}$)."
        ),
    )

    return pb.build_list()


if __name__ == "__main__":
    rows = build()
    print(f"Built {len(rows)} valid records for S04-G07.")
