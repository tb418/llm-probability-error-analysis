"""S08-G07: Poisson Process Independent Thinning & Superposition."""

from __future__ import annotations

from fractions import Fraction
import math
import sys
from pathlib import Path

ROOT = str(Path(__file__).resolve().parents[3])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from templates.author_lib import ProblemBuilder, fmt_p


def _pois_pmf(mu: float, k: int) -> float:
    return math.exp(-mu) * (mu ** k) / math.factorial(k)


def build() -> list[dict]:
    pb = ProblemBuilder("S08-G07")

    # 1. Baseline: marginal_range, L=1, K=2
    def _ans_1() -> float:
        mu = 3.0 * 0.4 * 2.0  # 2.4
        return 1.0 - (_pois_pmf(mu, 0) + _pois_pmf(mu, 1))

    v1 = _ans_1()
    pb.add(
        1,
        bucket="baseline",
        mode_tags=["marginal_range"],
        params={
            "num_streams": 1,
            "lam_vec": [3.0],
            "num_types": 2,
            "p_vec": [0.4, 0.6],
            "t": 2.0,
            "query_mode": "marginal_range",
            "a_1": 2,
            "b_1": None,
        },
        question=(
            r"Customers arrive at a bank according to a homogeneous Poisson process with rate $\lambda = 3.0\text{ h}^{-1}$. "
            r"Independently, each customer is a deposit-only customer (type $1$) with probability $0.4$ and a "
            r"withdrawal/other customer (type $2$) with probability $0.6$. What is the exact probability that "
            r"at least $2$ deposit-only customers arrive in $t = 2.0$ hours?"
        ),
        answer_exact="1 - 3.4 e^{-2.4}",
        compute_fn=_ans_1,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $M_1(t)$ be the number of type-$1$ arrivals in $[0, t]$ with $t = 2.0$, $\Lambda = 3.0$, and $p_1 = 0.4$. "
            r"We seek $\mathbb{P}(M_1(2) \ge 2)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By independent Poisson thinning, $M_1(t) \sim \mathrm{Pn}(\Lambda p_1 t)$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Here $\mu_1 = 3.0 \times 0.4 \times 2.0 = 2.4$, so:"
            "\n"
            r"$$\mathbb{P}(M_1(2) \ge 2) = 1 - e^{-2.4}(1 + 2.4) = 1 - 3.4\,e^{-2.4}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$1 - \frac{17}{5}e^{-12/5}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v1)}."
        ),
    )

    # 2. Edge mode: joint_exact with L=2 streams, K=2 types
    def _ans_2() -> float:
        lam_tot = 1.5 + 2.5  # 4.0
        mu1 = lam_tot * 0.3 * 1.0  # 1.2
        mu2 = lam_tot * 0.7 * 1.0  # 2.8
        return _pois_pmf(mu1, 1) * _pois_pmf(mu2, 3)

    v2 = _ans_2()
    pb.add(
        2,
        bucket="edge_mode",
        mode_tags=["joint_exact"],
        params={
            "num_streams": 2,
            "lam_vec": [1.5, 2.5],
            "num_types": 2,
            "p_vec": [0.3, 0.7],
            "t": 1.0,
            "query_mode": "joint_exact",
            "k_vec": [1, 3],
        },
        question=(
            r"Two independent Poisson streams of emergency requests arrive at a dispatch center with rates "
            r"$\lambda_1 = 1.5\text{ h}^{-1}$ and $\lambda_2 = 2.5\text{ h}^{-1}$. Each incoming request, "
            r"independently of all others, is classified as Priority (type $1$) with probability $0.3$ and "
            r"Standard (type $2$) with probability $0.7$. Over a $t = 1.0$ hour window, what is the exact "
            r"probability that exactly $1$ Priority request and $3$ Standard requests arrive?"
        ),
        answer_exact="1.2 * (2.8^3 / 6) e^{-4}",
        compute_fn=_ans_2,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $M_1(1)$ and $M_2(1)$ be the numbers of Priority and Standard requests in $[0, 1]$. "
            r"We seek $\mathbb{P}(M_1(1) = 1, M_2(1) = 3)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By Poisson superposition, the merged stream has rate $\Lambda = \lambda_1 + \lambda_2 = 4.0$. "
            r"By independent thinning, $M_1(1) \sim \mathrm{Pn}(\Lambda p_1 t)$ and $M_2(1) \sim \mathrm{Pn}(\Lambda p_2 t)$ "
            r"are independent."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"With $\mu_1 = 4.0(0.3)(1) = 1.2$ and $\mu_2 = 4.0(0.7)(1) = 2.8$:"
            "\n"
            r"$$\mathbb{P}(M_1(1) = 1, M_2(1) = 3) = \left(e^{-1.2}\frac{1.2^1}{1!}\right)\left(e^{-2.8}\frac{2.8^3}{3!}\right) = \frac{1.2 \cdot 2.8^3}{6}e^{-4} = \frac{16464}{3750}e^{-4} = \frac{2744}{625}e^{-4}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{2744}{625}e^{-4}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v2)}."
        ),
    )

    # 3. Edge mode: cond_total, L=2, K=2
    def _ans_3() -> float:
        p1 = Fraction(2, 5)
        val = math.comb(5, 2) * (p1 ** 2) * ((1 - p1) ** 3)
        assert val == Fraction(216, 625)
        return float(val)

    v3 = _ans_3()
    pb.add(
        3,
        bucket="edge_mode",
        mode_tags=["cond_total"],
        params={
            "num_streams": 2,
            "lam_vec": [2.0, 1.0],
            "num_types": 2,
            "p_vec": [0.4, 0.6],
            "t": 2.0,
            "query_mode": "cond_total",
            "n": 5,
            "k_1": 2,
        },
        question=(
            r"Packets arrive at a router from two independent Poisson sources at rates $\lambda_1 = 2.0\text{ s}^{-1}$ "
            r"and $\lambda_2 = 1.0\text{ s}^{-1}$. Independently, each packet is routed to Server A (type $1$) with "
            r"probability $0.4$ and Server B (type $2$) with probability $0.6$. Given that a total of $N(2) = 5$ "
            r"packets arrive in $t = 2.0$ seconds, what is the exact conditional probability that $M_1(2) = 2$ of "
            r"them are routed to Server A?"
        ),
        answer_exact="216/625",
        compute_fn=_ans_3,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $N(2) = M_1(2) + M_2(2)$ be the total arrivals in $[0, 2]$. We seek $\mathbb{P}(M_1(2) = 2 \mid N(2) = 5)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Since $M_1(t) \sim \mathrm{Pn}(\Lambda p_1 t)$ and $M_2(t) \sim \mathrm{Pn}(\Lambda(1-p_1) t)$ are independent, "
            r"$M_1(t) \mid \{N(t) = n\} \sim \mathrm{B}(n, p_1)$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Substituting $n = 5$, $k_1 = 2$, and $p_1 = 0.4$:"
            "\n"
            r"$$\mathbb{P}(M_1(2) = 2 \mid N(2) = 5) = \binom{5}{2} (0.4)^2 (0.6)^3 = 10 \cdot \frac{4}{25} \cdot \frac{27}{125} = \frac{216}{625}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{216}{625}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v3)}."
        ),
    )

    # 4. Edge mode: L=3 streams, K=3 types, joint_exact
    def _ans_4() -> float:
        lam_tot = 1.0 + 1.5 + 0.5  # 3.0
        t = 2.0
        mus = [lam_tot * p * t for p in (0.2, 0.5, 0.3)]  # [1.2, 3.0, 1.8]
        ks = [1, 3, 2]
        return math.prod(_pois_pmf(mu, k) for mu, k in zip(mus, ks))

    v4 = _ans_4()
    pb.add(
        4,
        bucket="edge_mode",
        mode_tags=["joint_exact", "multi_stream_multi_type"],
        params={
            "num_streams": 3,
            "lam_vec": [1.0, 1.5, 0.5],
            "num_types": 3,
            "p_vec": [0.2, 0.5, 0.3],
            "t": 2.0,
            "query_mode": "joint_exact",
            "k_vec": [1, 3, 2],
        },
        question=(
            r"Three independent Poisson telemetry feeds arrive with rates $1.0, 1.5,$ and $0.5\text{ min}^{-1}$. "
            r"Each event is independently tagged as Low ($1$), Medium ($2$), or High ($3$) with probabilities "
            r"$(0.2, 0.5, 0.3)$. Over $t = 2.0$ minutes, what is the exact probability of observing counts "
            r"$M_1(2) = 1$, $M_2(2) = 3$, and $M_3(2) = 2$?"
        ),
        answer_exact="(1.2) * (3^3 / 6) * (1.8^2 / 2) e^{-6}",
        compute_fn=_ans_4,
        working=(
            "**1. Setup & Random Variables**\n"
            r"The superposed rate is $\Lambda = 1.0 + 1.5 + 0.5 = 3.0\text{ min}^{-1}$. "
            r"We seek $\mathbb{P}(M_1(2)=1, M_2(2)=3, M_3(2)=2)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By superposition and independent thinning, $M_j(2) \sim \mathrm{Pn}(\Lambda p_j t)$ independently for $j = 1, 2, 3$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"The means are $\mu_1 = 6(0.2) = 1.2$, $\mu_2 = 6(0.5) = 3.0$, and $\mu_3 = 6(0.3) = 1.8$. Thus:"
            "\n"
            r"$$\mathbb{P}(M_1=1, M_2=3, M_3=2) = \left(e^{-1.2}\cdot 1.2\right)\left(e^{-3.0}\frac{3^3}{6}\right)\left(e^{-1.8}\frac{1.8^2}{2}\right) = \frac{2187}{250}e^{-6}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{2187}{250}e^{-6}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v4)}."
        ),
    )

    # 5. Trap: thinned_independence_trap (joint_exact, L=1, K=2)
    def _ans_5() -> float:
        return _pois_pmf(2.0, 2) * _pois_pmf(3.0, 2)

    v5 = _ans_5()
    pb.add(
        5,
        bucket="trap",
        trap_tag="thinned_independence_trap",
        mode_tags=["joint_exact"],
        params={
            "num_streams": 1,
            "lam_vec": [5.0],
            "num_types": 2,
            "p_vec": [0.4, 0.6],
            "t": 1.0,
            "query_mode": "joint_exact",
            "k_vec": [2, 2],
        },
        question=(
            r"Vehicles pass a tollbooth according to a homogeneous Poisson process with rate $\lambda = 5.0\text{ min}^{-1}$. "
            r"Independently, each vehicle is a Truck (type $1$) with probability $0.4$ and a Car (type $2$) with "
            r"probability $0.6$. Over $t = 1.0$ minute, what is the exact probability that exactly $2$ Trucks and "
            r"exactly $2$ Cars pass the tollbooth?"
        ),
        answer_exact="9 e^{-5}",
        compute_fn=_ans_5,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $M_1(1)$ and $M_2(1)$ be the numbers of Trucks and Cars in $[0, 1]$. We seek $\mathbb{P}(M_1(1)=2, M_2(1)=2)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By the independent thinning theorem, $M_1(1) \sim \mathrm{Pn}(5 \cdot 0.4) = \mathrm{Pn}(2)$ and "
            r"$M_2(1) \sim \mathrm{Pn}(5 \cdot 0.6) = \mathrm{Pn}(3)$ are **independent**."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Multiplying the two independent Poisson PMFs:"
            "\n"
            r"$$\mathbb{P}(M_1(1)=2, M_2(1)=2) = \left(e^{-2}\frac{2^2}{2!}\right)\left(e^{-3}\frac{3^2}{2!}\right) = (2e^{-2})\left(\frac{9}{2}e^{-3}\right) = 9e^{-5}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$9e^{-5}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v5)}."
        ),
    )

    # 6. Trap: cond_total_rate_independence (L=2, K=3, cond_total)
    def _ans_6() -> float:
        p1 = Fraction(1, 4)
        val = math.comb(8, 2) * (p1 ** 2) * ((1 - p1) ** 6)
        return float(val)

    v6 = _ans_6()
    pb.add(
        6,
        bucket="trap",
        trap_tag="cond_total_rate_independence",
        mode_tags=["cond_total"],
        params={
            "num_streams": 2,
            "lam_vec": [4.0, 2.0],
            "num_types": 3,
            "p_vec": [0.25, 0.5, 0.25],
            "t": 1.5,
            "query_mode": "cond_total",
            "n": 8,
            "k_1": 2,
        },
        question=(
            r"Orders arrive at a fulfillment hub from two independent Poisson channels with rates $\lambda_1 = 4.0\text{ h}^{-1}$ "
            r"and $\lambda_2 = 2.0\text{ h}^{-1}$. Independently, each order is Express ($1$) with probability $0.25$, "
            r"Standard ($2$) with probability $0.50$, or Economy ($3$) with probability $0.25$. Given that a total of "
            r"$N(1.5) = 8$ orders arrive in $t = 1.5$ hours, what is the exact conditional probability that exactly "
            r"$M_1(1.5) = 2$ of them are Express?"
        ),
        answer_exact="20412/65536 = 5103/16384",
        compute_fn=_ans_6,
        working=(
            "**1. Setup & Random Variables**\n"
            r"We condition on $N(1.5) = 8$ and seek $\mathbb{P}(M_1(1.5) = 2 \mid N(1.5) = 8)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Conditional on $N(t) = n$, each of the $n$ arrivals is independently of type $1$ with probability $p_1$, "
            r"regardless of $\lambda_1, \lambda_2, t$, or how $1 - p_1$ splits among types $2$ and $3$: "
            r"$M_1(t) \mid \{N(t) = n\} \sim \mathrm{B}(n, p_1)$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"With $n = 8$, $k_1 = 2$, and $p_1 = \frac{1}{4}$:"
            "\n"
            r"$$\mathbb{P}(M_1(1.5) = 2 \mid N(1.5) = 8) = \binom{8}{2} \left(\frac{1}{4}\right)^2 \left(\frac{3}{4}\right)^6 = 28 \cdot \frac{729}{65536} = \frac{5103}{16384}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{5103}{16384}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v6)}."
        ),
    )

    # 7. Twin of 001: marginal_range, L=1, K=2
    def _ans_7() -> float:
        mu = 4.0 * 0.25 * 2.5  # 2.5
        return sum(_pois_pmf(mu, k) for k in range(3))

    v7 = _ans_7()
    pb.add(
        7,
        bucket="twin",
        twin_of="S08-G07-001",
        mode_tags=["marginal_range"],
        params={
            "num_streams": 1,
            "lam_vec": [4.0],
            "num_types": 2,
            "p_vec": [0.25, 0.75],
            "t": 2.5,
            "query_mode": "marginal_range",
            "a_1": 0,
            "b_1": 2,
        },
        question=(
            r"Emails arrive at a support inbox according to a homogeneous Poisson process with rate $\lambda = 4.0\text{ h}^{-1}$. "
            r"Independently, each email is flagged as Urgent (type $1$) with probability $0.25$ and Routine (type $2$) "
            r"with probability $0.75$. What is the exact probability that at most $2$ Urgent emails arrive in "
            r"$t = 2.5$ hours?"
        ),
        answer_exact="6.625 e^{-2.5}",
        compute_fn=_ans_7,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $M_1(2.5)$ be the number of Urgent emails in $[0, 2.5]$. We seek $\mathbb{P}(M_1(2.5) \le 2)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By independent thinning, $M_1(t) \sim \mathrm{Pn}(\Lambda p_1 t)$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"With $\mu_1 = 4.0 \times 0.25 \times 2.5 = 2.5$:"
            "\n"
            r"$$\mathbb{P}(M_1(2.5) \le 2) = e^{-2.5}\left(1 + 2.5 + \frac{2.5^2}{2}\right) = 6.625\,e^{-2.5} = \frac{53}{8}e^{-5/2}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{53}{8}e^{-5/2}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v7)}."
        ),
    )

    # 8. Twin of 006: cond_total, L=2, K=3
    def _ans_8() -> float:
        p1 = Fraction(3, 10)
        val = math.comb(6, 3) * (p1 ** 3) * ((1 - p1) ** 3)
        return float(val)

    v8 = _ans_8()
    pb.add(
        8,
        bucket="twin",
        twin_of="S08-G07-006",
        mode_tags=["cond_total"],
        params={
            "num_streams": 2,
            "lam_vec": [1.5, 2.5],
            "num_types": 3,
            "p_vec": [0.3, 0.4, 0.3],
            "t": 2.0,
            "query_mode": "cond_total",
            "n": 6,
            "k_1": 3,
        },
        question=(
            r"Patients arrive at an urgent-care clinic via two independent Poisson streams (walk-ins at $1.5\text{ h}^{-1}$ "
            r"and ambulances at $2.5\text{ h}^{-1}$). Independently, each patient is triaged as Red ($1$) with "
            r"probability $0.3$, Yellow ($2$) with probability $0.4$, or Green ($3$) with probability $0.3$. "
            r"Given that $N(2) = 6$ total patients arrive in $t = 2.0$ hours, what is the exact conditional "
            r"probability that exactly $M_1(2) = 3$ of them are Red?"
        ),
        answer_exact="9261/50000",
        compute_fn=_ans_8,
        working=(
            "**1. Setup & Random Variables**\n"
            r"We condition on $N(2) = 6$ and seek $\mathbb{P}(M_1(2) = 3 \mid N(2) = 6)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By Poisson thinning, $M_1(t) \mid \{N(t) = n\} \sim \mathrm{B}(n, p_1)$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"With $n = 6$, $k_1 = 3$, and $p_1 = 0.3 = \frac{3}{10}$:"
            "\n"
            r"$$\mathbb{P}(M_1(2) = 3 \mid N(2) = 6) = \binom{6}{3} \left(\frac{3}{10}\right)^3 \left(\frac{7}{10}\right)^3 = 20 \cdot \frac{27}{1000} \cdot \frac{343}{1000} = \frac{185220}{1000000} = \frac{9261}{50000}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{9261}{50000}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v8)}."
        ),
    )

    return pb.build_list()


if __name__ == "__main__":
    rows = build()
    print(f"Built {len(rows)} valid records for S08-G07.")
