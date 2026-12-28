"""S04-G08: Weakly Dependent k-Way Collisions & Birthday Approximation (Stein's Method)."""

from __future__ import annotations

import math
import sys
from pathlib import Path
import numpy as np

ROOT = str(Path(__file__).resolve().parents[3])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from templates.author_lib import ProblemBuilder, fmt_p


def _pois_pmf(lam: float, k: int) -> float:
    return math.exp(-lam) * (lam ** k) / math.factorial(k)


def _exact_no_pair_collision(n: int, d: int) -> float:
    prob = 1.0
    for j in range(n):
        prob *= (d - j) / d
    return prob


def _exact_no_k(n: int, d: int, k: int) -> float:
    r = n / d
    base = np.array([(r ** j) / math.factorial(j) for j in range(k)], dtype=np.float64)
    res = np.array([1.0], dtype=np.float64)
    res_log = 0.0
    base_log = 0.0
    rem = d
    while rem > 0:
        if rem & 1:
            res = np.convolve(res, base)[: n + 1]
            res_log += base_log
            m = float(res.max())
            res /= m
            res_log += math.log(m)
        rem >>= 1
        if rem > 0:
            base = np.convolve(base, base)[: n + 1]
            base_log *= 2.0
            m = float(base.max())
            base /= m
            base_log += math.log(m)
    log_coeff = math.lgamma(n + 1) - n * math.log(n) + res_log + math.log(float(res[n]))
    return math.exp(log_coeff)


def build() -> list[dict]:
    pb = ProblemBuilder("S04-G08")

    # 1. baseline: k=2, ge, c=1
    def _ans_1() -> float:
        lam = math.comb(25, 2) / 365
        return 1.0 - math.exp(-lam)

    def _true_1() -> float:
        return 1.0 - _exact_no_pair_collision(25, 365)

    v1, t1 = _ans_1(), _true_1()
    pb.add(
        1,
        bucket="baseline",
        mode_tags=["k=2", "ge"],
        params={"n": 25, "d": 365, "k": 2, "op": "ge", "c": 1},
        approx_tol=0.015,
        true_compute_fn=_true_1,
        question=(
            r"Twenty-five people are each assigned a birthday independently and uniformly at random from $d = 365$ equally likely days. "
            r"Let $Y_2$ count the total number of pairs of people who share a birthday. "
            r"Using the Poisson approximation, approximate the probability that at least one pair shares a birthday ($Y_2 \ge 1$)."
        ),
        answer_exact="1 - exp(-300/365)",
        compute_fn=_ans_1,
        working=(
            "**1. Setup & Random Variables**\n"
            r"There are $\binom{25}{2} = 300$ pairs of people, each sharing a birthday with probability $1/365$. "
            r"Let $Y_2$ be the sum of the $300$ weakly dependent pair indicators. We seek $\mathbb{P}(Y_2 \ge 1)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By Stein's Poisson approximation, $Y_k \stackrel{d}{\approx} \mathrm{Pn}(\lambda_k)$ where $\lambda_k = \binom{n}{k} d^{-(k-1)}$. "
            r"Thus $\mathbb{P}(Y_2 \ge 1) = 1 - \mathbb{P}(Y_2 = 0) \approx 1 - e^{-\lambda_2}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"With $n = 25, d = 365, k = 2$:"
            "\n"
            r"$$\lambda_2 = \frac{\binom{25}{2}}{365} = \frac{300}{365} = \frac{60}{73} \approx 0.821918, \qquad "
            r"\mathbb{P}(Y_2 \ge 1) \approx 1 - e^{-60/73}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$1 - e^{-60/73}$ (Poisson approximation)."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the Poisson approximation gives {fmt_p(v1)} (exact pair-collision probability: ${t1:.6f}$)."
        ),
    )

    # 2. edge_mode: k=3, eq, c=0
    def _ans_2() -> float:
        lam = math.comb(100, 3) / (1000 ** 2)
        return math.exp(-lam)

    def _true_2() -> float:
        return _exact_no_k(100, 1000, 3)

    v2, t2 = _ans_2(), _true_2()
    pb.add(
        2,
        bucket="edge_mode",
        mode_tags=["k=3", "eq"],
        params={"n": 100, "d": 1000, "k": 3, "op": "eq", "c": 0},
        approx_tol=0.015,
        true_compute_fn=_true_2,
        question=(
            r"One hundred conference attendees are each assigned a badge ID independently and uniformly at random from $d = 1000$ equally likely IDs. "
            r"Let $Y_3$ count the number of $3$-person subsets who all share the same badge ID. "
            r"Using the Poisson approximation, approximate the probability that no three attendees share a badge ID ($Y_3 = 0$)."
        ),
        answer_exact="exp(-0.1617)",
        compute_fn=_ans_2,
        working=(
            "**1. Setup & Random Variables**\n"
            r"There are $\binom{100}{3} = 161700$ triples of attendees, each sharing a badge ID with probability $1000^{-2}$. "
            r"Let $Y_3$ be the number of matching triples. We seek $\mathbb{P}(Y_3 = 0)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By Stein's Poisson approximation, $Y_3 \stackrel{d}{\approx} \mathrm{Pn}(\lambda_3)$ with $\lambda_3 = \binom{n}{3} d^{-2}$, "
            r"so $\mathbb{P}(Y_3 = 0) \approx e^{-\lambda_3}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"With $n = 100$ and $d = 1000$:"
            "\n"
            r"$$\lambda_3 = \frac{\binom{100}{3}}{1000^2} = \frac{161700}{1000000} = 0.1617, \qquad "
            r"\mathbb{P}(Y_3 = 0) \approx e^{-0.1617}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$e^{-0.1617}$ (Poisson approximation)."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the Poisson approximation gives {fmt_p(v2)} (exact no-triple-collision probability: ${t2:.6f}$)."
        ),
    )

    # 3. edge_mode: k=4, le, c=1
    def _ans_3() -> float:
        lam = math.comb(100, 4) / (200 ** 3)
        return _pois_pmf(lam, 0) + _pois_pmf(lam, 1)

    v3 = _ans_3()
    pb.add(
        3,
        bucket="edge_mode",
        mode_tags=["k=4", "le"],
        params={"n": 100, "d": 200, "k": 4, "op": "le", "c": 1},
        approx_tol=0.02,
        true_compute_fn=None,
        question=(
            r"One hundred jobs are hashed independently and uniformly at random to $d = 200$ server buckets. "
            r"Let $Y_4$ count the number of $4$-job subsets assigned to the same bucket. "
            r"Using the Poisson approximation, approximate the probability that $Y_4 \le 1$."
        ),
        answer_exact="(1 + 3921225/8000000) * exp(-3921225/8000000)",
        compute_fn=_ans_3,
        working=(
            "**1. Setup & Random Variables**\n"
            r"There are $\binom{100}{4} = 3921225$ subsets of $4$ jobs, each colliding in a single bucket with probability $200^{-3}$. "
            r"Let $Y_4$ be the count of $4$-way collisions. We seek $\mathbb{P}(Y_4 \le 1)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By Stein's Poisson approximation, $Y_4 \stackrel{d}{\approx} \mathrm{Pn}(\lambda_4)$ with $\lambda_4 = \binom{n}{4} d^{-3}$, "
            r"so $\mathbb{P}(Y_4 \le 1) \approx e^{-\lambda_4}(1 + \lambda_4)$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"With $n = 100$ and $d = 200$:"
            "\n"
            r"$$\lambda_4 = \frac{\binom{100}{4}}{200^3} = \frac{3921225}{8000000} \approx 0.490153, \qquad "
            r"\mathbb{P}(Y_4 \le 1) \approx (1 + \lambda_4) e^{-\lambda_4}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$(1 + \lambda_4) e^{-\lambda_4}$ with $\lambda_4 = \frac{3921225}{8000000}$ (Poisson approximation)."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the Poisson approximation gives {fmt_p(v3)}."
        ),
    )

    # 4. edge_mode: k=2, eq, c=0
    def _ans_4() -> float:
        lam = math.comb(30, 2) / 500
        return math.exp(-lam)

    def _true_4() -> float:
        return _exact_no_pair_collision(30, 500)

    v4, t4 = _ans_4(), _true_4()
    pb.add(
        4,
        bucket="edge_mode",
        mode_tags=["k=2", "eq"],
        params={"n": 30, "d": 500, "k": 2, "op": "eq", "c": 0},
        approx_tol=0.01,
        true_compute_fn=_true_4,
        question=(
            r"Thirty temporary tokens are each assigned independently and uniformly at random to $d = 500$ memory slots. "
            r"Let $Y_2$ count the number of pairs of tokens assigned to the same slot. "
            r"Using the Poisson approximation, approximate the probability that no two tokens collide ($Y_2 = 0$)."
        ),
        answer_exact="exp(-0.87)",
        compute_fn=_ans_4,
        working=(
            "**1. Setup & Random Variables**\n"
            r"There are $\binom{30}{2} = 435$ pairs of tokens, each colliding with probability $1/500$. "
            r"Let $Y_2$ be the number of colliding pairs. We seek $\mathbb{P}(Y_2 = 0)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By Stein's Poisson approximation, $Y_2 \stackrel{d}{\approx} \mathrm{Pn}(\lambda_2)$ with $\lambda_2 = \binom{n}{2}/d$, "
            r"so $\mathbb{P}(Y_2 = 0) \approx e^{-\lambda_2}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"With $n = 30$ and $d = 500$:"
            "\n"
            r"$$\lambda_2 = \frac{435}{500} = 0.87, \qquad \mathbb{P}(Y_2 = 0) \approx e^{-0.87}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$e^{-0.87}$ (Poisson approximation)."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the Poisson approximation gives {fmt_p(v4)} (exact no-collision probability: ${t4:.6f}$)."
        ),
    )

    # 5. trap: k=3, ge, c=1 (exponent d^(k-1) = d^2, not d^3!)
    def _ans_5() -> float:
        lam = math.comb(120, 3) / (1000 ** 2)
        return 1.0 - math.exp(-lam)

    def _true_5() -> float:
        return 1.0 - _exact_no_k(120, 1000, 3)

    v5, t5 = _ans_5(), _true_5()
    pb.add(
        5,
        bucket="trap",
        trap_tag="stein_triples_exponent",
        mode_tags=["k=3", "ge"],
        params={"n": 120, "d": 1000, "k": 3, "op": "ge", "c": 1},
        approx_tol=0.025,
        true_compute_fn=_true_5,
        question=(
            r"One hundred twenty students are each assigned a locker code independently and uniformly at random from $d = 1000$ equally likely codes. "
            r"Let $Y_3$ count the number of $3$-student subsets sharing the same locker code. "
            r"Using the Poisson approximation, approximate the probability that at least one triple of students shares a locker code ($Y_3 \ge 1$)."
        ),
        answer_exact="1 - exp(-0.28084)",
        compute_fn=_ans_5,
        working=(
            "**1. Setup & Random Variables**\n"
            r"There are $\binom{120}{3} = 280840$ triples of students. Each triple shares a locker code with probability $d \cdot (1/d)^3 = d^{-2} = 1000^{-2}$ "
            r"(not $1000^{-3}$). Let $Y_3$ be the number of matching triples; we seek $\mathbb{P}(Y_3 \ge 1)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By Stein's Poisson approximation, $Y_3 \stackrel{d}{\approx} \mathrm{Pn}(\lambda_3)$ with $\lambda_3 = \binom{n}{3} d^{-2}$, "
            r"so $\mathbb{P}(Y_3 \ge 1) \approx 1 - e^{-\lambda_3}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"With $n = 120$ and $d = 1000$:"
            "\n"
            r"$$\lambda_3 = \frac{280840}{1000^2} = 0.28084, \qquad "
            r"\mathbb{P}(Y_3 \ge 1) \approx 1 - e^{-0.28084}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$1 - e^{-0.28084}$ (Poisson approximation)."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the Poisson approximation gives {fmt_p(v5)} (exact triple-collision probability: ${t5:.6f}$)."
        ),
    )

    # 6. trap: k=4, ge, c=1
    def _ans_6() -> float:
        lam = math.comb(180, 4) / (700 ** 3)
        return 1.0 - math.exp(-lam)

    def _true_6() -> float:
        return 1.0 - _exact_no_k(180, 700, 4)

    v6, t6 = _ans_6(), _true_6()
    pb.add(
        6,
        bucket="trap",
        trap_tag="stein_quads_choose_4",
        mode_tags=["k=4", "ge"],
        params={"n": 180, "d": 700, "k": 4, "op": "ge", "c": 1},
        approx_tol=0.025,
        true_compute_fn=_true_6,
        question=(
            r"One hundred eighty records are each assigned independently and uniformly at random to $d = 700$ hash partitions. "
            r"Let $Y_4$ count the number of $4$-record subsets assigned to the same partition. "
            r"Using the Poisson approximation, approximate the probability that at least one $4$-way collision occurs ($Y_4 \ge 1$)."
        ),
        answer_exact="1 - exp(-42296670/343000000)",
        compute_fn=_ans_6,
        working=(
            "**1. Setup & Random Variables**\n"
            r"There are $\binom{180}{4} = 42296670$ subsets of $4$ records, each colliding in a single partition with probability $d^{-3} = 700^{-3}$. "
            r"Let $Y_4$ be the number of $4$-way collisions; we seek $\mathbb{P}(Y_4 \ge 1)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By Stein's Poisson approximation, $Y_4 \stackrel{d}{\approx} \mathrm{Pn}(\lambda_4)$ with $\lambda_4 = \binom{n}{4} d^{-3}$, "
            r"so $\mathbb{P}(Y_4 \ge 1) \approx 1 - e^{-\lambda_4}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"With $n = 180$ and $d = 700$:"
            "\n"
            r"$$\lambda_4 = \frac{42296670}{700^3} = \frac{42296670}{343000000} \approx 0.123314, \qquad "
            r"\mathbb{P}(Y_4 \ge 1) \approx 1 - e^{-42296670/343000000}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$1 - e^{-42296670/343000000}$ (Poisson approximation)."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the Poisson approximation gives {fmt_p(v6)} (exact $4$-way collision probability: ${t6:.6f}$)."
        ),
    )

    # 7. twin of 001: k=2, ge, c=1
    def _ans_7() -> float:
        lam = math.comb(40, 2) / 1000
        return 1.0 - math.exp(-lam)

    def _true_7() -> float:
        return 1.0 - _exact_no_pair_collision(40, 1000)

    v7, t7 = _ans_7(), _true_7()
    pb.add(
        7,
        bucket="twin",
        twin_of="S04-G08-001",
        mode_tags=["k=2", "ge"],
        params={"n": 40, "d": 1000, "k": 2, "op": "ge", "c": 1},
        approx_tol=0.01,
        true_compute_fn=_true_7,
        question=(
            r"Forty microservice instances independently and uniformly pick a random port ID from $d = 1000$ equally likely IDs. "
            r"Let $Y_2$ count the number of pairs of instances that pick the same port ID. "
            r"Using the Poisson approximation, approximate the probability that at least one pair collides ($Y_2 \ge 1$)."
        ),
        answer_exact="1 - exp(-0.78)",
        compute_fn=_ans_7,
        working=(
            "**1. Setup & Random Variables**\n"
            r"There are $\binom{40}{2} = 780$ pairs of instances, each colliding with probability $1/1000$. "
            r"Let $Y_2$ count the colliding pairs; we seek $\mathbb{P}(Y_2 \ge 1)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By Stein's Poisson approximation, $Y_2 \stackrel{d}{\approx} \mathrm{Pn}(\lambda_2)$ with $\lambda_2 = \binom{n}{2}/d$, "
            r"so $\mathbb{P}(Y_2 \ge 1) \approx 1 - e^{-\lambda_2}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"With $n = 40$ and $d = 1000$:"
            "\n"
            r"$$\lambda_2 = \frac{780}{1000} = 0.78, \qquad \mathbb{P}(Y_2 \ge 1) \approx 1 - e^{-0.78}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$1 - e^{-0.78}$ (Poisson approximation)."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the Poisson approximation gives {fmt_p(v7)} (exact pair-collision probability: ${t7:.6f}$)."
        ),
    )

    # 8. twin of 005: k=3, ge, c=1
    def _ans_8() -> float:
        lam = math.comb(150, 3) / (1500 ** 2)
        return 1.0 - math.exp(-lam)

    def _true_8() -> float:
        return 1.0 - _exact_no_k(150, 1500, 3)

    v8, t8 = _ans_8(), _true_8()
    pb.add(
        8,
        bucket="twin",
        twin_of="S04-G08-005",
        mode_tags=["k=3", "ge"],
        params={"n": 150, "d": 1500, "k": 3, "op": "ge", "c": 1},
        approx_tol=0.02,
        true_compute_fn=_true_8,
        question=(
            r"One hundred fifty exam candidates are each assigned independently and uniformly at random to one of $d = 1500$ equally likely seat numbers. "
            r"Let $Y_3$ count the number of $3$-candidate subsets assigned the same seat number. "
            r"Using the Poisson approximation, approximate the probability that at least one $3$-way seat collision occurs ($Y_3 \ge 1$)."
        ),
        answer_exact="1 - exp(-551300/2250000)",
        compute_fn=_ans_8,
        working=(
            "**1. Setup & Random Variables**\n"
            r"There are $\binom{150}{3} = 551300$ triples of candidates, each colliding on a seat with probability $1500^{-2}$. "
            r"Let $Y_3$ count the matching triples; we seek $\mathbb{P}(Y_3 \ge 1)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By Stein's Poisson approximation, $Y_3 \stackrel{d}{\approx} \mathrm{Pn}(\lambda_3)$ with $\lambda_3 = \binom{n}{3} d^{-2}$, "
            r"so $\mathbb{P}(Y_3 \ge 1) \approx 1 - e^{-\lambda_3}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"With $n = 150$ and $d = 1500$:"
            "\n"
            r"$$\lambda_3 = \frac{551300}{1500^2} = \frac{551300}{2250000} \approx 0.245022, \qquad \mathbb{P}(Y_3 \ge 1) \approx 1 - e^{-551300/2250000}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$1 - e^{-551300/2250000}$ (Poisson approximation)."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the Poisson approximation gives {fmt_p(v8)} (exact triple-collision probability: ${t8:.6f}$)."
        ),
    )

    return pb.build_list()


if __name__ == "__main__":
    rows = build()
    print(f"Built {len(rows)} valid records for S04-G08.")
