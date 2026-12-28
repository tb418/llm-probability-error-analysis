"""S08-G09: Bus-Stop / Inspection Paradox (Residual Life, Age & Total Covering Interval)."""

from __future__ import annotations

import math
import sys
from pathlib import Path

ROOT = str(Path(__file__).resolve().parents[3])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from templates.author_lib import ProblemBuilder, fmt_p


def build() -> list[dict]:
    pb = ProblemBuilder("S08-G09")

    # 1. Baseline: residual, lam=0.5, t=4.0, x=2.0
    def _ans_1() -> float:
        return math.exp(-0.5 * 2.0)

    v1 = _ans_1()
    pb.add(
        1,
        bucket="baseline",
        mode_tags=["residual"],
        params={"lam": 0.5, "t": 4.0, "observable": "residual", "x": 2.0},
        question=(
            r"Buses arrive at a stop according to a homogeneous Poisson process $\{N(t) : t \ge 0\}$ with rate "
            r"$\lambda = 0.5\text{ min}^{-1}$ (mean headway $2\text{ min}$). A passenger arrives at the stop at "
            r"deterministic time $t = 4.0\text{ min}$. What is the exact probability that the passenger's residual "
            r"waiting time $R(4) = B(4) - 4$ until the next bus exceeds $2.0\text{ min}$?"
        ),
        answer_exact="e^{-1}",
        compute_fn=_ans_1,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $R(t) = B(t) - t$ be the residual waiting time after deterministic inspection time $t = 4.0$, "
            r"where $B(t) = \min\{S_k : S_k > t\}$. We seek $\mathbb{P}(R(4) > 2)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"$R(t) > x \iff N(t + x) - N(t) = 0$. By stationary increments, $R(t) \sim \mathrm{Exp}(\lambda)$ "
            r"for every $t > 0$, so $\mathbb{P}(R(t) > x) = e^{-\lambda x}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"With $\lambda = 0.5$ and $x = 2.0$:"
            "\n"
            r"$$\mathbb{P}(R(4) > 2) = e^{-0.5(2.0)} = e^{-1}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$e^{-1}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v1)}."
        ),
    )

    # 2. Edge mode: age, lam=0.4, t=5.0, x=2.5 (< t)
    def _ans_2() -> float:
        return math.exp(-0.4 * 2.5)

    v2 = _ans_2()
    pb.add(
        2,
        bucket="edge_mode",
        mode_tags=["age"],
        params={"lam": 0.4, "t": 5.0, "observable": "age", "x": 2.5},
        question=(
            r"Lightbulbs in a hallway are replaced immediately upon failure, with replacements forming a "
            r"homogeneous Poisson process of rate $\lambda = 0.4\text{ month}^{-1}$ starting at $t = 0$. "
            r"An inspector checks the currently installed bulb at deterministic time $t = 5.0$ months. "
            r"What is the exact probability that the bulb's elapsed age $L(5) = 5 - A(5)$ exceeds $2.5$ months?"
        ),
        answer_exact="e^{-1}",
        compute_fn=_ans_2,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $L(t) = t - A(t)$ where $A(t) = \max\{S_k : S_k \le t\}$ (with $A(t) = 0$ if $N(t) = 0$). "
            r"We seek $\mathbb{P}(L(5) > 2.5)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"For $0 \le x < t$, $\{L(t) > x\} \iff \{N(t) - N(t - x) = 0\}$, so $\mathbb{P}(L(t) > x) = e^{-\lambda x}$ "
            r"(whereas for $x \ge t$, $\mathbb{P}(L(t) > x) = 0$)."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Since $x = 2.5 < t = 5.0$ and $\lambda = 0.4$:"
            "\n"
            r"$$\mathbb{P}(L(5) > 2.5) = e^{-0.4(2.5)} = e^{-1}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$e^{-1}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v2)}."
        ),
    )

    # 3. Edge mode: total_interval with x <= t
    def _ans_3() -> float:
        lam = 0.5
        x = 3.0
        return (1.0 + lam * x) * math.exp(-lam * x)

    v3 = _ans_3()
    pb.add(
        3,
        bucket="edge_mode",
        mode_tags=["total_interval", "x_le_t"],
        params={"lam": 0.5, "t": 4.0, "observable": "total_interval", "x": 3.0},
        question=(
            r"Trains pass a signal box according to a homogeneous Poisson process with rate $\lambda = 0.5\text{ h}^{-1}$. "
            r"An auditor arrives at deterministic time $t = 4.0\text{ h}$ and measures the total headway "
            r"$W(4) = B(4) - A(4)$ between the last train at or before $t = 4.0$ and the next train strictly after "
            r"$t = 4.0$ (taking $A(4) = 0$ if no train arrived by $t = 4.0$). What is the exact probability "
            r"$\mathbb{P}(W(4) > 3.0)$?"
        ),
        answer_exact="2.5 e^{-1.5}",
        compute_fn=_ans_3,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Here $W(t) = L(t) + R(t)$ where $L(t) \stackrel{d}{=} \min(E_1, t)$ and $R(t) \sim \mathrm{Exp}(\lambda)$ "
            r"are independent. We seek $\mathbb{P}(W(4) > 3.0)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"For $0 \le x \le t$, the finite-$t$ survival function of $W(t)$ is "
            r"$\mathbb{P}(W(t) > x) = (1 + \lambda x)e^{-\lambda x}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Since $x = 3.0 \le t = 4.0$ and $\lambda = 0.5$, $\lambda x = 1.5$:"
            "\n"
            r"$$\mathbb{P}(W(4) > 3.0) = (1 + 1.5)e^{-1.5} = \frac{5}{2}e^{-3/2}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{5}{2}e^{-3/2}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v3)}."
        ),
    )

    # 4. Edge mode: joint_age_residual
    def _ans_4() -> float:
        return math.exp(-0.5 * (1.5 + 2.5))

    v4 = _ans_4()
    pb.add(
        4,
        bucket="edge_mode",
        mode_tags=["joint_age_residual"],
        params={"lam": 0.5, "t": 4.0, "observable": "joint_age_residual", "ell": 1.5, "r": 2.5},
        question=(
            r"Requests hit an API gateway as a homogeneous Poisson process with rate $\lambda = 0.5\text{ s}^{-1}$. "
            r"At deterministic time $t = 4.0\text{ s}$, let $L(4) = 4 - A(4)$ be the time since the last request "
            r"(or $4$ if none occurred) and $R(4) = B(4) - 4$ be the time until the next request. What is the exact "
            r"joint probability $\mathbb{P}(L(4) > 1.5,\, R(4) > 2.5)$?"
        ),
        answer_exact="e^{-2}",
        compute_fn=_ans_4,
        working=(
            "**1. Setup & Random Variables**\n"
            r"We seek $\mathbb{P}(L(4) > 1.5,\, R(4) > 2.5)$ at $t = 4.0$ with $\lambda = 0.5$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Since $L(t)$ depends only on $(0, t]$ and $R(t)$ depends only on $(t, \infty)$, independent increments "
            r"imply $L(t) \perp R(t)$. For $\ell < t$, $\mathbb{P}(L(t) > \ell, R(t) > r) = e^{-\lambda(\ell + r)}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Since $\ell = 1.5 < t = 4.0$ and $r = 2.5$:"
            "\n"
            r"$$\mathbb{P}(L(4) > 1.5,\, R(4) > 2.5) = e^{-0.5(1.5 + 2.5)} = e^{-2}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$e^{-2}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v4)}."
        ),
    )

    # 5. Trap: bus_stop_truncated_total_interval (x > t!)
    def _ans_5() -> float:
        lam = 0.6
        t = 2.5
        x = 4.0
        return (1.0 + lam * t) * math.exp(-lam * x)

    v5 = _ans_5()
    pb.add(
        5,
        bucket="trap",
        trap_tag="bus_stop_truncated_total_interval",
        mode_tags=["total_interval"],
        params={"lam": 0.6, "t": 2.5, "observable": "total_interval", "x": 4.0},
        question=(
            r"Earthquake aftershocks occur according to a homogeneous Poisson process $\{N(t) : t \ge 0\}$ with "
            r"rate $\lambda = 0.6\text{ day}^{-1}$ starting at $t = 0$. At deterministic audit time $t = 2.5$ days, "
            r"let $W(2.5) = B(2.5) - A(2.5)$ be the length of the inter-arrival interval covering $t = 2.5$ "
            r"(with $A(2.5) = 0$ if $N(2.5) = 0$). What is the exact probability $\mathbb{P}(W(2.5) > 4.0)$?"
        ),
        answer_exact="2.5 e^{-2.4}",
        compute_fn=_ans_5,
        working=(
            "**1. Setup & Random Variables**\n"
            r"We seek $\mathbb{P}(W(t) > x)$ at $t = 2.5$ with $x = 4.0 > t$ and $\lambda = 0.6$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Because $L(t) \le t$ is truncated at $t$, for $x > t$ the exact finite-$t$ survival function of $W(t)$ is "
            r"$\mathbb{P}(W(t) > x) = (1 + \lambda t)e^{-\lambda x}$ (NOT $(1 + \lambda x)e^{-\lambda x}$, which only holds for $x \le t$)."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"With $\lambda t = 0.6(2.5) = 1.5$ and $\lambda x = 0.6(4.0) = 2.4$:"
            "\n"
            r"$$\mathbb{P}(W(2.5) > 4.0) = (1 + 1.5)e^{-2.4} = \frac{5}{2}e^{-12/5}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{5}{2}e^{-12/5}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v5)}."
        ),
    )

    # 6. Trap: bus_stop_paradox_x_le_t (naive Exp(lam) vs inspection paradox (1+lam*x)*exp(-lam*x))
    def _ans_6() -> float:
        lam = 0.25
        x = 4.0
        return (1.0 + lam * x) * math.exp(-lam * x)

    v6 = _ans_6()
    pb.add(
        6,
        bucket="trap",
        trap_tag="bus_stop_paradox_x_le_t",
        mode_tags=["total_interval"],
        params={"lam": 0.25, "t": 8.0, "observable": "total_interval", "x": 4.0},
        question=(
            r"Shuttles depart a station according to a homogeneous Poisson process with rate $\lambda = 0.25\text{ min}^{-1}$ "
            r"(so inter-departure times are i.i.d. $\mathrm{Exp}(0.25)$ with mean $4\text{ min}$). A traveler arrives "
            r"at deterministic time $t = 8.0\text{ min}$. What is the exact probability that the total interval "
            r"$W(8) = B(8) - A(8)$ between the previous shuttle and the next shuttle exceeds $4.0\text{ min}$?"
        ),
        answer_exact="2 e^{-1}",
        compute_fn=_ans_6,
        working=(
            "**1. Setup & Random Variables**\n"
            r"We seek $\mathbb{P}(W(8) > 4.0)$ where $\lambda = 0.25$, $t = 8.0$, and $x = 4.0 \le t$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By the inspection paradox, the interval covering $t$ is length-biased: for $0 \le x \le t$, "
            r"$\mathbb{P}(W(t) > x) = (1 + \lambda x)e^{-\lambda x}$ (twice the naive $\mathrm{Exp}(\lambda)$ survival probability when $\lambda x = 1$)."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"With $\lambda x = 0.25(4.0) = 1.0$:"
            "\n"
            r"$$\mathbb{P}(W(8) > 4.0) = (1 + 1)e^{-1} = 2e^{-1}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$2e^{-1}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v6)}."
        ),
    )

    # 7. Twin of 001: residual, lam=0.2, t=6.0, x=3.5
    def _ans_7() -> float:
        return math.exp(-0.2 * 3.5)

    v7 = _ans_7()
    pb.add(
        7,
        bucket="twin",
        twin_of="S08-G09-001",
        mode_tags=["residual"],
        params={"lam": 0.2, "t": 6.0, "observable": "residual", "x": 3.5},
        question=(
            r"Subway trains arrive at a platform according to a homogeneous Poisson process with rate "
            r"$\lambda = 0.2\text{ min}^{-1}$. A commuter reaches the platform at deterministic time $t = 6.0\text{ min}$. "
            r"What is the exact probability that the commuter's residual wait $R(6) = B(6) - 6$ for the next train "
            r"exceeds $3.5\text{ min}$?"
        ),
        answer_exact="e^{-0.7}",
        compute_fn=_ans_7,
        working=(
            "**1. Setup & Random Variables**\n"
            r"We seek $\mathbb{P}(R(6) > 3.5)$ where $R(6) \sim \mathrm{Exp}(0.2)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"$\mathbb{P}(R(t) > x) = e^{-\lambda x}$ for every $t > 0$ and $x \ge 0$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"With $\lambda = 0.2$ and $x = 3.5$, $\lambda x = 0.7$, so $\mathbb{P}(R(6) > 3.5) = e^{-0.7}$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$e^{-7/10}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v7)}."
        ),
    )

    # 8. Twin of 005: total_interval with x > t
    def _ans_8() -> float:
        lam = 0.4
        t = 3.0
        x = 4.5
        return (1.0 + lam * t) * math.exp(-lam * x)

    v8 = _ans_8()
    pb.add(
        8,
        bucket="twin",
        twin_of="S08-G09-005",
        mode_tags=["total_interval"],
        params={"lam": 0.4, "t": 3.0, "observable": "total_interval", "x": 4.5},
        question=(
            r"Maintenance resets on a server cluster occur as a homogeneous Poisson process $\{N(t) : t \ge 0\}$ "
            r"with rate $\lambda = 0.4\text{ h}^{-1}$ starting at $t = 0$. At deterministic audit time $t = 3.0\text{ h}$, "
            r"let $W(3) = B(3) - A(3)$ be the total time between the last reset at or before $t = 3.0$ and the "
            r"next reset strictly after $t = 3.0$ (with $A(3) = 0$ if $N(3) = 0$). What is the exact probability "
            r"$\mathbb{P}(W(3) > 4.5)$?"
        ),
        answer_exact="2.2 e^{-1.8}",
        compute_fn=_ans_8,
        working=(
            "**1. Setup & Random Variables**\n"
            r"We seek $\mathbb{P}(W(3) > 4.5)$ with $\lambda = 0.4$, $t = 3.0$, and $x = 4.5 > t$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"For $x > t$, $\mathbb{P}(W(t) > x) = (1 + \lambda t)e^{-\lambda x}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"With $\lambda t = 0.4(3.0) = 1.2$ and $\lambda x = 0.4(4.5) = 1.8$:"
            "\n"
            r"$$\mathbb{P}(W(3) > 4.5) = (1 + 1.2)e^{-1.8} = \frac{11}{5}e^{-9/5}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{11}{5}e^{-9/5}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v8)}."
        ),
    )

    return pb.build_list()


if __name__ == "__main__":
    rows = build()
    print(f"Built {len(rows)} valid records for S08-G09.")
