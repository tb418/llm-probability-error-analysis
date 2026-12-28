"""S08-G06: Spatial Poisson Point Process n-th Nearest-Neighbor Distance."""

from __future__ import annotations

import math
import sys
from pathlib import Path

ROOT = str(Path(__file__).resolve().parents[3])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from templates.author_lib import ProblemBuilder, fmt_p


def _ball_vol(d: int, r: float) -> float:
    if d == 1:
        return 2.0 * r
    if d == 2:
        return math.pi * (r ** 2)
    if d == 3:
        return (4.0 / 3.0) * math.pi * (r ** 3)
    raise ValueError(d)


def _surv(d: int, lam: float, n: int, r: float | None) -> float:
    if r is None:
        return 0.0
    if r == 0.0:
        return 1.0
    mu = lam * _ball_vol(d, r)
    return math.exp(-mu) * sum((mu ** i) / math.factorial(i) for i in range(n))


def build() -> list[dict]:
    pb = ProblemBuilder("S08-G06")

    # 1. Baseline: d=2, lam=0.05, n=1, r_1=3.0, r_2=None
    def _ans_1() -> float:
        return _surv(2, 0.05, 1, 3.0)

    v1 = _ans_1()
    pb.add(
        1,
        bucket="baseline",
        mode_tags=["2D"],
        params={"d": 2, "lam": 0.05, "n": 1, "r_1": 3.0, "r_2": None},
        question=(
            r"Trees in a flat forest are distributed according to a homogeneous $2$-dimensional spatial Poisson "
            r"point process with intensity $\lambda = 0.05\text{ m}^{-2}$. Measuring Euclidean distance from a "
            r"fixed origin, what is the exact probability that the nearest tree lies at distance strictly greater "
            r"than $3\text{ m}$?"
        ),
        answer_exact="e^{-0.45 pi}",
        compute_fn=_ans_1,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $D_{(1)}$ be the distance from the origin to the nearest tree ($n = 1$) in $\mathbb{R}^2$ ($c_2 = \pi$), "
            r"and $N(B_2(0, r))$ be the number of trees inside the disk of radius $r$. We seek $\mathbb{P}(D_{(1)} > 3)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"$\{D_{(1)} > r\} \iff \{N(B_2(0, r)) = 0\}$, and $N(B_2(0, r)) \sim \mathrm{Pn}(\lambda \pi r^2)$, so "
            r"$\mathbb{P}(D_{(1)} > r) = e^{-\lambda \pi r^2}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"With $\lambda = 0.05$ and $r_1 = 3$, $\mu = 0.05 \cdot \pi \cdot 3^2 = 0.45\pi$, giving "
            r"$\mathbb{P}(D_{(1)} > 3) = e^{-0.45\pi}$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$e^{-0.45\pi}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v1)}."
        ),
    )

    # 2. Edge mode: d=1, lam=0.5, n=2, r_1=2.0, r_2=None
    def _ans_2() -> float:
        return _surv(1, 0.5, 2, 2.0)

    v2 = _ans_2()
    pb.add(
        2,
        bucket="edge_mode",
        mode_tags=["1D"],
        params={"d": 1, "lam": 0.5, "n": 2, "r_1": 2.0, "r_2": None},
        question=(
            r"Sensors are placed along an infinite straight highway ($\mathbb{R}^1$) according to a homogeneous "
            r"$1$-dimensional spatial Poisson point process with intensity $\lambda = 0.5\text{ km}^{-1}$. "
            r"Measuring Euclidean distance $|x|$ in both directions from milepost $0$, what is the exact "
            r"probability that the $2$-nd nearest sensor is at distance strictly greater than $2\text{ km}$?"
        ),
        answer_exact="3 e^{-2}",
        compute_fn=_ans_2,
        working=(
            "**1. Setup & Random Variables**\n"
            r"In $d = 1$, the ball of radius $r$ centered at $0$ is $[-r, r]$, which has length $V_1(r) = 2r$ ($c_1 = 2$). "
            r"We seek $\mathbb{P}(D_{(2)} > 2)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"$\{D_{(2)} > r\} \iff \{N([-r, r]) \le 1\}$, where $N([-r, r]) \sim \mathrm{Pn}(2\lambda r)$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"With $\lambda = 0.5$ and $r_1 = 2$, $\mu = 0.5 \cdot 2(2) = 2$. Thus:"
            "\n"
            r"$$\mathbb{P}(D_{(2)} > 2) = e^{-2}(1 + 2) = 3e^{-2}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$3e^{-2}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v2)}."
        ),
    )

    # 3. Edge mode: d=3, lam=0.04, n=1, r_1=2.0, r_2=None
    def _ans_3() -> float:
        return _surv(3, 0.04, 1, 2.0)

    v3 = _ans_3()
    pb.add(
        3,
        bucket="edge_mode",
        mode_tags=["3D"],
        params={"d": 3, "lam": 0.04, "n": 1, "r_1": 2.0, "r_2": None},
        question=(
            r"Air bubbles in a large block of glass are distributed according to a homogeneous $3$-dimensional "
            r"spatial Poisson point process with intensity $\lambda = 0.04\text{ cm}^{-3}$. Measuring Euclidean "
            r"distance from an interior reference point, what is the exact probability that the nearest bubble "
            r"is at distance strictly greater than $2\text{ cm}$?"
        ),
        answer_exact="e^{-32 pi / 75}",
        compute_fn=_ans_3,
        working=(
            "**1. Setup & Random Variables**\n"
            r"In $d = 3$, the ball of radius $r$ has volume $V_3(r) = \frac{4}{3}\pi r^3$ ($c_3 = \frac{4}{3}\pi$). "
            r"We seek $\mathbb{P}(D_{(1)} > 2)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"$\mathbb{P}(D_{(1)} > r) = \mathbb{P}(N(B_3(0, r)) = 0) = e^{-\lambda \frac{4}{3}\pi r^3}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"With $\lambda = 0.04 = \frac{1}{25}$ and $r_1 = 2$, $\mu = \frac{1}{25}\cdot\frac{4}{3}\pi\cdot 8 = \frac{32\pi}{75}$, "
            r"so $\mathbb{P}(D_{(1)} > 2) = e^{-32\pi/75}$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$e^{-32\pi/75}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v3)}."
        ),
    )

    # 4. Edge mode: d=2 annular band 1.5 < D_(2) <= 3.0
    def _ans_4() -> float:
        return _surv(2, 0.1, 2, 1.5) - _surv(2, 0.1, 2, 3.0)

    v4 = _ans_4()
    pb.add(
        4,
        bucket="edge_mode",
        mode_tags=["2D", "annular_band"],
        params={"d": 2, "lam": 0.1, "n": 2, "r_1": 1.5, "r_2": 3.0},
        question=(
            r"Cellular micro-antennas are deployed across a plane according to a homogeneous $2$-dimensional "
            r"spatial Poisson point process with intensity $\lambda = 0.1\text{ km}^{-2}$. Measuring Euclidean "
            r"distance from the origin, what is the exact probability that the $2$-nd nearest antenna lies "
            r"in the annular region $1.5 < D_{(2)} \le 3.0$ km?"
        ),
        answer_exact="(1 + 0.225 pi) e^{-0.225 pi} - (1 + 0.9 pi) e^{-0.9 pi}",
        compute_fn=_ans_4,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $D_{(2)}$ be the distance to the $2$-nd nearest antenna in $\mathbb{R}^2$. "
            r"We seek $\mathbb{P}(1.5 < D_{(2)} \le 3.0) = S_{D_{(2)}}(1.5) - S_{D_{(2)}}(3.0)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"$S_{D_{(2)}}(r) = \mathbb{P}(N(B_2(0, r)) \le 1) = (1 + \lambda \pi r^2) e^{-\lambda \pi r^2}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"At $r_1 = 1.5$, $\mu_1 = 0.1\pi(2.25) = 0.225\pi$. At $r_2 = 3.0$, $\mu_2 = 0.1\pi(9) = 0.9\pi$. Thus:"
            "\n"
            r"$$\mathbb{P}(1.5 < D_{(2)} \le 3.0) = (1 + 0.225\pi)e^{-0.225\pi} - (1 + 0.9\pi)e^{-0.9\pi}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$(1 + 0.225\pi)e^{-0.225\pi} - (1 + 0.9\pi)e^{-0.9\pi}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v4)}."
        ),
    )

    # 5. Trap: 1d_radius_vs_diameter (d=1, r_1=0, r_2=1.5 -> 2*lam*r)
    def _ans_5() -> float:
        return 1.0 - _surv(1, 0.4, 1, 1.5)

    v5 = _ans_5()
    pb.add(
        5,
        bucket="trap",
        trap_tag="1d_radius_vs_diameter",
        mode_tags=["1D"],
        params={"d": 1, "lam": 0.4, "n": 1, "r_1": 0.0, "r_2": 1.5},
        question=(
            r"Emergency phones are installed along a two-way straight railway track ($\mathbb{R}^1$) according "
            r"to a homogeneous $1$-dimensional Poisson point process with intensity $\lambda = 0.4\text{ km}^{-1}$. "
            r"Measuring distance in either direction from the origin $0$, what is the exact probability that the "
            r"nearest phone is within $1.5\text{ km}$ of the origin ($D_{(1)} \le 1.5$)?"
        ),
        answer_exact="1 - e^{-1.2}",
        compute_fn=_ans_5,
        working=(
            "**1. Setup & Random Variables**\n"
            r"In $d = 1$, being within distance $r = 1.5$ of the origin means lying in the interval $[-1.5, 1.5]$, "
            r"which has length $2r = 3.0\text{ km}$. We seek $\mathbb{P}(D_{(1)} \le 1.5)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"$\mathbb{P}(D_{(1)} \le r) = 1 - \mathbb{P}(N([-r, r]) = 0) = 1 - e^{-2\lambda r}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"With $\lambda = 0.4$ and $r_2 = 1.5$, $2\lambda r_2 = 2(0.4)(1.5) = 1.2$, so "
            r"$\mathbb{P}(D_{(1)} \le 1.5) = 1 - e^{-1.2}$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$1 - e^{-1.2}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v5)}."
        ),
    )

    # 6. Trap: nth_neighbor_vs_nearest (d=2, n=3, D_(3) <= 3.5)
    def _ans_6() -> float:
        return 1.0 - _surv(2, 0.08, 3, 3.5)

    v6 = _ans_6()
    pb.add(
        6,
        bucket="trap",
        trap_tag="nth_neighbor_vs_nearest",
        mode_tags=["2D"],
        params={"d": 2, "lam": 0.08, "n": 3, "r_1": 0.0, "r_2": 3.5},
        question=(
            r"Acoustic sensors are scattered in a flat desert according to a homogeneous $2$-dimensional spatial "
            r"Poisson point process with intensity $\lambda = 0.08\text{ km}^{-2}$. What is the exact probability "
            r"that at least $3$ sensors lie within $3.5\text{ km}$ of the origin (equivalently, the $3$-rd nearest "
            r"sensor satisfies $D_{(3)} \le 3.5$)?"
        ),
        answer_exact="1 - (1 + 0.98 pi + (0.98 pi)^2 / 2) e^{-0.98 pi}",
        compute_fn=_ans_6,
        working=(
            "**1. Setup & Random Variables**\n"
            r"We seek $\mathbb{P}(D_{(3)} \le 3.5) = 1 - \mathbb{P}(D_{(3)} > 3.5)$ in $\mathbb{R}^2$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"$\{D_{(3)} > r\} \iff \{N(B_2(0, r)) \le 2\}$, so "
            r"$\mathbb{P}(D_{(3)} \le r) = 1 - e^{-\mu}\left(1 + \mu + \frac{\mu^2}{2}\right)$ where $\mu = \lambda \pi r^2$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"With $\lambda = 0.08$ and $r_2 = 3.5$, $\mu = 0.08 \cdot \pi \cdot 12.25 = 0.98\pi$. Thus:"
            "\n"
            r"$$\mathbb{P}(D_{(3)} \le 3.5) = 1 - e^{-0.98\pi}\left(1 + 0.98\pi + \frac{(0.98\pi)^2}{2}\right).$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$1 - \left(1 + 0.98\pi + \frac{(0.98\pi)^2}{2}\right)e^{-0.98\pi}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v6)}."
        ),
    )

    # 7. Twin of 001: d=2, lam=0.04, n=1, r_1=4.0, r_2=None
    def _ans_7() -> float:
        return _surv(2, 0.04, 1, 4.0)

    v7 = _ans_7()
    pb.add(
        7,
        bucket="twin",
        twin_of="S08-G06-001",
        mode_tags=["2D"],
        params={"d": 2, "lam": 0.04, "n": 1, "r_1": 4.0, "r_2": None},
        question=(
            r"Micro-defects on a large silicon wafer follow a homogeneous $2$-dimensional spatial Poisson point "
            r"process with intensity $\lambda = 0.04\text{ mm}^{-2}$. Measuring Euclidean distance from a test "
            r"probe at the origin, what is the exact probability that the nearest defect is strictly farther than "
            r"$4\text{ mm}$ away?"
        ),
        answer_exact="e^{-0.64 pi}",
        compute_fn=_ans_7,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $D_{(1)}$ be the distance to the nearest defect in $\mathbb{R}^2$. We seek $\mathbb{P}(D_{(1)} > 4)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"$\mathbb{P}(D_{(1)} > r) = \mathbb{P}(N(B_2(0, r)) = 0) = e^{-\lambda \pi r^2}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"With $\lambda = 0.04$ and $r_1 = 4$, $\mu = 0.04 \cdot \pi \cdot 16 = 0.64\pi$, so "
            r"$\mathbb{P}(D_{(1)} > 4) = e^{-0.64\pi}$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$e^{-0.64\pi}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v7)}."
        ),
    )

    # 8. Twin of 005: d=1, lam=0.3, n=1, r_1=0, r_2=2.0
    def _ans_8() -> float:
        return 1.0 - _surv(1, 0.3, 1, 2.0)

    v8 = _ans_8()
    pb.add(
        8,
        bucket="twin",
        twin_of="S08-G06-005",
        mode_tags=["1D"],
        params={"d": 1, "lam": 0.3, "n": 1, "r_1": 0.0, "r_2": 2.0},
        question=(
            r"Rest stops along a straight transcontinental highway ($\mathbb{R}^1$) follow a homogeneous "
            r"$1$-dimensional spatial Poisson point process with intensity $\lambda = 0.3\text{ km}^{-1}$. "
            r"Measuring distance in either direction from kilometer $0$, what is the exact probability that "
            r"the nearest rest stop is at most $2\text{ km}$ away ($D_{(1)} \le 2$)?"
        ),
        answer_exact="1 - e^{-1.2}",
        compute_fn=_ans_8,
        working=(
            "**1. Setup & Random Variables**\n"
            r"In $d = 1$, $D_{(1)} \le 2$ means at least one rest stop lies in $[-2, 2]$ (length $2r = 4\text{ km}$)."
            "\n\n"
            "**2. Method & Formula**\n"
            r"$\mathbb{P}(D_{(1)} \le r) = 1 - e^{-2\lambda r}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"With $\lambda = 0.3$ and $r_2 = 2$, $2\lambda r_2 = 2(0.3)(2) = 1.2$, so "
            r"$\mathbb{P}(D_{(1)} \le 2) = 1 - e^{-1.2}$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$1 - e^{-1.2}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v8)}."
        ),
    )

    return pb.build_list()


if __name__ == "__main__":
    rows = build()
    print(f"Built {len(rows)} valid records for S08-G06.")
