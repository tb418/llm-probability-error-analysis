"""S07-G05: Conditional Distribution of Independent Poissons Given Total Sum."""

from __future__ import annotations

import sys
from pathlib import Path

from scipy.stats import binom, poisson

ROOT = str(Path(__file__).resolve().parents[3])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from templates.author_lib import ProblemBuilder, fmt_p


def build() -> list[dict]:
    pb = ProblemBuilder("S07-G05")

    # ------------------------------------------------------------------
    # 1. Baseline: k=3, J=[2], 2 <= S_J <= 4 given T=6
    # ------------------------------------------------------------------
    def _ans_1() -> float:
        lam = [2.0, 3.0, 1.0]
        lam_tot = sum(lam)
        assert poisson.pmf(6, lam_tot) >= 0.04
        q = 3.0 / lam_tot  # 0.5
        return float(binom.cdf(4, 6, q) - binom.cdf(1, 6, q))

    v1 = _ans_1()
    pb.add(
        1,
        bucket="baseline",
        mode_tags=["conditional_poisson"],
        params={
            "k": 3,
            "lam": [2.0, 3.0, 1.0],
            "j_indices": [2],
            "t": 6,
            "a": 2,
            "b": 4,
        },
        question=(
            r"Three independent sensors record particle detections over one minute with Poisson counts "
            r"$X_1 \sim \mathrm{Pn}(2)$, $X_2 \sim \mathrm{Pn}(3)$, and $X_3 \sim \mathrm{Pn}(1)$. "
            r"Given that the total number of detections across all three sensors is $X_1 + X_2 + X_3 = 6$, "
            r"find the exact conditional probability $\mathbb{P}(2 \le X_2 \le 4 \mid X_1 + X_2 + X_3 = 6)$."
        ),
        answer_exact="25/32",
        compute_fn=_ans_1,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X_1 \sim \mathrm{Pn}(2)$, $X_2 \sim \mathrm{Pn}(3)$, $X_3 \sim \mathrm{Pn}(1)$ be independent, "
            r"$T = X_1 + X_2 + X_3$, and $S_J = X_2$ ($J = \{2\}$). We seek $\mathbb{P}(2 \le X_2 \le 4 \mid T = 6)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By the PGF Convolution Theorem, $T \sim \mathrm{Pn}(\Lambda)$ where $\Lambda = \sum_{i=1}^3 \lambda_i$, "
            r"and $S_J \mid \{T = t\} \sim \mathrm{Bi}(t, q)$ with $q = \frac{\Lambda_J}{\Lambda}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Here $\Lambda = 2 + 3 + 1 = 6$, $\Lambda_J = 3$, so $q = \frac{3}{6} = \frac{1}{2}$, and $X_2 \mid \{T = 6\} \sim \mathrm{Bi}(6, 0.5)$. "
            r"Summing for $y = 2, 3, 4$:"
            "\n"
            r"$$\mathbb{P}(2 \le X_2 \le 4 \mid T = 6) = \frac{\binom{6}{2} + \binom{6}{3} + \binom{6}{4}}{2^6} = \frac{15 + 20 + 15}{64} = \frac{50}{64} = \frac{25}{32}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{25}{32}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v1)}."
        ),
    )

    # ------------------------------------------------------------------
    # 2. edge_mode: k=4, J=[1, 3], S_J <= 2 given T=8
    # ------------------------------------------------------------------
    def _ans_2() -> float:
        lam = [1.5, 2.5, 1.0, 3.0]
        lam_tot = sum(lam)  # 8.0
        assert poisson.pmf(8, lam_tot) >= 0.04
        q = (1.5 + 1.0) / lam_tot  # 2.5 / 8 = 0.3125
        return float(binom.cdf(2, 8, q))

    v2 = _ans_2()
    pb.add(
        2,
        bucket="edge_mode",
        mode_tags=["conditional_poisson"],
        params={
            "k": 4,
            "lam": [1.5, 2.5, 1.0, 3.0],
            "j_indices": [1, 3],
            "t": 8,
            "a": 0,
            "b": 2,
        },
        question=(
            r"Four independent regional support queues receive hourly tickets $X_1 \sim \mathrm{Pn}(1.5)$, "
            r"$X_2 \sim \mathrm{Pn}(2.5)$, $X_3 \sim \mathrm{Pn}(1.0)$, and $X_4 \sim \mathrm{Pn}(3.0)$. "
            r"Given that the combined total is $T = X_1 + X_2 + X_3 + X_4 = 8$, "
            r"find the exact conditional probability $\mathbb{P}(X_1 + X_3 \le 2 \mid T = 8)$."
        ),
        answer_exact="sum_{y=0}^{2} C(8,y) (5/16)^y (11/16)^{8-y}",
        compute_fn=_ans_2,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X_1, X_2, X_3, X_4$ be independent Poisson RVs with rates $1.5, 2.5, 1.0, 3.0$, "
            r"$S_J = X_1 + X_3$, and $T = \sum_{i=1}^4 X_i$. We seek $\mathbb{P}(S_J \le 2 \mid T = 8)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Since $S_J \sim \mathrm{Pn}(\Lambda_J)$ and $T - S_J \sim \mathrm{Pn}(\Lambda_{J^c})$ are independent, "
            r"$S_J \mid \{T = t\} \sim \mathrm{Bi}(t, \Lambda_J / \Lambda)$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Here $\Lambda = 1.5 + 2.5 + 1.0 + 3.0 = 8.0$ and $\Lambda_J = 1.5 + 1.0 = 2.5$, so $q = \frac{2.5}{8.0} = \frac{5}{16} = 0.3125$. "
            r"Thus $S_J \mid \{T = 8\} \sim \mathrm{Bi}(8, 5/16)$, and:"
            "\n"
            r"$$\mathbb{P}(S_J \le 2 \mid T = 8) = \sum_{y=0}^{2} \binom{8}{y} \left(\frac{5}{16}\right)^y \left(\frac{11}{16}\right)^{8-y} \approx 0.525692.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\sum_{y=0}^{2} \binom{8}{y} \left(\frac{5}{16}\right)^y \left(\frac{11}{16}\right)^{8-y}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v2)}."
        ),
    )

    # ------------------------------------------------------------------
    # 3. trap: k=3, J=[1], S_J >= 2 given T=5 (b=None -> t)
    # ------------------------------------------------------------------
    def _ans_3() -> float:
        lam = [1.0, 2.0, 2.0]
        lam_tot = sum(lam)  # 5.0
        assert poisson.pmf(5, lam_tot) >= 0.04
        q = 1.0 / lam_tot  # 0.2
        return float(1.0 - binom.cdf(1, 5, q))

    v3 = _ans_3()
    pb.add(
        3,
        bucket="trap",
        trap_tag="conditional_poisson_binomial_vs_poisson",
        mode_tags=["conditional_poisson"],
        params={
            "k": 3,
            "lam": [1.0, 2.0, 2.0],
            "j_indices": [1],
            "t": 5,
            "a": 2,
            "b": None,
        },
        question=(
            r"Website visits arrive independently from three channels as $X_1 \sim \mathrm{Pn}(1)$, "
            r"$X_2 \sim \mathrm{Pn}(2)$, and $X_3 \sim \mathrm{Pn}(2)$ per minute. "
            r"Given that the total number of visits in a minute is $X_1 + X_2 + X_3 = 5$, "
            r"find the exact conditional probability $\mathbb{P}(X_1 \ge 2 \mid X_1 + X_2 + X_3 = 5)$."
        ),
        answer_exact="1 - (0.8)^5 - 5(0.2)(0.8)^4 = 0.26272",
        compute_fn=_ans_3,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X_1 \sim \mathrm{Pn}(1)$, $X_2 \sim \mathrm{Pn}(2)$, $X_3 \sim \mathrm{Pn}(2)$ be independent, "
            r"and $T = X_1 + X_2 + X_3$. We seek $\mathbb{P}(X_1 \ge 2 \mid T = 5)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Conditioned on $T = t$, $X_1 \mid \{T = t\} \sim \mathrm{Bi}(t, \lambda_1 / \Lambda)$ "
            r"(not $\mathrm{Pn}(\lambda_1)$)."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Here $\Lambda = 1 + 2 + 2 = 5$ and $q = 1/5 = 0.2$, so $X_1 \mid \{T = 5\} \sim \mathrm{Bi}(5, 0.2)$. "
            r"Using the complement rule:"
            "\n"
            r"$$\mathbb{P}(X_1 \ge 2 \mid T = 5) = 1 - (0.8)^5 - 5(0.2)(0.8)^4 = 1 - 0.32768 - 0.40960 = 0.26272.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{821}{3125}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v3)}."
        ),
    )

    # ------------------------------------------------------------------
    # 4. trap: k=3, J=[1, 2], exact point S_J = 4 given T=7
    # ------------------------------------------------------------------
    def _ans_4() -> float:
        lam = [2.0, 2.0, 4.0]
        lam_tot = sum(lam)  # 8.0
        assert poisson.pmf(7, lam_tot) >= 0.04
        q = (2.0 + 2.0) / lam_tot  # 0.5
        return float(binom.pmf(4, 7, q))

    v4 = _ans_4()
    pb.add(
        4,
        bucket="trap",
        trap_tag="subset_sum_conditioning",
        mode_tags=["conditional_poisson"],
        params={
            "k": 3,
            "lam": [2.0, 2.0, 4.0],
            "j_indices": [1, 2],
            "t": 7,
            "a": 4,
            "b": 4,
        },
        question=(
            r"Three independent Geiger counters record counts $X_1 \sim \mathrm{Pn}(2)$, $X_2 \sim \mathrm{Pn}(2)$, "
            r"and $X_3 \sim \mathrm{Pn}(4)$ in a second. Given that the combined count is $X_1 + X_2 + X_3 = 7$, "
            r"find the exact conditional probability $\mathbb{P}(X_1 + X_2 = 4 \mid X_1 + X_2 + X_3 = 7)$."
        ),
        answer_exact="35/128",
        compute_fn=_ans_4,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $S_J = X_1 + X_2$ ($J = \{1, 2\}$) and $T = X_1 + X_2 + X_3$. We seek $\mathbb{P}(S_J = 4 \mid T = 7)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Since $S_J \sim \mathrm{Pn}(\Lambda_J)$ and $X_3 \sim \mathrm{Pn}(\lambda_3)$ are independent, "
            r"$S_J \mid \{T = t\} \sim \mathrm{Bi}(t, \Lambda_J / \Lambda)$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Here $\Lambda = 2 + 2 + 4 = 8$ and $\Lambda_J = 2 + 2 = 4$, so $q = 4/8 = 0.5$ and $S_J \mid \{T = 7\} \sim \mathrm{Bi}(7, 0.5)$. Thus:"
            "\n"
            r"$$\mathbb{P}(X_1 + X_2 = 4 \mid T = 7) = \binom{7}{4} (0.5)^7 = \frac{35}{128}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{35}{128}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v4)}."
        ),
    )

    # ------------------------------------------------------------------
    # 5. twin of 001: k=3, J=[1, 3], 2 <= S_J <= 4 given T=5
    # ------------------------------------------------------------------
    def _ans_5() -> float:
        lam = [1.5, 3.0, 1.5]
        lam_tot = sum(lam)  # 6.0
        assert poisson.pmf(5, lam_tot) >= 0.04
        q = (1.5 + 1.5) / lam_tot  # 0.5
        return float(binom.cdf(4, 5, q) - binom.cdf(1, 5, q))

    v5 = _ans_5()
    pb.add(
        5,
        bucket="twin",
        twin_of="S07-G05-001",
        mode_tags=["conditional_poisson"],
        params={
            "k": 3,
            "lam": [1.5, 3.0, 1.5],
            "j_indices": [1, 3],
            "t": 5,
            "a": 2,
            "b": 4,
        },
        question=(
            r"Three independent tollbooths log vehicle arrivals over an interval as $X_1 \sim \mathrm{Pn}(1.5)$, "
            r"$X_2 \sim \mathrm{Pn}(3.0)$, and $X_3 \sim \mathrm{Pn}(1.5)$. "
            r"Given that the total number of arrivals is $X_1 + X_2 + X_3 = 5$, "
            r"find the exact conditional probability $\mathbb{P}(2 \le X_1 + X_3 \le 4 \mid X_1 + X_2 + X_3 = 5)$."
        ),
        answer_exact="25/32",
        compute_fn=_ans_5,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $S_J = X_1 + X_3$ ($J = \{1, 3\}$) and $T = X_1 + X_2 + X_3$. We seek $\mathbb{P}(2 \le S_J \le 4 \mid T = 5)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Conditioned on $T = t$, $S_J \mid \{T = t\} \sim \mathrm{Bi}(t, \Lambda_J / \Lambda)$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Here $\Lambda = 1.5 + 3.0 + 1.5 = 6.0$ and $\Lambda_J = 1.5 + 1.5 = 3.0$, so $q = 3/6 = 0.5$ and "
            r"$S_J \mid \{T = 5\} \sim \mathrm{Bi}(5, 0.5)$. Summing for $y = 2, 3, 4$:"
            "\n"
            r"$$\mathbb{P}(2 \le S_J \le 4 \mid T = 5) = \frac{\binom{5}{2} + \binom{5}{3} + \binom{5}{4}}{2^5} = \frac{10 + 10 + 5}{32} = \frac{25}{32}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{25}{32}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v5)}."
        ),
    )

    return pb.build_list()


if __name__ == "__main__":
    rows = build()
    print(f"Built {len(rows)} valid records for S07-G05.")
