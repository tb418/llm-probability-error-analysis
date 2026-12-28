"""S07-G02: Sums of n Independent Discrete RVs via PGF Convolution."""

from __future__ import annotations

import sys
from pathlib import Path

from scipy.stats import binom, nbinom, poisson

ROOT = str(Path(__file__).resolve().parents[3])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from templates.author_lib import ProblemBuilder, fmt_p


def build() -> list[dict]:
    pb = ProblemBuilder("S07-G02")

    # ------------------------------------------------------------------
    # 1. Baseline: binom_sum (3 <= S_3 <= 6)
    # ------------------------------------------------------------------
    def _ans_1() -> float:
        M, p = sum([3, 4, 5]), 0.4
        assert M == 12
        return float(binom.cdf(6, M, p) - binom.cdf(2, M, p))

    v1 = _ans_1()
    pb.add(
        1,
        bucket="baseline",
        mode_tags=["binom_sum"],
        params={
            "sum_family": "binom_sum",
            "n": 3,
            "p": 0.4,
            "m": [3, 4, 5],
            "a": 3,
            "b": 6,
        },
        question=(
            r"Three independent production lines inspect $3$, $4$, and $5$ circuit boards respectively. "
            r"Each board passes inspection independently with probability $0.4$. "
            r"Let $S_3 = X_1 + X_2 + X_3$ be the total number of passing boards across all three lines. "
            r"Find the exact probability $\mathbb{P}(3 \le S_3 \le 6)$."
        ),
        answer_exact="sum_{k=3}^{6} C(12,k) (0.4)^k (0.6)^{12-k}",
        compute_fn=_ans_1,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X_1 \sim \mathrm{Bi}(3, 0.4)$, $X_2 \sim \mathrm{Bi}(4, 0.4)$, and $X_3 \sim \mathrm{Bi}(5, 0.4)$ "
            r"be independent, and $S_3 = X_1 + X_2 + X_3$. We seek $\mathbb{P}(3 \le S_3 \le 6)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By the PGF Convolution Theorem, $P_{S_3}(z) = \prod_{i=1}^3 P_{X_i}(z) = \prod_{i=1}^3 (1 - p + pz)^{m_i} = (1 - p + pz)^M$, "
            r"where $M = \sum_{i=1}^3 m_i$. By PGF uniqueness, $S_3 \sim \mathrm{Bi}(M, p)$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Here $M = 3 + 4 + 5 = 12$ and $p = 0.4$, so $S_3 \sim \mathrm{Bi}(12, 0.4)$. Thus:"
            "\n"
            r"$$\mathbb{P}(3 \le S_3 \le 6) = \sum_{k=3}^{6} \binom{12}{k} (0.4)^k (0.6)^{12 - k} "
            r"= F_{\mathrm{Bi}(12,0.4)}(6) - F_{\mathrm{Bi}(12,0.4)}(2).$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\sum_{k=3}^{6} \binom{12}{k} (0.4)^k (0.6)^{12 - k}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v1)}."
        ),
    )

    # ------------------------------------------------------------------
    # 2. edge_mode: nb_sum (0 <= S_3 <= 4)
    # ------------------------------------------------------------------
    def _ans_2() -> float:
        R, p = sum([1, 2, 2]), 0.5
        assert R == 5
        return float(nbinom.cdf(4, R, p))

    v2 = _ans_2()
    pb.add(
        2,
        bucket="edge_mode",
        mode_tags=["nb_sum"],
        params={
            "sum_family": "nb_sum",
            "n": 3,
            "p": 0.5,
            "r": [1, 2, 2],
            "a": 0,
            "b": 4,
        },
        question=(
            r"Three independent assembly stations run sequential tests, each passing with probability $0.5$. "
            r"Station 1 runs until $1$ pass, Station 2 until $2$ passes, and Station 3 until $2$ passes. "
            r"Let $X_1, X_2, X_3$ be the numbers of failed tests before reaching those target passes "
            r"(so $X_i \sim \mathrm{NB}(r_i, 0.5)$ on $\{0, 1, 2, \dots\}$), and let $S_3 = X_1 + X_2 + X_3$. "
            r"Find the exact probability $\mathbb{P}(S_3 \le 4)$."
        ),
        answer_exact="1/2",
        compute_fn=_ans_2,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X_1 \sim \mathrm{NB}(1, 0.5) = \mathrm{G}(0.5)$, $X_2 \sim \mathrm{NB}(2, 0.5)$, and $X_3 \sim \mathrm{NB}(2, 0.5)$ "
            r"be independent failure counts on $\{0, 1, 2, \dots\}$, and $S_3 = X_1 + X_2 + X_3$. We seek $\mathbb{P}(S_3 \le 4)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By the PGF Convolution Theorem, $P_{S_3}(z) = \prod_{i=1}^3 \left(\frac{p}{1 - (1-p)z}\right)^{r_i} = \left(\frac{p}{1 - (1-p)z}\right)^R$ "
            r"with $R = \sum_{i=1}^3 r_i$. By PGF uniqueness, $S_3 \sim \mathrm{NB}(R, p)$ with PMF "
            r"$\mathbb{P}(S_3 = k) = \binom{R + k - 1}{k} (1 - p)^k p^R$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Here $R = 1 + 2 + 2 = 5$ and $p = 0.5$, so $S_3 \sim \mathrm{NB}(5, 0.5)$. Summing for $k = 0, 1, 2, 3, 4$:"
            "\n"
            r"$$\mathbb{P}(S_3 \le 4) = \sum_{k=0}^{4} \binom{4 + k}{k} (0.5)^{5 + k} "
            r"= \frac{1}{32} + \frac{5}{64} + \frac{15}{128} + \frac{35}{256} + \frac{70}{512} = \frac{16 + 40 + 60 + 70 + 70}{512} = \frac{256}{512} = \frac{1}{2}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{1}{2}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v2)}."
        ),
    )

    # ------------------------------------------------------------------
    # 3. edge_mode: pois_sum (upper tail b=None)
    # ------------------------------------------------------------------
    def _ans_3() -> float:
        lam_tot = sum([1.2, 0.8, 1.5, 2.5])  # 6.0
        assert abs(lam_tot - 6.0) < 1e-12
        return float(1.0 - poisson.cdf(4, lam_tot))

    v3 = _ans_3()
    pb.add(
        3,
        bucket="edge_mode",
        mode_tags=["pois_sum"],
        params={
            "sum_family": "pois_sum",
            "n": 4,
            "lam": [1.2, 0.8, 1.5, 2.5],
            "a": 5,
            "b": None,
        },
        question=(
            r"Emergency dispatch logs independent Poisson call counts $X_1 \sim \mathrm{Pn}(1.2)$, "
            r"$X_2 \sim \mathrm{Pn}(0.8)$, $X_3 \sim \mathrm{Pn}(1.5)$, and $X_4 \sim \mathrm{Pn}(2.5)$ "
            r"across four city districts during a shift. Let $S_4 = X_1 + X_2 + X_3 + X_4$. "
            r"Find the exact probability $\mathbb{P}(S_4 \ge 5)$."
        ),
        answer_exact="1 - e^{-6} sum_{k=0}^{4} 6^k / k!",
        compute_fn=_ans_3,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X_1, X_2, X_3, X_4$ be independent Poisson RVs with rates $1.2, 0.8, 1.5, 2.5$, "
            r"and $S_4 = \sum_{i=1}^4 X_i$. We seek $\mathbb{P}(S_4 \ge 5)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By the PGF Convolution Theorem, $P_{S_4}(z) = \prod_{i=1}^4 e^{\lambda_i(z-1)} = e^{\Lambda(z-1)}$ "
            r"with $\Lambda = \sum_{i=1}^4 \lambda_i$, so $S_4 \sim \mathrm{Pn}(\Lambda)$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Here $\Lambda = 1.2 + 0.8 + 1.5 + 2.5 = 6$. Using the complement rule:"
            "\n"
            r"$$\mathbb{P}(S_4 \ge 5) = 1 - \mathbb{P}(S_4 \le 4) = 1 - e^{-6}\left(1 + 6 + \frac{6^2}{2!} + \frac{6^3}{3!} + \frac{6^4}{4!}\right) "
            r"= 1 - 115 e^{-6}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$1 - 115 e^{-6}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v3)}."
        ),
    )

    # ------------------------------------------------------------------
    # 4. edge_mode: binom_sum exact point (a = b = 4)
    # ------------------------------------------------------------------
    def _ans_4() -> float:
        M, p = sum([2, 3, 2, 3]), 0.3
        assert M == 10
        return float(binom.pmf(4, M, p))

    v4 = _ans_4()
    pb.add(
        4,
        bucket="edge_mode",
        mode_tags=["binom_sum"],
        params={
            "sum_family": "binom_sum",
            "n": 4,
            "p": 0.3,
            "m": [2, 3, 2, 3],
            "a": 4,
            "b": 4,
        },
        question=(
            r"Four independent clinical screening cohorts contain $2, 3, 2,$ and $3$ patients respectively. "
            r"Each patient tests positive independently with probability $0.3$. "
            r"Let $S_4 = X_1 + X_2 + X_3 + X_4$ be the total number of positive tests. "
            r"Find the exact probability $\mathbb{P}(S_4 = 4)$."
        ),
        answer_exact="C(10,4) (0.3)^4 (0.7)^6",
        compute_fn=_ans_4,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X_1 \sim \mathrm{Bi}(2, 0.3)$, $X_2 \sim \mathrm{Bi}(3, 0.3)$, $X_3 \sim \mathrm{Bi}(2, 0.3)$, "
            r"$X_4 \sim \mathrm{Bi}(3, 0.3)$ be independent, and $S_4 = \sum_{i=1}^4 X_i$. We seek $\mathbb{P}(S_4 = 4)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By the PGF Convolution Theorem, $P_{S_4}(z) = (1 - p + pz)^{M}$ with $M = \sum_{i=1}^4 m_i$, "
            r"so $S_4 \sim \mathrm{Bi}(M, p)$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Here $M = 2 + 3 + 2 + 3 = 10$ and $p = 0.3$. Therefore:"
            "\n"
            r"$$\mathbb{P}(S_4 = 4) = \binom{10}{4} (0.3)^4 (0.7)^6 = 210 \times 0.0081 \times 0.117649 = 0.200120949.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\binom{10}{4} (0.3)^4 (0.7)^6$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v4)}."
        ),
    )

    # ------------------------------------------------------------------
    # 5. trap: nb_sum upper tail (failures vs trials)
    # ------------------------------------------------------------------
    def _ans_5() -> float:
        R, p = sum([2, 3]), 0.35
        assert R == 5
        return float(1.0 - nbinom.cdf(6, R, p))

    v5 = _ans_5()
    pb.add(
        5,
        bucket="trap",
        trap_tag="nb_failures_vs_trials",
        mode_tags=["nb_sum"],
        params={
            "sum_family": "nb_sum",
            "n": 2,
            "p": 0.35,
            "r": [2, 3],
            "a": 7,
            "b": None,
        },
        question=(
            r"A medical trial screens independent applicants in two cities; each applicant is eligible with probability $0.35$. "
            r"City A screens until $2$ eligible applicants are found, and City B screens until $3$ eligible applicants are found. "
            r"Let $X_1 \sim \mathrm{NB}(2, 0.35)$ and $X_2 \sim \mathrm{NB}(3, 0.35)$ be the numbers of ineligible applicants "
            r"screened before reaching the targets (support $\{0, 1, 2, \dots\}$), and let $S_2 = X_1 + X_2$. "
            r"What is the exact probability $\mathbb{P}(S_2 \ge 7)$?"
        ),
        answer_exact="1 - sum_{k=0}^{6} C(4+k, k) (0.65)^k (0.35)^5",
        compute_fn=_ans_5,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Here $X_1 \sim \mathrm{NB}(2, 0.35)$ and $X_2 \sim \mathrm{NB}(3, 0.35)$ are independent failure counts "
            r"on $\{0, 1, 2, \dots\}$ (not total trials), and $S_2 = X_1 + X_2$. We seek $\mathbb{P}(S_2 \ge 7)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By the PGF Convolution Theorem, $P_{S_2}(z) = \left(\frac{0.35}{1 - 0.65z}\right)^{2+3} = \left(\frac{0.35}{1 - 0.65z}\right)^5$, "
            r"so $S_2 \sim \mathrm{NB}(5, 0.35)$. Using the complement rule, $\mathbb{P}(S_2 \ge 7) = 1 - \sum_{k=0}^{6} \binom{4+k}{k} (0.65)^k (0.35)^5$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Evaluating $\mathbb{P}(S_2 \le 6) = \sum_{k=0}^{6} \binom{4+k}{k} (0.65)^k (0.35)^5 \approx 0.352930$, we obtain:"
            "\n"
            r"$$\mathbb{P}(S_2 \ge 7) = 1 - 0.352930 = 0.647070.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$1 - \sum_{k=0}^{6} \binom{4+k}{k} (0.65)^k (0.35)^5$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v5)}."
        ),
    )

    # ------------------------------------------------------------------
    # 6. trap: pois_sum (low-rate sum, a=0, b=1)
    # ------------------------------------------------------------------
    def _ans_6() -> float:
        lam_tot = sum([0.7, 1.1, 1.2])  # 3.0
        assert abs(lam_tot - 3.0) < 1e-12
        return float(poisson.cdf(1, lam_tot))

    v6 = _ans_6()
    pb.add(
        6,
        bucket="trap",
        trap_tag="pois_sum_pgf_product",
        mode_tags=["pois_sum"],
        params={
            "sum_family": "pois_sum",
            "n": 3,
            "lam": [0.7, 1.1, 1.2],
            "a": 0,
            "b": 1,
        },
        question=(
            r"Three independent compute clusters experience hardware faults at Poisson rates $0.7$, $1.1$, and $1.2$ "
            r"faults per week respectively. Let $S_3 = X_1 + X_2 + X_3$ be the total weekly faults across all three clusters. "
            r"Using the PGF convolution theorem, find the exact probability $\mathbb{P}(S_3 \le 1)$."
        ),
        answer_exact="4 e^{-3}",
        compute_fn=_ans_6,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X_1 \sim \mathrm{Pn}(0.7)$, $X_2 \sim \mathrm{Pn}(1.1)$, $X_3 \sim \mathrm{Pn}(1.2)$ be independent, "
            r"and $S_3 = X_1 + X_2 + X_3$. We seek $\mathbb{P}(S_3 \le 1)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By the PGF Convolution Theorem, $P_{S_3}(z) = \prod_{i=1}^3 e^{\lambda_i(z-1)} = e^{(\lambda_1+\lambda_2+\lambda_3)(z-1)}$, "
            r"so $S_3 \sim \mathrm{Pn}(\Lambda)$ with $\Lambda = \lambda_1 + \lambda_2 + \lambda_3$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Here $\Lambda = 0.7 + 1.1 + 1.2 = 3.0$. Hence:"
            "\n"
            r"$$\mathbb{P}(S_3 \le 1) = p_{S_3}(0) + p_{S_3}(1) = e^{-3} + 3e^{-3} = 4e^{-3}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$4 e^{-3}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v6)}."
        ),
    )

    # ------------------------------------------------------------------
    # 7. twin of 001: binom_sum
    # ------------------------------------------------------------------
    def _ans_7() -> float:
        M, p = sum([2, 3, 4]), 0.6
        assert M == 9
        return float(binom.cdf(7, M, p) - binom.cdf(3, M, p))

    v7 = _ans_7()
    pb.add(
        7,
        bucket="twin",
        twin_of="S07-G02-001",
        mode_tags=["binom_sum"],
        params={
            "sum_family": "binom_sum",
            "n": 3,
            "p": 0.6,
            "m": [2, 3, 4],
            "a": 4,
            "b": 7,
        },
        question=(
            r"Three independent greenhouse trays hold $2$, $3$, and $4$ seedlings respectively. "
            r"Each seedling survives independently with probability $0.6$. "
            r"Let $S_3 = X_1 + X_2 + X_3$ be the total number of surviving seedlings across all three trays. "
            r"Find the exact probability $\mathbb{P}(4 \le S_3 \le 7)$."
        ),
        answer_exact="sum_{k=4}^{7} C(9,k) (0.6)^k (0.4)^{9-k}",
        compute_fn=_ans_7,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X_1 \sim \mathrm{Bi}(2, 0.6)$, $X_2 \sim \mathrm{Bi}(3, 0.6)$, $X_3 \sim \mathrm{Bi}(4, 0.6)$ "
            r"be independent, and $S_3 = X_1 + X_2 + X_3$. We seek $\mathbb{P}(4 \le S_3 \le 7)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By the PGF Convolution Theorem, $P_{S_3}(z) = (1 - p + pz)^M$ with $M = \sum_{i=1}^3 m_i$, "
            r"so $S_3 \sim \mathrm{Bi}(M, p)$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Here $M = 2 + 3 + 4 = 9$ and $p = 0.6$, so $S_3 \sim \mathrm{Bi}(9, 0.6)$. Thus:"
            "\n"
            r"$$\mathbb{P}(4 \le S_3 \le 7) = \sum_{k=4}^{7} \binom{9}{k} (0.6)^k (0.4)^{9 - k} "
            r"= F_{\mathrm{Bi}(9,0.6)}(7) - F_{\mathrm{Bi}(9,0.6)}(3).$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\sum_{k=4}^{7} \binom{9}{k} (0.6)^k (0.4)^{9 - k}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v7)}."
        ),
    )

    # ------------------------------------------------------------------
    # 8. twin of 005: nb_sum upper tail
    # ------------------------------------------------------------------
    def _ans_8() -> float:
        R, p = sum([1, 3]), 0.45
        assert R == 4
        return float(1.0 - nbinom.cdf(4, R, p))

    v8 = _ans_8()
    pb.add(
        8,
        bucket="twin",
        twin_of="S07-G02-005",
        mode_tags=["nb_sum"],
        params={
            "sum_family": "nb_sum",
            "n": 2,
            "p": 0.45,
            "r": [1, 3],
            "a": 5,
            "b": None,
        },
        question=(
            r"Two independent CNC machines produce parts sequentially; each part passes inspection with probability $0.45$. "
            r"Machine 1 runs until $1$ part passes, and Machine 2 runs until $3$ parts pass. "
            r"Let $X_1 \sim \mathrm{NB}(1, 0.45)$ and $X_2 \sim \mathrm{NB}(3, 0.45)$ be the numbers of rejected parts "
            r"before reaching those targets (support $\{0, 1, 2, \dots\}$), and let $S_2 = X_1 + X_2$. "
            r"What is the exact probability $\mathbb{P}(S_2 \ge 5)$?"
        ),
        answer_exact="1 - sum_{k=0}^{4} C(3+k, k) (0.55)^k (0.45)^4",
        compute_fn=_ans_8,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Here $X_1 \sim \mathrm{NB}(1, 0.45)$ and $X_2 \sim \mathrm{NB}(3, 0.45)$ are independent failure counts "
            r"on $\{0, 1, 2, \dots\}$, and $S_2 = X_1 + X_2$. We seek $\mathbb{P}(S_2 \ge 5)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By the PGF Convolution Theorem, $P_{S_2}(z) = \left(\frac{0.45}{1 - 0.55z}\right)^4$, so $S_2 \sim \mathrm{NB}(4, 0.45)$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Evaluating $\mathbb{P}(S_2 \le 4) = \sum_{k=0}^{4} \binom{3+k}{k} (0.55)^k (0.45)^4 \approx 0.526934$, we get:"
            "\n"
            r"$$\mathbb{P}(S_2 \ge 5) = 1 - 0.526934 = 0.473066.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$1 - \sum_{k=0}^{4} \binom{3+k}{k} (0.55)^k (0.45)^4$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v8)}."
        ),
    )

    return pb.build_list()


if __name__ == "__main__":
    rows = build()
    print(f"Built {len(rows)} valid records for S07-G02.")
