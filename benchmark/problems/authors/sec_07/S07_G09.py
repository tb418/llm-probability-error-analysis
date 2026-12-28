"""S07-G09: Central Limit Theorem for Renewal / Geometric-Sum Thresholds."""

from __future__ import annotations

import math
import sys
from pathlib import Path

from scipy.stats import nbinom, norm

ROOT = str(Path(__file__).resolve().parents[3])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from templates.author_lib import ProblemBuilder, fmt_p


def _renewal_clt(p_a: float, m: int, k_1: int, k_2: int | None) -> float:
    p_b = 1.0 - p_a
    mu = p_a / p_b
    var = p_a / (p_b ** 2)
    mu_s = m * mu
    sd_s = math.sqrt(m * var)
    hi = 1.0 if k_2 is None else float(norm.cdf((k_2 - mu_s) / sd_s))
    lo = float(norm.cdf((k_1 - mu_s) / sd_s))
    return float(hi - lo)


def _renewal_exact(p_a: float, m: int, k_1: int, k_2: int | None) -> float:
    p_b = 1.0 - p_a
    hi = 1.0 if k_2 is None else float(nbinom.cdf(k_2, m, p_b))
    lo = 0.0 if k_1 == 0 else float(nbinom.cdf(k_1 - 1, m, p_b))
    return float(hi - lo)


def build() -> list[dict]:
    pb = ProblemBuilder("S07-G09")

    # ------------------------------------------------------------------
    # 1. Baseline: p_a=0.5, m=100, S_100 >= 90
    # ------------------------------------------------------------------
    def _ans_1() -> float:
        return _renewal_clt(0.5, 100, 90, None)

    def _true_1() -> float:
        return _renewal_exact(0.5, 100, 90, None)

    v1, t1 = _ans_1(), _true_1()
    pb.add(
        1,
        bucket="baseline",
        mode_tags=["renewal_clt"],
        params={
            "p_a": 0.5,
            "m": 100,
            "k_1": 90,
            "k_2": None,
        },
        question=(
            r"A fair coin is tossed repeatedly in independent trials. Let $S_{100}$ be the number of heads "
            r"observed before the $100$th tail occurs. "
            r"Using the Central Limit Theorem (without continuity correction), approximate the probability that "
            r"$S_{100} \ge 90$."
        ),
        answer_exact="1 - Phi(-10 / sqrt(200)) = Phi(1 / sqrt(2))",
        compute_fn=_ans_1,
        true_compute_fn=_true_1,
        approx_tol=0.02,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Decompose $S_{100} = \sum_{i=1}^{100} X_i$, where $X_i \stackrel{\text{i.i.d.}}{\sim} \mathrm{G}(0.5)$ "
            r"is the number of heads between the $(i-1)$-th and $i$-th tails (support $\{0, 1, 2, \dots\}$). "
            r"We approximate $\mathbb{P}(S_{100} \ge 90)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"For $X_i \sim \mathrm{G}(p_B)$ with $p_B = 1 - p_A$, $\mu = \frac{p_A}{p_B}$ and $\sigma^2 = \frac{p_A}{p_B^2}$. "
            r"By the CLT (without continuity correction), $S_m \stackrel{d}{\approx} \mathrm{N}(m\mu, m\sigma^2)$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Here $p_A = p_B = 0.5$, so $\mu = 1$ and $\sigma^2 = 2$. Thus $\mathbb{E}[S_{100}] = 100$ "
            r"and $\mathrm{SD}(S_{100}) = \sqrt{100 \times 2} = \sqrt{200} \approx 14.142136$. Standardizing:"
            "\n"
            r"$$\mathbb{P}(S_{100} \ge 90) \approx 1 - \Phi\!\left(\frac{90 - 100}{\sqrt{200}}\right) = \Phi\!\left(\frac{1}{\sqrt{2}}\right) = \Phi(0.707107).$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"Uncorrected CLT approximation: $\Phi(1/\sqrt{2})$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v1)} (exact Negative Binomial probability: ${t1:.6f}$)."
        ),
    )

    # ------------------------------------------------------------------
    # 2. edge_mode: two-sided window 65 <= S_120 <= 95, p_a=0.4
    # ------------------------------------------------------------------
    def _ans_2() -> float:
        return _renewal_clt(0.4, 120, 65, 95)

    def _true_2() -> float:
        return _renewal_exact(0.4, 120, 65, 95)

    v2, t2 = _ans_2(), _true_2()
    pb.add(
        2,
        bucket="edge_mode",
        mode_tags=["renewal_clt"],
        params={
            "p_a": 0.4,
            "m": 120,
            "k_1": 65,
            "k_2": 95,
        },
        question=(
            r"In an automated production stream, each item independently passes inspection with probability $0.4$ "
            r"and fails with probability $0.6$. Let $S_{120}$ be the number of passing items produced before the $120$th failure occurs. "
            r"Using the Central Limit Theorem (without continuity correction), approximate the probability that "
            r"$65 \le S_{120} \le 95$."
        ),
        answer_exact="Phi(15 / sqrt(400/3)) - Phi(-15 / sqrt(400/3))",
        compute_fn=_ans_2,
        true_compute_fn=_true_2,
        approx_tol=0.02,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $S_{120} = \sum_{i=1}^{120} X_i$, where $X_i \stackrel{\text{i.i.d.}}{\sim} \mathrm{G}(0.6)$ counts passing items "
            r"between consecutive failures. We approximate $\mathbb{P}(65 \le S_{120} \le 95)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"With $p_A = 0.4$ and $p_B = 0.6$, $\mu = \frac{p_A}{p_B}$ and $\sigma^2 = \frac{p_A}{p_B^2}$. "
            r"By the CLT, $S_m \stackrel{d}{\approx} \mathrm{N}(m\mu, m\sigma^2)$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Here $\mu = \frac{0.4}{0.6} = \frac{2}{3}$ and $\sigma^2 = \frac{0.4}{0.36} = \frac{10}{9}$. "
            r"Thus $\mathbb{E}[S_{120}] = 120 \cdot \frac{2}{3} = 80$ and $\mathrm{SD}(S_{120}) = \sqrt{120 \cdot \frac{10}{9}} = \frac{20}{\sqrt{3}} \approx 11.547005$. "
            r"Standardizing:"
            "\n"
            r"$$\mathbb{P}(65 \le S_{120} \le 95) \approx \Phi\!\left(\frac{95 - 80}{20/\sqrt{3}}\right) - \Phi\!\left(\frac{65 - 80}{20/\sqrt{3}}\right) "
            r"= 2\Phi(1.299038) - 1.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"Uncorrected CLT approximation: $2\Phi\!\left(\frac{3\sqrt{3}}{4}\right) - 1$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v2)} (exact Negative Binomial probability: ${t2:.6f}$)."
        ),
    )

    # ------------------------------------------------------------------
    # 3. trap: p_a=0.6, m=100, S_100 <= 135 (variance formula p_A / p_B^2)
    # ------------------------------------------------------------------
    def _ans_3() -> float:
        return _renewal_clt(0.6, 100, 0, 135)

    def _true_3() -> float:
        return _renewal_exact(0.6, 100, 0, 135)

    v3, t3 = _ans_3(), _true_3()
    pb.add(
        3,
        bucket="trap",
        trap_tag="geom_renewal_variance_formula",
        mode_tags=["renewal_clt"],
        params={
            "p_a": 0.6,
            "m": 100,
            "k_1": 0,
            "k_2": 135,
        },
        question=(
            r"A web server handles independent requests; each request succeeds with probability $0.6$ and times out with probability $0.4$. "
            r"Let $S_{100}$ be the number of successful requests served before the $100$th timeout occurs. "
            r"Using the Central Limit Theorem (without continuity correction), approximate the probability that "
            r"$S_{100} \le 135$."
        ),
        answer_exact="Phi(-15 / sqrt(375))",
        compute_fn=_ans_3,
        true_compute_fn=_true_3,
        approx_tol=0.02,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $S_{100} = \sum_{i=1}^{100} X_i$, where $X_i \stackrel{\text{i.i.d.}}{\sim} \mathrm{G}(0.4)$ counts successes "
            r"between consecutive timeouts. We approximate $\mathbb{P}(S_{100} \le 135)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"For $X_i \sim \mathrm{G}(p_B)$ with $p_B = 1 - p_A = 0.4$, $\mu = \frac{p_A}{p_B}$ and $\sigma^2 = \frac{p_A}{p_B^2}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Here $\mu = \frac{0.6}{0.4} = 1.5$ and $\sigma^2 = \frac{0.6}{0.4^2} = 3.75$ (not $0.6 \times 0.4$). "
            r"Thus $\mathbb{E}[S_{100}] = 150$ and $\mathrm{SD}(S_{100}) = \sqrt{375} \approx 19.364917$. Standardizing:"
            "\n"
            r"$$\mathbb{P}(S_{100} \le 135) \approx \Phi\!\left(\frac{135 - 150}{\sqrt{375}}\right) = \Phi(-0.774597).$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"Uncorrected CLT approximation: $\Phi\!\left(-\frac{15}{\sqrt{375}}\right)$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v3)} (exact Negative Binomial probability: ${t3:.6f}$)."
        ),
    )

    # ------------------------------------------------------------------
    # 4. trap: p_a=0.3, m=140, S_140 >= 70 (renewal vs binomial)
    # ------------------------------------------------------------------
    def _ans_4() -> float:
        return _renewal_clt(0.3, 140, 70, None)

    def _true_4() -> float:
        return _renewal_exact(0.3, 140, 70, None)

    v4, t4 = _ans_4(), _true_4()
    pb.add(
        4,
        bucket="trap",
        trap_tag="clt_before_mth_b_vs_total_trials",
        mode_tags=["renewal_clt"],
        params={
            "p_a": 0.3,
            "m": 140,
            "k_1": 70,
            "k_2": None,
        },
        question=(
            r"In a tennis rally drill, a player wins each point independently with probability $0.3$ and loses with probability $0.7$. "
            r"Let $S_{140}$ be the number of points won before the $140$th point lost occurs. "
            r"Using the Central Limit Theorem (without continuity correction), approximate the probability that "
            r"$S_{140} \ge 70$."
        ),
        answer_exact="1 - Phi(10 / sqrt(600/7))",
        compute_fn=_ans_4,
        true_compute_fn=_true_4,
        approx_tol=0.02,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $S_{140} = \sum_{i=1}^{140} X_i$, where $X_i \stackrel{\text{i.i.d.}}{\sim} \mathrm{G}(0.7)$ counts points won "
            r"before each loss. We approximate $\mathbb{P}(S_{140} \ge 70)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"With $p_A = 0.3$ and $p_B = 0.7$, $\mu = \frac{0.3}{0.7} = \frac{3}{7}$ and $\sigma^2 = \frac{0.3}{0.49} = \frac{30}{49}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Here $\mathbb{E}[S_{140}] = 140 \cdot \frac{3}{7} = 60$ and $\mathrm{SD}(S_{140}) = \sqrt{140 \cdot \frac{30}{49}} = \sqrt{\frac{600}{7}} \approx 9.258201$. "
            r"Standardizing:"
            "\n"
            r"$$\mathbb{P}(S_{140} \ge 70) \approx 1 - \Phi\!\left(\frac{70 - 60}{\sqrt{600/7}}\right) = 1 - \Phi(1.080123).$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"Uncorrected CLT approximation: $1 - \Phi\!\left(\sqrt{\frac{7}{6}}\right)$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v4)} (exact Negative Binomial probability: ${t4:.6f}$)."
        ),
    )

    # ------------------------------------------------------------------
    # 5. twin of 001: p_a=0.5, m=128, S_128 >= 112
    # ------------------------------------------------------------------
    def _ans_5() -> float:
        return _renewal_clt(0.5, 128, 112, None)

    def _true_5() -> float:
        return _renewal_exact(0.5, 128, 112, None)

    v5, t5 = _ans_5(), _true_5()
    pb.add(
        5,
        bucket="twin",
        twin_of="S07-G09-001",
        mode_tags=["renewal_clt"],
        params={
            "p_a": 0.5,
            "m": 128,
            "k_1": 112,
            "k_2": None,
        },
        question=(
            r"A random bit generator outputs independent bits, each being $1$ with probability $0.5$ and $0$ with probability $0.5$. "
            r"Let $S_{128}$ be the number of $1$-bits generated before the $128$th $0$-bit occurs. "
            r"Using the Central Limit Theorem (without continuity correction), approximate the probability that "
            r"$S_{128} \ge 112$."
        ),
        answer_exact="Phi(1)",
        compute_fn=_ans_5,
        true_compute_fn=_true_5,
        approx_tol=0.02,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Decompose $S_{128} = \sum_{i=1}^{128} X_i$, where $X_i \stackrel{\text{i.i.d.}}{\sim} \mathrm{G}(0.5)$ "
            r"counts $1$-bits between consecutive $0$-bits. We approximate $\mathbb{P}(S_{128} \ge 112)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"With $p_A = p_B = 0.5$, $\mu = 1$ and $\sigma^2 = 2$. By the CLT (without continuity correction), "
            r"$S_{128} \stackrel{d}{\approx} \mathrm{N}(m\mu, m\sigma^2)$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Here $\mathbb{E}[S_{128}] = 128$ and $\mathrm{SD}(S_{128}) = \sqrt{128 \times 2} = \sqrt{256} = 16$. Standardizing:"
            "\n"
            r"$$\mathbb{P}(S_{128} \ge 112) \approx 1 - \Phi\!\left(\frac{112 - 128}{16}\right) = 1 - \Phi(-1) = \Phi(1).$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"Uncorrected CLT approximation: $\Phi(1)$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v5)} (exact Negative Binomial probability: ${t5:.6f}$)."
        ),
    )

    return pb.build_list()


if __name__ == "__main__":
    rows = build()
    print(f"Built {len(rows)} valid records for S07-G09.")
