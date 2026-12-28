"""S03-G03: Discrete First-Success & Two-Type Completion Waiting Distributions."""

from __future__ import annotations

from fractions import Fraction
import math
import sys
from pathlib import Path

ROOT = str(Path(__file__).resolve().parents[3])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from templates.author_lib import ProblemBuilder, fmt_p


def _solve_wait(
    p_str: str,
    wait_mode: str,
    query_mode: str,
    n1: int | None = None,
    n2: int | None = None,
    kappa: float | None = None,
) -> Fraction:
    p = Fraction(p_str)
    q = 1 - p
    if wait_mode == "first_A":
        mu = Fraction(1) / p
        var = q / (p ** 2)

        def cdf(x: float | int) -> Fraction:
            k = math.floor(x)
            return Fraction(0) if k < 1 else 1 - (q ** k)

        def pmf(k: int) -> Fraction:
            return (q ** (k - 1)) * p
    else:
        mu = Fraction(1) / p + Fraction(1) / q - 1
        ex2 = (1 + p) / (q ** 2) + (2 - p) / (p ** 2) - 1
        var = ex2 - mu ** 2

        def cdf(x: float | int) -> Fraction:
            k = math.floor(x)
            return Fraction(0) if k < 2 else 1 - (p ** k) - (q ** k)

        def pmf(k: int) -> Fraction:
            return Fraction(0) if k < 2 else (p ** (k - 1)) * q + (q ** (k - 1)) * p

    if query_mode == "point":
        assert n1 is not None
        return pmf(n1)
    if query_mode == "cdf":
        assert n2 is not None
        return cdf(n2)
    if query_mode == "interval":
        assert n1 is not None and n2 is not None
        return cdf(n2) - cdf(n1 - 1)
    if query_mode == "tail":
        assert n2 is not None
        return 1 - cdf(n2)
    if query_mode == "mean_multiple":
        assert kappa is not None
        thr = Fraction(str(kappa)) * mu
        return 1 - cdf(math.floor(thr))
    if query_mode == "std_dev":
        assert kappa is not None
        sig = math.sqrt(float(var))
        lo = float(mu) - kappa * sig
        hi = float(mu) + kappa * sig
        p_lo = cdf(math.floor(lo + 1e-12)) if lo >= 1 else Fraction(0)
        k_hi = math.ceil(hi - 1e-12)
        p_hi = 1 - cdf(k_hi - 1)
        return p_lo + p_hi
    raise ValueError(query_mode)


def build() -> list[dict]:
    pb = ProblemBuilder("S03-G03")

    # 1. baseline: first_A, cdf
    def _ans_1() -> float:
        val = _solve_wait("0.25", "first_A", "cdf", n2=3)
        assert val == Fraction(37, 64)
        return float(val)

    v1 = _ans_1()
    pb.add(
        1,
        bucket="baseline",
        mode_tags=["first_A", "cdf"],
        params={"p": 0.25, "wait_mode": "first_A", "query_mode": "cdf", "n1": None, "n2": 3, "kappa": None},
        question=(
            r"A wireless node transmits data packets independently until it receives its first acknowledgement (Type A). "
            r"Each transmission succeeds (Type A) with probability $p = 0.25$ and fails (Type B) with probability $0.75$. "
            r"Let $X$ be the total number of transmissions required up to and including the first acknowledgement (so $X = G + 1$ where $G \sim \mathrm{G}(0.25)$ counts failures before the first success). "
            r"What is the exact probability that $X \le 3$?"
        ),
        answer_exact="37/64",
        compute_fn=_ans_1,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $G \sim \mathrm{G}(0.25)$ be the number of failed transmissions before the first acknowledgement, and $X = G + 1 \in \{1, 2, \dots\}$ be the total number of transmissions. "
            r"We seek $F_X(3) = \mathbb{P}(X \le 3)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"For $X = G + 1$, the CDF is $F_X(n) = 1 - \mathbb{P}(X > n) = 1 - (1 - p)^n$ for integer $n \ge 1$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Substituting $p = 0.25 = \frac{1}{4}$ and $n_2 = 3$:"
            "\n"
            r"$$F_X(3) = 1 - \left(\frac{3}{4}\right)^3 = 1 - \frac{27}{64} = \frac{37}{64}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{37}{64}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v1)}."
        ),
    )

    # 2. baseline: both_types, point
    def _ans_2() -> float:
        val = _solve_wait("0.4", "both_types", "point", n1=4)
        assert val == Fraction(78, 625)
        return float(val)

    v2 = _ans_2()
    pb.add(
        2,
        bucket="baseline",
        mode_tags=["both_types", "point"],
        params={"p": 0.4, "wait_mode": "both_types", "query_mode": "point", "n1": 4, "n2": None, "kappa": None},
        question=(
            r"An automated assembly line inspects widgets sequentially and independently; each widget passes (Type A) with probability $p = 0.4$ or fails (Type B) with probability $0.6$. "
            r"The inspector stops as soon as at least one passing widget and at least one failing widget have been observed. "
            r"Let $X \in \{2, 3, \dots\}$ be the total number of widgets inspected until stopping. "
            r"What is the exact probability that $X = 4$?"
        ),
        answer_exact="78/625",
        compute_fn=_ans_2,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X \in \{2, 3, \dots\}$ be the number of independent $\mathrm{Bern}(0.4)$ trials until both Type A and Type B are observed. "
            r"We seek $p_X(4) = \mathbb{P}(X = 4)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"The event $\{X = n\}$ ($n \ge 2$) occurs if and only if the first $n-1$ trials are all Type A followed by Type B, or all Type B followed by Type A: "
            r"$p_X(n) = p^{n-1}(1 - p) + (1 - p)^{n-1}p$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Substituting $p = 0.4 = \frac{2}{5}$, $1 - p = \frac{3}{5}$, and $n_1 = 4$:"
            "\n"
            r"$$p_X(4) = \left(\frac{2}{5}\right)^3\left(\frac{3}{5}\right) + \left(\frac{3}{5}\right)^3\left(\frac{2}{5}\right) = \frac{24 + 54}{625} = \frac{78}{625}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{78}{625}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v2)}."
        ),
    )

    # 3. edge_mode: first_A, point
    def _ans_3() -> float:
        val = _solve_wait("0.2", "first_A", "point", n1=4)
        assert val == Fraction(64, 625)
        return float(val)

    v3 = _ans_3()
    pb.add(
        3,
        bucket="edge_mode",
        mode_tags=["first_A", "point"],
        params={"p": 0.2, "wait_mode": "first_A", "query_mode": "point", "n1": 4, "n2": None, "kappa": None},
        question=(
            r"A geologist drills independent test wells, each striking oil (Type A) with probability $p = 0.2$ and coming up dry (Type B) with probability $0.8$. "
            r"Let $X$ be the total number of wells drilled up to and including the first oil strike (so $X = G + 1$ with $G \sim \mathrm{G}(0.2)$). "
            r"What is the exact probability that $X = 4$?"
        ),
        answer_exact="64/625",
        compute_fn=_ans_3,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X = G + 1$ where $G \sim \mathrm{G}(0.2)$ counts dry wells before the first strike. We seek $\mathbb{P}(X = 4) = \mathbb{P}(G = 3)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By the shifted Geometric PMF, $p_X(n) = (1 - p)^{n - 1} p$ for $n \in \{1, 2, \dots\}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Substituting $p = 0.2 = \frac{1}{5}$ and $n_1 = 4$:"
            "\n"
            r"$$p_X(4) = \left(\frac{4}{5}\right)^3 \left(\frac{1}{5}\right) = \frac{64}{625}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{64}{625}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v3)}."
        ),
    )

    # 4. edge_mode: both_types, cdf
    def _ans_4() -> float:
        val = _solve_wait("0.3", "both_types", "cdf", n2=5)
        assert val == Fraction(1659, 2000)
        return float(val)

    v4 = _ans_4()
    pb.add(
        4,
        bucket="edge_mode",
        mode_tags=["both_types", "cdf"],
        params={"p": 0.3, "wait_mode": "both_types", "query_mode": "cdf", "n1": None, "n2": 5, "kappa": None},
        question=(
            r"A blood bank screens donors independently; each donor has a target antigen (Type A) with probability $p = 0.3$ and lacks it (Type B) with probability $0.7$. "
            r"Screening stops as soon as at least one Type A donor and at least one Type B donor have been found. "
            r"Let $X$ be the total number of donors screened. What is the exact probability that $X \le 5$?"
        ),
        answer_exact="1659/2000",
        compute_fn=_ans_4,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X \in \{2, 3, \dots\}$ be the number of independent $\mathrm{Bern}(0.3)$ trials until both types appear. We seek $F_X(5) = \mathbb{P}(X \le 5)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Since $\{X > n\}$ holds iff the first $n$ trials are homogeneous (all A or all B), $F_X(n) = 1 - p^n - (1 - p)^n$ for integer $n \ge 2$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Substituting $p = 0.3$, $1 - p = 0.7$, and $n_2 = 5$:"
            "\n"
            r"$$F_X(5) = 1 - (0.3)^5 - (0.7)^5 = 1 - 0.00243 - 0.16807 = 1 - 0.1705 = 0.8295 = \frac{1659}{2000}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{1659}{2000}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v4)}."
        ),
    )

    # 5. edge_mode: first_A, interval
    def _ans_5() -> float:
        val = _solve_wait("0.3", "first_A", "interval", n1=2, n2=5)
        assert val == Fraction(53193, 100000)
        return float(val)

    v5 = _ans_5()
    pb.add(
        5,
        bucket="edge_mode",
        mode_tags=["first_A", "interval"],
        params={"p": 0.3, "wait_mode": "first_A", "query_mode": "interval", "n1": 2, "n2": 5, "kappa": None},
        question=(
            r"A call center dials prospective clients independently, reaching a live person (Type A) with probability $p = 0.3$ on each call. "
            r"Let $X$ be the total number of calls made up to and including the first live connection (so $X = G + 1$ with $G \sim \mathrm{G}(0.3)$). "
            r"What is the exact probability that $2 \le X \le 5$?"
        ),
        answer_exact="53193/100000",
        compute_fn=_ans_5,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X = G + 1$ with $G \sim \mathrm{G}(0.3)$. We seek $\mathbb{P}(2 \le X \le 5)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Using the shifted Geometric CDF $F_X(n) = 1 - (1 - p)^n$, we have $\mathbb{P}(n_1 \le X \le n_2) = F_X(n_2) - F_X(n_1 - 1) = (1 - p)^{n_1 - 1} - (1 - p)^{n_2}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"With $1 - p = 0.7$, $n_1 = 2$, and $n_2 = 5$:"
            "\n"
            r"$$\mathbb{P}(2 \le X \le 5) = (0.7)^1 - (0.7)^5 = 0.7 - 0.16807 = 0.53193 = \frac{53193}{100000}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{53193}{100000}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v5)}."
        ),
    )

    # 6. edge_mode: both_types, tail
    def _ans_6() -> float:
        val = _solve_wait("0.25", "both_types", "tail", n2=4)
        assert val == Fraction(41, 128)
        return float(val)

    v6 = _ans_6()
    pb.add(
        6,
        bucket="edge_mode",
        mode_tags=["both_types", "tail"],
        params={"p": 0.25, "wait_mode": "both_types", "query_mode": "tail", "n1": None, "n2": 4, "kappa": None},
        question=(
            r"A laboratory tests incoming water samples independently; each sample tests positive (Type A) with probability $p = 0.25$ and negative (Type B) with probability $0.75$. "
            r"Testing continues until at least one positive and at least one negative sample have been recorded. "
            r"Let $X$ be the total number of samples tested. What is the exact probability that $X > 4$?"
        ),
        answer_exact="41/128",
        compute_fn=_ans_6,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X$ be the number of independent $\mathrm{Bern}(0.25)$ trials until both Type A and Type B are observed. We seek $\mathbb{P}(X > 4)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"The tail probability is $\mathbb{P}(X > n) = p^n + (1 - p)^n$ for integer $n \ge 1$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Substituting $p = \frac{1}{4}$, $1 - p = \frac{3}{4}$, and $n_2 = 4$:"
            "\n"
            r"$$\mathbb{P}(X > 4) = \left(\frac{1}{4}\right)^4 + \left(\frac{3}{4}\right)^4 = \frac{1 + 81}{256} = \frac{82}{256} = \frac{41}{128}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{41}{128}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v6)}."
        ),
    )

    # 7. edge_mode: both_types, mean_multiple
    def _ans_7() -> float:
        val = _solve_wait("0.4", "both_types", "mean_multiple", kappa=1.2)
        assert val == Fraction(7, 25)
        return float(val)

    v7 = _ans_7()
    pb.add(
        7,
        bucket="edge_mode",
        mode_tags=["both_types", "mean_multiple"],
        params={"p": 0.4, "wait_mode": "both_types", "query_mode": "mean_multiple", "n1": None, "n2": None, "kappa": 1.2},
        question=(
            r"An online polling system interviews respondents independently; each respondent favors Policy A with probability $p = 0.4$ and Policy B with probability $0.6$. "
            r"Interviewing stops as soon as at least one supporter of each policy has been interviewed. "
            r"Let $X$ be the total number of interviews conducted and $\mu_X = \mathbb{E}[X]$. "
            r"What is the exact probability that $X > 1.2\,\mu_X$?"
        ),
        answer_exact="7/25",
        compute_fn=_ans_7,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X \in \{2, 3, \dots\}$ be the number of independent $\mathrm{Bern}(0.4)$ trials until both types are observed. We seek $\mathbb{P}(X > 1.2\,\mu_X)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Using the tail-sum expectation $\mu_X = \frac{1}{p} + \frac{1}{1 - p} - 1$ and the tail probability $\mathbb{P}(X > n) = p^n + (1 - p)^n$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"For $p = 0.4 = \frac{2}{5}$:"
            "\n"
            r"$$\mu_X = \frac{5}{2} + \frac{5}{3} - 1 = \frac{19}{6} \approx 3.1667, \qquad 1.2\,\mu_X = \frac{6}{5} \cdot \frac{19}{6} = \frac{19}{5} = 3.8.$$"
            "\n"
            r"Since $X$ is an integer, $X > 3.8 \iff X \ge 4 \iff X > 3$. Thus:"
            "\n"
            r"$$\mathbb{P}(X > 3) = (0.4)^3 + (0.6)^3 = 0.064 + 0.216 = 0.28 = \frac{7}{25}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{7}{25}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v7)}."
        ),
    )

    # 8. trap: first_A, std_dev (geometric_failures_vs_trials)
    def _ans_8() -> float:
        val = _solve_wait("0.25", "first_A", "std_dev", kappa=1.0)
        assert val == Fraction(2187, 16384)
        return float(val)

    v8 = _ans_8()
    pb.add(
        8,
        bucket="trap",
        trap_tag="geometric_failures_vs_trials",
        mode_tags=["first_A", "std_dev"],
        params={"p": 0.25, "wait_mode": "first_A", "query_mode": "std_dev", "n1": None, "n2": None, "kappa": 1.0},
        question=(
            r"A machine attempts independent calibration runs until it achieves its first pass (Type A), where each run passes with probability $p = 0.25$. "
            r"Let $X$ be the total number of runs performed up to and including the first pass (so $X = G + 1$ where $G \sim \mathrm{G}(0.25)$ counts failures before the first success). "
            r"Let $\mu_X = \mathbb{E}[X]$ and $\sigma_X = \sqrt{\mathbb{V}(X)}$. What is the exact probability that $|X - \mu_X| \ge \sigma_X$?"
        ),
        answer_exact="2187/16384",
        compute_fn=_ans_8,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Under the MAST20004 convention, $G \sim \mathrm{G}(0.25)$ counts failures before the first pass, with $\mathbb{E}[G] = \frac{1-p}{p} = 3$ and $\mathbb{V}(G) = \frac{1-p}{p^2} = 12$. "
            r"Here $X = G + 1 \in \{1, 2, \dots\}$ counts total runs, so $\mu_X = \mathbb{E}[G] + 1 = \frac{1}{p} = 4$ and $\sigma_X^2 = \mathbb{V}(G) = 12$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Compute the interval $(\mu_X - \sigma_X, \mu_X + \sigma_X)$ and evaluate $\mathbb{P}(|X - \mu_X| \ge \sigma_X) = \mathbb{P}(X \le \mu_X - \sigma_X) + \mathbb{P}(X \ge \mu_X + \sigma_X)$ using $F_X(n) = 1 - (1 - p)^n$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"We have $\mu_X = 4$ and $\sigma_X = \sqrt{12} \approx 3.464102$. Thus:"
            "\n"
            r"$$\mu_X - \sigma_X \approx 0.535898 < 1, \qquad \mu_X + \sigma_X \approx 7.464102.$$"
            "\n"
            r"Since $X \ge 1$, $\mathbb{P}(X \le 0.535898) = 0$. For the upper tail, $X \ge 7.464102 \iff X \ge 8 \iff X > 7$. Therefore:"
            "\n"
            r"$$\mathbb{P}(|X - 4| \ge \sqrt{12}) = \mathbb{P}(X > 7) = \left(\frac{3}{4}\right)^7 = \frac{2187}{16384}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{2187}{16384}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v8)}."
        ),
    )

    # 9. trap: both_types, interval (both_types_two_way_streak)
    def _ans_9() -> float:
        val = _solve_wait("0.2", "both_types", "interval", n1=3, n2=6)
        assert val == Fraction(6528, 15625)
        return float(val)

    v9 = _ans_9()
    pb.add(
        9,
        bucket="trap",
        trap_tag="both_types_two_way_streak",
        mode_tags=["both_types", "interval"],
        params={"p": 0.2, "wait_mode": "both_types", "query_mode": "interval", "n1": 3, "n2": 6, "kappa": None},
        question=(
            r"A genetics lab tests seedlings independently; each seedling carries a rare mutation (Type A) with probability $p = 0.2$ and is wild-type (Type B) with probability $0.8$. "
            r"Testing stops as soon as at least one mutant and at least one wild-type seedling have been found. "
            r"Let $X$ be the total number of seedlings tested. What is the exact probability that $3 \le X \le 6$?"
        ),
        answer_exact="6528/15625",
        compute_fn=_ans_9,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X \in \{2, 3, \dots\}$ be the number of independent $\mathrm{Bern}(0.2)$ trials until both Type A and Type B appear. We seek $\mathbb{P}(3 \le X \le 6)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Using $\mathbb{P}(X > n) = p^n + (1 - p)^n$ (accounting for both all-A and all-B streaks), $\mathbb{P}(n_1 \le X \le n_2) = \mathbb{P}(X > n_1 - 1) - \mathbb{P}(X > n_2)$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"With $p = 0.2$, $1 - p = 0.8$, $n_1 - 1 = 2$, and $n_2 = 6$:"
            "\n"
            r"$$\mathbb{P}(X > 2) = 0.2^2 + 0.8^2 = 0.04 + 0.64 = 0.68,$$"
            "\n"
            r"$$\mathbb{P}(X > 6) = 0.2^6 + 0.8^6 = 0.000064 + 0.262144 = 0.262208.$$"
            "\n"
            r"Subtracting gives $\mathbb{P}(3 \le X \le 6) = 0.68 - 0.262208 = 0.417792 = \frac{6528}{15625}$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{6528}{15625}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v9)}."
        ),
    )

    # 10. trap: both_types, std_dev (both_types_second_moment)
    def _ans_10() -> float:
        val = _solve_wait("0.5", "both_types", "std_dev", kappa=1.0)
        assert val == Fraction(1, 8)
        return float(val)

    v10 = _ans_10()
    pb.add(
        10,
        bucket="trap",
        trap_tag="both_types_second_moment",
        mode_tags=["both_types", "std_dev"],
        params={"p": 0.5, "wait_mode": "both_types", "query_mode": "std_dev", "n1": None, "n2": None, "kappa": 1.0},
        question=(
            r"A fair coin ($p = 0.5$ for Heads, $0.5$ for Tails) is tossed repeatedly and independently until at least one Head and at least one Tail have appeared. "
            r"Let $X$ be the total number of tosses, $\mu_X = \mathbb{E}[X]$, and $\sigma_X = \sqrt{\mathbb{V}(X)}$. "
            r"What is the exact probability that $|X - \mu_X| \ge \sigma_X$?"
        ),
        answer_exact="1/8",
        compute_fn=_ans_10,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X \in \{2, 3, \dots\}$ be the number of independent fair coin tosses ($p = 0.5$) until both Heads and Tails appear. We seek $\mathbb{P}(|X - \mu_X| \ge \sigma_X)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"For $p = 0.5$, $\mathbb{P}(X > n) = 2(0.5)^n = (0.5)^{n-1}$ for $n \ge 1$, so $X - 1$ follows a shifted Geometric$(0.5)$ distribution (or $X = 1 + T$ where $T = G + 1, G \sim \mathrm{G}(0.5)$)."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Using the general formulas at $p = 0.5$: $\mu_X = 2 + 2 - 1 = 3$, $\mathbb{E}[X^2] = \frac{1.5}{0.25} + \frac{1.5}{0.25} - 1 = 11$, so $\sigma_X^2 = 11 - 9 = 2$ and $\sigma_X = \sqrt{2} \approx 1.414214$. "
            r"Thus $|X - 3| \ge \sqrt{2}$ requires $X \le 3 - 1.414214 = 1.585786$ (impossible since $X \ge 2$) or $X \ge 3 + 1.414214 = 4.414214$, i.e., $X \ge 5 \iff X > 4$. "
            r"Hence:"
            "\n"
            r"$$\mathbb{P}(|X - 3| \ge \sqrt{2}) = \mathbb{P}(X > 4) = (0.5)^4 + (0.5)^4 = \frac{1}{8}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{1}{8}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v10)}."
        ),
    )

    # 11. twin of S03-G03-001: first_A, cdf
    def _ans_11() -> float:
        val = _solve_wait("0.35", "first_A", "cdf", n2=4)
        assert val == Fraction(131439, 160000)
        return float(val)

    v11 = _ans_11()
    pb.add(
        11,
        bucket="twin",
        twin_of="S03-G03-001",
        mode_tags=["first_A", "cdf"],
        params={"p": 0.35, "wait_mode": "first_A", "query_mode": "cdf", "n1": None, "n2": 4, "kappa": None},
        question=(
            r"An archer shoots arrows independently at a target, hitting the bullseye (Type A) with probability $p = 0.35$ on each shot. "
            r"Let $X$ be the total number of shots taken up to and including the first bullseye (so $X = G + 1$ where $G \sim \mathrm{G}(0.35)$ counts misses before the first hit). "
            r"What is the exact probability that $X \le 4$?"
        ),
        answer_exact="131439/160000",
        compute_fn=_ans_11,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $G \sim \mathrm{G}(0.35)$ be the number of misses before the first bullseye, and $X = G + 1 \in \{1, 2, \dots\}$. We seek $F_X(4) = \mathbb{P}(X \le 4)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"For $X = G + 1$, the CDF is $F_X(n) = 1 - (1 - p)^n$ for integer $n \ge 1$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Substituting $p = 0.35 = \frac{7}{20}$, $1 - p = \frac{13}{20}$, and $n_2 = 4$:"
            "\n"
            r"$$F_X(4) = 1 - \left(\frac{13}{20}\right)^4 = 1 - \frac{28561}{160000} = \frac{131439}{160000}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{131439}{160000}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v11)}."
        ),
    )

    # 12. twin of S03-G03-009: both_types, interval
    def _ans_12() -> float:
        val = _solve_wait("0.3", "both_types", "interval", n1=2, n2=4)
        assert val == Fraction(3759, 5000)
        return float(val)

    v12 = _ans_12()
    pb.add(
        12,
        bucket="twin",
        twin_of="S03-G03-009",
        mode_tags=["both_types", "interval"],
        params={"p": 0.3, "wait_mode": "both_types", "query_mode": "interval", "n1": 2, "n2": 4, "kappa": None},
        question=(
            r"A bakery inspects loaves coming off an oven line independently; each loaf is crusted dark (Type A) with probability $p = 0.3$ and light (Type B) with probability $0.7$. "
            r"Inspection stops as soon as at least one dark loaf and at least one light loaf have been observed. "
            r"Let $X$ be the total number of loaves inspected. What is the exact probability that $2 \le X \le 4$?"
        ),
        answer_exact="3759/5000",
        compute_fn=_ans_12,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X \in \{2, 3, \dots\}$ be the number of independent $\mathrm{Bern}(0.3)$ trials until both types appear. We seek $\mathbb{P}(2 \le X \le 4)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Since $X \ge 2$ always, $\mathbb{P}(2 \le X \le 4) = F_X(4) = 1 - p^4 - (1 - p)^4$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Substituting $p = 0.3$ and $1 - p = 0.7$:"
            "\n"
            r"$$\mathbb{P}(2 \le X \le 4) = 1 - (0.3)^4 - (0.7)^4 = 1 - 0.0081 - 0.2401 = 0.7518 = \frac{3759}{5000}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{3759}{5000}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v12)}."
        ),
    )

    return pb.build_list()


if __name__ == "__main__":
    rows = build()
    print(f"Built {len(rows)} valid records for S03-G03.")
