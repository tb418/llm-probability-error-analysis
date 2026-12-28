"""Pure-analytical problem builder for S05-G07: Weibull & Pareto Tail Probabilities, Moments & Censored Minimum min(X, M)."""

from __future__ import annotations

import math
from fractions import Fraction
import sys
from pathlib import Path

ROOT = str(Path(__file__).resolve().parents[3])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from templates.author_lib import ProblemBuilder, fmt_p


def build() -> list[dict]:
    pb = ProblemBuilder("S05-G07")

    # 1. baseline - weibull, raw, interval
    def _ans_1() -> float:
        beta, gamma = 10.0, 2.0
        return math.exp(-(5.0 / beta) ** gamma) - math.exp(-(15.0 / beta) ** gamma)

    v1 = _ans_1()
    pb.add(
        1,
        bucket="baseline",
        mode_tags=["weibull", "raw", "interval"],
        params={
            "base_dist": "weibull",
            "transform_mode": "raw",
            "beta": 10.0,
            "gamma": 2.0,
            "query_mode": "interval",
            "u": 5.0,
            "v": 15.0,
        },
        question=(
            r"The fatigue lifetime $X$ (in years) of a wind turbine blade follows a Weibull distribution with scale "
            r"$\beta = 10\text{ yr}$ and shape $\gamma = 2$, i.e., $\mathbb{P}(X > x) = e^{-(x/10)^2}$ for $x \ge 0$. "
            r"What is $\mathbb{P}(5 \le X \le 15)$?"
        ),
        answer_exact="e^(-0.25) - e^(-2.25)",
        compute_fn=_ans_1,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $Y = X \sim \mathrm{Weibull}(\beta = 10, \gamma = 2)$ with survival function $\bar{F}_X(x) = e^{-(x/10)^2}$ ($x \ge 0$). "
            r"We seek $\mathbb{P}(5 \le X \le 15)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"For a continuous nonnegative random variable, $\mathbb{P}(u \le X \le v) = \bar{F}_X(u) - \bar{F}_X(v)$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"With $u = 5$ and $v = 15$, $(5/10)^2 = 0.25$ and $(15/10)^2 = 2.25$. "
            r"Hence $\mathbb{P}(5 \le X \le 15) = e^{-0.25} - e^{-2.25}$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$e^{-0.25} - e^{-2.25}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v1)}."
        ),
    )

    # 2. baseline - pareto, raw, interval
    def _ans_2() -> float:
        alpha, gamma = 100.0, 2.5
        return (alpha / 150.0) ** gamma - (alpha / 400.0) ** gamma

    v2 = _ans_2()
    pb.add(
        2,
        bucket="baseline",
        mode_tags=["pareto", "raw", "interval"],
        params={
            "base_dist": "pareto",
            "transform_mode": "raw",
            "alpha": 100.0,
            "gamma": 2.5,
            "query_mode": "interval",
            "u": 150.0,
            "v": 400.0,
        },
        question=(
            r"A cyber-insurance claim amount $X$ (in thousands of dollars) follows a Pareto distribution with minimum value "
            r"$\alpha = 100$ and shape $\gamma = 2.5$, i.e., $\mathbb{P}(X > x) = (100/x)^{2.5}$ for $x \ge 100$. "
            r"What is $\mathbb{P}(150 \le X \le 400)$?"
        ),
        answer_exact="(2/3)^2.5 - (1/4)^2.5",
        compute_fn=_ans_2,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $Y = X \sim \mathrm{Pareto}(\alpha = 100, \gamma = 2.5)$ with $\bar{F}_X(x) = (100/x)^{2.5}$ for $x \ge 100$. "
            r"We seek $\mathbb{P}(150 \le X \le 400)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"For $u, v \ge \alpha$, $\mathbb{P}(u \le X \le v) = \bar{F}_X(u) - \bar{F}_X(v) = (\alpha/u)^\gamma - (\alpha/v)^\gamma$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Substituting $u = 150$ and $v = 400$ gives $\mathbb{P}(150 \le X \le 400) = (100/150)^{2.5} - (100/400)^{2.5} = (2/3)^{2.5} - (1/4)^{2.5}$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$(2/3)^{5/2} - (1/4)^{5/2}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v2)}."
        ),
    )

    # 3. edge_mode - weibull, power_scale, interval
    def _ans_3() -> float:
        return math.exp(-0.4) - math.exp(-1.6)

    v3 = _ans_3()
    pb.add(
        3,
        bucket="edge_mode",
        mode_tags=["weibull", "power_scale", "interval"],
        params={
            "base_dist": "weibull",
            "transform_mode": "power_scale",
            "beta": 8.0,
            "gamma": 3.0,
            "query_mode": "interval",
            "u": 0.4,
            "v": 1.6,
        },
        question=(
            r"Let $X$ follow a Weibull distribution with scale $\beta = 8$ and shape $\gamma = 3$, i.e., "
            r"$\mathbb{P}(X > x) = e^{-(x/8)^3}$ for $x \ge 0$. Define the power-scaled variable $Y = (X / 8)^3$. "
            r"What is $\mathbb{P}(0.4 \le Y \le 1.6)$?"
        ),
        answer_exact="e^(-0.4) - e^(-1.6)",
        compute_fn=_ans_3,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X \sim \mathrm{Weibull}(\beta = 8, \gamma = 3)$ and $Y = (X/\beta)^\gamma$. We seek $\mathbb{P}(0.4 \le Y \le 1.6)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"For $y \ge 0$, $\mathbb{P}(Y > y) = \mathbb{P}((X/\beta)^\gamma > y) = \mathbb{P}(X > \beta y^{1/\gamma}) = e^{-y}$, "
            r"so $Y \sim \mathrm{Exp}(1)$ and $\mathbb{P}(u \le Y \le v) = e^{-u} - e^{-v}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"With $u = 0.4$ and $v = 1.6$, $\mathbb{P}(0.4 \le Y \le 1.6) = e^{-0.4} - e^{-1.6}$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$e^{-0.4} - e^{-1.6}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v3)}."
        ),
    )

    # 4. edge_mode - pareto, capped, interval (point mass at cap M)
    def _ans_4() -> float:
        val = Fraction(50, 200) ** 2
        assert val == Fraction(1, 16)
        return float(val)

    v4 = _ans_4()
    pb.add(
        4,
        bucket="edge_mode",
        mode_tags=["pareto", "capped", "interval"],
        params={
            "base_dist": "pareto",
            "transform_mode": "capped",
            "alpha": 50.0,
            "gamma": 2.0,
            "cap_m": 200.0,
            "query_mode": "interval",
            "u": 200.0,
            "v": 200.0,
        },
        question=(
            r"A property loss $X$ (in thousands of dollars) follows a Pareto distribution with minimum value $\alpha = 50$ "
            r"and shape $\gamma = 2$, i.e., $\mathbb{P}(X > x) = (50/x)^2$ for $x \ge 50$. "
            r"An insurance policy caps the payout at $M = 200$, so the payout is $Y = \min(X, 200)$. "
            r"What is the exact probability $\mathbb{P}(Y = 200)$ that the payout hits the cap?"
        ),
        answer_exact="1/16",
        compute_fn=_ans_4,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X \sim \mathrm{Pareto}(50, 2)$ and $Y = \min(X, 200)$ ($M = 200$). We seek $\mathbb{P}(Y = 200)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Because $Y = \min(X, M)$, the event $\{Y = M\}$ equals $\{X \ge M\}$, so $Y$ has a point mass at $M$ of size "
            r"$\mathbb{P}(Y = M) = \bar{F}_X(M) = (\alpha / M)^\gamma$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"With $\alpha = 50$, $M = 200$, and $\gamma = 2$, $\mathbb{P}(Y = 200) = \left(\frac{50}{200}\right)^2 = \left(\frac{1}{4}\right)^2 = \frac{1}{16}$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{1}{16}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v4)}."
        ),
    )

    # 5. edge_mode - exp, capped, moment_threshold
    def _ans_5() -> float:
        alpha_exp, m_cap = 0.5, 4.0
        ey = (1.0 - math.exp(-alpha_exp * m_cap)) / alpha_exp
        return math.exp(-alpha_exp * ey)

    v5 = _ans_5()
    pb.add(
        5,
        bucket="edge_mode",
        mode_tags=["exp", "capped", "moment_threshold"],
        params={
            "base_dist": "exp",
            "transform_mode": "capped",
            "alpha_exp": 0.5,
            "cap_m": 4.0,
            "query_mode": "moment_threshold",
            "n": 1,
            "c_m": 1.0,
        },
        question=(
            r"A warranty repair duration $X$ (in hours) is exponentially distributed with rate $\alpha_{\text{exp}} = 0.5\text{ hr}^{-1}$ "
            r"(mean $2\text{ hr}$). Service coverage is capped at $M = 4\text{ hours}$, so covered time is $Y = \min(X, 4)$. "
            r"Compute $\mathbb{E}[Y]$ and find $\mathbb{P}(Y > \mathbb{E}[Y])$."
        ),
        answer_exact="e^(-(1 - e^(-2)))",
        compute_fn=_ans_5,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X \sim \mathrm{Exp}(0.5)$ and $Y = \min(X, 4)$. We seek $\mathbb{P}(Y > 1.0 \cdot \mathbb{E}[Y])$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Using the tail-integral formula $\mathbb{E}[Y] = \int_0^M \mathbb{P}(X > y)\,dy = \int_0^M e^{-\alpha_{\text{exp}} y}\,dy = \frac{1 - e^{-\alpha_{\text{exp}} M}}{\alpha_{\text{exp}}}$. "
            r"Since $\mathbb{E}[Y] < M$, $\{Y > \mathbb{E}[Y]\} = \{X > \mathbb{E}[Y]\}$, so $\mathbb{P}(Y > \mathbb{E}[Y]) = e^{-\alpha_{\text{exp}} \mathbb{E}[Y]}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"With $\alpha_{\text{exp}} = 0.5$ and $M = 4$, $\mathbb{E}[Y] = \frac{1 - e^{-2}}{0.5} = 2(1 - e^{-2}) \approx 1.729329$. "
            r"Then $\alpha_{\text{exp}} \mathbb{E}[Y] = 1 - e^{-2}$, giving $\mathbb{P}(Y > \mathbb{E}[Y]) = e^{-(1 - e^{-2})}$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$e^{-(1 - e^{-2})}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v5)}."
        ),
    )

    # 6. edge_mode - weibull, raw, moment_threshold (n = 2)
    def _ans_6() -> float:
        beta, gamma, cm = 12.0, 2.0, 1.2
        ex2 = (beta ** 2) * math.gamma(1.0 + 2.0 / gamma)
        thresh = cm * math.sqrt(ex2)
        return math.exp(-(thresh / beta) ** gamma)

    v6 = _ans_6()
    pb.add(
        6,
        bucket="edge_mode",
        mode_tags=["weibull", "raw", "moment_threshold"],
        params={
            "base_dist": "weibull",
            "transform_mode": "raw",
            "beta": 12.0,
            "gamma": 2.0,
            "query_mode": "moment_threshold",
            "n": 2,
            "c_m": 1.2,
        },
        question=(
            r"Daily peak wind speed $X$ (in m/s) follows a Weibull distribution with scale $\beta = 12\text{ m/s}$ and "
            r"shape $\gamma = 2$, i.e., $\mathbb{P}(X > x) = e^{-(x/12)^2}$ for $x \ge 0$. "
            r"Find the root-mean-square speed $(\mathbb{E}[X^2])^{1/2}$ and compute $\mathbb{P}(X > 1.2\,(\mathbb{E}[X^2])^{1/2})$."
        ),
        answer_exact="e^(-1.44)",
        compute_fn=_ans_6,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $Y = X \sim \mathrm{Weibull}(\beta = 12, \gamma = 2)$, $n = 2$, and $c_{\text{m}} = 1.2$. "
            r"We seek $\mathbb{P}(X > 1.2\,(\mathbb{E}[X^2])^{1/2})$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"The $n$-th moment of $\mathrm{Weibull}(\beta, \gamma)$ is $\mathbb{E}[X^n] = \beta^n \Gamma(1 + n/\gamma)$, "
            r"and $\mathbb{P}(X > x) = e^{-(x/\beta)^\gamma}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"For $n = 2$ and $\gamma = 2$, $\mathbb{E}[X^2] = 12^2 \Gamma(1 + 2/2) = 144\,\Gamma(2) = 144$, "
            r"so $(\mathbb{E}[X^2])^{1/2} = 12$. The threshold is $1.2 \times 12 = 14.4$, giving "
            r"$\mathbb{P}(X > 14.4) = e^{-(14.4/12)^2} = e^{-1.44}$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$e^{-1.44}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v6)}."
        ),
    )

    # 7. trap - capped_point_mass_zero_continuous
    def _ans_7() -> float:
        beta, gamma = 10.0, 2.0
        return math.exp(-(10.0 / beta) ** gamma)

    v7 = _ans_7()
    pb.add(
        7,
        bucket="trap",
        trap_tag="capped_point_mass_at_upper_bound",
        mode_tags=["weibull", "capped", "interval"],
        params={
            "base_dist": "weibull",
            "transform_mode": "capped",
            "beta": 10.0,
            "gamma": 2.0,
            "cap_m": 15.0,
            "query_mode": "interval",
            "u": 10.0,
            "v": 15.0,
        },
        question=(
            r"A component's raw lifetime $X$ follows a Weibull distribution with scale $\beta = 10\text{ yr}$ and shape $\gamma = 2$, "
            r"i.e., $\mathbb{P}(X > x) = e^{-(x/10)^2}$ for $x \ge 0$. A replacement policy caps tracked lifetime at $M = 15\text{ yr}$, "
            r"defining $Y = \min(X, 15)$. What is $\mathbb{P}(10 \le Y \le 15)$?"
        ),
        answer_exact="e^(-1)",
        compute_fn=_ans_7,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X \sim \mathrm{Weibull}(10, 2)$ and $Y = \min(X, 15)$. We seek $\mathbb{P}(10 \le Y \le 15)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Because $Y = \min(X, M)$ never exceeds $M = 15$, the upper inequality $Y \le 15$ holds with probability $1$ "
            r"(including the point mass at $Y = 15$). Thus $\{u \le Y \le M\} = \{X \ge u\}$, so $\mathbb{P}(u \le Y \le M) = \bar{F}_X(u)$ "
            r"(do NOT subtract $\bar{F}_X(M)$!)."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"With $u = 10$, $\mathbb{P}(10 \le Y \le 15) = \mathbb{P}(X \ge 10) = e^{-(10/10)^2} = e^{-1}$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$e^{-1}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v7)}."
        ),
    )

    # 8. trap - pareto_second_moment_root
    def _ans_8() -> float:
        alpha, gamma = 4.0, 3.0
        ex2 = gamma * (alpha ** 2) / (gamma - 2.0)  # 48.0
        thresh = math.sqrt(ex2)
        return (alpha / thresh) ** gamma

    v8 = _ans_8()
    pb.add(
        8,
        bucket="trap",
        trap_tag="pareto_second_moment_root",
        mode_tags=["pareto", "raw", "moment_threshold"],
        params={
            "base_dist": "pareto",
            "transform_mode": "raw",
            "alpha": 4.0,
            "gamma": 3.0,
            "query_mode": "moment_threshold",
            "n": 2,
            "c_m": 1.0,
        },
        question=(
            r"Let $X$ follow a Pareto distribution with minimum value $\alpha = 4$ and shape $\gamma = 3$, "
            r"i.e., $\mathbb{P}(X > x) = (4/x)^3$ for $x \ge 4$. "
            r"Find $(\mathbb{E}[X^2])^{1/2}$ and compute $\mathbb{P}(X > (\mathbb{E}[X^2])^{1/2})$."
        ),
        answer_exact="1/(3*sqrt(3))",
        compute_fn=_ans_8,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $Y = X \sim \mathrm{Pareto}(4, 3)$, $n = 2$, and $c_{\text{m}} = 1$. We seek $\mathbb{P}(X > (\mathbb{E}[X^2])^{1/2})$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"For $\mathrm{Pareto}(\alpha, \gamma)$ with $n < \gamma$, $\mathbb{E}[X^n] = \frac{\gamma \alpha^n}{\gamma - n}$. "
            r"Note that $(\mathbb{E}[X^2])^{1/2} > \mathbb{E}[X]$ (by Jensen's inequality)."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"With $\alpha = 4$, $\gamma = 3$, and $n = 2 < 3$, $\mathbb{E}[X^2] = \frac{3 \cdot 4^2}{3 - 2} = 48$, "
            r"so $(\mathbb{E}[X^2])^{1/2} = \sqrt{48} = 4\sqrt{3}$. "
            r"Thus $\mathbb{P}(X > 4\sqrt{3}) = \left(\frac{4}{4\sqrt{3}}\right)^3 = \frac{1}{3\sqrt{3}}$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{1}{3\sqrt{3}}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v8)}."
        ),
    )

    # 9. twin of 001 - weibull, raw, interval
    def _ans_9() -> float:
        beta, gamma = 20.0, 1.5
        return math.exp(-(10.0 / beta) ** gamma) - math.exp(-(30.0 / beta) ** gamma)

    v9 = _ans_9()
    pb.add(
        9,
        bucket="twin",
        twin_of="S05-G07-001",
        mode_tags=["weibull", "raw", "interval"],
        params={
            "base_dist": "weibull",
            "transform_mode": "raw",
            "beta": 20.0,
            "gamma": 1.5,
            "query_mode": "interval",
            "u": 10.0,
            "v": 30.0,
        },
        question=(
            r"The time $X$ (in months) until corrosion perforation of a subsea pipeline follows a Weibull distribution "
            r"with scale $\beta = 20\text{ months}$ and shape $\gamma = 1.5$, i.e., $\mathbb{P}(X > x) = e^{-(x/20)^{1.5}}$ for $x \ge 0$. "
            r"What is $\mathbb{P}(10 \le X \le 30)$?"
        ),
        answer_exact="e^(-0.5^1.5) - e^(-1.5^1.5)",
        compute_fn=_ans_9,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $Y = X \sim \mathrm{Weibull}(20, 1.5)$. We seek $\mathbb{P}(10 \le X \le 30)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Using $\bar{F}_X(x) = e^{-(x/\beta)^\gamma}$, $\mathbb{P}(u \le X \le v) = e^{-(u/\beta)^\gamma} - e^{-(v/\beta)^\gamma}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"With $u = 10, v = 30, \beta = 20, \gamma = 1.5$, we get $e^{-(10/20)^{1.5}} - e^{-(30/20)^{1.5}} = e^{-0.5^{1.5}} - e^{-1.5^{1.5}}$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$e^{-0.5^{1.5}} - e^{-1.5^{1.5}}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v9)}."
        ),
    )

    # 10. twin of 002 - pareto, raw, interval
    def _ans_10() -> float:
        alpha, gamma = 200.0, 2.0
        return (alpha / 250.0) ** gamma - (alpha / 500.0) ** gamma

    v10 = _ans_10()
    pb.add(
        10,
        bucket="twin",
        twin_of="S05-G07-002",
        mode_tags=["pareto", "raw", "interval"],
        params={
            "base_dist": "pareto",
            "transform_mode": "raw",
            "alpha": 200.0,
            "gamma": 2.0,
            "query_mode": "interval",
            "u": 250.0,
            "v": 500.0,
        },
        question=(
            r"The size $X$ (in MB) of large scientific datasets on an archive follows a Pareto distribution with minimum "
            r"$\alpha = 200\text{ MB}$ and shape $\gamma = 2$, i.e., $\mathbb{P}(X > x) = (200/x)^2$ for $x \ge 200$. "
            r"What is $\mathbb{P}(250 \le X \le 500)$?"
        ),
        answer_exact="12/25",
        compute_fn=_ans_10,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $Y = X \sim \mathrm{Pareto}(200, 2)$. We seek $\mathbb{P}(250 \le X \le 500)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"For $u, v \ge \alpha$, $\mathbb{P}(u \le X \le v) = (\alpha/u)^\gamma - (\alpha/v)^\gamma$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Substituting $\alpha = 200, \gamma = 2, u = 250, v = 500$ gives "
            r"$(200/250)^2 - (200/500)^2 = (4/5)^2 - (2/5)^2 = \frac{16}{25} - \frac{4}{25} = \frac{12}{25}$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{12}{25}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v10)}."
        ),
    )

    return pb.build_list()


if __name__ == "__main__":
    rows = build()
    print(f"Built {len(rows)} valid records for S05-G07.")
