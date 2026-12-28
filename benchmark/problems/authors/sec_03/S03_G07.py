"""S03-G07: Censored & Jump-Continuous Mixed Random Variables."""

from __future__ import annotations

from fractions import Fraction
import math
import sys
from pathlib import Path

ROOT = str(Path(__file__).resolve().parents[3])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from templates.author_lib import ProblemBuilder, fmt_p


def build() -> list[dict]:
    pb = ProblemBuilder("S03-G07")

    # 1. baseline: exp, right, point_mass
    def _ans_1() -> float:
        return math.exp(-1.5)

    v1 = _ans_1()
    pb.add(
        1,
        bucket="baseline",
        mode_tags=["exp", "right", "point_mass"],
        params={
            "base_dist": "exp",
            "lam": 0.5,
            "a": None,
            "b": None,
            "x0": None,
            "gamma": None,
            "censor_mode": "right",
            "threshold": 3,
            "query_mode": "point_mass",
            "t1": None,
            "t2": None,
            "kappa": None,
        },
        question=(
            r"A sensor's true lifetime $X$ (in years) is exponentially distributed with rate $\lambda = 0.5$ (mean $2$ years). "
            r"Because the study ends at $M = 3$ years, the observed lifetime is $Y = \min(X, 3)$. "
            r"What is the exact probability mass $\mathbb{P}(Y = 3)$?"
        ),
        answer_exact="e^(-1.5)",
        compute_fn=_ans_1,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X \sim \mathrm{Exp}(0.5)$ with $F_X(x) = 1 - e^{-0.5x}$ for $x \ge 0$, and $Y = \min(X, 3)$. We seek $\mathbb{P}(Y = 3)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"For right-censoring $Y = \min(X, M)$, the jump point mass at $M$ equals the survival probability $\mathbb{P}(Y = M) = \mathbb{P}(X \ge M) = 1 - F_X(M)$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Substituting $\lambda = 0.5$ and $M = 3$:"
            "\n"
            r"$$\mathbb{P}(Y = 3) = e^{-0.5 \cdot 3} = e^{-1.5}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$e^{-1.5}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the expression gives {fmt_p(v1)}."
        ),
    )

    # 2. baseline: unif, left, cdf
    def _ans_2() -> float:
        val = Fraction(7, 10)
        return float(val)

    v2 = _ans_2()
    pb.add(
        2,
        bucket="baseline",
        mode_tags=["unif", "left", "cdf"],
        params={
            "base_dist": "unif",
            "lam": None,
            "a": 0,
            "b": 10,
            "x0": None,
            "gamma": None,
            "censor_mode": "left",
            "threshold": 4,
            "query_mode": "cdf",
            "t1": None,
            "t2": 7,
            "kappa": None,
        },
        question=(
            r"A raw measurement $X$ is uniformly distributed on $(0, 10)$. "
            r"A gauge applies a floor at $m = 4$, outputting $Y = \max(X, 4)$. "
            r"What is the exact probability $\mathbb{P}(Y \le 7)$?"
        ),
        answer_exact="7/10",
        compute_fn=_ans_2,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X \sim \mathrm{U}(0, 10)$ and $Y = \max(X, 4)$. We seek $F_Y(7) = \mathbb{P}(Y \le 7)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"For left-censoring $Y = \max(X, m)$, $F_Y(t) = 0$ for $t < m$ and $F_Y(t) = F_X(t)$ for $t \ge m$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Since $t_2 = 7 \ge m = 4$:"
            "\n"
            r"$$F_Y(7) = F_X(7) = \frac{7 - 0}{10 - 0} = \frac{7}{10}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{7}{10}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v2)}."
        ),
    )

    # 3. edge_mode: pareto, right, interval
    def _ans_3() -> float:
        val = Fraction(4, 9)
        return float(val)

    v3 = _ans_3()
    pb.add(
        3,
        bucket="edge_mode",
        mode_tags=["pareto", "right", "interval"],
        params={
            "base_dist": "pareto",
            "lam": None,
            "a": None,
            "b": None,
            "x0": 2,
            "gamma": 2,
            "censor_mode": "right",
            "threshold": 6,
            "query_mode": "interval",
            "t1": 3,
            "t2": 6,
            "kappa": None,
        },
        question=(
            r"An insurance loss $X$ follows a Pareto distribution with minimum value $\alpha = 2$ and shape $\gamma = 2$, "
            r"i.e., $F_X(x) = 1 - (2/x)^2$ for $x \ge 2$ and $0$ for $x < 2$. "
            r"A policy caps the payout at $M = 6$, so the payout is $Y = \min(X, 6)$. "
            r"What is the exact probability $\mathbb{P}(3 < Y \le 6)$?"
        ),
        answer_exact="4/9",
        compute_fn=_ans_3,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X \sim \mathrm{Pareto}(2, 2)$ and $Y = \min(X, 6)$. We seek $\mathbb{P}(3 < Y \le 6)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"For $Y = \min(X, 6)$, $F_Y(t) = F_X(t)$ for $t < 6$ and $F_Y(t) = 1$ for $t \ge 6$. "
            r"By the CDF interval identity, $\mathbb{P}(3 < Y \le 6) = F_Y(6) - F_Y(3)$ (which includes the point mass at $6$)."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Here $F_Y(6) = 1$ and $F_Y(3) = F_X(3) = 1 - \left(\frac{2}{3}\right)^2 = \frac{5}{9}$. Thus:"
            "\n"
            r"$$\mathbb{P}(3 < Y \le 6) = 1 - \frac{5}{9} = \frac{4}{9}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{4}{9}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v3)}."
        ),
    )

    # 4. edge_mode: exp, right, mean_threshold
    def _ans_4() -> float:
        mu_y = 5.0 * (1.0 - math.exp(-1.0))
        return math.exp(-0.2 * mu_y)

    v4 = _ans_4()
    pb.add(
        4,
        bucket="edge_mode",
        mode_tags=["exp", "right", "mean_threshold"],
        params={
            "base_dist": "exp",
            "lam": 0.2,
            "a": None,
            "b": None,
            "x0": None,
            "gamma": None,
            "censor_mode": "right",
            "threshold": 5,
            "query_mode": "mean_threshold",
            "t1": None,
            "t2": None,
            "kappa": 1.0,
        },
        question=(
            r"A car component's failure time $X$ (in years) is exponentially distributed with rate $\lambda = 0.2$ (mean $5$ years). "
            r"A warranty covers the component up to $M = 5$ years, so the covered duration is $Y = \min(X, 5)$ with mean $\mu_Y = \mathbb{E}[Y]$. "
            r"What is the exact probability $\mathbb{P}(Y > \mu_Y)$?"
        ),
        answer_exact="e^(-(1 - e^(-1)))",
        compute_fn=_ans_4,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X \sim \mathrm{Exp}(0.2)$ and $Y = \min(X, 5) \ge 0$. We seek $\mathbb{P}(Y > \mu_Y)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Using the tail-integral expectation formula for non-negative random variables, $\mu_Y = \int_0^\infty (1 - F_Y(t))\,dt = \int_0^M e^{-\lambda t}\,dt = \frac{1 - e^{-\lambda M}}{\lambda}$. "
            r"Since $\mu_Y < M$, $\mathbb{P}(Y > \mu_Y) = \mathbb{P}(X > \mu_Y) = e^{-\lambda \mu_Y}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"With $\lambda = 0.2$ and $M = 5$, $\lambda M = 1$, so:"
            "\n"
            r"$$\mu_Y = \frac{1 - e^{-1}}{0.2} = 5(1 - e^{-1}) \approx 3.160603 < 5.$$"
            "\n"
            r"Therefore:"
            "\n"
            r"$$\mathbb{P}(Y > \mu_Y) = e^{-0.2 \cdot 5(1 - e^{-1})} = e^{-(1 - e^{-1})}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$e^{-(1 - e^{-1})}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the expression gives {fmt_p(v4)}."
        ),
    )

    # 5. edge_mode: unif, right, mean_threshold
    def _ans_5() -> float:
        mu_y = Fraction(6) - Fraction(36, 20)
        assert mu_y == Fraction(21, 5)
        val = 1 - mu_y / 10
        assert val == Fraction(29, 50)
        return float(val)

    v5 = _ans_5()
    pb.add(
        5,
        bucket="edge_mode",
        mode_tags=["unif", "right", "mean_threshold"],
        params={
            "base_dist": "unif",
            "lam": None,
            "a": 0,
            "b": 10,
            "x0": None,
            "gamma": None,
            "censor_mode": "right",
            "threshold": 6,
            "query_mode": "mean_threshold",
            "t1": None,
            "t2": None,
            "kappa": 1.0,
        },
        question=(
            r"A task's raw duration $X$ (in hours) is uniformly distributed on $(0, 10)$. "
            r"A timeout aborts the task at $M = 6$ hours, so the observed runtime is $Y = \min(X, 6)$ with mean $\mu_Y = \mathbb{E}[Y]$. "
            r"What is the exact probability $\mathbb{P}(Y > \mu_Y)$?"
        ),
        answer_exact="29/50",
        compute_fn=_ans_5,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X \sim \mathrm{U}(0, 10)$ and $Y = \min(X, 6)$. We seek $\mathbb{P}(Y > \mu_Y)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By the tail-integral formula on $[0, 6]$, $\mu_Y = \int_0^6 \left(1 - \frac{t}{10}\right)dt = M - \frac{M^2}{20}$. Then $\mathbb{P}(Y > \mu_Y) = 1 - \frac{\mu_Y}{10}$ since $\mu_Y < 6$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Substituting $M = 6$:"
            "\n"
            r"$$\mu_Y = 6 - \frac{36}{20} = 6 - 1.8 = 4.2 = \frac{21}{5}.$$"
            "\n"
            r"Since $4.2 < 6$, $\mathbb{P}(Y > 4.2) = \mathbb{P}(X > 4.2) = 1 - \frac{4.2}{10} = 0.58 = \frac{29}{50}$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{29}{50}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v5)}."
        ),
    )

    # 6. edge_mode: pareto, left, mean_threshold
    def _ans_6() -> float:
        mu_y = Fraction(4) + Fraction(8, 2 * 16)
        assert mu_y == Fraction(17, 4)
        val = (Fraction(2) / mu_y) ** 3
        assert val == Fraction(512, 4913)
        return float(val)

    v6 = _ans_6()
    pb.add(
        6,
        bucket="edge_mode",
        mode_tags=["pareto", "left", "mean_threshold"],
        params={
            "base_dist": "pareto",
            "lam": None,
            "a": None,
            "b": None,
            "x0": 2,
            "gamma": 3,
            "censor_mode": "left",
            "threshold": 4,
            "query_mode": "mean_threshold",
            "t1": None,
            "t2": None,
            "kappa": 1.0,
        },
        question=(
            r"A bandwidth demand $X$ follows a Pareto distribution with minimum value $\alpha = 2$ and shape $\gamma = 3$, "
            r"i.e., $\mathbb{P}(X > x) = (2/x)^3$ for $x \ge 2$. "
            r"A minimum allocation $m = 4$ is enforced, giving $Y = \max(X, 4)$ with mean $\mu_Y = \mathbb{E}[Y]$. "
            r"What is the exact probability $\mathbb{P}(Y > \mu_Y)$?"
        ),
        answer_exact="512/4913",
        compute_fn=_ans_6,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X \sim \mathrm{Pareto}(2, 3)$ and $Y = \max(X, 4) \ge 4$. We seek $\mathbb{P}(Y > \mu_Y)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Using the tail-integral formula, $\mu_Y = m + \int_m^\infty \mathbb{P}(X > t)\,dt = 4 + \int_4^\infty (2/t)^3\,dt$. "
            r"Since $\mu_Y > 4$, $\mathbb{P}(Y > \mu_Y) = \mathbb{P}(X > \mu_Y) = (2/\mu_Y)^3$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Computing the integral:"
            "\n"
            r"$$\mu_Y = 4 + 8 \int_4^\infty t^{-3}\,dt = 4 + 8\left[\frac{-1}{2t^2}\right]_4^\infty = 4 + \frac{8}{32} = 4 + \frac{1}{4} = \frac{17}{4} = 4.25.$$"
            "\n"
            r"Therefore:"
            "\n"
            r"$$\mathbb{P}(Y > 4.25) = \left(\frac{2}{17/4}\right)^3 = \left(\frac{8}{17}\right)^3 = \frac{512}{4913}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{512}{4913}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v6)}."
        ),
    )

    # 7. trap: exp, left, interval (interval_spanning_left_jump)
    def _ans_7() -> float:
        return 1.0 - math.exp(-2.0)

    v7 = _ans_7()
    pb.add(
        7,
        bucket="trap",
        trap_tag="interval_spanning_left_jump",
        mode_tags=["exp", "left", "interval"],
        params={
            "base_dist": "exp",
            "lam": 0.5,
            "a": None,
            "b": None,
            "x0": None,
            "gamma": None,
            "censor_mode": "left",
            "threshold": 2,
            "query_mode": "interval",
            "t1": 1,
            "t2": 4,
            "kappa": None,
        },
        question=(
            r"A raw waiting time $X$ is exponentially distributed with rate $\lambda = 0.5$ (mean $2$). "
            r"A billing system enforces a minimum charge of $m = 2$, recording $Y = \max(X, 2)$. "
            r"What is the exact probability $\mathbb{P}(1 < Y \le 4)$?"
        ),
        answer_exact="1 - e^(-2)",
        compute_fn=_ans_7,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X \sim \mathrm{Exp}(0.5)$ and $Y = \max(X, 2)$. We seek $\mathbb{P}(1 < Y \le 4)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"For $Y = \max(X, 2)$, $F_Y(t) = 0$ for $t < 2$ and $F_Y(t) = 1 - e^{-0.5t}$ for $t \ge 2$. "
            r"Notice that $(1, 4]$ contains the jump point $m = 2$, so $\mathbb{P}(1 < Y \le 4) = F_Y(4) - F_Y(1)$ includes $\mathbb{P}(Y = 2)$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Since $1 < 2$, $F_Y(1) = 0$, and $F_Y(4) = 1 - e^{-0.5(4)} = 1 - e^{-2}$. Thus:"
            "\n"
            r"$$\mathbb{P}(1 < Y \le 4) = F_Y(4) - F_Y(1) = 1 - e^{-2}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$1 - e^{-2}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the expression gives {fmt_p(v7)}."
        ),
    )

    # 8. trap: pareto, right, mean_threshold (right_censor_mean_vs_uncensored_mean)
    def _ans_8() -> float:
        mu_y = Fraction(9, 2)
        thr = Fraction(4, 5) * mu_y
        assert thr == Fraction(18, 5)
        val = (Fraction(3) / thr) ** 2
        assert val == Fraction(25, 36)
        return float(val)

    v8 = _ans_8()
    pb.add(
        8,
        bucket="trap",
        trap_tag="right_censor_mean_vs_uncensored_mean",
        mode_tags=["pareto", "right", "mean_threshold"],
        params={
            "base_dist": "pareto",
            "lam": None,
            "a": None,
            "b": None,
            "x0": 3,
            "gamma": 2,
            "censor_mode": "right",
            "threshold": 6,
            "query_mode": "mean_threshold",
            "t1": None,
            "t2": None,
            "kappa": 0.8,
        },
        question=(
            r"A repair cost $X$ follows a Pareto distribution with minimum value $\alpha = 3$ and shape $\gamma = 2$, "
            r"i.e., $\mathbb{P}(X > x) = (3/x)^2$ for $x \ge 3$. "
            r"A service contract caps the cost at $M = 6$, so the billed cost is $Y = \min(X, 6)$ with mean $\mu_Y = \mathbb{E}[Y]$. "
            r"What is the exact probability $\mathbb{P}(Y > 0.8\,\mu_Y)$?"
        ),
        answer_exact="25/36",
        compute_fn=_ans_8,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X \sim \mathrm{Pareto}(3, 2)$ and $Y = \min(X, 6)$. Note that $\mathbb{E}[X] = \frac{\gamma \alpha}{\gamma - 1} = 6$, whereas the censored mean $\mu_Y = \mathbb{E}[Y]$ is strictly smaller. We seek $\mathbb{P}(Y > 0.8\,\mu_Y)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Use the right-censored Pareto mean formula $\mu_Y = x_0 + \frac{x_0}{\gamma - 1}\left[1 - \left(\frac{x_0}{M}\right)^{\gamma - 1}\right]$, then evaluate $\mathbb{P}(Y > 0.8\,\mu_Y) = \left(\frac{x_0}{0.8\,\mu_Y}\right)^\gamma$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"With $x_0 = 3$, $\gamma = 2$, and $M = 6$:"
            "\n"
            r"$$\mu_Y = 3 + \frac{3}{1}\left(1 - \frac{3}{6}\right) = 3 + 1.5 = 4.5 = \frac{9}{2}.$$"
            "\n"
            r"Thus the threshold is $0.8\,\mu_Y = 0.8(4.5) = 3.6 \in (3, 6)$, giving:"
            "\n"
            r"$$\mathbb{P}(Y > 3.6) = \mathbb{P}(X > 3.6) = \left(\frac{3}{3.6}\right)^2 = \left(\frac{5}{6}\right)^2 = \frac{25}{36}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{25}{36}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v8)}."
        ),
    )

    # 9. twin of S03-G07-001: exp, right, point_mass
    def _ans_9() -> float:
        return math.exp(-1.6)

    v9 = _ans_9()
    pb.add(
        9,
        bucket="twin",
        twin_of="S03-G07-001",
        mode_tags=["exp", "right", "point_mass"],
        params={
            "base_dist": "exp",
            "lam": 0.4,
            "a": None,
            "b": None,
            "x0": None,
            "gamma": None,
            "censor_mode": "right",
            "threshold": 4,
            "query_mode": "point_mass",
            "t1": None,
            "t2": None,
            "kappa": None,
        },
        question=(
            r"A clinical trial follow-up time until recovery $X$ (in months) is exponentially distributed with rate $\lambda = 0.4$ (mean $2.5$ months). "
            r"Patients are observed up to $M = 4$ months, so the recorded time is $Y = \min(X, 4)$. "
            r"What is the exact probability mass $\mathbb{P}(Y = 4)$?"
        ),
        answer_exact="e^(-1.6)",
        compute_fn=_ans_9,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X \sim \mathrm{Exp}(0.4)$ and $Y = \min(X, 4)$. We seek $\mathbb{P}(Y = 4)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"For right-censoring $Y = \min(X, M)$, $\mathbb{P}(Y = M) = \mathbb{P}(X \ge M) = e^{-\lambda M}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Substituting $\lambda = 0.4$ and $M = 4$:"
            "\n"
            r"$$\mathbb{P}(Y = 4) = e^{-0.4 \cdot 4} = e^{-1.6}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$e^{-1.6}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the expression gives {fmt_p(v9)}."
        ),
    )

    # 10. twin of S03-G07-007: exp, left, interval
    def _ans_10() -> float:
        return 1.0 - math.exp(-2.0)

    v10 = _ans_10()
    pb.add(
        10,
        bucket="twin",
        twin_of="S03-G07-007",
        mode_tags=["exp", "left", "interval"],
        params={
            "base_dist": "exp",
            "lam": 0.25,
            "a": None,
            "b": None,
            "x0": None,
            "gamma": None,
            "censor_mode": "left",
            "threshold": 4,
            "query_mode": "interval",
            "t1": 2,
            "t2": 8,
            "kappa": None,
        },
        question=(
            r"An acoustic signal's raw duration $X$ (in seconds) is exponentially distributed with rate $\lambda = 0.25$ (mean $4$ seconds). "
            r"A recorder pads any shorter signal to a minimum of $m = 4$ seconds, outputting $Y = \max(X, 4)$. "
            r"What is the exact probability $\mathbb{P}(2 < Y \le 8)$?"
        ),
        answer_exact="1 - e^(-2)",
        compute_fn=_ans_10,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X \sim \mathrm{Exp}(0.25)$ and $Y = \max(X, 4)$. We seek $\mathbb{P}(2 < Y \le 8)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Since $F_Y(t) = 0$ for $t < 4$ and $F_Y(t) = 1 - e^{-0.25t}$ for $t \ge 4$, $\mathbb{P}(2 < Y \le 8) = F_Y(8) - F_Y(2)$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Because $2 < 4$, $F_Y(2) = 0$, and $F_Y(8) = 1 - e^{-0.25(8)} = 1 - e^{-2}$. Thus:"
            "\n"
            r"$$\mathbb{P}(2 < Y \le 8) = 1 - e^{-2}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$1 - e^{-2}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the expression gives {fmt_p(v10)}."
        ),
    )

    return pb.build_list()


if __name__ == "__main__":
    rows = build()
    print(f"Built {len(rows)} valid records for S03-G07.")
