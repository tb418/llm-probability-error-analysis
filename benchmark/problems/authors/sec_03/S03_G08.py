"""S03-G08: Continuous Moment-Defined Threshold Probabilities for Laplace, Mixture & Power-Law/Beta Densities."""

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
    pb = ProblemBuilder("S03-G08")

    # 1. baseline: laplace, std_dev
    def _ans_1() -> float:
        return math.exp(-math.sqrt(2.0))

    v1 = _ans_1()
    pb.add(
        1,
        bucket="baseline",
        mode_tags=["laplace", "std_dev"],
        params={
            "dist_family": "laplace",
            "mu0": 5,
            "lam": 2,
            "alpha": None,
            "lam1": None,
            "lam2": None,
            "x0": None,
            "s": None,
            "gamma": None,
            "a": None,
            "b": None,
            "p": None,
            "q": None,
            "query_mode": "std_dev",
            "kappa": 1.0,
        },
        question=(
            r"A measurement $X$ follows a Laplace (Double Exponential) distribution with density "
            r"$f_X(x) = e^{-2|x - 5|}$ for $x \in \mathbb{R}$ (i.e., location $\mu_0 = 5$ and rate $\lambda = 2$). "
            r"Let $\mu_X = \mathbb{E}[X]$ and $\sigma_X = \sqrt{\mathbb{V}(X)}$. "
            r"What is the exact probability $\mathbb{P}(|X - \mu_X| \ge \sigma_X)$?"
        ),
        answer_exact="e^(-sqrt(2))",
        compute_fn=_ans_1,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X \sim \mathrm{Laplace}(\mu_0=5, \lambda=2)$ with PDF $f_X(x) = \frac{\lambda}{2}e^{-\lambda|x - \mu_0|}$. We seek $\mathbb{P}(|X - \mu_X| \ge \sigma_X)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By symmetry, $\mu_X = \mu_0$ and $\mathbb{V}(X) = \mathbb{E}[(X - \mu_0)^2] = \int_{-\infty}^\infty (x - \mu_0)^2 \frac{\lambda}{2}e^{-\lambda|x-\mu_0|}\,dx = \frac{2}{\lambda^2} < \infty$. "
            r"The tail probability is $\mathbb{P}(|X - \mu_0| \ge t) = e^{-\lambda t}$ for $t \ge 0$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"With $\mu_0 = 5$ and $\lambda = 2$: $\mu_X = 5$, $\mathbb{V}(X) = \frac{2}{2^2} = \frac{1}{2}$, and $\sigma_X = \frac{1}{\sqrt{2}}$. Therefore:"
            "\n"
            r"$$\mathbb{P}(|X - 5| \ge \sigma_X) = e^{-2 \cdot (1/\sqrt{2})} = e^{-\sqrt{2}}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$e^{-\sqrt{2}}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the expression gives {fmt_p(v1)}."
        ),
    )

    # 2. baseline: hyperexp, mean_multiple
    def _ans_2() -> float:
        mu = 0.5 * 1.0 + 0.5 * 0.5
        assert abs(mu - 0.75) < 1e-12
        return 0.5 * math.exp(-mu) + 0.5 * math.exp(-2.0 * mu)

    v2 = _ans_2()
    pb.add(
        2,
        bucket="baseline",
        mode_tags=["hyperexp", "mean_multiple"],
        params={
            "dist_family": "hyperexp",
            "mu0": None,
            "lam": None,
            "alpha": 0.5,
            "lam1": 1,
            "lam2": 2,
            "x0": None,
            "s": None,
            "gamma": None,
            "a": None,
            "b": None,
            "p": None,
            "q": None,
            "query_mode": "mean_multiple",
            "kappa": 1.0,
        },
        question=(
            r"A server response time $X \ge 0$ follows a two-component exponential mixture with survival function "
            r"$\mathbb{P}(X > t) = 0.5 e^{-t} + 0.5 e^{-2t}$ for $t \ge 0$. "
            r"Let $\mu_X = \mathbb{E}[X]$. What is the exact probability $\mathbb{P}(X > \mu_X)$?"
        ),
        answer_exact="0.5*e^(-3/4) + 0.5*e^(-3/2)",
        compute_fn=_ans_2,
        working=(
            "**1. Setup & Random Variables**\n"
            r"$X \ge 0$ has survival function $S_X(t) = \mathbb{P}(X > t) = 0.5 e^{-t} + 0.5 e^{-2t}$. We seek $\mathbb{P}(X > \mu_X)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Using the tail-integral expectation formula $\mu_X = \int_0^\infty \mathbb{P}(X > t)\,dt = \frac{\alpha}{\lambda_1} + \frac{1-\alpha}{\lambda_2}$, then evaluate $S_X(\mu_X)$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Integrating the survival function:"
            "\n"
            r"$$\mu_X = 0.5(1) + 0.5\left(\frac{1}{2}\right) = \frac{3}{4} = 0.75.$$"
            "\n"
            r"Substituting $t = \frac{3}{4}$ into $S_X(t)$:"
            "\n"
            r"$$\mathbb{P}(X > \mu_X) = \frac{1}{2}e^{-3/4} + \frac{1}{2}e^{-3/2}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{1}{2}e^{-3/4} + \frac{1}{2}e^{-3/2}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the expression gives {fmt_p(v2)}."
        ),
    )

    # 3. edge_mode: pareto_shifted, mean_multiple
    def _ans_3() -> float:
        val = Fraction(64, 343)
        return float(val)

    v3 = _ans_3()
    pb.add(
        3,
        bucket="edge_mode",
        mode_tags=["pareto_shifted", "mean_multiple"],
        params={
            "dist_family": "pareto_shifted",
            "mu0": None,
            "lam": None,
            "alpha": None,
            "lam1": None,
            "lam2": None,
            "x0": 2,
            "s": 2,
            "gamma": 3,
            "a": None,
            "b": None,
            "p": None,
            "q": None,
            "query_mode": "mean_multiple",
            "kappa": 1.5,
        },
        question=(
            r"A network queue delay $X$ has CDF $F_X(x) = 1 - \left(\frac{2}{x + 2}\right)^3$ for $x \ge 0$ and $0$ for $x < 0$. "
            r"Let $\mu_X = \mathbb{E}[X]$. What is the exact probability $\mathbb{P}(X > 1.5\,\mu_X)$?"
        ),
        answer_exact="64/343",
        compute_fn=_ans_3,
        working=(
            "**1. Setup & Random Variables**\n"
            r"$X \ge 0$ follows a shifted Pareto distribution with $x_0 = 2$, $s = 2$, and $\gamma = 3 > 1$, so $\mathbb{P}(X > t) = \left(\frac{2}{t + 2}\right)^3$ for $t \ge 0$. We seek $\mathbb{P}(X > 1.5\,\mu_X)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By the tail-integral formula for $X \ge 0$, $\mu_X = \int_0^\infty \left(\frac{2}{t + 2}\right)^3 dt < \infty$ (since $\gamma = 3 > 1$)."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Computing the integral:"
            "\n"
            r"$$\mu_X = 8 \int_0^\infty (t + 2)^{-3}\,dt = 8\left[-\frac{1}{2(t+2)^2}\right]_0^\infty = \frac{8}{8} = 1.$$"
            "\n"
            r"Thus $1.5\,\mu_X = 1.5$, and:"
            "\n"
            r"$$\mathbb{P}(X > 1.5) = \left(\frac{2}{1.5 + 2}\right)^3 = \left(\frac{4}{7}\right)^3 = \frac{64}{343}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{64}{343}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v3)}."
        ),
    )

    # 4. edge_mode: neg_exp, std_dev
    def _ans_4() -> float:
        return math.exp(-2.5)

    v4 = _ans_4()
    pb.add(
        4,
        bucket="edge_mode",
        mode_tags=["neg_exp", "std_dev"],
        params={
            "dist_family": "neg_exp",
            "mu0": None,
            "lam": 2,
            "alpha": 10,
            "lam1": None,
            "lam2": None,
            "x0": None,
            "s": None,
            "gamma": None,
            "a": None,
            "b": None,
            "p": None,
            "q": None,
            "query_mode": "std_dev",
            "kappa": 1.5,
        },
        question=(
            r"A continuous random variable $X$ has CDF $F_X(x) = e^{-2(10 - x)}$ for $x \le 10$ and $F_X(x) = 1$ for $x > 10$. "
            r"Let $\mu_X = \mathbb{E}[X]$ and $\sigma_X = \sqrt{\mathbb{V}(X)}$. "
            r"What is the exact probability $\mathbb{P}(|X - \mu_X| \ge 1.5\,\sigma_X)$?"
        ),
        answer_exact="e^(-2.5)",
        compute_fn=_ans_4,
        working=(
            "**1. Setup & Random Variables**\n"
            r"$X$ has a reflected/shifted exponential distribution on $(-\infty, 10]$ with $\alpha = 10$ and $\lambda = 2$. "
            r"Let $W = 10 - X$. Then $\mathbb{P}(W > w) = \mathbb{P}(X < 10 - w) = e^{-2w}$ for $w \ge 0$, so $W \sim \mathrm{Exp}(2)$. We seek $\mathbb{P}(|X - \mu_X| \ge 1.5\,\sigma_X)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Since $X = 10 - W$ with $W \sim \mathrm{Exp}(2)$, $\mu_X = 10 - \frac{1}{\lambda}$ and $\mathbb{V}(X) = \mathbb{V}(W) = \frac{1}{\lambda^2} < \infty$, so $\sigma_X = \frac{1}{\lambda}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"With $\lambda = 2$: $\mu_X = 10 - 0.5 = 9.5$ and $\sigma_X = 0.5$. "
            r"The threshold is $1.5\,\sigma_X = 0.75$, so $|X - 9.5| \ge 0.75 \iff X \le 8.75$ or $X \ge 10.25$. "
            r"Since $X \le 10$ always, $\mathbb{P}(X \ge 10.25) = 0$. Thus:"
            "\n"
            r"$$\mathbb{P}(|X - \mu_X| \ge 1.5\,\sigma_X) = F_X(8.75) = e^{-2(10 - 8.75)} = e^{-2.5}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$e^{-2.5}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the expression gives {fmt_p(v4)}."
        ),
    )

    # 5. edge_mode: beta_shifted, std_dev
    def _ans_5() -> float:
        def f5(x: Fraction) -> Fraction:
            return 4 * (x ** 3) - 3 * (x ** 4)

        val = f5(Fraction(2, 5)) + (1 - f5(Fraction(4, 5)))
        assert val == Fraction(9, 25)
        return float(val)

    v5 = _ans_5()
    pb.add(
        5,
        bucket="edge_mode",
        mode_tags=["beta_shifted", "std_dev"],
        params={
            "dist_family": "beta_shifted",
            "mu0": None,
            "lam": None,
            "alpha": None,
            "lam1": None,
            "lam2": None,
            "x0": None,
            "s": None,
            "gamma": None,
            "a": 0,
            "b": 1,
            "p": 2,
            "q": 1,
            "query_mode": "std_dev",
            "kappa": 1.0,
        },
        question=(
            r"A random proportion $X$ has density $f_X(x) = 12 x^2 (1 - x)$ for $0 < x < 1$ and $0$ elsewhere. "
            r"Let $\mu_X = \mathbb{E}[X]$ and $\sigma_X = \sqrt{\mathbb{V}(X)}$. "
            r"What is the exact probability $\mathbb{P}(|X - \mu_X| \ge \sigma_X)$?"
        ),
        answer_exact="9/25",
        compute_fn=_ans_5,
        working=(
            "**1. Setup & Random Variables**\n"
            r"$X$ has PDF $f_X(x) = 12 x^2 (1 - x)$ on $(0, 1)$ (a Beta distribution with $p = 2, q = 1$). We seek $\mathbb{P}(|X - \mu_X| \ge \sigma_X)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Integrate $\mu_X = \int_0^1 x f_X(x)\,dx$ and $\mathbb{E}[X^2] = \int_0^1 x^2 f_X(x)\,dx$ to get $\mathbb{V}(X) = \mathbb{E}[X^2] - \mu_X^2 < \infty$, then integrate $f_X(x)$ outside $(\mu_X - \sigma_X, \mu_X + \sigma_X)$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Computing the moments directly:"
            "\n"
            r"$$\mu_X = 12\int_0^1 (x^3 - x^4)\,dx = 12\left(\frac{1}{4} - \frac{1}{5}\right) = \frac{12}{20} = \frac{3}{5} = 0.6,$$"
            "\n"
            r"$$\mathbb{E}[X^2] = 12\int_0^1 (x^4 - x^5)\,dx = 12\left(\frac{1}{5} - \frac{1}{6}\right) = \frac{12}{30} = \frac{2}{5} = 0.4,$$"
            "\n"
            r"$$\mathbb{V}(X) = \frac{2}{5} - \left(\frac{3}{5}\right)^2 = \frac{10 - 9}{25} = \frac{1}{25} \implies \sigma_X = \frac{1}{5} = 0.2.$$"
            "\n"
            r"Since $F_X(x) = \int_0^x 12(t^2 - t^3)\,dt = 4x^3 - 3x^4$ on $[0, 1]$, we evaluate at $\mu_X - \sigma_X = 0.4$ and $\mu_X + \sigma_X = 0.8$:"
            "\n"
            r"$$\mathbb{P}(|X - 0.6| \ge 0.2) = F_X(0.4) + \big(1 - F_X(0.8)\big) = \left(4(0.064) - 3(0.0256)\right) + \left(1 - 4(0.512) + 3(0.4096)\right) = 0.1792 + 0.1808 = 0.36 = \frac{9}{25}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{9}{25}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v5)}."
        ),
    )

    # 6. edge_mode: hyperexp, std_dev
    def _ans_6() -> float:
        mu = 0.625
        ex2 = 0.875
        sig = math.sqrt(ex2 - mu ** 2)
        hi = mu + sig
        return 0.25 * math.exp(-hi) + 0.75 * math.exp(-2.0 * hi)

    v6 = _ans_6()
    pb.add(
        6,
        bucket="edge_mode",
        mode_tags=["hyperexp", "std_dev"],
        params={
            "dist_family": "hyperexp",
            "mu0": None,
            "lam": None,
            "alpha": 0.25,
            "lam1": 1,
            "lam2": 2,
            "x0": None,
            "s": None,
            "gamma": None,
            "a": None,
            "b": None,
            "p": None,
            "q": None,
            "query_mode": "std_dev",
            "kappa": 1.0,
        },
        question=(
            r"A job duration $X \ge 0$ follows a two-component exponential mixture with survival function "
            r"$\mathbb{P}(X > t) = 0.25 e^{-t} + 0.75 e^{-2t}$ for $t \ge 0$. "
            r"Let $\mu_X = \mathbb{E}[X]$ and $\sigma_X = \sqrt{\mathbb{V}(X)}$. "
            r"What is the exact probability $\mathbb{P}(|X - \mu_X| \ge \sigma_X)$?"
        ),
        answer_exact="0.25*e^(-(5 + sqrt(31))/8) + 0.75*e^(-(5 + sqrt(31))/4)",
        compute_fn=_ans_6,
        working=(
            "**1. Setup & Random Variables**\n"
            r"$X \ge 0$ has survival function $S_X(t) = 0.25 e^{-t} + 0.75 e^{-2t}$. We seek $\mathbb{P}(|X - \mu_X| \ge \sigma_X)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Using tail-integral moment formulas for $X \ge 0$: $\mu_X = \int_0^\infty S_X(t)\,dt$ and $\mathbb{E}[X^2] = 2\int_0^\infty t\,S_X(t)\,dt = \frac{2\alpha}{\lambda_1^2} + \frac{2(1-\alpha)}{\lambda_2^2} < \infty$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Computing $\mu_X$ and $\mathbb{E}[X^2]$:"
            "\n"
            r"$$\mu_X = 0.25(1) + 0.75\left(\frac{1}{2}\right) = \frac{5}{8} = 0.625, \qquad \mathbb{E}[X^2] = 0.25(2) + 0.75\left(\frac{2}{4}\right) = \frac{7}{8} = 0.875.$$"
            "\n"
            r"Thus $\mathbb{V}(X) = \frac{7}{8} - \left(\frac{5}{8}\right)^2 = \frac{31}{64}$ and $\sigma_X = \frac{\sqrt{31}}{8} \approx 0.695971$. "
            r"Since $\mu_X - \sigma_X = \frac{5 - \sqrt{31}}{8} < 0$ and $X \ge 0$, the lower tail has probability $0$. "
            r"With $t_+ = \mu_X + \sigma_X = \frac{5 + \sqrt{31}}{8} \approx 1.320971$:"
            "\n"
            r"$$\mathbb{P}(|X - \mu_X| \ge \sigma_X) = S_X(t_+) = 0.25 e^{-(5+\sqrt{31})/8} + 0.75 e^{-(5+\sqrt{31})/4}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$0.25 e^{-(5+\sqrt{31})/8} + 0.75 e^{-(5+\sqrt{31})/4}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the expression gives {fmt_p(v6)}."
        ),
    )

    # 7. trap: hyperexp, std_dev (mixture_variance_not_weighted_var)
    def _ans_7() -> float:
        mu = 0.5 * 1.0 + 0.5 * (1.0 / 3.0)
        ex2 = 0.5 * 2.0 + 0.5 * (2.0 / 9.0)
        sig = math.sqrt(ex2 - mu ** 2)
        hi = mu + 1.5 * sig
        return 0.5 * math.exp(-hi) + 0.5 * math.exp(-3.0 * hi)

    v7 = _ans_7()
    pb.add(
        7,
        bucket="trap",
        trap_tag="mixture_variance_not_weighted_var",
        mode_tags=["hyperexp", "std_dev"],
        params={
            "dist_family": "hyperexp",
            "mu0": None,
            "lam": None,
            "alpha": 0.5,
            "lam1": 1,
            "lam2": 3,
            "x0": None,
            "s": None,
            "gamma": None,
            "a": None,
            "b": None,
            "p": None,
            "q": None,
            "query_mode": "std_dev",
            "kappa": 1.5,
        },
        question=(
            r"A call duration $X \ge 0$ follows a two-component exponential mixture with survival function "
            r"$\mathbb{P}(X > t) = 0.5 e^{-t} + 0.5 e^{-3t}$ for $t \ge 0$. "
            r"Let $\mu_X = \mathbb{E}[X]$ and $\sigma_X = \sqrt{\mathbb{V}(X)}$. "
            r"What is the exact probability $\mathbb{P}(|X - \mu_X| \ge 1.5\,\sigma_X)$?"
        ),
        answer_exact="0.5*e^(-(2 + 3*sqrt(6)/2)/3) + 0.5*e^(-(2 + 3*sqrt(6)/2))",
        compute_fn=_ans_7,
        working=(
            "**1. Setup & Random Variables**\n"
            r"$X \ge 0$ has survival function $S_X(t) = 0.5 e^{-t} + 0.5 e^{-3t}$. We seek $\mathbb{P}(|X - \mu_X| \ge 1.5\,\sigma_X)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Use $\mathbb{V}(X) = \mathbb{E}[X^2] - (\mathbb{E}[X])^2$ (NOT the weighted average of component variances, which omits the between-component variance $\alpha(1-\alpha)(\mu_1 - \mu_2)^2$)."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Here $\mu_X = 0.5(1) + 0.5\left(\frac{1}{3}\right) = \frac{2}{3}$ and $\mathbb{E}[X^2] = 0.5(2) + 0.5\left(\frac{2}{9}\right) = \frac{10}{9} < \infty$. "
            r"Hence $\mathbb{V}(X) = \frac{10}{9} - \frac{4}{9} = \frac{6}{9} = \frac{2}{3}$ and $\sigma_X = \sqrt{\frac{2}{3}} = \frac{\sqrt{6}}{3} \approx 0.816497$. "
            r"Since $\mu_X - 1.5\,\sigma_X = \frac{2}{3} - \frac{\sqrt{6}}{2} < 0$, the lower tail is $0$. "
            r"With $t_+ = \mu_X + 1.5\,\sigma_X = \frac{2}{3} + \frac{\sqrt{6}}{2} \approx 1.891412$:"
            "\n"
            r"$$\mathbb{P}(|X - \mu_X| \ge 1.5\,\sigma_X) = S_X(t_+) = 0.5 e^{-t_+} + 0.5 e^{-3 t_+}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$0.5 e^{-(2/3 + \sqrt{6}/2)} + 0.5 e^{-(2 + 3\sqrt{6}/2)}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the expression gives {fmt_p(v7)}."
        ),
    )

    # 8. trap: pareto_shifted, std_dev (pareto_shifted_variance_and_support)
    def _ans_8() -> float:
        mu = 3.5
        sig = math.sqrt(27.0 / 4.0)
        hi = mu + sig
        return (3.0 / (hi + 1.0)) ** 3

    v8 = _ans_8()
    pb.add(
        8,
        bucket="trap",
        trap_tag="pareto_shifted_variance_and_support",
        mode_tags=["pareto_shifted", "std_dev"],
        params={
            "dist_family": "pareto_shifted",
            "mu0": None,
            "lam": None,
            "alpha": None,
            "lam1": None,
            "lam2": None,
            "x0": 3,
            "s": 1,
            "gamma": 3,
            "a": None,
            "b": None,
            "p": None,
            "q": None,
            "query_mode": "std_dev",
            "kappa": 1.0,
        },
        question=(
            r"A shifted Pareto random variable $X$ has CDF $F_X(x) = 1 - \left(\frac{3}{x + 1}\right)^3$ for $x \ge 2$ and $F_X(x) = 0$ for $x < 2$. "
            r"Let $\mu_X = \mathbb{E}[X]$ and $\sigma_X = \sqrt{\mathbb{V}(X)}$. "
            r"What is the exact probability $\mathbb{P}(|X - \mu_X| \ge \sigma_X)$?"
        ),
        answer_exact="(3 / (4.5 + 3*sqrt(3)/2))^3",
        compute_fn=_ans_8,
        working=(
            "**1. Setup & Random Variables**\n"
            r"$X$ has support $[x_0 - s, \infty) = [2, \infty)$, with $X = Y - 1$ where $Y \sim \mathrm{Pareto}(3, 3)$ ($\gamma = 3 > 2$). We seek $\mathbb{P}(|X - \mu_X| \ge \sigma_X)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Because $\gamma = 3 > 2$, both $\mathbb{E}[Y]$ and $\mathbb{V}(Y)$ are finite: $\mathbb{E}[Y] = \frac{\gamma x_0}{\gamma - 1}$ and $\mathbb{V}(Y) = \frac{x_0^2 \gamma}{(\gamma - 1)^2(\gamma - 2)}$. "
            r"Shifting by $-1$ gives $\mu_X = \mathbb{E}[Y] - 1$ and $\mathbb{V}(X) = \mathbb{V}(Y)$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"With $x_0 = 3$ and $\gamma = 3$:"
            "\n"
            r"$$\mu_X = \frac{3 \cdot 3}{3 - 1} - 1 = 4.5 - 1 = 3.5, \qquad \mathbb{V}(X) = \frac{9 \cdot 3}{4 \cdot 1} = \frac{27}{4}, \qquad \sigma_X = \frac{3\sqrt{3}}{2} \approx 2.598076.$$"
            "\n"
            r"Since $\mu_X - \sigma_X \approx 0.901924 < 2$ and $X \ge 2$, the lower tail $\mathbb{P}(X \le \mu_X - \sigma_X) = 0$. "
            r"With $t_+ = \mu_X + \sigma_X = 3.5 + \frac{3\sqrt{3}}{2} \approx 6.098076$:"
            "\n"
            r"$$\mathbb{P}(|X - \mu_X| \ge \sigma_X) = \mathbb{P}(X \ge t_+) = \left(\frac{3}{t_+ + 1}\right)^3 = \left(\frac{3}{4.5 + 3\sqrt{3}/2}\right)^3.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\left(\frac{3}{4.5 + \frac{3\sqrt{3}}{2}}\right)^3$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the expression gives {fmt_p(v8)}."
        ),
    )

    # 9. twin of S03-G08-001: laplace, std_dev
    def _ans_9() -> float:
        return math.exp(-1.5 * math.sqrt(2.0))

    v9 = _ans_9()
    pb.add(
        9,
        bucket="twin",
        twin_of="S03-G08-001",
        mode_tags=["laplace", "std_dev"],
        params={
            "dist_family": "laplace",
            "mu0": -2,
            "lam": 0.5,
            "alpha": None,
            "lam1": None,
            "lam2": None,
            "x0": None,
            "s": None,
            "gamma": None,
            "a": None,
            "b": None,
            "p": None,
            "q": None,
            "query_mode": "std_dev",
            "kappa": 1.5,
        },
        question=(
            r"A forecast error $X$ follows a Laplace (Double Exponential) distribution with density "
            r"$f_X(x) = 0.25 e^{-0.5|x + 2|}$ for $x \in \mathbb{R}$ (i.e., location $\mu_0 = -2$ and rate $\lambda = 0.5$). "
            r"Let $\mu_X = \mathbb{E}[X]$ and $\sigma_X = \sqrt{\mathbb{V}(X)}$. "
            r"What is the exact probability $\mathbb{P}(|X - \mu_X| \ge 1.5\,\sigma_X)$?"
        ),
        answer_exact="e^(-1.5*sqrt(2))",
        compute_fn=_ans_9,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X \sim \mathrm{Laplace}(\mu_0=-2, \lambda=0.5)$. We seek $\mathbb{P}(|X - \mu_X| \ge 1.5\,\sigma_X)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"For $\mathrm{Laplace}(\mu_0, \lambda)$, $\mu_X = \mu_0$, $\mathbb{V}(X) = \frac{2}{\lambda^2} < \infty$, and $\mathbb{P}(|X - \mu_0| \ge t) = e^{-\lambda t}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"With $\mu_0 = -2$ and $\lambda = 0.5$: $\mu_X = -2$, $\mathbb{V}(X) = \frac{2}{0.25} = 8$, and $\sigma_X = 2\sqrt{2}$. Thus:"
            "\n"
            r"$$\mathbb{P}(|X + 2| \ge 1.5\,\sigma_X) = e^{-0.5 \cdot 1.5 \cdot 2\sqrt{2}} = e^{-1.5\sqrt{2}}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$e^{-1.5\sqrt{2}}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the expression gives {fmt_p(v9)}."
        ),
    )

    # 10. twin of S03-G08-007: hyperexp, std_dev
    def _ans_10() -> float:
        mu = 0.4 * 1.0 + 0.6 * 0.25
        ex2 = 0.4 * 2.0 + 0.6 * (2.0 / 16.0)
        sig = math.sqrt(ex2 - mu ** 2)
        hi = mu + 1.2 * sig
        return 0.4 * math.exp(-hi) + 0.6 * math.exp(-4.0 * hi)

    v10 = _ans_10()
    pb.add(
        10,
        bucket="twin",
        twin_of="S03-G08-007",
        mode_tags=["hyperexp", "std_dev"],
        params={
            "dist_family": "hyperexp",
            "mu0": None,
            "lam": None,
            "alpha": 0.4,
            "lam1": 1,
            "lam2": 4,
            "x0": None,
            "s": None,
            "gamma": None,
            "a": None,
            "b": None,
            "p": None,
            "q": None,
            "query_mode": "std_dev",
            "kappa": 1.2,
        },
        question=(
            r"A cache lookup latency $X \ge 0$ follows a two-component exponential mixture with survival function "
            r"$\mathbb{P}(X > t) = 0.4 e^{-t} + 0.6 e^{-4t}$ for $t \ge 0$. "
            r"Let $\mu_X = \mathbb{E}[X]$ and $\sigma_X = \sqrt{\mathbb{V}(X)}$. "
            r"What is the exact probability $\mathbb{P}(|X - \mu_X| \ge 1.2\,\sigma_X)$?"
        ),
        answer_exact="0.4*e^(-(0.55 + 1.2*sqrt(0.5725))) + 0.6*e^(-4*(0.55 + 1.2*sqrt(0.5725)))",
        compute_fn=_ans_10,
        working=(
            "**1. Setup & Random Variables**\n"
            r"$X \ge 0$ has survival function $S_X(t) = 0.4 e^{-t} + 0.6 e^{-4t}$. We seek $\mathbb{P}(|X - \mu_X| \ge 1.2\,\sigma_X)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Compute $\mu_X = \frac{\alpha}{\lambda_1} + \frac{1-\alpha}{\lambda_2}$ and $\mathbb{E}[X^2] = \frac{2\alpha}{\lambda_1^2} + \frac{2(1-\alpha)}{\lambda_2^2} < \infty$, then $\mathbb{V}(X) = \mathbb{E}[X^2] - \mu_X^2$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Here $\mu_X = 0.4(1) + 0.6(0.25) = 0.55$ and $\mathbb{E}[X^2] = 0.4(2) + 0.6\left(\frac{2}{16}\right) = 0.8 + 0.075 = 0.875$. "
            r"Hence $\mathbb{V}(X) = 0.875 - 0.55^2 = 0.875 - 0.3025 = 0.5725 = \frac{229}{400}$ and $\sigma_X = \sqrt{0.5725} \approx 0.756637$. "
            r"Since $\mu_X - 1.2\,\sigma_X \approx -0.357965 < 0$, the lower tail is $0$. "
            r"With $t_+ = 0.55 + 1.2\sqrt{0.5725} \approx 1.457965$:"
            "\n"
            r"$$\mathbb{P}(|X - \mu_X| \ge 1.2\,\sigma_X) = S_X(t_+) = 0.4 e^{-t_+} + 0.6 e^{-4 t_+}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$0.4 e^{-(0.55 + 1.2\sqrt{0.5725})} + 0.6 e^{-4(0.55 + 1.2\sqrt{0.5725})}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the expression gives {fmt_p(v10)}."
        ),
    )

    return pb.build_list()


if __name__ == "__main__":
    rows = build()
    print(f"Built {len(rows)} valid records for S03-G08.")
