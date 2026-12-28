"""Pure-analytical problem builder for S05-G08: Monotone Univariate Transformations, Lognormal & Inverse-Transform Sampling."""

from __future__ import annotations

import math
from fractions import Fraction
import sys
from pathlib import Path
from scipy.stats import norm as scipy_norm

ROOT = str(Path(__file__).resolve().parents[3])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from templates.author_lib import ProblemBuilder, fmt_p


def build() -> list[dict]:
    pb = ProblemBuilder("S05-G08")

    # 1. baseline - normal, exp, interval (direct Lognormal)
    def _ans_1() -> float:
        mu, sigma = 2.0, 0.5
        return float(
            scipy_norm.cdf((math.log(12.0) - mu) / sigma)
            - scipy_norm.cdf((math.log(5.0) - mu) / sigma)
        )

    v1 = _ans_1()
    pb.add(
        1,
        bucket="baseline",
        mode_tags=["normal", "exp", "interval"],
        params={
            "base_dist": "normal",
            "transform_mode": "exp",
            "mu": 2.0,
            "sigma": 0.5,
            "query_mode": "interval",
            "u": 5.0,
            "v": 12.0,
        },
        question=(
            r"Let $X \sim \mathrm{N}(2.0, 0.5^2)$ be normally distributed with mean $\mu = 2.0$ and standard deviation "
            r"$\sigma = 0.5$ (variance $\sigma^2 = 0.25$), and define the Lognormal variable $Y = e^X$. "
            r"What is $\mathbb{P}(5.0 \le Y \le 12.0)$?"
        ),
        answer_exact="Phi((ln(12) - 2)/0.5) - Phi((ln(5) - 2)/0.5)",
        compute_fn=_ans_1,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X \sim \mathrm{N}(2.0, 0.5^2)$ and $Y = e^X$. We seek $\mathbb{P}(5.0 \le Y \le 12.0)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Since $\psi(x) = e^x$ is strictly increasing, $\{u \le e^X \le v\} = \{\ln u \le X \le \ln v\}$ for $0 < u < v$. "
            r"Standardizing gives $\mathbb{P}(u \le Y \le v) = \Phi\!\left(\frac{\ln v - \mu}{\sigma}\right) - \Phi\!\left(\frac{\ln u - \mu}{\sigma}\right)$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"With $\mu = 2.0, \sigma = 0.5, u = 5.0, v = 12.0$: "
            r"$z_u = \frac{\ln 5 - 2}{0.5} \approx -0.781124$ and $z_v = \frac{\ln 12 - 2}{0.5} \approx 0.969813$. "
            r"Thus $\mathbb{P}(5 \le Y \le 12) = \Phi(z_v) - \Phi(z_u)$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\Phi\!\left(\frac{\ln 12 - 2}{0.5}\right) - \Phi\!\left(\frac{\ln 5 - 2}{0.5}\right)$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v1)}."
        ),
    )

    # 2. baseline - uniform, tan, interval (Cauchy)
    def _ans_2() -> float:
        val = (math.atan(math.sqrt(3.0)) - math.atan(-1.0)) / math.pi
        assert abs(val - 7.0 / 12.0) < 1e-12
        return val

    v2 = _ans_2()
    pb.add(
        2,
        bucket="baseline",
        mode_tags=["uniform", "tan", "interval"],
        params={
            "base_dist": "uniform",
            "transform_mode": "tan",
            "a": -math.pi / 2.0,
            "b": math.pi / 2.0,
            "query_mode": "interval",
            "u": -1.0,
            "v": math.sqrt(3.0),
        },
        question=(
            r"A rotating lighthouse beam sweeps at a uniformly random angle $\Theta \sim \mathrm{U}(-\pi/2, \pi/2)$ "
            r"measured from the perpendicular to a straight coastline $1\text{ km}$ away, hitting the coastline at position "
            r"$Y = \tan\Theta$ (in km). What is $\mathbb{P}(-1 \le Y \le \sqrt{3})$?"
        ),
        answer_exact="7/12",
        compute_fn=_ans_2,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $\Theta \sim \mathrm{U}(-\pi/2, \pi/2)$ and $Y = \tan\Theta$. We seek $\mathbb{P}(-1 \le Y \le \sqrt{3})$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Since $\tan\theta$ is strictly increasing on $(-\pi/2, \pi/2)$, $Y$ follows a standard Cauchy distribution "
            r"with CDF $F_Y(y) = \frac{1}{\pi}\arctan(y) + \frac{1}{2}$, so "
            r"$\mathbb{P}(u \le Y \le v) = \frac{\arctan(v) - \arctan(u)}{\pi}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"With $u = -1$ and $v = \sqrt{3}$, $\arctan(-1) = -\frac{\pi}{4}$ and $\arctan(\sqrt{3}) = \frac{\pi}{3}$. "
            r"Thus $\mathbb{P}(-1 \le Y \le \sqrt{3}) = \frac{\pi/3 - (-\pi/4)}{\pi} = \frac{1}{3} + \frac{1}{4} = \frac{7}{12}$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{7}{12}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v2)}."
        ),
    )

    # 3. edge_mode - exp, log_base, interval
    def _ans_3() -> float:
        alpha, b_log = 2.0, 2.0
        return math.exp(-alpha * (b_log ** (-1.0))) - math.exp(-alpha * (b_log ** 1.0))

    v3 = _ans_3()
    pb.add(
        3,
        bucket="edge_mode",
        mode_tags=["exp", "log_base", "interval"],
        params={
            "base_dist": "exp",
            "transform_mode": "log_base",
            "alpha": 2.0,
            "b_log": 2.0,
            "query_mode": "interval",
            "u": -1.0,
            "v": 1.0,
        },
        question=(
            r"A signal amplitude $X$ is exponentially distributed with rate $\alpha = 2.0$ (mean $1/\alpha = 0.5$). "
            r"Define the octave-scale measurement $Y = \log_2 X$. What is $\mathbb{P}(-1 \le Y \le 1)$?"
        ),
        answer_exact="e^(-1) - e^(-4)",
        compute_fn=_ans_3,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X \sim \mathrm{Exp}(2)$ and $Y = \log_2 X$. We seek $\mathbb{P}(-1 \le Y \le 1)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Since $\log_2 x$ is strictly increasing on $(0, \infty)$, $\{-1 \le \log_2 X \le 1\} = \{2^{-1} \le X \le 2^1\}$. "
            r"Using $F_X(x) = 1 - e^{-\alpha x}$, $\mathbb{P}(u \le Y \le v) = e^{-\alpha b_{\text{log}}^u} - e^{-\alpha b_{\text{log}}^v}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"With $\alpha = 2$, $b_{\text{log}} = 2$, $u = -1$, and $v = 1$, $2^{-1} = 0.5$ and $2^1 = 2$, so "
            r"$\mathbb{P}(0.5 \le X \le 2) = e^{-2(0.5)} - e^{-2(2)} = e^{-1} - e^{-4}$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$e^{-1} - e^{-4}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v3)}."
        ),
    )

    # 4. edge_mode - pareto, log_base, interval
    def _ans_4() -> float:
        val = Fraction(3, 4) ** 2 - Fraction(3, 9) ** 2
        assert val == Fraction(65, 144)
        return float(val)

    v4 = _ans_4()
    pb.add(
        4,
        bucket="edge_mode",
        mode_tags=["pareto", "log_base", "interval"],
        params={
            "base_dist": "pareto",
            "transform_mode": "log_base",
            "alpha": 3.0,
            "gamma": 2.0,
            "b_log": math.e,
            "query_mode": "interval",
            "u": math.log(4.0),
            "v": math.log(9.0),
        },
        question=(
            r"Let $X$ follow a Pareto distribution with minimum value $\alpha = 3$ and shape $\gamma = 2$, "
            r"i.e., $\mathbb{P}(X > x) = (3/x)^2$ for $x \ge 3$. Define $Y = \ln X$ (natural logarithm, base $e$). "
            r"What is $\mathbb{P}(\ln 4 \le Y \le \ln 9)$?"
        ),
        answer_exact="65/144",
        compute_fn=_ans_4,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X \sim \mathrm{Pareto}(3, 2)$ and $Y = \ln X$. We seek $\mathbb{P}(\ln 4 \le Y \le \ln 9)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Since $\ln x$ is strictly increasing, $\{\ln 4 \le \ln X \le \ln 9\} = \{4 \le X \le 9\}$, "
            r"and $\mathbb{P}(u_x \le X \le v_x) = (\alpha/u_x)^\gamma - (\alpha/v_x)^\gamma$ for $u_x, v_x \ge \alpha$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"With $\alpha = 3, \gamma = 2, e^u = 4, e^v = 9$: "
            r"$\mathbb{P}(4 \le X \le 9) = \left(\frac{3}{4}\right)^2 - \left(\frac{3}{9}\right)^2 = \frac{9}{16} - \frac{1}{9} = \frac{81 - 16}{144} = \frac{65}{144}$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{65}{144}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v4)}."
        ),
    )

    # 5. edge_mode - uniform, inv_cdf (burr_lomax), interval
    def _ans_5() -> float:
        beta, gamma = 5.0, 2.0
        val = (1.0 + 5.0 / beta) ** (-gamma) - (1.0 + 15.0 / beta) ** (-gamma)
        assert abs(val - 3.0 / 16.0) < 1e-12
        return val

    v5 = _ans_5()
    pb.add(
        5,
        bucket="edge_mode",
        mode_tags=["uniform", "inv_cdf", "burr_lomax", "interval"],
        params={
            "base_dist": "uniform",
            "transform_mode": "inv_cdf",
            "a": 0.0,
            "b": 1.0,
            "inv_cdf_family": "burr_lomax",
            "inv_beta": 5.0,
            "inv_gamma": 2.0,
            "query_mode": "interval",
            "u": 5.0,
            "v": 15.0,
        },
        question=(
            r"Let $U \sim \mathrm{U}(0, 1)$, and generate a synthetic claim severity $Y$ by the inverse-transform formula "
            r"$Y = 5\bigl((1 - U)^{-1/2} - 1\bigr)$ (which corresponds to the Burr/Lomax target CDF "
            r"$F_{\text{target}}(y) = 1 - (1 + y/5)^{-2}$ for $y \ge 0$, with $\beta = 5, \gamma = 2$). "
            r"What is $\mathbb{P}(5 \le Y \le 15)$?"
        ),
        answer_exact="3/16",
        compute_fn=_ans_5,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $U \sim \mathrm{U}(0, 1)$ and $Y = F_{\text{target}}^{-1}(U) = \beta((1-U)^{-1/\gamma} - 1)$ with $\beta = 5, \gamma = 2$. "
            r"We seek $\mathbb{P}(5 \le Y \le 15)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By the inverse-transform theorem, $Y$ has CDF $F_{\text{target}}(y) = 1 - (1 + y/\beta)^{-\gamma}$ for $y \ge 0$. "
            r"Thus $\mathbb{P}(u \le Y \le v) = (1 + u/\beta)^{-\gamma} - (1 + v/\beta)^{-\gamma}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Substituting $u = 5, v = 15, \beta = 5, \gamma = 2$ gives "
            r"$\mathbb{P}(5 \le Y \le 15) = (1 + 1)^{-2} - (1 + 3)^{-2} = \frac{1}{4} - \frac{1}{16} = \frac{3}{16}$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{3}{16}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v5)}."
        ),
    )

    # 6. edge_mode - uniform, inv_cdf (power_unit), mean_multiple
    def _ans_6() -> float:
        p_inv, km = 3.0, 0.8
        ey = p_inv / (p_inv + 1.0)  # 0.75
        thresh = km * ey  # 0.6
        return 1.0 - (thresh ** p_inv)

    v6 = _ans_6()
    pb.add(
        6,
        bucket="edge_mode",
        mode_tags=["uniform", "inv_cdf", "power_unit", "mean_multiple"],
        params={
            "base_dist": "uniform",
            "transform_mode": "inv_cdf",
            "a": 0.0,
            "b": 1.0,
            "inv_cdf_family": "power_unit",
            "inv_p": 3.0,
            "query_mode": "mean_multiple",
            "k_m": 0.8,
        },
        question=(
            r"Let $U \sim \mathrm{U}(0, 1)$, and define $Y = U^{1/3}$ (inverse-transform sampling for the power-unit CDF "
            r"$F_{\text{target}}(y) = y^3$ on $(0, 1)$, with exponent $p = 3$). "
            r"Compute $\mathbb{E}[Y]$ and find $\mathbb{P}(Y > 0.8\,\mathbb{E}[Y])$."
        ),
        answer_exact="98/125",
        compute_fn=_ans_6,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $U \sim \mathrm{U}(0, 1)$ and $Y = U^{1/3}$, so $F_Y(y) = y^3$ on $(0, 1)$ ($p = 3$). "
            r"We seek $\mathbb{P}(Y > 0.8\,\mathbb{E}[Y])$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"The PDF of $Y$ is $f_Y(y) = p y^{p-1}$ on $(0, 1)$, giving $\mathbb{E}[Y] = \int_0^1 p y^p\,dy = \frac{p}{p + 1}$. "
            r"Then $\mathbb{P}(Y > k_{\text{m}}\mathbb{E}[Y]) = 1 - (k_{\text{m}}\mathbb{E}[Y])^p$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"With $p = 3$, $\mathbb{E}[Y] = \frac{3}{4} = 0.75$, so $0.8\,\mathbb{E}[Y] = 0.8 \times 0.75 = 0.6$. "
            r"Hence $\mathbb{P}(Y > 0.6) = 1 - 0.6^3 = 1 - \frac{27}{125} = \frac{98}{125}$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{98}{125}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v6)}."
        ),
    )

    # 7. edge_mode - uniform, log_base (b_log = 1/e), mean_multiple
    def _ans_7() -> float:
        return math.exp(-1.5)

    v7 = _ans_7()
    pb.add(
        7,
        bucket="edge_mode",
        mode_tags=["uniform", "log_base", "mean_multiple"],
        params={
            "base_dist": "uniform",
            "transform_mode": "log_base",
            "a": 0.0,
            "b": 1.0,
            "b_log": 1.0 / math.e,
            "query_mode": "mean_multiple",
            "k_m": 1.5,
        },
        question=(
            r"Let $X \sim \mathrm{U}(0, 1)$ and define $Y = -\ln X$ (equivalently $\log_{1/e} X$). "
            r"Find the distribution and mean $\mathbb{E}[Y]$, and compute $\mathbb{P}(Y > 1.5\,\mathbb{E}[Y])$."
        ),
        answer_exact="e^(-1.5)",
        compute_fn=_ans_7,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X \sim \mathrm{U}(0, 1)$ and $Y = -\ln X$. We seek $\mathbb{P}(Y > 1.5\,\mathbb{E}[Y])$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"For $y \ge 0$, $\mathbb{P}(Y > y) = \mathbb{P}(-\ln X > y) = \mathbb{P}(X < e^{-y}) = e^{-y}$, "
            r"so $Y \sim \mathrm{Exp}(1)$ with $\mathbb{E}[Y] = 1$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"With $\mathbb{E}[Y] = 1$ and $k_{\text{m}} = 1.5$, $\mathbb{P}(Y > 1.5\,\mathbb{E}[Y]) = \mathbb{P}(Y > 1.5) = e^{-1.5}$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$e^{-1.5}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v7)}."
        ),
    )

    # 8. trap - lognormal_moment_matching_not_normal
    def _ans_8() -> float:
        m_y, s_y = 100.0, 50.0
        sigma2 = math.log(1.0 + (s_y / m_y) ** 2)
        sigma = math.sqrt(sigma2)
        mu = math.log(m_y) - 0.5 * sigma2
        return float(scipy_norm.cdf((math.log(120.0) - mu) / sigma))

    v8 = _ans_8()
    pb.add(
        8,
        bucket="trap",
        trap_tag="lognormal_moment_matching_not_normal",
        mode_tags=["normal", "exp", "interval"],
        params={
            "base_dist": "normal",
            "transform_mode": "exp",
            "m_y": 100.0,
            "s_y": 50.0,
            "query_mode": "interval",
            "u": 0.0,
            "v": 120.0,
        },
        question=(
            r"An insurance claim severity $Y = e^X$ follows a Lognormal distribution where $X \sim \mathrm{N}(\mu, \sigma^2)$. "
            r"Suppose $Y$ has mean $\mathbb{E}[Y] = 100$ and standard deviation $\operatorname{sd}(Y) = 50$. "
            r"Using moment matching to find $(\mu, \sigma^2)$ first, what is $\mathbb{P}(0 < Y \le 120)$?"
        ),
        answer_exact="Phi((ln(120) - (ln(100) - 0.5*ln(1.25))) / sqrt(ln(1.25)))",
        compute_fn=_ans_8,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $Y = e^X$ with $X \sim \mathrm{N}(\mu, \sigma^2)$, $\mathbb{E}[Y] = m_Y = 100$, and $\operatorname{sd}(Y) = s_Y = 50$. "
            r"We seek $\mathbb{P}(0 < Y \le 120)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"For Lognormal $Y = e^X$, $\mathbb{E}[Y] = e^{\mu + \sigma^2/2}$ and $\operatorname{Var}(Y) = (e^{\sigma^2} - 1)e^{2\mu + \sigma^2}$, "
            r"so $1 + \frac{s_Y^2}{m_Y^2} = e^{\sigma^2}$, giving $\sigma^2 = \ln\!\left(1 + \frac{s_Y^2}{m_Y^2}\right)$ and "
            r"$\mu = \ln m_Y - \frac{\sigma^2}{2}$ (note $\mu \neq \ln m_Y$!). Then $\mathbb{P}(Y \le v) = \Phi\!\left(\frac{\ln v - \mu}{\sigma}\right)$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Here $\frac{s_Y^2}{m_Y^2} = \left(\frac{50}{100}\right)^2 = 0.25$, so $\sigma^2 = \ln(1.25) \approx 0.223144$, "
            r"$\sigma = \sqrt{\ln(1.25)} \approx 0.472381$, and $\mu = \ln(100) - \frac{1}{2}\ln(1.25) \approx 4.493598$. "
            r"Standardizing $v = 120$ gives $z = \frac{\ln(120) - \mu}{\sigma} \approx 0.622156$, and $\mathbb{P}(Y \le 120) = \Phi(z)$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\Phi\!\left(\frac{\ln(120) - \ln(100) + \frac{1}{2}\ln(1.25)}{\sqrt{\ln(1.25)}}\right)$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v8)}."
        ),
    )

    # 9. trap - linear_negative_slope_reverses_bounds
    def _ans_9() -> float:
        alpha = 0.5
        return math.exp(-alpha * 2.0) - math.exp(-alpha * 4.0)

    v9 = _ans_9()
    pb.add(
        9,
        bucket="trap",
        trap_tag="linear_negative_slope_reverses_bounds",
        mode_tags=["exp", "linear", "interval"],
        params={
            "base_dist": "exp",
            "transform_mode": "linear",
            "alpha": 0.5,
            "c_1": -2.0,
            "c_0": 10.0,
            "query_mode": "interval",
            "u": 2.0,
            "v": 6.0,
        },
        question=(
            r"Let $X$ be exponentially distributed with rate $\alpha = 0.5$ (mean $2$), and define the decreasing linear "
            r"transformation $Y = -2X + 10$. What is $\mathbb{P}(2 \le Y \le 6)$?"
        ),
        answer_exact="e^(-1) - e^(-2)",
        compute_fn=_ans_9,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X \sim \mathrm{Exp}(0.5)$ and $Y = c_1 X + c_0$ with $c_1 = -2 < 0$ and $c_0 = 10$. "
            r"We seek $\mathbb{P}(2 \le Y \le 6)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Because $c_1 < 0$, $Y$ is strictly decreasing in $X$, which reverses the inequality bounds: "
            r"$u \le c_1 X + c_0 \le v \iff \frac{v - c_0}{c_1} \le X \le \frac{u - c_0}{c_1}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Solving $2 \le -2X + 10 \le 6$ gives $-8 \le -2X \le -4 \iff 2 \le X \le 4$. "
            r"Since $X \sim \mathrm{Exp}(0.5)$, $\mathbb{P}(2 \le X \le 4) = e^{-0.5(2)} - e^{-0.5(4)} = e^{-1} - e^{-2}$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$e^{-1} - e^{-2}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v9)}."
        ),
    )

    # 10. trap - lognormal_mean_multiple_uses_exp_mean
    def _ans_10() -> float:
        sigma = 0.8
        return float(1.0 - scipy_norm.cdf(0.5 * sigma))

    v10 = _ans_10()
    pb.add(
        10,
        bucket="trap",
        trap_tag="lognormal_mean_multiple_uses_exp_mean",
        mode_tags=["normal", "exp", "mean_multiple"],
        params={
            "base_dist": "normal",
            "transform_mode": "exp",
            "mu": 1.0,
            "sigma": 0.8,
            "query_mode": "mean_multiple",
            "k_m": 1.0,
        },
        question=(
            r"Let $X \sim \mathrm{N}(1.0, 0.8^2)$ (mean $\mu = 1.0$, standard deviation $\sigma = 0.8$, variance $0.64$), "
            r"and define $Y = e^X$. What is the probability $\mathbb{P}(Y > \mathbb{E}[Y])$ that $Y$ exceeds its own expected value?"
        ),
        answer_exact="1 - Phi(0.4)",
        compute_fn=_ans_10,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X \sim \mathrm{N}(1.0, 0.8^2)$ and $Y = e^X$. We seek $\mathbb{P}(Y > \mathbb{E}[Y])$ ($k_{\text{m}} = 1$)."
            "\n\n"
            "**2. Method & Formula**\n"
            r"For Lognormal $Y = e^X$, the mean is $\mathbb{E}[Y] = e^{\mu + \frac{1}{2}\sigma^2}$ (strictly greater than the median $e^\mu$!). "
            r"Thus $Y > \mathbb{E}[Y] \iff X > \mu + \frac{1}{2}\sigma^2 \iff \frac{X - \mu}{\sigma} > \frac{\sigma}{2}$, giving "
            r"$\mathbb{P}(Y > \mathbb{E}[Y]) = 1 - \Phi(\sigma/2)$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"With $\sigma = 0.8$, $\sigma / 2 = 0.4$, so $\mathbb{P}(Y > \mathbb{E}[Y]) = 1 - \Phi(0.4)$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$1 - \Phi(0.4)$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v10)}."
        ),
    )

    # 11. twin of 001 - normal, exp, interval (direct Lognormal)
    def _ans_11() -> float:
        mu, sigma = 3.0, 0.4
        return float(
            scipy_norm.cdf((math.log(30.0) - mu) / sigma)
            - scipy_norm.cdf((math.log(15.0) - mu) / sigma)
        )

    v11 = _ans_11()
    pb.add(
        11,
        bucket="twin",
        twin_of="S05-G08-001",
        mode_tags=["normal", "exp", "interval"],
        params={
            "base_dist": "normal",
            "transform_mode": "exp",
            "mu": 3.0,
            "sigma": 0.4,
            "query_mode": "interval",
            "u": 15.0,
            "v": 30.0,
        },
        question=(
            r"The daily trading volume $Y = e^X$ (in millions of shares) of a mid-cap stock has $\ln Y = X \sim \mathrm{N}(3.0, 0.4^2)$ "
            r"(mean $\mu = 3.0$, standard deviation $\sigma = 0.4$, variance $0.16$). "
            r"What is $\mathbb{P}(15 \le Y \le 30)$?"
        ),
        answer_exact="Phi((ln(30) - 3)/0.4) - Phi((ln(15) - 3)/0.4)",
        compute_fn=_ans_11,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X \sim \mathrm{N}(3.0, 0.4^2)$ and $Y = e^X$. We seek $\mathbb{P}(15 \le Y \le 30)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Taking logs gives $\mathbb{P}(u \le Y \le v) = \Phi\!\left(\frac{\ln v - \mu}{\sigma}\right) - \Phi\!\left(\frac{\ln u - \mu}{\sigma}\right)$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Here $z_u = \frac{\ln 15 - 3}{0.4} \approx -0.729875$ and $z_v = \frac{\ln 30 - 3}{0.4} \approx 1.002993$, so "
            r"$\mathbb{P}(15 \le Y \le 30) = \Phi(z_v) - \Phi(z_u)$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\Phi\!\left(\frac{\ln 30 - 3}{0.4}\right) - \Phi\!\left(\frac{\ln 15 - 3}{0.4}\right)$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v11)}."
        ),
    )

    # 12. twin of 008 - normal, exp, interval (moment-matched Lognormal)
    def _ans_12() -> float:
        m_y, s_y = 200.0, 80.0
        sigma2 = math.log(1.0 + (s_y / m_y) ** 2)
        sigma = math.sqrt(sigma2)
        mu = math.log(m_y) - 0.5 * sigma2
        return float(scipy_norm.cdf((math.log(180.0) - mu) / sigma))

    v12 = _ans_12()
    pb.add(
        12,
        bucket="twin",
        twin_of="S05-G08-008",
        mode_tags=["normal", "exp", "interval"],
        params={
            "base_dist": "normal",
            "transform_mode": "exp",
            "m_y": 200.0,
            "s_y": 80.0,
            "query_mode": "interval",
            "u": 0.0,
            "v": 180.0,
        },
        question=(
            r"A river's peak annual flow $Y = e^X$ (in $\text{m}^3/\text{s}$) is Lognormal with $X \sim \mathrm{N}(\mu, \sigma^2)$, "
            r"calibrated to have mean $\mathbb{E}[Y] = 200$ and standard deviation $\operatorname{sd}(Y) = 80$. "
            r"Using moment matching to find $(\mu, \sigma^2)$, what is $\mathbb{P}(0 < Y \le 180)$?"
        ),
        answer_exact="Phi((ln(180) - (ln(200) - 0.5*ln(1.16))) / sqrt(ln(1.16)))",
        compute_fn=_ans_12,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $Y = e^X$ with $X \sim \mathrm{N}(\mu, \sigma^2)$, $m_Y = 200$, and $s_Y = 80$. We seek $\mathbb{P}(0 < Y \le 180)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Matching moments gives $\sigma^2 = \ln\!\left(1 + \frac{s_Y^2}{m_Y^2}\right)$ and $\mu = \ln m_Y - \frac{\sigma^2}{2}$, "
            r"and then $\mathbb{P}(Y \le v) = \Phi\!\left(\frac{\ln v - \mu}{\sigma}\right)$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Here $\frac{s_Y^2}{m_Y^2} = \left(\frac{80}{200}\right)^2 = 0.16$, so $\sigma^2 = \ln(1.16) \approx 0.148420$, "
            r"$\sigma \approx 0.385253$, and $\mu = \ln(200) - \frac{1}{2}\ln(1.16) \approx 5.224107$. "
            r"With $v = 180$, $z = \frac{\ln(180) - \mu}{\sigma} \approx -0.080861$, giving $\mathbb{P}(Y \le 180) = \Phi(z)$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\Phi\!\left(\frac{\ln(180) - \ln(200) + \frac{1}{2}\ln(1.16)}{\sqrt{\ln(1.16)}}\right)$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v12)}."
        ),
    )

    return pb.build_list()


if __name__ == "__main__":
    rows = build()
    print(f"Built {len(rows)} valid records for S05-G08.")
