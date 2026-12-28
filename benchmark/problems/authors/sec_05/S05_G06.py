"""Pure-analytical problem builder for S05-G06: Beta Distribution Probabilities via Direct Parameters, Kernel & Moment Matching."""

from __future__ import annotations

import math
from fractions import Fraction
import sys
from pathlib import Path
from scipy.stats import beta as scipy_beta

ROOT = str(Path(__file__).resolve().parents[3])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from templates.author_lib import ProblemBuilder, fmt_p


def build() -> list[dict]:
    pb = ProblemBuilder("S05-G06")

    # 1. baseline - direct, interval
    def _ans_1() -> float:
        return float(scipy_beta.cdf(0.7, 3, 2) - scipy_beta.cdf(0.2, 3, 2))

    v1 = _ans_1()
    pb.add(
        1,
        bucket="baseline",
        mode_tags=["direct", "interval"],
        params={
            "mode": "direct",
            "alpha": 3.0,
            "beta": 2.0,
            "query_mode": "interval",
            "u": 0.2,
            "v": 0.7,
        },
        question=(
            r"The completion fraction $X \in (0, 1)$ of a software sprint follows a Beta distribution "
            r"$\mathrm{Beta}(\alpha, \beta)$ with shape parameters $\alpha = 3$ and $\beta = 2$ "
            r"(density $f_X(x) = \frac{\Gamma(\alpha+\beta)}{\Gamma(\alpha)\Gamma(\beta)} x^{\alpha-1}(1-x)^{\beta-1}$ for $0 < x < 1$). "
            r"What is $\mathbb{P}(0.2 \le X \le 0.7)$?"
        ),
        answer_exact="1249/2000",
        compute_fn=_ans_1,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X \sim \mathrm{Beta}(3, 2)$ on $(0, 1)$. We seek $\mathbb{P}(0.2 \le X \le 0.7)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"The normalizing constant is $\frac{1}{B(3, 2)} = \frac{4!}{2!\,1!} = 12$, so $f_X(x) = 12 x^2 (1 - x) = 12x^2 - 12x^3$. "
            r"Integrating gives $F_X(x) = I_x(3, 2) = 4x^3 - 3x^4$ for $x \in [0, 1]$, and $\mathbb{P}(u \le X \le v) = F_X(v) - F_X(u)$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Evaluating at $v = 0.7$ and $u = 0.2$: "
            r"$F_X(0.7) = 4(0.343) - 3(0.2401) = 1.372 - 0.7203 = 0.6517$, and "
            r"$F_X(0.2) = 4(0.008) - 3(0.0016) = 0.032 - 0.0048 = 0.0272$. "
            r"Subtracting gives $0.6517 - 0.0272 = 0.6245 = \frac{1249}{2000}$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{1249}{2000}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v1)}."
        ),
    )

    # 2. edge_mode - kernel_moments, interval
    def _ans_2() -> float:
        return float(scipy_beta.cdf(0.6, 3, 4) - scipy_beta.cdf(0.3, 3, 4))

    v2 = _ans_2()
    pb.add(
        2,
        bucket="edge_mode",
        mode_tags=["kernel_moments", "interval"],
        params={
            "mode": "kernel_moments",
            "p_1": 2.0,
            "p_2": 3.0,
            "query_mode": "interval",
            "u": 0.3,
            "v": 0.6,
        },
        question=(
            r"A continuous random proportion $X \in (0, 1)$ has probability density function "
            r"$f_X(x) = c\, x^2 (1 - x)^3$ for $0 < x < 1$ (and $0$ otherwise), where $c > 0$ is a normalizing constant. "
            r"Determine $c$ and the Beta parameters of $X$, and find $\mathbb{P}(0.3 \le X \le 0.6)$."
        ),
        answer_exact="I_{0.6}(3, 4) - I_{0.3}(3, 4)",
        compute_fn=_ans_2,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X$ on $(0, 1)$ have kernel $x^{p_1}(1 - x)^{p_2}$ with $p_1 = 2$ and $p_2 = 3$. "
            r"We seek $\mathbb{P}(0.3 \le X \le 0.6)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Matching $x^{\alpha - 1}(1 - x)^{\beta - 1} = x^{p_1}(1 - x)^{p_2}$ gives $\alpha = p_1 + 1$ and $\beta = p_2 + 1$, "
            r"with $c = \frac{1}{B(\alpha, \beta)} = \frac{\Gamma(\alpha+\beta)}{\Gamma(\alpha)\Gamma(\beta)}$. "
            r"Then $\mathbb{P}(u \le X \le v) = I_v(\alpha, \beta) - I_u(\alpha, \beta)$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Here $\alpha = 2 + 1 = 3$, $\beta = 3 + 1 = 4$, and $c = \frac{6!}{2!\,3!} = 60$. "
            r"Using the regularized incomplete Beta function $I_x(3, 4)$, "
            r"$\mathbb{P}(0.3 \le X \le 0.6) = I_{0.6}(3, 4) - I_{0.3}(3, 4)$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$I_{0.6}(3, 4) - I_{0.3}(3, 4)$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v2)}."
        ),
    )

    # 3. edge_mode - mean_var_matched, interval
    def _ans_3() -> float:
        mu_g, var_g = 0.4, 0.04
        s_sum = mu_g * (1.0 - mu_g) / var_g - 1.0  # 5.0
        a = mu_g * s_sum  # 2.0
        b = (1.0 - mu_g) * s_sum  # 3.0
        return float(1.0 - scipy_beta.cdf(0.5, a, b))

    v3 = _ans_3()
    pb.add(
        3,
        bucket="edge_mode",
        mode_tags=["mean_var_matched", "interval"],
        params={
            "mode": "mean_var_matched",
            "mu_given": 0.4,
            "var_given": 0.04,
            "query_mode": "interval",
            "u": 0.5,
            "v": 1.0,
        },
        question=(
            r"The market share $X \in (0, 1)$ of a regional carrier is modeled by a Beta distribution $\mathrm{Beta}(\alpha, \beta)$ "
            r"matched to mean $\mathbb{E}[X] = 0.4$ and variance $\operatorname{Var}(X) = 0.04$. "
            r"Find $(\alpha, \beta)$ by the method of moments, and compute $\mathbb{P}(0.5 \le X \le 1.0)$."
        ),
        answer_exact="5/16",
        compute_fn=_ans_3,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X \sim \mathrm{Beta}(\alpha, \beta)$ with $\mu_{\text{given}} = 0.4$ and $\sigma^2_{\text{given}} = 0.04$. "
            r"We seek $\mathbb{P}(0.5 \le X \le 1.0)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Using $\mathbb{E}[X] = \frac{\alpha}{\alpha+\beta} = \mu_{\text{given}}$ and "
            r"$\operatorname{Var}(X) = \frac{\mu_{\text{given}}(1-\mu_{\text{given}})}{\alpha+\beta+1} = \sigma^2_{\text{given}}$, "
            r"we solve $S = \alpha + \beta = \frac{\mu_{\text{given}}(1-\mu_{\text{given}})}{\sigma^2_{\text{given}}} - 1$, "
            r"then $\alpha = \mu_{\text{given}} S$ and $\beta = (1 - \mu_{\text{given}}) S$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Here $S = \frac{0.4 \times 0.6}{0.04} - 1 = 6 - 1 = 5$, giving $\alpha = 0.4 \times 5 = 2$ and $\beta = 0.6 \times 5 = 3$. "
            r"Thus $f_X(x) = 12 x(1-x)^2$ and $I_x(2, 3) = 1 - (1-x)^3(1 + 3x)$. "
            r"At $x = 0.5$, $I_{0.5}(2, 3) = 1 - \frac{1}{8}(2.5) = 1 - \frac{5}{16} = \frac{11}{16}$, so "
            r"$\mathbb{P}(X \ge 0.5) = 1 - \frac{11}{16} = \frac{5}{16}$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{5}{16}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v3)}."
        ),
    )

    # 4. edge_mode - direct, moment_threshold
    def _ans_4() -> float:
        a, b, k_sd = 4.0, 4.0, 1.2
        mu_x = a / (a + b)
        sd_x = math.sqrt(a * b / (((a + b) ** 2) * (a + b + 1.0)))
        lo = max(0.0, mu_x - k_sd * sd_x)
        hi = min(1.0, mu_x + k_sd * sd_x)
        return float(scipy_beta.cdf(lo, a, b) + (1.0 - scipy_beta.cdf(hi, a, b)))

    v4 = _ans_4()
    pb.add(
        4,
        bucket="edge_mode",
        mode_tags=["direct", "moment_threshold"],
        params={
            "mode": "direct",
            "alpha": 4.0,
            "beta": 4.0,
            "query_mode": "moment_threshold",
            "k_sd": 1.2,
        },
        question=(
            r"Let $X \sim \mathrm{Beta}(4, 4)$ on $(0, 1)$ (shape parameters $\alpha = 4, \beta = 4$). "
            r"What is the probability that $X$ deviates from its mean $\mathbb{E}[X]$ by at least $k_{\text{sd}} = 1.2$ "
            r"standard deviations, i.e., $\mathbb{P}(|X - \mathbb{E}[X]| \ge 1.2\,\sigma_X)$?"
        ),
        answer_exact="I_{0.3}(4, 4) + 1 - I_{0.7}(4, 4) = 2 * I_{0.3}(4, 4)",
        compute_fn=_ans_4,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X \sim \mathrm{Beta}(4, 4)$. We seek $\mathbb{P}(|X - \mu_X| \ge 1.2\,\sigma_X)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"For $\mathrm{Beta}(\alpha, \beta)$, $\mu_X = \frac{\alpha}{\alpha+\beta}$ and "
            r"$\sigma_X = \sqrt{\frac{\alpha\beta}{(\alpha+\beta)^2(\alpha+\beta+1)}}$. "
            r"Then $\mathbb{P}(|X - \mu_X| \ge k_{\text{sd}}\sigma_X) = I_{\max(0, \mu_X - k_{\text{sd}}\sigma_X)}(\alpha, \beta) + 1 - I_{\min(1, \mu_X + k_{\text{sd}}\sigma_X)}(\alpha, \beta)$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Here $\mu_X = \frac{4}{8} = 0.5$ and $\sigma_X = \sqrt{\frac{16}{64 \times 9}} = \frac{1}{6}$. "
            r"With $k_{\text{sd}} = 1.2$, $k_{\text{sd}}\sigma_X = \frac{1.2}{6} = 0.2$, so the thresholds are $0.3$ and $0.7$. "
            r"By symmetry of $\mathrm{Beta}(4, 4)$, $\mathbb{P}(|X - 0.5| \ge 0.2) = 2\,I_{0.3}(4, 4)$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$2\,I_{0.3}(4, 4)$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v4)}."
        ),
    )

    # 5. trap - kernel_exponent_plus_one
    def _ans_5() -> float:
        a, b, k_sd = 2.0, 3.0, 1.5
        mu_x = a / (a + b)  # 0.4
        sd_x = math.sqrt(a * b / (((a + b) ** 2) * (a + b + 1.0)))  # 0.2
        lo = max(0.0, mu_x - k_sd * sd_x)  # 0.1
        hi = min(1.0, mu_x + k_sd * sd_x)  # 0.7
        return float(scipy_beta.cdf(lo, a, b) + (1.0 - scipy_beta.cdf(hi, a, b)))

    v5 = _ans_5()
    pb.add(
        5,
        bucket="trap",
        trap_tag="kernel_exponent_plus_one",
        mode_tags=["kernel_moments", "moment_threshold"],
        params={
            "mode": "kernel_moments",
            "p_1": 1.0,
            "p_2": 2.0,
            "query_mode": "moment_threshold",
            "k_sd": 1.5,
        },
        question=(
            r"A random proportion $X \in (0, 1)$ has density $f_X(x) = c\, x (1 - x)^2$ for $0 < x < 1$ (and $0$ otherwise). "
            r"Find its Beta shape parameters, mean $\mathbb{E}[X]$, and standard deviation $\sigma_X$, and compute "
            r"$\mathbb{P}(|X - \mathbb{E}[X]| \ge 1.5\,\sigma_X)$."
        ),
        answer_exact="I_{0.1}(2, 3) + 1 - I_{0.7}(2, 3)",
        compute_fn=_ans_5,
        working=(
            "**1. Setup & Random Variables**\n"
            r"The density kernel is $x^{p_1}(1-x)^{p_2}$ with $p_1 = 1$ and $p_2 = 2$. "
            r"We seek $\mathbb{P}(|X - \mu_X| \ge 1.5\,\sigma_X)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"In $\mathrm{Beta}(\alpha, \beta)$, the exponents are $\alpha - 1 = p_1$ and $\beta - 1 = p_2$, so "
            r"$\alpha = p_1 + 1$ and $\beta = p_2 + 1$ (not $p_1$ and $p_2$!). "
            r"Then $\mu_X = \frac{\alpha}{\alpha+\beta}$ and $\sigma_X = \sqrt{\frac{\alpha\beta}{(\alpha+\beta)^2(\alpha+\beta+1)}}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Here $\alpha = 1 + 1 = 2$ and $\beta = 2 + 1 = 3$ (with $c = 12$). "
            r"Thus $\mu_X = \frac{2}{5} = 0.4$ and $\sigma_X = \sqrt{\frac{6}{25 \times 6}} = 0.2$. "
            r"Then $1.5\,\sigma_X = 0.3$, giving bounds $0.4 - 0.3 = 0.1$ and $0.4 + 0.3 = 0.7$. "
            r"So $\mathbb{P}(|X - 0.4| \ge 0.3) = I_{0.1}(2, 3) + 1 - I_{0.7}(2, 3)$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$I_{0.1}(2, 3) + 1 - I_{0.7}(2, 3)$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v5)}."
        ),
    )

    # 6. trap - moment_match_sd_vs_var
    def _ans_6() -> float:
        mu_g, var_g = 0.6, 0.04
        s_sum = mu_g * (1.0 - mu_g) / var_g - 1.0  # 5.0
        a = mu_g * s_sum  # 3.0
        b = (1.0 - mu_g) * s_sum  # 2.0
        return float(scipy_beta.cdf(0.5, a, b))

    v6 = _ans_6()
    pb.add(
        6,
        bucket="trap",
        trap_tag="moment_match_sd_vs_var",
        mode_tags=["mean_var_matched", "interval"],
        params={
            "mode": "mean_var_matched",
            "mu_given": 0.6,
            "var_given": 0.04,
            "query_mode": "interval",
            "u": 0.0,
            "v": 0.5,
        },
        question=(
            r"A clinical trial success proportion $X \in (0, 1)$ is modeled as $\mathrm{Beta}(\alpha, \beta)$ "
            r"with mean $\mathbb{E}[X] = 0.6$ and **standard deviation** $\sigma_X = 0.2$ (so variance $\sigma_X^2 = 0.04$). "
            r"What is $\mathbb{P}(0 \le X \le 0.5)$?"
        ),
        answer_exact="5/16",
        compute_fn=_ans_6,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X \sim \mathrm{Beta}(\alpha, \beta)$ with $\mu_{\text{given}} = 0.6$ and $\sigma_X = 0.2$, "
            r"so $\sigma^2_{\text{given}} = 0.2^2 = 0.04$ (not $0.2$!). We seek $\mathbb{P}(0 \le X \le 0.5)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"From $S = \alpha + \beta = \frac{\mu_{\text{given}}(1 - \mu_{\text{given}})}{\sigma^2_{\text{given}}} - 1$, "
            r"we obtain $\alpha = \mu_{\text{given}} S$ and $\beta = (1 - \mu_{\text{given}}) S$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Here $S = \frac{0.6 \times 0.4}{0.04} - 1 = 6 - 1 = 5$, so $\alpha = 3$ and $\beta = 2$. "
            r"Then $F_X(x) = 4x^3 - 3x^4$, giving $\mathbb{P}(X \le 0.5) = 4(0.5)^3 - 3(0.5)^4 = \frac{1}{2} - \frac{3}{16} = \frac{5}{16}$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{5}{16}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v6)}."
        ),
    )

    # 7. twin of 001 - direct, interval
    def _ans_7() -> float:
        return float(scipy_beta.cdf(0.5, 2, 4) - scipy_beta.cdf(0.1, 2, 4))

    v7 = _ans_7()
    pb.add(
        7,
        bucket="twin",
        twin_of="S05-G06-001",
        mode_tags=["direct", "interval"],
        params={
            "mode": "direct",
            "alpha": 2.0,
            "beta": 4.0,
            "query_mode": "interval",
            "u": 0.1,
            "v": 0.5,
        },
        question=(
            r"The fraction $X \in (0, 1)$ of daily solar capacity utilized by a microgrid follows $\mathrm{Beta}(2, 4)$ "
            r"(shape parameters $\alpha = 2, \beta = 4$). What is $\mathbb{P}(0.1 \le X \le 0.5)$?"
        ),
        answer_exact="I_{0.5}(2, 4) - I_{0.1}(2, 4)",
        compute_fn=_ans_7,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X \sim \mathrm{Beta}(2, 4)$ on $(0, 1)$. We seek $\mathbb{P}(0.1 \le X \le 0.5)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Here $f_X(x) = \frac{5!}{1!\,3!} x(1-x)^3 = 20 x(1-x)^3$ and $\mathbb{P}(u \le X \le v) = I_v(2, 4) - I_u(2, 4)$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Evaluating $I_{0.5}(2, 4) = 1 - (0.5)^4(1 + 4(0.5)) = 1 - \frac{3}{16} = \frac{13}{16} = 0.8125$ and "
            r"$I_{0.1}(2, 4) = 1 - (0.9)^4(1 + 4(0.1)) = 1 - 0.6561 \times 1.4 = 0.08146$. "
            r"Subtracting gives $0.8125 - 0.08146 = 0.73104$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{9138}{12500} = \frac{4569}{6250}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v7)}."
        ),
    )

    # 8. twin of 003 - mean_var_matched, interval
    def _ans_8() -> float:
        mu_g, var_g = 0.25, 0.0375
        s_sum = mu_g * (1.0 - mu_g) / var_g - 1.0  # 4.0
        a = mu_g * s_sum  # 1.0
        b = (1.0 - mu_g) * s_sum  # 3.0
        return float(1.0 - scipy_beta.cdf(0.4, a, b))

    v8 = _ans_8()
    pb.add(
        8,
        bucket="twin",
        twin_of="S05-G06-003",
        mode_tags=["mean_var_matched", "interval"],
        params={
            "mode": "mean_var_matched",
            "mu_given": 0.25,
            "var_given": 0.0375,
            "query_mode": "interval",
            "u": 0.4,
            "v": 1.0,
        },
        question=(
            r"The proportion $X \in (0, 1)$ of defective pixels in a sensor wafer is modeled as $\mathrm{Beta}(\alpha, \beta)$ "
            r"with mean $\mathbb{E}[X] = 0.25$ and variance $\operatorname{Var}(X) = 0.0375$. "
            r"Find $(\alpha, \beta)$ by the method of moments and compute $\mathbb{P}(0.4 \le X \le 1.0)$."
        ),
        answer_exact="27/125",
        compute_fn=_ans_8,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X \sim \mathrm{Beta}(\alpha, \beta)$ with $\mu_{\text{given}} = 0.25$ and $\sigma^2_{\text{given}} = 0.0375$. "
            r"We seek $\mathbb{P}(0.4 \le X \le 1.0)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Solving $S = \alpha + \beta = \frac{\mu_{\text{given}}(1-\mu_{\text{given}})}{\sigma^2_{\text{given}}} - 1$ gives "
            r"$\alpha = \mu_{\text{given}} S$ and $\beta = (1 - \mu_{\text{given}}) S$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Here $S = \frac{0.25 \times 0.75}{0.0375} - 1 = 5 - 1 = 4$, so $\alpha = 1$ and $\beta = 3$. "
            r"For $\mathrm{Beta}(1, 3)$, $f_X(x) = 3(1-x)^2$ and $\mathbb{P}(X \ge 0.4) = (1 - 0.4)^3 = 0.6^3 = \frac{27}{125}$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{27}{125}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v8)}."
        ),
    )

    return pb.build_list()


if __name__ == "__main__":
    rows = build()
    print(f"Built {len(rows)} valid records for S05-G06.")
