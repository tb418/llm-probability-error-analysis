"""S06-G07: Independent Two-Variable Convolutions & Ratios (X+Y, X-Y, X/Y)."""

from __future__ import annotations

import math
from fractions import Fraction
import sys
from pathlib import Path

from scipy import integrate
from scipy.stats import beta, binom, nbinom, poisson

ROOT = str(Path(__file__).resolve().parents[3])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from templates.author_lib import ProblemBuilder, fmt_p


def build() -> list[dict]:
    pb = ProblemBuilder("S06-G07")

    # 1. baseline: Pn, sum (lam1=2.5, lam2=1.5, X+Y <= 3)
    def _ans_1() -> float:
        lam = 2.5 + 1.5
        val = math.exp(-lam) * (1.0 + lam + lam**2 / 2.0 + lam**3 / 6.0)
        assert abs(val - float(poisson.cdf(3, lam))) < 1e-12
        return val

    v1 = _ans_1()
    pb.add(
        1,
        bucket="baseline",
        mode_tags=["Pn", "sum"],
        params={
            "family_pair": "Pn",
            "op_type": "sum",
            "lam1": 2.5,
            "lam2": 1.5,
            "t_lo": None,
            "t_hi": 3.0,
        },
        question=(
            r"Two independent call centers receive requests following Poisson distributions: "
            r"$X \sim \mathrm{Pn}(2.5)$ and $Y \sim \mathrm{Pn}(1.5)$. "
            r"Find the exact probability $\mathbb{P}(X + Y \le 3)$."
        ),
        answer_exact="(71/3) * exp(-4)",
        compute_fn=_ans_1,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X \sim \mathrm{Pn}(2.5)$ and $Y \sim \mathrm{Pn}(1.5)$ be independent, and set $Z = X + Y$. "
            r"We seek $\mathbb{P}(Z \le 3)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By the reproductive property of independent Poisson variables, $Z = X + Y \sim \mathrm{Pn}(\lambda_1 + \lambda_2)$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Here $\lambda_1 + \lambda_2 = 2.5 + 1.5 = 4$, so $Z \sim \mathrm{Pn}(4)$. Summing $k = 0, 1, 2, 3$:"
            "\n"
            r"$$\mathbb{P}(Z \le 3) = e^{-4}\left(1 + 4 + \frac{4^2}{2!} + \frac{4^3}{3!}\right) "
            r"= e^{-4}\left(1 + 4 + 8 + \frac{32}{3}\right) = \frac{71}{3}e^{-4}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{71}{3}e^{-4}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the expression gives {fmt_p(v1)}."
        ),
    )

    # 2. baseline: Gamma_same_rate, sum (r1=2, r2=1, alpha=0.5, X+Y <= 4)
    def _ans_2() -> float:
        alpha = 0.5
        t = 4.0
        at = alpha * t  # 2.0
        val = 1.0 - math.exp(-at) * (1.0 + at + at**2 / 2.0)  # 1 - 5*exp(-2)
        assert abs(val - float(poisson.sf(2, at))) < 1e-12
        return val

    v2 = _ans_2()
    pb.add(
        2,
        bucket="baseline",
        mode_tags=["Gamma_same_rate", "sum"],
        params={
            "family_pair": "Gamma_same_rate",
            "op_type": "sum",
            "r1": 2,
            "r2": 1,
            "alpha": 0.5,
            "t_lo": None,
            "t_hi": 4.0,
        },
        question=(
            r"Two independent task durations follow Gamma distributions with common rate $\alpha = 0.5$: "
            r"$X \sim \Gamma(2, 0.5)$ (shape $r_1 = 2$, rate $0.5$) and $Y \sim \Gamma(1, 0.5) = \mathrm{Exp}(0.5)$ "
            r"(shape $r_2 = 1$, rate $0.5$). Find the exact probability $\mathbb{P}(X + Y \le 4)$."
        ),
        answer_exact="1 - 5*exp(-2)",
        compute_fn=_ans_2,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X \sim \Gamma(2, 0.5)$ and $Y \sim \Gamma(1, 0.5)$ be independent, and set $Z = X + Y$. "
            r"We seek $\mathbb{P}(Z \le 4)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By the Gamma reproductive property (same rate), $Z \sim \Gamma(r_1 + r_2, \alpha) = \Gamma(3, 0.5)$. "
            r"For integer shape $k = 3$, $\mathbb{P}(Z \le t) = 1 - \sum_{j=0}^{2} e^{-\alpha t}\frac{(\alpha t)^j}{j!}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"With $\alpha t = 0.5(4) = 2$:"
            "\n"
            r"$$\mathbb{P}(Z \le 4) = 1 - e^{-2}\left(1 + 2 + \frac{2^2}{2!}\right) = 1 - 5e^{-2}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$1 - 5e^{-2}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating $1 - 5e^{{-2}}$ gives {fmt_p(v2)}."
        ),
    )

    # 3. edge_mode: Bi, sum (n1=4, n2=6, p=0.3, 2 < X+Y <= 5)
    def _ans_3() -> float:
        n, p = 10, 0.3
        val = float(binom.cdf(5, n, p) - binom.cdf(2, n, p))
        return val

    v3 = _ans_3()
    pb.add(
        3,
        bucket="edge_mode",
        mode_tags=["Bi", "sum"],
        params={
            "family_pair": "Bi",
            "op_type": "sum",
            "n1": 4,
            "n2": 6,
            "p": 0.3,
            "t_lo": 2.0,
            "t_hi": 5.0,
        },
        question=(
            r"Two independent batches of trials have the same success probability $p = 0.3$: "
            r"$X \sim \mathrm{B}(4, 0.3)$ and $Y \sim \mathrm{B}(6, 0.3)$. "
            r"Find the exact probability $\mathbb{P}(2 < X + Y \le 5)$."
        ),
        answer_exact="sum_{k=3}^5 C(10,k) (0.3)^k (0.7)^(10-k)",
        compute_fn=_ans_3,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X \sim \mathrm{B}(4, 0.3)$ and $Y \sim \mathrm{B}(6, 0.3)$ be independent, and $Z = X + Y$. "
            r"We seek $\mathbb{P}(2 < Z \le 5) = \mathbb{P}(Z \in \{3, 4, 5\})$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By the Binomial reproductive property (common $p$), $Z \sim \mathrm{B}(n_1 + n_2, p) = \mathrm{B}(10, 0.3)$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Summing the $\mathrm{B}(10, 0.3)$ PMF for $k = 3, 4, 5$:"
            "\n"
            r"$$\mathbb{P}(Z \in \{3, 4, 5\}) = \binom{10}{3}(0.3)^3(0.7)^7 + \binom{10}{4}(0.3)^4(0.7)^6 + \binom{10}{5}(0.3)^5(0.7)^5.$$"
            "\n"
            r"These terms are $0.266828 + 0.200121 + 0.102919 = 0.569868$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\sum_{k=3}^{5} \binom{10}{k}(0.3)^k(0.7)^{10-k}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the sum gives {fmt_p(v3)}."
        ),
    )

    # 4. edge_mode: NB, sum (r1=2, r2=3, p=0.4, X+Y <= 5)
    def _ans_4() -> float:
        r, p = 5, 0.4
        val = float(nbinom.cdf(5, r, p))
        return val

    v4 = _ans_4()
    pb.add(
        4,
        bucket="edge_mode",
        mode_tags=["NB", "sum"],
        params={
            "family_pair": "NB",
            "op_type": "sum",
            "r1": 2,
            "r2": 3,
            "p": 0.4,
            "t_lo": None,
            "t_hi": 5.0,
        },
        question=(
            r"Let $X \sim \mathrm{NB}(2, 0.4)$ and $Y \sim \mathrm{NB}(3, 0.4)$ be independent Negative Binomial "
            r"random variables counting the number of failures before the $2$nd and $3$rd successes, respectively "
            r"(support $\{0, 1, 2, \dots\}$, success probability $p = 0.4$). "
            r"Find the exact probability $\mathbb{P}(X + Y \le 5)$."
        ),
        answer_exact="sum_{k=0}^5 C(k+4, 4) (0.4)^5 (0.6)^k",
        compute_fn=_ans_4,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X \sim \mathrm{NB}(2, 0.4)$ and $Y \sim \mathrm{NB}(3, 0.4)$ be independent failure counts on $\{0, 1, 2, \dots\}$, "
            r"and $Z = X + Y$. We seek $\mathbb{P}(Z \le 5)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By the Negative Binomial reproductive property (common $p$), $Z \sim \mathrm{NB}(r_1 + r_2, p) = \mathrm{NB}(5, 0.4)$, "
            r"with PMF $p_Z(k) = \binom{k + 4}{4}(0.4)^5(0.6)^k$ for $k \ge 0$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Summing for $k = 0, 1, 2, 3, 4, 5$:"
            "\n"
            r"$$\mathbb{P}(Z \le 5) = (0.4)^5 \sum_{k=0}^5 \binom{k + 4}{4}(0.6)^k "
            r"= 0.01024\big(1 + 3 + 5.4 + 7.56 + 9.072 + 9.79776\big) \approx 0.366897.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\sum_{k=0}^{5} \binom{k+4}{4}(0.4)^5(0.6)^k$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the sum gives {fmt_p(v4)}."
        ),
    )

    # 5. edge_mode: U, sum (X ~ U(0, 2), Y ~ U(1, 4), 2 < X+Y <= 4.5)
    def _ans_5() -> float:
        # Z = X + Y on [1, 6]. Widths: 2 and 3 => joint density = 1/6 on [0,2]x[1,4].
        # PDF f_Z(z):
        # [1, 3]: (z - 1)/6
        # [3, 4]: 2/6 = 1/3
        # [4, 6]: (6 - z)/6
        # P(2 < Z <= 4.5) = int_2^3 (z-1)/6 dz + int_3^4 (1/3) dz + int_4^4.5 (6-z)/6 dz
        p1 = ((3 - 1) ** 2 - (2 - 1) ** 2) / 12.0  # 3/12 = 1/4
        p2 = 1.0 / 3.0
        p3 = ((6 - 4) ** 2 - (6 - 4.5) ** 2) / 12.0  # (4 - 2.25)/12 = 1.75/12 = 7/48
        val = p1 + p2 + p3  # 12/48 + 16/48 + 7/48 = 35/48
        num = (
            integrate.quad(lambda z: (z - 1.0) / 6.0, 2.0, 3.0)[0]
            + integrate.quad(lambda z: 1.0 / 3.0, 3.0, 4.0)[0]
            + integrate.quad(lambda z: (6.0 - z) / 6.0, 4.0, 4.5)[0]
        )
        assert abs(val - num) < 1e-12
        return val

    v5 = _ans_5()
    pb.add(
        5,
        bucket="edge_mode",
        mode_tags=["U", "sum"],
        params={
            "family_pair": "U",
            "op_type": "sum",
            "a1": 0.0,
            "b1": 2.0,
            "a2": 1.0,
            "b2": 4.0,
            "t_lo": 2.0,
            "t_hi": 4.5,
        },
        question=(
            r"Let $X \sim \mathrm{U}(0, 2)$ and $Y \sim \mathrm{U}(1, 4)$ be independent uniform random variables. "
            r"Find the exact probability $\mathbb{P}(2 < X + Y \le 4.5)$."
        ),
        answer_exact="35/48",
        compute_fn=_ans_5,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X \sim \mathrm{U}(0, 2)$ and $Y \sim \mathrm{U}(1, 4)$ be independent, and $Z = X + Y \in [1, 6]$. "
            r"We seek $\mathbb{P}(2 < Z \le 4.5)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By continuous convolution, $f_Z(z) = \int_{\max(0, z-4)}^{\min(2, z-1)} \frac{1}{2 \cdot 3}\,dx$ gives a "
            r"trapezoidal density on $[1, 6]$:"
            "\n"
            r"$$f_Z(z) = \begin{cases} \frac{z - 1}{6}, & 1 \le z < 3, \\ \frac{1}{3}, & 3 \le z < 4, \\ \frac{6 - z}{6}, & 4 \le z \le 6. \end{cases}$$"
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Integrating $f_Z(z)$ piecewise over $(2, 4.5]$:"
            "\n"
            r"- On $(2, 3)$: $\int_2^3 \frac{z-1}{6}\,dz = \frac{2^2 - 1^2}{12} = \frac{1}{4}$."
            "\n"
            r"- On $[3, 4)$: $\int_3^4 \frac{1}{3}\,dz = \frac{1}{3}$."
            "\n"
            r"- On $[4, 4.5]$: $\int_4^{4.5} \frac{6-z}{6}\,dz = \frac{2^2 - 1.5^2}{12} = \frac{1.75}{12} = \frac{7}{48}$."
            "\n"
            r"Summing gives $\frac{1}{4} + \frac{1}{3} + \frac{7}{48} = \frac{12 + 16 + 7}{48} = \frac{35}{48}$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{35}{48}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v5)}."
        ),
    )

    # 6. edge_mode: Exp_diff_rate, diff (X ~ Exp(1), Y ~ Exp(2), X - Y > 0)
    def _ans_6() -> float:
        a1, a2 = 1.0, 2.0
        val = a2 / (a1 + a2)  # 2/3
        num, _ = integrate.dblquad(
            lambda y, x: a1 * math.exp(-a1 * x) * a2 * math.exp(-a2 * y),
            0.0,
            20.0,
            0.0,
            lambda x: x,
        )
        assert abs(val - num) < 1e-7
        return val

    v6 = _ans_6()
    pb.add(
        6,
        bucket="edge_mode",
        mode_tags=["Exp_diff_rate", "diff"],
        params={
            "family_pair": "Exp_diff_rate",
            "op_type": "diff",
            "alpha1": 1.0,
            "alpha2": 2.0,
            "t_lo": 0.0,
            "t_hi": None,
        },
        question=(
            r"Two independent components have exponential lifetimes: $X \sim \mathrm{Exp}(1)$ (rate $1$, mean $1$) "
            r"and $Y \sim \mathrm{Exp}(2)$ (rate $2$, mean $0.5$). Find $\mathbb{P}(X - Y > 0)$."
        ),
        answer_exact="2/3",
        compute_fn=_ans_6,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X \sim \mathrm{Exp}(1)$ and $Y \sim \mathrm{Exp}(2)$ be independent. We seek $\mathbb{P}(X - Y > 0)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Integrating over $\{0 < y < x < \infty\}$:"
            "\n"
            r"$$\mathbb{P}(X - Y > 0) = \int_0^\infty \alpha_2 e^{-\alpha_2 y} \mathbb{P}(X > y)\,dy = \int_0^\infty \alpha_2 e^{-(\alpha_1 + \alpha_2)y}\,dy = \frac{\alpha_2}{\alpha_1 + \alpha_2}.$$"
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Substituting $\alpha_1 = 1$ and $\alpha_2 = 2$ gives $\mathbb{P}(X - Y > 0) = \frac{2}{1 + 2} = \frac{2}{3}$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{2}{3}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v6)}."
        ),
    )

    # 7. edge_mode: Gamma_same_rate, ratio (X ~ Gamma(2, 1), Y ~ Gamma(3, 1), X/Y <= 1)
    def _ans_7() -> float:
        # W = X/(X+Y) ~ Beta(2, 3), P(X/Y <= 1) = P(W <= 1/2)
        val = float(beta.cdf(0.5, 2, 3))
        # Exact: int_0^{0.5} 12 w (1-w)^2 dw = 12 [w^2/2 - 2w^3/3 + w^4/4]_0^{0.5}
        # = 12 (1/8 - 1/12 + 1/64) = 12 (24 - 16 + 3)/192 = 11/16? Wait: let's check!
        # Beta(2,3) pdf: Gamma(5)/(Gamma(2)Gamma(3)) w (1-w)^2 = 24/(1*2) w(1-w)^2 = 12 w(1-w)^2.
        # 12 * (1/8 - 1/12 + 1/64) = 12 * (8/192 + 3/192) = 12 * 11 / 192 = 11/16?
        # Wait: 1/8 = 24/192, 1/12 = 16/192, 1/64 = 3/192 -> 24-16+3 = 11. 12*11/192 = 11/16?
        # Let's check with beta.cdf(0.5, 2, 3) = 11/16 = 0.6875!
        # Wait: why did I think 5/16 earlier? P(X/Y > 1) = 5/16, P(X/Y <= 1) = 11/16!
        assert abs(val - 11.0 / 16.0) < 1e-12
        return 11.0 / 16.0

    v7 = _ans_7()
    pb.add(
        7,
        bucket="edge_mode",
        mode_tags=["Gamma_same_rate", "ratio"],
        params={
            "family_pair": "Gamma_same_rate",
            "op_type": "ratio",
            "r1": 2,
            "r2": 3,
            "alpha": 1.0,
            "t_lo": 0.0,
            "t_hi": 1.0,
        },
        question=(
            r"Let $X \sim \Gamma(2, 1)$ (shape $2$, rate $1$) and $Y \sim \Gamma(3, 1)$ (shape $3$, rate $1$) "
            r"be independent Gamma random variables. Find the exact probability $\mathbb{P}(0 < X/Y \le 1)$."
        ),
        answer_exact="11/16",
        compute_fn=_ans_7,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X \sim \Gamma(2, 1)$ and $Y \sim \Gamma(3, 1)$ be independent. We seek $\mathbb{P}(X/Y \le 1)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Define $W = \frac{X}{X + Y} \sim \mathrm{Beta}(r_1, r_2) = \mathrm{Beta}(2, 3)$, with PDF $f_W(w) = 12w(1 - w)^2$ "
            r"on $(0, 1)$. Then $\{X/Y \le t\} = \left\{W \le \frac{t}{1 + t}\right\}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"At $t = 1$, $\frac{t}{1+t} = \frac{1}{2}$, so:"
            "\n"
            r"$$\mathbb{P}(X/Y \le 1) = \int_0^{1/2} 12w(1 - w)^2\,dw = 12\left[\frac{w^2}{2} - \frac{2w^3}{3} + \frac{w^4}{4}\right]_0^{1/2} "
            r"= 12\left(\frac{1}{8} - \frac{1}{12} + \frac{1}{64}\right) = \frac{11}{16}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{11}{16}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v7)}."
        ),
    )

    # 8. trap: Exp_diff_rate, ratio (X ~ Exp(2), Y ~ Exp(3), X/Y <= 2)
    def _ans_8() -> float:
        a1, a2, t = 2.0, 3.0, 2.0
        val = (a1 * t) / (a2 + a1 * t)  # 4 / 7
        num, _ = integrate.quad(
            lambda y: a2 * math.exp(-a2 * y) * (1.0 - math.exp(-a1 * t * y)), 0.0, 30.0
        )
        assert abs(val - num) < 1e-8
        return val

    v8 = _ans_8()
    pb.add(
        8,
        bucket="trap",
        trap_tag="ratio_exp_cdf_inverted",
        mode_tags=["Exp_diff_rate", "ratio"],
        params={
            "family_pair": "Exp_diff_rate",
            "op_type": "ratio",
            "alpha1": 2.0,
            "alpha2": 3.0,
            "t_lo": 0.0,
            "t_hi": 2.0,
        },
        question=(
            r"Two independent service times follow exponential distributions: $X \sim \mathrm{Exp}(2)$ "
            r"(rate $\alpha_1 = 2$) and $Y \sim \mathrm{Exp}(3)$ (rate $\alpha_2 = 3$). "
            r"Find the exact probability $\mathbb{P}(0 < X/Y \le 2)$."
        ),
        answer_exact="4/7",
        compute_fn=_ans_8,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X \sim \mathrm{Exp}(2)$ and $Y \sim \mathrm{Exp}(3)$ be independent. We seek $\mathbb{P}(X/Y \le 2)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Conditioning on $Y = y$: $\mathbb{P}(X/Y \le t) = \int_0^\infty \alpha_2 e^{-\alpha_2 y}\big(1 - e^{-\alpha_1 t y}\big)\,dy "
            r"= \frac{\alpha_1 t}{\alpha_2 + \alpha_1 t}$ (note $\alpha_1$ multiplies $t$, not $\alpha_2$)."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Substituting $\alpha_1 = 2$, $\alpha_2 = 3$, and $t = 2$:"
            "\n"
            r"$$\mathbb{P}(X/Y \le 2) = \frac{2 \cdot 2}{3 + 2 \cdot 2} = \frac{4}{7}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{4}{7}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v8)}."
        ),
    )

    # 9. trap: Bi, diff (X ~ B(5, 0.4), Y ~ B(4, 0.4), X - Y > 0)
    def _ans_9() -> float:
        total = 0.0
        for y in range(5):
            py = float(binom.pmf(y, 4, 0.4))
            px_gt_y = float(1.0 - binom.cdf(y, 5, 0.4))
            total += py * px_gt_y
        return total

    v9 = _ans_9()
    pb.add(
        9,
        bucket="trap",
        trap_tag="binomial_difference_not_binomial",
        mode_tags=["Bi", "diff"],
        params={
            "family_pair": "Bi",
            "op_type": "diff",
            "n1": 5,
            "n2": 4,
            "p": 0.4,
            "t_lo": 0.0,
            "t_hi": None,
        },
        question=(
            r"Let $X \sim \mathrm{B}(5, 0.4)$ and $Y \sim \mathrm{B}(4, 0.4)$ be independent Binomial random variables. "
            r"Find the exact probability $\mathbb{P}(X - Y > 0)$."
        ),
        answer_exact="sum_{y=0}^4 P(Y=y)*P(X > y)",
        compute_fn=_ans_9,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X \sim \mathrm{B}(5, 0.4)$ and $Y \sim \mathrm{B}(4, 0.4)$ be independent. We seek $\mathbb{P}(X - Y > 0) = \mathbb{P}(X > Y)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Unlike $X + Y$, the difference $X - Y$ is NOT Binomial. We compute $\mathbb{P}(X > Y)$ by discrete convolution:"
            "\n"
            r"$$\mathbb{P}(X > Y) = \sum_{y=0}^{4} \mathbb{P}(Y = y)\,\mathbb{P}(X \ge y + 1).$$"
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Evaluating term by term for $Y \sim \mathrm{B}(4, 0.4)$ and $X \sim \mathrm{B}(5, 0.4)$:"
            "\n"
            r"- $y = 0$: $(0.1296)(1 - 0.07776) = 0.1296 \times 0.92224 = 0.119522$."
            "\n"
            r"- $y = 1$: $(0.3456)(1 - 0.33696) = 0.3456 \times 0.66304 = 0.229147$."
            "\n"
            r"- $y = 2$: $(0.3456)(1 - 0.68256) = 0.3456 \times 0.31744 = 0.109707$."
            "\n"
            r"- $y = 3$: $(0.1536)(1 - 0.91296) = 0.1536 \times 0.08704 = 0.013369$."
            "\n"
            r"- $y = 4$: $(0.0256)(0.01024) = 0.000262$."
            "\n"
            r"Summing gives $0.472008$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\sum_{y=0}^{4} \binom{4}{y}(0.4)^y(0.6)^{4-y} \sum_{x=y+1}^{5} \binom{5}{x}(0.4)^x(0.6)^{5-x}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the sum gives {fmt_p(v9)}."
        ),
    )

    # 10. trap: Exp_diff_rate, sum (X ~ Exp(1), Y ~ Exp(3), X+Y <= 1)
    def _ans_10() -> float:
        a1, a2, t = 1.0, 3.0, 1.0
        val = 1.0 - (a2 * math.exp(-a1 * t) - a1 * math.exp(-a2 * t)) / (a2 - a1)
        num, _ = integrate.quad(
            lambda z: (a1 * a2 / (a2 - a1)) * (math.exp(-a1 * z) - math.exp(-a2 * z)), 0.0, t
        )
        assert abs(val - num) < 1e-10
        return val

    v10 = _ans_10()
    pb.add(
        10,
        bucket="trap",
        trap_tag="exp_diff_rate_sum_vs_gamma",
        mode_tags=["Exp_diff_rate", "sum"],
        params={
            "family_pair": "Exp_diff_rate",
            "op_type": "sum",
            "alpha1": 1.0,
            "alpha2": 3.0,
            "t_lo": None,
            "t_hi": 1.0,
        },
        question=(
            r"Two independent sequential stages have exponential durations $X \sim \mathrm{Exp}(1)$ (rate $1$) "
            r"and $Y \sim \mathrm{Exp}(3)$ (rate $3$). Find the exact probability $\mathbb{P}(X + Y \le 1)$."
        ),
        answer_exact="1 - (3*exp(-1) - exp(-3))/2",
        compute_fn=_ans_10,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X \sim \mathrm{Exp}(1)$ and $Y \sim \mathrm{Exp}(3)$ be independent, and $Z = X + Y$. We seek $\mathbb{P}(Z \le 1)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Because $\alpha_1 \ne \alpha_2$, $X + Y$ is NOT Gamma distributed; its convolution PDF is "
            r"$f_Z(z) = \frac{\alpha_1\alpha_2}{\alpha_2 - \alpha_1}\big(e^{-\alpha_1 z} - e^{-\alpha_2 z}\big)$ for $z > 0$, so:"
            "\n"
            r"$$\mathbb{P}(Z \le t) = 1 - \frac{\alpha_2 e^{-\alpha_1 t} - \alpha_1 e^{-\alpha_2 t}}{\alpha_2 - \alpha_1}.$$"
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Substituting $\alpha_1 = 1$, $\alpha_2 = 3$, and $t = 1$:"
            "\n"
            r"$$\mathbb{P}(X + Y \le 1) = 1 - \frac{3e^{-1} - e^{-3}}{2}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$1 - \frac{3e^{-1} - e^{-3}}{2}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the expression gives {fmt_p(v10)}."
        ),
    )

    # 11. twin of 001: Pn, sum (lam1=1.8, lam2=2.2, X+Y <= 2)
    def _ans_11() -> float:
        lam = 1.8 + 2.2
        val = math.exp(-lam) * (1.0 + lam + lam**2 / 2.0)  # 13*exp(-4)
        assert abs(val - float(poisson.cdf(2, lam))) < 1e-12
        return val

    v11 = _ans_11()
    pb.add(
        11,
        bucket="twin",
        twin_of="S06-G07-001",
        mode_tags=["Pn", "sum"],
        params={
            "family_pair": "Pn",
            "op_type": "sum",
            "lam1": 1.8,
            "lam2": 2.2,
            "t_lo": None,
            "t_hi": 2.0,
        },
        question=(
            r"An intersection records independent daily eastbound accidents $X \sim \mathrm{Pn}(1.8)$ "
            r"and westbound accidents $Y \sim \mathrm{Pn}(2.2)$. Find $\mathbb{P}(X + Y \le 2)$."
        ),
        answer_exact="13*exp(-4)",
        compute_fn=_ans_11,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X \sim \mathrm{Pn}(1.8)$ and $Y \sim \mathrm{Pn}(2.2)$ be independent, and $Z = X + Y$. We seek $\mathbb{P}(Z \le 2)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By the Poisson reproductive property, $Z \sim \mathrm{Pn}(1.8 + 2.2) = \mathrm{Pn}(4)$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Summing $k = 0, 1, 2$:"
            "\n"
            r"$$\mathbb{P}(Z \le 2) = e^{-4}\left(1 + 4 + \frac{4^2}{2!}\right) = 13e^{-4}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$13e^{-4}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating $13e^{{-4}}$ gives {fmt_p(v11)}."
        ),
    )

    # 12. twin of 008: Exp_diff_rate, ratio (alpha1=1.5, alpha2=2.5, X/Y <= 3)
    def _ans_12() -> float:
        a1, a2, t = 1.5, 2.5, 3.0
        val = (a1 * t) / (a2 + a1 * t)  # 4.5 / 7.0 = 9/14
        return val

    v12 = _ans_12()
    pb.add(
        12,
        bucket="twin",
        twin_of="S06-G07-008",
        mode_tags=["Exp_diff_rate", "ratio"],
        params={
            "family_pair": "Exp_diff_rate",
            "op_type": "ratio",
            "alpha1": 1.5,
            "alpha2": 2.5,
            "t_lo": 0.0,
            "t_hi": 3.0,
        },
        question=(
            r"Signal power $X \sim \mathrm{Exp}(1.5)$ (rate $1.5$) and noise power $Y \sim \mathrm{Exp}(2.5)$ (rate $2.5$) "
            r"are independent. Find the exact probability $\mathbb{P}(0 < X/Y \le 3)$."
        ),
        answer_exact="9/14",
        compute_fn=_ans_12,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X \sim \mathrm{Exp}(1.5)$ and $Y \sim \mathrm{Exp}(2.5)$ be independent. We seek $\mathbb{P}(X/Y \le 3)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"For independent $X \sim \mathrm{Exp}(\alpha_1)$ and $Y \sim \mathrm{Exp}(\alpha_2)$, "
            r"$\mathbb{P}(X/Y \le t) = \frac{\alpha_1 t}{\alpha_2 + \alpha_1 t}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Substituting $\alpha_1 = 1.5$, $\alpha_2 = 2.5$, and $t = 3$:"
            "\n"
            r"$$\mathbb{P}(X/Y \le 3) = \frac{1.5 \cdot 3}{2.5 + 1.5 \cdot 3} = \frac{4.5}{7.0} = \frac{9}{14}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{9}{14}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v12)}."
        ),
    )

    return pb.build_list()


if __name__ == "__main__":
    rows = build()
    print(f"Built {len(rows)} valid records for S06-G07.")
