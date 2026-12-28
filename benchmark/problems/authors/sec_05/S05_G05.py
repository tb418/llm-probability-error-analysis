"""Pure-analytical problem builder for S05-G05: Normal Standardization, Density Identification & Multiple i.i.d. Normal Exceedances."""

from __future__ import annotations

import math
import sys
from pathlib import Path
from scipy.stats import binom as scipy_binom
from scipy.stats import norm as scipy_norm

ROOT = str(Path(__file__).resolve().parents[3])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from templates.author_lib import ProblemBuilder, fmt_p


def build() -> list[dict]:
    pb = ProblemBuilder("S05-G05")

    # 1. baseline - direct_normal (m = 1)
    def _ans_1() -> float:
        mu, sigma = 12.0, 0.5
        return float(scipy_norm.cdf((12.6 - mu) / sigma) - scipy_norm.cdf((11.2 - mu) / sigma))

    v1 = _ans_1()
    pb.add(
        1,
        bucket="baseline",
        mode_tags=["direct_normal"],
        params={
            "mode": "direct_normal",
            "mu": 12.0,
            "sigma": 0.5,
            "m": 1,
            "u": 11.2,
            "v": 12.6,
            "k_1": 1,
            "k_2": 1,
        },
        question=(
            r"The output voltage $X$ (in volts) of a regulated battery pack is normally distributed with mean "
            r"$\mu = 12.0\text{ V}$ and standard deviation $\sigma = 0.5\text{ V}$ (variance $\sigma^2 = 0.25\text{ V}^2$). "
            r"What is the probability $\mathbb{P}(11.2 \le X \le 12.6)$?"
        ),
        answer_exact="Phi(1.2) - Phi(-1.6)",
        compute_fn=_ans_1,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X \sim \mathrm{N}(\mu, \sigma^2)$ with $\mu = 12.0$ and $\sigma = 0.5$ ($\sigma^2 = 0.25$). "
            r"We have $m = 1$ observation and seek $\mathbb{P}(11.2 \le X \le 12.6)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Standardizing $Z = \frac{X - \mu}{\sigma} \sim \mathrm{N}(0, 1)$, "
            r"$\mathbb{P}(u \le X \le v) = \Phi\!\left(\frac{v - \mu}{\sigma}\right) - \Phi\!\left(\frac{u - \mu}{\sigma}\right)$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"The standardized endpoints are $z_u = \frac{11.2 - 12.0}{0.5} = -1.6$ and "
            r"$z_v = \frac{12.6 - 12.0}{0.5} = 1.2$. "
            r"Hence $\mathbb{P}(11.2 \le X \le 12.6) = \Phi(1.2) - \Phi(-1.6)$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\Phi(1.2) - \Phi(-1.6)$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v1)}."
        ),
    )

    # 2. edge_mode - density_identification (m = 1)
    def _ans_2() -> float:
        a_quad, b_lin = 2.0, -4.0
        mu = -b_lin / (2.0 * a_quad)  # 1.0
        sigma = 1.0 / math.sqrt(2.0 * a_quad)  # 0.5
        return float(scipy_norm.cdf((2.0 - mu) / sigma) - scipy_norm.cdf((0.5 - mu) / sigma))

    v2 = _ans_2()
    pb.add(
        2,
        bucket="edge_mode",
        mode_tags=["density_identification"],
        params={
            "mode": "density_identification",
            "a_quad": 2.0,
            "b_lin": -4.0,
            "m": 1,
            "u": 0.5,
            "v": 2.0,
            "k_1": 1,
            "k_2": 1,
        },
        question=(
            r"A continuous random variable $X$ on $\mathbb{R}$ has probability density function "
            r"$f_X(x) = c \exp(-2x^2 + 4x)$ for all $x \in \mathbb{R}$, where $c > 0$ is the normalizing constant. "
            r"Identify the distribution of $X$ by completing the square, and find $\mathbb{P}(0.5 \le X \le 2.0)$."
        ),
        answer_exact="Phi(2) - Phi(-1)",
        compute_fn=_ans_2,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X$ have density $f_X(x) = c \exp(-A_{\text{quad}} x^2 - B_{\text{lin}} x)$ with $A_{\text{quad}} = 2$ and $B_{\text{lin}} = -4$. "
            r"We seek $\mathbb{P}(0.5 \le X \le 2.0)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Completing the square in the exponent gives "
            r"$-A_{\text{quad}} x^2 - B_{\text{lin}} x = -\frac{(x - \mu)^2}{2\sigma^2} + \frac{B_{\text{lin}}^2}{4A_{\text{quad}}}$, "
            r"identifying $X \sim \mathrm{N}(\mu, \sigma^2)$ with $\mu = -\frac{B_{\text{lin}}}{2A_{\text{quad}}}$ and $\sigma^2 = \frac{1}{2A_{\text{quad}}}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Here $\mu = -\frac{-4}{2(2)} = 1$ and $\sigma^2 = \frac{1}{2(2)} = \frac{1}{4}$, so $\sigma = 0.5$ "
            r"(and $c = \sqrt{2/\pi}\,e^{-2}$). Standardizing gives "
            r"$z_u = \frac{0.5 - 1}{0.5} = -1$ and $z_v = \frac{2.0 - 1}{0.5} = 2$, so $\mathbb{P}(0.5 \le X \le 2.0) = \Phi(2) - \Phi(-1)$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\Phi(2) - \Phi(-1)$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v2)}."
        ),
    )

    # 3. edge_mode - direct_normal (m > 1 binomial exceedance)
    def _ans_3() -> float:
        mu, sigma = 10.0, 0.2
        p = float(scipy_norm.cdf((10.25 - mu) / sigma) - scipy_norm.cdf((9.75 - mu) / sigma))
        return float(1.0 - scipy_binom.cdf(3, n=6, p=p))

    v3 = _ans_3()
    pb.add(
        3,
        bucket="edge_mode",
        mode_tags=["direct_normal"],
        params={
            "mode": "direct_normal",
            "mu": 10.0,
            "sigma": 0.2,
            "m": 6,
            "u": 9.75,
            "v": 10.25,
            "k_1": 4,
            "k_2": 6,
        },
        question=(
            r"Steel bolts produced by a lathe have diameters $X_1, \dots, X_6$ (in mm) that are independent and "
            r"identically normally distributed with mean $\mu = 10.0\text{ mm}$ and standard deviation $\sigma = 0.2\text{ mm}$ "
            r"(variance $\sigma^2 = 0.04\text{ mm}^2$). A bolt meets specification if its diameter lies in $[9.75, 10.25]\text{ mm}$. "
            r"What is the probability that at least $4$ of the $m = 6$ bolts meet specification?"
        ),
        answer_exact="sum_{j=4}^{6} C(6, j) p^j (1 - p)^(6 - j), p = 2*Phi(1.25) - 1",
        compute_fn=_ans_3,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X_1, \dots, X_6 \stackrel{\text{i.i.d.}}{\sim} \mathrm{N}(10.0, 0.2^2)$ and let "
            r"$K = \sum_{i=1}^6 \mathbf{1}\{9.75 \le X_i \le 10.25\}$. We seek $\mathbb{P}(4 \le K \le 6)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Each bolt meets specification with probability $p = \Phi\!\left(\frac{v - \mu}{\sigma}\right) - \Phi\!\left(\frac{u - \mu}{\sigma}\right)$. "
            r"By independence, $K \sim \mathrm{Bi}(m, p)$, so $\mathbb{P}(k_1 \le K \le k_2) = \sum_{j=k_1}^{k_2} \binom{m}{j} p^j (1 - p)^{m - j}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Here $\frac{10.25 - 10.0}{0.2} = 1.25$ and $\frac{9.75 - 10.0}{0.2} = -1.25$, so "
            r"$p = \Phi(1.25) - \Phi(-1.25) = 2\Phi(1.25) - 1 \approx 0.788700$. "
            r"Then $\mathbb{P}(K \ge 4) = \binom{6}{4}p^4(1-p)^2 + \binom{6}{5}p^5(1-p) + p^6$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\sum_{j=4}^{6}\binom{6}{j} p^j (1 - p)^{6 - j}$ where $p = 2\Phi(1.25) - 1$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v3)}."
        ),
    )

    # 4. edge_mode - symmetric_quantile_interval
    def _ans_4() -> float:
        p0 = 0.80
        return float(1.0 - scipy_binom.cdf(3, n=5, p=p0))

    v4 = _ans_4()
    pb.add(
        4,
        bucket="edge_mode",
        mode_tags=["symmetric_quantile_interval"],
        params={
            "mode": "symmetric_quantile_interval",
            "mu": 100.0,
            "sigma": 15.0,
            "m": 5,
            "p_0": 0.80,
            "k_1": 4,
            "k_2": 5,
        },
        question=(
            r"Cognitive score measurements $X_1, \dots, X_5$ are i.i.d. $\mathrm{N}(100, 15^2)$ "
            r"(mean $\mu = 100$, standard deviation $\sigma = 15$, variance $225$). "
            r"Let $[u, v] = [\mu - d, \mu + d]$ be the symmetric central interval around $\mu$ that captures "
            r"probability $p_0 = 0.80$ for a single measurement (i.e., $d = 15\,\Phi^{-1}(0.90)$). "
            r"What is the probability that at least $4$ of the $m = 5$ measurements fall inside $[u, v]$?"
        ),
        answer_exact="5*(0.8)^4*(0.2) + (0.8)^5 = 2304/3125",
        compute_fn=_ans_4,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X_1, \dots, X_5 \stackrel{\text{i.i.d.}}{\sim} \mathrm{N}(100, 15^2)$, and let $[u, v]$ be the symmetric "
            r"$80\%$ central interval around $\mu = 100$. Let $K = \sum_{i=1}^5 \mathbf{1}\{u \le X_i \le v\}$. "
            r"We seek $\mathbb{P}(4 \le K \le 5)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By construction, $d = \sigma\Phi^{-1}\!\left(\frac{1 + p_0}{2}\right)$ ensures each observation falls in $[u, v]$ "
            r"with probability $p = \Phi\!\left(\Phi^{-1}\!\left(\frac{1 + p_0}{2}\right)\right) - \Phi\!\left(-\Phi^{-1}\!\left(\frac{1 + p_0}{2}\right)\right) = p_0$. "
            r"Thus $K \sim \mathrm{Bi}(m, p_0)$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"With $m = 5$ and $p_0 = 0.80$, "
            r"$\mathbb{P}(K \ge 4) = \binom{5}{4}(0.8)^4(0.2) + (0.8)^5 = 5 \cdot \frac{256}{625} \cdot \frac{1}{5} + \frac{1024}{3125} = \frac{1280 + 1024}{3125} = \frac{2304}{3125}$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{2304}{3125}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v4)}."
        ),
    )

    # 5. trap - variance_vs_sd
    def _ans_5() -> float:
        mu, sigma = 50.0, 4.0
        return float(1.0 - scipy_norm.cdf((56.0 - mu) / sigma))

    v5 = _ans_5()
    pb.add(
        5,
        bucket="trap",
        trap_tag="variance_vs_sd",
        mode_tags=["direct_normal"],
        params={
            "mode": "direct_normal",
            "mu": 50.0,
            "sigma": 4.0,
            "m": 1,
            "u": 56.0,
            "v": None,
            "k_1": 1,
            "k_2": 1,
        },
        question=(
            r"A network packet's round-trip latency $X$ (in ms) follows $\mathrm{N}(\mu, \sigma^2) = \mathrm{N}(50, 16)$, "
            r"where the second parameter denotes the **variance** ($\sigma^2 = 16\text{ ms}^2$). "
            r"What is the probability $\mathbb{P}(X \ge 56)$ that the latency is at least $56\text{ ms}$?"
        ),
        answer_exact="1 - Phi(1.5)",
        compute_fn=_ans_5,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X \sim \mathrm{N}(50, 16)$ where $\mu = 50$ and variance $\sigma^2 = 16$, so the standard deviation is "
            r"$\sigma = \sqrt{16} = 4$ (not $16$). We seek $\mathbb{P}(X \ge 56)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Standardizing $Z = \frac{X - \mu}{\sigma} \sim \mathrm{N}(0, 1)$, $\mathbb{P}(X \ge u) = 1 - \Phi\!\left(\frac{u - \mu}{\sigma}\right)$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"With $\mu = 50$, $\sigma = 4$, and $u = 56$, $z = \frac{56 - 50}{4} = 1.5$. "
            r"Thus $\mathbb{P}(X \ge 56) = 1 - \Phi(1.5)$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$1 - \Phi(1.5)$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v5)}."
        ),
    )

    # 6. trap - density_completion_of_square_variance
    def _ans_6() -> float:
        a_quad, b_lin = 0.5, 2.0
        mu = -b_lin / (2.0 * a_quad)  # -2.0
        sigma = 1.0 / math.sqrt(2.0 * a_quad)  # 1.0
        p = float(scipy_norm.cdf((-1.0 - mu) / sigma) - scipy_norm.cdf((-3.0 - mu) / sigma))
        return float(1.0 - scipy_binom.cdf(2, n=4, p=p))

    v6 = _ans_6()
    pb.add(
        6,
        bucket="trap",
        trap_tag="density_completion_of_square_variance",
        mode_tags=["density_identification"],
        params={
            "mode": "density_identification",
            "a_quad": 0.5,
            "b_lin": 2.0,
            "m": 4,
            "u": -3.0,
            "v": -1.0,
            "k_1": 3,
            "k_2": 4,
        },
        question=(
            r"Four independent sensor readings $X_1, \dots, X_4$ each have density $f(x) = c \exp(-0.5 x^2 - 2x)$ on $\mathbb{R}$, "
            r"where $c > 0$ is the normalizing constant. What is the probability that at least $3$ of the $m = 4$ readings "
            r"fall in the interval $[-3.0, -1.0]$?"
        ),
        answer_exact="4*p^3*(1 - p) + p^4, p = 2*Phi(1) - 1",
        compute_fn=_ans_6,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X_1, \dots, X_4$ be i.i.d. with $f(x) = c \exp(-A_{\text{quad}} x^2 - B_{\text{lin}} x)$, where "
            r"$A_{\text{quad}} = 0.5$ and $B_{\text{lin}} = 2.0$. We seek $\mathbb{P}(3 \le K \le 4)$ for $K = \sum_{i=1}^4 \mathbf{1}\{-3 \le X_i \le -1\}$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Matching $-\frac{(x-\mu)^2}{2\sigma^2} = -A_{\text{quad}} x^2 - B_{\text{lin}} x + \text{const}$ gives "
            r"$\sigma^2 = \frac{1}{2 A_{\text{quad}}}$ (not $A_{\text{quad}}$!) and $\mu = -\frac{B_{\text{lin}}}{2 A_{\text{quad}}}$. "
            r"Then $K \sim \mathrm{Bi}(4, p)$ with $p = \Phi\!\left(\frac{-1-\mu}{\sigma}\right) - \Phi\!\left(\frac{-3-\mu}{\sigma}\right)$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Here $\mu = -\frac{2}{2(0.5)} = -2$ and $\sigma^2 = \frac{1}{2(0.5)} = 1$, so $\sigma = 1$. "
            r"Thus $p = \Phi(1) - \Phi(-1) = 2\Phi(1) - 1 \approx 0.682689$, and "
            r"$\mathbb{P}(K \ge 3) = 4 p^3(1 - p) + p^4$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$4 p^3 (1 - p) + p^4$ where $p = 2\Phi(1) - 1$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v6)}."
        ),
    )

    # 7. twin of 001 - direct_normal (m = 1)
    def _ans_7() -> float:
        mu, sigma = 30.0, 1.5
        return float(scipy_norm.cdf((32.1 - mu) / sigma) - scipy_norm.cdf((28.5 - mu) / sigma))

    v7 = _ans_7()
    pb.add(
        7,
        bucket="twin",
        twin_of="S05-G05-001",
        mode_tags=["direct_normal"],
        params={
            "mode": "direct_normal",
            "mu": 30.0,
            "sigma": 1.5,
            "m": 1,
            "u": 28.5,
            "v": 32.1,
            "k_1": 1,
            "k_2": 1,
        },
        question=(
            r"The volume $X$ (in mL) dispensed by an automated espresso machine is normally distributed with mean "
            r"$\mu = 30.0\text{ mL}$ and standard deviation $\sigma = 1.5\text{ mL}$ (variance $\sigma^2 = 2.25\text{ mL}^2$). "
            r"What is the probability $\mathbb{P}(28.5 \le X \le 32.1)$?"
        ),
        answer_exact="Phi(1.4) - Phi(-1.0)",
        compute_fn=_ans_7,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X \sim \mathrm{N}(30.0, 1.5^2)$ ($\mu = 30.0, \sigma = 1.5$). We seek $\mathbb{P}(28.5 \le X \le 32.1)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Standardizing $Z = \frac{X - \mu}{\sigma} \sim \mathrm{N}(0, 1)$, "
            r"$\mathbb{P}(u \le X \le v) = \Phi\!\left(\frac{v - \mu}{\sigma}\right) - \Phi\!\left(\frac{u - \mu}{\sigma}\right)$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Here $z_u = \frac{28.5 - 30.0}{1.5} = -1.0$ and $z_v = \frac{32.1 - 30.0}{1.5} = 1.4$, so "
            r"$\mathbb{P}(28.5 \le X \le 32.1) = \Phi(1.4) - \Phi(-1.0)$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\Phi(1.4) - \Phi(-1.0)$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v7)}."
        ),
    )

    # 8. twin of 003 - direct_normal (m > 1)
    def _ans_8() -> float:
        mu, sigma = 25.0, 0.4
        p = float(scipy_norm.cdf((25.5 - mu) / sigma) - scipy_norm.cdf((24.5 - mu) / sigma))
        return float(1.0 - scipy_binom.cdf(2, n=5, p=p))

    v8 = _ans_8()
    pb.add(
        8,
        bucket="twin",
        twin_of="S05-G05-003",
        mode_tags=["direct_normal"],
        params={
            "mode": "direct_normal",
            "mu": 25.0,
            "sigma": 0.4,
            "m": 5,
            "u": 24.5,
            "v": 25.5,
            "k_1": 3,
            "k_2": 5,
        },
        question=(
            r"Precision dowel pins have lengths $X_1, \dots, X_5$ (in mm) that are i.i.d. $\mathrm{N}(25.0, 0.4^2)$ "
            r"(mean $\mu = 25.0\text{ mm}$, standard deviation $\sigma = 0.4\text{ mm}$, variance $0.16\text{ mm}^2$). "
            r"A pin passes inspection if its length lies in $[24.5, 25.5]\text{ mm}$. "
            r"What is the probability that at least $3$ of the $m = 5$ pins pass inspection?"
        ),
        answer_exact="sum_{j=3}^{5} C(5, j) p^j (1 - p)^(5 - j), p = 2*Phi(1.25) - 1",
        compute_fn=_ans_8,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X_1, \dots, X_5 \stackrel{\text{i.i.d.}}{\sim} \mathrm{N}(25.0, 0.4^2)$ and "
            r"$K = \sum_{i=1}^5 \mathbf{1}\{24.5 \le X_i \le 25.5\}$. We seek $\mathbb{P}(3 \le K \le 5)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Each pin passes with probability $p = \Phi\!\left(\frac{v - \mu}{\sigma}\right) - \Phi\!\left(\frac{u - \mu}{\sigma}\right)$, "
            r"and $K \sim \mathrm{Bi}(5, p)$, so $\mathbb{P}(K \ge 3) = \sum_{j=3}^5 \binom{5}{j} p^j (1 - p)^{5 - j}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Here $\frac{25.5 - 25.0}{0.4} = 1.25$ and $\frac{24.5 - 25.0}{0.4} = -1.25$, so "
            r"$p = 2\Phi(1.25) - 1 \approx 0.788700$, and $\mathbb{P}(K \ge 3) = \sum_{j=3}^5 \binom{5}{j} p^j (1 - p)^{5 - j}$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\sum_{j=3}^{5}\binom{5}{j} p^j (1 - p)^{5 - j}$ where $p = 2\Phi(1.25) - 1$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v8)}."
        ),
    )

    return pb.build_list()


if __name__ == "__main__":
    rows = build()
    print(f"Built {len(rows)} valid records for S05-G05.")
