"""S06-G08: Hierarchical Compound, Thinned & Mixture Distributions."""

from __future__ import annotations

import math
import sys
from pathlib import Path

from scipy import integrate
from scipy.stats import binom, norm, poisson

ROOT = str(Path(__file__).resolve().parents[3])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from templates.author_lib import ProblemBuilder, fmt_p


def build() -> list[dict]:
    pb = ProblemBuilder("S06-G08")

    # 1. baseline: pois_binom_thin (lam=10, p=0.4, 0 <= X <= 3)
    def _ans_1() -> float:
        lp = 10.0 * 0.4
        val = math.exp(-lp) * (1.0 + lp + lp**2 / 2.0 + lp**3 / 6.0)
        assert abs(val - float(poisson.cdf(3, lp))) < 1e-12
        return val

    v1 = _ans_1()
    pb.add(
        1,
        bucket="baseline",
        mode_tags=["pois_binom_thin"],
        params={
            "model_mode": "pois_binom_thin",
            "lam": 10.0,
            "p": 0.4,
            "k_lo": 0,
            "k_hi": 3,
        },
        question=(
            r"An insect lays a random number of eggs $N \sim \mathrm{Pn}(10)$. Independently, each egg hatches "
            r"with probability $p = 0.4$, so $X \mid \{N = n\} \sim \mathrm{B}(n, 0.4)$ is the number of hatched eggs. "
            r"Find the exact probability $\mathbb{P}(0 \le X \le 3)$."
        ),
        answer_exact="(71/3) * exp(-4)",
        compute_fn=_ans_1,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $N \sim \mathrm{Pn}(10)$ and $X \mid \{N = n\} \sim \mathrm{B}(n, 0.4)$. We seek $\mathbb{P}(0 \le X \le 3)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By Poisson thinning (Law of Total Probability), $X \sim \mathrm{Pn}(\lambda p)$:"
            "\n"
            r"$$\mathbb{P}(X = k) = \sum_{n=k}^\infty e^{-\lambda}\frac{\lambda^n}{n!}\binom{n}{k}p^k(1-p)^{n-k} = e^{-\lambda p}\frac{(\lambda p)^k}{k!}.$$"
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Here $\lambda p = 10(0.4) = 4$, so $X \sim \mathrm{Pn}(4)$. Summing $k = 0, 1, 2, 3$:"
            "\n"
            r"$$\mathbb{P}(X \le 3) = e^{-4}\left(1 + 4 + \frac{16}{2} + \frac{64}{6}\right) = \frac{71}{3}e^{-4}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{71}{3}e^{-4}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the expression gives {fmt_p(v1)}."
        ),
    )

    # 2. edge_mode: binom_binom_thin (m=12, q=0.5, p=0.4, 2 <= X <= 4)
    def _ans_2() -> float:
        m, qp = 12, 0.5 * 0.4
        return float(binom.cdf(4, m, qp) - binom.cdf(1, m, qp))

    v2 = _ans_2()
    pb.add(
        2,
        bucket="edge_mode",
        mode_tags=["binom_binom_thin"],
        params={
            "model_mode": "binom_binom_thin",
            "m": 12,
            "q": 0.5,
            "p": 0.4,
            "k_lo": 2,
            "k_hi": 4,
        },
        question=(
            r"A factory inspects $m = 12$ items; each item is defective independently with probability $q = 0.5$, "
            r"so the number of defective items is $N \sim \mathrm{B}(12, 0.5)$. Independently, each defective item "
            r"is flagged by an automated scanner with probability $p = 0.4$, so $X \mid \{N = n\} \sim \mathrm{B}(n, 0.4)$. "
            r"Find the exact probability $\mathbb{P}(2 \le X \le 4)$."
        ),
        answer_exact="sum_{k=2}^4 C(12,k) (0.2)^k (0.8)^(12-k)",
        compute_fn=_ans_2,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $N \sim \mathrm{B}(12, 0.5)$ and $X \mid \{N = n\} \sim \mathrm{B}(n, 0.4)$. We seek $\mathbb{P}(2 \le X \le 4)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By Binomial–Binomial thinning, each of the $m$ items independently passes both stages with probability $pq$, "
            r"so $X \sim \mathrm{B}(m, pq)$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Here $m = 12$ and $pq = 0.5 \times 0.4 = 0.2$, so $X \sim \mathrm{B}(12, 0.2)$. Summing $k = 2, 3, 4$:"
            "\n"
            r"$$\mathbb{P}(2 \le X \le 4) = \binom{12}{2}(0.2)^2(0.8)^{10} + \binom{12}{3}(0.2)^3(0.8)^9 + \binom{12}{4}(0.2)^4(0.8)^8.$$"
            "\n"
            r"These terms are $0.283468 + 0.236223 + 0.132876 = 0.652567$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\sum_{k=2}^{4} \binom{12}{k}(0.2)^k(0.8)^{12-k}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the sum gives {fmt_p(v2)}."
        ),
    )

    # 3. edge_mode: pois_uniform_exp (lam=2, a=2, b=6, 0 <= X <= 7)
    def _ans_3() -> float:
        lam, a, b = 2.0, 2.0, 6.0
        val = sum(
            (float(poisson.cdf(k, lam * a)) - float(poisson.cdf(k, lam * b))) / (lam * (b - a))
            for k in range(0, 8)
        )
        # Cross-check with numerical integration over T in [a, b]
        num, _ = integrate.quad(
            lambda t: (1.0 / (b - a)) * float(poisson.cdf(7, lam * t)), a, b
        )
        assert abs(val - num) < 1e-8
        return val

    v3 = _ans_3()
    pb.add(
        3,
        bucket="edge_mode",
        mode_tags=["pois_uniform_exp"],
        params={
            "model_mode": "pois_uniform_exp",
            "lam": 2.0,
            "a": 2.0,
            "b": 6.0,
            "k_lo": 0,
            "k_hi": 7,
        },
        question=(
            r"A shift duration $T$ (in hours) is uniformly distributed on $[2, 6]$, i.e., $T \sim \mathrm{U}(2, 6)$. "
            r"Given $T = t$, the number of customer arrivals $X$ follows $X \mid \{T = t\} \sim \mathrm{Pn}(2t)$. "
            r"Find the exact unconditional probability $\mathbb{P}(0 \le X \le 7)$."
        ),
        answer_exact="(1/8) * sum_{k=0}^7 [P(Pn(4) <= k) - P(Pn(12) <= k)]",
        compute_fn=_ans_3,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $T \sim \mathrm{U}(2, 6)$ and $X \mid \{T = t\} \sim \mathrm{Pn}(\lambda t)$ with $\lambda = 2$. "
            r"We seek $\mathbb{P}(0 \le X \le 7)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By the Law of Total Probability, $\mathbb{P}(X = k) = \frac{1}{b - a} \int_a^b e^{-\lambda t}\frac{(\lambda t)^k}{k!}\,dt$. "
            r"Substituting $u = \lambda t$ and using $\int_{u_1}^{u_2} e^{-u}\frac{u^k}{k!}\,du = \mathbb{P}(\mathrm{Pn}(u_1) \le k) - \mathbb{P}(\mathrm{Pn}(u_2) \le k)$:"
            "\n"
            r"$$\mathbb{P}(X = k) = \frac{1}{\lambda(b - a)}\Big[\mathbb{P}(\mathrm{Pn}(\lambda a) \le k) - \mathbb{P}(\mathrm{Pn}(\lambda b) \le k)\Big].$$"
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Here $\lambda a = 4$, $\lambda b = 12$, and $\lambda(b - a) = 8$. Summing over $k = 0, 1, \dots, 7$:"
            "\n"
            r"$$\mathbb{P}(0 \le X \le 7) = \frac{1}{8}\sum_{k=0}^{7} \Big[\mathbb{P}(\mathrm{Pn}(4) \le k) - \mathbb{P}(\mathrm{Pn}(12) \le k)\Big] \approx 0.464894.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{1}{8}\sum_{k=0}^{7}\big[\mathbb{P}(\mathrm{Pn}(4) \le k) - \mathbb{P}(\mathrm{Pn}(12) \le k)\big]$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the sum gives {fmt_p(v3)}."
        ),
    )

    # 4. edge_mode: two_rv_mixture, mix_family="N"
    def _ans_4() -> float:
        p = 0.3
        p1 = float(norm.cdf((17.0 - 10.0) / 2.0) - norm.cdf((11.0 - 10.0) / 2.0))
        p2 = float(norm.cdf((17.0 - 16.0) / 3.0) - norm.cdf((11.0 - 16.0) / 3.0))
        return p * p1 + (1.0 - p) * p2

    v4 = _ans_4()
    pb.add(
        4,
        bucket="edge_mode",
        mode_tags=["two_rv_mixture", "N"],
        params={
            "model_mode": "two_rv_mixture",
            "p": 0.3,
            "mix_family": "N",
            "mu1": 10.0,
            "var1": 4.0,
            "mu2": 16.0,
            "var2": 9.0,
            "k_lo": 11.0,
            "k_hi": 17.0,
        },
        question=(
            r"A component comes from Supplier 1 with probability $p = 0.3$ and from Supplier 2 with probability $0.7$. "
            r"Supplier 1's lifetime follows $\mathrm{N}(10, 4)$ (mean $10$, variance $4$), and Supplier 2's lifetime "
            r"follows $\mathrm{N}(16, 9)$ (mean $16$, variance $9$). Let $X$ be the lifetime of a randomly selected component. "
            r"Find the exact probability $\mathbb{P}(11 \le X \le 17)$."
        ),
        answer_exact="0.3*(Phi(3.5) - Phi(0.5)) + 0.7*(Phi(1/3) - Phi(-5/3))",
        compute_fn=_ans_4,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $I \sim \mathrm{Bern}(0.3)$ indicate Supplier 1, with $W_1 \sim \mathrm{N}(10, 2^2)$ and $W_2 \sim \mathrm{N}(16, 3^2)$ "
            r"independent of $I$. We seek $\mathbb{P}(11 \le X \le 17)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By the Law of Total Probability, $\mathbb{P}(11 \le X \le 17) = p\,\mathbb{P}(11 \le W_1 \le 17) + (1 - p)\,\mathbb{P}(11 \le W_2 \le 17)$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Standardizing each component:"
            "\n"
            r"$$\mathbb{P}(11 \le W_1 \le 17) = \Phi\!\left(\frac{17 - 10}{2}\right) - \Phi\!\left(\frac{11 - 10}{2}\right) = \Phi(3.5) - \Phi(0.5),$$"
            "\n"
            r"$$\mathbb{P}(11 \le W_2 \le 17) = \Phi\!\left(\frac{17 - 16}{3}\right) - \Phi\!\left(\frac{11 - 16}{3}\right) = \Phi\!\left(\frac{1}{3}\right) - \Phi\!\left(-\frac{5}{3}\right).$$"
            "\n"
            r"Combining with weights $0.3$ and $0.7$ gives $0.3\big(\Phi(3.5) - \Phi(0.5)\big) + 0.7\big(\Phi(1/3) - \Phi(-5/3)\big)$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$0.3\big(\Phi(3.5) - \Phi(0.5)\big) + 0.7\big(\Phi(1/3) - \Phi(-5/3)\big)$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the expression gives {fmt_p(v4)}."
        ),
    )

    # 5. trap: two_rv_mixture, mix_family="Exp" (p=0.4, Exp(0.5) & Exp(2.0), X >= 1.5)
    def _ans_5() -> float:
        return 0.4 * math.exp(-0.5 * 1.5) + 0.6 * math.exp(-2.0 * 1.5)

    v5 = _ans_5()
    pb.add(
        5,
        bucket="trap",
        trap_tag="mixture_rate_averaging_fallacy",
        mode_tags=["two_rv_mixture", "Exp"],
        params={
            "model_mode": "two_rv_mixture",
            "p": 0.4,
            "mix_family": "Exp",
            "alpha1": 0.5,
            "alpha2": 2.0,
            "k_lo": 1.5,
            "k_hi": None,
        },
        question=(
            r"With probability $p = 0.4$, a task's duration $X$ is drawn from $\mathrm{Exp}(0.5)$ (rate $0.5$, mean $2$); "
            r"otherwise (probability $0.6$), $X$ is drawn from $\mathrm{Exp}(2.0)$ (rate $2.0$, mean $0.5$). "
            r"Find the exact probability $\mathbb{P}(X \ge 1.5)$."
        ),
        answer_exact="0.4*exp(-0.75) + 0.6*exp(-3)",
        compute_fn=_ans_5,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $I \sim \mathrm{Bern}(0.4)$, $W_1 \sim \mathrm{Exp}(0.5)$, and $W_2 \sim \mathrm{Exp}(2.0)$. "
            r"We seek $\mathbb{P}(X \ge 1.5)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"A mixture of exponentials is NOT exponential (one cannot average the rates or means). "
            r"By the Law of Total Probability, $\mathbb{P}(X \ge t) = p\,e^{-\alpha_1 t} + (1 - p)\,e^{-\alpha_2 t}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Substituting $p = 0.4$, $\alpha_1 = 0.5$, $\alpha_2 = 2.0$, and $t = 1.5$:"
            "\n"
            r"$$\mathbb{P}(X \ge 1.5) = 0.4 e^{-0.5(1.5)} + 0.6 e^{-2.0(1.5)} = 0.4 e^{-0.75} + 0.6 e^{-3}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$0.4 e^{-0.75} + 0.6 e^{-3}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the expression gives {fmt_p(v5)}."
        ),
    )

    # 6. trap: pois_uniform_exp (lam=1, a=1, b=5, 0 <= X <= 2)
    def _ans_6() -> float:
        lam, a, b = 1.0, 1.0, 5.0
        val = sum(
            (float(poisson.cdf(k, lam * a)) - float(poisson.cdf(k, lam * b))) / (lam * (b - a))
            for k in range(0, 3)
        )
        num, _ = integrate.quad(
            lambda t: (1.0 / (b - a)) * float(poisson.cdf(2, lam * t)), a, b
        )
        assert abs(val - num) < 1e-8
        return val

    v6 = _ans_6()
    pb.add(
        6,
        bucket="trap",
        trap_tag="pois_uniform_exp_plug_in_mean_rate",
        mode_tags=["pois_uniform_exp"],
        params={
            "model_mode": "pois_uniform_exp",
            "lam": 1.0,
            "a": 1.0,
            "b": 5.0,
            "k_lo": 0,
            "k_hi": 2,
        },
        question=(
            r"A sensor exposure time $T$ is uniformly distributed on $[1, 5]$, i.e., $T \sim \mathrm{U}(1, 5)$. "
            r"Given $T = t$, the photon count $X$ follows $X \mid \{T = t\} \sim \mathrm{Pn}(t)$ (rate $\lambda = 1$ per unit time). "
            r"Find the exact unconditional probability $\mathbb{P}(0 \le X \le 2)$."
        ),
        answer_exact="(1/4) * sum_{k=0}^2 [P(Pn(1) <= k) - P(Pn(5) <= k)]",
        compute_fn=_ans_6,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $T \sim \mathrm{U}(1, 5)$ and $X \mid \{T = t\} \sim \mathrm{Pn}(t)$. We seek $\mathbb{P}(0 \le X \le 2)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Plugging in $\mathbb{E}[T] = 3$ to get $\mathrm{Pn}(3)$ is WRONG because $e^{-t}$ is nonlinear (Jensen's inequality). "
            r"Using the exact Poisson–Uniform mixture formula with $\lambda = 1$:"
            "\n"
            r"$$\mathbb{P}(X = k) = \frac{1}{b - a}\Big[\mathbb{P}(\mathrm{Pn}(a) \le k) - \mathbb{P}(\mathrm{Pn}(b) \le k)\Big].$$"
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"With $a = 1$ and $b = 5$, summing over $k = 0, 1, 2$:"
            "\n"
            r"$$\mathbb{P}(0 \le X \le 2) = \frac{1}{4}\sum_{k=0}^{2} \Big[\mathbb{P}(\mathrm{Pn}(1) \le k) - \mathbb{P}(\mathrm{Pn}(5) \le k)\Big] \approx 0.562451.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{1}{4}\sum_{k=0}^{2}\big[\mathbb{P}(\mathrm{Pn}(1) \le k) - \mathbb{P}(\mathrm{Pn}(5) \le k)\big]$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the sum gives {fmt_p(v6)}."
        ),
    )

    # 7. twin of 001: pois_binom_thin (lam=15, p=0.2, 1 <= X <= 4)
    def _ans_7() -> float:
        lp = 15.0 * 0.2  # 3.0
        val = float(poisson.cdf(4, lp) - poisson.cdf(0, lp))
        return val

    v7 = _ans_7()
    pb.add(
        7,
        bucket="twin",
        twin_of="S06-G08-001",
        mode_tags=["pois_binom_thin"],
        params={
            "model_mode": "pois_binom_thin",
            "lam": 15.0,
            "p": 0.2,
            "k_lo": 1,
            "k_hi": 4,
        },
        question=(
            r"A web server receives $N \sim \mathrm{Pn}(15)$ API requests per minute. Independently, each request "
            r"is flagged as suspicious with probability $p = 0.2$, so $X \mid \{N = n\} \sim \mathrm{B}(n, 0.2)$. "
            r"Find the exact probability $\mathbb{P}(1 \le X \le 4)$."
        ),
        answer_exact="e^(-3) * (3 + 9/2 + 27/6 + 81/24) = (123/8)*exp(-3)",
        compute_fn=_ans_7,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $N \sim \mathrm{Pn}(15)$ and $X \mid \{N = n\} \sim \mathrm{B}(n, 0.2)$. We seek $\mathbb{P}(1 \le X \le 4)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By Poisson thinning, $X \sim \mathrm{Pn}(\lambda p) = \mathrm{Pn}(3)$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Summing the $\mathrm{Pn}(3)$ PMF for $k = 1, 2, 3, 4$:"
            "\n"
            r"$$\mathbb{P}(1 \le X \le 4) = e^{-3}\left(3 + \frac{9}{2} + \frac{27}{6} + \frac{81}{24}\right) = \frac{123}{8}e^{-3}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{123}{8}e^{-3}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the expression gives {fmt_p(v7)}."
        ),
    )

    # 8. twin of 005: two_rv_mixture, mix_family="Exp" (p=0.6, Exp(1.0), Exp(0.25), 0.5 <= X <= 3.0)
    def _ans_8() -> float:
        p = 0.6
        p1 = math.exp(-1.0 * 0.5) - math.exp(-1.0 * 3.0)
        p2 = math.exp(-0.25 * 0.5) - math.exp(-0.25 * 3.0)
        return p * p1 + (1.0 - p) * p2

    v8 = _ans_8()
    pb.add(
        8,
        bucket="twin",
        twin_of="S06-G08-005",
        mode_tags=["two_rv_mixture", "Exp"],
        params={
            "model_mode": "two_rv_mixture",
            "p": 0.6,
            "mix_family": "Exp",
            "alpha1": 1.0,
            "alpha2": 0.25,
            "k_lo": 0.5,
            "k_hi": 3.0,
        },
        question=(
            r"A call center routes incoming calls to a fast queue with probability $p = 0.6$ and to a complex queue "
            r"with probability $0.4$. Service times are $\mathrm{Exp}(1.0)$ (rate $1.0\text{ min}^{-1}$) in the fast queue "
            r"and $\mathrm{Exp}(0.25)$ (rate $0.25\text{ min}^{-1}$) in the complex queue. "
            r"Let $X$ be the service time of a randomly chosen call. Find $\mathbb{P}(0.5 \le X \le 3.0)$."
        ),
        answer_exact="0.6*(exp(-0.5) - exp(-3)) + 0.4*(exp(-0.125) - exp(-0.75))",
        compute_fn=_ans_8,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $I \sim \mathrm{Bern}(0.6)$, $W_1 \sim \mathrm{Exp}(1.0)$, and $W_2 \sim \mathrm{Exp}(0.25)$. "
            r"We seek $\mathbb{P}(0.5 \le X \le 3.0)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By the Law of Total Probability, $\mathbb{P}(0.5 \le X \le 3.0) = p\,\mathbb{P}(0.5 \le W_1 \le 3.0) + (1 - p)\,\mathbb{P}(0.5 \le W_2 \le 3.0)$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"For $W_1 \sim \mathrm{Exp}(1.0)$: $\mathbb{P}(0.5 \le W_1 \le 3.0) = e^{-0.5} - e^{-3.0}$. "
            r"For $W_2 \sim \mathrm{Exp}(0.25)$: $\mathbb{P}(0.5 \le W_2 \le 3.0) = e^{-0.125} - e^{-0.75}$. Thus:"
            "\n"
            r"$$\mathbb{P}(0.5 \le X \le 3.0) = 0.6\big(e^{-0.5} - e^{-3}\big) + 0.4\big(e^{-0.125} - e^{-0.75}\big).$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$0.6(e^{-0.5} - e^{-3}) + 0.4(e^{-0.125} - e^{-0.75})$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the expression gives {fmt_p(v8)}."
        ),
    )

    return pb.build_list()


if __name__ == "__main__":
    rows = build()
    print(f"Built {len(rows)} valid records for S06-G08.")
