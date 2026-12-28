"""S03-G01: Multi-Category Urn Sampling & Linear Payoff Distributions."""

from __future__ import annotations

from fractions import Fraction
import itertools
import math
import sys
from pathlib import Path

ROOT = str(Path(__file__).resolve().parents[3])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from templates.author_lib import ProblemBuilder, fmt_p


def _urn_pmf(counts: list[int], payoffs: list[float], n: int, sampling_mode: str) -> dict[Fraction, Fraction]:
    k = len(counts)
    N = sum(counts)
    w_frac = [Fraction(str(w)) for w in payoffs]
    pmf: dict[Fraction, Fraction] = {}

    if sampling_mode == "without_replacement":
        denom = Fraction(math.comb(N, n))
        ranges = [range(min(n, c) + 1) for c in counts]
        for comb in itertools.product(*ranges):
            if sum(comb) != n:
                continue
            num = 1
            for c_j, cnt in zip(counts, comb):
                num *= math.comb(c_j, cnt)
            prob = Fraction(num) / denom
            val = sum(w * cnt for w, cnt in zip(w_frac, comb))
            pmf[val] = pmf.get(val, Fraction(0)) + prob
    else:
        probs = [Fraction(c, N) for c in counts]
        n_fact = math.factorial(n)
        ranges = [range(n + 1) for _ in range(k)]
        for comb in itertools.product(*ranges):
            if sum(comb) != n:
                continue
            denom_mult = 1
            p_prod = Fraction(1)
            for cnt, p_j in zip(comb, probs):
                denom_mult *= math.factorial(cnt)
                p_prod *= p_j ** cnt
            prob = Fraction(n_fact, denom_mult) * p_prod
            val = sum(w * cnt for w, cnt in zip(w_frac, comb))
            pmf[val] = pmf.get(val, Fraction(0)) + prob

    assert sum(pmf.values()) == Fraction(1)
    return pmf


def _urn_moments(counts: list[int], payoffs: list[float], n: int, sampling_mode: str) -> tuple[Fraction, Fraction]:
    N = sum(counts)
    w_frac = [Fraction(str(w)) for w in payoffs]
    p_frac = [Fraction(c, N) for c in counts]
    w_bar = sum(w * p for w, p in zip(w_frac, p_frac))
    var_w = sum((w ** 2) * p for w, p in zip(w_frac, p_frac)) - (w_bar ** 2)
    mu_x = n * w_bar
    if sampling_mode == "with_replacement":
        var_x = n * var_w
    else:
        var_x = n * var_w * Fraction(N - n, N - 1)
    return mu_x, var_x


def build() -> list[dict]:
    pb = ProblemBuilder("S03-G01")

    # 1. baseline: without_replacement, point
    def _ans_1() -> float:
        pmf = _urn_pmf([4, 5, 3], [10, 2, -5], 3, "without_replacement")
        val = pmf[Fraction(15)]
        assert val == Fraction(9, 110)
        return float(val)

    v1 = _ans_1()
    pb.add(
        1,
        bucket="baseline",
        mode_tags=["without_replacement", "point"],
        params={
            "counts": [4, 5, 3],
            "payoffs": [10, 2, -5],
            "n": 3,
            "sampling_mode": "without_replacement",
            "query_mode": "point",
            "a": 15,
            "b": None,
            "kappa": None,
        },
        question=(
            r"A bin contains $12$ electronic microchips: $4$ Grade-A chips worth $\$10$ each, "
            r"$5$ Grade-B chips worth $\$2$ each, and $3$ defective chips incurring a $-\$5$ penalty each. "
            r"A technician draws $3$ chips uniformly at random without replacement. "
            r"What is the exact probability that the total value $X$ of the $3$ drawn chips is $\$15$?"
        ),
        answer_exact="9/110",
        compute_fn=_ans_1,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $(C_1, C_2, C_3)$ denote the counts of Grade-A, Grade-B, and defective chips drawn in a sample of $n = 3$ without replacement from $\mathbf{N} = (4, 5, 3)$ ($N = 12$). "
            r"The total payoff is $X = 10 C_1 + 2 C_2 - 5 C_3$, and we seek $\mathbb{P}(X = 15)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By the Multivariate Hypergeometric PMF, $\mathbb{P}(\mathbf{C} = \mathbf{c}) = \frac{\binom{4}{c_1}\binom{5}{c_2}\binom{3}{c_3}}{\binom{12}{3}}$ for non-negative integers $c_1 + c_2 + c_3 = 3$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Checking all triples $(c_1, c_2, c_3)$ summing to $3$, the unique solution to $10c_1 + 2c_2 - 5c_3 = 15$ is $(c_1, c_2, c_3) = (2, 0, 1)$. "
            r"With $\binom{12}{3} = 220$:"
            "\n"
            r"$$\mathbb{P}(X = 15) = \frac{\binom{4}{2}\binom{5}{0}\binom{3}{1}}{\binom{12}{3}} = \frac{6 \cdot 1 \cdot 3}{220} = \frac{18}{220} = \frac{9}{110}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{9}{110}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v1)}."
        ),
    )

    # 2. baseline: with_replacement, cdf
    def _ans_2() -> float:
        pmf = _urn_pmf([3, 7], [5, -1], 4, "with_replacement")
        val = sum(p for x, p in pmf.items() if x <= 8)
        assert val == Fraction(9163, 10000)
        return float(val)

    v2 = _ans_2()
    pb.add(
        2,
        bucket="baseline",
        mode_tags=["with_replacement", "cdf"],
        params={
            "counts": [3, 7],
            "payoffs": [5, -1],
            "n": 4,
            "sampling_mode": "with_replacement",
            "query_mode": "cdf",
            "a": None,
            "b": 8,
            "kappa": None,
        },
        question=(
            r"A software test suite contains $10$ test cases: $3$ critical cases worth $5$ points each and $7$ minor cases worth $-1$ point each. "
            r"A runner selects $4$ test cases independently and uniformly at random with replacement. "
            r"What is the exact probability that the total score $X$ is at most $8$?"
        ),
        answer_exact="9163/10000",
        compute_fn=_ans_2,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $C_1 \sim \mathrm{B}(4, 0.3)$ be the number of critical cases drawn in $n = 4$ independent draws with replacement from $\mathbf{N} = (3, 7)$ ($N = 10$), and $C_2 = 4 - C_1$. "
            r"The total score is $X = 5C_1 - (4 - C_1) = 6C_1 - 4$. We seek $\mathbb{P}(X \le 8)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Converting $\{X \le 8\}$ to $C_1$: $6C_1 - 4 \le 8 \iff C_1 \le 2$. Using the Binomial PMF $\mathbb{P}(C_1 = c) = \binom{4}{c}(0.3)^c(0.7)^{4-c}$:"
            "\n"
            r"$$\mathbb{P}(X \le 8) = \mathbb{P}(C_1 \le 2) = 1 - \mathbb{P}(C_1 = 3) - \mathbb{P}(C_1 = 4).$$"
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Computing the complement terms:"
            "\n"
            r"$$\mathbb{P}(C_1 = 3) = \binom{4}{3}(0.3)^3(0.7) = 4 \cdot 0.027 \cdot 0.7 = \frac{756}{10000}, \qquad \mathbb{P}(C_1 = 4) = (0.3)^4 = \frac{81}{10000}.$$"
            "\n"
            r"Thus $\mathbb{P}(X \le 8) = 1 - \frac{756 + 81}{10000} = \frac{9163}{10000}$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{9163}{10000}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v2)}."
        ),
    )

    # 3. edge_mode: without_replacement, interval
    def _ans_3() -> float:
        pmf = _urn_pmf([3, 4, 5], [1, 3, 6], 4, "without_replacement")
        val = sum(p for x, p in pmf.items() if 10 <= x <= 15)
        assert val == Fraction(71, 165)
        return float(val)

    v3 = _ans_3()
    pb.add(
        3,
        bucket="edge_mode",
        mode_tags=["without_replacement", "interval"],
        params={
            "counts": [3, 4, 5],
            "payoffs": [1, 3, 6],
            "n": 4,
            "sampling_mode": "without_replacement",
            "query_mode": "interval",
            "a": 10,
            "b": 15,
            "kappa": None,
        },
        question=(
            r"A warehouse bay holds $12$ cargo pallets: $3$ light pallets weighing $1$ tonne each, $4$ medium pallets weighing $3$ tonnes each, and $5$ heavy pallets weighing $6$ tonnes each. "
            r"A crane loads $4$ pallets chosen uniformly at random without replacement. "
            r"What is the exact probability that the total weight $X$ is between $10$ and $15$ tonnes inclusive?"
        ),
        answer_exact="71/165",
        compute_fn=_ans_3,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $(C_1, C_2, C_3)$ be the counts of light, medium, and heavy pallets drawn in $n = 4$ draws without replacement from $\mathbf{N} = (3, 4, 5)$ ($N = 12$). "
            r"The total weight is $X = C_1 + 3C_2 + 6C_3$, and we seek $\mathbb{P}(10 \le X \le 15)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By the Multivariate Hypergeometric PMF, $\mathbb{P}(\mathbf{C} = \mathbf{c}) = \frac{\binom{3}{c_1}\binom{4}{c_2}\binom{5}{c_3}}{\binom{12}{4}}$, where $\binom{12}{4} = 495$. "
            r"We sum $\mathbb{P}(\mathbf{C} = \mathbf{c})$ over all valid triples with $10 \le c_1 + 3c_2 + 6c_3 \le 15$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"The valid triples $(c_1, c_2, c_3)$ with $c_1+c_2+c_3=4$ and $10 \le X \le 15$ are:"
            "\n"
            r"- $(1, 3, 0) \implies X=10$: $\binom{3}{1}\binom{4}{3}\binom{5}{0} = 12$."
            "\n"
            r"- $(2, 1, 1) \implies X=11$: $\binom{3}{2}\binom{4}{1}\binom{5}{1} = 60$."
            "\n"
            r"- $(0, 4, 0) \implies X=12$: $\binom{3}{0}\binom{4}{4}\binom{5}{0} = 1$."
            "\n"
            r"- $(1, 2, 1) \implies X=13$: $\binom{3}{1}\binom{4}{2}\binom{5}{1} = 90$."
            "\n"
            r"- $(2, 0, 2) \implies X=14$: $\binom{3}{2}\binom{4}{0}\binom{5}{2} = 30$."
            "\n"
            r"- $(0, 3, 1) \implies X=15$: $\binom{3}{0}\binom{4}{3}\binom{5}{1} = 20$."
            "\n"
            r"Summing these favorable outcomes gives $12 + 60 + 1 + 90 + 30 + 20 = 213$, so $\mathbb{P}(10 \le X \le 15) = \frac{213}{495} = \frac{71}{165}$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{71}{165}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v3)}."
        ),
    )

    # 4. edge_mode: with_replacement, mean_multiple
    def _ans_4() -> float:
        pmf = _urn_pmf([2, 3, 5], [10, 4, 1], 3, "with_replacement")
        mu_x, _ = _urn_moments([2, 3, 5], [10, 4, 1], 3, "with_replacement")
        assert mu_x == Fraction(111, 10)
        val = sum(p for x, p in pmf.items() if x > Fraction(3, 2) * mu_x)
        assert val == Fraction(79, 500)
        return float(val)

    v4 = _ans_4()
    pb.add(
        4,
        bucket="edge_mode",
        mode_tags=["with_replacement", "mean_multiple"],
        params={
            "counts": [2, 3, 5],
            "payoffs": [10, 4, 1],
            "n": 3,
            "sampling_mode": "with_replacement",
            "query_mode": "mean_multiple",
            "a": None,
            "b": None,
            "kappa": 1.5,
        },
        question=(
            r"An arcade prize wheel has $10$ equal sectors: $2$ gold sectors paying $10$ tokens, $3$ silver sectors paying $4$ tokens, and $5$ bronze sectors paying $1$ token. "
            r"A player spins the wheel $3$ times independently (sampling with replacement). "
            r"Let $X$ be the total tokens won and $\mu_X = \mathbb{E}[X]$. "
            r"What is the exact probability that $X > 1.5\,\mu_X$?"
        ),
        answer_exact="79/500",
        compute_fn=_ans_4,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $(C_1, C_2, C_3) \sim \mathrm{Multinomial}(3; 0.2, 0.3, 0.5)$ be the counts of gold, silver, and bronze spins in $n = 3$ independent trials. "
            r"The total payoff is $X = 10C_1 + 4C_2 + C_3$, and we seek $\mathbb{P}(X > 1.5\,\mu_X)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By linearity of expectation, $\mu_X = n \bar{w}$ where $\bar{w} = \sum_{j=1}^3 w_j p_j$. "
            r"Then we sum the Multinomial PMF $\mathbb{P}(\mathbf{C} = \mathbf{c}) = \frac{3!}{c_1!c_2!c_3!}(0.2)^{c_1}(0.3)^{c_2}(0.5)^{c_3}$ over all triples satisfying $X > 1.5\,\mu_X$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"First, $\bar{w} = 10(0.2) + 4(0.3) + 1(0.5) = 3.7$, so $\mu_X = 3(3.7) = 11.1$ and the threshold is $1.5\,\mu_X = 16.65$. "
            r"Since $X$ is an integer, $X > 16.65 \iff X \ge 17$, which requires $C_1 \ge 1$ (since $C_1 = 0$ gives at most $3 \cdot 4 = 12$). "
            r"Checking all triples with $10c_1 + 4c_2 + c_3 \ge 17$:"
            "\n"
            r"- $(3, 0, 0) \implies X=30$: $1 \cdot (0.2)^3 = 0.008$."
            "\n"
            r"- $(2, 1, 0) \implies X=24$: $3 \cdot (0.2)^2(0.3) = 0.036$."
            "\n"
            r"- $(2, 0, 1) \implies X=21$: $3 \cdot (0.2)^2(0.5) = 0.060$."
            "\n"
            r"- $(1, 2, 0) \implies X=18$: $3 \cdot (0.2)(0.3)^2 = 0.054$."
            "\n"
            r"Summing gives $0.008 + 0.036 + 0.060 + 0.054 = 0.158 = \frac{79}{500}$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{79}{500}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v4)}."
        ),
    )

    # 5. edge_mode: without_replacement, std_dev
    def _ans_5() -> float:
        pmf = _urn_pmf([6, 9], [4, -1], 4, "without_replacement")
        mu_x, var_x = _urn_moments([6, 9], [4, -1], 4, "without_replacement")
        assert mu_x == Fraction(4)
        assert var_x == Fraction(132, 7)
        sig_x = math.sqrt(float(var_x))
        val = sum(p for x, p in pmf.items() if abs(float(x - mu_x)) >= 1.2 * sig_x)
        assert val == Fraction(107, 455)
        return float(val)

    v5 = _ans_5()
    pb.add(
        5,
        bucket="edge_mode",
        mode_tags=["without_replacement", "std_dev"],
        params={
            "counts": [6, 9],
            "payoffs": [4, -1],
            "n": 4,
            "sampling_mode": "without_replacement",
            "query_mode": "std_dev",
            "a": None,
            "b": None,
            "kappa": 1.2,
        },
        question=(
            r"A cold-storage rack holds $15$ vaccine vials: $6$ active-dose vials rated at $+4$ units and $9$ placebo vials rated at $-1$ unit. "
            r"A researcher draws $4$ vials uniformly at random without replacement. "
            r"Let $X$ be the total rating of the $4$ vials, $\mu_X = \mathbb{E}[X]$, and $\sigma_X = \sqrt{\mathbb{V}(X)}$. "
            r"What is the exact probability that $|X - \mu_X| \ge 1.2\,\sigma_X$?"
        ),
        answer_exact="107/455",
        compute_fn=_ans_5,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $C_1 \sim \mathrm{Hyp}(15, 6, 4)$ be the number of active-dose vials drawn in $n = 4$ draws without replacement from $\mathbf{N} = (6, 9)$ ($N = 15$). "
            r"The total rating is $X = 4C_1 - (4 - C_1) = 5C_1 - 4$. We seek $\mathbb{P}(|X - \mu_X| \ge 1.2\,\sigma_X)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Using the finite-population mean and variance formulas: $\mu_X = n\bar{w}$ and $\mathbb{V}(X) = n\sigma_W^2 \frac{N - n}{N - 1}$. "
            r"Then evaluate the Hypergeometric PMF $\mathbb{P}(C_1 = c) = \frac{\binom{6}{c}\binom{9}{4-c}}{\binom{15}{4}}$ over $\{c : |X(c) - \mu_X| \ge 1.2\,\sigma_X\}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"With $p_1 = \frac{6}{15} = \frac{2}{5}$ and $p_2 = \frac{3}{5}$, $\bar{w} = 4(\frac{2}{5}) - 1(\frac{3}{5}) = 1$, so $\mu_X = 4(1) = 4$. "
            r"Next, $\sigma_W^2 = 16(\frac{2}{5}) + 1(\frac{3}{5}) - 1^2 = 6$, so:"
            "\n"
            r"$$\mathbb{V}(X) = 4 \cdot 6 \cdot \frac{15 - 4}{15 - 1} = 24 \cdot \frac{11}{14} = \frac{132}{7}, \qquad \sigma_X = \sqrt{\frac{132}{7}} \approx 4.342481.$$"
            "\n"
            r"Thus $1.2\,\sigma_X \approx 5.210977$, so $|X - 4| \ge 5.210977 \iff |5C_1 - 8| \ge 5.210977$. "
            r"Checking $C_1 \in \{0, 1, 2, 3, 4\}$: $C_1 = 0$ gives $|0-8|=8$, $C_1=1$ gives $3$, $C_1=2$ gives $2$, $C_1=3$ gives $7$, $C_1=4$ gives $12$. "
            r"Hence the qualifying values are $C_1 \in \{0, 3, 4\}$. With $\binom{15}{4} = 1365$:"
            "\n"
            r"$$\mathbb{P}(C_1 \in \{0, 3, 4\}) = \frac{\binom{6}{0}\binom{9}{4} + \binom{6}{3}\binom{9}{1} + \binom{6}{4}\binom{9}{0}}{1365} = \frac{126 + 180 + 15}{1365} = \frac{321}{1365} = \frac{107}{455}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{107}{455}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v5)}."
        ),
    )

    # 6. edge_mode: with_replacement, point
    def _ans_6() -> float:
        pmf = _urn_pmf([1, 2, 3, 4], [6, 3, 1, 0], 3, "with_replacement")
        val = pmf[Fraction(7)]
        assert val == Fraction(27, 250)
        return float(val)

    v6 = _ans_6()
    pb.add(
        6,
        bucket="edge_mode",
        mode_tags=["with_replacement", "point"],
        params={
            "counts": [1, 2, 3, 4],
            "payoffs": [6, 3, 1, 0],
            "n": 3,
            "sampling_mode": "with_replacement",
            "query_mode": "point",
            "a": 7,
            "b": None,
            "kappa": None,
        },
        question=(
            r"A $10$-sided die has $1$ face labeled $6$, $2$ faces labeled $3$, $3$ faces labeled $1$, and $4$ faces labeled $0$. "
            r"The die is rolled $3$ times independently (sampling with replacement). "
            r"What is the exact probability that the sum $X$ of the $3$ rolls equals $7$?"
        ),
        answer_exact="27/250",
        compute_fn=_ans_6,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $(C_1, C_2, C_3, C_4) \sim \mathrm{Multinomial}(3; 0.1, 0.2, 0.3, 0.4)$ be the counts of faces $6, 3, 1, 0$ in $n = 3$ independent rolls. "
            r"The total sum is $X = 6C_1 + 3C_2 + C_3$, and we seek $\mathbb{P}(X = 7)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By the Multinomial PMF, $\mathbb{P}(\mathbf{C} = \mathbf{c}) = \frac{3!}{c_1!c_2!c_3!c_4!}(0.1)^{c_1}(0.2)^{c_2}(0.3)^{c_3}(0.4)^{c_4}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Solving $6c_1 + 3c_2 + c_3 = 7$ with $c_1 + c_2 + c_3 + c_4 = 3$ yields two possible count vectors:"
            "\n"
            r"- $(1, 0, 1, 1)$: $\frac{3!}{1!0!1!1!}(0.1)(0.3)(0.4) = 6 \cdot 0.012 = 0.072$."
            "\n"
            r"- $(0, 2, 1, 0)$: $\frac{3!}{0!2!1!0!}(0.2)^2(0.3) = 3 \cdot 0.012 = 0.036$."
            "\n"
            r"Summing both gives $\mathbb{P}(X = 7) = 0.072 + 0.036 = 0.108 = \frac{27}{250}$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{27}{250}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v6)}."
        ),
    )

    # 7. trap: without_replacement, point (negative_payoff_cancellation)
    def _ans_7() -> float:
        pmf = _urn_pmf([4, 4, 4], [-2, 1, 4], 3, "without_replacement")
        val = pmf[Fraction(3)]
        assert val == Fraction(17, 55)
        return float(val)

    v7 = _ans_7()
    pb.add(
        7,
        bucket="trap",
        trap_tag="negative_payoff_cancellation",
        mode_tags=["without_replacement", "point"],
        params={
            "counts": [4, 4, 4],
            "payoffs": [-2, 1, 4],
            "n": 3,
            "sampling_mode": "without_replacement",
            "query_mode": "point",
            "a": 3,
            "b": None,
            "kappa": None,
        },
        question=(
            r"A deck of $12$ game cards contains $4$ penalty cards worth $-2$ points, $4$ neutral cards worth $1$ point, and $4$ bonus cards worth $4$ points. "
            r"A player draws $3$ cards uniformly at random without replacement. "
            r"What is the exact probability that the player's total score $X$ is exactly $3$ points?"
        ),
        answer_exact="17/55",
        compute_fn=_ans_7,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $(C_1, C_2, C_3)$ be the counts of $-2$, $1$, and $4$ point cards drawn in $n = 3$ draws without replacement from $\mathbf{N} = (4, 4, 4)$ ($N = 12$). "
            r"The total score is $X = -2C_1 + C_2 + 4C_3$, and we seek $\mathbb{P}(X = 3)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By the Multivariate Hypergeometric PMF, $\mathbb{P}(\mathbf{C} = \mathbf{c}) = \frac{\binom{4}{c_1}\binom{4}{c_2}\binom{4}{c_3}}{\binom{12}{3}}$, summing over all triples $\mathbf{c}$ such that $-2c_1 + c_2 + 4c_3 = 3$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Because negative and positive payoffs can cancel, two distinct count vectors yield $X = 3$:"
            "\n"
            r"- $(0, 3, 0) \implies 0 + 3 + 0 = 3$: $\binom{4}{0}\binom{4}{3}\binom{4}{0} = 4$."
            "\n"
            r"- $(1, 1, 1) \implies -2 + 1 + 4 = 3$: $\binom{4}{1}\binom{4}{1}\binom{4}{1} = 64$."
            "\n"
            r"With $\binom{12}{3} = 220$, we get $\mathbb{P}(X = 3) = \frac{4 + 64}{220} = \frac{68}{220} = \frac{17}{55}$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{17}{55}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v7)}."
        ),
    )

    # 8. trap: without_replacement, std_dev (finite_population_variance_factor)
    def _ans_8() -> float:
        pmf = _urn_pmf([4, 6], [3, 0], 6, "without_replacement")
        mu_x, var_x = _urn_moments([4, 6], [3, 0], 6, "without_replacement")
        assert mu_x == Fraction(36, 5)
        assert var_x == Fraction(144, 25)
        sig_x = math.sqrt(float(var_x))
        assert abs(sig_x - 2.4) < 1e-12
        val = sum(p for x, p in pmf.items() if abs(float(x - mu_x)) >= 1.2 * sig_x)
        assert val == Fraction(4, 21)
        return float(val)

    v8 = _ans_8()
    pb.add(
        8,
        bucket="trap",
        trap_tag="finite_population_variance_factor",
        mode_tags=["without_replacement", "std_dev"],
        params={
            "counts": [4, 6],
            "payoffs": [3, 0],
            "n": 6,
            "sampling_mode": "without_replacement",
            "query_mode": "std_dev",
            "a": None,
            "b": None,
            "kappa": 1.2,
        },
        question=(
            r"A box contains $10$ circuit boards: $4$ premium boards worth $\$3$ each and $6$ standard boards worth $\$0$ each. "
            r"An inspector selects $6$ boards uniformly at random without replacement. "
            r"Let $X$ be the total value of the $6$ selected boards, $\mu_X = \mathbb{E}[X]$, and $\sigma_X = \sqrt{\mathbb{V}(X)}$. "
            r"What is the exact probability that $|X - \mu_X| \ge 1.2\,\sigma_X$?"
        ),
        answer_exact="4/21",
        compute_fn=_ans_8,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $C_1 \sim \mathrm{Hyp}(10, 4, 6)$ be the count of premium boards drawn in $n = 6$ draws without replacement from $\mathbf{N} = (4, 6)$ ($N = 10$). "
            r"Then $X = 3C_1$, and we seek $\mathbb{P}(|X - \mu_X| \ge 1.2\,\sigma_X)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"For sampling without replacement, $\mu_X = n\bar{w}$ and $\mathbb{V}(X) = n\sigma_W^2 \frac{N - n}{N - 1}$ (including the finite-population correction factor $\frac{N-n}{N-1}$)."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Here $p_1 = 0.4$, $\bar{w} = 3(0.4) = 1.2$, and $\sigma_W^2 = 9(0.4)(0.6) = 2.16$. Thus:"
            "\n"
            r"$$\mu_X = 6(1.2) = 7.2, \qquad \mathbb{V}(X) = 6(2.16)\frac{10 - 6}{10 - 1} = 12.96 \cdot \frac{4}{9} = 5.76 = \frac{144}{25}, \qquad \sigma_X = \frac{12}{5} = 2.4.$$"
            "\n"
            r"The threshold is $1.2\,\sigma_X = 1.2(2.4) = 2.88$. Checking $|3C_1 - 7.2| \ge 2.88$ for $C_1 \in \{0, 1, 2, 3, 4\}$:"
            "\n"
            r"- $C_1 = 0 \implies |0 - 7.2| = 7.2 \ge 2.88$ (yes); $C_1 = 1 \implies |3 - 7.2| = 4.2 \ge 2.88$ (yes);"
            "\n"
            r"- $C_1 = 2 \implies |6 - 7.2| = 1.2$ (no); $C_1 = 3 \implies |9 - 7.2| = 1.8$ (no);"
            "\n"
            r"- $C_1 = 4 \implies |12 - 7.2| = 4.8 \ge 2.88$ (yes)."
            "\n"
            r"With $\binom{10}{6} = 210$:"
            "\n"
            r"$$\mathbb{P}(C_1 \in \{0, 1, 4\}) = \frac{\binom{4}{0}\binom{6}{6} + \binom{4}{1}\binom{6}{5} + \binom{4}{4}\binom{6}{2}}{210} = \frac{1 + 24 + 15}{210} = \frac{40}{210} = \frac{4}{21}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{4}{21}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v8)}."
        ),
    )

    # 9. twin of S03-G01-001: without_replacement, point
    def _ans_9() -> float:
        pmf = _urn_pmf([3, 4, 5], [8, 3, -2], 3, "without_replacement")
        val = pmf[Fraction(14)]
        assert val == Fraction(3, 20)
        return float(val)

    v9 = _ans_9()
    pb.add(
        9,
        bucket="twin",
        twin_of="S03-G01-001",
        mode_tags=["without_replacement", "point"],
        params={
            "counts": [3, 4, 5],
            "payoffs": [8, 3, -2],
            "n": 3,
            "sampling_mode": "without_replacement",
            "query_mode": "point",
            "a": 14,
            "b": None,
            "kappa": None,
        },
        question=(
            r"A botanist's sample bag holds $12$ seed packets: $3$ rare orchid packets yielding $8$ points each, "
            r"$4$ fern packets yielding $3$ points each, and $5$ weed packets incurring a $-2$ point penalty each. "
            r"She draws $3$ packets uniformly at random without replacement. "
            r"What is the exact probability that the total score $X$ of the $3$ drawn packets is $14$?"
        ),
        answer_exact="3/20",
        compute_fn=_ans_9,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $(C_1, C_2, C_3)$ be the counts of orchid, fern, and weed packets drawn in $n = 3$ draws without replacement from $\mathbf{N} = (3, 4, 5)$ ($N = 12$). "
            r"The total score is $X = 8C_1 + 3C_2 - 2C_3$, and we seek $\mathbb{P}(X = 14)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By the Multivariate Hypergeometric PMF, $\mathbb{P}(\mathbf{C} = \mathbf{c}) = \frac{\binom{3}{c_1}\binom{4}{c_2}\binom{5}{c_3}}{\binom{12}{3}}$ for $c_1 + c_2 + c_3 = 3$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Checking all triples summing to $3$, two count vectors satisfy $8c_1 + 3c_2 - 2c_3 = 14$:"
            "\n"
            r"- $(2, 0, 1)$: $\binom{3}{2}\binom{4}{0}\binom{5}{1} = 3 \cdot 1 \cdot 5 = 15$."
            "\n"
            r"- $(1, 2, 0)$: $\binom{3}{1}\binom{4}{2}\binom{5}{0} = 3 \cdot 6 \cdot 1 = 18$."
            "\n"
            r"With $\binom{12}{3} = 220$:"
            "\n"
            r"$$\mathbb{P}(X = 14) = \frac{15 + 18}{220} = \frac{33}{220} = \frac{3}{20}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{3}{20}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v9)}."
        ),
    )

    # 10. twin of S03-G01-007: without_replacement, point
    def _ans_10() -> float:
        pmf = _urn_pmf([3, 5, 4], [-3, 0, 3], 3, "without_replacement")
        val = pmf[Fraction(0)]
        assert val == Fraction(7, 22)
        return float(val)

    v10 = _ans_10()
    pb.add(
        10,
        bucket="twin",
        twin_of="S03-G01-007",
        mode_tags=["without_replacement", "point"],
        params={
            "counts": [3, 5, 4],
            "payoffs": [-3, 0, 3],
            "n": 3,
            "sampling_mode": "without_replacement",
            "query_mode": "point",
            "a": 0,
            "b": None,
            "kappa": None,
        },
        question=(
            r"A gemologist's pouch contains $12$ stones: $3$ flawed stones worth $-\$3$, $5$ quartz stones worth $\$0$, and $4$ ruby stones worth $\$3$. "
            r"She selects $3$ stones uniformly at random without replacement. "
            r"What is the exact probability that the total net value $X$ of the $3$ selected stones is $\$0$?"
        ),
        answer_exact="7/22",
        compute_fn=_ans_10,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $(C_1, C_2, C_3)$ be the counts of flawed, quartz, and ruby stones drawn in $n = 3$ draws without replacement from $\mathbf{N} = (3, 5, 4)$ ($N = 12$). "
            r"The total value is $X = -3C_1 + 3C_3$, and we seek $\mathbb{P}(X = 0)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By the Multivariate Hypergeometric PMF, $\mathbb{P}(\mathbf{C} = \mathbf{c}) = \frac{\binom{3}{c_1}\binom{5}{c_2}\binom{4}{c_3}}{\binom{12}{3}}$, summing over all triples with $-3c_1 + 3c_3 = 0 \iff c_1 = c_3$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"The two valid triples with $c_1 + c_2 + c_3 = 3$ and $c_1 = c_3$ are:"
            "\n"
            r"- $(0, 3, 0)$: $\binom{3}{0}\binom{5}{3}\binom{4}{0} = 10$."
            "\n"
            r"- $(1, 1, 1)$: $\binom{3}{1}\binom{5}{1}\binom{4}{1} = 3 \cdot 5 \cdot 4 = 60$."
            "\n"
            r"With $\binom{12}{3} = 220$, we get $\mathbb{P}(X = 0) = \frac{10 + 60}{220} = \frac{70}{220} = \frac{7}{22}$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{7}{22}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v10)}."
        ),
    )

    return pb.build_list()


if __name__ == "__main__":
    rows = build()
    print(f"Built {len(rows)} valid records for S03-G01.")
