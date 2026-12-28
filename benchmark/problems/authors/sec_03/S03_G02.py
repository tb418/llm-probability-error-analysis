"""S03-G02: Discrete Order Statistics (Minimum & Maximum) of i.i.d. Discrete Trials."""

from __future__ import annotations

from fractions import Fraction
import math
import sys
from pathlib import Path

ROOT = str(Path(__file__).resolve().parents[3])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from templates.author_lib import ProblemBuilder, fmt_p


def _order_pmf(a: int, b: int, probs: list[float] | None, k: int, stat: str) -> dict[int, Fraction]:
    vals = list(range(a, b + 1))
    m = len(vals)
    if probs is None:
        p = [Fraction(1, m)] * m
    else:
        p = [Fraction(str(x)) for x in probs]
    assert sum(p) == 1

    pmf: dict[int, Fraction] = {}
    if stat == "max":
        F: list[Fraction] = []
        acc = Fraction(0)
        for pj in p:
            acc += pj
            F.append(acc)
        for idx, x in enumerate(vals):
            f_prev = F[idx - 1] if idx > 0 else Fraction(0)
            pmf[x] = (F[idx] ** k) - (f_prev ** k)
    else:
        S = [Fraction(0)] * m
        acc = Fraction(0)
        for idx in range(m - 1, -1, -1):
            acc += p[idx]
            S[idx] = acc
        for idx, x in enumerate(vals):
            s_next = S[idx + 1] if idx + 1 < m else Fraction(0)
            pmf[x] = (S[idx] ** k) - (s_next ** k)
    assert sum(pmf.values()) == 1
    return pmf


def build() -> list[dict]:
    pb = ProblemBuilder("S03-G02")

    # 1. baseline: min, cdf
    def _ans_1() -> float:
        pmf = _order_pmf(1, 6, None, 3, "min")
        val = sum(v for x, v in pmf.items() if x <= 2)
        assert val == Fraction(19, 27)
        return float(val)

    v1 = _ans_1()
    pb.add(
        1,
        bucket="baseline",
        mode_tags=["min", "cdf"],
        params={
            "a": 1,
            "b": 6,
            "probs": None,
            "k": 3,
            "stat": "min",
            "query_mode": "cdf",
            "x1": None,
            "x2": 2,
            "kappa": None,
        },
        question=(
            r"Three fair $6$-sided dice (faces $1$ through $6$, each with probability $1/6$) are rolled independently. "
            r"Let $X = \min(D_1, D_2, D_3)$ be the smallest face value shown. "
            r"What is the exact probability that $X \le 2$?"
        ),
        answer_exact="19/27",
        compute_fn=_ans_1,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $D_1, D_2, D_3 \stackrel{\text{i.i.d.}}{\sim} \mathrm{DU}(1, 6)$ and $X = \min(D_1, D_2, D_3)$. We seek $F_X(2) = \mathbb{P}(X \le 2)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"For independent trials, $\min(D_1, \dots, D_k) > x \iff \forall i,\, D_i > x$, so $F_X(x) = 1 - [1 - F_D(x)]^k = 1 - \left(\frac{b - x}{b - a + 1}\right)^k$ for $x \in \{a, \dots, b\}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"With $a = 1, b = 6, k = 3, x = 2$, each die exceeds $2$ with probability $\frac{6 - 2}{6} = \frac{4}{6} = \frac{2}{3}$. Thus:"
            "\n"
            r"$$\mathbb{P}(X \le 2) = 1 - \left(\frac{2}{3}\right)^3 = 1 - \frac{8}{27} = \frac{19}{27}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{19}{27}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v1)}."
        ),
    )

    # 2. edge_mode: max, point
    def _ans_2() -> float:
        pmf = _order_pmf(1, 8, None, 3, "max")
        val = pmf[6]
        assert val == Fraction(91, 512)
        return float(val)

    v2 = _ans_2()
    pb.add(
        2,
        bucket="edge_mode",
        mode_tags=["max", "point"],
        params={
            "a": 1,
            "b": 8,
            "probs": None,
            "k": 3,
            "stat": "max",
            "query_mode": "point",
            "x1": 6,
            "x2": None,
            "kappa": None,
        },
        question=(
            r"A random number generator independently outputs $3$ integers $D_1, D_2, D_3$ drawn uniformly from $\{1, 2, \dots, 8\}$. "
            r"Let $X = \max(D_1, D_2, D_3)$. "
            r"What is the exact probability that $X = 6$?"
        ),
        answer_exact="91/512",
        compute_fn=_ans_2,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $D_1, D_2, D_3 \stackrel{\text{i.i.d.}}{\sim} \mathrm{DU}(1, 8)$ and $X = \max(D_1, D_2, D_3)$. We seek $p_X(6) = \mathbb{P}(X = 6)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Using the maximum CDF $F_X(x) = [F_D(x)]^k$ and differencing: $p_X(x) = F_X(x) - F_X(x - 1) = \left(\frac{x}{8}\right)^3 - \left(\frac{x-1}{8}\right)^3$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Substituting $x = 6$ and $k = 3$:"
            "\n"
            r"$$p_X(6) = \left(\frac{6}{8}\right)^3 - \left(\frac{5}{8}\right)^3 = \frac{216 - 125}{512} = \frac{91}{512}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{91}{512}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v2)}."
        ),
    )

    # 3. edge_mode: min, interval (non-uniform)
    def _ans_3() -> float:
        pmf = _order_pmf(1, 4, [0.1, 0.2, 0.3, 0.4], 4, "min")
        val = sum(v for x, v in pmf.items() if 2 <= x <= 3)
        assert val == Fraction(1261, 2000)
        return float(val)

    v3 = _ans_3()
    pb.add(
        3,
        bucket="edge_mode",
        mode_tags=["min", "interval"],
        params={
            "a": 1,
            "b": 4,
            "probs": [0.1, 0.2, 0.3, 0.4],
            "k": 4,
            "stat": "min",
            "query_mode": "interval",
            "x1": 2,
            "x2": 3,
            "kappa": None,
        },
        question=(
            r"Four independent parallel servers each return a latency tier $D_i \in \{1, 2, 3, 4\}$ with single-server probabilities "
            r"$p_1 = 0.1$, $p_2 = 0.2$, $p_3 = 0.3$, and $p_4 = 0.4$. "
            r"Let $X = \min(D_1, D_2, D_3, D_4)$ be the fastest (minimum) latency tier observed. "
            r"What is the exact probability that $2 \le X \le 3$?"
        ),
        answer_exact="1261/2000",
        compute_fn=_ans_3,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $D_1, D_2, D_3, D_4$ be i.i.d. on $\{1, 2, 3, 4\}$ with PMF $(0.1, 0.2, 0.3, 0.4)$ and $X = \min(D_1, D_2, D_3, D_4)$. "
            r"We seek $\mathbb{P}(2 \le X \le 3)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Using the survival function $S_D(x) = \mathbb{P}(D_i \ge x)$, we have $\mathbb{P}(X \ge x) = [S_D(x)]^k$, so "
            r"$\mathbb{P}(2 \le X \le 3) = \mathbb{P}(X \ge 2) - \mathbb{P}(X \ge 4) = [S_D(2)]^4 - [S_D(4)]^4$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Here $S_D(2) = 0.2 + 0.3 + 0.4 = 0.9$ and $S_D(4) = 0.4$. Therefore:"
            "\n"
            r"$$\mathbb{P}(2 \le X \le 3) = 0.9^4 - 0.4^4 = 0.6561 - 0.0256 = 0.6305 = \frac{1261}{2000}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{1261}{2000}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v3)}."
        ),
    )

    # 4. edge_mode: max, std_dev (non-uniform)
    def _ans_4() -> float:
        pmf = _order_pmf(0, 3, [0.3, 0.3, 0.2, 0.2], 3, "max")
        mu = sum(x * v for x, v in pmf.items())
        var = sum((x ** 2) * v for x, v in pmf.items()) - mu ** 2
        sig = math.sqrt(float(var))
        assert mu == Fraction(449, 200)
        assert var == Fraction(28999, 40000)
        val = sum(v for x, v in pmf.items() if abs(float(x - mu)) >= 1.0 * sig)
        assert val == Fraction(27, 125)
        return float(val)

    v4 = _ans_4()
    pb.add(
        4,
        bucket="edge_mode",
        mode_tags=["max", "std_dev"],
        params={
            "a": 0,
            "b": 3,
            "probs": [0.3, 0.3, 0.2, 0.2],
            "k": 3,
            "stat": "max",
            "query_mode": "std_dev",
            "x1": None,
            "x2": None,
            "kappa": 1.0,
        },
        question=(
            r"Three independent quality sensors each report an alert level $D_i \in \{0, 1, 2, 3\}$ with probabilities "
            r"$p_0 = 0.3$, $p_1 = 0.3$, $p_2 = 0.2$, and $p_3 = 0.2$. "
            r"Let $X = \max(D_1, D_2, D_3)$ be the highest alert level, with mean $\mu_X = \mathbb{E}[X]$ and standard deviation $\sigma_X = \sqrt{\mathbb{V}(X)}$. "
            r"What is the exact probability that $|X - \mu_X| \ge \sigma_X$?"
        ),
        answer_exact="27/125",
        compute_fn=_ans_4,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $D_1, D_2, D_3$ be i.i.d. on $\{0, 1, 2, 3\}$ with PMF $(0.3, 0.3, 0.2, 0.2)$, and $X = \max(D_1, D_2, D_3)$. "
            r"We seek $\mathbb{P}(|X - \mu_X| \ge \sigma_X)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Using $F_X(x) = [F_D(x)]^3$ and $p_X(x) = F_X(x) - F_X(x-1)$, we compute $\mu_X = \sum_{x=0}^3 x p_X(x)$ and $\sigma_X^2 = \sum_{x=0}^3 x^2 p_X(x) - \mu_X^2$, then sum $p_X(x)$ over $\{x : |x - \mu_X| \ge \sigma_X\}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"The single-trial CDF is $F_D = (0.3, 0.6, 0.8, 1.0)$, giving $F_X = (0.027, 0.216, 0.512, 1.0)$ and PMF:"
            "\n"
            r"$p_X(0) = 0.027$, $p_X(1) = 0.189$, $p_X(2) = 0.296$, $p_X(3) = 0.488$."
            "\n"
            r"Hence $\mu_X = 0(0.027) + 1(0.189) + 2(0.296) + 3(0.488) = 2.245 = \frac{449}{200}$, and "
            r"$\mathbb{E}[X^2] = 1(0.189) + 4(0.296) + 9(0.488) = 5.765$, so "
            r"$\sigma_X^2 = 5.765 - 2.245^2 = 0.724975 = \frac{28999}{40000}$ and $\sigma_X \approx 0.851455$. "
            r"Checking $|x - 2.245| \ge 0.851455$: $x = 0$ ($2.245 \ge 0.851$), $x = 1$ ($1.245 \ge 0.851$), $x = 2$ ($0.245 < 0.851$), $x = 3$ ($0.755 < 0.851$). "
            r"Thus only $x \in \{0, 1\}$ qualify, giving $\mathbb{P}(|X - \mu_X| \ge \sigma_X) = 0.027 + 0.189 = 0.216 = \frac{27}{125}$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{27}{125}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v4)}."
        ),
    )

    # 5. trap: min, cdf (min_cdf_complement_inversion)
    def _ans_5() -> float:
        pmf = _order_pmf(1, 5, [0.15, 0.25, 0.25, 0.2, 0.15], 4, "min")
        val = sum(v for x, v in pmf.items() if x <= 2)
        assert val == Fraction(544, 625)
        return float(val)

    v5 = _ans_5()
    pb.add(
        5,
        bucket="trap",
        trap_tag="min_cdf_complement_inversion",
        mode_tags=["min", "cdf"],
        params={
            "a": 1,
            "b": 5,
            "probs": [0.15, 0.25, 0.25, 0.2, 0.15],
            "k": 4,
            "stat": "min",
            "query_mode": "cdf",
            "x1": None,
            "x2": 2,
            "kappa": None,
        },
        question=(
            r"Four independent bidders each submit a secret rating $D_i \in \{1, 2, 3, 4, 5\}$ with single-bidder probabilities "
            r"$p_1 = 0.15$, $p_2 = 0.25$, $p_3 = 0.25$, $p_4 = 0.20$, and $p_5 = 0.15$. "
            r"Let $X = \min(D_1, D_2, D_3, D_4)$ be the lowest rating among the four bidders. "
            r"What is the exact probability that $X \le 2$?"
        ),
        answer_exact="544/625",
        compute_fn=_ans_5,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $D_1, \dots, D_4$ be i.i.d. on $\{1, 2, 3, 4, 5\}$ with PMF $(0.15, 0.25, 0.25, 0.20, 0.15)$, and $X = \min(D_1, D_2, D_3, D_4)$. "
            r"We seek $F_X(2) = \mathbb{P}(X \le 2)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Carefully note that $\min(D_1, \dots, D_4) \le 2$ is NOT $\{D_i \le 2 \text{ for all } i\}$; rather, its complement is $\{X > 2\} = \{D_i \ge 3 \text{ for all } i\}$. "
            r"Hence $F_X(2) = 1 - [S_D(3)]^4$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Here $S_D(3) = p_3 + p_4 + p_5 = 0.25 + 0.20 + 0.15 = 0.60 = \frac{3}{5}$. Therefore:"
            "\n"
            r"$$\mathbb{P}(X \le 2) = 1 - (0.6)^4 = 1 - \frac{81}{625} = \frac{544}{625}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{544}{625}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v5)}."
        ),
    )

    # 6. trap: max, interval (negative_support_order_stat)
    def _ans_6() -> float:
        pmf = _order_pmf(-3, 2, None, 3, "max")
        val = sum(v for x, v in pmf.items() if -1 <= x <= 1)
        assert val == Fraction(13, 24)
        return float(val)

    v6 = _ans_6()
    pb.add(
        6,
        bucket="trap",
        trap_tag="negative_support_order_stat",
        mode_tags=["max", "interval"],
        params={
            "a": -3,
            "b": 2,
            "probs": None,
            "k": 3,
            "stat": "max",
            "query_mode": "interval",
            "x1": -1,
            "x2": 1,
            "kappa": None,
        },
        question=(
            r"Three independent temperature sensors each record an integer offset $D_i$ uniformly distributed on $\{-3, -2, -1, 0, 1, 2\}$. "
            r"Let $X = \max(D_1, D_2, D_3)$ be the maximum recorded offset. "
            r"What is the exact probability that $-1 \le X \le 1$?"
        ),
        answer_exact="13/24",
        compute_fn=_ans_6,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $D_1, D_2, D_3 \stackrel{\text{i.i.d.}}{\sim} \mathrm{DU}(-3, 2)$ (cardinality $m = 2 - (-3) + 1 = 6$) and $X = \max(D_1, D_2, D_3)$. "
            r"We seek $\mathbb{P}(-1 \le X \le 1)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"For integer support starting at $a = -3$, $F_D(x) = \frac{x - (-3) + 1}{6} = \frac{x + 4}{6}$ for $x \in \{-3, \dots, 2\}$, and $F_X(x) = [F_D(x)]^3$. "
            r"For an inclusive integer interval, $\mathbb{P}(-1 \le X \le 1) = F_X(1) - F_X(-2)$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Computing $F_D(1) = \frac{1 + 4}{6} = \frac{5}{6}$ and $F_D(-2) = \frac{-2 + 4}{6} = \frac{2}{6} = \frac{1}{3}$:"
            "\n"
            r"$$\mathbb{P}(-1 \le X \le 1) = \left(\frac{5}{6}\right)^3 - \left(\frac{1}{3}\right)^3 = \frac{125}{216} - \frac{8}{216} = \frac{117}{216} = \frac{13}{24}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{13}{24}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v6)}."
        ),
    )

    # 7. twin of S03-G02-001: min, cdf
    def _ans_7() -> float:
        pmf = _order_pmf(1, 10, None, 3, "min")
        val = sum(v for x, v in pmf.items() if x <= 3)
        assert val == Fraction(657, 1000)
        return float(val)

    v7 = _ans_7()
    pb.add(
        7,
        bucket="twin",
        twin_of="S03-G02-001",
        mode_tags=["min", "cdf"],
        params={
            "a": 1,
            "b": 10,
            "probs": None,
            "k": 3,
            "stat": "min",
            "query_mode": "cdf",
            "x1": None,
            "x2": 3,
            "kappa": None,
        },
        question=(
            r"Three fair $10$-sided dice (faces $1$ through $10$, each with probability $1/10$) are rolled independently. "
            r"Let $X = \min(D_1, D_2, D_3)$ be the smallest number rolled. "
            r"What is the exact probability that $X \le 3$?"
        ),
        answer_exact="657/1000",
        compute_fn=_ans_7,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $D_1, D_2, D_3 \stackrel{\text{i.i.d.}}{\sim} \mathrm{DU}(1, 10)$ and $X = \min(D_1, D_2, D_3)$. We seek $F_X(3) = \mathbb{P}(X \le 3)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By independence, $F_X(x) = 1 - \left(\frac{b - x}{b - a + 1}\right)^k$ for $x \in \{a, \dots, b\}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"With $a = 1, b = 10, k = 3, x = 3$, each die exceeds $3$ with probability $\frac{10 - 3}{10} = \frac{7}{10}$. Thus:"
            "\n"
            r"$$\mathbb{P}(X \le 3) = 1 - \left(\frac{7}{10}\right)^3 = 1 - \frac{343}{1000} = \frac{657}{1000}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{657}{1000}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v7)}."
        ),
    )

    # 8. twin of S03-G02-005: min, cdf
    def _ans_8() -> float:
        pmf = _order_pmf(1, 4, [0.2, 0.3, 0.3, 0.2], 5, "min")
        val = sum(v for x, v in pmf.items() if x <= 1)
        assert val == Fraction(2101, 3125)
        return float(val)

    v8 = _ans_8()
    pb.add(
        8,
        bucket="twin",
        twin_of="S03-G02-005",
        mode_tags=["min", "cdf"],
        params={
            "a": 1,
            "b": 4,
            "probs": [0.2, 0.3, 0.3, 0.2],
            "k": 5,
            "stat": "min",
            "query_mode": "cdf",
            "x1": None,
            "x2": 1,
            "kappa": None,
        },
        question=(
            r"Five independent reviewers each assign a score $D_i \in \{1, 2, 3, 4\}$ to a manuscript with single-reviewer probabilities "
            r"$p_1 = 0.2$, $p_2 = 0.3$, $p_3 = 0.3$, and $p_4 = 0.2$. "
            r"Let $X = \min(D_1, D_2, D_3, D_4, D_5)$ be the lowest score assigned. "
            r"What is the exact probability that $X \le 1$?"
        ),
        answer_exact="2101/3125",
        compute_fn=_ans_8,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $D_1, \dots, D_5$ be i.i.d. on $\{1, 2, 3, 4\}$ with PMF $(0.2, 0.3, 0.3, 0.2)$, and $X = \min(D_1, \dots, D_5)$. "
            r"We seek $\mathbb{P}(X \le 1)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Using the complement $\{X > 1\} = \{D_i \ge 2 \text{ for all } i\}$, $F_X(1) = 1 - [S_D(2)]^5$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Since $S_D(2) = 1 - p_1 = 0.8 = \frac{4}{5}$:"
            "\n"
            r"$$\mathbb{P}(X \le 1) = 1 - \left(\frac{4}{5}\right)^5 = 1 - \frac{1024}{3125} = \frac{2101}{3125}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{2101}{3125}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v8)}."
        ),
    )

    return pb.build_list()


if __name__ == "__main__":
    rows = build()
    print(f"Built {len(rows)} valid records for S03-G02.")
