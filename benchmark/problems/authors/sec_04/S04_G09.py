"""S04-G09: Discrete Uniform Outcomes & Conditional Single-Success Trial Position."""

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
    pb = ProblemBuilder("S04-G09")

    # 1. baseline: direct, interval
    def _ans_1() -> float:
        val = Fraction(13 - 6 + 1, 20 - 1 + 1)
        assert val == Fraction(2, 5)
        return float(val)

    v1 = _ans_1()
    pb.add(
        1,
        bucket="baseline",
        mode_tags=["direct", "interval"],
        params={"du_mode": "direct", "m": 1, "n": 20, "op": "interval", "a": 6, "b": 13},
        question=(
            r"A fair $20$-sided die generates an outcome $X \sim \mathrm{DU}(1, 20)$ uniformly on the integers $\{1, 2, \dots, 20\}$. "
            r"What is the probability that $6 \le X \le 13$?"
        ),
        answer_exact="2/5",
        compute_fn=_ans_1,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X \sim \mathrm{DU}(1, 20)$ on $\{1, \dots, 20\}$, with support length $L = 20$. We seek $\mathbb{P}(6 \le X \le 13)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"For $X \sim \mathrm{DU}(m, n)$, $\mathbb{P}(a \le X \le b) = \frac{b - a + 1}{n - m + 1}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Substituting $a = 6, b = 13, m = 1, n = 20$:"
            "\n"
            r"$$\mathbb{P}(6 \le X \le 13) = \frac{13 - 6 + 1}{20 - 1 + 1} = \frac{8}{20} = \frac{2}{5}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{2}{5}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v1)}."
        ),
    )

    # 2. edge_mode: cond_bernoulli, mod
    def _ans_2() -> float:
        count = sum(1 for k in range(1, 16) if k % 4 == 1)
        val = Fraction(count, 15)
        assert val == Fraction(4, 15)
        return float(val)

    v2 = _ans_2()
    pb.add(
        2,
        bucket="edge_mode",
        mode_tags=["cond_bernoulli", "mod"],
        params={"du_mode": "cond_bernoulli", "m": 1, "n": 15, "p": 0.1, "op": "mod", "mod_m": 4, "r": 1},
        question=(
            r"A system runs $15$ mutually independent $\mathrm{Bern}(0.1)$ checks $I_1, \dots, I_{15}$. "
            r"Conditioned on the event $C = \{\sum_{j=1}^{15} I_j = 1\}$ that precisely one check fails (records a $1$), "
            r"let $X \in \{1, \dots, 15\}$ be the index of that single failing check. "
            r"What is the conditional probability $\mathbb{P}(X \bmod 4 = 1 \mid C)$?"
        ),
        answer_exact="4/15",
        compute_fn=_ans_2,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $S = \sum_{j=1}^{15} I_j \sim \mathrm{B}(15, 0.1)$, and $C = \{S = 1\}$. "
            r"Given $C$, $X \in \{1, \dots, 15\}$ is the unique index with $I_X = 1$. We seek $\mathbb{P}(X \equiv 1 \pmod 4 \mid C)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"For every $k \in \{1, \dots, n\}$, $\mathbb{P}(X = k \mid S = 1) = \frac{p(1-p)^{n-1}}{n p (1-p)^{n-1}} = \frac{1}{n}$, "
            r"so $X \mid C \sim \mathrm{DU}(1, n)$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"The integers in $\{1, \dots, 15\}$ congruent to $1 \pmod 4$ are $\{1, 5, 9, 13\}$, which is $4$ values out of $15$. "
            r"Hence $\mathbb{P}(X \bmod 4 = 1 \mid C) = \frac{4}{15}$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{4}{15}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v2)}."
        ),
    )

    # 3. trap: cond_bernoulli, sd_band (p-invariance + DU variance (n^2-1)/12)
    def _ans_3() -> float:
        mu = 6.5
        sigma = math.sqrt((12 ** 2 - 1) / 12)
        lo = math.ceil(mu - 1.0 * sigma)
        hi = math.floor(mu + 1.0 * sigma)
        count = max(0, min(12, hi) - max(1, lo) + 1)
        val = Fraction(count, 12)
        assert val == Fraction(1, 2)
        return float(val)

    v3 = _ans_3()
    pb.add(
        3,
        bucket="trap",
        trap_tag="du_cond_bernoulli_invariance",
        mode_tags=["cond_bernoulli", "sd_band"],
        params={"du_mode": "cond_bernoulli", "m": 1, "n": 12, "p": 0.15, "op": "sd_band", "kappa": 1.0},
        question=(
            r"Twelve mutually independent $\mathrm{Bern}(0.15)$ trials $I_1, \dots, I_{12}$ are performed. "
            r"Conditioned on the event $C = \{\sum_{j=1}^{12} I_j = 1\}$ that precisely one trial succeeds, "
            r"let $X \in \{1, \dots, 12\}$ be the index of that single success, with conditional mean $\mu$ and conditional standard deviation $\sigma$. "
            r"What is the conditional probability $\mathbb{P}(|X - \mu| \le 1.0\,\sigma \mid C)$?"
        ),
        answer_exact="1/2",
        compute_fn=_ans_3,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Conditioned on $C = \{\sum_{j=1}^{12} I_j = 1\}$, $X \mid C \sim \mathrm{DU}(1, 12)$ regardless of $p = 0.15$. "
            r"We seek $\mathbb{P}(|X - \mu| \le \sigma \mid C)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"For $X \sim \mathrm{DU}(1, n)$, $\mu = \frac{n + 1}{2}$ and $\sigma = \sqrt{\frac{n^2 - 1}{12}}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"With $n = 12$: $\mu = 6.5$ and $\sigma = \sqrt{\frac{143}{12}} \approx 3.452053$. "
            r"The band $[\mu - \sigma, \mu + \sigma] \approx [3.0479, 9.9521]$ contains the $6$ integers $\{4, 5, 6, 7, 8, 9\}$, "
            r"so $\mathbb{P}(|X - \mu| \le \sigma \mid C) = \frac{6}{12} = \frac{1}{2}$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{1}{2}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v3)}."
        ),
    )

    # 4. trap: direct, mod (m != 1 lower bound)
    def _ans_4() -> float:
        count = sum(1 for k in range(5, 25) if k % 3 == 0)
        val = Fraction(count, 24 - 5 + 1)
        assert val == Fraction(7, 20)
        return float(val)

    v4 = _ans_4()
    pb.add(
        4,
        bucket="trap",
        trap_tag="du_non_one_lower_bound",
        mode_tags=["direct", "mod"],
        params={"du_mode": "direct", "m": 5, "n": 24, "op": "mod", "mod_m": 3, "r": 0},
        question=(
            r"An integer $X$ is drawn uniformly at random from $\{5, 6, \dots, 24\}$, so $X \sim \mathrm{DU}(5, 24)$. "
            r"What is the probability that $X$ is divisible by $3$ (i.e., $X \bmod 3 = 0$)?"
        ),
        answer_exact="7/20",
        compute_fn=_ans_4,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X \sim \mathrm{DU}(5, 24)$, which has support length $L = 24 - 5 + 1 = 20$. We seek $\mathbb{P}(X \bmod 3 = 0)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Count the integers in $\{m, \dots, n\}$ satisfying $k \equiv r \pmod M$ and divide by $L = n - m + 1$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"The multiples of $3$ in $\{5, \dots, 24\}$ are $\{6, 9, 12, 15, 18, 21, 24\}$, which is $7$ integers out of $20$. "
            r"Hence $\mathbb{P}(X \bmod 3 = 0) = \frac{7}{20}$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{7}{20}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v4)}."
        ),
    )

    # 5. twin of 003: cond_bernoulli, sd_band
    def _ans_5() -> float:
        mu = 5.0
        sigma = math.sqrt((9 ** 2 - 1) / 12)
        lo = math.ceil(mu - 1.2 * sigma)
        hi = math.floor(mu + 1.2 * sigma)
        count = max(0, min(9, hi) - max(1, lo) + 1)
        val = Fraction(count, 9)
        assert val == Fraction(7, 9)
        return float(val)

    v5 = _ans_5()
    pb.add(
        5,
        bucket="twin",
        twin_of="S04-G09-003",
        mode_tags=["cond_bernoulli", "sd_band"],
        params={"du_mode": "cond_bernoulli", "m": 1, "n": 9, "p": 0.12, "op": "sd_band", "kappa": 1.2},
        question=(
            r"Nine mutually independent $\mathrm{Bern}(0.12)$ sensor pings $I_1, \dots, I_9$ are transmitted. "
            r"Conditioned on the event $C = \{\sum_{j=1}^{9} I_j = 1\}$ that precisely one ping is received, "
            r"let $X \in \{1, \dots, 9\}$ be the index of that single received ping, with conditional mean $\mu$ and conditional standard deviation $\sigma$. "
            r"What is the conditional probability $\mathbb{P}(|X - \mu| \le 1.2\,\sigma \mid C)$?"
        ),
        answer_exact="7/9",
        compute_fn=_ans_5,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Conditioned on $C = \{\sum_{j=1}^{9} I_j = 1\}$, $X \mid C \sim \mathrm{DU}(1, 9)$ independently of $p = 0.12$. "
            r"We seek $\mathbb{P}(|X - \mu| \le 1.2\,\sigma \mid C)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"For $X \sim \mathrm{DU}(1, 9)$, $\mu = \frac{1 + 9}{2} = 5$ and $\sigma = \sqrt{\frac{9^2 - 1}{12}}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Here $\sigma = \sqrt{\frac{80}{12}} = \sqrt{\frac{20}{3}} \approx 2.581989$, so $1.2\,\sigma \approx 3.098387$. "
            r"The interval $[5 - 3.0984, 5 + 3.0984] = [1.9016, 8.0984]$ contains the $7$ integers $\{2, 3, 4, 5, 6, 7, 8\}$, "
            r"giving $\mathbb{P}(|X - \mu| \le 1.2\,\sigma \mid C) = \frac{7}{9}$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{7}{9}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v5)}."
        ),
    )

    return pb.build_list()


if __name__ == "__main__":
    rows = build()
    print(f"Built {len(rows)} valid records for S04-G09.")
