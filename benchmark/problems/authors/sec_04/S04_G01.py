"""S04-G01: Binomial Event Counts, Parity, System Reliability & Derived Indicators."""

from __future__ import annotations

from fractions import Fraction
import math
import sys
from pathlib import Path

ROOT = str(Path(__file__).resolve().parents[3])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from templates.author_lib import ProblemBuilder, fmt_p


def _binom_pmf(n: int, p: Fraction, k: int) -> Fraction:
    return math.comb(n, k) * (p ** k) * ((1 - p) ** (n - k))


def build() -> list[dict]:
    pb = ProblemBuilder("S04-G01")

    # 1. baseline: bern, ge
    def _ans_1() -> float:
        p = Fraction(3, 10)
        val = 1 - sum(_binom_pmf(10, p, k) for k in range(4))
        assert val == Fraction(218993301, 625000000)
        return float(val)

    v1 = _ans_1()
    pb.add(
        1,
        bucket="baseline",
        mode_tags=["bern", "ge"],
        params={"m_trial": "bern", "n": 10, "p": 0.3, "op": "ge", "a": 4},
        question=(
            r"A clinical diagnostic assay tests $10$ mutually independent blood samples. "
            r"Each sample tests positive with probability $0.3$. "
            r"What is the probability that at least $4$ samples test positive?"
        ),
        answer_exact="218993301/625000000",
        compute_fn=_ans_1,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $I_1, \dots, I_{10} \stackrel{\text{i.i.d.}}{\sim} \mathrm{Bern}(0.3)$ indicate whether each sample tests positive, "
            r"and let $X = \sum_{i=1}^{10} I_i \sim \mathrm{B}(10, 0.3)$ be the total number of positive samples. "
            r"We seek $\mathbb{P}(X \ge 4)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By the Binomial PMF and the complement rule, "
            r"$\mathbb{P}(X \ge a) = 1 - \sum_{k=0}^{a-1} \binom{n}{k} p^k (1 - p)^{n-k}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"With $n = 10$, $p = \frac{3}{10}$, $1 - p = \frac{7}{10}$, and $a = 4$:"
            "\n"
            r"$$\mathbb{P}(X \le 3) = \sum_{k=0}^{3} \binom{10}{k} \left(\frac{3}{10}\right)^k \left(\frac{7}{10}\right)^{10-k} "
            r"= \frac{7^{10} + 10 \cdot 3 \cdot 7^9 + 45 \cdot 9 \cdot 7^8 + 120 \cdot 27 \cdot 7^7}{10^{10}} "
            r"= \frac{6496107184}{10^{10}}.$$"
            "\n"
            r"Taking the complement gives $\mathbb{P}(X \ge 4) = 1 - \frac{6496107184}{10^{10}} = \frac{3503892816}{10^{10}} = \frac{218993301}{625000000}$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{218993301}{625000000}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v1)}."
        ),
    )

    # 2. edge_mode: unif_thresh, even
    def _ans_2() -> float:
        p = Fraction(1, 4)
        val = (1 + (1 - 2 * p) ** 8) / 2
        assert val == Fraction(257, 512)
        return float(val)

    v2 = _ans_2()
    pb.add(
        2,
        bucket="edge_mode",
        mode_tags=["unif_thresh", "even"],
        params={"m_trial": "unif_thresh", "n": 8, "p": 0.25, "op": "even"},
        question=(
            r"Eight independent sensors each generate a continuous uniform random voltage $U_i \sim \mathrm{U}(0, 1)$, "
            r"and sensor $i$ triggers an alert if $U_i < 0.25$. "
            r"What is the probability that an even number of sensors trigger an alert (including $0$)?"
        ),
        answer_exact="257/512",
        compute_fn=_ans_2,
        working=(
            "**1. Setup & Random Variables**\n"
            r"For $i = 1, \dots, 8$, let $I_i = \mathbb{I}(U_i < 0.25)$ where $U_i \stackrel{\text{i.i.d.}}{\sim} \mathrm{U}(0, 1)$. "
            r"Then $I_i \stackrel{\text{i.i.d.}}{\sim} \mathrm{Bern}(0.25)$, so $X = \sum_{i=1}^{8} I_i \sim \mathrm{B}(8, 0.25)$. "
            r"We seek $\mathbb{P}(X \text{ is even})$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Expanding $(q + p)^n + (q - p)^n$ by the Binomial Theorem cancels odd powers of $p$ and doubles even powers, giving "
            r"$\mathbb{P}(X \text{ is even}) = \frac{1 + (1 - 2p)^n}{2}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Substituting $n = 8$ and $p = \frac{1}{4}$:"
            "\n"
            r"$$\mathbb{P}(X \text{ is even}) = \frac{1 + \left(1 - 2 \cdot \frac{1}{4}\right)^8}{2} = \frac{1 + \left(\frac{1}{2}\right)^8}{2} = \frac{1 + \frac{1}{256}}{2} = \frac{257}{512}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{257}{512}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v2)}."
        ),
    )

    # 3. edge_mode: unif_digit, interval
    def _ans_3() -> float:
        p = Fraction(1, 5)
        val = sum(_binom_pmf(12, p, k) for k in range(2, 5))
        assert val == Fraction(159318016, 244140625)
        return float(val)

    v3 = _ans_3()
    pb.add(
        3,
        bucket="edge_mode",
        mode_tags=["unif_digit", "interval"],
        params={"m_trial": "unif_digit", "n": 12, "d": 5, "t": 2, "op": "interval", "a": 2, "b": 4},
        question=(
            r"A pseudo-random generator produces $12$ mutually independent draws $U_1, \dots, U_{12} \sim \mathrm{U}(0, 1)$, "
            r"and converts each into a base-$5$ digit $D_i = \lfloor 5 U_i \rfloor \in \{0, 1, 2, 3, 4\}$. "
            r"What is the probability that the digit $2$ appears between $2$ and $4$ times inclusive?"
        ),
        answer_exact="159318016/244140625",
        compute_fn=_ans_3,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Since $U_i \sim \mathrm{U}(0, 1)$, $\mathbb{P}(D_i = 2) = \mathbb{P}(2/5 \le U_i < 3/5) = \frac{1}{5}$. "
            r"Let $X = \sum_{i=1}^{12} \mathbb{I}(D_i = 2) \sim \mathrm{B}(12, 1/5)$. We seek $\mathbb{P}(2 \le X \le 4)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Using the Binomial PMF, $\mathbb{P}(a \le X \le b) = \sum_{k=a}^{b} \binom{n}{k} p^k (1 - p)^{n-k}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"With $n = 12$ and $p = \frac{1}{5}$:"
            "\n"
            r"$$\mathbb{P}(2 \le X \le 4) = \sum_{k=2}^{4} \binom{12}{k} \left(\frac{1}{5}\right)^k \left(\frac{4}{5}\right)^{12-k} "
            r"= \frac{66 \cdot 4^{10} + 220 \cdot 4^9 + 495 \cdot 4^8}{5^{12}} = \frac{159318016}{244140625}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{159318016}{244140625}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v3)}."
        ),
    )

    # 4. edge_mode: die_match, payoff_ge
    def _ans_4() -> float:
        p = Fraction(1, 8)
        val = 1 - _binom_pmf(6, p, 0) - _binom_pmf(6, p, 1)
        assert val == Fraction(43653, 262144)
        return float(val)

    v4 = _ans_4()
    pb.add(
        4,
        bucket="edge_mode",
        mode_tags=["die_match", "payoff_ge"],
        params={"m_trial": "die_match", "n": 6, "d": 8, "t": 5, "op": "payoff_ge", "l": 3, "w": 2},
        question=(
            r"A carnival game rolls $6$ mutually independent fair $8$-sided dice (faces $1$ through $8$). "
            r"A player stakes $3$ tokens and chooses face $5$: if $X = 0$ dice show face $5$, the player loses the stake ($W = -3$); "
            r"otherwise, the player's net payoff is $W = X$ tokens. "
            r"What is the probability that the player's net payoff satisfies $W \ge 2$?"
        ),
        answer_exact="43653/262144",
        compute_fn=_ans_4,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X$ be the number of dice showing face $5$ out of $n = 6$ independent fair $8$-sided dice. "
            r"Each die matches $5$ with probability $p = \frac{1}{8}$, so $X \sim \mathrm{B}(6, 1/8)$. "
            r"The payoff is $W = -3\,\mathbb{I}(X = 0) + X\,\mathbb{I}(X \ge 1)$, and we seek $\mathbb{P}(W \ge 2)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"For $w \ge 1$, the event $\{W \ge w\}$ is identical to $\{X \ge w\}$. "
            r"By the complement rule, $\mathbb{P}(X \ge 2) = 1 - \mathbb{P}(X = 0) - \mathbb{P}(X = 1)$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Substituting $n = 6$ and $p = \frac{1}{8}$:"
            "\n"
            r"$$\mathbb{P}(X = 0) = \left(\frac{7}{8}\right)^6 = \frac{117649}{262144}, \qquad "
            r"\mathbb{P}(X = 1) = 6 \cdot \frac{1}{8} \left(\frac{7}{8}\right)^5 = \frac{100842}{262144}.$$"
            "\n"
            r"Hence $\mathbb{P}(W \ge 2) = 1 - \frac{117649 + 100842}{262144} = \frac{43653}{262144}$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{43653}{262144}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v4)}."
        ),
    )

    # 5. trap: die_match, payoff_eq (W = -l corresponds to X = 0)
    def _ans_5() -> float:
        p = Fraction(1, 6)
        val = _binom_pmf(4, p, 0)
        assert val == Fraction(625, 1296)
        return float(val)

    v5 = _ans_5()
    pb.add(
        5,
        bucket="trap",
        trap_tag="payoff_zero_vs_stake",
        mode_tags=["die_match", "payoff_eq"],
        params={"m_trial": "die_match", "n": 4, "d": 6, "t": 6, "op": "payoff_eq", "l": 2, "w": -2},
        question=(
            r"A player rolls $4$ mutually independent fair $6$-sided dice (faces $1$ through $6$) and bets on face $6$ with a stake of $\ell = 2$ tokens. "
            r"The net payoff is $W = -2$ if $X = 0$ dice show face $6$, and $W = X$ if $X \ge 1$ dice show face $6$. "
            r"What is the probability that $W = -2$?"
        ),
        answer_exact="625/1296",
        compute_fn=_ans_5,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X \sim \mathrm{B}(4, 1/6)$ be the number of dice showing face $6$. "
            r"The piecewise payoff is $W = -2\,\mathbb{I}(X = 0) + X\,\mathbb{I}(X \ge 1)$, and we seek $\mathbb{P}(W = -2)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Since $W \ge 1$ whenever $X \ge 1$, the event $\{W = -2\}$ occurs if and only if $\{X = 0\}$, "
            r"so $\mathbb{P}(W = -2) = (1 - p)^n$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"With $n = 4$ and $p = \frac{1}{6}$:"
            "\n"
            r"$$\mathbb{P}(W = -2) = \mathbb{P}(X = 0) = \left(\frac{5}{6}\right)^4 = \frac{625}{1296}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{625}{1296}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v5)}."
        ),
    )

    # 6. trap: bern, interval (1 <= X <= n-1, mixed composition)
    def _ans_6() -> float:
        p = Fraction(1, 2)
        val = sum(_binom_pmf(6, p, k) for k in range(1, 6))
        assert val == Fraction(31, 32)
        return float(val)

    v6 = _ans_6()
    pb.add(
        6,
        bucket="trap",
        trap_tag="complement_both_extremes",
        mode_tags=["bern", "interval"],
        params={"m_trial": "bern", "n": 6, "p": 0.5, "op": "interval", "a": 1, "b": 5},
        question=(
            r"A family plans to have $6$ children, and each child is independently a boy or a girl with probability $0.5$. "
            r"What is the probability that the family has at least one boy and at least one girl?"
        ),
        answer_exact="31/32",
        compute_fn=_ans_6,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X \sim \mathrm{B}(6, 0.5)$ denote the number of boys among the $n = 6$ children. "
            r"Having at least one boy and at least one girl is the event $\{1 \le X \le 5\}$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By the complement rule, $\mathbb{P}(1 \le X \le n - 1) = 1 - \mathbb{P}(X = 0) - \mathbb{P}(X = n)$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"For $n = 6$ and $p = \frac{1}{2}$, both extreme outcomes (all girls $X = 0$ and all boys $X = 6$) have probability $(1/2)^6 = \frac{1}{64}$:"
            "\n"
            r"$$\mathbb{P}(1 \le X \le 5) = 1 - \frac{1}{64} - \frac{1}{64} = 1 - \frac{2}{64} = \frac{31}{32}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{31}{32}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v6)}."
        ),
    )

    # 7. twin of 001: bern, ge
    def _ans_7() -> float:
        p = Fraction(7, 20)
        val = 1 - sum(_binom_pmf(12, p, k) for k in range(5))
        assert val == 1 - sum(math.comb(12, k) * Fraction(7, 20) ** k * Fraction(13, 20) ** (12 - k) for k in range(5))
        return float(val)

    v7 = _ans_7()
    pb.add(
        7,
        bucket="twin",
        twin_of="S04-G01-001",
        mode_tags=["bern", "ge"],
        params={"m_trial": "bern", "n": 12, "p": 0.35, "op": "ge", "a": 5},
        question=(
            r"A satellite transmits $12$ mutually independent data packets through a noisy channel, "
            r"and each packet is corrupted with probability $0.35$. "
            r"What is the probability that at least $5$ packets are corrupted?"
        ),
        answer_exact="1 - sum_{k=0}^{4} C(12,k) (7/20)^k (13/20)^(12-k)",
        compute_fn=_ans_7,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X \sim \mathrm{B}(12, 0.35)$ be the number of corrupted packets out of $n = 12$ independent transmissions. "
            r"We seek $\mathbb{P}(X \ge 5)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Using the Binomial PMF and the complement rule, $\mathbb{P}(X \ge 5) = 1 - \sum_{k=0}^{4} \binom{12}{k} p^k (1 - p)^{12-k}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"With $p = \frac{7}{20}$ and $1 - p = \frac{13}{20}$:"
            "\n"
            r"$$\mathbb{P}(X \le 4) = \sum_{k=0}^{4} \binom{12}{k} \left(\frac{7}{20}\right)^k \left(\frac{13}{20}\right)^{12-k} \approx 0.583254,$$"
            "\n"
            r"so $\mathbb{P}(X \ge 5) = 1 - \mathbb{P}(X \le 4)$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$1 - \sum_{k=0}^{4} \binom{12}{k} \left(\frac{7}{20}\right)^k \left(\frac{13}{20}\right)^{12-k}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the expression gives {fmt_p(v7)}."
        ),
    )

    # 8. twin of 006: bern, interval
    def _ans_8() -> float:
        p = Fraction(1, 2)
        val = sum(_binom_pmf(5, p, k) for k in range(1, 5))
        assert val == Fraction(15, 16)
        return float(val)

    v8 = _ans_8()
    pb.add(
        8,
        bucket="twin",
        twin_of="S04-G01-006",
        mode_tags=["bern", "interval"],
        params={"m_trial": "bern", "n": 5, "p": 0.5, "op": "interval", "a": 1, "b": 4},
        question=(
            r"A distributed cluster assigns $5$ mutually independent worker nodes, each independently placed "
            r"into the primary pool or the backup pool with probability $0.5$. "
            r"What is the probability that both pools receive at least one worker node?"
        ),
        answer_exact="15/16",
        compute_fn=_ans_8,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X \sim \mathrm{B}(5, 0.5)$ be the number of nodes assigned to the primary pool. "
            r"Both pools receiving at least one node corresponds to $\{1 \le X \le 4\}$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By the complement rule, $\mathbb{P}(1 \le X \le 4) = 1 - \mathbb{P}(X = 0) - \mathbb{P}(X = 5)$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Since $\mathbb{P}(X = 0) = \mathbb{P}(X = 5) = (1/2)^5 = \frac{1}{32}$:"
            "\n"
            r"$$\mathbb{P}(1 \le X \le 4) = 1 - \frac{1}{32} - \frac{1}{32} = \frac{15}{16}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{15}{16}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v8)}."
        ),
    )

    return pb.build_list()


if __name__ == "__main__":
    rows = build()
    print(f"Built {len(rows)} valid records for S04-G01.")
