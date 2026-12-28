"""S04-G04: Negative Binomial Failure Counts, Exact Milestone Timing & Joint Success Positions."""

from __future__ import annotations

from fractions import Fraction
import math
import sys
from pathlib import Path

ROOT = str(Path(__file__).resolve().parents[3])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from templates.author_lib import ProblemBuilder, fmt_p


def _nb_pmf(r: int, p: Fraction, k: int) -> Fraction:
    return math.comb(r + k - 1, r - 1) * ((1 - p) ** k) * (p ** r)


def build() -> list[dict]:
    pb = ProblemBuilder("S04-G04")

    # 1. baseline: eq
    def _ans_1() -> float:
        p = Fraction(2, 5)
        val = _nb_pmf(3, p, 4)
        assert val == Fraction(1944, 15625)
        return float(val)

    v1 = _ans_1()
    pb.add(
        1,
        bucket="baseline",
        mode_tags=["eq"],
        params={"p": 0.4, "r": 3, "op": "eq", "a": 4},
        question=(
            r"An exploration team drills mutually independent test probes, where each probe finds water with probability $0.4$. "
            r"Let $Z \sim \mathrm{NB}(3, 0.4)$ denote the number of dry probes before the $3$rd successful probe (support $\{0, 1, 2, \dots\}$). "
            r"What is the probability that $Z = 4$?"
        ),
        answer_exact="1944/15625",
        compute_fn=_ans_1,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $Z \sim \mathrm{NB}(3, 0.4)$ be the number of failures before the $r = 3$rd success in independent $\mathrm{Bern}(0.4)$ trials, "
            r"with support $\{0, 1, 2, \dots\}$. We seek $\mathbb{P}(Z = 4)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By the Negative Binomial PMF, $\mathbb{P}(Z = k) = \binom{r + k - 1}{r - 1} (1 - p)^k p^r$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Substituting $r = 3$, $k = 4$, and $p = \frac{2}{5}$:"
            "\n"
            r"$$\mathbb{P}(Z = 4) = \binom{3 + 4 - 1}{3 - 1} \left(\frac{3}{5}\right)^4 \left(\frac{2}{5}\right)^3 "
            r"= \binom{6}{2} \frac{81}{625} \cdot \frac{8}{125} = 15 \cdot \frac{648}{78125} = \frac{1944}{15625}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{1944}{15625}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v1)}."
        ),
    )

    # 2. edge_mode: joint_two
    def _ans_2() -> float:
        p = Fraction(1, 2)
        val = math.comb(4 - 1, 2 - 1) * math.comb(7 - 4 - 1, 4 - 2 - 1) * (p ** 4) * ((1 - p) ** (7 - 4))
        assert val == Fraction(3, 64)
        return float(val)

    v2 = _ans_2()
    pb.add(
        2,
        bucket="edge_mode",
        mode_tags=["joint_two"],
        params={"p": 0.5, "op": "joint_two", "k1": 2, "t1": 4, "k2": 4, "t2": 7},
        question=(
            r"In a sequence of mutually independent $\mathrm{Bern}(0.5)$ trials, let $T_k$ denote the trial index on which the $k$-th success occurs. "
            r"What is the joint probability that the $2$nd success occurs on trial $4$ and the $4$th success occurs on trial $7$ "
            r"(i.e., $T_2 = 4$ and $T_4 = 7$)?"
        ),
        answer_exact="3/64",
        compute_fn=_ans_2,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $T_2$ and $T_4$ be the trial indices of the $2$nd and $4$th successes in independent $\mathrm{Bern}(0.5)$ trials. "
            r"We seek $\mathbb{P}(T_2 = 4, T_4 = 7)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By independence of disjoint trial blocks, $\{T_{k_1} = t_1, T_{k_2} = t_2\}$ requires $k_1 - 1$ successes in trials $1,\dots,t_1 - 1$, "
            r"a success on trial $t_1$, $(k_2 - k_1) - 1$ successes in trials $t_1 + 1,\dots,t_2 - 1$, and a success on trial $t_2$:"
            "\n"
            r"$$\mathbb{P}(T_{k_1} = t_1, T_{k_2} = t_2) = \binom{t_1 - 1}{k_1 - 1}\binom{t_2 - t_1 - 1}{k_2 - k_1 - 1} p^{k_2} (1 - p)^{t_2 - k_2}.$$"
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Substituting $k_1 = 2, t_1 = 4, k_2 = 4, t_2 = 7$, and $p = \frac{1}{2}$:"
            "\n"
            r"$$\mathbb{P}(T_2 = 4, T_4 = 7) = \binom{3}{1}\binom{2}{1} \left(\frac{1}{2}\right)^4 \left(\frac{1}{2}\right)^3 = 3 \cdot 2 \cdot \frac{1}{128} = \frac{6}{128} = \frac{3}{64}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{3}{64}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v2)}."
        ),
    )

    # 3. trap: le (total trials vs failures before r-th success)
    def _ans_3() -> float:
        p = Fraction(3, 5)
        val = sum(_nb_pmf(4, p, k) for k in range(4))
        assert val == Fraction(55485, 78125)
        return float(val)

    v3 = _ans_3()
    pb.add(
        3,
        bucket="trap",
        trap_tag="nb_total_trials_vs_failures",
        mode_tags=["le"],
        params={"p": 0.6, "r": 4, "op": "le", "b": 3},
        question=(
            r"A quality inspector tests mutually independent electronic modules sequentially, where each module passes with probability $0.6$. "
            r"Let $Z \sim \mathrm{NB}(4, 0.6)$ denote the number of failed modules before the $4$th passing module (support $\{0, 1, 2, \dots\}$). "
            r"What is the probability that at most $7$ total modules are tested to obtain the $4$th passing module (equivalently, $Z \le 3$)?"
        ),
        answer_exact="11097/15625",
        compute_fn=_ans_3,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $Z \sim \mathrm{NB}(4, 0.6)$ count the failures before the $r = 4$th success (support $\{0, 1, 2, \dots\}$). "
            r"Testing at most $7$ modules in total means $T_4 = Z + 4 \le 7$, i.e., $Z \le 3$. We seek $\mathbb{P}(Z \le 3)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Using the Negative Binomial–Binomial equivalence, $\mathbb{P}(Z \le b) = \sum_{k=0}^{b} \binom{r+k-1}{r-1}(1-p)^k p^r = \sum_{j=r}^{r+b} \binom{r+b}{j} p^j (1-p)^{r+b-j}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"With $r = 4, b = 3$ ($n = r + b = 7$), and $p = \frac{3}{5}$:"
            "\n"
            r"$$\mathbb{P}(Z \le 3) = \sum_{j=4}^{7} \binom{7}{j} \left(\frac{3}{5}\right)^j \left(\frac{2}{5}\right)^{7-j} "
            r"= \frac{35 \cdot 81 \cdot 8 + 21 \cdot 243 \cdot 4 + 7 \cdot 729 \cdot 2 + 2187}{78125} = \frac{55485}{78125} = \frac{11097}{15625}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{11097}{15625}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v3)}."
        ),
    )

    # 4. trap: interval
    def _ans_4() -> float:
        p = Fraction(3, 10)
        val = sum(_nb_pmf(2, p, k) for k in range(2, 6))
        return float(val)

    v4 = _ans_4()
    pb.add(
        4,
        bucket="trap",
        trap_tag="nb_interval_off_by_one",
        mode_tags=["interval"],
        params={"p": 0.3, "r": 2, "op": "interval", "a": 2, "b": 5},
        question=(
            r"A technician attempts mutually independent calibration runs, each succeeding with probability $0.3$. "
            r"Let $Z \sim \mathrm{NB}(2, 0.3)$ be the number of failed runs before the $2$nd successful run (support $\{0, 1, 2, \dots\}$). "
            r"What is the probability that between $2$ and $5$ failed runs inclusive occur before the $2$nd success ($2 \le Z \le 5$)?"
        ),
        answer_exact="sum_{k=2}^{5} (k+1)(7/10)^k (3/10)^2",
        compute_fn=_ans_4,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $Z \sim \mathrm{NB}(2, 0.3)$ denote the number of failures before the $r = 2$nd success (support $\{0, 1, 2, \dots\}$). "
            r"We seek $\mathbb{P}(2 \le Z \le 5)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By the Negative Binomial PMF with $r = 2$, $p_Z(k) = \binom{k+1}{1} (1 - p)^k p^2 = (k + 1)(1 - p)^k p^2$, "
            r"so $\mathbb{P}(2 \le Z \le 5) = \sum_{k=2}^{5} (k + 1)(1 - p)^k p^2$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Substituting $p = 0.3$ and $1 - p = 0.7$:"
            "\n"
            r"$$\mathbb{P}(2 \le Z \le 5) = 0.09 \left(3(0.7)^2 + 4(0.7)^3 + 5(0.7)^4 + 6(0.7)^5\right) "
            r"= 0.09 (1.47 + 1.372 + 1.2005 + 1.00842) = 0.09 \times 5.05092 = 0.4545828.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{1136457}{2500000}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the expression gives {fmt_p(v4)}."
        ),
    )

    # 5. twin of 001: eq
    def _ans_5() -> float:
        p = Fraction(1, 2)
        val = _nb_pmf(4, p, 3)
        assert val == Fraction(5, 32)
        return float(val)

    v5 = _ans_5()
    pb.add(
        5,
        bucket="twin",
        twin_of="S04-G04-001",
        mode_tags=["eq"],
        params={"p": 0.5, "r": 4, "op": "eq", "a": 3},
        question=(
            r"A robotic arm performs mutually independent spot-weld attempts, each succeeding with probability $0.5$. "
            r"Let $Z \sim \mathrm{NB}(4, 0.5)$ denote the number of failed welds before the $4$th successful weld (support $\{0, 1, 2, \dots\}$). "
            r"What is the probability that $Z = 3$?"
        ),
        answer_exact="5/32",
        compute_fn=_ans_5,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $Z \sim \mathrm{NB}(4, 0.5)$ be the number of failures before the $r = 4$th success (support $\{0, 1, 2, \dots\}$). "
            r"We seek $\mathbb{P}(Z = 3)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By the Negative Binomial PMF, $\mathbb{P}(Z = k) = \binom{r + k - 1}{r - 1} (1 - p)^k p^r$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Substituting $r = 4$, $k = 3$, and $p = \frac{1}{2}$:"
            "\n"
            r"$$\mathbb{P}(Z = 3) = \binom{4 + 3 - 1}{4 - 1} \left(\frac{1}{2}\right)^3 \left(\frac{1}{2}\right)^4 = \binom{6}{3} \frac{1}{128} = \frac{20}{128} = \frac{5}{32}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{5}{32}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v5)}."
        ),
    )

    return pb.build_list()


if __name__ == "__main__":
    rows = build()
    print(f"Built {len(rows)} valid records for S04-G04.")
