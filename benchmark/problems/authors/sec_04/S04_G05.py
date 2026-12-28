"""S04-G05: Hypergeometric Sampling Without Replacement & Capture-Recapture."""

from __future__ import annotations

from fractions import Fraction
import math
import sys
from pathlib import Path

ROOT = str(Path(__file__).resolve().parents[3])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from templates.author_lib import ProblemBuilder, fmt_p


def _hyp_pmf(pop_n: int, target_d: int, n: int, k: int) -> Fraction:
    return Fraction(math.comb(target_d, k) * math.comb(pop_n - target_d, n - k), math.comb(pop_n, n))


def build() -> list[dict]:
    pb = ProblemBuilder("S04-G05")

    # 1. baseline: eq
    def _ans_1() -> float:
        val = _hyp_pmf(30, 8, 6, 2)
        assert val == Fraction(204820, 593775)
        return float(val)

    v1 = _ans_1()
    pb.add(
        1,
        bucket="baseline",
        mode_tags=["eq"],
        params={"pop_n": 30, "target_d": 8, "n": 6, "op": "eq", "a": 2},
        question=(
            r"A shipment crate of $30$ smartphones contains $8$ units with minor cosmetic scratches and $22$ units without scratches. "
            r"A technician selects $6$ smartphones uniformly at random without replacement. "
            r"What is the probability that exactly $2$ of the selected smartphones have minor scratches?"
        ),
        answer_exact="40964/118755",
        compute_fn=_ans_1,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X \sim \mathrm{Hyp}(30, 8, 6)$ be the number of scratched smartphones in the sample of size $n = 6$ drawn without replacement "
            r"from a population of $N = 30$ containing $D = 8$ scratched units. We seek $\mathbb{P}(X = 2)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By the Hypergeometric PMF, $\mathbb{P}(X = k) = \frac{\binom{D}{k}\binom{N-D}{n-k}}{\binom{N}{n}}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Substituting $N = 30$, $D = 8$, $n = 6$, and $k = 2$:"
            "\n"
            r"$$\mathbb{P}(X = 2) = \frac{\binom{8}{2}\binom{22}{4}}{\binom{30}{6}} = \frac{28 \cdot 7315}{593775} = \frac{204820}{593775} = \frac{40964}{118755}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{40964}{118755}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v1)}."
        ),
    )

    # 2. edge_mode: interval
    def _ans_2() -> float:
        val = sum(_hyp_pmf(25, 10, 8, k) for k in range(2, 5))
        return float(val)

    v2 = _ans_2()
    pb.add(
        2,
        bucket="edge_mode",
        mode_tags=["interval"],
        params={"pop_n": 25, "target_d": 10, "n": 8, "op": "interval", "a": 2, "b": 4},
        question=(
            r"A committee of $8$ people is chosen uniformly at random without replacement from a department of $25$ employees, "
            r"of whom $10$ are engineers and $15$ are non-engineers. "
            r"What is the probability that the committee contains between $2$ and $4$ engineers inclusive?"
        ),
        answer_exact="sum_{k=2}^{4} C(10,k)C(15,8-k)/C(25,8)",
        compute_fn=_ans_2,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X \sim \mathrm{Hyp}(25, 10, 8)$ be the number of engineers on the committee. We seek $\mathbb{P}(2 \le X \le 4)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Summing the Hypergeometric PMF over $k \in \{2, 3, 4\}$ gives $\mathbb{P}(2 \le X \le 4) = \sum_{k=2}^{4} \frac{\binom{10}{k}\binom{15}{8-k}}{\binom{25}{8}}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"With $\binom{25}{8} = 1081575$:"
            "\n"
            r"$$\binom{10}{2}\binom{15}{6} = 45 \cdot 5005 = 225225, \quad \binom{10}{3}\binom{15}{5} = 120 \cdot 3003 = 360360, \quad \binom{10}{4}\binom{15}{4} = 210 \cdot 1365 = 286650.$$"
            "\n"
            r"Summing gives $\frac{225225 + 360360 + 286650}{1081575} = \frac{872235}{1081575}$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{872235}{1081575}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v2)}."
        ),
    )

    # 3. trap: ge (small population without replacement vs binomial)
    def _ans_3() -> float:
        val = _hyp_pmf(12, 5, 4, 3) + _hyp_pmf(12, 5, 4, 4)
        assert val == Fraction(5, 33)
        return float(val)

    v3 = _ans_3()
    pb.add(
        3,
        bucket="trap",
        trap_tag="hypergeom_vs_binom_small_pop",
        mode_tags=["ge"],
        params={"pop_n": 12, "target_d": 5, "n": 4, "op": "ge", "a": 3},
        question=(
            r"A small laboratory rack holds $12$ vials, of which $5$ contain active reagent and $7$ contain saline. "
            r"An analyst draws $4$ vials uniformly at random without replacement. "
            r"What is the probability that at least $3$ of the drawn vials contain active reagent?"
        ),
        answer_exact="5/33",
        compute_fn=_ans_3,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Because sampling is without replacement from a small finite population ($N = 12$), "
            r"the number of active vials drawn is $X \sim \mathrm{Hyp}(12, 5, 4)$ (not Binomial). We seek $\mathbb{P}(X \ge 3)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Since $\min(n, D) = \min(4, 5) = 4$, $\mathbb{P}(X \ge 3) = \frac{\binom{5}{3}\binom{7}{1} + \binom{5}{4}\binom{7}{0}}{\binom{12}{4}}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Computing the numerator and denominator:"
            "\n"
            r"$$\mathbb{P}(X \ge 3) = \frac{10 \cdot 7 + 5 \cdot 1}{495} = \frac{75}{495} = \frac{5}{33}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{5}{33}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v3)}."
        ),
    )

    # 4. trap: le (non-zero lower support bound A = max(0, n + D - N) = 2)
    def _ans_4() -> float:
        val = sum(_hyp_pmf(15, 11, 6, k) for k in range(2, 5))
        assert val == Fraction(7, 13)
        return float(val)

    v4 = _ans_4()
    pb.add(
        4,
        bucket="trap",
        trap_tag="hypergeom_lower_support_bound",
        mode_tags=["le"],
        params={"pop_n": 15, "target_d": 11, "n": 6, "op": "le", "b": 4},
        question=(
            r"A box of $15$ fuses contains $11$ working fuses and $4$ blown fuses. "
            r"An electrician selects $6$ fuses uniformly at random without replacement. "
            r"What is the probability that at most $4$ of the selected fuses are working ($X \le 4$)?"
        ),
        answer_exact="7/13",
        compute_fn=_ans_4,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X \sim \mathrm{Hyp}(15, 11, 6)$ be the number of working fuses in the sample. "
            r"Because there are only $4$ blown fuses, any sample of $6$ must contain at least $A = \max(0, 6 + 11 - 15) = 2$ working fuses. "
            r"We seek $\mathbb{P}(X \le 4) = \mathbb{P}(2 \le X \le 4)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Summing the Hypergeometric PMF over the valid support $\{2, 3, 4\}$ gives "
            r"$\mathbb{P}(X \le 4) = \sum_{k=2}^{4} \frac{\binom{11}{k}\binom{4}{6-k}}{\binom{15}{6}}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"With $\binom{15}{6} = 5005$:"
            "\n"
            r"$$\mathbb{P}(X \le 4) = \frac{\binom{11}{2}\binom{4}{4} + \binom{11}{3}\binom{4}{3} + \binom{11}{4}\binom{4}{2}}{5005} "
            r"= \frac{55 \cdot 1 + 165 \cdot 4 + 330 \cdot 6}{5005} = \frac{55 + 660 + 1980}{5005} = \frac{2695}{5005} = \frac{7}{13}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{7}{13}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v4)}."
        ),
    )

    # 5. twin of 001: eq
    def _ans_5() -> float:
        val = _hyp_pmf(40, 12, 5, 2)
        assert val == Fraction(231, 703)
        return float(val)

    v5 = _ans_5()
    pb.add(
        5,
        bucket="twin",
        twin_of="S04-G05-001",
        mode_tags=["eq"],
        params={"pop_n": 40, "target_d": 12, "n": 5, "op": "eq", "a": 2},
        question=(
            r"A wildlife sanctuary pond contains $40$ trout, of which $12$ have been tagged and released. "
            r"Biologists capture $5$ trout uniformly at random without replacement. "
            r"What is the probability that exactly $2$ of the captured trout are tagged?"
        ),
        answer_exact="231/703",
        compute_fn=_ans_5,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X \sim \mathrm{Hyp}(40, 12, 5)$ be the number of tagged trout in the sample of $n = 5$ drawn without replacement "
            r"from $N = 40$ trout ($D = 12$ tagged). We seek $\mathbb{P}(X = 2)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By the Hypergeometric PMF, $\mathbb{P}(X = 2) = \frac{\binom{12}{2}\binom{28}{3}}{\binom{40}{5}}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Computing the binomial coefficients:"
            "\n"
            r"$$\mathbb{P}(X = 2) = \frac{66 \cdot 3276}{658008} = \frac{216216}{658008} = \frac{231}{703}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{231}{703}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v5)}."
        ),
    )

    return pb.build_list()


if __name__ == "__main__":
    rows = build()
    print(f"Built {len(rows)} valid records for S04-G05.")
