"""S04-G03: Compound-Round Geometric Waiting Time (Multi-Actor & Hypergeometric Rounds)."""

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
    pb = ProblemBuilder("S04-G03")

    # 1. baseline: multi_actor, le
    def _ans_1() -> float:
        p_round = Fraction(6, 10) * Fraction(5, 10) * Fraction(8, 10)
        assert p_round == Fraction(6, 25)
        val = 1 - (1 - p_round) ** 4
        assert val == Fraction(260304, 390625)
        return float(val)

    v1 = _ans_1()
    pb.add(
        1,
        bucket="baseline",
        mode_tags=["multi_actor", "le"],
        params={
            "round_mode": "multi_actor",
            "m": 3,
            "p_vec": [0.6, 0.5, 0.8],
            "s": 3,
            "op": "le",
            "r0": 4,
        },
        question=(
            r"In each independent test round, three automated valves $A, B, C$ attempt to seal simultaneously and independently, "
            r"succeeding with probabilities $0.6, 0.5,$ and $0.8$ respectively. A round is successful only if all $3$ valves seal in that round. "
            r"Rounds are repeated until the first successful round, and let $T \ge 1$ be the total number of rounds performed "
            r"(so $T - 1 \sim \mathrm{G}(p_{\text{round}})$ counts failed rounds). What is the probability that $T \le 4$?"
        ),
        answer_exact="260304/390625",
        compute_fn=_ans_1,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $p_{\text{round}}$ be the probability that a single round succeeds (all $3$ valves seal). "
            r"Since rounds are independent, the number of failed rounds before the first success is $X = T - 1 \sim \mathrm{G}(p_{\text{round}})$ on $\{0, 1, 2, \dots\}$, "
            r"and $T = X + 1 \ge 1$. We seek $\mathbb{P}(T \le 4)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By independence of the $3$ valves, $p_{\text{round}} = p_1 p_2 p_3$. "
            r"For $T = X + 1$, $\mathbb{P}(T \le r_0) = 1 - (1 - p_{\text{round}})^{r_0}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"First, $p_{\text{round}} = 0.6 \times 0.5 \times 0.8 = 0.24 = \frac{6}{25}$. "
            r"Then:"
            "\n"
            r"$$\mathbb{P}(T \le 4) = 1 - \left(1 - \frac{6}{25}\right)^4 = 1 - \left(\frac{19}{25}\right)^4 = 1 - \frac{130321}{390625} = \frac{260304}{390625}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{260304}{390625}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v1)}."
        ),
    )

    # 2. edge_mode: hypergeom_hand, gt_mean
    def _ans_2() -> float:
        total = math.comb(40, 5)
        fail_ways = math.comb(34, 5) + math.comb(6, 1) * math.comb(34, 4)
        p_round = Fraction(total - fail_ways, total)
        assert p_round == Fraction(101496, 658008)
        k_floor = int(1 // p_round)  # floor(1 / p_round) = 6
        assert k_floor == 6
        val = (1 - p_round) ** k_floor
        return float(val)

    v2 = _ans_2()
    pb.add(
        2,
        bucket="edge_mode",
        mode_tags=["hypergeom_hand", "gt_mean"],
        params={
            "round_mode": "hypergeom_hand",
            "pop_n": 40,
            "target_d": 6,
            "n_h": 5,
            "k_min": 2,
            "k_max": 5,
            "op": "gt_mean",
        },
        question=(
            r"In each independent round, $5$ components are drawn uniformly without replacement from a batch of $40$ components "
            r"containing $6$ premium units (and all $5$ components are returned to the batch before the next round). "
            r"A round succeeds if the drawn hand contains at least $2$ premium units ($2 \le Y \le 5$). "
            r"Let $T \ge 1$ be the total number of rounds until the first successful round (so $T - 1 \sim \mathrm{G}(p_{\text{round}})$). "
            r"What is the probability that $T$ strictly exceeds its expected value $\mathbb{E}[T] = 1/p_{\text{round}}$?"
        ),
        answer_exact="(1 - 101496/658008)^6",
        compute_fn=_ans_2,
        working=(
            "**1. Setup & Random Variables**\n"
            r"In each round, the number of premium units drawn is $Y \sim \mathrm{Hyp}(40, 6, 5)$. "
            r"A round succeeds when $Y \ge 2$, with probability $p_{\text{round}} = \mathbb{P}(Y \ge 2)$. "
            r"The total number of rounds is $T = X + 1$ where $X \sim \mathrm{G}(p_{\text{round}})$ counts failed rounds before the first success, "
            r"so $\mathbb{E}[T] = 1/p_{\text{round}}$. We seek $\mathbb{P}(T > \mathbb{E}[T])$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By the Hypergeometric PMF, $p_{\text{round}} = 1 - \frac{\binom{34}{5} + \binom{6}{1}\binom{34}{4}}{\binom{40}{5}}$. "
            r"Since $T$ is integer-valued, $T > 1/p_{\text{round}}$ is equivalent to $T \ge \lfloor 1/p_{\text{round}} \rfloor + 1$, "
            r"which has probability $(1 - p_{\text{round}})^{\lfloor 1/p_{\text{round}} \rfloor}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Computing $p_{\text{round}}$:"
            "\n"
            r"$$p_{\text{round}} = 1 - \frac{278256 + 6 \cdot 46376}{658008} = 1 - \frac{556512}{658008} = \frac{101496}{658008} \approx 0.154247.$$"
            "\n"
            r"Thus $\mathbb{E}[T] = \frac{658008}{101496} \approx 6.4831$, so $\lfloor \mathbb{E}[T] \rfloor = 6$ and "
            r"$\mathbb{P}(T > \mathbb{E}[T]) = \mathbb{P}(T \ge 7) = (1 - p_{\text{round}})^6$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\left(1 - \frac{101496}{658008}\right)^6 = \left(\frac{556512}{658008}\right)^6$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the expression gives {fmt_p(v2)}."
        ),
    )

    # 3. trap: multi_actor, eq (threshold s=2 of 3 heterogeneous actors)
    def _ans_3() -> float:
        p1, p2, p3 = Fraction(3, 10), Fraction(4, 10), Fraction(5, 10)
        p_round = (
            p1 * p2 * (1 - p3)
            + p1 * (1 - p2) * p3
            + (1 - p1) * p2 * p3
            + p1 * p2 * p3
        )
        assert p_round == Fraction(7, 20)
        val = ((1 - p_round) ** 2) * p_round
        assert val == Fraction(1183, 8000)
        return float(val)

    v3 = _ans_3()
    pb.add(
        3,
        bucket="trap",
        trap_tag="round_at_least_vs_all",
        mode_tags=["multi_actor", "eq"],
        params={
            "round_mode": "multi_actor",
            "m": 3,
            "p_vec": [0.3, 0.4, 0.5],
            "s": 2,
            "op": "eq",
            "r0": 3,
        },
        question=(
            r"In each independent round, three sensors $A, B, C$ attempt to detect a signal independently with probabilities $0.3, 0.4,$ and $0.5$ respectively. "
            r"A round is deemed successful if at least $2$ of the $3$ sensors detect the signal. "
            r"Rounds are repeated until the first successful round, and $T \ge 1$ is the total number of rounds performed "
            r"(so $T - 1 \sim \mathrm{G}(p_{\text{round}})$ counts failed rounds). What is the probability that $T = 3$?"
        ),
        answer_exact="1183/8000",
        compute_fn=_ans_3,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $I_1, I_2, I_3$ be independent Bernoulli indicators with $p_1 = 0.3, p_2 = 0.4, p_3 = 0.5$. "
            r"A round succeeds if $I_1 + I_2 + I_3 \ge 2$, with probability $p_{\text{round}}$. "
            r"Then $X = T - 1 \sim \mathrm{G}(p_{\text{round}})$ and we seek $\mathbb{P}(T = 3) = \mathbb{P}(X = 2)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Sum the probabilities of all subsets of size $\ge 2$ to get $p_{\text{round}}$, then apply $\mathbb{P}(T = r_0) = (1 - p_{\text{round}})^{r_0 - 1} p_{\text{round}}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"For $p_{\text{round}}$:"
            "\n"
            r"$$p_{\text{round}} = (0.3)(0.4)(0.5) + (0.3)(0.6)(0.5) + (0.7)(0.4)(0.5) + (0.3)(0.4)(0.5) = 0.06 + 0.09 + 0.14 + 0.06 = 0.35 = \frac{7}{20}.$$"
            "\n"
            r"Therefore, $\mathbb{P}(T = 3) = \left(\frac{13}{20}\right)^2 \left(\frac{7}{20}\right) = \frac{169 \cdot 7}{8000} = \frac{1183}{8000}$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{1183}{8000}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v3)}."
        ),
    )

    # 4. trap: hypergeom_hand, ge (exact k_min=k_max=1)
    def _ans_4() -> float:
        p_round = Fraction(math.comb(5, 1) * math.comb(15, 3), math.comb(20, 4))
        assert p_round == Fraction(455, 969)
        val = (1 - p_round) ** 2
        assert val == Fraction(514 * 514, 969 * 969)
        return float(val)

    v4 = _ans_4()
    pb.add(
        4,
        bucket="trap",
        trap_tag="hypergeom_round_bounds",
        mode_tags=["hypergeom_hand", "ge"],
        params={
            "round_mode": "hypergeom_hand",
            "pop_n": 20,
            "target_d": 5,
            "n_h": 4,
            "k_min": 1,
            "k_max": 1,
            "op": "ge",
            "r0": 3,
        },
        question=(
            r"In each independent round, $4$ cards are drawn uniformly without replacement from a deck of $20$ cards containing $5$ red cards "
            r"(and returned before the next round). A round is successful if and only if the hand contains **exactly** $1$ red card ($1 \le Y \le 1$). "
            r"Let $T \ge 1$ be the total number of rounds until the first successful round (so $T - 1 \sim \mathrm{G}(p_{\text{round}})$). "
            r"What is the probability that $T \ge 3$?"
        ),
        answer_exact="264196/938961",
        compute_fn=_ans_4,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $Y \sim \mathrm{Hyp}(20, 5, 4)$ be the number of red cards in a round. "
            r"A round succeeds if $Y = 1$, with probability $p_{\text{round}} = \mathbb{P}(Y = 1)$. "
            r"Then $X = T - 1 \sim \mathrm{G}(p_{\text{round}})$ counts failed rounds before the first success, and we seek $\mathbb{P}(T \ge 3) = \mathbb{P}(X \ge 2)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By the Hypergeometric PMF, $p_{\text{round}} = \frac{\binom{5}{1}\binom{15}{3}}{\binom{20}{4}}$, "
            r"and by the Geometric tail formula, $\mathbb{P}(T \ge r_0) = (1 - p_{\text{round}})^{r_0 - 1}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Computing $p_{\text{round}}$:"
            "\n"
            r"$$p_{\text{round}} = \frac{5 \cdot 455}{4845} = \frac{2275}{4845} = \frac{455}{969}.$$"
            "\n"
            r"Then $1 - p_{\text{round}} = \frac{514}{969}$, so $\mathbb{P}(T \ge 3) = \left(\frac{514}{969}\right)^2 = \frac{264196}{938961}$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{264196}{938961}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v4)}."
        ),
    )

    # 5. twin of 001: multi_actor, le
    def _ans_5() -> float:
        p_round = Fraction(4, 10) * Fraction(5, 10)
        assert p_round == Fraction(1, 5)
        val = 1 - (1 - p_round) ** 5
        assert val == Fraction(2101, 3125)
        return float(val)

    v5 = _ans_5()
    pb.add(
        5,
        bucket="twin",
        twin_of="S04-G03-001",
        mode_tags=["multi_actor", "le"],
        params={
            "round_mode": "multi_actor",
            "m": 2,
            "p_vec": [0.4, 0.5],
            "s": 2,
            "op": "le",
            "r0": 5,
        },
        question=(
            r"Two independent radar stations $A$ and $B$ scan the sky in synchronized rounds, detecting a target in a given round with probabilities $0.4$ and $0.5$ respectively. "
            r"A scan round is successful only if both stations detect the target simultaneously ($s = 2$). "
            r"Scans are repeated independently until the first successful round, and let $T \ge 1$ be the total number of rounds required "
            r"(so $T - 1 \sim \mathrm{G}(p_{\text{round}})$ counts failed rounds). What is the probability that $T \le 5$?"
        ),
        answer_exact="2101/3125",
        compute_fn=_ans_5,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $p_{\text{round}}$ be the probability that both stations detect the target in a single round. "
            r"Then $X = T - 1 \sim \mathrm{G}(p_{\text{round}})$ counts failed rounds before the first success, and we seek $\mathbb{P}(T \le 5)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By independence, $p_{\text{round}} = p_1 p_2$, and $\mathbb{P}(T \le r_0) = 1 - (1 - p_{\text{round}})^{r_0}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Here $p_{\text{round}} = 0.4 \times 0.5 = 0.2 = \frac{1}{5}$, so:"
            "\n"
            r"$$\mathbb{P}(T \le 5) = 1 - \left(\frac{4}{5}\right)^5 = 1 - \frac{1024}{3125} = \frac{2101}{3125}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{2101}{3125}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v5)}."
        ),
    )

    return pb.build_list()


if __name__ == "__main__":
    rows = build()
    print(f"Built {len(rows)} valid records for S04-G03.")
