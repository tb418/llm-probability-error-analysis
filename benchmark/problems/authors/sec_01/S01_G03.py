"""Author module for S01-G03: Finite Partition Probability Assignment (Multiplicative Weights & Additive Shifts)."""

from __future__ import annotations

from fractions import Fraction
import sys
from pathlib import Path

ROOT = str(Path(__file__).resolve().parents[3])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from templates.author_lib import ProblemBuilder, fmt_p


def build() -> list[dict]:
    pb = ProblemBuilder("S01-G03")

    # 1. baseline: multiplicative_weights, unconditional (K=4, w=[1,2,3,4], E=[3,4])
    def _ans_1() -> float:
        w = [Fraction(1), Fraction(2), Fraction(3), Fraction(4)]
        val = (w[2] + w[3]) / sum(w)
        assert val == Fraction(7, 10)
        return float(val)

    v1 = _ans_1()
    pb.add(
        1,
        bucket="baseline",
        mode_tags=["multiplicative_weights"],
        params={
            "k_outcomes": 4,
            "model_type": "multiplicative_weights",
            "w": [1.0, 2.0, 3.0, 4.0],
            "delta": None,
            "e_set": [3, 4],
            "c_set": None,
        },
        question=(
            r"A weighted four-sided die has faces labeled $1, 2, 3, 4$. The probability of rolling face $i$ is "
            r"proportional to $i$ (so face $2$ is twice as likely as face $1$, face $3$ is three times as likely, and "
            r"face $4$ is four times as likely). On a single roll, what is the probability of rolling at least $3$?"
        ),
        answer_exact="7/10",
        compute_fn=_ans_1,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $\Omega = \{1, 2, 3, 4\}$ ($K = 4$) with outcome probabilities $p_i \propto w_i = i$ for $i \in \{1, 2, 3, 4\}$. "
            r"Let $E = \{3, 4\}$. We seek $\mathbb{P}(E)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By Kolmogorov Axiom 2 (unitarity $\sum_{i=1}^K p_i = 1$) and finite additivity, $p_i = \frac{w_i}{W}$ where $W = \sum_{j=1}^K w_j$, so:"
            "\n"
            r"$$\mathbb{P}(E) = \frac{\sum_{i \in E} w_i}{\sum_{j=1}^K w_j}.$$"
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Here $W = 1 + 2 + 3 + 4 = 10$, and $\sum_{i \in E} w_i = 3 + 4 = 7$:"
            "\n"
            r"$$\mathbb{P}(E) = \frac{3 + 4}{1 + 2 + 3 + 4} = \frac{7}{10}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{7}{10}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v1)}."
        ),
    )

    # 2. edge_mode: additive_shifts with conditioning C
    def _ans_2() -> float:
        delta = [Fraction(0), Fraction(1, 20), Fraction(2, 20), Fraction(3, 20), Fraction(4, 20)]
        p_min = (1 - sum(delta)) / 5
        p = [p_min + d for d in delta]
        assert p == [Fraction(10, 100), Fraction(15, 100), Fraction(20, 100), Fraction(25, 100), Fraction(30, 100)]
        val = (p[3] + p[4]) / (p[1] + p[2] + p[3] + p[4])
        assert val == Fraction(11, 18)
        return float(val)

    v2 = _ans_2()
    pb.add(
        2,
        bucket="edge_mode",
        mode_tags=["additive_shifts"],
        params={
            "k_outcomes": 5,
            "model_type": "additive_shifts",
            "w": None,
            "delta": [0.0, 0.05, 0.10, 0.15, 0.20],
            "e_set": [4, 5],
            "c_set": [2, 3, 4, 5],
        },
        question=(
            r"A five-tier service outage classifier assigns one of the mutually exclusive severity levels $\{1, 2, 3, 4, 5\}$. "
            r"Relative to level $1$, the probabilities of levels $2, 3, 4, 5$ are higher by additive amounts "
            r"$0.05, 0.10, 0.15, 0.20$ respectively (i.e., $p_2 = p_1 + 0.05$, $p_3 = p_1 + 0.10$, $p_4 = p_1 + 0.15$, $p_5 = p_1 + 0.20$). "
            r"Given that an outage is at least level $2$, what is the conditional probability that it is level $4$ or $5$?"
        ),
        answer_exact="11/18",
        compute_fn=_ans_2,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $\Omega = \{1, 2, 3, 4, 5\}$ ($K = 5$) with $p_i = p_{\min} + \delta_i$ where $\boldsymbol{\delta} = (0, 0.05, 0.10, 0.15, 0.20)$. "
            r"Let $E = \{4, 5\}$ and $C = \{2, 3, 4, 5\}$. We seek $\mathbb{P}(E \mid C)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By Axiom 2, $\sum_{i=1}^K (p_{\min} + \delta_i) = 1 \implies p_{\min} = \frac{1 - \Delta_{\text{tot}}}{K}$ where $\Delta_{\text{tot}} = \sum_{i=1}^K \delta_i$. "
            r"Then $\mathbb{P}(E \mid C) = \frac{\mathbb{P}(E \cap C)}{\mathbb{P}(C)} = \frac{\sum_{i \in E \cap C} p_i}{\sum_{j \in C} p_j}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Here $\Delta_{\text{tot}} = 0 + 0.05 + 0.10 + 0.15 + 0.20 = 0.50$, so $p_{\min} = \frac{1 - 0.50}{5} = 0.10$. "
            r"Thus $(p_1, p_2, p_3, p_4, p_5) = (0.10, 0.15, 0.20, 0.25, 0.30)$. "
            r"Since $E \subseteq C$, $\mathbb{P}(E \cap C) = p_4 + p_5 = 0.55$ and $\mathbb{P}(C) = 1 - p_1 = 0.90$, giving:"
            "\n"
            r"$$\mathbb{P}(E \mid C) = \frac{0.55}{0.90} = \frac{11}{18}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{11}{18}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v2)}."
        ),
    )

    # 3. trap: additive_vs_multiplicative_relative_pct (K=4, delta=[0.12, 0, 0, 0], E=[1])
    def _ans_3() -> float:
        delta = [Fraction(12, 100), Fraction(0), Fraction(0), Fraction(0)]
        p_min = (1 - sum(delta)) / 4
        val = p_min + delta[0]
        assert val == Fraction(17, 50)
        return float(val)

    v3 = _ans_3()
    pb.add(
        3,
        bucket="trap",
        trap_tag="additive_vs_multiplicative_relative_pct",
        mode_tags=["additive_shifts"],
        params={
            "k_outcomes": 4,
            "model_type": "additive_shifts",
            "w": None,
            "delta": [0.12, 0.0, 0.0, 0.0],
            "e_set": [1],
            "c_set": None,
        },
        question=(
            r"Four finalists compete for a single fellowship, and exactly one will win. Finalists $2, 3,$ and $4$ have "
            r"equal probabilities of winning, while Finalist $1$'s probability of winning is $0.12$ ($12$ percentage points) "
            r"higher than each of the other three finalists (i.e., $p_1 = p_2 + 0.12$). What is the probability that Finalist $1$ wins?"
        ),
        answer_exact="17/50",
        compute_fn=_ans_3,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $\Omega = \{1, 2, 3, 4\}$ ($K = 4$) with $p_2 = p_3 = p_4 = p_{\min}$ and $p_1 = p_{\min} + 0.12$, "
            r"so $\boldsymbol{\delta} = (0.12, 0, 0, 0)$. We seek $\mathbb{P}(E)$ for $E = \{1\}$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"This is an additive shift (not a multiplicative factor $1.12$). By unitarity:"
            "\n"
            r"$$p_{\min} = \frac{1 - \Delta_{\text{tot}}}{K}, \qquad \mathbb{P}(E) = p_{\min} + \delta_1.$$"
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Here $\Delta_{\text{tot}} = 0.12$, so $p_{\min} = \frac{1 - 0.12}{4} = \frac{0.88}{4} = 0.22$. Therefore:"
            "\n"
            r"$$p_1 = 0.22 + 0.12 = 0.34 = \frac{17}{50}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{17}{50}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v3)}."
        ),
    )

    # 4. trap: conditional_renormalization_weights (K=5, w=[2,3,5,4,6], E=[1,3], C=[1,2,3])
    def _ans_4() -> float:
        w = [Fraction(2), Fraction(3), Fraction(5), Fraction(4), Fraction(6)]
        val = (w[0] + w[2]) / (w[0] + w[1] + w[2])
        assert val == Fraction(7, 10)
        return float(val)

    v4 = _ans_4()
    pb.add(
        4,
        bucket="trap",
        trap_tag="conditional_renormalization_weights",
        mode_tags=["multiplicative_weights"],
        params={
            "k_outcomes": 5,
            "model_type": "multiplicative_weights",
            "w": [2.0, 3.0, 5.0, 4.0, 6.0],
            "delta": None,
            "e_set": [1, 3],
            "c_set": [1, 2, 3],
        },
        question=(
            r"An experiment has $5$ mutually exclusive outcomes $\{1, 2, 3, 4, 5\}$ with probabilities proportional to "
            r"the weights $(2, 3, 5, 4, 6)$, respectively. Given that the outcome belongs to $\{1, 2, 3\}$, what is the "
            r"conditional probability that the outcome is in $\{1, 3\}$?"
        ),
        answer_exact="7/10",
        compute_fn=_ans_4,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $\Omega = \{1, 2, 3, 4, 5\}$ ($K = 5$) with weights $\mathbf{w} = (2, 3, 5, 4, 6)$. "
            r"Let $E = \{1, 3\}$ and $C = \{1, 2, 3\}$. We seek $\mathbb{P}(E \mid C)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By the definition of conditional probability, the normalizing constant $W = \sum_{j=1}^K w_j$ cancels, leaving the sum over $C$:"
            "\n"
            r"$$\mathbb{P}(E \mid C) = \frac{\mathbb{P}(E \cap C)}{\mathbb{P}(C)} = \frac{\sum_{i \in E \cap C} w_i}{\sum_{j \in C} w_j}.$$"
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Since $E \cap C = \{1, 3\}$, we have $\sum_{i \in E \cap C} w_i = 2 + 5 = 7$ and $\sum_{j \in C} w_j = 2 + 3 + 5 = 10$:"
            "\n"
            r"$$\mathbb{P}(E \mid C) = \frac{2 + 5}{2 + 3 + 5} = \frac{7}{10}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{7}{10}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v4)}."
        ),
    )

    # 5. twin of 003: additive_shifts (K=3, delta=[0.15, 0, 0], E=[1])
    def _ans_5() -> float:
        delta = [Fraction(15, 100), Fraction(0), Fraction(0)]
        p_min = (1 - sum(delta)) / 3
        val = p_min + delta[0]
        assert val == Fraction(13, 30)
        return float(val)

    v5 = _ans_5()
    pb.add(
        5,
        bucket="twin",
        twin_of="S01-G03-003",
        mode_tags=["additive_shifts"],
        params={
            "k_outcomes": 3,
            "model_type": "additive_shifts",
            "w": None,
            "delta": [0.15, 0.0, 0.0],
            "e_set": [1],
            "c_set": None,
        },
        question=(
            r"An autonomous drone chooses one of $3$ mutually exclusive landing pads $\{1, 2, 3\}$. Pads $2$ and $3$ are "
            r"equally likely to be chosen, while Pad $1$ has a selection probability that is $0.15$ ($15$ percentage points) "
            r"higher than each of Pads $2$ and $3$ (i.e., $p_1 = p_2 + 0.15$). What is the probability that Pad $1$ is chosen?"
        ),
        answer_exact="13/30",
        compute_fn=_ans_5,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $\Omega = \{1, 2, 3\}$ ($K = 3$) with $p_2 = p_3 = p_{\min}$ and $p_1 = p_{\min} + 0.15$, "
            r"so $\boldsymbol{\delta} = (0.15, 0, 0)$. We seek $\mathbb{P}(E)$ for $E = \{1\}$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By Axiom 2 (unitarity) and finite additivity:"
            "\n"
            r"$$p_{\min} = \frac{1 - \Delta_{\text{tot}}}{K}, \qquad \mathbb{P}(E) = p_{\min} + \delta_1.$$"
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Here $\Delta_{\text{tot}} = 0.15 = \frac{3}{20}$, so $p_{\min} = \frac{1 - 3/20}{3} = \frac{17}{60}$. Therefore:"
            "\n"
            r"$$p_1 = \frac{17}{60} + \frac{9}{60} = \frac{26}{60} = \frac{13}{30}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{13}{30}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v5)}."
        ),
    )

    return pb.build_list()


if __name__ == "__main__":
    rows = build()
    print(f"Built {len(rows)} valid records for S01-G03.")
