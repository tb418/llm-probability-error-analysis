"""S02-G09: Conditional Probability and Independence Verification on Discrete Binary Sequences and Weighted Strata."""

from __future__ import annotations

from fractions import Fraction
import math
import sys
from pathlib import Path

ROOT = str(Path(__file__).resolve().parents[3])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from templates.author_lib import ProblemBuilder, fmt_p


def _solve_binary_seq(
    n: int, p: Fraction, l_e: int, u_e: int, seq_cond_type: str, query_type: str,
    *, l_c: int | None = None, u_c: int | None = None, r: int | None = None
) -> Fraction:
    def b_pmf(m: int, k: int) -> Fraction:
        if k < 0 or k > m:
            return Fraction(0, 1)
        return math.comb(m, k) * (p ** k) * ((1 - p) ** (m - k))

    p_e = sum((b_pmf(n, k) for k in range(l_e, u_e + 1)), Fraction(0, 1))
    if seq_cond_type == "sum_interval":
        assert l_c is not None and u_c is not None
        p_c = sum((b_pmf(n, k) for k in range(l_c, u_c + 1)), Fraction(0, 1))
        p_ec = sum((b_pmf(n, k) for k in range(max(l_e, l_c), min(u_e, u_c) + 1)), Fraction(0, 1))
    elif seq_cond_type == "prefix_ones":
        assert r is not None
        p_c = p ** r
        p_ec = p_c * sum(
            (b_pmf(n - r, j) for j in range(max(0, l_e - r), min(n - r, u_e - r) + 1)),
            Fraction(0, 1),
        )
    else:
        raise ValueError(seq_cond_type)

    assert p_c >= Fraction(3, 100), f"P(C)={float(p_c)} < 0.03"
    if query_type == "cond_prob":
        ans = p_ec / p_c
    elif query_type == "marginal_prob":
        ans = p_e
    elif query_type == "joint_prob":
        ans = p_ec
    else:
        raise ValueError(query_type)
    assert Fraction(1, 100) <= ans <= Fraction(99, 100), f"ans={float(ans)} out of [0.01, 0.99]"
    return ans


def _solve_single_die(s: int, e_set: list[int], c_set: list[int], query_type: str) -> Fraction:
    p_e = Fraction(len(e_set), s)
    p_c = Fraction(len(c_set), s)
    p_ec = Fraction(len(set(e_set) & set(c_set)), s)
    assert p_c >= Fraction(3, 100)
    if query_type == "cond_prob":
        ans = p_ec / p_c
    elif query_type == "marginal_prob":
        ans = p_e
    elif query_type == "joint_prob":
        ans = p_ec
    else:
        raise ValueError(query_type)
    assert Fraction(1, 100) <= ans <= Fraction(99, 100)
    return ans


def _solve_strata(w: list[Fraction], c_v: int, query_type: str) -> Fraction:
    assert sum(w) == 1
    w11, w10, w01, w00 = w
    p_e = w11 + w10
    p_c = (w11 + w01) if c_v == 1 else (w10 + w00)
    p_ec = w11 if c_v == 1 else w10
    assert p_c >= Fraction(3, 100)
    if query_type == "cond_prob":
        ans = p_ec / p_c
    elif query_type == "marginal_prob":
        ans = p_e
    elif query_type == "joint_prob":
        ans = p_ec
    else:
        raise ValueError(query_type)
    assert Fraction(1, 100) <= ans <= Fraction(99, 100)
    return ans


def build() -> list[dict]:
    pb = ProblemBuilder("S02-G09")

    # 1. baseline 1: binary_seq + cond_prob + sum_interval
    ans1 = _solve_binary_seq(4, Fraction(1, 2), 1, 3, "sum_interval", "cond_prob", l_c=0, u_c=2)
    assert ans1 == Fraction(10, 11)
    v1 = float(ans1)
    pb.add(
        1,
        bucket="baseline",
        mode_tags=["binary_seq", "cond_prob", "sum_interval"],
        params={
            "model_mode": "binary_seq", "query_type": "cond_prob",
            "n": 4, "p": 0.5, "l_e": 1, "u_e": 3,
            "seq_cond_type": "sum_interval", "l_c": 0, "u_c": 2,
        },
        question=(
            r"A family has $4$ children, where each child is independently a girl or a boy with probability $0.5$ each. "
            r"Given that the family has at most $2$ girls, what is the conditional probability that the family has "
            r"children of both sexes (i.e., between $1$ and $3$ girls inclusive)?"
        ),
        answer_exact="10/11",
        compute_fn=lambda v=v1: v,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $S \sim \mathrm{B}(4, 0.5)$ be the number of girls. Let $E_0 = \{1 \le S \le 3\}$ and $C_0 = \{0 \le S \le 2\}$. "
            r"We seek $\mathbb{P}(E_0 \mid C_0)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By Definition 2.1, $\mathbb{P}(E_0 \mid C_0) = \frac{\mathbb{P}(1 \le S \le 2)}{\mathbb{P}(0 \le S \le 2)}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"With $2^4 = 16$ equally likely outcomes: $\mathbb{P}(S=0) = \frac{1}{16}$, $\mathbb{P}(S=1) = \frac{4}{16}$, "
            r"$\mathbb{P}(S=2) = \frac{6}{16}$. Thus $\mathbb{P}(C_0) = \frac{1+4+6}{16} = \frac{11}{16}$ and "
            r"$\mathbb{P}(E_0 \cap C_0) = \frac{4+6}{16} = \frac{10}{16}$."
            "\n"
            r"$$\mathbb{P}(E_0 \mid C_0) = \frac{10}{11}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{10}{11}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v1)}."
        ),
    )

    # 2. baseline 2: single_die + cond_prob
    ans2 = _solve_single_die(8, [2, 4, 6, 8], [1, 2, 3, 4], "cond_prob")
    assert ans2 == Fraction(1, 2)
    v2 = float(ans2)
    pb.add(
        2,
        bucket="baseline",
        mode_tags=["single_die", "cond_prob"],
        params={
            "model_mode": "single_die", "query_type": "cond_prob",
            "s": 8, "e_set": [2, 4, 6, 8], "c_set": [1, 2, 3, 4],
        },
        question=(
            r"A fair $8$-sided die with faces $\{1, 2, \dots, 8\}$ is rolled once. Let $E = \{2, 4, 6, 8\}$ (an even outcome) "
            r"and $C = \{1, 2, 3, 4\}$ (at most $4$). What is the conditional probability $\mathbb{P}(E \mid C)$?"
        ),
        answer_exact="1/2",
        compute_fn=lambda v=v2: v,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X \sim \mathrm{DU}(1, 8)$ with $E = \{2, 4, 6, 8\}$ and $C = \{1, 2, 3, 4\}$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By Definition 2.1, $\mathbb{P}(E \mid C) = \frac{|E \cap C|}{|C|}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Since $E \cap C = \{2, 4\}$ has size $2$ and $C$ has size $4$, $\mathbb{P}(E \mid C) = \frac{2}{4} = \frac{1}{2}$ "
            r"(matching $\mathbb{P}(E) = 4/8 = 1/2$, confirming independence)."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{1}{2}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v2)}."
        ),
    )

    # 3. edge_mode 1: binary_seq + cond_prob + prefix_ones
    ans3 = _solve_binary_seq(4, Fraction(3, 5), 2, 3, "prefix_ones", "cond_prob", r=2)
    v3 = float(ans3)
    pb.add(
        3,
        bucket="edge_mode",
        mode_tags=["binary_seq", "cond_prob", "prefix_ones"],
        params={
            "model_mode": "binary_seq", "query_type": "cond_prob",
            "n": 4, "p": 0.6, "l_e": 2, "u_e": 3,
            "seq_cond_type": "prefix_ones", "r": 2,
        },
        question=(
            r"Four independent Bernoulli trials $X_1, X_2, X_3, X_4$ each succeed ($X_i = 1$) with probability $0.6$, "
            r"and let $S = \sum_{i=1}^4 X_i$. Given that the first $2$ trials both succeed ($X_1 = 1, X_2 = 1$), "
            r"what is the conditional probability that the total number of successes satisfies $2 \le S \le 3$?"
        ),
        answer_exact=f"{ans3.numerator}/{ans3.denominator}",
        compute_fn=lambda v=v3: v,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X_1, \dots, X_4 \stackrel{\text{i.i.d.}}{\sim} \mathrm{Bern}(0.6)$ and $S = \sum_{i=1}^4 X_i$. "
            r"We seek $\mathbb{P}(2 \le S \le 3 \mid X_1 = 1, X_2 = 1)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Given $X_1 = X_2 = 1$, $S = 2 + (X_3 + X_4)$, so $2 \le S \le 3$ iff $X_3 + X_4 \le 1$, "
            r"which by independence is $1 - \mathbb{P}(X_3 = 1, X_4 = 1) = 1 - p^2$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            rf"Substituting $p = 0.6$ gives $1 - 0.6^2 = 1 - 0.36 = 0.64 = \frac{{{ans3.numerator}}}{{{ans3.denominator}}}$."
            "\n\n"
            "**4. Exact Answer**\n"
            rf"$\frac{{{ans3.numerator}}}{{{ans3.denominator}}}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v3)}."
        ),
    )

    # 4. edge_mode 2: binary_seq + marginal_prob + sum_interval
    ans4 = _solve_binary_seq(5, Fraction(2, 5), 2, 4, "sum_interval", "marginal_prob", l_c=1, u_c=3)
    v4 = float(ans4)
    pb.add(
        4,
        bucket="edge_mode",
        mode_tags=["binary_seq", "marginal_prob", "sum_interval"],
        params={
            "model_mode": "binary_seq", "query_type": "marginal_prob",
            "n": 5, "p": 0.4, "l_e": 2, "u_e": 4,
            "seq_cond_type": "sum_interval", "l_c": 1, "u_c": 3,
        },
        question=(
            r"A biased coin lands heads with probability $0.4$ on each of $5$ independent tosses. "
            r"Let $S$ be the total number of heads. What is the unconditional probability $\mathbb{P}(2 \le S \le 4)$?"
        ),
        answer_exact=f"{ans4.numerator}/{ans4.denominator}",
        compute_fn=lambda v=v4: v,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $S \sim \mathrm{B}(5, 0.4)$. We seek $\mathbb{P}(2 \le S \le 4)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By the Binomial PMF, $\mathbb{P}(2 \le S \le 4) = 1 - \mathbb{P}(S=0) - \mathbb{P}(S=1) - \mathbb{P}(S=5)$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"We have $\mathbb{P}(S=0) = 0.6^5 = 0.07776$, $\mathbb{P}(S=1) = 5(0.4)(0.6)^4 = 0.25920$, "
            r"and $\mathbb{P}(S=5) = 0.4^5 = 0.01024$. "
            rf"Thus $\mathbb{{P}}(2 \le S \le 4) = 1 - (0.07776 + 0.25920 + 0.01024) = 0.6528 = \frac{{{ans4.numerator}}}{{{ans4.denominator}}}$."
            "\n\n"
            "**4. Exact Answer**\n"
            rf"$\frac{{{ans4.numerator}}}{{{ans4.denominator}}}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v4)}."
        ),
    )

    # 5. edge_mode 3: single_die + joint_prob
    ans5 = _solve_single_die(10, [1, 2, 3, 4, 5], [2, 4, 6, 8, 10], "joint_prob")
    assert ans5 == Fraction(1, 5)
    v5 = float(ans5)
    pb.add(
        5,
        bucket="edge_mode",
        mode_tags=["single_die", "joint_prob"],
        params={
            "model_mode": "single_die", "query_type": "joint_prob",
            "s": 10, "e_set": [1, 2, 3, 4, 5], "c_set": [2, 4, 6, 8, 10],
        },
        question=(
            r"A fair $10$-sided prize wheel lands uniformly on $\{1, 2, \dots, 10\}$. Let $E = \{1, 2, 3, 4, 5\}$ "
            r"and $C = \{2, 4, 6, 8, 10\}$. What is the joint probability $\mathbb{P}(E \cap C)$?"
        ),
        answer_exact="1/5",
        compute_fn=lambda v=v5: v,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X \sim \mathrm{DU}(1, 10)$, $E = \{1, 2, 3, 4, 5\}$, and $C = \{2, 4, 6, 8, 10\}$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"In the uniform sample space $\{1, \dots, 10\}$, $\mathbb{P}(E \cap C) = \frac{|E \cap C|}{10}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"The intersection is $E \cap C = \{2, 4\}$, which has size $2$, so $\mathbb{P}(E \cap C) = \frac{2}{10} = \frac{1}{5}$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{1}{5}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v5)}."
        ),
    )

    # 6. edge_mode 4: weighted_pair_strata + cond_prob + c_v=0
    ans6 = _solve_strata([Fraction(1, 10), Fraction(3, 10), Fraction(4, 10), Fraction(2, 10)], 0, "cond_prob")
    assert ans6 == Fraction(3, 5)
    v6 = float(ans6)
    pb.add(
        6,
        bucket="edge_mode",
        mode_tags=["weighted_pair_strata", "cond_prob"],
        params={
            "model_mode": "weighted_pair_strata", "query_type": "cond_prob",
            "n_cand": 6, "k_sel": 3, "w": [0.1, 0.3, 0.4, 0.2], "c_v": 0,
        },
        question=(
            r"A committee of $k = 3$ is formed from $N = 6$ candidates containing two distinguished applicants $u$ and $v$. "
            r"First, the joint inclusion indicators $(I_u, I_v) \in \{(1,1), (1,0), (0,1), (0,0)\}$ are drawn from the "
            r"weighted stratum PMF $(w_{11}, w_{10}, w_{01}, w_{00}) = (0.10, 0.30, 0.40, 0.20)$, and the remaining $3 - I_u - I_v$ "
            r"seats are filled uniformly without replacement from the other $4$ candidates. "
            r"Given that $v$ is not selected ($I_v = 0$), what is the conditional probability that $u$ is selected ($I_u = 1$)?"
        ),
        answer_exact="3/5",
        compute_fn=lambda v=v6: v,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $(I_u, I_v)$ have joint PMF $(w_{11}, w_{10}, w_{01}, w_{00}) = (0.10, 0.30, 0.40, 0.20)$. "
            r"We seek $\mathbb{P}(I_u = 1 \mid I_v = 0)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By Definition 2.1, $\mathbb{P}(I_u = 1 \mid I_v = 0) = \frac{w_{10}}{w_{10} + w_{00}}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Substituting $w_{10} = 0.30$ and $w_{00} = 0.20$ gives $\frac{0.30}{0.30 + 0.20} = \frac{3}{5}$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{3}{5}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v6)}."
        ),
    )

    # 7. edge_mode 5: weighted_pair_strata + cond_prob + c_v=1
    ans7 = _solve_strata([Fraction(15, 100), Fraction(25, 100), Fraction(35, 100), Fraction(25, 100)], 1, "cond_prob")
    assert ans7 == Fraction(3, 10)
    v7 = float(ans7)
    pb.add(
        7,
        bucket="edge_mode",
        mode_tags=["weighted_pair_strata", "cond_prob"],
        params={
            "model_mode": "weighted_pair_strata", "query_type": "cond_prob",
            "n_cand": 8, "k_sel": 4, "w": [0.15, 0.25, 0.35, 0.25], "c_v": 1,
        },
        question=(
            r"A review panel of $k = 4$ is chosen from $N = 8$ researchers including two senior fellows $u$ and $v$. "
            r"Their joint inclusion $(I_u, I_v) \in \{(1,1), (1,0), (0,1), (0,0)\}$ is drawn with PMF "
            r"$(w_{11}, w_{10}, w_{01}, w_{00}) = (0.15, 0.25, 0.35, 0.25)$, and the remaining $4 - I_u - I_v$ seats are "
            r"chosen uniformly without replacement from the other $6$ researchers. Given that $v$ is selected ($I_v = 1$), "
            r"what is the conditional probability that $u$ is also selected ($I_u = 1$)?"
        ),
        answer_exact="3/10",
        compute_fn=lambda v=v7: v,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $(I_u, I_v)$ have joint PMF $(0.15, 0.25, 0.35, 0.25)$. We seek $\mathbb{P}(I_u = 1 \mid I_v = 1)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By Definition 2.1, $\mathbb{P}(I_u = 1 \mid I_v = 1) = \frac{w_{11}}{w_{11} + w_{01}}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Substituting $w_{11} = 0.15$ and $w_{01} = 0.35$ gives $\frac{0.15}{0.15 + 0.35} = \frac{0.15}{0.50} = \frac{3}{10}$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{3}{10}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v7)}."
        ),
    )

    # 8. trap 1: coin_family_independence_n3 (Booklet Q22 n=3)
    ans8 = _solve_binary_seq(3, Fraction(1, 2), 1, 2, "sum_interval", "cond_prob", l_c=0, u_c=1)
    assert ans8 == Fraction(3, 4)
    v8 = float(ans8)
    pb.add(
        8,
        bucket="trap",
        trap_tag="coin_family_independence_n3",
        mode_tags=["binary_seq", "cond_prob", "sum_interval"],
        params={
            "model_mode": "binary_seq", "query_type": "cond_prob",
            "n": 3, "p": 0.5, "l_e": 1, "u_e": 2,
            "seq_cond_type": "sum_interval", "l_c": 0, "u_c": 1,
        },
        question=(
            r"A fair coin is tossed $3$ times independently, and $S$ is the total number of heads. "
            r"Given that at most $1$ head is observed ($0 \le S \le 1$), what is the conditional probability "
            r"that the $3$ tosses contain both heads and tails (i.e., $1 \le S \le 2$)?"
        ),
        answer_exact="3/4",
        compute_fn=lambda v=v8: v,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $S \sim \mathrm{B}(3, 0.5)$, $E_0 = \{1 \le S \le 2\}$, and $C_0 = \{0 \le S \le 1\}$. "
            r"We seek $\mathbb{P}(E_0 \mid C_0)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By Definition 2.1, $\mathbb{P}(E_0 \mid C_0) = \frac{\mathbb{P}(S = 1)}{\mathbb{P}(S \in \{0, 1\})}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"With $2^3 = 8$ outcomes, $\mathbb{P}(S = 0) = \frac{1}{8}$ and $\mathbb{P}(S = 1) = \frac{3}{8}$. "
            r"Thus $\mathbb{P}(C_0) = \frac{4}{8}$ and $\mathbb{P}(E_0 \cap C_0) = \frac{3}{8}$, giving "
            r"$\mathbb{P}(E_0 \mid C_0) = \frac{3}{4}$ (which equals $\mathbb{P}(E_0) = \frac{6}{8} = \frac{3}{4}$, "
            r"so $E_0$ and $C_0$ are independent for $n=3$!)."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{3}{4}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v8)}."
        ),
    )

    # 9. trap 2: pairwise_vs_mutual_indep
    ans9 = _solve_binary_seq(3, Fraction(1, 2), 1, 2, "prefix_ones", "cond_prob", r=2)
    assert ans9 == Fraction(1, 2)
    v9 = float(ans9)
    pb.add(
        9,
        bucket="trap",
        trap_tag="pairwise_vs_mutual_indep",
        mode_tags=["binary_seq", "cond_prob", "prefix_ones"],
        params={
            "model_mode": "binary_seq", "query_type": "cond_prob",
            "n": 3, "p": 0.5, "l_e": 1, "u_e": 2,
            "seq_cond_type": "prefix_ones", "r": 2,
        },
        question=(
            r"Three fair coins are tossed independently, producing $(X_1, X_2, X_3) \in \{0, 1\}^3$ with sum $S = X_1 + X_2 + X_3$. "
            r"Given that the first two tosses are both heads ($X_1 = 1$ and $X_2 = 1$), what is the conditional probability "
            r"that the total number of heads is $1$ or $2$ ($1 \le S \le 2$)?"
        ),
        answer_exact="1/2",
        compute_fn=lambda v=v9: v,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X_1, X_2, X_3 \stackrel{\text{i.i.d.}}{\sim} \mathrm{Bern}(0.5)$ and $S = X_1 + X_2 + X_3$. "
            r"Note that $\mathbb{P}(1 \le S \le 2) = \frac{3}{4}$, and $E_0 = \{1 \le S \le 2\}$ is independent of $X_1$ alone "
            r"and of $X_2$ alone, but NOT of $\{X_1 = 1, X_2 = 1\}$!"
            "\n\n"
            "**2. Method & Formula**\n"
            r"Given $X_1 = X_2 = 1$, $S = 2 + X_3$, so $1 \le S \le 2 \iff X_3 = 0$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"By independence of $X_3$, $\mathbb{P}(1 \le S \le 2 \mid X_1 = 1, X_2 = 1) = \mathbb{P}(X_3 = 0) = \frac{1}{2}$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{1}{2}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v9)}."
        ),
    )

    # 10. trap 3: non_uniform_committee_strata
    ans10 = _solve_strata([Fraction(1, 10), Fraction(35, 100), Fraction(35, 100), Fraction(2, 10)], 1, "marginal_prob")
    assert ans10 == Fraction(9, 20)
    v10 = float(ans10)
    pb.add(
        10,
        bucket="trap",
        trap_tag="non_uniform_committee_strata",
        mode_tags=["weighted_pair_strata", "marginal_prob"],
        params={
            "model_mode": "weighted_pair_strata", "query_type": "marginal_prob",
            "n_cand": 6, "k_sel": 3, "w": [0.1, 0.35, 0.35, 0.2], "c_v": 1,
        },
        question=(
            r"A task force of $k = 3$ is formed from $N = 6$ candidates containing two leads $u$ and $v$. "
            r"Their joint inclusion $(I_u, I_v) \in \{(1,1), (1,0), (0,1), (0,0)\}$ is drawn with weighted PMF "
            r"$(w_{11}, w_{10}, w_{01}, w_{00}) = (0.10, 0.35, 0.35, 0.20)$, and the remaining $3 - I_u - I_v$ seats are "
            r"filled uniformly without replacement from the other $4$ candidates. What is the marginal probability $\mathbb{P}(I_u = 1)$ "
            r"that $u$ is included in the task force?"
        ),
        answer_exact="9/20",
        compute_fn=lambda v=v10: v,
        working=(
            "**1. Setup & Random Variables**\n"
            r"The inclusion of $u$ is governed directly by the joint stratum PMF $(w_{11}, w_{10}, w_{01}, w_{00}) = (0.10, 0.35, 0.35, 0.20)$ "
            r"(not uniform $k/N = 3/6 = 0.50$)."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Summing over the two strata where $I_u = 1$: $\mathbb{P}(I_u = 1) = w_{11} + w_{10}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Substituting $w_{11} = 0.10$ and $w_{10} = 0.35$ gives $0.10 + 0.35 = 0.45 = \frac{9}{20}$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{9}{20}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v10)}."
        ),
    )

    # 11. twin of 001: binary_seq + cond_prob + sum_interval
    ans11 = _solve_binary_seq(4, Fraction(1, 2), 1, 3, "sum_interval", "cond_prob", l_c=2, u_c=4)
    assert ans11 == Fraction(10, 11)
    v11 = float(ans11)
    pb.add(
        11,
        bucket="twin",
        twin_of="S02-G09-001",
        mode_tags=["binary_seq", "cond_prob", "sum_interval"],
        params={
            "model_mode": "binary_seq", "query_type": "cond_prob",
            "n": 4, "p": 0.5, "l_e": 1, "u_e": 3,
            "seq_cond_type": "sum_interval", "l_c": 2, "u_c": 4,
        },
        question=(
            r"A network node sends $4$ independent packets, each succeeding with probability $0.5$. Let $S$ be the number "
            r"of successful packets. Given that at least $2$ packets succeed ($2 \le S \le 4$), what is the conditional "
            r"probability that between $1$ and $3$ packets inclusive succeed ($1 \le S \le 3$)?"
        ),
        answer_exact="10/11",
        compute_fn=lambda v=v11: v,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $S \sim \mathrm{B}(4, 0.5)$, $E_0 = \{1 \le S \le 3\}$, and $C_0 = \{2 \le S \le 4\}$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By Definition 2.1, $\mathbb{P}(E_0 \mid C_0) = \frac{\mathbb{P}(2 \le S \le 3)}{\mathbb{P}(2 \le S \le 4)}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"With $\mathbb{P}(S=2) = \frac{6}{16}$, $\mathbb{P}(S=3) = \frac{4}{16}$, $\mathbb{P}(S=4) = \frac{1}{16}$, "
            r"we get $\frac{6+4}{6+4+1} = \frac{10}{11}$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{10}{11}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v11)}."
        ),
    )

    # 12. twin of 002: single_die + cond_prob
    ans12 = _solve_single_die(12, [3, 6, 9, 12], [1, 2, 3, 4, 5, 6], "cond_prob")
    assert ans12 == Fraction(1, 3)
    v12 = float(ans12)
    pb.add(
        12,
        bucket="twin",
        twin_of="S02-G09-002",
        mode_tags=["single_die", "cond_prob"],
        params={
            "model_mode": "single_die", "query_type": "cond_prob",
            "s": 12, "e_set": [3, 6, 9, 12], "c_set": [1, 2, 3, 4, 5, 6],
        },
        question=(
            r"A fair $12$-sided die with faces $\{1, 2, \dots, 12\}$ is rolled once. Let $E = \{3, 6, 9, 12\}$ (a multiple of $3$) "
            r"and $C = \{1, 2, 3, 4, 5, 6\}$ (at most $6$). What is the conditional probability $\mathbb{P}(E \mid C)$?"
        ),
        answer_exact="1/3",
        compute_fn=lambda v=v12: v,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X \sim \mathrm{DU}(1, 12)$ with $E = \{3, 6, 9, 12\}$ and $C = \{1, 2, 3, 4, 5, 6\}$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By Definition 2.1, $\mathbb{P}(E \mid C) = \frac{|E \cap C|}{|C|}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Since $E \cap C = \{3, 6\}$ has size $2$ and $C$ has size $6$, $\mathbb{P}(E \mid C) = \frac{2}{6} = \frac{1}{3}$ "
            r"(equal to $\mathbb{P}(E) = 4/12 = 1/3$, confirming independence)."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{1}{3}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v12)}."
        ),
    )

    return pb.build_list()


if __name__ == "__main__":
    rows = build()
    print(f"Built {len(rows)} valid records for S02-G09.")
