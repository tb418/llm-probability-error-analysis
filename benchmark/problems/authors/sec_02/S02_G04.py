"""S02-G04: Multi-Urn and Multi-Card Sampling With Bayesian Posterior and Predictive Inference."""

from __future__ import annotations

from fractions import Fraction
import math
import sys
from pathlib import Path

ROOT = str(Path(__file__).resolve().parents[3])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from templates.author_lib import ProblemBuilder, fmt_p


def _solve_g04(
    p: list[Fraction],
    r_counts: list[int],
    b_counts: list[int],
    with_replacement: bool,
    n: int,
    r_c: int,
    query_mode: str,
    s_set: list[int] | None = None,
) -> Fraction:
    assert sum(p) == 1
    k_urns = len(p)
    liks: list[Fraction] = []
    thetas: list[Fraction] = []
    for Rk, Bk in zip(r_counts, b_counts):
        Nk = Rk + Bk
        if with_replacement:
            pk_r = Fraction(Rk, Nk)
            lk = math.comb(n, r_c) * (pk_r ** r_c) * ((1 - pk_r) ** (n - r_c))
            th = pk_r
        else:
            if r_c > Rk or (n - r_c) > Bk or n > Nk:
                lk = Fraction(0, 1)
                th = Fraction(0, 1)
            else:
                lk = Fraction(math.comb(Rk, r_c) * math.comb(Bk, n - r_c), math.comb(Nk, n))
                th = Fraction(Rk - r_c, Nk - n) if Nk > n else Fraction(0, 1)
        liks.append(lk)
        thetas.append(th)

    weights = [pk * lk for pk, lk in zip(p, liks)]
    p_c = sum(weights, Fraction(0, 1))
    assert p_c >= Fraction(3, 100), f"P(C)={float(p_c)} < 0.03"

    if query_mode == "posterior_urn":
        assert s_set is not None
        ans = sum((weights[i - 1] for i in s_set), Fraction(0, 1)) / p_c
    elif query_mode == "posterior_predictive":
        ans = sum((weights[i] * thetas[i] for i in range(k_urns)), Fraction(0, 1)) / p_c
    else:
        raise ValueError(query_mode)

    assert Fraction(1, 100) <= ans <= Fraction(99, 100), f"ans={float(ans)} out of [0.01, 0.99]"
    return ans


def build() -> list[dict]:
    pb = ProblemBuilder("S02-G04")

    # 1. baseline: posterior_urn without replacement
    ans1 = _solve_g04(
        [Fraction(1, 2), Fraction(1, 2)],
        [6, 3],
        [4, 7],
        False,
        3,
        2,
        "posterior_urn",
        s_set=[1],
    )
    assert ans1 == Fraction(20, 27)
    v1 = float(ans1)
    pb.add(
        1,
        bucket="baseline",
        mode_tags=["posterior_urn"],
        params={
            "k_urns": 2, "p": [0.5, 0.5], "r_counts": [6, 3], "b_counts": [4, 7],
            "with_replacement": False, "n": 3, "r_c": 2,
            "query_mode": "posterior_urn", "s_set": [1],
        },
        question=(
            r"Two production bins each contain $10$ microcontrollers. Bin $1$ holds $6$ premium and $4$ standard units, "
            r"while Bin $2$ holds $3$ premium and $7$ standard units. A bin is selected at random with equal prior "
            r"probability ($0.5$ each), and $3$ units are drawn from it uniformly without replacement. "
            r"Given that exactly $2$ of the $3$ drawn units are premium, what is the conditional probability that Bin $1$ was selected?"
        ),
        answer_exact="20/27",
        compute_fn=lambda v=v1: v,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $U^* \in \{1, 2\}$ be the chosen bin with $p_1 = p_2 = 0.5$, and $Y_1$ be the number of premium units "
            r"in $n = 3$ draws without replacement. We seek $\mathbb{P}(U^* = 1 \mid Y_1 = 2)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By Bayes' Formula with Hypergeometric likelihoods $L_k = \frac{\binom{R_k}{2}\binom{B_k}{1}}{\binom{10}{3}}$:"
            "\n"
            r"$$\mathbb{P}(U^* = 1 \mid Y_1 = 2) = \frac{p_1 L_1}{p_1 L_1 + p_2 L_2} = \frac{L_1}{L_1 + L_2}.$$"
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Since $\binom{10}{3} = 120$, we have $L_1 = \frac{\binom{6}{2}\binom{4}{1}}{120} = \frac{15 \cdot 4}{120} = \frac{60}{120}$ "
            r"and $L_2 = \frac{\binom{3}{2}\binom{7}{1}}{120} = \frac{3 \cdot 7}{120} = \frac{21}{120}$."
            "\n"
            r"$$\mathbb{P}(U^* = 1 \mid Y_1 = 2) = \frac{60}{60 + 21} = \frac{60}{81} = \frac{20}{27}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{20}{27}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v1)}."
        ),
    )

    # 2. edge_mode: posterior_predictive without replacement, K=3
    ans2 = _solve_g04(
        [Fraction(2, 10), Fraction(5, 10), Fraction(3, 10)],
        [8, 4, 2],
        [2, 6, 8],
        False,
        2,
        2,
        "posterior_predictive",
    )
    v2 = float(ans2)
    pb.add(
        2,
        bucket="edge_mode",
        mode_tags=["posterior_predictive"],
        params={
            "k_urns": 3, "p": [0.2, 0.5, 0.3], "r_counts": [8, 4, 2], "b_counts": [2, 6, 8],
            "with_replacement": False, "n": 2, "r_c": 2,
            "query_mode": "posterior_predictive",
        },
        question=(
            r"Three urns each contain $10$ tokens: Urn $1$ has $8$ gold and $2$ silver tokens, Urn $2$ has $4$ gold "
            r"and $6$ silver tokens, and Urn $3$ has $2$ gold and $8$ silver tokens. An urn is chosen with prior "
            r"probabilities $(0.2, 0.5, 0.3)$. Two tokens are drawn uniformly without replacement from the chosen urn "
            r"and both are gold. Without returning those $2$ tokens, a $3$rd token is drawn uniformly from the same urn. "
            r"What is the conditional probability that the $3$rd token is gold?"
        ),
        answer_exact=f"{ans2.numerator}/{ans2.denominator}",
        compute_fn=lambda v=v2: v,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $U^* \in \{1, 2, 3\}$ with priors $(0.2, 0.5, 0.3)$, $Y_1$ be the number of gold tokens in the first "
            r"$n = 2$ draws without replacement, and $Y_{\text{next}} \in \{0, 1\}$ indicate whether the $3$rd draw is gold. "
            r"We seek $\mathbb{P}(Y_{\text{next}} = 1 \mid Y_1 = 2)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Compute posterior weights $\pi_k \propto p_k L_k$ where $L_k = \frac{\binom{R_k}{2}}{\binom{10}{2}}$, "
            r"and remaining gold proportions $\theta_k = \frac{R_k - 2}{10 - 2} = \frac{R_k - 2}{8}$. "
            r"By the Law of Total Probability, $\mathbb{P}(Y_{\text{next}} = 1 \mid Y_1 = 2) = \sum_{k=1}^3 \pi_k \theta_k$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"With $\binom{10}{2} = 45$: $L_1 = \frac{28}{45}$, $L_2 = \frac{6}{45}$, $L_3 = \frac{1}{45}$. "
            r"Unnormalized posterior weights $p_k \binom{R_k}{2}$ are $0.2(28) = 5.6$, $0.5(6) = 3.0$, $0.3(1) = 0.3$ "
            r"(total $8.9$, i.e. $\pi = (\frac{56}{89}, \frac{30}{89}, \frac{3}{89})$). "
            r"The remaining gold probabilities are $\theta_1 = \frac{6}{8}$, $\theta_2 = \frac{2}{8}$, $\theta_3 = 0$."
            "\n"
            rf"$$\mathbb{{P}}(Y_{{\text{{next}}}} = 1 \mid Y_1 = 2) = \frac{{56 \cdot 6 + 30 \cdot 2 + 3 \cdot 0}}{{89 \cdot 8}} = \frac{{396}}{{712}} = \frac{{{ans2.numerator}}}{{{ans2.denominator}}}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            rf"$\frac{{{ans2.numerator}}}{{{ans2.denominator}}}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v2)}."
        ),
    )

    # 3. trap: two_sided_card_paradox
    ans3 = _solve_g04(
        [Fraction(2, 10), Fraction(5, 10), Fraction(3, 10)],
        [2, 1, 0],
        [0, 1, 2],
        False,
        1,
        1,
        "posterior_urn",
        s_set=[1],
    )
    assert ans3 == Fraction(4, 9)
    v3 = float(ans3)
    pb.add(
        3,
        bucket="trap",
        trap_tag="two_sided_card_paradox",
        mode_tags=["posterior_urn"],
        params={
            "k_urns": 3, "p": [0.2, 0.5, 0.3], "r_counts": [2, 1, 0], "b_counts": [0, 1, 2],
            "with_replacement": False, "n": 1, "r_c": 1,
            "query_mode": "posterior_urn", "s_set": [1],
        },
        question=(
            r"A box holds three two-sided cards: Card $1$ is red on both sides, Card $2$ is red on one side and blue on "
            r"the other, and Card $3$ is blue on both sides. A card is drawn with selection probabilities "
            r"$p_1 = 0.2$, $p_2 = 0.5$, $p_3 = 0.3$, and placed on a table so a uniformly random side ($1$ of its $2$ sides) "
            r"faces up. Given that the visible face is red, what is the conditional probability that the hidden face is also red "
            r"(i.e., that Card $1$ was drawn)?"
        ),
        answer_exact="4/9",
        compute_fn=lambda v=v3: v,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Model each card $k \in \{1, 2, 3\}$ as an urn with $N_k = 2$ sides: $(R_1, B_1) = (2, 0)$, $(R_2, B_2) = (1, 1)$, "
            r"$(R_3, B_3) = (0, 2)$, with priors $(0.2, 0.5, 0.3)$. Drawing $n = 1$ side reveals $Y_1 = 1$ (red). "
            r"The hidden side is also red iff $U^* = 1$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By Bayes' Formula with $L_k = R_k / 2$:"
            "\n"
            r"$$\mathbb{P}(U^* = 1 \mid Y_1 = 1) = \frac{p_1 L_1}{p_1 L_1 + p_2 L_2 + p_3 L_3}.$$"
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Here $L_1 = 1$, $L_2 = 0.5$, $L_3 = 0$. Thus $p_1 L_1 = 0.2$, $p_2 L_2 = 0.25$, $p_3 L_3 = 0$."
            "\n"
            r"$$\mathbb{P}(U^* = 1 \mid Y_1 = 1) = \frac{0.2}{0.2 + 0.25} = \frac{0.2}{0.45} = \frac{4}{9}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{4}{9}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v3)}."
        ),
    )

    # 4. trap: with_vs_without_replacement_predictive
    ans4 = _solve_g04(
        [Fraction(1, 2), Fraction(1, 2)],
        [3, 1],
        [1, 3],
        True,
        2,
        2,
        "posterior_predictive",
    )
    assert ans4 == Fraction(7, 10)
    v4 = float(ans4)
    pb.add(
        4,
        bucket="trap",
        trap_tag="with_vs_without_replacement_predictive",
        mode_tags=["posterior_predictive"],
        params={
            "k_urns": 2, "p": [0.5, 0.5], "r_counts": [3, 1], "b_counts": [1, 3],
            "with_replacement": True, "n": 2, "r_c": 2,
            "query_mode": "posterior_predictive",
        },
        question=(
            r"Two urns each contain $4$ balls: Urn $1$ has $3$ white and $1$ black ball, while Urn $2$ has $1$ white "
            r"and $3$ black balls. An urn is selected with equal probability ($0.5$ each), and $2$ balls are drawn from it "
            r"uniformly with replacement (each drawn ball is returned before the next draw). Both drawn balls are white. "
            r"If a $3$rd ball is drawn uniformly from the same urn (after returning the previous balls), what is the conditional "
            r"probability that the $3$rd ball is white?"
        ),
        answer_exact="7/10",
        compute_fn=lambda v=v4: v,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $U^* \in \{1, 2\}$ with priors $0.5, 0.5$, and $Y_1 \mid U^*=k \sim \mathrm{B}(2, R_k/4)$ be the white count "
            r"in $2$ draws with replacement. We seek $\mathbb{P}(Y_{\text{next}} = 1 \mid Y_1 = 2)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Because draws are with replacement, the $3$rd draw has probability $\theta_k = R_k / 4$ (unchanged from Stage 1). "
            r"Using Bayes' Formula for $\pi_k \propto p_k \theta_k^2$ and the Law of Total Probability:"
            "\n"
            r"$$\mathbb{P}(Y_{\text{next}} = 1 \mid Y_1 = 2) = \pi_1 \theta_1 + \pi_2 \theta_2.$$"
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"We have $\theta_1 = \frac{3}{4}$ and $\theta_2 = \frac{1}{4}$, so $L_1 = \frac{9}{16}$ and $L_2 = \frac{1}{16}$. "
            r"Since priors are equal, $\pi_1 = \frac{9}{10}$ and $\pi_2 = \frac{1}{10}$."
            "\n"
            r"$$\mathbb{P}(Y_{\text{next}} = 1 \mid Y_1 = 2) = \frac{9}{10}\cdot\frac{3}{4} + \frac{1}{10}\cdot\frac{1}{4} = \frac{28}{40} = \frac{7}{10}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{7}{10}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v4)}."
        ),
    )

    # 5. twin of 001: posterior_urn without replacement
    ans5 = _solve_g04(
        [Fraction(4, 10), Fraction(6, 10)],
        [5, 2],
        [5, 8],
        False,
        3,
        1,
        "posterior_urn",
        s_set=[2],
    )
    v5 = float(ans5)
    pb.add(
        5,
        bucket="twin",
        twin_of="S02-G04-001",
        mode_tags=["posterior_urn"],
        params={
            "k_urns": 2, "p": [0.4, 0.6], "r_counts": [5, 2], "b_counts": [5, 8],
            "with_replacement": False, "n": 3, "r_c": 1,
            "query_mode": "posterior_urn", "s_set": [2],
        },
        question=(
            r"Box $1$ contains $5$ encrypted and $5$ unencrypted USB drives, while Box $2$ contains $2$ encrypted and $8$ "
            r"unencrypted USB drives. A box is chosen with prior probabilities $0.4$ (Box $1$) and $0.6$ (Box $2$), "
            r"and $3$ drives are drawn from it uniformly without replacement. Given that exactly $1$ of the $3$ drawn drives "
            r"is encrypted, what is the conditional probability that Box $2$ was chosen?"
        ),
        answer_exact=f"{ans5.numerator}/{ans5.denominator}",
        compute_fn=lambda v=v5: v,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $U^* \in \{1, 2\}$ with priors $p_1 = 0.4, p_2 = 0.6$, and $Y_1$ be the number of encrypted drives in $n = 3$ "
            r"draws without replacement. We seek $\mathbb{P}(U^* = 2 \mid Y_1 = 1)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By Bayes' Formula with $L_k = \frac{\binom{R_k}{1}\binom{B_k}{2}}{\binom{10}{3}}$:"
            "\n"
            r"$$\mathbb{P}(U^* = 2 \mid Y_1 = 1) = \frac{p_2 L_2}{p_1 L_1 + p_2 L_2}.$$"
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"With $\binom{10}{3} = 120$: $L_1 = \frac{5 \binom{5}{2}}{120} = \frac{50}{120}$ and "
            r"$L_2 = \frac{2 \binom{8}{2}}{120} = \frac{56}{120}$. "
            r"Weighting by priors gives $0.4 \cdot 50 = 20$ and $0.6 \cdot 56 = 33.6$."
            "\n"
            rf"$$\mathbb{{P}}(U^* = 2 \mid Y_1 = 1) = \frac{{33.6}}{{20 + 33.6}} = \frac{{33.6}}{{53.6}} = \frac{{{ans5.numerator}}}{{{ans5.denominator}}}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            rf"$\frac{{{ans5.numerator}}}{{{ans5.denominator}}}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v5)}."
        ),
    )

    return pb.build_list()


if __name__ == "__main__":
    rows = build()
    print(f"Built {len(rows)} valid records for S02-G04.")
