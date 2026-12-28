"""S02-G05: Two-Stage Urn Transfer with Bayesian Posterior Inference."""

from __future__ import annotations

from fractions import Fraction
import math
import sys
from pathlib import Path

ROOT = str(Path(__file__).resolve().parents[3])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from templates.author_lib import ProblemBuilder, fmt_p


def _hyp_pmf(N: int, D: int, n: int, y: int) -> Fraction:
    if y < 0 or y > D or (n - y) < 0 or (n - y) > (N - D):
        return Fraction(0, 1)
    return Fraction(math.comb(D, y) * math.comb(N - D, n - y), math.comb(N, n))


def _solve_g05(
    r1: int, b1: int, r2: int, b2: int, m: int, k: int, s: int, cond_active: bool, a_t: int | None = None, b_t: int | None = None
) -> tuple[Fraction, Fraction]:
    t_min = max(0, m - r1)
    t_max = min(m, b1)
    n2_new = r2 + b2 + m

    joint: dict[int, Fraction] = {}
    for t in range(t_min, t_max + 1):
        p_t = _hyp_pmf(r1 + b1, b1, m, t)
        l_s = _hyp_pmf(n2_new, b2 + t, k, s)
        joint[t] = p_t * l_s

    p_s = sum(joint.values(), Fraction(0, 1))
    assert p_s >= Fraction(3, 100), f"P(S2={s})={float(p_s)} < 0.03"

    if not cond_active:
        assert Fraction(1, 100) <= p_s <= Fraction(99, 100)
        return p_s, p_s

    assert a_t is not None and b_t is not None
    num = sum((joint[t] for t in range(max(a_t, t_min), min(b_t, t_max) + 1)), Fraction(0, 1))
    ans = num / p_s
    assert Fraction(1, 100) <= ans <= Fraction(99, 100), f"ans={float(ans)} out of [0.01, 0.99]"
    return p_s, ans


def build() -> list[dict]:
    pb = ProblemBuilder("S02-G05")

    # 1. baseline: cond_active=True
    ps1, ans1 = _solve_g05(5, 4, 2, 2, 3, 2, 2, True, a_t=2, b_t=3)
    v1 = float(ans1)
    pb.add(
        1,
        bucket="baseline",
        mode_tags=["cond_active"],
        params={
            "r1": 5, "b1": 4, "r2": 2, "b2": 2, "m": 3, "k": 2, "s": 2,
            "cond_active": True, "a_t": 2, "b_t": 3,
        },
        question=(
            r"Urn $1$ initially contains $5$ red chips and $4$ blue chips, while Urn $2$ initially contains $2$ red chips "
            r"and $2$ blue chips. Three chips are drawn uniformly at random without replacement from Urn $1$ and placed into Urn $2$. "
            r"Next, $2$ chips are drawn uniformly at random without replacement from the updated Urn $2$, and both are blue. "
            r"What is the conditional probability that at least $2$ of the $3$ chips transferred from Urn $1$ were blue?"
        ),
        answer_exact=f"{ans1.numerator}/{ans1.denominator}",
        compute_fn=lambda v=v1: v,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $T \in \{0, 1, 2, 3\}$ be the number of blue chips transferred from Urn $1$ ($N_1=9, B_1=4, m=3$), "
            r"and $S_2$ be the number of blue chips drawn from updated Urn $2$ ($N_2'=7, k=2$). "
            r"We seek $\mathbb{P}(2 \le T \le 3 \mid S_2 = 2)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Here $T \sim \mathrm{Hyp}(9, 4, 3)$ and $S_2 \mid (T=t) \sim \mathrm{Hyp}(7, 2+t, 2)$. By Bayes' Formula,"
            "\n"
            r"$$\mathbb{P}(T \in \{2, 3\} \mid S_2 = 2) = \frac{\sum_{t=2}^3 p_T(t) L(2 \mid t)}{\sum_{t=0}^3 p_T(t) L(2 \mid t)}.$$"
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Since $\binom{9}{3} = 84$ and $\binom{7}{2} = 21$:"
            "\n"
            r"- $t=0$: $p_T(0) = \frac{10}{84}$, $L(2\mid 0) = \frac{\binom{2}{2}}{21} = \frac{1}{21}$, product $= \frac{10}{1764}$."
            "\n"
            r"- $t=1$: $p_T(1) = \frac{40}{84}$, $L(2\mid 1) = \frac{\binom{3}{2}}{21} = \frac{3}{21}$, product $= \frac{120}{1764}$."
            "\n"
            r"- $t=2$: $p_T(2) = \frac{30}{84}$, $L(2\mid 2) = \frac{\binom{4}{2}}{21} = \frac{6}{21}$, product $= \frac{180}{1764}$."
            "\n"
            r"- $t=3$: $p_T(3) = \frac{4}{84}$, $L(2\mid 3) = \frac{\binom{5}{2}}{21} = \frac{10}{21}$, product $= \frac{40}{1764}$."
            "\n"
            rf"Total $\mathbb{{P}}(S_2 = 2) = \frac{{10 + 120 + 180 + 40}}{{1764}} = \frac{{350}}{{1764}}$, and numerator $= \frac{{220}}{{1764}}$, "
            rf"so $\mathbb{{P}}(T \ge 2 \mid S_2 = 2) = \frac{{220}}{{350}} = \frac{{{ans1.numerator}}}{{{ans1.denominator}}}$."
            "\n\n"
            "**4. Exact Answer**\n"
            rf"$\frac{{{ans1.numerator}}}{{{ans1.denominator}}}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v1)}."
        ),
    )

    # 2. edge_mode: cond_active=False (marginal Stage 2)
    ps2, ans2 = _solve_g05(6, 4, 3, 1, 3, 2, 1, False)
    v2 = float(ans2)
    pb.add(
        2,
        bucket="edge_mode",
        mode_tags=["marginal_stage2"],
        params={
            "r1": 6, "b1": 4, "r2": 3, "b2": 1, "m": 3, "k": 2, "s": 1,
            "cond_active": False, "a_t": None, "b_t": None,
        },
        question=(
            r"Bin $1$ contains $6$ standard parts and $4$ priority parts, and Bin $2$ contains $3$ standard parts "
            r"and $1$ priority part. Three parts are selected uniformly without replacement from Bin $1$ and transferred "
            r"to Bin $2$. Then $2$ parts are drawn uniformly without replacement from the updated Bin $2$. "
            r"What is the probability that exactly $1$ of the $2$ parts drawn from Bin $2$ is a priority part?"
        ),
        answer_exact=f"{ans2.numerator}/{ans2.denominator}",
        compute_fn=lambda v=v2: v,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $T \sim \mathrm{Hyp}(10, 4, 3)$ be the number of priority parts transferred to Bin $2$, and $S_2$ be the "
            r"number of priority parts in $k = 2$ draws without replacement from updated Bin $2$ ($N_2'=7$). "
            r"We seek the marginal probability $\mathbb{P}(S_2 = 1)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By the Law of Total Probability, $\mathbb{P}(S_2 = 1) = \sum_{t=0}^3 p_T(t) \frac{\binom{1+t}{1}\binom{6-t}{1}}{\binom{7}{2}}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"With $\binom{10}{3} = 120$ and $\binom{7}{2} = 21$:"
            "\n"
            r"- $t=0$: $\frac{20}{120} \cdot \frac{1 \cdot 6}{21} = \frac{120}{2520}$."
            "\n"
            r"- $t=1$: $\frac{60}{120} \cdot \frac{2 \cdot 5}{21} = \frac{600}{2520}$."
            "\n"
            r"- $t=2$: $\frac{36}{120} \cdot \frac{3 \cdot 4}{21} = \frac{432}{2520}$."
            "\n"
            r"- $t=3$: $\frac{4}{120} \cdot \frac{4 \cdot 3}{21} = \frac{48}{2520}$."
            "\n"
            rf"Summing gives $\frac{{120 + 600 + 432 + 48}}{{2520}} = \frac{{1200}}{{2520}} = \frac{{{ans2.numerator}}}{{{ans2.denominator}}}$."
            "\n\n"
            "**4. Exact Answer**\n"
            rf"$\frac{{{ans2.numerator}}}{{{ans2.denominator}}}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v2)}."
        ),
    )

    # 3. trap: impossible_transfer_bounds (m > r1 so t_min > 0)
    ps3, ans3 = _solve_g05(3, 5, 1, 1, 5, 2, 2, True, a_t=3, b_t=4)
    v3 = float(ans3)
    pb.add(
        3,
        bucket="trap",
        trap_tag="impossible_transfer_bounds",
        mode_tags=["cond_active"],
        params={
            "r1": 3, "b1": 5, "r2": 1, "b2": 1, "m": 5, "k": 2, "s": 2,
            "cond_active": True, "a_t": 3, "b_t": 4,
        },
        question=(
            r"Urn $1$ holds $3$ red balls and $5$ blue balls, and Urn $2$ holds $1$ red ball and $1$ blue ball. "
            r"Five balls are drawn uniformly without replacement from Urn $1$ and transferred to Urn $2$. "
            r"Then $2$ balls are drawn uniformly without replacement from the updated Urn $2$, and both are blue. "
            r"What is the conditional probability that either $3$ or $4$ blue balls were transferred from Urn $1$?"
        ),
        answer_exact=f"{ans3.numerator}/{ans3.denominator}",
        compute_fn=lambda v=v3: v,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $T$ be the number of blue balls transferred ($N_1=8, R_1=3, B_1=5, m=5$). Since $m = 5 > R_1 = 3$, "
            r"at least $t_{\min} = 5 - 3 = 2$ blue balls must be transferred, so $T \in \{2, 3, 4, 5\}$. "
            r"We seek $\mathbb{P}(3 \le T \le 4 \mid S_2 = 2)$ where $S_2 \mid (T=t) \sim \mathrm{Hyp}(7, 1+t, 2)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By Bayes' Formula over the feasible support $t \in \{2, 3, 4, 5\}$:"
            "\n"
            r"$$\mathbb{P}(T \in \{3, 4\} \mid S_2 = 2) = \frac{p_T(3)L(2\mid 3) + p_T(4)L(2\mid 4)}{\sum_{t=2}^5 p_T(t)L(2\mid t)}.$$"
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"With $\binom{8}{5} = 56$ and $\binom{7}{2} = 21$:"
            "\n"
            r"- $t=2$: $p_T(2) = \frac{\binom{5}{2}\binom{3}{3}}{56} = \frac{10}{56}$, $L(2\mid 2) = \frac{\binom{3}{2}}{21} = \frac{3}{21}$, product $= \frac{30}{1176}$."
            "\n"
            r"- $t=3$: $p_T(3) = \frac{\binom{5}{3}\binom{3}{2}}{56} = \frac{30}{56}$, $L(2\mid 3) = \frac{\binom{4}{2}}{21} = \frac{6}{21}$, product $= \frac{180}{1176}$."
            "\n"
            r"- $t=4$: $p_T(4) = \frac{\binom{5}{4}\binom{3}{1}}{56} = \frac{15}{56}$, $L(2\mid 4) = \frac{\binom{5}{2}}{21} = \frac{10}{21}$, product $= \frac{150}{1176}$."
            "\n"
            r"- $t=5$: $p_T(5) = \frac{\binom{5}{5}\binom{3}{0}}{56} = \frac{1}{56}$, $L(2\mid 5) = \frac{\binom{6}{2}}{21} = \frac{15}{21}$, product $= \frac{15}{1176}$."
            "\n"
            rf"Total $= \frac{{375}}{{1176}}$ and numerator $= \frac{{330}}{{1176}}$, giving $\frac{{330}}{{375}} = \frac{{{ans3.numerator}}}{{{ans3.denominator}}}$."
            "\n\n"
            "**4. Exact Answer**\n"
            rf"$\frac{{{ans3.numerator}}}{{{ans3.denominator}}}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v3)}."
        ),
    )

    # 4. trap: transfer_posterior_with_prepopulated_b2
    ps4, ans4 = _solve_g05(4, 4, 0, 2, 2, 1, 1, True, a_t=2, b_t=2)
    v4 = float(ans4)
    pb.add(
        4,
        bucket="trap",
        trap_tag="prepopulated_urn2_prior",
        mode_tags=["cond_active"],
        params={
            "r1": 4, "b1": 4, "r2": 0, "b2": 2, "m": 2, "k": 1, "s": 1,
            "cond_active": True, "a_t": 2, "b_t": 2,
        },
        question=(
            r"Urn $1$ initially contains $4$ red and $4$ blue tokens, while Urn $2$ initially contains $0$ red and $2$ blue tokens. "
            r"Two tokens are drawn uniformly without replacement from Urn $1$ and added to Urn $2$. "
            r"Then $1$ token is drawn uniformly from the updated Urn $2$, and it is blue. "
            r"What is the conditional probability that both transferred tokens were blue?"
        ),
        answer_exact=f"{ans4.numerator}/{ans4.denominator}",
        compute_fn=lambda v=v4: v,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $T \in \{0, 1, 2\}$ be the number of blue tokens transferred ($T \sim \mathrm{Hyp}(8, 4, 2)$), "
            r"and $S_2 \in \{0, 1\}$ indicate whether the $1$ token drawn from updated Urn $2$ ($N_2'=4$) is blue. "
            r"We seek $\mathbb{P}(T = 2 \mid S_2 = 1)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Because Urn $2$ already starts with $2$ blue tokens, $S_2 = 1$ can occur even when $T = 0$. "
            r"By Bayes' Formula with $L(1 \mid t) = \frac{2 + t}{4}$:"
            "\n"
            r"$$\mathbb{P}(T = 2 \mid S_2 = 1) = \frac{p_T(2) L(1\mid 2)}{\sum_{t=0}^2 p_T(t) L(1\mid t)}.$$"
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"With $\binom{8}{2} = 28$: $p_T(0) = \frac{6}{28}$, $p_T(1) = \frac{16}{28}$, $p_T(2) = \frac{6}{28}$. "
            r"Multiplying by $L(1\mid t) = \frac{2+t}{4}$ gives unnormalized weights "
            r"$\frac{6 \cdot 2}{112} = \frac{12}{112}$, $\frac{16 \cdot 3}{112} = \frac{48}{112}$, $\frac{6 \cdot 4}{112} = \frac{24}{112}$."
            "\n"
            rf"$$\mathbb{{P}}(T = 2 \mid S_2 = 1) = \frac{{24}}{{12 + 48 + 24}} = \frac{{24}}{{84}} = \frac{{{ans4.numerator}}}{{{ans4.denominator}}}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            rf"$\frac{{{ans4.numerator}}}{{{ans4.denominator}}}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v4)}."
        ),
    )

    # 5. twin of 001: cond_active=True
    ps5, ans5 = _solve_g05(6, 5, 1, 3, 3, 2, 1, True, a_t=1, b_t=2)
    v5 = float(ans5)
    pb.add(
        5,
        bucket="twin",
        twin_of="S02-G05-001",
        mode_tags=["cond_active"],
        params={
            "r1": 6, "b1": 5, "r2": 1, "b2": 3, "m": 3, "k": 2, "s": 1,
            "cond_active": True, "a_t": 1, "b_t": 2,
        },
        question=(
            r"Ward $1$ holds $6$ routine charts and $5$ urgent charts, while Ward $2$ holds $1$ routine chart and $3$ urgent charts. "
            r"Three charts are selected uniformly without replacement from Ward $1$ and transferred to Ward $2$. "
            r"Next, $2$ charts are drawn uniformly without replacement from the updated Ward $2$, and exactly $1$ is urgent. "
            r"What is the conditional probability that either $1$ or $2$ urgent charts were transferred from Ward $1$?"
        ),
        answer_exact=f"{ans5.numerator}/{ans5.denominator}",
        compute_fn=lambda v=v5: v,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $T \sim \mathrm{Hyp}(11, 5, 3)$ be the number of urgent charts transferred, and $S_2$ be the urgent count "
            r"in $k = 2$ draws from updated Ward $2$ ($N_2'=7$). We seek $\mathbb{P}(1 \le T \le 2 \mid S_2 = 1)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By Bayes' Formula with $L(1 \mid t) = \frac{\binom{3+t}{1}\binom{4-t}{1}}{\binom{7}{2}}$:"
            "\n"
            r"$$\mathbb{P}(1 \le T \le 2 \mid S_2 = 1) = \frac{p_T(1)L(1\mid 1) + p_T(2)L(1\mid 2)}{\sum_{t=0}^3 p_T(t)L(1\mid t)}.$$"
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"With $\binom{11}{3} = 165$ and $\binom{7}{2} = 21$:"
            "\n"
            r"- $t=0$: $\frac{20}{165} \cdot \frac{3 \cdot 4}{21} = \frac{240}{3465}$."
            "\n"
            r"- $t=1$: $\frac{75}{165} \cdot \frac{4 \cdot 3}{21} = \frac{900}{3465}$."
            "\n"
            r"- $t=2$: $\frac{60}{165} \cdot \frac{5 \cdot 2}{21} = \frac{600}{3465}$."
            "\n"
            r"- $t=3$: $\frac{10}{165} \cdot \frac{6 \cdot 1}{21} = \frac{60}{3465}$."
            "\n"
            rf"Total $= \frac{{1800}}{{3465}}$ and numerator $= \frac{{1500}}{{3465}}$, giving $\frac{{1500}}{{1800}} = \frac{{{ans5.numerator}}}{{{ans5.denominator}}}$."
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
    print(f"Built {len(rows)} valid records for S02-G05.")
