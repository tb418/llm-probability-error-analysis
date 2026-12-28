"""S02-G03: Law of Total Probability and Bayes' Theorem Over K Latent Causes."""

from __future__ import annotations

from fractions import Fraction
import math
import sys
from pathlib import Path

ROOT = str(Path(__file__).resolve().parents[3])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from templates.author_lib import ProblemBuilder, fmt_p


def _solve_g03(
    p: list[Fraction],
    q: list[Fraction] | None,
    m: int,
    query_mode: str,
    *,
    q_bar: Fraction | None = None,
    q_2: Fraction | None = None,
    a_e: int | None = None,
    b_e: int | None = None,
    s_c: int | None = None,
    s_set: list[int] | None = None,
) -> Fraction:
    assert sum(p) == 1
    k_causes = len(p)
    if q is None:
        assert k_causes == 2 and m == 1 and q_bar is not None and q_2 is not None
        q1 = (q_bar - p[1] * q_2) / p[0]
        assert Fraction(0, 1) <= q1 <= Fraction(1, 1)
        q_vec = [q1, q_2]
    else:
        q_vec = q

    if query_mode == "marginal":
        assert a_e is not None and b_e is not None
        ans = Fraction(0, 1)
        for pk, qk in zip(p, q_vec):
            for s in range(a_e, b_e + 1):
                ans += pk * math.comb(m, s) * (qk ** s) * ((1 - qk) ** (m - s))
    elif query_mode in ("posterior", "posterior_predictive"):
        assert s_c is not None
        weights = [
            pk * math.comb(m, s_c) * (qk ** s_c) * ((1 - qk) ** (m - s_c))
            for pk, qk in zip(p, q_vec)
        ]
        p_c = sum(weights, Fraction(0, 1))
        assert p_c >= Fraction(3, 100), f"P(C)={float(p_c)} < 0.03"
        if query_mode == "posterior":
            assert s_set is not None
            ans = sum((weights[i - 1] for i in s_set), Fraction(0, 1)) / p_c
        else:
            ans = sum((weights[i] * q_vec[i] for i in range(k_causes)), Fraction(0, 1)) / p_c
    else:
        raise ValueError(query_mode)

    assert Fraction(1, 100) <= ans <= Fraction(99, 100), f"ans={float(ans)} out of [0.01, 0.99]"
    return ans


def build() -> list[dict]:
    pb = ProblemBuilder("S02-G03")

    # 1. baseline: posterior (K=2, m=1)
    ans1 = _solve_g03(
        [Fraction(3, 10), Fraction(7, 10)],
        [Fraction(8, 10), Fraction(2, 10)],
        1,
        "posterior",
        s_c=1,
        s_set=[1],
    )
    assert ans1 == Fraction(12, 19)
    v1 = float(ans1)
    pb.add(
        1,
        bucket="baseline",
        mode_tags=["posterior"],
        params={
            "k_causes": 2, "p": [0.3, 0.7], "q": [0.8, 0.2],
            "m": 1, "query_mode": "posterior", "s_c": 1, "s_set": [1],
        },
        question=(
            r"A factory sources $30\%$ of its microchips from Supplier $1$ and $70\%$ from Supplier $2$. "
            r"A chip from Supplier $1$ fails a stress test with probability $0.8$, whereas a chip from Supplier $2$ "
            r"fails with probability $0.2$. If a randomly selected chip fails the stress test, what is the conditional "
            r"probability that it came from Supplier $1$?"
        ),
        answer_exact="12/19",
        compute_fn=lambda v=v1: v,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $A^* \in \{1, 2\}$ denote the supplier with priors $p_1 = 0.3, p_2 = 0.7$, and let $H_1 \in \{0, 1\}$ "
            r"indicate test failure with $q_1 = 0.8, q_2 = 0.2$. We seek $\mathbb{P}(A^* = 1 \mid H_1 = 1)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By Bayes' Formula and the Law of Total Probability,"
            "\n"
            r"$$\mathbb{P}(A^* = 1 \mid H_1 = 1) = \frac{p_1 q_1}{p_1 q_1 + p_2 q_2}.$$"
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Computing $p_1 q_1 = 0.3 \times 0.8 = 0.24$ and $p_2 q_2 = 0.7 \times 0.2 = 0.14$, we get "
            r"$\mathbb{P}(H_1 = 1) = 0.24 + 0.14 = 0.38$."
            "\n"
            r"$$\mathbb{P}(A^* = 1 \mid H_1 = 1) = \frac{0.24}{0.38} = \frac{12}{19}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{12}{19}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v1)}."
        ),
    )

    # 2. edge_mode: marginal (K=3, m=3)
    ans2 = _solve_g03(
        [Fraction(2, 10), Fraction(5, 10), Fraction(3, 10)],
        [Fraction(7, 10), Fraction(4, 10), Fraction(1, 10)],
        3,
        "marginal",
        a_e=2,
        b_e=3,
    )
    v2 = float(ans2)
    pb.add(
        2,
        bucket="edge_mode",
        mode_tags=["marginal"],
        params={
            "k_causes": 3, "p": [0.2, 0.5, 0.3], "q": [0.7, 0.4, 0.1],
            "m": 3, "query_mode": "marginal", "a_e": 2, "b_e": 3,
        },
        question=(
            r"A cloud server operates in one of three traffic regimes—High ($20\%$ of days), Medium ($50\%$), "
            r"or Low ($30\%$). Conditional on the regime, $3$ independent hourly health checks each trigger an alert "
            r"with probability $0.7$ (High), $0.4$ (Medium), or $0.1$ (Low). On a randomly chosen day, what is the "
            r"probability that at least $2$ of the $3$ checks trigger an alert?"
        ),
        answer_exact=f"{ans2.numerator}/{ans2.denominator}",
        compute_fn=lambda v=v2: v,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $A^* \in \{1, 2, 3\}$ be the traffic regime with priors $(0.2, 0.5, 0.3)$ and conditional alert "
            r"rates $(0.7, 0.4, 0.1)$. Conditional on $A^* = k$, the alert count $S \sim \mathrm{B}(3, q_k)$. "
            r"We seek $\mathbb{P}(S \ge 2)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By the Law of Total Probability,"
            "\n"
            r"$$\mathbb{P}(S \ge 2) = \sum_{k=1}^3 p_k \left[\binom{3}{2} q_k^2 (1 - q_k) + q_k^3\right] = \sum_{k=1}^3 p_k (3 q_k^2 - 2 q_k^3).$$"
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Evaluating each regime:"
            "\n"
            r"- $k=1$: $3(0.7)^2 - 2(0.7)^3 = 1.47 - 0.686 = 0.784$, weighted $0.2 \times 0.784 = 0.1568$."
            "\n"
            r"- $k=2$: $3(0.4)^2 - 2(0.4)^3 = 0.48 - 0.128 = 0.352$, weighted $0.5 \times 0.352 = 0.1760$."
            "\n"
            r"- $k=3$: $3(0.1)^2 - 2(0.1)^3 = 0.03 - 0.002 = 0.028$, weighted $0.3 \times 0.028 = 0.0084$."
            "\n"
            rf"Summing gives $0.1568 + 0.1760 + 0.0084 = 0.3412 = \frac{{{ans2.numerator}}}{{{ans2.denominator}}}$."
            "\n\n"
            "**4. Exact Answer**\n"
            rf"$\frac{{{ans2.numerator}}}{{{ans2.denominator}}}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v2)}."
        ),
    )

    # 3. edge_mode: posterior_predictive (K=2, m=2)
    ans3 = _solve_g03(
        [Fraction(4, 10), Fraction(6, 10)],
        [Fraction(3, 4), Fraction(1, 4)],
        2,
        "posterior_predictive",
        s_c=2,
    )
    v3 = float(ans3)
    pb.add(
        3,
        bucket="edge_mode",
        mode_tags=["posterior_predictive"],
        params={
            "k_causes": 2, "p": [0.4, 0.6], "q": [0.75, 0.25],
            "m": 2, "query_mode": "posterior_predictive", "s_c": 2,
        },
        question=(
            r"A clinic patient has Condition $1$ with prior probability $0.4$ and Condition $2$ with prior probability $0.6$. "
            r"Conditional on the patient's true condition, repeated independent swab tests are positive with probability "
            r"$0.75$ under Condition $1$ and $0.25$ under Condition $2$. Given that the first $2$ swab tests are both positive, "
            r"what is the conditional probability that a $3$rd independent swab test on the same patient is also positive?"
        ),
        answer_exact=f"{ans3.numerator}/{ans3.denominator}",
        compute_fn=lambda v=v3: v,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $A^* \in \{1, 2\}$ with priors $p_1 = 0.4, p_2 = 0.6$ and conditional positive rates $q_1 = 0.75, q_2 = 0.25$. "
            r"Let $S = H_1 + H_2$ be the first two test results. We seek $\mathbb{P}(H_3 = 1 \mid S = 2)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"First compute posterior probabilities $\pi_k = \mathbb{P}(A^* = k \mid S = 2) = \frac{p_k q_k^2}{p_1 q_1^2 + p_2 q_2^2}$, "
            r"then apply the Law of Total Probability: $\mathbb{P}(H_3 = 1 \mid S = 2) = \pi_1 q_1 + \pi_2 q_2$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"We have $p_1 q_1^2 = 0.4 \cdot \frac{9}{16} = \frac{9}{40}$ and $p_2 q_2^2 = 0.6 \cdot \frac{1}{16} = \frac{3}{80}$. "
            r"Their sum is $\frac{18 + 3}{80} = \frac{21}{80}$, so $\pi_1 = \frac{18}{21} = \frac{6}{7}$ and $\pi_2 = \frac{1}{7}$."
            "\n"
            rf"$$\mathbb{{P}}(H_3 = 1 \mid S = 2) = \frac{{6}}{{7}} \cdot \frac{{3}}{{4}} + \frac{{1}}{{7}} \cdot \frac{{1}}{{4}} = \frac{{19}}{{28}}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            rf"$\frac{{{ans3.numerator}}}{{{ans3.denominator}}}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v3)}."
        ),
    )

    # 4. edge_mode: posterior with K=4, subset s_set=[1, 2], m=2
    ans4 = _solve_g03(
        [Fraction(1, 4)] * 4,
        [Fraction(9, 10), Fraction(6, 10), Fraction(3, 10), Fraction(1, 10)],
        2,
        "posterior",
        s_c=1,
        s_set=[1, 2],
    )
    v4 = float(ans4)
    pb.add(
        4,
        bucket="edge_mode",
        mode_tags=["posterior"],
        params={
            "k_causes": 4, "p": [0.25, 0.25, 0.25, 0.25], "q": [0.9, 0.6, 0.3, 0.1],
            "m": 2, "query_mode": "posterior", "s_c": 1, "s_set": [1, 2],
        },
        question=(
            r"A sensor is chosen uniformly at random from $4$ models (Models $1, 2, 3, 4$, each with prior probability $0.25$). "
            r"Conditional on Model $k$, each independent calibration check passes with probability $q_1 = 0.9$, $q_2 = 0.6$, "
            r"$q_3 = 0.3$, or $q_4 = 0.1$. Given that out of $2$ independent checks on the chosen sensor, exactly $1$ passes, "
            r"what is the conditional probability that the sensor is either Model $1$ or Model $2$?"
        ),
        answer_exact=f"{ans4.numerator}/{ans4.denominator}",
        compute_fn=lambda v=v4: v,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $A^* \in \{1, 2, 3, 4\}$ with uniform priors $p_k = 0.25$, and $S \mid (A^*=k) \sim \mathrm{B}(2, q_k)$. "
            r"We seek $\mathbb{P}(A^* \in \{1, 2\} \mid S = 1)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Since $p_k = 0.25$ and $\binom{2}{1} = 2$ are common factors across all $k$, Bayes' Formula simplifies to:"
            "\n"
            r"$$\mathbb{P}(A^* \in \{1, 2\} \mid S = 1) = \frac{q_1(1-q_1) + q_2(1-q_2)}{\sum_{k=1}^4 q_k(1-q_k)}.$$"
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Computing $q_k(1 - q_k)$: $0.9(0.1) = 0.09$, $0.6(0.4) = 0.24$, $0.3(0.7) = 0.21$, $0.1(0.9) = 0.09$. "
            r"The numerator is $0.09 + 0.24 = 0.33$, and the denominator is $0.09 + 0.24 + 0.21 + 0.09 = 0.63$."
            "\n"
            rf"$$\mathbb{{P}}(A^* \in \{{1, 2\}} \mid S = 1) = \frac{{0.33}}{{0.63}} = \frac{{{ans4.numerator}}}{{{ans4.denominator}}}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            rf"$\frac{{{ans4.numerator}}}{{{ans4.denominator}}}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v4)}."
        ),
    )

    # 5. trap: base_rate_neglect
    ans5 = _solve_g03(
        [Fraction(4, 100), Fraction(96, 100)],
        [Fraction(95, 100), Fraction(10, 100)],
        1,
        "posterior",
        s_c=1,
        s_set=[1],
    )
    assert ans5 == Fraction(19, 67)
    v5 = float(ans5)
    pb.add(
        5,
        bucket="trap",
        trap_tag="base_rate_neglect",
        mode_tags=["posterior"],
        params={
            "k_causes": 2, "p": [0.04, 0.96], "q": [0.95, 0.1],
            "m": 1, "query_mode": "posterior", "s_c": 1, "s_set": [1],
        },
        question=(
            r"A wildlife pathogen affects $4\%$ of a deer population. A rapid field test correctly detects the pathogen "
            r"in $95\%$ of infected deer, but produces a false positive in $10\%$ of uninfected deer. "
            r"If a randomly selected deer tests positive, what is the conditional probability that it actually has the pathogen?"
        ),
        answer_exact="19/67",
        compute_fn=lambda v=v5: v,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $A^* = 1$ denote infected ($p_1 = 0.04$) and $A^* = 2$ denote uninfected ($p_2 = 0.96$), "
            r"with test-positive rates $q_1 = 0.95$ and $q_2 = 0.10$. We seek $\mathbb{P}(A^* = 1 \mid H_1 = 1)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By Bayes' Formula, $\mathbb{P}(A^* = 1 \mid H_1 = 1) = \frac{p_1 q_1}{p_1 q_1 + p_2 q_2}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"We have $p_1 q_1 = 0.04 \times 0.95 = 0.038$ and $p_2 q_2 = 0.96 \times 0.10 = 0.096$, "
            r"so $\mathbb{P}(H_1 = 1) = 0.038 + 0.096 = 0.134$."
            "\n"
            r"$$\mathbb{P}(A^* = 1 \mid H_1 = 1) = \frac{0.038}{0.134} = \frac{19}{67}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{19}{67}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v5)}."
        ),
    )

    # 6. trap: inverse_marginal_rate
    ans6 = _solve_g03(
        [Fraction(75, 100), Fraction(25, 100)],
        None,
        1,
        "posterior",
        q_bar=Fraction(60, 100),
        q_2=Fraction(30, 100),
        s_c=1,
        s_set=[1],
    )
    assert ans6 == Fraction(7, 8)
    v6 = float(ans6)
    pb.add(
        6,
        bucket="trap",
        trap_tag="inverse_marginal_rate",
        mode_tags=["posterior"],
        params={
            "k_causes": 2, "p": [0.75, 0.25], "q": None,
            "q_bar": 0.6, "q_2": 0.3,
            "m": 1, "query_mode": "posterior", "s_c": 1, "s_set": [1],
        },
        question=(
            r"At a university, $75\%$ of students are undergraduates (Group $1$) and $25\%$ are graduate students (Group $2$). "
            r"Overall, $60\%$ of all students use the campus library at least weekly, while only $30\%$ of graduate students do. "
            r"If a randomly selected student uses the library at least weekly, what is the conditional probability that "
            r"the student is an undergraduate?"
        ),
        answer_exact="7/8",
        compute_fn=lambda v=v6: v,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $A^* \in \{1, 2\}$ denote undergraduate vs. graduate status ($p_1 = 0.75, p_2 = 0.25$), "
            r"and $H_1 = 1$ indicate weekly library use. We are given $\bar{q} = \mathbb{P}(H_1 = 1) = 0.60$ and "
            r"$q_2 = \mathbb{P}(H_1 = 1 \mid A^* = 2) = 0.30$. We seek $\mathbb{P}(A^* = 1 \mid H_1 = 1)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By the Law of Total Probability, $\bar{q} = p_1 q_1 + p_2 q_2$, so $\mathbb{P}(A^* = 1, H_1 = 1) = p_1 q_1 = \bar{q} - p_2 q_2$. "
            r"By Bayes' Formula,"
            "\n"
            r"$$\mathbb{P}(A^* = 1 \mid H_1 = 1) = \frac{\bar{q} - p_2 q_2}{\bar{q}}.$$"
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Substituting $\bar{q} = 0.60$, $p_2 = 0.25$, $q_2 = 0.30$:"
            "\n"
            r"$$\mathbb{P}(A^* = 1 \mid H_1 = 1) = \frac{0.60 - 0.25 \times 0.30}{0.60} = \frac{0.525}{0.60} = \frac{7}{8}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{7}{8}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v6)}."
        ),
    )

    # 7. twin of 001: posterior (K=2, m=1)
    ans7 = _solve_g03(
        [Fraction(35, 100), Fraction(65, 100)],
        [Fraction(85, 100), Fraction(15, 100)],
        1,
        "posterior",
        s_c=1,
        s_set=[1],
    )
    v7 = float(ans7)
    pb.add(
        7,
        bucket="twin",
        twin_of="S02-G03-001",
        mode_tags=["posterior"],
        params={
            "k_causes": 2, "p": [0.35, 0.65], "q": [0.85, 0.15],
            "m": 1, "query_mode": "posterior", "s_c": 1, "s_set": [1],
        },
        question=(
            r"A credit-card issuer classifies $35\%$ of applicants as High-Risk (Group $1$) and $65\%$ as Low-Risk (Group $2$). "
            r"An automated fraud alert triggers on $85\%$ of High-Risk accounts and $15\%$ of Low-Risk accounts. "
            r"If a randomly selected account triggers a fraud alert, what is the conditional probability that it belongs to Group $1$?"
        ),
        answer_exact=f"{ans7.numerator}/{ans7.denominator}",
        compute_fn=lambda v=v7: v,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $A^* \in \{1, 2\}$ denote risk group with priors $p_1 = 0.35, p_2 = 0.65$, and $H_1 = 1$ indicate an alert "
            r"with $q_1 = 0.85, q_2 = 0.15$. We seek $\mathbb{P}(A^* = 1 \mid H_1 = 1)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By Bayes' Formula, $\mathbb{P}(A^* = 1 \mid H_1 = 1) = \frac{p_1 q_1}{p_1 q_1 + p_2 q_2}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"We have $p_1 q_1 = 0.35 \times 0.85 = 0.2975$ and $p_2 q_2 = 0.65 \times 0.15 = 0.0975$, "
            r"giving $\mathbb{P}(H_1 = 1) = 0.395$."
            "\n"
            rf"$$\mathbb{{P}}(A^* = 1 \mid H_1 = 1) = \frac{{0.2975}}{{0.3950}} = \frac{{{ans7.numerator}}}{{{ans7.denominator}}}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            rf"$\frac{{{ans7.numerator}}}{{{ans7.denominator}}}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v7)}."
        ),
    )

    # 8. twin of 005: base_rate_neglect
    ans8 = _solve_g03(
        [Fraction(5, 100), Fraction(95, 100)],
        [Fraction(90, 100), Fraction(12, 100)],
        1,
        "posterior",
        s_c=1,
        s_set=[1],
    )
    assert ans8 == Fraction(15, 53)
    v8 = float(ans8)
    pb.add(
        8,
        bucket="twin",
        twin_of="S02-G03-005",
        mode_tags=["posterior"],
        params={
            "k_causes": 2, "p": [0.05, 0.95], "q": [0.9, 0.12],
            "m": 1, "query_mode": "posterior", "s_c": 1, "s_set": [1],
        },
        question=(
            r"In a baggage screening line, $5\%$ of bags contain a prohibited item. The X-ray scanner flags $90\%$ of bags "
            r"with a prohibited item, and falsely flags $12\%$ of clean bags. If a randomly selected bag is flagged, "
            r"what is the conditional probability that it actually contains a prohibited item?"
        ),
        answer_exact="15/53",
        compute_fn=lambda v=v8: v,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $A^* = 1$ denote a prohibited item ($p_1 = 0.05$) and $A^* = 2$ denote clean ($p_2 = 0.95$), "
            r"with flagging probabilities $q_1 = 0.90$ and $q_2 = 0.12$. We seek $\mathbb{P}(A^* = 1 \mid H_1 = 1)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By Bayes' Formula, $\mathbb{P}(A^* = 1 \mid H_1 = 1) = \frac{p_1 q_1}{p_1 q_1 + p_2 q_2}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"We have $p_1 q_1 = 0.05 \times 0.90 = 0.045$ and $p_2 q_2 = 0.95 \times 0.12 = 0.114$, "
            r"so $\mathbb{P}(H_1 = 1) = 0.045 + 0.114 = 0.159$."
            "\n"
            r"$$\mathbb{P}(A^* = 1 \mid H_1 = 1) = \frac{0.045}{0.159} = \frac{15}{53}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{15}{53}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v8)}."
        ),
    )

    return pb.build_list()


if __name__ == "__main__":
    rows = build()
    print(f"Built {len(rows)} valid records for S02-G03.")
