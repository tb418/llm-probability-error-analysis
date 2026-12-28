"""S02-G08: Competing Mutually Exclusive Events in Repeated Independent Trials ('A Before B')."""

from __future__ import annotations

from fractions import Fraction
import sys
from pathlib import Path

ROOT = str(Path(__file__).resolve().parents[3])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from templates.author_lib import ProblemBuilder, fmt_p


def _solve_g08(
    p: list[Fraction], i_star: int, t_max: int | None, cond_finish: str
) -> Fraction:
    s_p = sum(p, Fraction(0, 1))
    assert s_p <= 1
    p_star = p[i_star - 1]
    if t_max is None:
        assert cond_finish == "unconditional"
        ans = p_star / s_p
    else:
        p_term = 1 - ((1 - s_p) ** t_max)
        assert p_term >= Fraction(3, 100), f"P(T <= T_max)={float(p_term)} < 0.03"
        if cond_finish == "unconditional":
            ans = (p_star / s_p) * p_term
        elif cond_finish == "within_horizon":
            ans = p_star / s_p
        else:
            raise ValueError(cond_finish)
    assert Fraction(1, 100) <= ans <= Fraction(99, 100), f"ans={float(ans)} out of [0.01, 0.99]"
    return ans


def build() -> list[dict]:
    pb = ProblemBuilder("S02-G08")

    # 1. baseline: unconditional, infinite horizon
    ans1 = _solve_g08([Fraction(2, 10), Fraction(3, 10)], 1, None, "unconditional")
    assert ans1 == Fraction(2, 5)
    v1 = float(ans1)
    pb.add(
        1,
        bucket="baseline",
        mode_tags=["unconditional"],
        params={
            "k_events": 2, "p": [0.2, 0.3], "i_star": 1,
            "t_max": None, "cond_finish": "unconditional",
        },
        question=(
            r"An experiment is repeated independently until either mutually exclusive event $A_1$ (probability $0.2$ per trial) "
            r"or event $A_2$ (probability $0.3$ per trial) occurs (the remaining probability $0.5$ corresponds to a neutral outcome). "
            r"What is the probability that $A_1$ occurs before $A_2$?"
        ),
        answer_exact="2/5",
        compute_fn=lambda v=v1: v,
        working=(
            "**1. Setup & Random Variables**\n"
            r"On each independent trial, $A_1$ occurs with $p_1 = 0.2$, $A_2$ occurs with $p_2 = 0.3$, and neither occurs "
            r"with $p_0 = 1 - (0.2 + 0.3) = 0.5$. Let $T \ge 1$ be the first trial on which $A_1$ or $A_2$ occurs."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Summing the infinite geometric series over winning trials $t \ge 1$:"
            "\n"
            r"$$\mathbb{P}(A_1 \text{ before } A_2) = \sum_{t=1}^{\infty} p_0^{t-1} p_1 = \frac{p_1}{1 - p_0} = \frac{p_1}{p_1 + p_2}.$$"
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Substituting $p_1 = 0.2$ and $p_2 = 0.3$ gives"
            "\n"
            r"$$\mathbb{P}(A_1 \text{ before } A_2) = \frac{0.2}{0.2 + 0.3} = \frac{2}{5}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{2}{5}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v1)}."
        ),
    )

    # 2. edge_mode: within_horizon (K=3, T_max=4)
    ans2 = _solve_g08([Fraction(15, 100), Fraction(25, 100), Fraction(10, 100)], 2, 4, "within_horizon")
    assert ans2 == Fraction(1, 2)
    v2 = float(ans2)
    pb.add(
        2,
        bucket="edge_mode",
        mode_tags=["within_horizon"],
        params={
            "k_events": 3, "p": [0.15, 0.25, 0.1], "i_star": 2,
            "t_max": 4, "cond_finish": "within_horizon",
        },
        question=(
            r"In a weekly clinical monitoring protocol, each independent week results in one of three mutually exclusive "
            r"endpoints $A_1, A_2, A_3$ with probabilities $0.15, 0.25, 0.10$ respectively, or no endpoint ($0.50$). "
            r"Monitoring stops at the first week an endpoint occurs, or after $4$ weeks. Given that one of the three "
            r"endpoints occurs within the first $4$ weeks, what is the conditional probability that $A_2$ is the endpoint that occurs first?"
        ),
        answer_exact="1/2",
        compute_fn=lambda v=v2: v,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $S_p = 0.15 + 0.25 + 0.10 = 0.50$ and $p_0 = 0.50$. Let $T$ be the stopping week and $W \in \{1,2,3\}$ "
            r"be the winning endpoint. We seek $\mathbb{P}(W = 2 \mid T \le 4)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Since $\mathbb{P}(W = 2, T \le 4) = \frac{p_2}{S_p}(1 - p_0^4)$ and $\mathbb{P}(T \le 4) = 1 - p_0^4$, "
            r"the horizon factor $1 - p_0^4$ cancels:"
            "\n"
            r"$$\mathbb{P}(W = 2 \mid T \le 4) = \frac{p_2}{S_p}.$$"
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Substituting $p_2 = 0.25$ and $S_p = 0.50$ gives $\frac{0.25}{0.50} = \frac{1}{2}$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{1}{2}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v2)}."
        ),
    )

    # 3. trap: finite_horizon_non_termination (unconditional with finite T_max=3)
    ans3 = _solve_g08([Fraction(2, 10), Fraction(3, 10)], 1, 3, "unconditional")
    assert ans3 == Fraction(7, 20)
    v3 = float(ans3)
    pb.add(
        3,
        bucket="trap",
        trap_tag="finite_horizon_non_termination",
        mode_tags=["unconditional"],
        params={
            "k_events": 2, "p": [0.2, 0.3], "i_star": 1,
            "t_max": 3, "cond_finish": "unconditional",
        },
        question=(
            r"In a $3$-round game, each independent round ends in a win for Player $1$ ($p_1 = 0.2$), a win for Player $2$ "
            r"($p_2 = 0.3$), or a draw ($p_0 = 0.5$). The game stops as soon as either player wins a round, or after $3$ rounds "
            r"if all $3$ rounds are draws. What is the probability that Player $1$ wins the game within the $3$-round limit?"
        ),
        answer_exact="7/20",
        compute_fn=lambda v=v3: v,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $p_1 = 0.2$, $p_2 = 0.3$, $S_p = 0.5$, and $p_0 = 0.5$. We seek the unconditional probability "
            r"$\mathbb{P}(W = 1 \text{ and } T \le 3)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Summing over the $T_{\max} = 3$ rounds (not an infinite series!):"
            "\n"
            r"$$\mathbb{P}(W = 1, T \le 3) = \sum_{t=1}^3 p_0^{t-1} p_1 = \frac{p_1}{S_p}\left(1 - p_0^3\right).$$"
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Here $\frac{p_1}{S_p} = \frac{0.2}{0.5} = \frac{2}{5}$ and $1 - p_0^3 = 1 - 0.5^3 = \frac{7}{8}$, so "
            r"$\mathbb{P}(W = 1, T \le 3) = \frac{2}{5} \cdot \frac{7}{8} = \frac{14}{40} = \frac{7}{20}$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{7}{20}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v3)}."
        ),
    )

    # 4. trap: horizon_cancellation_invariance (within_horizon)
    ans4 = _solve_g08([Fraction(12, 100), Fraction(18, 100), Fraction(30, 100)], 1, 5, "within_horizon")
    assert ans4 == Fraction(1, 5)
    v4 = float(ans4)
    pb.add(
        4,
        bucket="trap",
        trap_tag="horizon_cancellation_invariance",
        mode_tags=["within_horizon"],
        params={
            "k_events": 3, "p": [0.12, 0.18, 0.3], "i_star": 1,
            "t_max": 5, "cond_finish": "within_horizon",
        },
        question=(
            r"Each independent quality-control test on a stream of parts triggers Fault $1$ ($p_1 = 0.12$), Fault $2$ ($p_2 = 0.18$), "
            r"Fault $3$ ($p_3 = 0.30$), or passes ($p_0 = 0.40$). Given that at least one fault occurs within the first $5$ tests, "
            r"what is the conditional probability that the first fault observed is Fault $1$?"
        ),
        answer_exact="1/5",
        compute_fn=lambda v=v4: v,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $S_p = 0.12 + 0.18 + 0.30 = 0.60$ and $p_0 = 0.40$. We seek $\mathbb{P}(W = 1 \mid T \le 5)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By Definition 2.1, $\mathbb{P}(W = 1 \mid T \le 5) = \frac{\frac{p_1}{S_p}(1 - p_0^5)}{1 - p_0^5} = \frac{p_1}{S_p}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"The horizon $T_{\max} = 5$ cancels, giving $\frac{0.12}{0.60} = \frac{1}{5}$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{1}{5}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v4)}."
        ),
    )

    # 5. twin of 001: unconditional, infinite horizon
    ans5 = _solve_g08([Fraction(15, 100), Fraction(20, 100), Fraction(25, 100)], 3, None, "unconditional")
    assert ans5 == Fraction(5, 12)
    v5 = float(ans5)
    pb.add(
        5,
        bucket="twin",
        twin_of="S02-G08-001",
        mode_tags=["unconditional"],
        params={
            "k_events": 3, "p": [0.15, 0.2, 0.25], "i_star": 3,
            "t_max": None, "cond_finish": "unconditional",
        },
        question=(
            r"Three players compete in an unbounded sequence of independent trivia rounds. In each round, Player $1$ "
            r"scores with probability $0.15$, Player $2$ scores with probability $0.20$, Player $3$ scores with probability $0.25$, "
            r"and nobody scores with probability $0.40$. What is the probability that Player $3$ is the first to score?"
        ),
        answer_exact="5/12",
        compute_fn=lambda v=v5: v,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $p = (0.15, 0.20, 0.25)$, $S_p = 0.60$, and $p_0 = 0.40$. We seek $\mathbb{P}(W = 3)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Summing the infinite geometric series over all rounds $t \ge 1$:"
            "\n"
            r"$$\mathbb{P}(W = 3) = \sum_{t=1}^{\infty} p_0^{t-1} p_3 = \frac{p_3}{p_1 + p_2 + p_3}.$$"
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Substituting $p_3 = 0.25$ and $S_p = 0.60$ gives $\frac{0.25}{0.60} = \frac{5}{12}$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{5}{12}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v5)}."
        ),
    )

    return pb.build_list()


if __name__ == "__main__":
    rows = build()
    print(f"Built {len(rows)} valid records for S02-G08.")
