"""S08-G03: Absorbing Markov Chain Hitting, Absorption & Never-Entering Probabilities."""

from __future__ import annotations

from fractions import Fraction
import sys
from pathlib import Path

import numpy as np

ROOT = str(Path(__file__).resolve().parents[3])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from templates.author_lib import ProblemBuilder, fmt_p


def _absorbing_hit_prob(
    P: list[list[Fraction]],
    mu: list[Fraction],
    H: list[int],
    F: list[int],
) -> Fraction:
    K = len(P)
    H_set = set(H)
    F_set = set(F)
    U = [s for s in range(1, K + 1) if s not in H_set and s not in F_set]
    nU = len(U)
    if nU == 0:
        return sum((mu[h - 1] for h in H), Fraction(0))
    # Solve (I - Q) h_U = R_H * 1 using numpy, and verify exact Fraction via Gaussian elimination
    A = [[Fraction(1 if i == j else 0) - P[U[i] - 1][U[j] - 1] for j in range(nU)] for i in range(nU)]
    b = [sum((P[U[i] - 1][h - 1] for h in H), Fraction(0)) for i in range(nU)]
    # Exact Gaussian elimination on A x = b
    M = [A[i] + [b[i]] for i in range(nU)]
    for col in range(nU):
        piv = next(r for r in range(col, nU) if M[r][col] != 0)
        M[col], M[piv] = M[piv], M[col]
        pv = M[col][col]
        M[col] = [x / pv for x in M[col]]
        for r in range(nU):
            if r != col and M[r][col] != 0:
                fac = M[r][col]
                M[r] = [M[r][c] - fac * M[col][c] for c in range(nU + 1)]
    h_U = [M[i][nU] for i in range(nU)]
    ans = sum((mu[h - 1] for h in H), Fraction(0)) + sum(
        (mu[U[i] - 1] * h_U[i] for i in range(nU)), Fraction(0)
    )
    return ans


def build() -> list[dict]:
    pb = ProblemBuilder("S08-G03")

    # 1. Baseline: K=3, U={1}, H={3}, F={2}
    def _ans_1() -> float:
        P = [
            [Fraction(2, 5), Fraction(1, 5), Fraction(2, 5)],
            [Fraction(1, 2), Fraction(1, 2), Fraction(0)],
            [Fraction(0), Fraction(0), Fraction(1)],
        ]
        mu = [Fraction(1), Fraction(0), Fraction(0)]
        val = _absorbing_hit_prob(P, mu, [3], [2])
        assert val == Fraction(2, 3)
        return float(val)

    v1 = _ans_1()
    pb.add(
        1,
        bucket="baseline",
        mode_tags=["absorbing_hitting"],
        params={
            "num_states": 3,
            "trans_matrix": [
                [0.4, 0.2, 0.4],
                [0.5, 0.5, 0.0],
                [0.0, 0.0, 1.0],
            ],
            "mu": [1.0, 0.0, 0.0],
            "hit_states": [3],
            "forbid_states": [2],
        },
        question=(
            r"A software build pipeline transitions among Testing ($1$), Rollback ($2$), and Deployed ($3$) "
            r"according to the Markov transition matrix "
            r"$$P = \begin{pmatrix} 0.4 & 0.2 & 0.4 \\ 0.5 & 0.5 & 0.0 \\ 0.0 & 0.0 & 1.0 \end{pmatrix}.$$ "
            r"If a build starts in Testing (state $1$), what is the exact probability that it reaches "
            r"Deployed (state $3$) without ever entering Rollback (state $2$)?"
        ),
        answer_exact="2/3",
        compute_fn=_ans_1,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $\{X_n\}$ be the Markov chain on $S = \{1, 2, 3\}$ with $X_0 = 1$, target set $H = \{3\}$, "
            r"forbidden set $F = \{2\}$, and remaining set $U = \{1\}$. Let $\tau = \inf\{n \ge 0 : X_n \in H \cup F\}$. "
            r"We seek $h_1 = \mathbb{P}(X_\tau \in H \mid X_0 = 1)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By first-step analysis, $h_3 = 1$, $h_2 = 0$, and $h_1 = P_{11} h_1 + P_{12} h_2 + P_{13} h_3$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Substituting $P_{11} = 0.4$, $P_{12} = 0.2$, $P_{13} = 0.4$:"
            "\n"
            r"$$h_1 = 0.4 h_1 + 0.2(0) + 0.4(1) \implies 0.6 h_1 = 0.4 \implies h_1 = \frac{2}{3}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{2}{3}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v1)}."
        ),
    )

    # 2. Edge mode: K=4, 2 transient states U={2, 3}, mixed initial distribution
    def _ans_2() -> float:
        P = [
            [Fraction(1), Fraction(0), Fraction(0), Fraction(0)],
            [Fraction(2, 5), Fraction(1, 5), Fraction(2, 5), Fraction(0)],
            [Fraction(0), Fraction(3, 10), Fraction(1, 5), Fraction(1, 2)],
            [Fraction(0), Fraction(0), Fraction(0), Fraction(1)],
        ]
        mu = [Fraction(0), Fraction(2, 5), Fraction(3, 5), Fraction(0)]
        val = _absorbing_hit_prob(P, mu, [4], [1])
        # Verify: 0.8 h_2 - 0.4 h_3 = 0 => h_2 = 0.5 h_3
        # -0.3 h_2 + 0.8 h_3 = 0.5 => (0.8 - 0.15) h_3 = 0.5 => 0.65 h_3 = 0.5 => h_3 = 10/13, h_2 = 5/13
        # mu . h = 0.4*(5/13) + 0.6*(10/13) = 8/13
        assert val == Fraction(8, 13)
        return float(val)

    v2 = _ans_2()
    pb.add(
        2,
        bucket="edge_mode",
        mode_tags=["absorbing_hitting", "multi_transient"],
        params={
            "num_states": 4,
            "trans_matrix": [
                [1.0, 0.0, 0.0, 0.0],
                [0.4, 0.2, 0.4, 0.0],
                [0.0, 0.3, 0.2, 0.5],
                [0.0, 0.0, 0.0, 1.0],
            ],
            "mu": [0.0, 0.4, 0.6, 0.0],
            "hit_states": [4],
            "forbid_states": [1],
        },
        question=(
            r"A borrower's credit rating moves among Default ($1$), Subprime ($2$), Prime ($3$), and Paid-Off ($4$) "
            r"with transition matrix "
            r"$$P = \begin{pmatrix} 1 & 0 & 0 & 0 \\ 0.4 & 0.2 & 0.4 & 0 \\ 0 & 0.3 & 0.2 & 0.5 \\ 0 & 0 & 0 & 1 \end{pmatrix}.$$ "
            r"A loan portfolio starts with $40\%$ of loans in Subprime ($2$) and $60\%$ in Prime ($3$), i.e., "
            r"$\vec{\mu} = (0, 0.4, 0.6, 0)$. What is the exact probability that a randomly selected loan "
            r"is absorbed into Paid-Off ($4$) before Default ($1$)?"
        ),
        answer_exact="8/13",
        compute_fn=_ans_2,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Here $H = \{4\}$, $F = \{1\}$, $U = \{2, 3\}$, and $\vec{\mu} = (0, 0.4, 0.6, 0)$. "
            r"Let $h_i = \mathbb{P}(X_\tau \in H \mid X_0 = i)$. We seek $0.4 h_2 + 0.6 h_3$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By first-step analysis, $(I - Q) h_U = R_H \mathbf{1}$ with $Q = P_{U,U}$ and $R_H = P_{U,H}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"The system is:"
            "\n"
            r"$$h_2 = 0.2 h_2 + 0.4 h_3 \implies 0.8 h_2 = 0.4 h_3 \implies h_2 = \frac{1}{2} h_3,$$"
            "\n"
            r"$$h_3 = 0.3 h_2 + 0.2 h_3 + 0.5(1) \implies 0.8 h_3 - 0.3 h_2 = 0.5.$$"
            "\n"
            r"Substituting $h_2 = \frac{1}{2} h_3$ gives $0.65 h_3 = 0.5 \implies h_3 = \frac{10}{13}$ and $h_2 = \frac{5}{13}$. "
            r"Averaging over $\vec{\mu}$:"
            "\n"
            r"$$\mathbb{P}(X_\tau = 4) = 0.4\left(\frac{5}{13}\right) + 0.6\left(\frac{10}{13}\right) = \frac{2 + 6}{13} = \frac{8}{13}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{8}{13}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v2)}."
        ),
    )

    # 3. Trap: self_loop_ignoring (transient states with heavy self-loops and return transitions)
    def _ans_3() -> float:
        P = [
            [Fraction(3, 5), Fraction(1, 5), Fraction(1, 5), Fraction(0)],
            [Fraction(1, 2), Fraction(1, 5), Fraction(0), Fraction(3, 10)],
            [Fraction(0), Fraction(0), Fraction(1), Fraction(0)],
            [Fraction(0), Fraction(0), Fraction(0), Fraction(1)],
        ]
        mu = [Fraction(1), Fraction(0), Fraction(0), Fraction(0)]
        val = _absorbing_hit_prob(P, mu, [3], [4])
        # 0.4 h_1 - 0.2 h_2 = 0.2 => 2 h_1 - h_2 = 1 => h_2 = 2 h_1 - 1
        # -0.5 h_1 + 0.8 h_2 = 0 => 0.8(2 h_1 - 1) = 0.5 h_1 => 1.1 h_1 = 0.8 => h_1 = 8/11
        assert val == Fraction(8, 11)
        return float(val)

    v3 = _ans_3()
    pb.add(
        3,
        bucket="trap",
        trap_tag="self_loop_ignoring",
        mode_tags=["absorbing_hitting"],
        params={
            "num_states": 4,
            "trans_matrix": [
                [0.6, 0.2, 0.2, 0.0],
                [0.5, 0.2, 0.0, 0.3],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            "mu": [1.0, 0.0, 0.0, 0.0],
            "hit_states": [3],
            "forbid_states": [4],
        },
        question=(
            r"A patient in a clinical trial moves among Observation ($1$), Intensive Care ($2$), Discharged ($3$), "
            r"and Critical Failure ($4$) with transition matrix "
            r"$$P = \begin{pmatrix} 0.6 & 0.2 & 0.2 & 0 \\ 0.5 & 0.2 & 0 & 0.3 \\ 0 & 0 & 1 & 0 \\ 0 & 0 & 0 & 1 \end{pmatrix}.$$ "
            r"Starting in Observation ($1$), what is the exact probability that the patient is Discharged ($3$) "
            r"before ever reaching Critical Failure ($4$)?"
        ),
        answer_exact="8/11",
        compute_fn=_ans_3,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Here $H = \{3\}$, $F = \{4\}$, $U = \{1, 2\}$, and $X_0 = 1$. We seek $h_1 = \mathbb{P}(X_\tau \in H \mid X_0 = 1)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By first-step analysis, $(I - Q) h_U = R_H \mathbf{1}$ with $h_3 = 1$ and $h_4 = 0$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Writing the equations for $h_1$ and $h_2$:"
            "\n"
            r"$$h_1 = 0.6 h_1 + 0.2 h_2 + 0.2(1) \implies 0.4 h_1 - 0.2 h_2 = 0.2 \implies h_2 = 2 h_1 - 1,$$"
            "\n"
            r"$$h_2 = 0.5 h_1 + 0.2 h_2 + 0.3(0) \implies 0.8 h_2 = 0.5 h_1.$$"
            "\n"
            r"Substituting $h_2 = 2 h_1 - 1$ gives $0.8(2 h_1 - 1) = 0.5 h_1 \implies 1.1 h_1 = 0.8 \implies h_1 = \frac{8}{11}$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{8}{11}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v3)}."
        ),
    )

    # 4. Trap: non_absorbing_hitting_confusion (forbid_states=[2] is NOT absorbing in P!)
    def _ans_4() -> float:
        P = [
            [Fraction(3, 10), Fraction(1, 5), Fraction(2, 5), Fraction(1, 10)],
            [Fraction(2, 5), Fraction(1, 5), Fraction(2, 5), Fraction(0)],
            [Fraction(1, 5), Fraction(1, 10), Fraction(2, 5), Fraction(3, 10)],
            [Fraction(0), Fraction(0), Fraction(0), Fraction(1)],
        ]
        mu = [Fraction(1), Fraction(0), Fraction(0), Fraction(0)]
        val = _absorbing_hit_prob(P, mu, [4], [2])
        # U = {1, 3}, H = {4}, F = {2}
        # 0.7 h_1 - 0.4 h_3 = 0.1
        # -0.2 h_1 + 0.6 h_3 = 0.3 => h_1 = 3 h_3 - 1.5
        # 0.7(3 h_3 - 1.5) - 0.4 h_3 = 0.1 => 1.7 h_3 = 1.15 => h_3 = 23/34
        # h_1 = 69/34 - 51/34 = 18/34 = 9/17
        assert val == Fraction(9, 17)
        return float(val)

    v4 = _ans_4()
    pb.add(
        4,
        bucket="trap",
        trap_tag="non_absorbing_hitting_confusion",
        mode_tags=["absorbing_hitting"],
        params={
            "num_states": 4,
            "trans_matrix": [
                [0.3, 0.2, 0.4, 0.1],
                [0.4, 0.2, 0.4, 0.0],
                [0.2, 0.1, 0.4, 0.3],
                [0.0, 0.0, 0.0, 1.0],
            ],
            "mu": [1.0, 0.0, 0.0, 0.0],
            "hit_states": [4],
            "forbid_states": [2],
        },
        question=(
            r"A factory robot moves among Stations $\{1, 2, 3, 4\}$ with transition matrix "
            r"$$P = \begin{pmatrix} 0.3 & 0.2 & 0.4 & 0.1 \\ 0.4 & 0.2 & 0.4 & 0 \\ 0.2 & 0.1 & 0.4 & 0.3 \\ 0 & 0 & 0 & 1 \end{pmatrix}.$$ "
            r"Although Station $2$ is not an absorbing state in $P$, we want the robot to avoid it completely. "
            r"Starting at Station $1$, what is the exact probability that the robot reaches Station $4$ "
            r"before ever visiting Station $2$?"
        ),
        answer_exact="9/17",
        compute_fn=_ans_4,
        working=(
            "**1. Setup & Random Variables**\n"
            r"We stop at $\tau = \inf\{n \ge 0 : X_n \in \{2, 4\}\}$ with $H = \{4\}$, $F = \{2\}$, and $U = \{1, 3\}$. "
            r"Even though state $2$ is not absorbing in $P$, entering $2$ triggers failure, so $h_2 = 0$ and $h_4 = 1$. "
            r"We seek $h_1 = \mathbb{P}(X_\tau = 4 \mid X_0 = 1)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By first-step analysis on $U = \{1, 3\}$, $(I - P_{U,U}) h_U = P_{U,H} \mathbf{1}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"The equations for $h_1$ and $h_3$ are:"
            "\n"
            r"$$h_1 = 0.3 h_1 + 0.4 h_3 + 0.1 \implies 0.7 h_1 - 0.4 h_3 = 0.1,$$"
            "\n"
            r"$$h_3 = 0.2 h_1 + 0.4 h_3 + 0.3 \implies 0.6 h_3 - 0.2 h_1 = 0.3 \implies h_1 = 3 h_3 - 1.5.$$"
            "\n"
            r"Substituting gives $0.7(3 h_3 - 1.5) - 0.4 h_3 = 0.1 \implies 1.7 h_3 = 1.15 \implies h_3 = \frac{23}{34}$, "
            r"and therefore $h_1 = 3\left(\frac{23}{34}\right) - \frac{3}{2} = \frac{69 - 51}{34} = \frac{18}{34} = \frac{9}{17}$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{9}{17}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v4)}."
        ),
    )

    # 5. Twin of 001: K=3, U={1}, H={3}, F={2}
    def _ans_5() -> float:
        P = [
            [Fraction(1, 4), Fraction(3, 10), Fraction(9, 20)],
            [Fraction(3, 5), Fraction(2, 5), Fraction(0)],
            [Fraction(0), Fraction(0), Fraction(1)],
        ]
        mu = [Fraction(1), Fraction(0), Fraction(0)]
        val = _absorbing_hit_prob(P, mu, [3], [2])
        # 0.75 h_1 = 0.45 => h_1 = 45/75 = 3/5
        assert val == Fraction(3, 5)
        return float(val)

    v5 = _ans_5()
    pb.add(
        5,
        bucket="twin",
        twin_of="S08-G03-001",
        mode_tags=["absorbing_hitting"],
        params={
            "num_states": 3,
            "trans_matrix": [
                [0.25, 0.30, 0.45],
                [0.60, 0.40, 0.00],
                [0.00, 0.00, 1.00],
            ],
            "mu": [1.0, 0.0, 0.0],
            "hit_states": [3],
            "forbid_states": [2],
        },
        question=(
            r"An insurance claim moves among Under Review ($1$), Escalated Audit ($2$), and Approved ($3$) "
            r"according to the Markov transition matrix "
            r"$$P = \begin{pmatrix} 0.25 & 0.30 & 0.45 \\ 0.60 & 0.40 & 0.00 \\ 0.00 & 0.00 & 1.00 \end{pmatrix}.$$ "
            r"If a claim starts Under Review (state $1$), what is the exact probability that it is Approved "
            r"(state $3$) without ever entering Escalated Audit (state $2$)?"
        ),
        answer_exact="3/5",
        compute_fn=_ans_5,
        working=(
            "**1. Setup & Random Variables**\n"
            r"We set $H = \{3\}$, $F = \{2\}$, $U = \{1\}$, and $X_0 = 1$. Let $\tau = \inf\{n \ge 0 : X_n \in H \cup F\}$. "
            r"We seek $h_1 = \mathbb{P}(X_\tau = 3 \mid X_0 = 1)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By first-step analysis, $h_3 = 1$, $h_2 = 0$, and $h_1 = P_{11} h_1 + P_{12} h_2 + P_{13} h_3$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Substituting $P_{11} = 0.25$ and $P_{13} = 0.45$:"
            "\n"
            r"$$h_1 = 0.25 h_1 + 0.45(1) \implies 0.75 h_1 = 0.45 \implies h_1 = \frac{45}{75} = \frac{3}{5}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{3}{5}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v5)}."
        ),
    )

    return pb.build_list()


if __name__ == "__main__":
    rows = build()
    print(f"Built {len(rows)} valid records for S08-G03.")
