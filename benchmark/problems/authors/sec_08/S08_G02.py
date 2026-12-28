"""S08-G02: Multi-Step Markov Chain Path-Subset, State-Avoidance & Markov-Property Queries."""

from __future__ import annotations

from fractions import Fraction
import sys
from pathlib import Path

ROOT = str(Path(__file__).resolve().parents[3])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from templates.author_lib import ProblemBuilder, fmt_p


def _path_prob(nu: list[Fraction], P: list[list[Fraction]], b_seq: list[list[int]]) -> Fraction:
    K = len(nu)
    cur = list(nu)
    for mask in b_seq:
        nxt = [Fraction(0) for _ in range(K)]
        for i in range(K):
            if cur[i] == 0:
                continue
            for j in range(K):
                if mask[j] == 1:
                    nxt[j] += cur[i] * P[i][j]
        cur = nxt
    return sum(cur, Fraction(0))


def build() -> list[dict]:
    pb = ProblemBuilder("S08-G02")

    # 1. Baseline: initial_subset, K=3, n_0=0, m=2
    def _ans_1() -> float:
        P = [
            [Fraction(1, 2), Fraction(3, 10), Fraction(1, 5)],
            [Fraction(2, 5), Fraction(2, 5), Fraction(1, 5)],
            [Fraction(1, 10), Fraction(3, 10), Fraction(3, 5)],
        ]
        # mu_0 = [0.4, 0.4, 0.2], b_0 = [1, 2] -> nu = [0.5, 0.5, 0]
        nu = [Fraction(1, 2), Fraction(1, 2), Fraction(0)]
        b_seq = [[1, 1, 0], [1, 1, 0]]
        val = _path_prob(nu, P, b_seq)
        # Step 1: [0.5*(0.5)+0.5*(0.4), 0.5*(0.3)+0.5*(0.4), 0] = [0.45, 0.35, 0]
        # Step 2 sum: 0.45*(0.8) + 0.35*(0.8) = 0.80 * 0.80 = 0.64
        assert val == Fraction(16, 25)
        return float(val)

    v1 = _ans_1()
    pb.add(
        1,
        bucket="baseline",
        mode_tags=["initial_subset"],
        params={
            "num_states": 3,
            "trans_matrix": [
                [0.5, 0.3, 0.2],
                [0.4, 0.4, 0.2],
                [0.1, 0.3, 0.6],
            ],
            "mu_0": [0.4, 0.4, 0.2],
            "n_0": 0,
            "cond_mode": "initial_subset",
            "b_0": [1, 2],
            "m": 2,
            "b_seq": [[1, 1, 0], [1, 1, 0]],
        },
        question=(
            r"A delivery fleet's daily demand tier follows a Markov chain $\{X_n : n \ge 0\}$ on $\{1, 2, 3\}$ "
            r"(1: Light, 2: Moderate, 3: Surge) with initial distribution $\vec{\mu}_0 = (0.4, 0.4, 0.2)$ and "
            r"transition matrix "
            r"$$P = \begin{pmatrix} 0.5 & 0.3 & 0.2 \\ 0.4 & 0.4 & 0.2 \\ 0.1 & 0.3 & 0.6 \end{pmatrix}.$$ "
            r"Given that day $0$ is not a Surge day ($X_0 \in \{1, 2\}$), what is the exact conditional "
            r"probability that neither day $1$ nor day $2$ is a Surge day ($X_1 \in \{1, 2\}$ and $X_2 \in \{1, 2\}$)?"
        ),
        answer_exact="16/25",
        compute_fn=_ans_1,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $\{X_n\}$ be the Markov chain on $S = \{1, 2, 3\}$ with $\vec{\mu}_0 = (0.4, 0.4, 0.2)$ and "
            r"conditioning event $C = \{X_0 \in \{1, 2\}\}$. We seek $\mathbb{P}(X_1 \in \{1, 2\}, X_2 \in \{1, 2\} \mid X_0 \in \{1, 2\})$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"First normalize $\vec{\mu}_0$ onto $B_0 = \{1, 2\}$ to get $\vec{\nu}$, then propagate through "
            r"the sub-stochastic matrix $P D_B$ where $D_B = \mathrm{diag}(1, 1, 0)$: $\mathbb{P}(E \mid C) = \vec{\nu}(P D_B)^2 \mathbf{1}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Conditioning on $X_0 \in \{1, 2\}$ gives $\vec{\nu} = \left(\frac{0.4}{0.8}, \frac{0.4}{0.8}, 0\right) = (0.5, 0.5, 0)$.\n"
            r"After step 1 restricted to $\{1, 2\}$: $\vec{\nu} P D_B = (0.5(0.5)+0.5(0.4),\, 0.5(0.3)+0.5(0.4),\, 0) = (0.45, 0.35, 0)$.\n"
            r"From both state $1$ and state $2$, the probability of staying in $\{1, 2\}$ at the next step is $0.8$, so "
            r"$\vec{\nu}(P D_B)^2 \mathbf{1} = (0.45 + 0.35)(0.8) = 0.80 \times 0.80 = 0.64 = \frac{16}{25}$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{16}{25}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v1)}."
        ),
    )

    # 2. Edge mode: fixed_history, K=3, n_0=2, m=3, time-varying b_seq
    def _ans_2() -> float:
        P = [
            [Fraction(1, 5), Fraction(1, 2), Fraction(3, 10)],
            [Fraction(2, 5), Fraction(1, 5), Fraction(2, 5)],
            [Fraction(3, 10), Fraction(3, 10), Fraction(2, 5)],
        ]
        # hist = [1, 3, 2], so X_2 = 2
        nu = [Fraction(0), Fraction(1), Fraction(0)]
        b_seq = [[1, 0, 1], [0, 1, 1], [1, 1, 0]]
        val = _path_prob(nu, P, b_seq)
        return float(val)

    v2 = _ans_2()
    pb.add(
        2,
        bucket="edge_mode",
        mode_tags=["fixed_history"],
        params={
            "num_states": 3,
            "trans_matrix": [
                [0.2, 0.5, 0.3],
                [0.4, 0.2, 0.4],
                [0.3, 0.3, 0.4],
            ],
            "mu_0": [0.4, 0.3, 0.3],
            "n_0": 2,
            "cond_mode": "fixed_history",
            "hist": [1, 3, 2],
            "m": 3,
            "b_seq": [[1, 0, 1], [0, 1, 1], [1, 1, 0]],
        },
        question=(
            r"A technician's daily assignment follows a Markov chain $\{X_n : n \ge 0\}$ on stations $\{1, 2, 3\}$ "
            r"with initial distribution $\vec{\mu}_0 = (0.4, 0.3, 0.3)$ and transition matrix "
            r"$$P = \begin{pmatrix} 0.2 & 0.5 & 0.3 \\ 0.4 & 0.2 & 0.4 \\ 0.3 & 0.3 & 0.4 \end{pmatrix}.$$ "
            r"Given the observed history $X_0 = 1, X_1 = 3, X_2 = 2$, what is the exact conditional probability "
            r"that $X_3 \in \{1, 3\}$, $X_4 \in \{2, 3\}$, and $X_5 \in \{1, 2\}$?"
        ),
        answer_exact="9/25",
        compute_fn=_ans_2,
        working=(
            "**1. Setup & Random Variables**\n"
            r"We condition on $C = \{X_0 = 1, X_1 = 3, X_2 = 2\}$ and seek "
            r"$\mathbb{P}(X_3 \in \{1, 3\}, X_4 \in \{2, 3\}, X_5 \in \{1, 2\} \mid C)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By the Markov property, given $X_2 = 2$, $(X_0, X_1)$ is irrelevant, so $\vec{\nu} = (0, 1, 0)$. "
            r"We compute $\vec{\nu} (P D_{B_1})(P D_{B_2})(P D_{B_3}) \mathbf{1}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Step 1 ($B_1 = \{1, 3\}$): from state $2$, $\vec{v}_1 = (0.4, 0, 0.4)$.\n"
            r"Step 2 ($B_2 = \{2, 3\}$): $\vec{v}_2 = (0,\, 0.4(0.5)+0.4(0.3),\, 0.4(0.3)+0.4(0.4)) = (0, 0.32, 0.28)$.\n"
            r"Step 3 ($B_3 = \{1, 2\}$): $\vec{v}_3 \cdot \mathbf{1} = 0.32(0.4+0.2) + 0.28(0.3+0.3) = 0.32(0.6) + 0.28(0.6) = 0.36 = \frac{9}{25}$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{9}{25}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v2)}."
        ),
    )

    # 3. Trap: markov_irrelevant_history (long streak in state 2)
    def _ans_3() -> float:
        P = [
            [Fraction(1, 5), Fraction(1, 2), Fraction(3, 10)],
            [Fraction(2, 5), Fraction(1, 2), Fraction(1, 10)],
            [Fraction(3, 10), Fraction(1, 2), Fraction(1, 5)],
        ]
        nu = [Fraction(0), Fraction(1), Fraction(0)]
        b_seq = [[1, 0, 1], [1, 0, 1]]
        val = _path_prob(nu, P, b_seq)
        # Step 1: [0.4, 0, 0.1]
        # Step 2: 0.4*(0.2+0.3) + 0.1*(0.3+0.2) = 0.4*0.5 + 0.1*0.5 = 0.25
        assert val == Fraction(1, 4)
        return float(val)

    v3 = _ans_3()
    pb.add(
        3,
        bucket="trap",
        trap_tag="markov_irrelevant_history",
        mode_tags=["fixed_history"],
        params={
            "num_states": 3,
            "trans_matrix": [
                [0.2, 0.5, 0.3],
                [0.4, 0.5, 0.1],
                [0.3, 0.5, 0.2],
            ],
            "mu_0": [0.2, 0.6, 0.2],
            "n_0": 3,
            "cond_mode": "fixed_history",
            "hist": [2, 2, 2, 2],
            "m": 2,
            "b_seq": [[1, 0, 1], [1, 0, 1]],
        },
        question=(
            r"A commuter chooses daily transport among Drive ($1$), Train ($2$), and Bike ($3$) as a Markov chain "
            r"$\{X_n : n \ge 0\}$ with $\vec{\mu}_0 = (0.2, 0.6, 0.2)$ and transition matrix "
            r"$$P = \begin{pmatrix} 0.2 & 0.5 & 0.3 \\ 0.4 & 0.5 & 0.1 \\ 0.3 & 0.5 & 0.2 \end{pmatrix}.$$ "
            r"Given that the commuter took the Train for $4$ consecutive days ($X_0 = X_1 = X_2 = X_3 = 2$), "
            r"what is the exact conditional probability that they do NOT take the Train on either day $4$ or day $5$ "
            r"($X_4 \in \{1, 3\}$ and $X_5 \in \{1, 3\}$)?"
        ),
        answer_exact="1/4",
        compute_fn=_ans_3,
        working=(
            "**1. Setup & Random Variables**\n"
            r"We condition on $C = \{X_0 = 2, X_1 = 2, X_2 = 2, X_3 = 2\}$ and seek "
            r"$\mathbb{P}(X_4 \in \{1, 3\}, X_5 \in \{1, 3\} \mid C)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By the Markov property, conditioning on the present state $X_3 = 2$ renders the earlier streak "
            r"$(X_0, X_1, X_2)$ completely irrelevant. Thus $\vec{\nu} = (0, 1, 0)$ and we compute "
            r"$\vec{\nu} (P D_{\{1,3\}})^2 \mathbf{1}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"At step 4, from state $2$, the allowed mass in $\{1, 3\}$ is $(0.4, 0, 0.1)$.\n"
            r"At step 5, from state $1$ the probability of $\{1, 3\}$ is $0.2 + 0.3 = 0.5$, and from state $3$ "
            r"it is $0.3 + 0.2 = 0.5$. Thus:"
            "\n"
            r"$$\mathbb{P}(X_4 \in \{1, 3\}, X_5 \in \{1, 3\} \mid C) = 0.4(0.5) + 0.1(0.5) = 0.25 = \frac{1}{4}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{1}{4}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v3)}."
        ),
    )

    # 4. Trap: unnormalized_subset_conditioning
    def _ans_4() -> float:
        P = [
            [Fraction(1, 5), Fraction(1, 2), Fraction(3, 10)],
            [Fraction(3, 5), Fraction(1, 5), Fraction(1, 5)],
            [Fraction(1, 10), Fraction(3, 5), Fraction(3, 10)],
        ]
        # mu_0 = [0.2, 0.3, 0.5], b_0 = [1, 2] -> nu = [0.4, 0.6, 0.0]
        nu = [Fraction(2, 5), Fraction(3, 5), Fraction(0)]
        b_seq = [[0, 1, 1], [1, 0, 1]]
        val = _path_prob(nu, P, b_seq)
        # Step 1 ({2,3}): [0, 0.4*0.5+0.6*0.2, 0.4*0.3+0.6*0.2] = [0, 0.32, 0.24]
        # Step 2 ({1,3}): 0.32*(0.6+0.2) + 0.24*(0.1+0.3) = 0.32*0.8 + 0.24*0.4 = 0.256 + 0.096 = 0.352
        assert val == Fraction(44, 125)
        return float(val)

    v4 = _ans_4()
    pb.add(
        4,
        bucket="trap",
        trap_tag="unnormalized_subset_conditioning",
        mode_tags=["initial_subset"],
        params={
            "num_states": 3,
            "trans_matrix": [
                [0.2, 0.5, 0.3],
                [0.6, 0.2, 0.2],
                [0.1, 0.6, 0.3],
            ],
            "mu_0": [0.2, 0.3, 0.5],
            "n_0": 0,
            "cond_mode": "initial_subset",
            "b_0": [1, 2],
            "m": 2,
            "b_seq": [[0, 1, 1], [1, 0, 1]],
        },
        question=(
            r"A machine's status $\{X_n : n \ge 0\}$ on $\{1, 2, 3\}$ has initial distribution $\vec{\mu}_0 = (0.2, 0.3, 0.5)$ "
            r"and transition matrix "
            r"$$P = \begin{pmatrix} 0.2 & 0.5 & 0.3 \\ 0.6 & 0.2 & 0.2 \\ 0.1 & 0.6 & 0.3 \end{pmatrix}.$$ "
            r"Given that $X_0 \in \{1, 2\}$, what is the exact conditional probability that $X_1 \in \{2, 3\}$ and "
            r"$X_2 \in \{1, 3\}$?"
        ),
        answer_exact="44/125",
        compute_fn=_ans_4,
        working=(
            "**1. Setup & Random Variables**\n"
            r"We condition on $C = \{X_0 \in \{1, 2\}\}$ (note $\mathbb{P}(C) = 0.2 + 0.3 = 0.5$) and seek "
            r"$\mathbb{P}(X_1 \in \{2, 3\}, X_2 \in \{1, 3\} \mid C)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By Bayes' rule, the conditional initial distribution is $\nu_i = \frac{\mu_{0,i}\mathbf{1}_{\{i \in B_0\}}}{\sum_{r \in B_0}\mu_{0,r}}$. "
            r"Then $\mathbb{P}(E \mid C) = \vec{\nu} (P D_{\{2,3\}})(P D_{\{1,3\}}) \mathbf{1}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Normalizing $\vec{\mu}_0$ on $\{1, 2\}$ gives $\vec{\nu} = \left(\frac{0.2}{0.5}, \frac{0.3}{0.5}, 0\right) = (0.4, 0.6, 0)$.\n"
            r"Step 1 ($B_1 = \{2, 3\}$): $\vec{v}_1 = (0,\, 0.4(0.5)+0.6(0.2),\, 0.4(0.3)+0.6(0.2)) = (0, 0.32, 0.24)$.\n"
            r"Step 2 ($B_2 = \{1, 3\}$): from state $2$, $\mathbb{P}(X_2 \in \{1, 3\} \mid X_1 = 2) = 0.6 + 0.2 = 0.8$; "
            r"from state $3$, $\mathbb{P}(X_2 \in \{1, 3\} \mid X_1 = 3) = 0.1 + 0.3 = 0.4$. Thus:"
            "\n"
            r"$$\mathbb{P}(E \mid C) = 0.32(0.8) + 0.24(0.4) = 0.256 + 0.096 = 0.352 = \frac{44}{125}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{44}{125}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v4)}."
        ),
    )

    # 5. Twin of 001: initial_subset, K=3, n_0=0, m=2
    def _ans_5() -> float:
        P = [
            [Fraction(3, 10), Fraction(2, 5), Fraction(3, 10)],
            [Fraction(1, 5), Fraction(1, 2), Fraction(3, 10)],
            [Fraction(2, 5), Fraction(1, 5), Fraction(2, 5)],
        ]
        # mu_0 = [0.3, 0.1, 0.6], b_0 = [1, 3] -> nu = [1/3, 0, 2/3]
        nu = [Fraction(1, 3), Fraction(0), Fraction(2, 3)]
        b_seq = [[1, 0, 1], [1, 0, 1]]
        val = _path_prob(nu, P, b_seq)
        return float(val)

    v5 = _ans_5()
    pb.add(
        5,
        bucket="twin",
        twin_of="S08-G02-001",
        mode_tags=["initial_subset"],
        params={
            "num_states": 3,
            "trans_matrix": [
                [0.3, 0.4, 0.3],
                [0.2, 0.5, 0.3],
                [0.4, 0.2, 0.4],
            ],
            "mu_0": [0.3, 0.1, 0.6],
            "n_0": 0,
            "cond_mode": "initial_subset",
            "b_0": [1, 3],
            "m": 2,
            "b_seq": [[1, 0, 1], [1, 0, 1]],
        },
        question=(
            r"A vacationer's daily activity follows a Markov chain $\{X_n : n \ge 0\}$ on $\{1, 2, 3\}$ "
            r"(1: Hiking, 2: Surfing, 3: Cycling) with initial distribution $\vec{\mu}_0 = (0.3, 0.1, 0.6)$ and "
            r"transition matrix "
            r"$$P = \begin{pmatrix} 0.3 & 0.4 & 0.3 \\ 0.2 & 0.5 & 0.3 \\ 0.4 & 0.2 & 0.4 \end{pmatrix}.$$ "
            r"Given that the vacationer does NOT surf on day $0$ ($X_0 \in \{1, 3\}$), what is the exact "
            r"conditional probability that they do not surf on day $1$ or day $2$ ($X_1 \in \{1, 3\}$ and $X_2 \in \{1, 3\}$)?"
        ),
        answer_exact="77/150",
        compute_fn=_ans_5,
        working=(
            "**1. Setup & Random Variables**\n"
            r"We condition on $C = \{X_0 \in \{1, 3\}\}$ and seek $\mathbb{P}(X_1 \in \{1, 3\}, X_2 \in \{1, 3\} \mid C)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Normalize $\vec{\mu}_0$ on $B_0 = \{1, 3\}$ to get $\vec{\nu}$, then compute $\vec{\nu} (P D_{\{1,3\}})^2 \mathbf{1}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Normalizing gives $\vec{\nu} = \left(\frac{0.3}{0.9}, 0, \frac{0.6}{0.9}\right) = \left(\frac{1}{3}, 0, \frac{2}{3}\right)$.\n"
            r"Step 1 ($B_1 = \{1, 3\}$): $\vec{v}_1 = \left(\frac{1}{3}(0.3)+\frac{2}{3}(0.4),\, 0,\, \frac{1}{3}(0.3)+\frac{2}{3}(0.4)\right) = \left(\frac{11}{30}, 0, \frac{11}{30}\right)$.\n"
            r"Step 2 ($B_2 = \{1, 3\}$): from state $1$, $\mathbb{P}(X_2 \in \{1, 3\} \mid X_1 = 1) = 0.6$; from state $3$, "
            r"$\mathbb{P}(X_2 \in \{1, 3\} \mid X_1 = 3) = 0.8$. Thus:"
            "\n"
            r"$$\mathbb{P}(E \mid C) = \frac{11}{30}(0.6) + \frac{11}{30}(0.8) = \frac{11}{30}(1.4) = \frac{77}{150}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{77}{150}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v5)}."
        ),
    )

    return pb.build_list()


if __name__ == "__main__":
    rows = build()
    print(f"Built {len(rows)} valid records for S08-G02.")
