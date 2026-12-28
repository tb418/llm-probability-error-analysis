"""S08-G04: Regular Markov Chain Stationary Distribution & Symmetric / PageRank Chains."""

from __future__ import annotations

from fractions import Fraction
import sys
from pathlib import Path

ROOT = str(Path(__file__).resolve().parents[3])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from templates.author_lib import ProblemBuilder, fmt_p


def _stationary_exact(P: list[list[Fraction]]) -> list[Fraction]:
    """Solve pi P = pi, sum(pi) = 1 exactly using Fraction Gaussian elimination."""
    K = len(P)
    # Equations: (P^T - I) pi = 0 for rows 0..K-2, and sum(pi) = 1 for row K-1
    M: list[list[Fraction]] = []
    for i in range(K - 1):
        row = [P[j][i] - (Fraction(1) if i == j else Fraction(0)) for j in range(K)] + [Fraction(0)]
        M.append(row)
    M.append([Fraction(1) for _ in range(K)] + [Fraction(1)])

    for col in range(K):
        piv = next(r for r in range(col, K) if M[r][col] != 0)
        M[col], M[piv] = M[piv], M[col]
        pv = M[col][col]
        M[col] = [x / pv for x in M[col]]
        for r in range(K):
            if r != col and M[r][col] != 0:
                fac = M[r][col]
                M[r] = [M[r][c] - fac * M[col][c] for c in range(K + 1)]
    return [M[i][K] for i in range(K)]


def build() -> list[dict]:
    pb = ProblemBuilder("S08-G04")

    # 1. Baseline: two_state, a=0.3, b=0.5, target_states=[2]
    def _ans_1() -> float:
        a = Fraction(3, 10)
        b = Fraction(1, 2)
        val = a / (a + b)
        assert val == Fraction(3, 8)
        return float(val)

    v1 = _ans_1()
    pb.add(
        1,
        bucket="baseline",
        mode_tags=["two_state"],
        params={
            "num_states": 2,
            "chain_type": "two_state",
            "a": 0.3,
            "b": 0.5,
            "target_states": [2],
        },
        question=(
            r"A city's daily weather is modeled as a two-state regular Markov chain on $\{1, 2\}$ "
            r"(1: Dry, 2: Wet) with transition probabilities $P_{12} = 0.3$ (Dry to Wet) and "
            r"$P_{21} = 0.5$ (Wet to Dry). In the long-run stationary distribution, what is the exact "
            r"probability that a randomly selected day is Wet (state $2$)?"
        ),
        answer_exact="3/8",
        compute_fn=_ans_1,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $\{X_n\}$ be a regular 2-state Markov chain on $S = \{1, 2\}$ with transition matrix "
            r"$P = \begin{pmatrix} 1 - a & a \\ b & 1 - b \end{pmatrix} = \begin{pmatrix} 0.7 & 0.3 \\ 0.5 & 0.5 \end{pmatrix}$. "
            r"We seek $\pi_2$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"For a regular 2-state chain, solving $\vec{\pi} P = \vec{\pi}$ with $\pi_1 + \pi_2 = 1$ gives "
            r"$\pi_1 = \frac{b}{a + b}$ and $\pi_2 = \frac{a}{a + b}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Substituting $a = 0.3$ and $b = 0.5$:"
            "\n"
            r"$$\pi_2 = \frac{0.3}{0.3 + 0.5} = \frac{0.3}{0.8} = \frac{3}{8}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{3}{8}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v1)}."
        ),
    )

    # 2. Edge mode: general 3x3 matrix
    def _ans_2() -> float:
        P = [
            [Fraction(2, 5), Fraction(2, 5), Fraction(1, 5)],
            [Fraction(3, 10), Fraction(2, 5), Fraction(3, 10)],
            [Fraction(1, 5), Fraction(3, 10), Fraction(1, 2)],
        ]
        pi = _stationary_exact(P)
        val = pi[0] + pi[1]
        # Check: 0.4 pi1 + 0.3 pi2 + 0.2 pi3 = pi1 => -0.6 pi1 + 0.3 pi2 + 0.2 pi3 = 0
        # 0.4 pi1 + 0.4 pi2 + 0.3 pi3 = pi2 => 0.4 pi1 - 0.6 pi2 + 0.3 pi3 = 0
        assert sum(pi) == Fraction(1)
        return float(val)

    v2 = _ans_2()
    pb.add(
        2,
        bucket="edge_mode",
        mode_tags=["general"],
        params={
            "num_states": 3,
            "chain_type": "general",
            "trans_matrix": [
                [0.4, 0.4, 0.2],
                [0.3, 0.4, 0.3],
                [0.2, 0.3, 0.5],
            ],
            "target_states": [1, 2],
        },
        question=(
            r"A streaming service's subscriber tier $\{X_n\}$ on $\{1, 2, 3\}$ (1: Basic, 2: Standard, 3: Premium) "
            r"evolves monthly as a regular Markov chain with transition matrix "
            r"$$P = \begin{pmatrix} 0.4 & 0.4 & 0.2 \\ 0.3 & 0.4 & 0.3 \\ 0.2 & 0.3 & 0.5 \end{pmatrix}.$$ "
            r"In the long-run stationary distribution $\vec{\pi}$, what is the exact probability $\pi_1 + \pi_2$ "
            r"that a subscriber is in Basic or Standard ($\{1, 2\}$)?"
        ),
        answer_exact="47/71",
        compute_fn=_ans_2,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $\vec{\pi} = (\pi_1, \pi_2, \pi_3)$ be the unique stationary distribution of $P$. "
            r"We seek $\pi(\{1, 2\}) = \pi_1 + \pi_2$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Solve the linear system $\vec{\pi} P = \vec{\pi}$ together with $\pi_1 + \pi_2 + \pi_3 = 1$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"The first two balance equations are:"
            "\n"
            r"$$-0.6 \pi_1 + 0.3 \pi_2 + 0.2 \pi_3 = 0, \qquad 0.4 \pi_1 - 0.6 \pi_2 + 0.3 \pi_3 = 0.$$"
            "\n"
            r"Using $\pi_3 = 1 - \pi_1 - \pi_2$ gives $-0.8\pi_1 + 0.1\pi_2 = -0.2$ and $0.1\pi_1 - 0.9\pi_2 = -0.3$. "
            r"Solving yields $\pi_1 = \frac{21}{71}$, $\pi_2 = \frac{26}{71}$, $\pi_3 = \frac{24}{71}$. "
            r"Therefore $\pi_1 + \pi_2 = \frac{21 + 26}{71} = \frac{47}{71}$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{47}{71}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v2)}."
        ),
    )

    # 3. Edge mode: symmetric_N, K=5, alpha=0.4, target_states=[1, 3]
    def _ans_3() -> float:
        val = Fraction(2, 5)
        return float(val)

    v3 = _ans_3()
    pb.add(
        3,
        bucket="edge_mode",
        mode_tags=["symmetric_N"],
        params={
            "num_states": 5,
            "chain_type": "symmetric_N",
            "alpha": 0.4,
            "target_states": [1, 3],
        },
        question=(
            r"A pathogen has $K = 5$ symmetric genotypes $\{1, 2, 3, 4, 5\}$. In each generation, the genotype "
            r"stays unchanged with probability $1 - \alpha = 0.6$ and mutates to any of the other $4$ genotypes "
            r"with equal probability $\alpha / 4 = 0.1$. In the stationary distribution, what is the exact "
            r"probability that the pathogen is in genotype $1$ or genotype $3$ ($\{1, 3\}$)?"
        ),
        answer_exact="2/5",
        compute_fn=_ans_3,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $\{X_n\}$ be the $5$-state symmetric mutation chain with $\alpha = 0.4$ and $T = \{1, 3\}$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Because the transition matrix $P$ is doubly stochastic and symmetric across all $K = 5$ states, "
            r"the stationary distribution is uniform: $\pi_j = \frac{1}{K}$ for every $j \in \{1, \dots, K\}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"With $K = 5$ and $|T| = 2$:"
            "\n"
            r"$$\pi(T) = \frac{|T|}{K} = \frac{2}{5}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{2}{5}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v3)}."
        ),
    )

    # 4. Edge mode: pagerank_graph with damping=1.0
    def _ans_4() -> float:
        W = [
            [0, 1, 1, 0],
            [1, 0, 1, 1],
            [0, 1, 0, 1],
            [1, 1, 0, 0],
        ]
        P = []
        for row in W:
            s = sum(row)
            P.append([Fraction(w, s) for w in row])
        pi = _stationary_exact(P)
        val = pi[1]  # state 2
        return float(val)

    v4 = _ans_4()
    pb.add(
        4,
        bucket="edge_mode",
        mode_tags=["pagerank_graph"],
        params={
            "num_states": 4,
            "chain_type": "pagerank_graph",
            "weight_matrix": [
                [0, 1, 1, 0],
                [1, 0, 1, 1],
                [0, 1, 0, 1],
                [1, 1, 0, 0],
            ],
            "damping": 1.0,
            "target_states": [2],
        },
        question=(
            r"A random web surfer browses $4$ pages $\{1, 2, 3, 4\}$ with directed hyperlink adjacency matrix "
            r"$$W = \begin{pmatrix} 0 & 1 & 1 & 0 \\ 1 & 0 & 1 & 1 \\ 0 & 1 & 0 & 1 \\ 1 & 1 & 0 & 0 \end{pmatrix},$$ "
            r"where at each step the surfer follows one of the current page's outgoing links uniformly at random "
            r"(damping factor $1.0$). In the long-run stationary distribution, what is the exact probability that "
            r"the surfer is on page $2$?"
        ),
        answer_exact="1/3",
        compute_fn=_ans_4,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Dividing each row of $W$ by its out-degree $(2, 3, 2, 2)$ gives the transition matrix $P$. "
            r"We seek the stationary probability $\pi_2$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"We solve $\vec{\pi} P = \vec{\pi}$ with $\sum_{j=1}^4 \pi_j = 1$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Row-normalized $P$ is:"
            "\n"
            r"$$P = \begin{pmatrix} 0 & 1/2 & 1/2 & 0 \\ 1/3 & 0 & 1/3 & 1/3 \\ 0 & 1/2 & 0 & 1/2 \\ 1/2 & 1/2 & 0 & 0 \end{pmatrix}.$$"
            "\n"
            r"The balance equations give $\pi_1 = \frac{1}{3}\pi_2 + \frac{1}{2}\pi_4$, "
            r"$\pi_2 = \frac{1}{2}\pi_1 + \frac{1}{2}\pi_3 + \frac{1}{2}\pi_4$, "
            r"$\pi_3 = \frac{1}{2}\pi_1 + \frac{1}{3}\pi_2$, "
            r"$\pi_4 = \frac{1}{3}\pi_2 + \frac{1}{2}\pi_3$. "
            r"Notice $\pi_2 = \frac{1}{2}(1 - \pi_2) \implies \frac{3}{2}\pi_2 = \frac{1}{2} \implies \pi_2 = \frac{1}{3}$!"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{1}{3}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v4)}."
        ),
    )

    # 5. Trap: pagerank_damping_trap (damping = 0.85 < 1)
    def _ans_5() -> float:
        W = [
            [0, 2, 1],
            [1, 0, 1],
            [1, 1, 0],
        ]
        d = Fraction(17, 20)  # 0.85
        K = 3
        P = []
        for row in W:
            s = sum(row)
            P.append([d * Fraction(w, s) + (1 - d) / K for w in row])
        pi = _stationary_exact(P)
        val = pi[0]  # target_states = [1]
        return float(val)

    v5 = _ans_5()
    pb.add(
        5,
        bucket="trap",
        trap_tag="pagerank_damping_trap",
        mode_tags=["pagerank_graph"],
        params={
            "num_states": 3,
            "chain_type": "pagerank_graph",
            "weight_matrix": [
                [0, 2, 1],
                [1, 0, 1],
                [1, 1, 0],
            ],
            "damping": 0.85,
            "target_states": [1],
        },
        question=(
            r"A random surfer navigates $3$ web pages $\{1, 2, 3\}$ with weighted link matrix "
            r"$$W = \begin{pmatrix} 0 & 2 & 1 \\ 1 & 0 & 1 \\ 1 & 1 & 0 \end{pmatrix}$$ "
            r"and PageRank damping factor $d = 0.85$: at each step, with probability $0.85$ the surfer follows "
            r"an outgoing link chosen proportionally to the weights in the current row of $W$, and with "
            r"probability $0.15$ jumps uniformly at random to one of the $3$ pages $\{1, 2, 3\}$. "
            r"What is the exact stationary probability $\pi_1$ of page $1$?"
        ),
        answer_exact="1/3",  # placeholder, will verify
        compute_fn=_ans_5,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $P_{ij} = 0.85 \frac{W_{ij}}{\sum_k W_{ik}} + \frac{0.15}{3} = 0.85 \frac{W_{ij}}{\sum_k W_{ik}} + 0.05$. "
            r"We seek the stationary probability $\pi_1$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Form the damped transition matrix $P$ and solve $\vec{\pi} P = \vec{\pi}$ with $\pi_1 + \pi_2 + \pi_3 = 1$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Row sums of $W$ are $(3, 2, 2)$, so:"
            "\n"
            r"$$P = \begin{pmatrix} 0.05 & 0.05 + \frac{1.70}{3} & 0.05 + \frac{0.85}{3} \\ 0.475 & 0.05 & 0.475 \\ 0.475 & 0.475 & 0.05 \end{pmatrix}.$$"
            "\n"
            r"Because rows $2$ and $3$ are symmetric with respect to $P_{21}=P_{31}=0.475$, the balance equation for $\pi_1$ is "
            r"$\pi_1 = 0.05 \pi_1 + 0.475(\pi_2 + \pi_3) = 0.05 \pi_1 + 0.475(1 - \pi_1)$, which gives "
            r"$1.425 \pi_1 = 0.475 \implies \pi_1 = \frac{0.475}{1.425} = \frac{1}{3}$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{1}{3}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v5)}."
        ),
    )

    # 6. Trap: stationary_vs_uniform_trap (non-doubly-stochastic general 3x3)
    def _ans_6() -> float:
        P = [
            [Fraction(3, 5), Fraction(3, 10), Fraction(1, 10)],
            [Fraction(1, 5), Fraction(1, 2), Fraction(3, 10)],
            [Fraction(1, 10), Fraction(1, 5), Fraction(7, 10)],
        ]
        pi = _stationary_exact(P)
        val = pi[2]  # target_states = [3]
        return float(val)

    v6 = _ans_6()
    pb.add(
        6,
        bucket="trap",
        trap_tag="stationary_vs_uniform_trap",
        mode_tags=["general"],
        params={
            "num_states": 3,
            "chain_type": "general",
            "trans_matrix": [
                [0.6, 0.3, 0.1],
                [0.2, 0.5, 0.3],
                [0.1, 0.2, 0.7],
            ],
            "target_states": [3],
        },
        question=(
            r"A battery health monitor transitions among Good ($1$), Degraded ($2$), and Critical ($3$) "
            r"with transition matrix "
            r"$$P = \begin{pmatrix} 0.6 & 0.3 & 0.1 \\ 0.2 & 0.5 & 0.3 \\ 0.1 & 0.2 & 0.7 \end{pmatrix}.$$ "
            r"In the long-run stationary distribution, what is the exact probability $\pi_3$ that the battery "
            r"is in the Critical state ($3$)?"
        ),
        answer_exact="7/17",
        compute_fn=_ans_6,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $\vec{\pi} = (\pi_1, \pi_2, \pi_3)$ be the stationary distribution of $P$. We seek $\pi_3$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Solve $\vec{\pi} P = \vec{\pi}$ with $\pi_1 + \pi_2 + \pi_3 = 1$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"The balance equations for states $1$ and $3$ are:"
            "\n"
            r"$$0.6\pi_1 + 0.2\pi_2 + 0.1\pi_3 = \pi_1 \implies 0.4\pi_1 - 0.2\pi_2 - 0.1\pi_3 = 0,$$"
            "\n"
            r"$$0.1\pi_1 + 0.3\pi_2 + 0.7\pi_3 = \pi_3 \implies 0.1\pi_1 + 0.3\pi_2 - 0.3\pi_3 = 0.$$"
            "\n"
            r"Eliminating $\pi_1$ ($4 \times \text{eq}_2 - \text{eq}_1$) gives $1.4\pi_2 - 1.1\pi_3 = 0 \implies \pi_2 = \frac{11}{14}\pi_3$, "
            r"and $\pi_1 = 3\pi_3 - 3\pi_2 = \frac{9}{14}\pi_3$. Normalizing $\left(\frac{9}{14} + \frac{11}{14} + 1\right)\pi_3 = 1$ "
            r"gives $\frac{34}{14}\pi_3 = 1 \implies \pi_3 = \frac{14}{34} = \frac{7}{17}$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{7}{17}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v6)}."
        ),
    )

    # 7. Twin of 001: two_state, a=0.7, b=0.5, target_states=[1]
    def _ans_7() -> float:
        a = Fraction(7, 10)
        b = Fraction(1, 2)
        val = b / (a + b)
        assert val == Fraction(5, 12)
        return float(val)

    v7 = _ans_7()
    pb.add(
        7,
        bucket="twin",
        twin_of="S08-G04-001",
        mode_tags=["two_state"],
        params={
            "num_states": 2,
            "chain_type": "two_state",
            "a": 0.7,
            "b": 0.5,
            "target_states": [1],
        },
        question=(
            r"A resort guest chooses daily between Golf (state $1$) and Tennis (state $2$) as a two-state "
            r"Markov chain with transition probabilities $P_{12} = 0.7$ and $P_{21} = 0.5$. In the long-run "
            r"stationary distribution, what is the exact probability that the guest plays Golf (state $1$)?"
        ),
        answer_exact="5/12",
        compute_fn=_ans_7,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $\{X_n\}$ be a 2-state regular Markov chain on $\{1, 2\}$ with $a = P_{12} = 0.7$ and $b = P_{21} = 0.5$. "
            r"We seek $\pi_1$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"For a regular 2-state chain, $\pi_1 = \frac{b}{a + b}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Substituting $a = 0.7$ and $b = 0.5$:"
            "\n"
            r"$$\pi_1 = \frac{0.5}{0.7 + 0.5} = \frac{0.5}{1.2} = \frac{5}{12}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{5}{12}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v7)}."
        ),
    )

    # 8. Twin of 006: general 3x3, target_states=[1, 2]
    def _ans_8() -> float:
        P = [
            [Fraction(1, 2), Fraction(3, 10), Fraction(1, 5)],
            [Fraction(3, 10), Fraction(1, 2), Fraction(1, 5)],
            [Fraction(1, 10), Fraction(1, 5), Fraction(7, 10)],
        ]
        pi = _stationary_exact(P)
        val = pi[0] + pi[1]
        # Notice from 1 or 2, P_{i3} = 0.2; from 3, P_{31}+P_{32} = 0.3
        # So (pi1+pi2)*0.2 = pi3*0.3 => pi3 = (2/5), pi1+pi2 = 3/5!
        assert val == Fraction(3, 5)
        return float(val)

    v8 = _ans_8()
    pb.add(
        8,
        bucket="twin",
        twin_of="S08-G04-006",
        mode_tags=["general"],
        params={
            "num_states": 3,
            "chain_type": "general",
            "trans_matrix": [
                [0.5, 0.3, 0.2],
                [0.3, 0.5, 0.2],
                [0.1, 0.2, 0.7],
            ],
            "target_states": [1, 2],
        },
        question=(
            r"A warehouse robot's operating mode $\{X_n\}$ on $\{1, 2, 3\}$ (1: Picking, 2: Packing, 3: Charging) "
            r"evolves as a regular Markov chain with transition matrix "
            r"$$P = \begin{pmatrix} 0.5 & 0.3 & 0.2 \\ 0.3 & 0.5 & 0.2 \\ 0.1 & 0.2 & 0.7 \end{pmatrix}.$$ "
            r"In the long-run stationary distribution, what is the exact probability $\pi_1 + \pi_2$ that the robot "
            r"is actively working (in Picking or Packing, $\{1, 2\}$)?"
        ),
        answer_exact="3/5",
        compute_fn=_ans_8,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $\vec{\pi} = (\pi_1, \pi_2, \pi_3)$ be the stationary distribution of $P$. We seek $\pi(\{1, 2\}) = \pi_1 + \pi_2$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Solve $\vec{\pi} P = \vec{\pi}$ with $\pi_1 + \pi_2 + \pi_3 = 1$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"The balance equation for state $3$ is $\pi_3 = 0.2\pi_1 + 0.2\pi_2 + 0.7\pi_3$, which simplifies to "
            r"$0.3\pi_3 = 0.2(\pi_1 + \pi_2) = 0.2(1 - \pi_3)$, giving $0.5\pi_3 = 0.2 \implies \pi_3 = \frac{2}{5}$. "
            r"Hence $\pi_1 + \pi_2 = 1 - \frac{2}{5} = \frac{3}{5}$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{3}{5}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v8)}."
        ),
    )

    return pb.build_list()


if __name__ == "__main__":
    rows = build()
    print(f"Built {len(rows)} valid records for S08-G04.")
