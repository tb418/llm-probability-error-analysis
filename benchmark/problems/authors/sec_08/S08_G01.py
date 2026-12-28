"""S08-G01: Finite-State Discrete-Time Markov Chain m-Step Transition & Distribution."""

from __future__ import annotations

from fractions import Fraction
import sys
from pathlib import Path

ROOT = str(Path(__file__).resolve().parents[3])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from templates.author_lib import ProblemBuilder, fmt_p


def _mat_pow_vec(mu: list[Fraction], P: list[list[Fraction]], m: int) -> list[Fraction]:
    K = len(mu)
    cur = list(mu)
    for _ in range(m):
        nxt = [Fraction(0) for _ in range(K)]
        for i in range(K):
            if cur[i] == 0:
                continue
            for j in range(K):
                nxt[j] += cur[i] * P[i][j]
        cur = nxt
    return cur


def build() -> list[dict]:
    pb = ProblemBuilder("S08-G01")

    # 1. Baseline: general_matrix, K=3, m=2
    def _ans_1() -> float:
        P = [
            [Fraction(1, 5), Fraction(1, 2), Fraction(3, 10)],
            [Fraction(2, 5), Fraction(3, 10), Fraction(3, 10)],
            [Fraction(1, 10), Fraction(2, 5), Fraction(1, 2)],
        ]
        mu = [Fraction(1), Fraction(0), Fraction(0)]
        dist = _mat_pow_vec(mu, P, 2)
        val = dist[1]  # state 2 (1-indexed)
        assert val == Fraction(1, 5) * Fraction(1, 2) + Fraction(1, 2) * Fraction(3, 10) + Fraction(3, 10) * Fraction(2, 5)
        assert val == Fraction(37, 100)
        return float(val)

    v1 = _ans_1()
    pb.add(
        1,
        bucket="baseline",
        mode_tags=["general_matrix"],
        params={
            "num_states": 3,
            "model_type": "general_matrix",
            "trans_matrix": [
                [0.2, 0.5, 0.3],
                [0.4, 0.3, 0.3],
                [0.1, 0.4, 0.5],
            ],
            "mu": [1.0, 0.0, 0.0],
            "m": 2,
            "target_states": [2],
        },
        question=(
            r"A cloud server's daily load level is modeled as a time-homogeneous discrete-time Markov chain "
            r"$\{X_n : n = 0, 1, 2, \dots\}$ on states $\{1, 2, 3\}$ (1: Low, 2: Medium, 3: High) with one-step "
            r"transition matrix "
            r"$$P = \begin{pmatrix} 0.2 & 0.5 & 0.3 \\ 0.4 & 0.3 & 0.3 \\ 0.1 & 0.4 & 0.5 \end{pmatrix}.$$ "
            r"If the server starts in state $1$ (Low) at day $0$, what is the exact probability that it is in "
            r"state $2$ (Medium) on day $2$?"
        ),
        answer_exact="37/100",
        compute_fn=_ans_1,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $\{X_n\}$ be a discrete-time Markov chain on $S = \{1, 2, 3\}$ with initial distribution "
            r"$\vec{\mu} = (1, 0, 0)$ (since $X_0 = 1$) and transition matrix $P$. We seek $\mathbb{P}(X_2 = 2) = P^{(2)}_{12}$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By the Chapman--Kolmogorov theorem, the $m$-step transition probability is the $(i, j)$ entry of $P^m$, "
            r"and $\vec{\mu}^{(m)} = \vec{\mu} P^m$. For $m = 2$, $P^{(2)}_{12} = \sum_{k=1}^3 P_{1k} P_{k2}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Using row 1 and column 2 of $P$:"
            "\n"
            r"$$P^{(2)}_{12} = P_{11}P_{12} + P_{12}P_{22} + P_{13}P_{32} = (0.2)(0.5) + (0.5)(0.3) + (0.3)(0.4) = 0.10 + 0.15 + 0.12 = 0.37.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{37}{100}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v1)}."
        ),
    )

    # 2. Edge mode: running_max with uniform initial state X_0 ~ DU(1, 5), m=3
    def _ans_2() -> float:
        val = Fraction(1) - Fraction(3, 5) ** 4
        assert val == Fraction(544, 625)
        return float(val)

    v2 = _ans_2()
    pb.add(
        2,
        bucket="edge_mode",
        mode_tags=["running_max"],
        params={
            "num_states": 5,
            "model_type": "running_max",
            "mu": [0.2, 0.2, 0.2, 0.2, 0.2],
            "m": 3,
            "target_states": [4, 5],
        },
        question=(
            r"A quality-control station scores incoming components on $\{1, 2, 3, 4, 5\}$ independently and "
            r"uniformly at random. Let $X_0$ be the score of the initial component, and for each subsequent step "
            r"$n = 1, 2, 3$, draw an independent uniform score $Z_n \in \{1, 2, 3, 4, 5\}$ and update the running "
            r"maximum $X_n = \max(X_{n-1}, Z_n)$. What is the probability that $X_3 \in \{4, 5\}$?"
        ),
        answer_exact="544/625",
        compute_fn=_ans_2,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Here $X_0 \sim \mathrm{DU}(1, 5)$ with $\vec{\mu} = (0.2, 0.2, 0.2, 0.2, 0.2)$, and $X_n = \max(X_{n-1}, Z_n)$ "
            r"with $Z_1, Z_2, Z_3 \stackrel{\text{i.i.d.}}{\sim} \mathrm{DU}(1, 5)$ independent of $X_0$. Thus "
            r"$X_3 = \max(X_0, Z_1, Z_2, Z_3)$ is the maximum of $m + 1 = 4$ i.i.d. $\mathrm{DU}(1, 5)$ random variables. "
            r"We seek $\mathbb{P}(X_3 \in \{4, 5\})$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By the complement rule and independence, $\mathbb{P}(\max(W_1, \dots, W_4) \in \{4, 5\}) = 1 - \mathbb{P}(\max(W_1, \dots, W_4) \le 3) = 1 - \prod_{r=1}^4 \mathbb{P}(W_r \le 3)$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Since $\mathbb{P}(W_r \le 3) = \frac{3}{5}$ for each of the $4$ draws,"
            "\n"
            r"$$\mathbb{P}(X_3 \in \{4, 5\}) = 1 - \left(\frac{3}{5}\right)^4 = 1 - \frac{81}{625} = \frac{544}{625}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{544}{625}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v2)}."
        ),
    )

    # 3. Edge mode: symmetric_mutation, K=4, alpha=0.3, m=4, target_states=[1]
    def _ans_3() -> float:
        K = 4
        alpha = Fraction(3, 10)
        lam = Fraction(1) - alpha * K / (K - 1)
        assert lam == Fraction(3, 5)
        val = Fraction(1, K) + (1 - Fraction(1, K)) * (lam ** 4)
        assert val == Fraction(1, 4) + Fraction(3, 4) * Fraction(81, 625)
        assert val == Fraction(868, 2500)
        return float(val)

    v3 = _ans_3()
    pb.add(
        3,
        bucket="edge_mode",
        mode_tags=["symmetric_mutation"],
        params={
            "num_states": 4,
            "model_type": "symmetric_mutation",
            "alpha": 0.3,
            "mu": [1.0, 0.0, 0.0, 0.0],
            "m": 4,
            "target_states": [1],
        },
        question=(
            r"A viral gene has $K = 4$ strains labeled $\{1, 2, 3, 4\}$. In each generation, the strain stays "
            r"unchanged with probability $1 - \alpha = 0.7$, and mutates to each of the other $3$ strains with "
            r"equal probability $\alpha / 3 = 0.1$. Starting in strain $1$ at generation $0$, what is the exact "
            r"probability that the virus is in strain $1$ at generation $4$?"
        ),
        answer_exact="217/625",
        compute_fn=_ans_3,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $\{X_n\}$ be the symmetric $4$-state Markov chain on $S = \{1, 2, 3, 4\}$ with $X_0 = 1$ "
            r"($\vec{\mu} = (1, 0, 0, 0)$) and mutation parameter $\alpha = 0.3$. We seek $P^{(4)}_{11} = \mathbb{P}(X_4 = 1)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By the symmetric mutation lumping formula, for $K$ states and mutation probability $\alpha$:"
            "\n"
            r"$$P^{(m)}_{ii} = \frac{1}{K} + \left(1 - \frac{1}{K}\right)\left(1 - \frac{\alpha K}{K - 1}\right)^m.$$"
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"With $K = 4$, $\alpha = \frac{3}{10}$, and $m = 4$, the eigenvalue factor is "
            r"$1 - \frac{4(0.3)}{3} = 1 - 0.4 = \frac{3}{5}$. Thus:"
            "\n"
            r"$$P^{(4)}_{11} = \frac{1}{4} + \frac{3}{4}\left(\frac{3}{5}\right)^4 = \frac{1}{4} + \frac{3}{4}\cdot\frac{81}{625} = \frac{625 + 243}{2500} = \frac{868}{2500} = \frac{217}{625}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{217}{625}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v3)}."
        ),
    )

    # 4. Edge mode: general_matrix, K=4 periodic bipartite transitions, mixed mu, m=5
    def _ans_4() -> float:
        P = [
            [Fraction(0), Fraction(3, 5), Fraction(0), Fraction(2, 5)],
            [Fraction(1, 2), Fraction(0), Fraction(1, 2), Fraction(0)],
            [Fraction(0), Fraction(3, 10), Fraction(0), Fraction(7, 10)],
            [Fraction(4, 5), Fraction(0), Fraction(1, 5), Fraction(0)],
        ]
        mu = [Fraction(1, 2), Fraction(1, 2), Fraction(0), Fraction(0)]
        dist = _mat_pow_vec(mu, P, 5)
        val = dist[1] + dist[3]  # target_states = [2, 4]
        return float(val)

    v4 = _ans_4()
    pb.add(
        4,
        bucket="edge_mode",
        mode_tags=["general_matrix", "periodic"],
        params={
            "num_states": 4,
            "model_type": "general_matrix",
            "trans_matrix": [
                [0.0, 0.6, 0.0, 0.4],
                [0.5, 0.0, 0.5, 0.0],
                [0.0, 0.3, 0.0, 0.7],
                [0.8, 0.0, 0.2, 0.0],
            ],
            "mu": [0.5, 0.5, 0.0, 0.0],
            "m": 5,
            "target_states": [2, 4],
        },
        question=(
            r"A delivery drone hops between $4$ pads $\{1, 2, 3, 4\}$ according to a discrete-time Markov chain "
            r"with transition matrix "
            r"$$P = \begin{pmatrix} 0 & 0.6 & 0 & 0.4 \\ 0.5 & 0 & 0.5 & 0 \\ 0 & 0.3 & 0 & 0.7 \\ 0.8 & 0 & 0.2 & 0 \end{pmatrix}.$$ "
            r"Initially, $X_0$ is equally likely to be pad $1$ or pad $2$ (so $\vec{\mu} = (0.5, 0.5, 0, 0)$). "
            r"What is the exact probability that after $m = 5$ hops the drone is on an even-numbered pad ($\{2, 4\}$)?"
        ),
        answer_exact="1/2",
        compute_fn=_ans_4,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $\{X_n\}$ be the Markov chain on $S = \{1, 2, 3, 4\}$ with initial distribution $\vec{\mu} = (0.5, 0.5, 0, 0)$ "
            r"and transition matrix $P$. We seek $\mathbb{P}(X_5 \in \{2, 4\})$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By Chapman--Kolmogorov, $\vec{\mu}^{(5)} = \vec{\mu} P^5$, and $\mathbb{P}(X_5 \in \{2, 4\}) = \mu^{(5)}_2 + \mu^{(5)}_4$. "
            r"Notice the chain is bipartite (period $2$) between $\{1, 3\}$ and $\{2, 4\}$: every transition swaps the parity of the pad."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Since $P$ always moves from $\{1, 3\}$ to $\{2, 4\}$ and vice versa in $1$ step, after $m = 5$ (odd) steps, "
            r"any mass starting in $\{1, 3\}$ lands in $\{2, 4\}$ with probability $1$, and any mass starting in $\{2, 4\}$ "
            r"lands in $\{1, 3\}$ with probability $1$. Because $\mathbb{P}(X_0 \in \{1, 3\}) = 0.5$ and $\mathbb{P}(X_0 \in \{2, 4\}) = 0.5$, "
            r"we have $\mu^{(5)}_2 + \mu^{(5)}_4 = \mu_1 + \mu_3 = 0.5$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{1}{2}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v4)}."
        ),
    )

    # 5. Trap: 2-state chain with negative second eigenvalue (oscillating around stationary limit)
    def _ans_5() -> float:
        a = Fraction(4, 5)
        b = Fraction(7, 10)
        # P = [[0.2, 0.8], [0.7, 0.3]]
        lam = Fraction(1) - a - b  # -0.5
        val = b / (a + b) + (a / (a + b)) * (lam ** 3)
        assert val == Fraction(7, 15) + Fraction(8, 15) * Fraction(-1, 8)
        assert val == Fraction(2, 5)
        return float(val)

    v5 = _ans_5()
    pb.add(
        5,
        bucket="trap",
        trap_tag="oscillating_eigenvalue",
        mode_tags=["general_matrix"],
        params={
            "num_states": 2,
            "model_type": "general_matrix",
            "trans_matrix": [[0.2, 0.8], [0.7, 0.3]],
            "mu": [1.0, 0.0],
            "m": 3,
            "target_states": [1],
        },
        question=(
            r"A two-state communication channel switches between Good (state $1$) and Noisy (state $2$) "
            r"according to the Markov transition matrix "
            r"$$P = \begin{pmatrix} 0.2 & 0.8 \\ 0.7 & 0.3 \end{pmatrix}.$$ "
            r"If the channel is in state $1$ at time $0$, what is the exact probability that it is in state $1$ "
            r"at time $m = 3$?"
        ),
        answer_exact="2/5",
        compute_fn=_ans_5,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $\{X_n\}$ be a 2-state Markov chain on $S = \{1, 2\}$ with $X_0 = 1$ ($\vec{\mu} = (1, 0)$), "
            r"$a = P_{12} = 0.8$, and $b = P_{21} = 0.7$. We seek $P^{(3)}_{11} = \mathbb{P}(X_3 = 1)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By the 2-state $m$-step transition formula (eigenvalue $\lambda_2 = 1 - a - b$):"
            "\n"
            r"$$P^{(m)}_{11} = \frac{b}{a + b} + \frac{a}{a + b}(1 - a - b)^m.$$"
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Here $a + b = 1.5 = \frac{3}{2}$ and $1 - a - b = -0.5 = -\frac{1}{2} < 0$, so the chain oscillates "
            r"around the stationary value $\frac{7}{15}$ rather than converging monotonically. For $m = 3$:"
            "\n"
            r"$$P^{(3)}_{11} = \frac{7}{15} + \frac{8}{15}\left(-\frac{1}{2}\right)^3 = \frac{7}{15} - \frac{1}{15} = \frac{6}{15} = \frac{2}{5}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{2}{5}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v5)}."
        ),
    )

    # 6. Trap: running_max starting from deterministic state X_0 = 2 (off-by-one trap)
    def _ans_6() -> float:
        # X_0 = 2 deterministically, m = 2 steps: X_2 = max(2, Z_1, Z_2)
        # P(X_2 <= 2) = (2/4)^2 = 1/4, so P(X_2 in {3, 4}) = 3/4
        val = Fraction(1) - Fraction(2, 4) ** 2
        assert val == Fraction(3, 4)
        return float(val)

    v6 = _ans_6()
    pb.add(
        6,
        bucket="trap",
        trap_tag="running_max_off_by_one",
        mode_tags=["running_max"],
        params={
            "num_states": 4,
            "model_type": "running_max",
            "mu": [0.0, 1.0, 0.0, 0.0],
            "m": 2,
            "target_states": [3, 4],
        },
        question=(
            r"A sensor starts at time $0$ with a deterministic reading $X_0 = 2$ on the state space $\{1, 2, 3, 4\}$. "
            r"At each step $n = 1, 2$, an independent uniform integer $Z_n \in \{1, 2, 3, 4\}$ is drawn and the "
            r"running maximum is updated as $X_n = \max(X_{n-1}, Z_n)$. What is the exact probability that "
            r"$X_2 \in \{3, 4\}$?"
        ),
        answer_exact="3/4",
        compute_fn=_ans_6,
        working=(
            "**1. Setup & Random Variables**\n"
            r"We have $X_0 = 2$ with probability $1$ ($\vec{\mu} = (0, 1, 0, 0)$), and $X_2 = \max(2, Z_1, Z_2)$ "
            r"where $Z_1, Z_2 \stackrel{\text{i.i.d.}}{\sim} \mathrm{DU}(1, 4)$. We seek $\mathbb{P}(X_2 \in \{3, 4\})$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By the complement rule, $\mathbb{P}(X_2 \in \{3, 4\}) = 1 - \mathbb{P}(X_2 \le 2) = 1 - \mathbb{P}(Z_1 \le 2, Z_2 \le 2)$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Since $X_0 = 2$ is fixed (not a random draw over $\{1..4\}$), only the $m = 2$ new draws $Z_1, Z_2$ "
            r"must be at most $2$:"
            "\n"
            r"$$\mathbb{P}(X_2 \in \{3, 4\}) = 1 - \left(\frac{2}{4}\right)^2 = 1 - \frac{1}{4} = \frac{3}{4}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{3}{4}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v6)}."
        ),
    )

    # 7. Twin of 001: general_matrix, K=3, m=3
    def _ans_7() -> float:
        P = [
            [Fraction(1, 2), Fraction(3, 10), Fraction(1, 5)],
            [Fraction(1, 5), Fraction(2, 5), Fraction(2, 5)],
            [Fraction(3, 10), Fraction(2, 5), Fraction(3, 10)],
        ]
        mu = [Fraction(0), Fraction(1), Fraction(0)]
        dist = _mat_pow_vec(mu, P, 3)
        val = dist[0]  # target state 1
        return float(val)

    v7 = _ans_7()
    pb.add(
        7,
        bucket="twin",
        twin_of="S08-G01-001",
        mode_tags=["general_matrix"],
        params={
            "num_states": 3,
            "model_type": "general_matrix",
            "trans_matrix": [
                [0.5, 0.3, 0.2],
                [0.2, 0.4, 0.4],
                [0.3, 0.4, 0.3],
            ],
            "mu": [0.0, 1.0, 0.0],
            "m": 3,
            "target_states": [1],
        },
        question=(
            r"An agricultural plot's moisture index is modeled as a discrete-time Markov chain on states "
            r"$\{1, 2, 3\}$ (1: Dry, 2: Optimal, 3: Saturated) with daily transition matrix "
            r"$$P = \begin{pmatrix} 0.5 & 0.3 & 0.2 \\ 0.2 & 0.4 & 0.4 \\ 0.3 & 0.4 & 0.3 \end{pmatrix}.$$ "
            r"If the plot is in state $2$ (Optimal) on day $0$, what is the exact probability that it is in "
            r"state $1$ (Dry) on day $3$?"
        ),
        answer_exact="161/500",
        compute_fn=_ans_7,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $\{X_n\}$ be the Markov chain on $S = \{1, 2, 3\}$ with $\vec{\mu} = (0, 1, 0)$ ($X_0 = 2$) "
            r"and transition matrix $P$. We seek $P^{(3)}_{21} = \mathbb{P}(X_3 = 1)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By Chapman--Kolmogorov, $\vec{\mu}^{(3)} = \vec{\mu} P^3$, computed iteratively via $\vec{\mu}^{(k)} = \vec{\mu}^{(k-1)} P$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Step 1: $\vec{\mu}^{(1)} = (0.2, 0.4, 0.4)$.\n"
            r"Step 2: $\vec{\mu}^{(2)} = (0.2, 0.4, 0.4) P = (0.30, 0.38, 0.32)$.\n"
            r"Step 3: $\mu^{(3)}_1 = 0.30(0.5) + 0.38(0.2) + 0.32(0.3) = 0.15 + 0.076 + 0.096 = 0.322 = \frac{161}{500}$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{161}{500}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v7)}."
        ),
    )

    # 8. Twin of 005: 2-state oscillating eigenvalue, m=4
    def _ans_8() -> float:
        a = Fraction(9, 10)
        b = Fraction(4, 5)
        # P = [[0.1, 0.9], [0.8, 0.2]]
        # mu = [0, 1], target = [2] -> P^(4)_{22} = a/(a+b) + b/(a+b) * (1 - a - b)^4
        lam = Fraction(1) - a - b  # -0.7
        val = a / (a + b) + (b / (a + b)) * (lam ** 4)
        return float(val)

    v8 = _ans_8()
    pb.add(
        8,
        bucket="twin",
        twin_of="S08-G01-005",
        mode_tags=["general_matrix"],
        params={
            "num_states": 2,
            "model_type": "general_matrix",
            "trans_matrix": [[0.1, 0.9], [0.8, 0.2]],
            "mu": [0.0, 1.0],
            "m": 4,
            "target_states": [2],
        },
        question=(
            r"A load-balancing router alternates between Primary (state $1$) and Backup (state $2$) modes "
            r"each minute according to the transition matrix "
            r"$$P = \begin{pmatrix} 0.1 & 0.9 \\ 0.8 & 0.2 \end{pmatrix}.$$ "
            r"If the router starts in Backup (state $2$) at minute $0$, what is the exact probability that it "
            r"is in Backup (state $2$) at minute $4$?"
        ),
        answer_exact="13651/21250",
        compute_fn=_ans_8,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $\{X_n\}$ be the 2-state Markov chain on $S = \{1, 2\}$ with $X_0 = 2$ ($\vec{\mu} = (0, 1)$), "
            r"$a = P_{12} = 0.9$, and $b = P_{21} = 0.8$. We seek $P^{(4)}_{22} = \mathbb{P}(X_4 = 2)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By the 2-state $m$-step transition formula:"
            "\n"
            r"$$P^{(m)}_{22} = \frac{a}{a + b} + \frac{b}{a + b}(1 - a - b)^m.$$"
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"With $a + b = 1.7 = \frac{17}{10}$ and $1 - a - b = -0.7 = -\frac{7}{10}$:"
            "\n"
            r"$$P^{(4)}_{22} = \frac{9}{17} + \frac{8}{17}\left(-\frac{7}{10}\right)^4 = \frac{9}{17} + \frac{8}{17}\cdot\frac{2401}{10000} = \frac{90000 + 19208}{170000} = \frac{109208}{170000} = \frac{13651}{21250}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{13651}{21250}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v8)}."
        ),
    )

    return pb.build_list()


if __name__ == "__main__":
    rows = build()
    print(f"Built {len(rows)} valid records for S08-G01.")
