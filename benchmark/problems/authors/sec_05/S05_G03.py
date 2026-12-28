"""Pure-analytical problem builder for S05-G03: Competing & Sequential Exponential Service Booths (Memoryless Ordering)."""

from __future__ import annotations

import math
from fractions import Fraction
import sys
from pathlib import Path

ROOT = str(Path(__file__).resolve().parents[3])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from templates.author_lib import ProblemBuilder, fmt_p


def _prob_general(m: int, alpha: Fraction, alpha_p: Fraction, k: int) -> Fraction:
    total = Fraction(0)
    for r in range(k, m):
        inner = Fraction(0)
        for j in range(0, m - r):
            sign = -1 if j % 2 == 1 else 1
            term = sign * math.comb(m - 1 - r, j) * alpha_p / (alpha_p + (r + j) * alpha)
            inner += term
        total += math.comb(m - 1, r) * inner
    return total


def build() -> list[dict]:
    pb = ProblemBuilder("S05-G03")

    # 1. baseline - symmetric rates
    def _ans_1() -> float:
        val = _prob_general(3, Fraction(1, 5), Fraction(1, 5), 1)
        assert val == Fraction(2, 3)
        return float(val)

    v1 = _ans_1()
    pb.add(
        1,
        bucket="baseline",
        mode_tags=["symmetric_rates"],
        params={"m": 3, "alpha": 0.2, "alpha_p": 0.2, "k": 1},
        question=(
            r"A bank has $m = 3$ parallel teller windows, all currently occupied by customers whose remaining service "
            r"times are independent and exponentially distributed with rate $\alpha = 0.2\text{ min}^{-1}$ "
            r"(mean $5\text{ minutes}$). A waiting customer enters the first window to become free and undergoes an "
            r"independent service time that is also exponentially distributed with rate $\alpha' = 0.2\text{ min}^{-1}$. "
            r"What is the probability that at least $k = 1$ of the $3$ initial customers finishes strictly after the waiting customer "
            r"(i.e., the waiting customer is not the last to finish)?"
        ),
        answer_exact="2/3",
        compute_fn=_ans_1,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $R_1, R_2, R_3 \stackrel{\text{i.i.d.}}{\sim} \mathrm{Exp}(0.2)$ be the remaining service times of the $m = 3$ "
            r"initial customers, $M = \min(R_1, R_2, R_3)$, and $T_{\text{new}} \sim \mathrm{Exp}(0.2)$ be the waiting customer's "
            r"service time, independent of $(R_1, R_2, R_3)$. We seek $\mathbb{P}(N_{\text{after}} \ge 1)$ where "
            r"$N_{\text{after}} = \sum_{i=1}^3 \mathbf{1}\{R_i > M + T_{\text{new}}\}$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Let $i^* = \arg\min_i R_i$. By the lack-of-memory property of $\mathrm{Exp}(\alpha)$, the remaining times "
            r"$R'_j = R_j - M$ for the other $m - 1$ customers are i.i.d. $\mathrm{Exp}(\alpha)$, independent of $M$ and $T_{\text{new}}$. "
            r"Since $\alpha' = \alpha$, $\{T_{\text{new}}, \{R'_j\}_{j \neq i^*}\}$ are $m$ i.i.d. $\mathrm{Exp}(\alpha)$ variables, "
            r"so all $m!$ strict orderings are equally likely and $N_{\text{after}}$ is uniform on $\{0, 1, \dots, m - 1\}$. "
            r"Hence $\mathbb{P}(N_{\text{after}} \ge k) = \frac{m - k}{m}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"With $m = 3$ and $k = 1$, $\mathbb{P}(N_{\text{after}} \ge 1) = \frac{3 - 1}{3} = \frac{2}{3}$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{2}{3}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v1)}."
        ),
    )

    # 2. edge_mode - asymmetric rates (k = m - 1)
    def _ans_2() -> float:
        val = _prob_general(4, Fraction(1, 2), Fraction(1, 1), 3)
        assert val == Fraction(2, 5)
        return float(val)

    v2 = _ans_2()
    pb.add(
        2,
        bucket="edge_mode",
        mode_tags=["asymmetric_rates"],
        params={"m": 4, "alpha": 0.5, "alpha_p": 1.0, "k": 3},
        question=(
            r"An airport security checkpoint has $m = 4$ parallel screening lanes, all currently occupied by travelers "
            r"whose remaining screening times are independent $\mathrm{Exp}(0.5)$ random variables (rate $\alpha = 0.5\text{ min}^{-1}$). "
            r"A priority traveler waits in queue, enters the first lane to become free, and has an independent "
            r"$\mathrm{Exp}(1.0)$ screening time (rate $\alpha' = 1.0\text{ min}^{-1}$). What is the probability that "
            r"at least $k = 3$ of the $4$ initial travelers finish strictly after the priority traveler "
            r"(i.e., the priority traveler finishes before all $3$ remaining initial travelers)?"
        ),
        answer_exact="2/5",
        compute_fn=_ans_2,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $R_1, \dots, R_4 \stackrel{\text{i.i.d.}}{\sim} \mathrm{Exp}(\alpha)$ with $\alpha = 0.5$, "
            r"$M = \min_{1 \le i \le 4} R_i$, and $T_{\text{new}} \sim \mathrm{Exp}(\alpha')$ with $\alpha' = 1.0$ independent. "
            r"We seek $\mathbb{P}(N_{\text{after}} \ge 3) = \mathbb{P}(N_{\text{after}} = 3)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By memorylessness, the $m - 1 = 3$ residual times $R'_j = R_j - M$ ($j \neq i^*$) are i.i.d. $\mathrm{Exp}(\alpha)$, "
            r"independent of $T_{\text{new}}$. Conditioning on $T_{\text{new}} = t$, "
            r"$\mathbb{P}(N_{\text{after}} = m - 1 \mid T_{\text{new}} = t) = \mathbb{P}(\min_{j \neq i^*} R'_j > t) = e^{-(m-1)\alpha t}$. "
            r"Integrating against $f_{T_{\text{new}}}(t) = \alpha' e^{-\alpha' t}$ gives "
            r"$\mathbb{P}(N_{\text{after}} = m - 1) = \int_0^\infty \alpha' e^{-(\alpha' + (m-1)\alpha)t}\,dt = \frac{\alpha'}{\alpha' + (m-1)\alpha}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Substituting $m = 4$, $\alpha = 0.5$, and $\alpha' = 1.0$: "
            r"$\mathbb{P}(N_{\text{after}} = 3) = \frac{1.0}{1.0 + 3(0.5)} = \frac{1.0}{2.5} = \frac{2}{5}$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{2}{5}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v2)}."
        ),
    )

    # 3. trap - memoryless_already_elapsed_time
    def _ans_3() -> float:
        val = _prob_general(2, Fraction(1, 10), Fraction(1, 10), 1)
        assert val == Fraction(1, 2)
        return float(val)

    v3 = _ans_3()
    pb.add(
        3,
        bucket="trap",
        trap_tag="memoryless_already_elapsed_time",
        mode_tags=["symmetric_rates"],
        params={"m": 2, "alpha": 0.1, "alpha_p": 0.1, "k": 1},
        question=(
            r"A train station has $m = 2$ phone booths, both currently occupied: Alice has been on her call for $15\text{ minutes}$ "
            r"and Bob has been on his for $4\text{ minutes}$. Each call's total duration is independent and exponentially distributed "
            r"with rate $\alpha = 0.1\text{ min}^{-1}$ (mean $10\text{ minutes}$). Carol arrives, waits for the first booth to become free, "
            r"and then makes an independent call whose duration is also $\mathrm{Exp}(0.1)$ ($\alpha' = 0.1\text{ min}^{-1}$). "
            r"What is the probability that at least $k = 1$ of Alice and Bob finishes strictly after Carol?"
        ),
        answer_exact="1/2",
        compute_fn=_ans_3,
        working=(
            "**1. Setup & Random Variables**\n"
            r"By the lack-of-memory property of the Exponential distribution, the already-elapsed durations ($15$ min and $4$ min) "
            r"do not affect the remaining call times $R_1, R_2 \stackrel{\text{i.i.d.}}{\sim} \mathrm{Exp}(0.1)$. "
            r"Carol's call is $T_{\text{new}} \sim \mathrm{Exp}(0.1)$, independent. We seek $\mathbb{P}(N_{\text{after}} \ge 1)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"When the first booth frees at $M = \min(R_1, R_2)$, the other occupant's remaining time $R' = \max(R_1, R_2) - M$ "
            r"is $\mathrm{Exp}(0.1)$, independent of $T_{\text{new}} \sim \mathrm{Exp}(0.1)$. "
            r"By symmetry, $\mathbb{P}(N_{\text{after}} \ge 1) = \mathbb{P}(R' > T_{\text{new}}) = \frac{m - k}{m} = \frac{1}{2}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"With $m = 2$, $k = 1$, and $\alpha = \alpha' = 0.1$, $\mathbb{P}(N_{\text{after}} \ge 1) = \frac{2 - 1}{2} = \frac{1}{2}$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{1}{2}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v3)}."
        ),
    )

    # 4. trap - asymmetric_rate_not_uniform_rank
    def _ans_4() -> float:
        val = _prob_general(3, Fraction(2, 5), Fraction(1, 5), 2)
        assert val == Fraction(1, 5)
        return float(val)

    v4 = _ans_4()
    pb.add(
        4,
        bucket="trap",
        trap_tag="asymmetric_rate_not_uniform_rank",
        mode_tags=["asymmetric_rates"],
        params={"m": 3, "alpha": 0.4, "alpha_p": 0.2, "k": 2},
        question=(
            r"An EV charging hub has $m = 3$ parallel bays, all occupied by vehicles whose remaining charging times "
            r"are independent $\mathrm{Exp}(0.4)$ random variables (rate $\alpha = 0.4\text{ hr}^{-1}$, mean $2.5\text{ hr}$). "
            r"A larger van waits in queue, enters the first bay to become free, and has an independent $\mathrm{Exp}(0.2)$ "
            r"charging time (rate $\alpha' = 0.2\text{ hr}^{-1}$, mean $5\text{ hr}$). What is the probability that "
            r"at least $k = 2$ of the $3$ initial vehicles finish charging strictly after the van?"
        ),
        answer_exact="1/5",
        compute_fn=_ans_4,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $R_1, R_2, R_3 \stackrel{\text{i.i.d.}}{\sim} \mathrm{Exp}(0.4)$ and $T_{\text{new}} \sim \mathrm{Exp}(0.2)$ independent. "
            r"Note that $\alpha' \neq \alpha$, so uniform-rank symmetry does NOT apply. We seek $\mathbb{P}(N_{\text{after}} \ge 2) = \mathbb{P}(N_{\text{after}} = 2)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"After the first bay frees at $M = \min_i R_i$, the other $m - 1 = 2$ vehicles have i.i.d. residual times "
            r"$R'_1, R'_2 \sim \mathrm{Exp}(\alpha)$. Conditioning on $T_{\text{new}} = t$, "
            r"$\mathbb{P}(R'_1 > t, R'_2 > t \mid T_{\text{new}} = t) = e^{-2\alpha t}$, so "
            r"$\mathbb{P}(N_{\text{after}} = 2) = \int_0^\infty \alpha' e^{-(\alpha' + 2\alpha)t}\,dt = \frac{\alpha'}{\alpha' + 2\alpha}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Substituting $\alpha = 0.4$ and $\alpha' = 0.2$ gives "
            r"$\mathbb{P}(N_{\text{after}} = 2) = \frac{0.2}{0.2 + 2(0.4)} = \frac{0.2}{1.0} = \frac{1}{5}$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{1}{5}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v4)}."
        ),
    )

    # 5. twin of 001 - symmetric_rates
    def _ans_5() -> float:
        val = _prob_general(5, Fraction(1, 2), Fraction(1, 2), 2)
        assert val == Fraction(3, 5)
        return float(val)

    v5 = _ans_5()
    pb.add(
        5,
        bucket="twin",
        twin_of="S05-G03-001",
        mode_tags=["symmetric_rates"],
        params={"m": 5, "alpha": 0.5, "alpha_p": 0.5, "k": 2},
        question=(
            r"A compute cluster has $m = 5$ identical GPU nodes, all currently running jobs whose remaining execution times "
            r"are independent $\mathrm{Exp}(0.5)$ random variables (rate $\alpha = 0.5\text{ hr}^{-1}$, mean $2\text{ hours}$). "
            r"A queued job starts on the first node to become free and has an independent $\mathrm{Exp}(0.5)$ execution time "
            r"(rate $\alpha' = 0.5\text{ hr}^{-1}$). What is the probability that at least $k = 2$ of the $5$ initial jobs "
            r"finish strictly after the queued job?"
        ),
        answer_exact="3/5",
        compute_fn=_ans_5,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $R_1, \dots, R_5 \stackrel{\text{i.i.d.}}{\sim} \mathrm{Exp}(0.5)$ and $T_{\text{new}} \sim \mathrm{Exp}(0.5)$ independent. "
            r"We seek $\mathbb{P}(N_{\text{after}} \ge 2)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By memorylessness, when the first node frees at $M = \min_i R_i$, the remaining $m - 1 = 4$ jobs have i.i.d. "
            r"$\mathrm{Exp}(0.5)$ residual times. Since $\alpha' = \alpha = 0.5$, $T_{\text{new}}$ and those $4$ residual times "
            r"are $5$ i.i.d. $\mathrm{Exp}(0.5)$ variables, so $N_{\text{after}}$ is uniform on $\{0, 1, 2, 3, 4\}$ "
            r"and $\mathbb{P}(N_{\text{after}} \ge k) = \frac{m - k}{m}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"With $m = 5$ and $k = 2$, $\mathbb{P}(N_{\text{after}} \ge 2) = \frac{5 - 2}{5} = \frac{3}{5}$."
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
    print(f"Built {len(rows)} valid records for S05-G03.")
