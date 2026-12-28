"""Pure-analytical problem builder for S05-G02: Exponential Survival, Memorylessness, Mixtures, Discretization & Laplace Thresholds."""

from __future__ import annotations

import math
import sys
from pathlib import Path

ROOT = str(Path(__file__).resolve().parents[3])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from templates.author_lib import ProblemBuilder, fmt_p


def build() -> list[dict]:
    pb = ProblemBuilder("S05-G02")

    # 1. baseline - survival_memoryless (direct alpha)
    def _ans_1() -> float:
        return math.exp(-0.25 * 2.0)

    v1 = _ans_1()
    pb.add(
        1,
        bucket="baseline",
        mode_tags=["survival_memoryless", "direct_alpha"],
        params={
            "mode": "survival_memoryless",
            "use_quantile_calibration": False,
            "alpha": 0.25,
            "s": 3.0,
            "t": 2.0,
        },
        question=(
            r"The lifetime $T$ (in years) of an industrial relay switch is exponentially distributed with rate "
            r"$\alpha = 0.25\text{ yr}^{-1}$ (mean $1/\alpha = 4\text{ years}$). Given that a switch has already "
            r"operated without failure for $s = 3\text{ years}$, what is the probability that it will survive "
            r"at least $t = 2$ additional years (i.e., $T > 5$ given $T > 3$)?"
        ),
        answer_exact="e^(-1/2)",
        compute_fn=_ans_1,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $T \sim \mathrm{Exp}(\alpha)$ with rate $\alpha = 0.25$. "
            r"We seek the conditional survival probability $\mathbb{P}(T > s + t \mid T > s)$ with $s = 3$ and $t = 2$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By the lack-of-memory property of the Exponential distribution, "
            r"$\mathbb{P}(T > s + t \mid T > s) = \frac{\mathbb{P}(T > s + t)}{\mathbb{P}(T > s)} = \frac{e^{-\alpha(s + t)}}{e^{-\alpha s}} = e^{-\alpha t}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Substituting $\alpha = 0.25$ and $t = 2$ gives $\mathbb{P}(T > 5 \mid T > 3) = e^{-0.25 \times 2} = e^{-0.5}$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$e^{-1/2}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v1)}."
        ),
    )

    # 2. baseline - floor_discretization
    def _ans_2() -> float:
        alpha, h, k1, k2 = 0.4, 2.0, 1, 3
        return math.exp(-alpha * h * k1) - math.exp(-alpha * h * (k2 + 1))

    v2 = _ans_2()
    pb.add(
        2,
        bucket="baseline",
        mode_tags=["floor_discretization", "direct_alpha"],
        params={
            "mode": "floor_discretization",
            "use_quantile_calibration": False,
            "alpha": 0.4,
            "h": 2.0,
            "k_1": 1,
            "k_2": 3,
        },
        question=(
            r"A cloud server's continuous uptime $T$ (in hours) before a reboot is exponentially distributed with rate "
            r"$\alpha = 0.4\text{ hr}^{-1}$ (mean $1/\alpha = 2.5\text{ hours}$). Let $X = \lfloor T / 2 \rfloor$ "
            r"be the number of completed $h = 2$-hour maintenance blocks before reboot. "
            r"What is $\mathbb{P}(1 \le X \le 3)$?"
        ),
        answer_exact="e^(-0.8) - e^(-3.2)",
        compute_fn=_ans_2,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $T \sim \mathrm{Exp}(\alpha)$ with $\alpha = 0.4$ and $X = \lfloor T / h \rfloor$ with $h = 2$. "
            r"We seek $\mathbb{P}(1 \le X \le 3)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"The event $\{k_1 \le \lfloor T/h \rfloor \le k_2\}$ is identical to $\{k_1 h \le T < (k_2 + 1)h\}$. "
            r"Since $\mathbb{P}(T \ge x) = e^{-\alpha x}$, we have "
            r"$\mathbb{P}(k_1 \le X \le k_2) = e^{-\alpha h k_1} - e^{-\alpha h (k_2 + 1)}$ "
            r"(equivalently, $X \sim \mathrm{G}(1 - e^{-\alpha h})$ on $\{0, 1, 2, \dots\}$)."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"With $\alpha = 0.4$, $h = 2$, $k_1 = 1$, and $k_2 = 3$, "
            r"$\mathbb{P}(1 \le X \le 3) = \mathbb{P}(2 \le T < 8) = e^{-0.4 \times 2} - e^{-0.4 \times 8} = e^{-0.8} - e^{-3.2}$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$e^{-0.8} - e^{-3.2}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v2)}."
        ),
    )

    # 3. edge_mode - survival_memoryless (quantile_calibration)
    def _ans_3() -> float:
        alpha = -math.log(1.0 - 0.5) / 6.0
        return math.exp(-alpha * 3.0)

    v3 = _ans_3()
    pb.add(
        3,
        bucket="edge_mode",
        mode_tags=["survival_memoryless", "quantile_calibration"],
        params={
            "mode": "survival_memoryless",
            "use_quantile_calibration": True,
            "t_0": 6.0,
            "q_0": 0.5,
            "s": 4.0,
            "t": 3.0,
        },
        question=(
            r"A pacemaker battery's lifetime $T$ (in years) follows an Exponential distribution $\mathrm{Exp}(\alpha)$ "
            r"whose median lifetime is $t_0 = 6\text{ years}$ (i.e., $\mathbb{P}(T \le 6) = 0.5$). "
            r"Given that a battery has already functioned for $s = 4\text{ years}$, what is the probability "
            r"that it functions for at least $t = 3$ more years?"
        ),
        answer_exact="2^(-1/2)",
        compute_fn=_ans_3,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $T \sim \mathrm{Exp}(\alpha)$ calibrated by $\mathbb{P}(T \le t_0) = q_0$ with $t_0 = 6$ and $q_0 = 0.5$. "
            r"We seek $\mathbb{P}(T > 4 + 3 \mid T > 4)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"First, $1 - e^{-\alpha t_0} = q_0 \implies \alpha = -\frac{\ln(1 - q_0)}{t_0}$. "
            r"Second, by the lack-of-memory property, $\mathbb{P}(T > s + t \mid T > s) = e^{-\alpha t}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"We get $\alpha = -\frac{\ln(0.5)}{6} = \frac{\ln 2}{6}$. "
            r"Then $\mathbb{P}(T > 7 \mid T > 4) = e^{-(\frac{\ln 2}{6}) \cdot 3} = e^{-\frac{1}{2}\ln 2} = 2^{-1/2} = \frac{1}{\sqrt{2}}$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{1}{\sqrt{2}}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v3)}."
        ),
    )

    # 4. edge_mode - instant_failure_mixture (u = 0)
    def _ans_4() -> float:
        p0, alpha, v = 0.15, 0.5, 3.0
        return p0 + (1.0 - p0) * (1.0 - math.exp(-alpha * v))

    v4 = _ans_4()
    pb.add(
        4,
        bucket="edge_mode",
        mode_tags=["instant_failure_mixture", "direct_alpha"],
        params={
            "mode": "instant_failure_mixture",
            "use_quantile_calibration": False,
            "alpha": 0.5,
            "p_0": 0.15,
            "u": 0.0,
            "v": 3.0,
        },
        question=(
            r"A batch of optical sensors has an instant-failure defect: with probability $p_0 = 0.15$ a sensor is "
            r"dead on arrival ($X = 0$), and with probability $1 - p_0 = 0.85$ its lifetime $X = T$ is exponentially "
            r"distributed with rate $\alpha = 0.5\text{ yr}^{-1}$ (mean $2\text{ years}$). "
            r"What is the probability $\mathbb{P}(0 \le X \le 3)$ that a randomly chosen sensor has lifetime at most $3\text{ years}$?"
        ),
        answer_exact="1 - 0.85*e^(-1.5)",
        compute_fn=_ans_4,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X = B \cdot T$ where $B \sim \mathrm{Bern}(1 - p_0)$ with $p_0 = 0.15$ is independent of "
            r"$T \sim \mathrm{Exp}(\alpha)$ with $\alpha = 0.5$. We seek $\mathbb{P}(0 \le X \le 3)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By the Law of Total Probability over $\{B = 0\}$ and $\{B = 1\}$, "
            r"for $x \ge 0$, $F_X(x) = \mathbb{P}(X \le x) = p_0 + (1 - p_0)(1 - e^{-\alpha x}) = 1 - (1 - p_0)e^{-\alpha x}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Since $u = 0$ includes the point mass $p_0 = 0.15$ at $X = 0$, "
            r"$\mathbb{P}(0 \le X \le 3) = F_X(3) = 0.15 + 0.85(1 - e^{-0.5 \times 3}) = 1 - 0.85 e^{-1.5}$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$1 - 0.85 e^{-1.5}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v4)}."
        ),
    )

    # 5. edge_mode - exp_moment_threshold (k_sd < 1, two-sided)
    def _ans_5() -> float:
        k_sd = 0.6
        return math.exp(-(1.0 + k_sd)) + (1.0 - math.exp(-(1.0 - k_sd)))

    v5 = _ans_5()
    pb.add(
        5,
        bucket="edge_mode",
        mode_tags=["exp_moment_threshold", "direct_alpha"],
        params={
            "mode": "exp_moment_threshold",
            "use_quantile_calibration": False,
            "alpha": 2.0,
            "k_sd": 0.6,
        },
        question=(
            r"A component's lifetime $X$ is exponentially distributed with rate $\alpha = 2\text{ hr}^{-1}$ "
            r"(mean $1/\alpha = 0.5\text{ hr}$). What is the probability that $X$ deviates from its mean $\mathbb{E}[X]$ "
            r"by at least $k_{\text{sd}} = 0.6$ standard deviations, i.e., $\mathbb{P}(|X - \mathbb{E}[X]| \ge 0.6\sigma_X)$?"
        ),
        answer_exact="1 + e^(-1.6) - e^(-0.4)",
        compute_fn=_ans_5,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X \sim \mathrm{Exp}(\alpha)$ with $\alpha = 2$. Here $\mu_X = \mathbb{E}[X] = \frac{1}{\alpha} = 0.5$ "
            r"and $\sigma_X = \frac{1}{\alpha} = 0.5$. We seek $\mathbb{P}(|X - \mu_X| \ge 0.6\sigma_X)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Since $\mu_X = \sigma_X = 1/\alpha$ and $X \ge 0$, $|X - 1/\alpha| \ge k_{\text{sd}}/\alpha$ splits into "
            r"$X \ge \frac{1 + k_{\text{sd}}}{\alpha}$ or (when $k_{\text{sd}} < 1$) $0 \le X \le \frac{1 - k_{\text{sd}}}{\alpha}$. "
            r"Thus $\mathbb{P}(E) = e^{-(1 + k_{\text{sd}})} + \mathbf{1}\{k_{\text{sd}} < 1\}\bigl(1 - e^{-(1 - k_{\text{sd}})}\bigr)$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"With $k_{\text{sd}} = 0.6 < 1$, both branches are non-empty: "
            r"$\mathbb{P}(X \ge \frac{1.6}{2}) + \mathbb{P}(X \le \frac{0.4}{2}) = e^{-1.6} + (1 - e^{-0.4})$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$1 + e^{-1.6} - e^{-0.4}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v5)}."
        ),
    )

    # 6. edge_mode - laplace_threshold (quantile_calibration)
    def _ans_6() -> float:
        k_sd = 1.5
        return math.exp(-k_sd * math.sqrt(2.0))

    v6 = _ans_6()
    pb.add(
        6,
        bucket="edge_mode",
        mode_tags=["laplace_threshold", "quantile_calibration"],
        params={
            "mode": "laplace_threshold",
            "use_quantile_calibration": True,
            "t_0": 2.0,
            "q_0": 0.75,
            "k_sd": 1.5,
        },
        question=(
            r"A sensor's signed measurement error is modeled as $X = S \cdot T$, where $S \in \{-1, +1\}$ takes each sign "
            r"with probability $1/2$ independently of $T \sim \mathrm{Exp}(\alpha)$ (so $X$ has Double Exponential / Laplace "
            r"PDF $f_X(x) = \frac{\alpha}{2} e^{-\alpha|x|}$ on $\mathbb{R}$). The magnitude $T$ is calibrated so that "
            r"$\mathbb{P}(T \le 2) = 0.75$. What is $\mathbb{P}(|X - \mathbb{E}[X]| \ge 1.5\,\sigma_X)$?"
        ),
        answer_exact="e^(-1.5*sqrt(2))",
        compute_fn=_ans_6,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X = S \cdot T$ have Laplace PDF $f_X(x) = \frac{\alpha}{2} e^{-\alpha|x|}$, with $\alpha$ calibrated by "
            r"$\mathbb{P}(T \le 2) = 0.75$. We seek $\mathbb{P}(|X - \mathbb{E}[X]| \ge 1.5\,\sigma_X)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Calibration gives $\alpha = -\frac{\ln(1 - 0.75)}{2} = \frac{\ln 4}{2} = \ln 2$. "
            r"By symmetry, $\mathbb{E}[X] = 0$, and $\operatorname{Var}(X) = \mathbb{E}[T^2] = \frac{2}{\alpha^2}$, "
            r"so $\sigma_X = \frac{\sqrt{2}}{\alpha}$. Hence "
            r"$\mathbb{P}(|X| \ge k_{\text{sd}}\sigma_X) = \mathbb{P}\!\left(T \ge \frac{k_{\text{sd}}\sqrt{2}}{\alpha}\right) = e^{-k_{\text{sd}}\sqrt{2}}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Note that $\alpha$ cancels in $k_{\text{sd}}\sigma_X \cdot \alpha = k_{\text{sd}}\sqrt{2}$. "
            r"With $k_{\text{sd}} = 1.5$, $\mathbb{P}(|X| \ge 1.5\,\sigma_X) = e^{-1.5\sqrt{2}}$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$e^{-1.5\sqrt{2}}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v6)}."
        ),
    )

    # 7. trap - memoryless_reset
    def _ans_7() -> float:
        return math.exp(-0.2 * 5.0)

    v7 = _ans_7()
    pb.add(
        7,
        bucket="trap",
        trap_tag="memoryless_reset",
        mode_tags=["survival_memoryless", "direct_alpha"],
        params={
            "mode": "survival_memoryless",
            "use_quantile_calibration": False,
            "alpha": 0.2,
            "s": 10.0,
            "t": 5.0,
        },
        question=(
            r"A satellite transponder's lifetime $T$ (in years) is exponentially distributed with rate $\alpha = 0.2\text{ yr}^{-1}$ "
            r"(mean $5\text{ years}$). Suppose the transponder has already operated continuously for $s = 10\text{ years}$ "
            r"(twice its mean lifetime!). What is the conditional probability that it will continue operating for at least "
            r"$t = 5$ additional years (i.e., $\mathbb{P}(T > 15 \mid T > 10)$)?"
        ),
        answer_exact="e^(-1)",
        compute_fn=_ans_7,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $T \sim \mathrm{Exp}(\alpha)$ with rate $\alpha = 0.2$. We seek $\mathbb{P}(T > 15 \mid T > 10)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Despite having already survived $s = 10$ years (twice the mean), the Exponential distribution is memoryless: "
            r"$\mathbb{P}(T > s + t \mid T > s) = \frac{e^{-\alpha(s+t)}}{e^{-\alpha s}} = e^{-\alpha t}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"With $\alpha = 0.2$ and $t = 5$, $\mathbb{P}(T > 15 \mid T > 10) = e^{-0.2 \times 5} = e^{-1}$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$e^{-1}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v7)}."
        ),
    )

    # 8. trap - point_mass_at_zero_excluded
    def _ans_8() -> float:
        p0, alpha, u, v = 0.25, 1.0, 0.5, 2.5
        return (1.0 - p0) * (math.exp(-alpha * u) - math.exp(-alpha * v))

    v8 = _ans_8()
    pb.add(
        8,
        bucket="trap",
        trap_tag="point_mass_at_zero_excluded",
        mode_tags=["instant_failure_mixture", "direct_alpha"],
        params={
            "mode": "instant_failure_mixture",
            "use_quantile_calibration": False,
            "alpha": 1.0,
            "p_0": 0.25,
            "u": 0.5,
            "v": 2.5,
        },
        question=(
            r"A power module has a $p_0 = 0.25$ probability of failing immediately at turn-on ($X = 0$); otherwise, with "
            r"probability $0.75$, its lifetime $X = T$ follows an Exponential distribution with rate $\alpha = 1.0\text{ yr}^{-1}$ "
            r"(mean $1\text{ year}$). What is the probability $\mathbb{P}(0.5 \le X \le 2.5)$?"
        ),
        answer_exact="0.75*(e^(-0.5) - e^(-2.5))",
        compute_fn=_ans_8,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X = B \cdot T$ with $\mathbb{P}(B = 0) = p_0 = 0.25$ and $T \sim \mathrm{Exp}(1)$ independent. "
            r"We seek $\mathbb{P}(0.5 \le X \le 2.5)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Because the lower bound $u = 0.5 > 0$, the event $\{0.5 \le X \le 2.5\}$ excludes the point mass at $X = 0$ "
            r"and requires $B = 1$ and $0.5 \le T \le 2.5$. Thus $\mathbb{P}(u \le X \le v) = (1 - p_0)(e^{-\alpha u} - e^{-\alpha v})$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Substituting $p_0 = 0.25$, $\alpha = 1.0$, $u = 0.5$, and $v = 2.5$ gives "
            r"$\mathbb{P}(0.5 \le X \le 2.5) = 0.75(e^{-0.5} - e^{-2.5})$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$0.75(e^{-0.5} - e^{-2.5})$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v8)}."
        ),
    )

    # 9. twin of 001 - survival_memoryless (direct alpha)
    def _ans_9() -> float:
        return math.exp(-0.5 * 1.5)

    v9 = _ans_9()
    pb.add(
        9,
        bucket="twin",
        twin_of="S05-G02-001",
        mode_tags=["survival_memoryless", "direct_alpha"],
        params={
            "mode": "survival_memoryless",
            "use_quantile_calibration": False,
            "alpha": 0.5,
            "s": 2.0,
            "t": 1.5,
        },
        question=(
            r"A hydraulic pump seal has lifetime $T$ (in years) that is exponentially distributed with rate "
            r"$\alpha = 0.5\text{ yr}^{-1}$ (mean $1/\alpha = 2\text{ years}$). Given that a seal has already "
            r"lasted $s = 2\text{ years}$, what is the probability that it survives at least $t = 1.5$ additional years "
            r"(i.e., $T > 3.5$ given $T > 2$)?"
        ),
        answer_exact="e^(-0.75)",
        compute_fn=_ans_9,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $T \sim \mathrm{Exp}(\alpha)$ with rate $\alpha = 0.5$, $s = 2$, and $t = 1.5$. "
            r"We seek $\mathbb{P}(T > 3.5 \mid T > 2)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By the lack-of-memory property of the Exponential distribution, "
            r"$\mathbb{P}(T > s + t \mid T > s) = e^{-\alpha t}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"With $\alpha = 0.5$ and $t = 1.5$, $\mathbb{P}(T > 3.5 \mid T > 2) = e^{-0.5 \times 1.5} = e^{-0.75}$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$e^{-0.75}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v9)}."
        ),
    )

    # 10. twin of 005 - exp_moment_threshold (direct alpha)
    def _ans_10() -> float:
        k_sd = 0.4
        return math.exp(-(1.0 + k_sd)) + (1.0 - math.exp(-(1.0 - k_sd)))

    v10 = _ans_10()
    pb.add(
        10,
        bucket="twin",
        twin_of="S05-G02-005",
        mode_tags=["exp_moment_threshold", "direct_alpha"],
        params={
            "mode": "exp_moment_threshold",
            "use_quantile_calibration": False,
            "alpha": 1.5,
            "k_sd": 0.4,
        },
        question=(
            r"The waiting time $X$ (in minutes) between incoming support tickets is exponentially distributed with rate "
            r"$\alpha = 1.5\text{ min}^{-1}$ (mean $2/3\text{ min}$). What is the probability that $X$ differs from "
            r"its mean $\mathbb{E}[X]$ by at least $k_{\text{sd}} = 0.4$ standard deviations, i.e., "
            r"$\mathbb{P}(|X - \mathbb{E}[X]| \ge 0.4\,\sigma_X)$?"
        ),
        answer_exact="1 + e^(-1.4) - e^(-0.6)",
        compute_fn=_ans_10,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X \sim \mathrm{Exp}(\alpha)$ with $\alpha = 1.5$, so $\mu_X = \sigma_X = \frac{1}{1.5} = \frac{2}{3}$. "
            r"We seek $\mathbb{P}(|X - \mu_X| \ge 0.4\,\sigma_X)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"For $X \sim \mathrm{Exp}(\alpha)$ and $0 < k_{\text{sd}} < 1$, "
            r"$|X - 1/\alpha| \ge k_{\text{sd}}/\alpha \iff X \ge \frac{1+k_{\text{sd}}}{\alpha}$ or $0 \le X \le \frac{1-k_{\text{sd}}}{\alpha}$, "
            r"giving $\mathbb{P}(E) = e^{-(1 + k_{\text{sd}})} + 1 - e^{-(1 - k_{\text{sd}})}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Substituting $k_{\text{sd}} = 0.4 < 1$ gives $e^{-1.4} + 1 - e^{-0.6}$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$1 + e^{-1.4} - e^{-0.6}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v10)}."
        ),
    )

    return pb.build_list()


if __name__ == "__main__":
    rows = build()
    print(f"Built {len(rows)} valid records for S05-G02.")
