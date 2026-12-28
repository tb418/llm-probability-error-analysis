"""Pure-analytical problem builder for S05-G04: Gamma / Erlang Waiting Times, Positive Scaling & Thinned-Arrival Times."""

from __future__ import annotations

import math
import sys
from pathlib import Path
from scipy.stats import gamma as scipy_gamma

ROOT = str(Path(__file__).resolve().parents[3])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from templates.author_lib import ProblemBuilder, fmt_p


def build() -> list[dict]:
    pb = ProblemBuilder("S05-G04")

    # 1. baseline - direct_gamma, interval
    def _ans_1() -> float:
        r, alpha = 3, 2.0
        return float(scipy_gamma.cdf(2.5, a=r, scale=1.0 / alpha) - scipy_gamma.cdf(1.0, a=r, scale=1.0 / alpha))

    v1 = _ans_1()
    pb.add(
        1,
        bucket="baseline",
        mode_tags=["direct_gamma", "interval"],
        params={
            "mode": "direct_gamma",
            "r": 3,
            "lambda_rate": 2.0,
            "p": 1.0,
            "c": 1.0,
            "query_mode": "interval",
            "u": 1.0,
            "v": 2.5,
        },
        question=(
            r"A storage array uses $r = 3$ identical SSDs sequentially (one active, two cold spares). "
            r"Each SSD has an independent lifetime that is exponentially distributed with rate $\lambda = 2.0\text{ yr}^{-1}$ "
            r"(mean $0.5\text{ yr}$), so the total system lifetime $Y = X$ follows a Gamma distribution $\Gamma(3, 2.0)$ "
            r"with shape $r = 3$ and rate $\alpha = 2.0$ (density $f(x) = \frac{\alpha^r}{\Gamma(r)} x^{r-1} e^{-\alpha x}$ for $x \ge 0$). "
            r"What is $\mathbb{P}(1.0 \le Y \le 2.5)$?"
        ),
        answer_exact="e^(-2)*(1 + 2 + 2) - e^(-5)*(1 + 5 + 25/2)",
        compute_fn=_ans_1,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $Y = X \sim \Gamma(r, \alpha)$ with shape $r = 3$ and rate $\alpha = 2.0$ ($p = 1, c = 1$). "
            r"We seek $\mathbb{P}(1.0 \le Y \le 2.5)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"For integer $r \ge 1$, the Erlang survival function is $\mathbb{P}(Y > y) = e^{-\alpha y} \sum_{k=0}^{r-1} \frac{(\alpha y)^k}{k!}$ "
            r"for $y \ge 0$, so $\mathbb{P}(u \le Y \le v) = \mathbb{P}(Y > u) - \mathbb{P}(Y > v)$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"With $\alpha = 2.0$, $\alpha u = 2$ and $\alpha v = 5$. Thus "
            r"$\mathbb{P}(Y > 1.0) = e^{-2}(1 + 2 + \frac{2^2}{2}) = 5 e^{-2}$ and "
            r"$\mathbb{P}(Y > 2.5) = e^{-5}(1 + 5 + \frac{5^2}{2}) = 18.5 e^{-5}$. "
            r"Subtracting gives $5 e^{-2} - 18.5 e^{-5}$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$5e^{-2} - \frac{37}{2}e^{-5}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v1)}."
        ),
    )

    # 2. edge_mode - thinned_arrivals, interval
    def _ans_2() -> float:
        r = 4
        alpha_tilde = 10.0 * 0.15 / 2.0  # 0.75
        return float(scipy_gamma.cdf(10.0, a=r, scale=1.0 / alpha_tilde) - scipy_gamma.cdf(4.0, a=r, scale=1.0 / alpha_tilde))

    v2 = _ans_2()
    pb.add(
        2,
        bucket="edge_mode",
        mode_tags=["thinned_arrivals", "interval"],
        params={
            "mode": "thinned_arrivals",
            "r": 4,
            "lambda_rate": 10.0,
            "p": 0.15,
            "c": 2.0,
            "query_mode": "interval",
            "u": 4.0,
            "v": 10.0,
        },
        question=(
            r"Network packets arrive at a router with independent inter-arrival times that are exponentially distributed "
            r"with rate $\lambda_{\text{rate}} = 10\text{ min}^{-1}$. Each arriving packet is independently flagged for inspection "
            r"with probability $p = 0.15$. Let $X$ (in minutes) be the waiting time until the $r = 4$-th flagged packet arrives, "
            r"and let $Y = 2 X$ be the inspection-window cost (with scaling factor $c = 2$). What is $\mathbb{P}(4 \le Y \le 10)$?"
        ),
        answer_exact="e^(-3)*(1 + 3 + 9/2 + 27/6) - e^(-7.5)*(1 + 7.5 + 7.5^2/2 + 7.5^3/6)",
        compute_fn=_ans_2,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Base inter-arrival times are i.i.d. $\mathrm{Exp}(10)$ with retention probability $p = 0.15$, target count $r = 4$, "
            r"and scaling $Y = c X$ with $c = 2$. We seek $\mathbb{P}(4 \le Y \le 10)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By Poisson/exponential thinning, the waiting time until the $r$-th retained event is $X \sim \Gamma(r, \alpha)$ "
            r"with rate $\alpha = p \lambda_{\text{rate}}$. Positive scaling $Y = c X$ yields $Y \sim \Gamma(r, \tilde{\alpha})$ "
            r"with scaled rate $\tilde{\alpha} = \alpha / c$. For integer $r$, $\mathbb{P}(u \le Y \le v) = \mathbb{P}(Y > u) - \mathbb{P}(Y > v)$ "
            r"using the Erlang survival sum."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Here $\alpha = 0.15 \times 10 = 1.5\text{ min}^{-1}$ and $\tilde{\alpha} = 1.5 / 2 = 0.75$. "
            r"With $u = 4$ and $v = 10$, $\tilde{\alpha} u = 3$ and $\tilde{\alpha} v = 7.5$. "
            r"Thus $\mathbb{P}(4 \le Y \le 10) = e^{-3}\sum_{k=0}^3 \frac{3^k}{k!} - e^{-7.5}\sum_{k=0}^3 \frac{7.5^k}{k!}$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$e^{-3}\left(1 + 3 + \frac{9}{2} + \frac{9}{2}\right) - e^{-7.5}\left(1 + 7.5 + \frac{7.5^2}{2} + \frac{7.5^3}{6}\right)$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v2)}."
        ),
    )

    # 3. edge_mode - thinned_arrivals, mean_multiple
    def _ans_3() -> float:
        r, k_mean = 10, 1.2
        return float(1.0 - scipy_gamma.cdf(k_mean * r, a=r, scale=1.0))

    v3 = _ans_3()
    pb.add(
        3,
        bucket="edge_mode",
        mode_tags=["thinned_arrivals", "mean_multiple"],
        params={
            "mode": "thinned_arrivals",
            "r": 10,
            "lambda_rate": 40.0,
            "p": 0.05,
            "c": 1.0,
            "query_mode": "mean_multiple",
            "k_mean": 1.2,
        },
        question=(
            r"Bottles pass a sensor on a bottling line with independent $\mathrm{Exp}(40)$ inter-arrival times "
            r"(rate $\lambda_{\text{rate}} = 40\text{ hr}^{-1}$). Each bottle is independently defective with probability $p = 0.05$. "
            r"Let $Y = X$ ($c = 1$) be the waiting time (in hours) until the $r = 10$-th defective bottle is detected. "
            r"What is the probability that $Y$ strictly exceeds $1.2$ times its expected value, i.e., $\mathbb{P}(Y > 1.2\,\mathbb{E}[Y])$?"
        ),
        answer_exact="e^(-12) * sum_{k=0}^{9} 12^k / k!",
        compute_fn=_ans_3,
        working=(
            "**1. Setup & Random Variables**\n"
            r"With $\lambda_{\text{rate}} = 40$, $p = 0.05$, $r = 10$, and $c = 1$, $Y = X$ is the waiting time to the $10$-th "
            r"retained event. We seek $\mathbb{P}(Y > 1.2\,\mathbb{E}[Y])$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By thinning, $Y \sim \Gamma(r, \alpha)$ with $\alpha = p\lambda_{\text{rate}}$ and $\mathbb{E}[Y] = \frac{r}{\alpha}$. "
            r"Therefore $\alpha \cdot k_{\text{mean}}\mathbb{E}[Y] = k_{\text{mean}} r$, so "
            r"$\mathbb{P}(Y > k_{\text{mean}}\mathbb{E}[Y]) = e^{-k_{\text{mean}} r} \sum_{k=0}^{r-1} \frac{(k_{\text{mean}} r)^k}{k!}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Here $\alpha = 0.05 \times 40 = 2.0\text{ hr}^{-1}$, $\mathbb{E}[Y] = 10/2 = 5\text{ hr}$, and $1.2\,\mathbb{E}[Y] = 6\text{ hr}$. "
            r"Since $\alpha \cdot 6 = 12$, $\mathbb{P}(Y > 6) = e^{-12}\sum_{k=0}^{9} \frac{12^k}{k!}$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$e^{-12}\sum_{k=0}^{9} \frac{12^k}{k!}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v3)}."
        ),
    )

    # 4. edge_mode - direct_gamma, mean_multiple (non-integer shape r = 2.5)
    def _ans_4() -> float:
        r, k_mean = 2.5, 0.8
        return float(1.0 - scipy_gamma.cdf(k_mean * r, a=r, scale=1.0))

    v4 = _ans_4()
    pb.add(
        4,
        bucket="edge_mode",
        mode_tags=["direct_gamma", "mean_multiple"],
        params={
            "mode": "direct_gamma",
            "r": 2.5,
            "lambda_rate": 1.5,
            "p": 1.0,
            "c": 4.0,
            "query_mode": "mean_multiple",
            "k_mean": 0.8,
        },
        question=(
            r"Let $X \sim \Gamma(2.5, 1.5)$ follow a Gamma distribution with shape $r = 2.5$ and rate $\lambda_{\text{rate}} = 1.5$ "
            r"(density $f(x) = \frac{1.5^{2.5}}{\Gamma(2.5)} x^{1.5} e^{-1.5 x}$ for $x \ge 0$), and define $Y = 4 X$ ($c = 4$). "
            r"What is $\mathbb{P}(Y > 0.8\,\mathbb{E}[Y])$?"
        ),
        answer_exact="1 - F_Gamma(2.0; 2.5, 1)",
        compute_fn=_ans_4,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X \sim \Gamma(2.5, 1.5)$ and $Y = 4 X$. We seek $\mathbb{P}(Y > 0.8\,\mathbb{E}[Y])$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By positive scaling, $Y \sim \Gamma(r, \tilde{\alpha})$ with $\tilde{\alpha} = \lambda_{\text{rate}}/c$ and "
            r"$\mathbb{E}[Y] = \frac{r}{\tilde{\alpha}}$. Moreover, $\tilde{\alpha} Y \sim \Gamma(r, 1)$, so "
            r"$\mathbb{P}(Y > k_{\text{mean}}\mathbb{E}[Y]) = 1 - F_\Gamma(k_{\text{mean}} r; r, 1) = \frac{1}{\Gamma(r)}\int_{k_{\text{mean}}r}^\infty t^{r-1}e^{-t}\,dt$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"With $r = 2.5$, $\tilde{\alpha} = 1.5/4 = 0.375$, $\mathbb{E}[Y] = 2.5/0.375 = 20/3$, and $k_{\text{mean}} = 0.8$, "
            r"the scaled threshold is $k_{\text{mean}} r = 0.8 \times 2.5 = 2.0$. "
            r"Thus $\mathbb{P}(Y > 0.8\,\mathbb{E}[Y]) = 1 - F_\Gamma(2.0; 2.5, 1)$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$1 - \frac{1}{\Gamma(2.5)}\int_0^2 t^{1.5} e^{-t}\,dt$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v4)}."
        ),
    )

    # 5. trap - gamma_rate_vs_scale_scaling
    def _ans_5() -> float:
        r = 3
        alpha_tilde = 0.5 / 10.0  # 0.05
        return float(scipy_gamma.cdf(80.0, a=r, scale=1.0 / alpha_tilde))

    v5 = _ans_5()
    pb.add(
        5,
        bucket="trap",
        trap_tag="gamma_rate_vs_scale_scaling",
        mode_tags=["direct_gamma", "interval"],
        params={
            "mode": "direct_gamma",
            "r": 3,
            "lambda_rate": 0.5,
            "p": 1.0,
            "c": 10.0,
            "query_mode": "interval",
            "u": 0.0,
            "v": 80.0,
        },
        question=(
            r"A repair crew's total job time $X$ (in hours) follows a Gamma distribution $\Gamma(3, 0.5)$ with shape $r = 3$ "
            r"and **rate** $\lambda_{\text{rate}} = 0.5\text{ hr}^{-1}$ (density $f(x) = \frac{0.5^3}{\Gamma(3)} x^2 e^{-0.5 x}$ for $x \ge 0$). "
            r"Each hour of work costs $c = 10$ dollars, so the total cost is $Y = 10 X$. "
            r"What is the probability $\mathbb{P}(0 \le Y \le 80)$ that the cost is at most $80$ dollars?"
        ),
        answer_exact="1 - 13*e^(-4)",
        compute_fn=_ans_5,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X \sim \Gamma(3, 0.5)$ in rate parameterization and $Y = 10 X$ ($c = 10$). We seek $\mathbb{P}(0 \le Y \le 80)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"When $X \sim \Gamma(r, \alpha)$ (rate $\alpha$), scaling by $c > 0$ divides the rate by $c$: "
            r"$Y = c X \sim \Gamma(r, \alpha / c)$ (do NOT multiply the rate by $c$). "
            r"For $r = 3$, $\mathbb{P}(Y \le v) = 1 - e^{-\tilde{\alpha} v}\bigl(1 + \tilde{\alpha} v + \frac{(\tilde{\alpha} v)^2}{2}\bigr)$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Here $\tilde{\alpha} = 0.5 / 10 = 0.05$, so $\tilde{\alpha} v = 0.05 \times 80 = 4$ (equivalently, $Y \le 80 \iff X \le 8$ with $0.5 \times 8 = 4$). "
            r"Thus $\mathbb{P}(0 \le Y \le 80) = 1 - e^{-4}(1 + 4 + 8) = 1 - 13 e^{-4}$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$1 - 13e^{-4}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v5)}."
        ),
    )

    # 6. trap - thinned_arrivals_r_vs_total_events
    def _ans_6() -> float:
        r = 3
        alpha_tilde = 8.0 * 0.25 / 1.0  # 2.0
        return float(1.0 - scipy_gamma.cdf(2.0, a=r, scale=1.0 / alpha_tilde))

    v6 = _ans_6()
    pb.add(
        6,
        bucket="trap",
        trap_tag="thinned_arrivals_r_vs_total_events",
        mode_tags=["thinned_arrivals", "interval"],
        params={
            "mode": "thinned_arrivals",
            "r": 3,
            "lambda_rate": 8.0,
            "p": 0.25,
            "c": 1.0,
            "query_mode": "interval",
            "u": 2.0,
            "v": None,
        },
        question=(
            r"System alerts arrive at a monitoring dashboard with independent $\mathrm{Exp}(8.0)$ inter-arrival times "
            r"(rate $\lambda_{\text{rate}} = 8.0\text{ hr}^{-1}$). Independently, each alert is critical with probability $p = 0.25$. "
            r"Let $Y = X$ ($c = 1$) be the waiting time (in hours) until the $r = 3$-rd critical alert. "
            r"What is the probability $\mathbb{P}(Y \ge 2.0)$ that it takes at least $2.0$ hours?"
        ),
        answer_exact="13*e^(-4)",
        compute_fn=_ans_6,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Alerts arrive at rate $\lambda_{\text{rate}} = 8.0\text{ hr}^{-1}$ and are independently retained as critical with "
            r"probability $p = 0.25$. We seek $\mathbb{P}(Y \ge 2.0)$ for the $r = 3$-rd critical alert."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By Poisson/exponential thinning, critical alerts occur with thinned rate $\alpha = p\lambda_{\text{rate}}$, "
            r"so $Y \sim \Gamma(r, p\lambda_{\text{rate}})$ (not $\Gamma(r, \lambda_{\text{rate}})$). "
            r"Hence $\mathbb{P}(Y \ge u) = e^{-\alpha u} \sum_{k=0}^{r-1} \frac{(\alpha u)^k}{k!}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"The thinned rate is $\alpha = 0.25 \times 8.0 = 2.0\text{ hr}^{-1}$, so $\alpha u = 2.0 \times 2.0 = 4$. "
            r"Therefore $\mathbb{P}(Y \ge 2.0) = e^{-4}\left(1 + 4 + \frac{16}{2}\right) = 13 e^{-4}$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$13 e^{-4}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v6)}."
        ),
    )

    # 7. twin of 001 - direct_gamma, interval
    def _ans_7() -> float:
        r, alpha = 4, 1.5
        return float(scipy_gamma.cdf(4.0, a=r, scale=1.0 / alpha) - scipy_gamma.cdf(1.5, a=r, scale=1.0 / alpha))

    v7 = _ans_7()
    pb.add(
        7,
        bucket="twin",
        twin_of="S05-G04-001",
        mode_tags=["direct_gamma", "interval"],
        params={
            "mode": "direct_gamma",
            "r": 4,
            "lambda_rate": 1.5,
            "p": 1.0,
            "c": 1.0,
            "query_mode": "interval",
            "u": 1.5,
            "v": 4.0,
        },
        question=(
            r"A remote weather buoy carries $r = 4$ identical power cells used one after another. "
            r"Each cell's lifetime is independent and exponentially distributed with rate $\lambda = 1.5\text{ yr}^{-1}$ "
            r"(mean $2/3\text{ yr}$), so the total operating time $Y = X$ follows $\Gamma(4, 1.5)$ with shape $r = 4$ and rate $\alpha = 1.5$. "
            r"What is $\mathbb{P}(1.5 \le Y \le 4.0)$?"
        ),
        answer_exact="e^(-2.25)*(1 + 2.25 + 2.25^2/2 + 2.25^3/6) - e^(-6)*(1 + 6 + 18 + 36)",
        compute_fn=_ans_7,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $Y = X \sim \Gamma(4, 1.5)$ ($r = 4, \alpha = 1.5, c = 1$). We seek $\mathbb{P}(1.5 \le Y \le 4.0)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Using the Erlang survival formula for $r = 4$, "
            r"$\mathbb{P}(u \le Y \le v) = e^{-\alpha u}\sum_{k=0}^{3}\frac{(\alpha u)^k}{k!} - e^{-\alpha v}\sum_{k=0}^{3}\frac{(\alpha v)^k}{k!}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"With $\alpha u = 1.5 \times 1.5 = 2.25$ and $\alpha v = 1.5 \times 4.0 = 6$, we obtain "
            r"$e^{-2.25}(1 + 2.25 + \frac{2.25^2}{2} + \frac{2.25^3}{6}) - e^{-6}(1 + 6 + 18 + 36)$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$e^{-2.25}\left(1 + 2.25 + \frac{2.25^2}{2} + \frac{2.25^3}{6}\right) - 61 e^{-6}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v7)}."
        ),
    )

    # 8. twin of 003 - thinned_arrivals, mean_multiple
    def _ans_8() -> float:
        r, k_mean = 8, 1.3
        return float(1.0 - scipy_gamma.cdf(k_mean * r, a=r, scale=1.0))

    v8 = _ans_8()
    pb.add(
        8,
        bucket="twin",
        twin_of="S05-G04-003",
        mode_tags=["thinned_arrivals", "mean_multiple"],
        params={
            "mode": "thinned_arrivals",
            "r": 8,
            "lambda_rate": 25.0,
            "p": 0.08,
            "c": 1.0,
            "query_mode": "mean_multiple",
            "k_mean": 1.3,
        },
        question=(
            r"Customer calls arrive at a support desk with independent $\mathrm{Exp}(25)$ inter-arrival times "
            r"(rate $\lambda_{\text{rate}} = 25\text{ hr}^{-1}$). Independently, each call requires tier-2 escalation with probability $p = 0.08$. "
            r"Let $Y = X$ ($c = 1$) be the waiting time (in hours) until the $r = 8$-th escalated call. "
            r"What is $\mathbb{P}(Y > 1.3\,\mathbb{E}[Y])$?"
        ),
        answer_exact="e^(-10.4) * sum_{k=0}^{7} 10.4^k / k!",
        compute_fn=_ans_8,
        working=(
            "**1. Setup & Random Variables**\n"
            r"With $\lambda_{\text{rate}} = 25$, $p = 0.08$, $r = 8$, and $c = 1$, $Y \sim \Gamma(8, p\lambda_{\text{rate}})$. "
            r"We seek $\mathbb{P}(Y > 1.3\,\mathbb{E}[Y])$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"The thinned rate is $\alpha = p\lambda_{\text{rate}}$ and $\mathbb{E}[Y] = r/\alpha$. "
            r"Hence $\mathbb{P}(Y > k_{\text{mean}}\mathbb{E}[Y]) = e^{-k_{\text{mean}} r}\sum_{k=0}^{r-1}\frac{(k_{\text{mean}} r)^k}{k!}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Here $\alpha = 0.08 \times 25 = 2.0\text{ hr}^{-1}$, $\mathbb{E}[Y] = 4\text{ hr}$, and $k_{\text{mean}} r = 1.3 \times 8 = 10.4$. "
            r"Thus $\mathbb{P}(Y > 1.3\,\mathbb{E}[Y]) = e^{-10.4}\sum_{k=0}^{7}\frac{10.4^k}{k!}$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$e^{-10.4}\sum_{k=0}^{7}\frac{10.4^k}{k!}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v8)}."
        ),
    )

    return pb.build_list()


if __name__ == "__main__":
    rows = build()
    print(f"Built {len(rows)} valid records for S05-G04.")
