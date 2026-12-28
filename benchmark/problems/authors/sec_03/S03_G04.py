"""S03-G04: General Discrete CDF/PMF Normalization, Jump-Point Intervals & Moment-Threshold Probabilities."""

from __future__ import annotations

from fractions import Fraction
import math
import sys
from pathlib import Path

ROOT = str(Path(__file__).resolve().parents[3])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from templates.author_lib import ProblemBuilder, fmt_p


def _solve_g04(
    spec_mode: str,
    transform: str,
    query_mode: str,
    x_vals: list[float] | None = None,
    cdf_vals: list[float] | None = None,
    weights: list[float] | None = None,
    x0: int | None = None,
    r: float | None = None,
    a: float | None = None,
    b: float | None = None,
    c: float | None = None,
    u: float | None = None,
    v: float | None = None,
    kappa: float | None = None,
) -> Fraction:
    if spec_mode == "unnorm_geom":
        assert x0 is not None and r is not None
        rf = Fraction(str(r))
        if query_mode == "point":
            assert u is not None
            ui = int(u)
            return Fraction(0) if ui < x0 else (1 - rf) * (rf ** (ui - x0))
        if query_mode == "half_open":
            assert u is not None and v is not None

            def fg(t: float) -> Fraction:
                if t < x0:
                    return Fraction(0)
                return 1 - (rf ** (math.floor(t) - x0 + 1))

            return fg(v) - fg(u)
        if query_mode == "closed":
            assert u is not None and v is not None

            def fg(t: float) -> Fraction:
                if t < x0:
                    return Fraction(0)
                return 1 - (rf ** (math.floor(t) - x0 + 1))

            def fg_minus(t: float) -> Fraction:
                if t <= x0:
                    return Fraction(0)
                return 1 - (rf ** (math.ceil(t) - x0))

            return fg(v) - fg_minus(u)
        raise ValueError(f"Unsupported query_mode {query_mode} for unnorm_geom")

    assert x_vals is not None
    xs = [Fraction(str(x)) for x in x_vals]
    if spec_mode == "cdf_step":
        assert cdf_vals is not None
        fs = [Fraction(str(f)) for f in cdf_vals]
        ps = [fs[0]] + [fs[i] - fs[i - 1] for i in range(1, len(fs))]
    elif spec_mode == "unnorm_finite":
        assert weights is not None
        ws = [Fraction(str(w)) for w in weights]
        tot = sum(ws)
        ps = [w / tot for w in ws]
    else:
        raise ValueError(spec_mode)

    assert sum(ps) == Fraction(1)

    def psi(x: Fraction) -> Fraction:
        if transform == "identity":
            return x
        if transform == "affine":
            assert a is not None and b is not None
            return Fraction(str(a)) * x + Fraction(str(b))
        if transform == "quad_abs":
            assert c is not None
            return x ** 2 - Fraction(str(c)) * abs(x)
        if transform == "signed_sq":
            return x * abs(x)
        raise ValueError(transform)

    if query_mode == "point":
        assert u is not None
        uf = Fraction(str(u))
        return sum((p for x, p in zip(xs, ps) if x == uf), Fraction(0))
    if query_mode == "half_open":
        assert u is not None and v is not None
        uf, vf = Fraction(str(u)), Fraction(str(v))
        return sum((p for x, p in zip(xs, ps) if uf < x <= vf), Fraction(0))
    if query_mode == "closed":
        assert u is not None and v is not None
        uf, vf = Fraction(str(u)), Fraction(str(v))
        return sum((p for x, p in zip(xs, ps) if uf <= x <= vf), Fraction(0))

    ys = [psi(x) for x in xs]
    mu_y = sum(y * p for y, p in zip(ys, ps))
    var_y = sum((y ** 2) * p for y, p in zip(ys, ps)) - mu_y ** 2
    if query_mode == "lotus_threshold":
        assert kappa is not None
        thr = Fraction(str(kappa)) * mu_y
        return sum((p for y, p in zip(ys, ps) if y > thr), Fraction(0))
    if query_mode == "std_dev":
        assert kappa is not None
        sig_y = math.sqrt(float(var_y))
        return sum((p for y, p in zip(ys, ps) if abs(float(y - mu_y)) >= kappa * sig_y), Fraction(0))
    raise ValueError(query_mode)


def build() -> list[dict]:
    pb = ProblemBuilder("S03-G04")

    # 1. baseline: cdf_step, identity, half_open
    def _ans_1() -> float:
        val = _solve_g04("cdf_step", "identity", "half_open", x_vals=[1, 3, 5, 8], cdf_vals=[0.2, 0.55, 0.85, 1.0], u=1, v=5)
        assert val == Fraction(13, 20)
        return float(val)

    v1 = _ans_1()
    pb.add(
        1,
        bucket="baseline",
        mode_tags=["cdf_step", "identity", "half_open"],
        params={
            "spec_mode": "cdf_step",
            "x_vals": [1, 3, 5, 8],
            "cdf_vals": [0.2, 0.55, 0.85, 1.0],
            "weights": None,
            "x0": None,
            "r": None,
            "transform": "identity",
            "a": None,
            "b": None,
            "c": None,
            "query_mode": "half_open",
            "u": 1,
            "v": 5,
            "kappa": None,
        },
        question=(
            r"A discrete random variable $X$ has right-continuous step CDF $F_X(x)$ given by "
            r"$F_X(x) = 0$ for $x < 1$, $F_X(x) = 0.20$ for $1 \le x < 3$, $F_X(x) = 0.55$ for $3 \le x < 5$, "
            r"$F_X(x) = 0.85$ for $5 \le x < 8$, and $F_X(x) = 1$ for $x \ge 8$. "
            r"What is the exact probability $\mathbb{P}(1 < X \le 5)$?"
        ),
        answer_exact="13/20",
        compute_fn=_ans_1,
        working=(
            "**1. Setup & Random Variables**\n"
            r"$X$ is a discrete random variable supported on $\{1, 3, 5, 8\}$ with the given right-continuous step CDF $F_X$. We seek $\mathbb{P}(1 < X \le 5)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By the fundamental CDF interval identity for any right-continuous CDF, $\mathbb{P}(u < X \le v) = F_X(v) - F_X(u)$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Substituting $u = 1$ and $v = 5$:"
            "\n"
            r"$$\mathbb{P}(1 < X \le 5) = F_X(5) - F_X(1) = 0.85 - 0.20 = 0.65 = \frac{13}{20}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{13}{20}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v1)}."
        ),
    )

    # 2. baseline: unnorm_finite, identity, point
    def _ans_2() -> float:
        val = _solve_g04("unnorm_finite", "identity", "point", x_vals=[1, 2, 3, 4], weights=[1, 4, 9, 16], u=3)
        assert val == Fraction(3, 10)
        return float(val)

    v2 = _ans_2()
    pb.add(
        2,
        bucket="baseline",
        mode_tags=["unnorm_finite", "identity", "point"],
        params={
            "spec_mode": "unnorm_finite",
            "x_vals": [1, 2, 3, 4],
            "cdf_vals": None,
            "weights": [1, 4, 9, 16],
            "x0": None,
            "r": None,
            "transform": "identity",
            "a": None,
            "b": None,
            "c": None,
            "query_mode": "point",
            "u": 3,
            "v": None,
            "kappa": None,
        },
        question=(
            r"A discrete random variable $X$ takes values in $\{1, 2, 3, 4\}$ with PMF $p_X(x) = k x^2$ for $x \in \{1, 2, 3, 4\}$, "
            r"where $k > 0$ is a normalization constant. What is the exact probability $\mathbb{P}(X = 3)$?"
        ),
        answer_exact="3/10",
        compute_fn=_ans_2,
        working=(
            "**1. Setup & Random Variables**\n"
            r"$X$ has support $\{1, 2, 3, 4\}$ and unnormalized weights $w(x) = x^2$, i.e., $(1, 4, 9, 16)$. We seek $p_X(3)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By PMF normalization, $\sum_{x=1}^4 k x^2 = 1 \implies k = \left(\sum_{x=1}^4 x^2\right)^{-1}$, and $p_X(3) = 9k$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Summing the weights gives $1 + 4 + 9 + 16 = 30$, so $k = \frac{1}{30}$. Therefore:"
            "\n"
            r"$$\mathbb{P}(X = 3) = \frac{9}{30} = \frac{3}{10}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{3}{10}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v2)}."
        ),
    )

    # 3. edge_mode: unnorm_geom, identity, half_open
    def _ans_3() -> float:
        val = _solve_g04("unnorm_geom", "identity", "half_open", x0=1, r=0.5, u=1, v=4)
        assert val == Fraction(7, 16)
        return float(val)

    v3 = _ans_3()
    pb.add(
        3,
        bucket="edge_mode",
        mode_tags=["unnorm_geom", "identity", "half_open"],
        params={
            "spec_mode": "unnorm_geom",
            "x_vals": None,
            "cdf_vals": None,
            "weights": None,
            "x0": 1,
            "r": 0.5,
            "transform": "identity",
            "a": None,
            "b": None,
            "c": None,
            "query_mode": "half_open",
            "u": 1,
            "v": 4,
            "kappa": None,
        },
        question=(
            r"A discrete random variable $X$ is supported on $\{1, 2, 3, \dots\}$ with PMF $p_X(x) = k (0.5)^x$ for $x \in \{1, 2, 3, \dots\}$. "
            r"What is the exact probability $\mathbb{P}(1 < X \le 4)$?"
        ),
        answer_exact="7/16",
        compute_fn=_ans_3,
        working=(
            "**1. Setup & Random Variables**\n"
            r"$X$ has support $\{1, 2, \dots\}$ and PMF $p_X(x) = k (0.5)^x$. We seek $\mathbb{P}(1 < X \le 4) = \mathbb{P}(X \in \{2, 3, 4\})$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Normalize via $\sum_{x=1}^\infty k r^x = k \frac{r}{1 - r} = 1 \implies k = \frac{1 - r}{r}$, then sum $p_X(x)$ for $x \in \{2, 3, 4\}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"For $r = 0.5$, $k = \frac{0.5}{0.5} = 1$, so $p_X(x) = (0.5)^x$. Thus:"
            "\n"
            r"$$\mathbb{P}(1 < X \le 4) = (0.5)^2 + (0.5)^3 + (0.5)^4 = \frac{1}{4} + \frac{1}{8} + \frac{1}{16} = \frac{7}{16}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{7}{16}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v3)}."
        ),
    )

    # 4. edge_mode: cdf_step, quad_abs, lotus_threshold
    def _ans_4() -> float:
        val = _solve_g04("cdf_step", "quad_abs", "lotus_threshold", x_vals=[-3, 0, 2, 5], cdf_vals=[0.25, 0.5, 0.75, 1.0], c=2, kappa=1.0)
        assert val == Fraction(1, 4)
        return float(val)

    v4 = _ans_4()
    pb.add(
        4,
        bucket="edge_mode",
        mode_tags=["cdf_step", "quad_abs", "lotus_threshold"],
        params={
            "spec_mode": "cdf_step",
            "x_vals": [-3, 0, 2, 5],
            "cdf_vals": [0.25, 0.5, 0.75, 1.0],
            "weights": None,
            "x0": None,
            "r": None,
            "transform": "quad_abs",
            "a": None,
            "b": None,
            "c": 2,
            "query_mode": "lotus_threshold",
            "u": None,
            "v": None,
            "kappa": 1.0,
        },
        question=(
            r"A discrete random variable $X$ has step CDF $F_X(x) = 0$ for $x < -3$, $0.25$ for $-3 \le x < 0$, "
            r"$0.50$ for $0 \le x < 2$, $0.75$ for $2 \le x < 5$, and $1$ for $x \ge 5$. "
            r"Define $Y = X^2 - 2|X|$ and $\mu_Y = \mathbb{E}[Y]$. "
            r"What is the exact probability $\mathbb{P}(Y > \mu_Y)$?"
        ),
        answer_exact="1/4",
        compute_fn=_ans_4,
        working=(
            "**1. Setup & Random Variables**\n"
            r"$X$ takes values in $\{-3, 0, 2, 5\}$ with jump probabilities $p_X(x_i) = F_i - F_{i-1}$. We define $Y = \psi(X) = X^2 - 2|X|$ and seek $\mathbb{P}(Y > \mu_Y)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Recover the PMF from CDF jumps and apply discrete LOTUS: $\mu_Y = \sum_{i} (x_i^2 - 2|x_i|) p_X(x_i)$, then sum $p_X(x_i)$ over $\{x_i : \psi(x_i) > \mu_Y\}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Each jump has probability $0.25 = \frac{1}{4}$. Evaluating $\psi(x) = x^2 - 2|x|$:"
            "\n"
            r"- $x = -3$: $\psi(-3) = 9 - 6 = 3$;"
            "\n"
            r"- $x = 0$: $\psi(0) = 0$;"
            "\n"
            r"- $x = 2$: $\psi(2) = 4 - 4 = 0$;"
            "\n"
            r"- $x = 5$: $\psi(5) = 25 - 10 = 15$."
            "\n"
            r"Thus $\mu_Y = \frac{1}{4}(3 + 0 + 0 + 15) = \frac{18}{4} = 4.5$. "
            r"Only $x = 5$ has $\psi(5) = 15 > 4.5$, so $\mathbb{P}(Y > \mu_Y) = p_X(5) = \frac{1}{4}$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{1}{4}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v4)}."
        ),
    )

    # 5. edge_mode: unnorm_finite, signed_sq, lotus_threshold
    def _ans_5() -> float:
        val = _solve_g04("unnorm_finite", "signed_sq", "lotus_threshold", x_vals=[-2, -1, 1, 3], weights=[2, 3, 3, 2], kappa=1.0)
        assert val == Fraction(1, 5)
        return float(val)

    v5 = _ans_5()
    pb.add(
        5,
        bucket="edge_mode",
        mode_tags=["unnorm_finite", "signed_sq", "lotus_threshold"],
        params={
            "spec_mode": "unnorm_finite",
            "x_vals": [-2, -1, 1, 3],
            "cdf_vals": None,
            "weights": [2, 3, 3, 2],
            "x0": None,
            "r": None,
            "transform": "signed_sq",
            "a": None,
            "b": None,
            "c": None,
            "query_mode": "lotus_threshold",
            "u": None,
            "v": None,
            "kappa": 1.0,
        },
        question=(
            r"A discrete random variable $X$ takes values in $\{-2, -1, 1, 3\}$ with probabilities proportional to $(2, 3, 3, 2)$, respectively. "
            r"Define $Y = X|X|$ and $\mu_Y = \mathbb{E}[Y]$. "
            r"What is the exact probability that $Y > \mu_Y$?"
        ),
        answer_exact="1/5",
        compute_fn=_ans_5,
        working=(
            "**1. Setup & Random Variables**\n"
            r"$X$ has support $\{-2, -1, 1, 3\}$ with unnormalized weights $(2, 3, 3, 2)$. Let $Y = \psi(X) = X|X|$. We seek $\mathbb{P}(Y > \mu_Y)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Normalize the PMF by dividing by $\sum w_i$, compute $\mu_Y = \sum x_i|x_i| p_X(x_i)$ via LOTUS, and sum $p_X(x_i)$ where $x_i|x_i| > \mu_Y$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"The sum of weights is $2 + 3 + 3 + 2 = 10$, so $p_X = (0.2, 0.3, 0.3, 0.2)$. "
            r"The transformed values are $\psi(-2) = -4$, $\psi(-1) = -1$, $\psi(1) = 1$, and $\psi(3) = 9$. "
            r"Hence:"
            "\n"
            r"$$\mu_Y = (-4)(0.2) + (-1)(0.3) + (1)(0.3) + (9)(0.2) = -0.8 - 0.3 + 0.3 + 1.8 = 1.0.$$"
            "\n"
            r"Only $x = 3$ satisfies $\psi(3) = 9 > 1.0$ (note $\psi(1) = 1$ is not strictly greater than $1.0$), so $\mathbb{P}(Y > \mu_Y) = p_X(3) = 0.2 = \frac{1}{5}$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{1}{5}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v5)}."
        ),
    )

    # 6. edge_mode: unnorm_finite, affine, std_dev
    def _ans_6() -> float:
        val = _solve_g04("unnorm_finite", "affine", "std_dev", x_vals=[0, 2, 4, 6], weights=[1, 2, 2, 1], a=-3, b=5, kappa=1.0)
        assert val == Fraction(1, 3)
        return float(val)

    v6 = _ans_6()
    pb.add(
        6,
        bucket="edge_mode",
        mode_tags=["unnorm_finite", "affine", "std_dev"],
        params={
            "spec_mode": "unnorm_finite",
            "x_vals": [0, 2, 4, 6],
            "cdf_vals": None,
            "weights": [1, 2, 2, 1],
            "x0": None,
            "r": None,
            "transform": "affine",
            "a": -3,
            "b": 5,
            "c": None,
            "query_mode": "std_dev",
            "u": None,
            "v": None,
            "kappa": 1.0,
        },
        question=(
            r"A discrete random variable $X$ takes values in $\{0, 2, 4, 6\}$ with probabilities proportional to $(1, 2, 2, 1)$, respectively. "
            r"Define $Y = -3X + 5$, with mean $\mu_Y = \mathbb{E}[Y]$ and standard deviation $\sigma_Y = \sqrt{\mathbb{V}(Y)}$. "
            r"What is the exact probability that $|Y - \mu_Y| \ge \sigma_Y$?"
        ),
        answer_exact="1/3",
        compute_fn=_ans_6,
        working=(
            "**1. Setup & Random Variables**\n"
            r"$X$ has support $\{0, 2, 4, 6\}$ and weights $(1, 2, 2, 1)$. Let $Y = -3X + 5$. We seek $\mathbb{P}(|Y - \mu_Y| \ge \sigma_Y)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Normalize $p_X$, compute $\mu_X = \mathbb{E}[X]$ and $\mathbb{V}(X) = \mathbb{E}[X^2] - \mu_X^2$, and use $\mu_Y = a\mu_X + b$ and $\sigma_Y = |a|\sqrt{\mathbb{V}(X)}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Total weight is $6$, so $p_X = \left(\frac{1}{6}, \frac{1}{3}, \frac{1}{3}, \frac{1}{6}\right)$. By symmetry, $\mu_X = 3$, and "
            r"$\mathbb{E}[X^2] = 0 + 4(\frac{1}{3}) + 16(\frac{1}{3}) + 36(\frac{1}{6}) = \frac{4 + 16 + 18}{3} = \frac{38}{3}$, so "
            r"$\mathbb{V}(X) = \frac{38}{3} - 9 = \frac{11}{3}$. "
            r"Hence $\mu_Y = -3(3) + 5 = -4$, $\mathbb{V}(Y) = (-3)^2 \cdot \frac{11}{3} = 33$, and $\sigma_Y = \sqrt{33} \approx 5.744563$. "
            r"The values of $Y$ are $(5, -1, -7, -13)$, with $|Y - (-4)| = (9, 3, 3, 9)$. "
            r"Comparing with $\sqrt{33} \approx 5.745$, only $X \in \{0, 6\}$ ($|Y + 4| = 9$) satisfy the inequality, giving $\mathbb{P}(|Y - \mu_Y| \ge \sigma_Y) = \frac{1}{6} + \frac{1}{6} = \frac{1}{3}$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{1}{3}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v6)}."
        ),
    )

    # 7. edge_mode: unnorm_geom, affine, closed
    def _ans_7() -> float:
        val = _solve_g04("unnorm_geom", "affine", "closed", x0=2, r=0.4, a=2, b=1, u=2, v=4)
        assert val == Fraction(117, 125)
        return float(val)

    v7 = _ans_7()
    pb.add(
        7,
        bucket="edge_mode",
        mode_tags=["unnorm_geom", "affine", "closed"],
        params={
            "spec_mode": "unnorm_geom",
            "x_vals": None,
            "cdf_vals": None,
            "weights": None,
            "x0": 2,
            "r": 0.4,
            "transform": "affine",
            "a": 2,
            "b": 1,
            "c": None,
            "query_mode": "closed",
            "u": 2,
            "v": 4,
            "kappa": None,
        },
        question=(
            r"A discrete random variable $X$ is supported on $\{2, 3, 4, \dots\}$ with PMF $p_X(x) = k (0.4)^x$ for $x \in \{2, 3, 4, \dots\}$ "
            r"(and let $Y = 2X + 1$ be an auxiliary linear cost). "
            r"What is the exact probability $\mathbb{P}(2 \le X \le 4)$?"
        ),
        answer_exact="117/125",
        compute_fn=_ans_7,
        working=(
            "**1. Setup & Random Variables**\n"
            r"$X$ has support $\{2, 3, \dots\}$ and PMF $p_X(x) = k(0.4)^x$. We seek $\mathbb{P}(2 \le X \le 4)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Normalize via $\sum_{x=x_0}^\infty k r^x = k \frac{r^{x_0}}{1 - r} = 1 \implies p_X(x) = (1 - r) r^{x - x_0}$ for $x \ge x_0$, then sum over $x \in \{2, 3, 4\}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"With $x_0 = 2$ and $r = 0.4$, $p_X(x) = 0.6 \cdot (0.4)^{x - 2}$ for $x \ge 2$. Therefore:"
            "\n"
            r"$$\mathbb{P}(2 \le X \le 4) = 0.6\left(1 + 0.4 + 0.4^2\right) = 0.6(1.56) = 0.936 = \frac{117}{125}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{117}{125}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v7)}."
        ),
    )

    # 8. trap: cdf_step, identity, closed (half_open_vs_closed_jump)
    def _ans_8() -> float:
        val = _solve_g04("cdf_step", "identity", "closed", x_vals=[-2, 1, 4, 7], cdf_vals=[0.15, 0.45, 0.8, 1.0], u=1, v=4)
        assert val == Fraction(13, 20)
        return float(val)

    v8 = _ans_8()
    pb.add(
        8,
        bucket="trap",
        trap_tag="half_open_vs_closed_jump",
        mode_tags=["cdf_step", "identity", "closed"],
        params={
            "spec_mode": "cdf_step",
            "x_vals": [-2, 1, 4, 7],
            "cdf_vals": [0.15, 0.45, 0.8, 1.0],
            "weights": None,
            "x0": None,
            "r": None,
            "transform": "identity",
            "a": None,
            "b": None,
            "c": None,
            "query_mode": "closed",
            "u": 1,
            "v": 4,
            "kappa": None,
        },
        question=(
            r"A discrete random variable $X$ has right-continuous step CDF $F_X(x) = 0$ for $x < -2$, $0.15$ for $-2 \le x < 1$, "
            r"$0.45$ for $1 \le x < 4$, $0.80$ for $4 \le x < 7$, and $1$ for $x \ge 7$. "
            r"What is the exact probability $\mathbb{P}(1 \le X \le 4)$?"
        ),
        answer_exact="13/20",
        compute_fn=_ans_8,
        working=(
            "**1. Setup & Random Variables**\n"
            r"$X$ is supported on $\{-2, 1, 4, 7\}$ with the given right-continuous step CDF $F_X$. We seek $\mathbb{P}(1 \le X \le 4)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"For a closed interval $[u, v]$, we must subtract the left-hand limit $F_X(u-)$ rather than $F_X(u)$: $\mathbb{P}(u \le X \le v) = F_X(v) - F_X(u-)$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"At $u = 1$, $F_X(1-) = 0.15$ (whereas $F_X(1) = 0.45$), and $F_X(4) = 0.80$. Thus:"
            "\n"
            r"$$\mathbb{P}(1 \le X \le 4) = F_X(4) - F_X(1-) = 0.80 - 0.15 = 0.65 = \frac{13}{20}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{13}{20}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v8)}."
        ),
    )

    # 9. trap: unnorm_geom, identity, point (unnorm_geom_nonzero_start)
    def _ans_9() -> float:
        val = _solve_g04("unnorm_geom", "identity", "point", x0=2, r=0.6, u=3)
        assert val == Fraction(6, 25)
        return float(val)

    v9 = _ans_9()
    pb.add(
        9,
        bucket="trap",
        trap_tag="unnorm_geom_nonzero_start",
        mode_tags=["unnorm_geom", "identity", "point"],
        params={
            "spec_mode": "unnorm_geom",
            "x_vals": None,
            "cdf_vals": None,
            "weights": None,
            "x0": 2,
            "r": 0.6,
            "transform": "identity",
            "a": None,
            "b": None,
            "c": None,
            "query_mode": "point",
            "u": 3,
            "v": None,
            "kappa": None,
        },
        question=(
            r"A discrete random variable $X$ is supported on $\{2, 3, 4, \dots\}$ with PMF $p_X(x) = k (0.6)^x$ for $x \in \{2, 3, 4, \dots\}$, "
            r"where $k > 0$ is a normalization constant. What is the exact probability $\mathbb{P}(X = 3)$?"
        ),
        answer_exact="6/25",
        compute_fn=_ans_9,
        working=(
            "**1. Setup & Random Variables**\n"
            r"$X$ has support starting at $x_0 = 2$, i.e., $\{2, 3, 4, \dots\}$, with $p_X(x) = k(0.6)^x$. We seek $p_X(3)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Normalize over $\{2, 3, \dots\}$: $\sum_{x=2}^\infty k r^x = k \frac{r^2}{1 - r} = 1 \implies k = \frac{1 - r}{r^2}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"With $r = 0.6 = \frac{3}{5}$, $k = \frac{0.4}{0.36} = \frac{10}{9}$. Thus:"
            "\n"
            r"$$p_X(3) = \frac{10}{9} (0.6)^3 = \frac{10}{9} \cdot \frac{27}{125} = \frac{6}{25} = 0.24.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{6}{25}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v9)}."
        ),
    )

    # 10. trap: cdf_step, affine, std_dev (negative_affine_std_dev_sign)
    def _ans_10() -> float:
        val = _solve_g04("cdf_step", "affine", "std_dev", x_vals=[-2, 0, 2, 6], cdf_vals=[0.2, 0.5, 0.8, 1.0], a=-2, b=10, kappa=1.0)
        assert val == Fraction(2, 5)
        return float(val)

    v10 = _ans_10()
    pb.add(
        10,
        bucket="trap",
        trap_tag="negative_affine_std_dev_sign",
        mode_tags=["cdf_step", "affine", "std_dev"],
        params={
            "spec_mode": "cdf_step",
            "x_vals": [-2, 0, 2, 6],
            "cdf_vals": [0.2, 0.5, 0.8, 1.0],
            "weights": None,
            "x0": None,
            "r": None,
            "transform": "affine",
            "a": -2,
            "b": 10,
            "c": None,
            "query_mode": "std_dev",
            "u": None,
            "v": None,
            "kappa": 1.0,
        },
        question=(
            r"A discrete random variable $X$ has step CDF $F_X(x) = 0$ for $x < -2$, $0.20$ for $-2 \le x < 0$, "
            r"$0.50$ for $0 \le x < 2$, $0.80$ for $2 \le x < 6$, and $1$ for $x \ge 6$. "
            r"Define $Y = -2X + 10$, with mean $\mu_Y = \mathbb{E}[Y]$ and standard deviation $\sigma_Y = \sqrt{\mathbb{V}(Y)}$. "
            r"What is the exact probability that $|Y - \mu_Y| \ge \sigma_Y$?"
        ),
        answer_exact="2/5",
        compute_fn=_ans_10,
        working=(
            "**1. Setup & Random Variables**\n"
            r"$X$ has support $\{-2, 0, 2, 6\}$ with PMF $(0.2, 0.3, 0.3, 0.2)$ from the CDF jumps. Let $Y = -2X + 10$. We seek $\mathbb{P}(|Y - \mu_Y| \ge \sigma_Y)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Using affine scaling: $\mu_Y = -2\mu_X + 10$ and $\mathbb{V}(Y) = (-2)^2 \mathbb{V}(X) = 4\mathbb{V}(X)$, so $\sigma_Y = 2\sigma_X > 0$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"We compute $\mu_X = (-2)(0.2) + 0(0.3) + 2(0.3) + 6(0.2) = 1.4 = \frac{7}{5}$, and "
            r"$\mathbb{E}[X^2] = 4(0.2) + 0 + 4(0.3) + 36(0.2) = 9.2$, so $\mathbb{V}(X) = 9.2 - 1.96 = 7.24 = \frac{181}{25}$. "
            r"Thus $\mu_Y = -2(1.4) + 10 = 7.2 = \frac{36}{5}$, $\mathbb{V}(Y) = 4(7.24) = 28.96 = \frac{724}{25}$, and $\sigma_Y = \frac{\sqrt{724}}{5} \approx 5.381450$. "
            r"Note that $|Y - \mu_Y| = 2|X - 1.4| \ge 2\sigma_X \iff |X - 1.4| \ge \sigma_X \approx 2.690725$. "
            r"Checking $x \in \{-2, 0, 2, 6\}$: $|-2 - 1.4| = 3.4 \ge 2.691$ (yes), $|0 - 1.4| = 1.4$ (no), $|2 - 1.4| = 0.6$ (no), $|6 - 1.4| = 4.6 \ge 2.691$ (yes). "
            r"Hence $\mathbb{P}(|Y - \mu_Y| \ge \sigma_Y) = p_X(-2) + p_X(6) = 0.2 + 0.2 = \frac{2}{5}$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{2}{5}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v10)}."
        ),
    )

    # 11. twin of S03-G04-001: cdf_step, identity, half_open
    def _ans_11() -> float:
        val = _solve_g04("cdf_step", "identity", "half_open", x_vals=[0, 2, 5, 9], cdf_vals=[0.15, 0.45, 0.75, 1.0], u=2, v=5)
        assert val == Fraction(3, 10)
        return float(val)

    v11 = _ans_11()
    pb.add(
        11,
        bucket="twin",
        twin_of="S03-G04-001",
        mode_tags=["cdf_step", "identity", "half_open"],
        params={
            "spec_mode": "cdf_step",
            "x_vals": [0, 2, 5, 9],
            "cdf_vals": [0.15, 0.45, 0.75, 1.0],
            "weights": None,
            "x0": None,
            "r": None,
            "transform": "identity",
            "a": None,
            "b": None,
            "c": None,
            "query_mode": "half_open",
            "u": 2,
            "v": 5,
            "kappa": None,
        },
        question=(
            r"A discrete random variable $X$ modeling daily server downtime minutes has right-continuous step CDF "
            r"$F_X(x) = 0$ for $x < 0$, $0.15$ for $0 \le x < 2$, $0.45$ for $2 \le x < 5$, "
            r"$0.75$ for $5 \le x < 9$, and $1$ for $x \ge 9$. "
            r"What is the exact probability $\mathbb{P}(2 < X \le 5)$?"
        ),
        answer_exact="3/10",
        compute_fn=_ans_11,
        working=(
            "**1. Setup & Random Variables**\n"
            r"$X$ is supported on $\{0, 2, 5, 9\}$ with the given right-continuous step CDF $F_X$. We seek $\mathbb{P}(2 < X \le 5)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By the CDF interval identity, $\mathbb{P}(u < X \le v) = F_X(v) - F_X(u)$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Substituting $u = 2$ and $v = 5$:"
            "\n"
            r"$$\mathbb{P}(2 < X \le 5) = F_X(5) - F_X(2) = 0.75 - 0.45 = 0.30 = \frac{3}{10}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{3}{10}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v11)}."
        ),
    )

    # 12. twin of S03-G04-008: cdf_step, identity, closed
    def _ans_12() -> float:
        val = _solve_g04("cdf_step", "identity", "closed", x_vals=[-1, 2, 5, 8], cdf_vals=[0.2, 0.5, 0.85, 1.0], u=2, v=5)
        assert val == Fraction(13, 20)
        return float(val)

    v12 = _ans_12()
    pb.add(
        12,
        bucket="twin",
        twin_of="S03-G04-008",
        mode_tags=["cdf_step", "identity", "closed"],
        params={
            "spec_mode": "cdf_step",
            "x_vals": [-1, 2, 5, 8],
            "cdf_vals": [0.2, 0.5, 0.85, 1.0],
            "weights": None,
            "x0": None,
            "r": None,
            "transform": "identity",
            "a": None,
            "b": None,
            "c": None,
            "query_mode": "closed",
            "u": 2,
            "v": 5,
            "kappa": None,
        },
        question=(
            r"A discrete random variable $X$ representing net shipping adjustments has right-continuous step CDF "
            r"$F_X(x) = 0$ for $x < -1$, $0.20$ for $-1 \le x < 2$, $0.50$ for $2 \le x < 5$, "
            r"$0.85$ for $5 \le x < 8$, and $1$ for $x \ge 8$. "
            r"What is the exact probability $\mathbb{P}(2 \le X \le 5)$?"
        ),
        answer_exact="13/20",
        compute_fn=_ans_12,
        working=(
            "**1. Setup & Random Variables**\n"
            r"$X$ is supported on $\{-1, 2, 5, 8\}$ with the given right-continuous step CDF $F_X$. We seek $\mathbb{P}(2 \le X \le 5)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"For a closed interval $[u, v]$, $\mathbb{P}(u \le X \le v) = F_X(v) - F_X(u-)$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"At $u = 2$, $F_X(2-) = 0.20$, and $F_X(5) = 0.85$. Thus:"
            "\n"
            r"$$\mathbb{P}(2 \le X \le 5) = F_X(5) - F_X(2-) = 0.85 - 0.20 = 0.65 = \frac{13}{20}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{13}{20}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v12)}."
        ),
    )

    return pb.build_list()


if __name__ == "__main__":
    rows = build()
    print(f"Built {len(rows)} valid records for S03-G04.")
