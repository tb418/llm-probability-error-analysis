"""S06-G05: Bivariate Normal & Correlated Normal Linear Combinations."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
from scipy import integrate
from scipy.stats import multivariate_normal, norm

ROOT = str(Path(__file__).resolve().parents[3])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from templates.author_lib import ProblemBuilder, fmt_p


def build() -> list[dict]:
    pb = ProblemBuilder("S06-G05")

    # 1. baseline: conditional_normal, ge
    # mu=[100, 75], sx=10, sy=8, rho=0.6 => cov=[[100, 48], [48, 64]], x0=108, t=80, op_e='ge', eps=0.2
    def _ans_1() -> float:
        mu_x, mu_y, sx, sy, rho = 100.0, 75.0, 10.0, 8.0, 0.6
        x0, t = 108.0, 80.0
        mu_cond = mu_y + rho * (sy / sx) * (x0 - mu_x)  # 75 + 0.6*0.8*8 = 78.84
        sd_cond = sy * math.sqrt(1.0 - rho**2)  # 8 * 0.8 = 6.4
        z = (t - mu_cond) / sd_cond
        return float(1.0 - norm.cdf(z))

    v1 = _ans_1()
    pb.add(
        1,
        bucket="baseline",
        mode_tags=["conditional_normal", "ge"],
        params={
            "k": 2,
            "mu": [100.0, 75.0],
            "cov": [[100.0, 48.0], [48.0, 64.0]],
            "query_type": "conditional_normal",
            "x0": 108.0,
            "t": 80.0,
            "op_e": "ge",
            "eps": 0.2,
        },
        question=(
            r"Midterm score $X$ and final exam score $Y$ are jointly normally distributed as "
            r"$\mathrm{N}_2(\vec{\mu}, \Sigma)$ with mean vector $\vec{\mu} = (100, 75)^\top$ and covariance matrix "
            r"$\Sigma = \begin{pmatrix} 100 & 48 \\ 48 & 64 \end{pmatrix}$ (so $\mathrm{Var}(X)=100$, $\mathrm{Var}(Y)=64$, "
            r"and $\mathrm{Cov}(X, Y) = 48$). Find the exact conditional probability $\mathbb{P}(Y \ge 80 \mid X = 108)$."
        ),
        answer_exact="1 - Phi((80 - 78.84)/6.4) = 1 - Phi(0.18125)",
        compute_fn=_ans_1,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $(X, Y)^\top \sim \mathrm{N}_2(\vec{\mu}, \Sigma)$ with $\mu_X = 100$, $\mu_Y = 75$, "
            r"$\sigma_X = 10$, $\sigma_Y = 8$, and $\rho = \frac{48}{10 \cdot 8} = 0.6$. "
            r"We seek $\mathbb{P}(Y \ge 80 \mid X = 108)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"For a Bivariate Normal pair, the conditional distribution is Normal:"
            "\n"
            r"$$Y \mid \{X = x_0\} \sim \mathrm{N}\!\left(\mu_Y + \rho\frac{\sigma_Y}{\sigma_X}(x_0 - \mu_X),\; \sigma_Y^2(1 - \rho^2)\right).$$"
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Substituting $x_0 = 108$:"
            "\n"
            r"$$\mu_{Y \mid 108} = 75 + 0.6 \cdot \frac{8}{10}(108 - 100) = 75 + 3.84 = 78.84, \qquad "
            r"\sigma_{Y \mid 108} = 8\sqrt{1 - 0.6^2} = 8(0.8) = 6.4.$$"
            "\n"
            r"Standardizing at $t = 80$ gives $z = \frac{80 - 78.84}{6.4} = \frac{1.16}{6.4} = 0.18125$, so "
            r"$\mathbb{P}(Y \ge 80 \mid X = 108) = 1 - \Phi(0.18125)$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$1 - \Phi(0.18125)$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating $1 - \\Phi(0.18125)$ gives {fmt_p(v1)}."
        ),
    )

    # 2. edge_mode: joint_quadrant_rect (quadrant X <= 12, Y <= 22, rho=0.5)
    def _ans_2() -> float:
        mu = [10.0, 20.0]
        cov = [[4.0, 3.0], [3.0, 9.0]]  # sx=2, sy=3, rho=0.5
        val = float(multivariate_normal.cdf([12.0, 22.0], mean=mu, cov=cov))
        # Cross-check with 1D integral: int_{-inf}^{1} phi(z) Phi((2/3 - 0.5*z)/sqrt(0.75)) dz
        num, _ = integrate.quad(
            lambda z: norm.pdf(z) * norm.cdf((2.0 / 3.0 - 0.5 * z) / math.sqrt(0.75)),
            -10.0,
            1.0,
        )
        assert abs(val - num) < 1e-8
        return val

    v2 = _ans_2()
    pb.add(
        2,
        bucket="edge_mode",
        mode_tags=["joint_quadrant_rect"],
        params={
            "k": 2,
            "mu": [10.0, 20.0],
            "cov": [[4.0, 3.0], [3.0, 9.0]],
            "query_type": "joint_quadrant_rect",
            "x0": 12.0,
            "y0": 22.0,
        },
        question=(
            r"A bivariate normal vector $(X, Y)^\top \sim \mathrm{N}_2(\vec{\mu}, \Sigma)$ has "
            r"$\vec{\mu} = (10, 20)^\top$ and covariance matrix $\Sigma = \begin{pmatrix} 4 & 3 \\ 3 & 9 \end{pmatrix}$ "
            r"(variances $4$ and $9$, covariance $3$). Find the joint quadrant probability $\mathbb{P}(X \le 12,\, Y \le 22)$."
        ),
        answer_exact="Phi_2(1, 2/3; 0.5)",
        compute_fn=_ans_2,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $(X, Y)^\top \sim \mathrm{N}_2(\vec{\mu}, \Sigma)$ with $\mu_X = 10, \sigma_X = 2$, "
            r"$\mu_Y = 20, \sigma_Y = 3$, and $\rho = \frac{3}{2 \cdot 3} = 0.5$. We seek $\mathbb{P}(X \le 12,\, Y \le 22)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Standardize $Z_1 = \frac{X - \mu_X}{\sigma_X}$ and $Z_2 = \frac{Y - \mu_Y}{\sigma_Y}$ so $(Z_1, Z_2)$ is "
            r"standard bivariate normal with correlation $\rho = 0.5$, giving $\mathbb{P}(X \le x_0, Y \le y_0) = \Phi_2(z_1, z_2; \rho)$:"
            "\n"
            r"$$\Phi_2(z_1, z_2; \rho) = \int_{-\infty}^{z_1} \phi(u)\,\Phi\!\left(\frac{z_2 - \rho u}{\sqrt{1 - \rho^2}}\right)du.$$"
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Here $z_1 = \frac{12 - 10}{2} = 1$ and $z_2 = \frac{22 - 20}{3} = \frac{2}{3}$, with $\sqrt{1 - \rho^2} = \frac{\sqrt{3}}{2}$. Thus:"
            "\n"
            r"$$\mathbb{P}(X \le 12,\, Y \le 22) = \Phi_2\!\left(1, \frac{2}{3}; 0.5\right) "
            r"= \int_{-\infty}^{1} \phi(u)\,\Phi\!\left(\frac{2/3 - 0.5u}{\sqrt{3}/2}\right)du.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\Phi_2(1, 2/3; 0.5)$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the bivariate normal CDF gives {fmt_p(v2)}."
        ),
    )

    # 3. edge_mode: joint_quadrant_rect (rectangle: a_x <= X <= b_x, a_y <= Y <= b_y, rho = -0.4)
    def _ans_3() -> float:
        mu = [0.0, 0.0]
        cov = [[1.0, -0.4], [-0.4, 1.0]]
        f_bb = float(multivariate_normal.cdf([1.0, 1.0], mean=mu, cov=cov))
        f_ab = float(multivariate_normal.cdf([-0.5, 1.0], mean=mu, cov=cov))
        f_ba = float(multivariate_normal.cdf([1.0, -0.5], mean=mu, cov=cov))
        f_aa = float(multivariate_normal.cdf([-0.5, -0.5], mean=mu, cov=cov))
        val = f_bb - f_ab - f_ba + f_aa
        num, _ = integrate.dblquad(
            lambda y, x: multivariate_normal.pdf([x, y], mean=mu, cov=cov),
            -0.5,
            1.0,
            -0.5,
            1.0,
        )
        assert abs(val - num) < 1e-7
        return val

    v3 = _ans_3()
    pb.add(
        3,
        bucket="edge_mode",
        mode_tags=["joint_quadrant_rect"],
        params={
            "k": 2,
            "mu": [0.0, 0.0],
            "cov": [[1.0, -0.4], [-0.4, 1.0]],
            "query_type": "joint_quadrant_rect",
            "a_x": -0.5,
            "b_x": 1.0,
            "a_y": -0.5,
            "b_y": 1.0,
        },
        question=(
            r"Let $(X, Y)^\top \sim \mathrm{N}_2(\vec{0}, \Sigma)$ be standard bivariate normal with correlation "
            r"$\rho = -0.4$, i.e., $\Sigma = \begin{pmatrix} 1 & -0.4 \\ -0.4 & 1 \end{pmatrix}$. "
            r"Find the rectangular probability $\mathbb{P}(-0.5 \le X \le 1.0,\, -0.5 \le Y \le 1.0)$."
        ),
        answer_exact="Phi_2(1,1;-0.4) - 2*Phi_2(-0.5,1;-0.4) + Phi_2(-0.5,-0.5;-0.4)",
        compute_fn=_ans_3,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $(X, Y)^\top$ be standard bivariate normal with $\rho = -0.4$. "
            r"We seek $\mathbb{P}(-0.5 \le X \le 1.0,\, -0.5 \le Y \le 1.0)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By inclusion–exclusion on the bivariate normal CDF $\Phi_2(\cdot, \cdot; \rho)$:"
            "\n"
            r"$$\mathbb{P}(a_X \le X \le b_X,\, a_Y \le Y \le b_Y) = \Phi_2(b_X, b_Y; \rho) - \Phi_2(a_X, b_Y; \rho) - \Phi_2(b_X, a_Y; \rho) + \Phi_2(a_X, a_Y; \rho).$$"
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"By symmetry of $(X, Y)$, $\Phi_2(-0.5, 1; -0.4) = \Phi_2(1, -0.5; -0.4)$, so:"
            "\n"
            r"$$\mathbb{P}(-0.5 \le X \le 1,\, -0.5 \le Y \le 1) = \Phi_2(1, 1; -0.4) - 2\Phi_2(-0.5, 1; -0.4) + \Phi_2(-0.5, -0.5; -0.4).$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\Phi_2(1, 1; -0.4) - 2\Phi_2(-0.5, 1; -0.4) + \Phi_2(-0.5, -0.5; -0.4)$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the bivariate normal CDF terms gives {fmt_p(v3)}."
        ),
    )

    # 4. edge_mode: linear_combination, le (k=3)
    def _ans_4() -> float:
        mu = np.array([4.0, 6.0, 5.0])
        cov = np.array([[2.0, 0.5, 0.0], [0.5, 3.0, -0.5], [0.0, -0.5, 4.0]])
        w = np.array([2.0, -1.0, 3.0])
        c0 = 5.0
        t = 30.0
        mu_l = float(w @ mu + c0)  # 8 - 6 + 15 + 5 = 22
        var_l = float(w @ cov @ w)
        # w^T cov w: 4*2 + 1*3 + 9*4 + 2*(2*(-1)*0.5 + 2*3*0 + (-1)*3*(-0.5)) = 8 + 3 + 36 + 2*(-1 + 0 + 1.5) = 48
        assert abs(mu_l - 22.0) < 1e-10 and abs(var_l - 48.0) < 1e-10
        return float(norm.cdf((t - mu_l) / math.sqrt(var_l)))

    v4 = _ans_4()
    pb.add(
        4,
        bucket="edge_mode",
        mode_tags=["linear_combination", "le"],
        params={
            "k": 3,
            "mu": [4.0, 6.0, 5.0],
            "cov": [[2.0, 0.5, 0.0], [0.5, 3.0, -0.5], [0.0, -0.5, 4.0]],
            "query_type": "linear_combination",
            "w": [2.0, -1.0, 3.0],
            "c0": 5.0,
            "t": 30.0,
            "op_e": "le",
        },
        question=(
            r"Let $\vec{X} = (X_1, X_2, X_3)^\top \sim \mathrm{N}_3(\vec{\mu}, \Sigma)$ with mean vector "
            r"$\vec{\mu} = (4, 6, 5)^\top$ and covariance matrix "
            r"$\Sigma = \begin{pmatrix} 2 & 0.5 & 0 \\ 0.5 & 3 & -0.5 \\ 0 & -0.5 & 4 \end{pmatrix}$. "
            r"Define $L = 2X_1 - X_2 + 3X_3 + 5$. Find the exact probability $\mathbb{P}(L \le 30)$."
        ),
        answer_exact="Phi(8 / sqrt(48)) = Phi(2 / sqrt(3))",
        compute_fn=_ans_4,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $\vec{X} \sim \mathrm{N}_3(\vec{\mu}, \Sigma)$ and $L = \vec{w}^\top \vec{X} + c_0$ with "
            r"$\vec{w} = (2, -1, 3)^\top$ and $c_0 = 5$. We seek $\mathbb{P}(L \le 30)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Any linear combination of jointly normal variables is normal: $L \sim \mathrm{N}(\mu_L, \sigma_L^2)$, where "
            r"$\mu_L = \vec{w}^\top \vec{\mu} + c_0$ and $\sigma_L^2 = \vec{w}^\top \Sigma \vec{w}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Computing the mean and variance:"
            "\n"
            r"$$\mu_L = 2(4) - 1(6) + 3(5) + 5 = 22,$$"
            "\n"
            r"$$\sigma_L^2 = 2^2(2) + (-1)^2(3) + 3^2(4) + 2\big[2(-1)(0.5) + 2(3)(0) + (-1)(3)(-0.5)\big] = 8 + 3 + 36 + 1 = 48.$$"
            "\n"
            r"Thus $L \sim \mathrm{N}(22, 48)$ and $\mathbb{P}(L \le 30) = \Phi\!\left(\frac{30 - 22}{\sqrt{48}}\right) = \Phi\!\left(\frac{2}{\sqrt{3}}\right)$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\Phi\!\left(\frac{2}{\sqrt{3}}\right)$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating $\\Phi(2/\\sqrt{{3}})$ gives {fmt_p(v4)}."
        ),
    )

    # 5. trap: linear_combination, ge (negative cross-term in Var(2X - 3Y) when Cov(X,Y) > 0)
    def _ans_5() -> float:
        mu = np.array([10.0, 4.0])
        cov = np.array([[9.0, 4.8], [4.8, 4.0]])  # sx=3, sy=2, rho=0.8
        w = np.array([2.0, -3.0])
        mu_l = float(w @ mu)  # 20 - 12 = 8
        var_l = float(w @ cov @ w)  # 4*9 + 9*4 - 2*6*4.8 = 36 + 36 - 57.6 = 14.4
        assert abs(mu_l - 8.0) < 1e-10 and abs(var_l - 14.4) < 1e-10
        return float(1.0 - norm.cdf((12.0 - mu_l) / math.sqrt(var_l)))

    v5 = _ans_5()
    pb.add(
        5,
        bucket="trap",
        trap_tag="ignored_negative_covariance_in_linear_combo",
        mode_tags=["linear_combination", "ge"],
        params={
            "k": 2,
            "mu": [10.0, 4.0],
            "cov": [[9.0, 4.8], [4.8, 4.0]],
            "query_type": "linear_combination",
            "w": [2.0, -3.0],
            "c0": 0.0,
            "t": 12.0,
            "op_e": "ge",
        },
        question=(
            r"Two correlated assets have returns $(X, Y)^\top \sim \mathrm{N}_2(\vec{\mu}, \Sigma)$ with "
            r"$\vec{\mu} = (10, 4)^\top$ and $\Sigma = \begin{pmatrix} 9 & 4.8 \\ 4.8 & 4 \end{pmatrix}$ "
            r"(variances $9$ and $4$, covariance $4.8$). Define the hedged spread $L = 2X - 3Y$. "
            r"Find the exact probability $\mathbb{P}(L \ge 12)$."
        ),
        answer_exact="1 - Phi(4 / sqrt(14.4))",
        compute_fn=_ans_5,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $(X, Y)^\top \sim \mathrm{N}_2(\vec{\mu}, \Sigma)$ and $L = 2X - 3Y$. We seek $\mathbb{P}(L \ge 12)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Because $X$ and $Y$ are positively correlated, the difference $2X - 3Y$ has variance "
            r"$\mathrm{Var}(2X - 3Y) = 4\mathrm{Var}(X) + 9\mathrm{Var}(Y) - 12\mathrm{Cov}(X, Y)$ (the covariance term subtracts, not adds!)."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Computing mean and variance:"
            "\n"
            r"$$\mu_L = 2(10) - 3(4) = 8, \qquad \sigma_L^2 = 4(9) + 9(4) - 12(4.8) = 36 + 36 - 57.6 = 14.4.$$"
            "\n"
            r"Standardizing at $t = 12$ gives $z = \frac{12 - 8}{\sqrt{14.4}} = \frac{4}{\sqrt{14.4}} \approx 1.054093$, so "
            r"$\mathbb{P}(L \ge 12) = 1 - \Phi(4/\sqrt{14.4})$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$1 - \Phi\!\left(\frac{4}{\sqrt{14.4}}\right)$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating $1 - \\Phi(4/\\sqrt{{14.4}})$ gives {fmt_p(v5)}."
        ),
    )

    # 6. trap: conditional_normal, le (rho = -0.8, conditional variance reduces by 1-rho^2 = 0.36)
    def _ans_6() -> float:
        mu_x, mu_y, sx, sy, rho = 50.0, 30.0, 5.0, 10.0, -0.8
        x0, t = 55.0, 28.0
        mu_cond = mu_y + rho * (sy / sx) * (x0 - mu_x)  # 30 - 0.8*2*5 = 22
        sd_cond = sy * math.sqrt(1.0 - rho**2)  # 10 * 0.6 = 6
        return float(norm.cdf((t - mu_cond) / sd_cond))

    v6 = _ans_6()
    pb.add(
        6,
        bucket="trap",
        trap_tag="conditional_variance_not_reduced",
        mode_tags=["conditional_normal", "le"],
        params={
            "k": 2,
            "mu": [50.0, 30.0],
            "cov": [[25.0, -40.0], [-40.0, 100.0]],
            "query_type": "conditional_normal",
            "x0": 55.0,
            "t": 28.0,
            "op_e": "le",
            "eps": 0.1,
        },
        question=(
            r"Two sensor metrics $(X, Y)^\top \sim \mathrm{N}_2(\vec{\mu}, \Sigma)$ have mean vector "
            r"$\vec{\mu} = (50, 30)^\top$ and covariance matrix $\Sigma = \begin{pmatrix} 25 & -40 \\ -40 & 100 \end{pmatrix}$ "
            r"(variances $25$ and $100$, covariance $-40$). Find $\mathbb{P}(Y \le 28 \mid X = 55)$."
        ),
        answer_exact="Phi(1)",
        compute_fn=_ans_6,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $(X, Y)^\top \sim \mathrm{N}_2(\vec{\mu}, \Sigma)$ with $\sigma_X = 5, \sigma_Y = 10$, and "
            r"$\rho = \frac{-40}{5 \cdot 10} = -0.8$. We seek $\mathbb{P}(Y \le 28 \mid X = 55)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Conditioned on $X = x_0$, the variance of $Y$ shrinks from $\sigma_Y^2$ to $\sigma_Y^2(1 - \rho^2)$:"
            "\n"
            r"$$Y \mid \{X = x_0\} \sim \mathrm{N}\!\left(\mu_Y + \rho\frac{\sigma_Y}{\sigma_X}(x_0 - \mu_X),\; \sigma_Y^2(1 - \rho^2)\right).$$"
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"At $x_0 = 55$:"
            "\n"
            r"$$\mu_{Y \mid 55} = 30 + (-0.8)\frac{10}{5}(55 - 50) = 30 - 8 = 22, \qquad "
            r"\sigma_{Y \mid 55} = 10\sqrt{1 - (-0.8)^2} = 10(0.6) = 6.$$"
            "\n"
            r"Thus $Y \mid \{X = 55\} \sim \mathrm{N}(22, 36)$ and $\mathbb{P}(Y \le 28 \mid X = 55) = \Phi\!\left(\frac{28 - 22}{6}\right) = \Phi(1)$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\Phi(1)$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating $\\Phi(1)$ gives {fmt_p(v6)}."
        ),
    )

    # 7. twin of 001: conditional_normal, ge
    def _ans_7() -> float:
        mu_x, mu_y, sx, sy, rho = 175.0, 165.0, 8.0, 6.0, 0.5
        x0, t = 183.0, 170.0
        mu_cond = mu_y + rho * (sy / sx) * (x0 - mu_x)  # 165 + 0.5*(6/8)*8 = 168
        sd_cond = sy * math.sqrt(1.0 - rho**2)  # 6 * sqrt(0.75) = 3*sqrt(3)
        return float(1.0 - norm.cdf((t - mu_cond) / sd_cond))

    v7 = _ans_7()
    pb.add(
        7,
        bucket="twin",
        twin_of="S06-G05-001",
        mode_tags=["conditional_normal", "ge"],
        params={
            "k": 2,
            "mu": [175.0, 165.0],
            "cov": [[64.0, 24.0], [24.0, 36.0]],
            "query_type": "conditional_normal",
            "x0": 183.0,
            "t": 170.0,
            "op_e": "ge",
            "eps": 0.16,
        },
        question=(
            r"Father height $X$ and adult daughter height $Y$ (in cm) follow a bivariate normal distribution "
            r"$\mathrm{N}_2(\vec{\mu}, \Sigma)$ with $\vec{\mu} = (175, 165)^\top$ and "
            r"$\Sigma = \begin{pmatrix} 64 & 24 \\ 24 & 36 \end{pmatrix}$ (variances $64$ and $36$, covariance $24$). "
            r"Find the exact conditional probability $\mathbb{P}(Y \ge 170 \mid X = 183)$."
        ),
        answer_exact="1 - Phi(2 / (3*sqrt(3)))",
        compute_fn=_ans_7,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $(X, Y)^\top \sim \mathrm{N}_2(\vec{\mu}, \Sigma)$ with $\mu_X = 175, \mu_Y = 165, \sigma_X = 8, \sigma_Y = 6$, "
            r"and $\rho = \frac{24}{8 \cdot 6} = 0.5$. We seek $\mathbb{P}(Y \ge 170 \mid X = 183)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Using the bivariate normal conditional distribution $Y \mid \{X = x_0\} \sim \mathrm{N}\!\left(\mu_Y + \rho\frac{\sigma_Y}{\sigma_X}(x_0 - \mu_X),\; \sigma_Y^2(1 - \rho^2)\right)$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"At $x_0 = 183$:"
            "\n"
            r"$$\mu_{Y \mid 183} = 165 + 0.5 \cdot \frac{6}{8}(183 - 175) = 168, \qquad "
            r"\sigma_{Y \mid 183} = 6\sqrt{1 - 0.25} = 3\sqrt{3}.$$"
            "\n"
            r"Standardizing at $t = 170$ gives $z = \frac{170 - 168}{3\sqrt{3}} = \frac{2}{3\sqrt{3}}$, so "
            r"$\mathbb{P}(Y \ge 170 \mid X = 183) = 1 - \Phi\!\left(\frac{2}{3\sqrt{3}}\right)$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$1 - \Phi\!\left(\frac{2}{3\sqrt{3}}\right)$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating $1 - \\Phi(2/(3\\sqrt{{3}}))$ gives {fmt_p(v7)}."
        ),
    )

    # 8. twin of 005: linear_combination, ge
    def _ans_8() -> float:
        mu = np.array([20.0, 12.0])
        cov = np.array([[16.0, 9.0], [9.0, 9.0]])  # sx=4, sy=3, rho=0.75
        w = np.array([1.0, -2.0])
        mu_l = float(w @ mu)  # 20 - 24 = -4
        var_l = float(w @ cov @ w)  # 16 + 4*9 - 2*2*9 = 16 + 36 - 36 = 16
        assert abs(mu_l - (-4.0)) < 1e-10 and abs(var_l - 16.0) < 1e-10
        return float(1.0 - norm.cdf((0.0 - mu_l) / math.sqrt(var_l)))

    v8 = _ans_8()
    pb.add(
        8,
        bucket="twin",
        twin_of="S06-G05-005",
        mode_tags=["linear_combination", "ge"],
        params={
            "k": 2,
            "mu": [20.0, 12.0],
            "cov": [[16.0, 9.0], [9.0, 9.0]],
            "query_type": "linear_combination",
            "w": [1.0, -2.0],
            "c0": 0.0,
            "t": 0.0,
            "op_e": "ge",
        },
        question=(
            r"Morning and afternoon power demands $(X, Y)^\top \sim \mathrm{N}_2(\vec{\mu}, \Sigma)$ (in MW) have "
            r"$\vec{\mu} = (20, 12)^\top$ and covariance matrix $\Sigma = \begin{pmatrix} 16 & 9 \\ 9 & 9 \end{pmatrix}$ "
            r"(variances $16$ and $9$, covariance $9$). Define $L = X - 2Y$. Find $\mathbb{P}(L \ge 0)$."
        ),
        answer_exact="1 - Phi(1)",
        compute_fn=_ans_8,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $(X, Y)^\top \sim \mathrm{N}_2(\vec{\mu}, \Sigma)$ and $L = X - 2Y$. We seek $\mathbb{P}(L \ge 0)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"For $L = X - 2Y$, $\mu_L = \mu_X - 2\mu_Y$ and $\sigma_L^2 = \mathrm{Var}(X) + 4\mathrm{Var}(Y) - 4\mathrm{Cov}(X, Y)$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Substituting the given parameters:"
            "\n"
            r"$$\mu_L = 20 - 2(12) = -4, \qquad \sigma_L^2 = 16 + 4(9) - 4(9) = 16 \implies \sigma_L = 4.$$"
            "\n"
            r"Thus $L \sim \mathrm{N}(-4, 16)$ and $\mathbb{P}(L \ge 0) = 1 - \Phi\!\left(\frac{0 - (-4)}{4}\right) = 1 - \Phi(1)$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$1 - \Phi(1)$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating $1 - \\Phi(1)$ gives {fmt_p(v8)}."
        ),
    )

    return pb.build_list()


if __name__ == "__main__":
    rows = build()
    print(f"Built {len(rows)} valid records for S06-G05.")
