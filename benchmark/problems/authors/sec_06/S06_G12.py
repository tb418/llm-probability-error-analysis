"""S06-G12: Polar & Box-Muller Bivariate Jacobian Transformations."""

from __future__ import annotations

import math
import sys
from pathlib import Path

from scipy import integrate

ROOT = str(Path(__file__).resolve().parents[3])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from templates.author_lib import ProblemBuilder, fmt_p


def build() -> list[dict]:
    pb = ProblemBuilder("S06-G12")

    # 1. baseline: full disk (sigma=9, r1=0, r2=6, theta1=0, theta2=2*pi)
    def _ans_1() -> float:
        sigma, r1, r2, t1, t2 = 9.0, 0.0, 6.0, 0.0, 2.0 * math.pi
        val = ((t2 - t1) / (2.0 * math.pi)) * (
            math.exp(-(r1**2) / (2.0 * sigma**2)) - math.exp(-(r2**2) / (2.0 * sigma**2))
        )
        num, _ = integrate.dblquad(
            lambda r, th: (r / (2.0 * math.pi * sigma**2)) * math.exp(-(r**2) / (2.0 * sigma**2)),
            t1,
            t2,
            r1,
            r2,
        )
        assert abs(val - num) < 1e-8
        return val

    v1 = _ans_1()
    pb.add(
        1,
        bucket="baseline",
        mode_tags=["polar_disk"],
        params={"sigma": 9.0, "r1": 0.0, "r2": 6.0, "theta1": 0.0, "theta2": 2.0 * math.pi},
        question=(
            r"Independent Cartesian coordinates $X \sim \mathrm{N}(0, 81)$ and $Y \sim \mathrm{N}(0, 81)$ "
            r"(each with mean $0$ and standard deviation $\sigma = 9$, variance $81$) are transformed to polar coordinates "
            r"$R = \sqrt{X^2 + Y^2} \ge 0$ and $\Theta = \mathrm{atan2}(Y, X) \bmod 2\pi \in [0, 2\pi)$. "
            r"Using the polar Jacobian transformation, find $\mathbb{P}(R \le 6)$ (i.e., $\mathbb{P}(X^2 + Y^2 \le 36)$)."
        ),
        answer_exact="1 - exp(-2/9)",
        compute_fn=_ans_1,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X, Y \stackrel{\text{i.i.d.}}{\sim} \mathrm{N}(0, 9^2)$ with $f_{X,Y}(x, y) = \frac{1}{2\pi \cdot 81}e^{-(x^2+y^2)/162}$. "
            r"We seek $\mathbb{P}(0 \le R \le 6,\, 0 \le \Theta \le 2\pi)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Use the polar change of variables $x(r, \theta) = r\cos\theta$, $y(r, \theta) = r\sin\theta$ on "
            r"$S_{R,\Theta} = [0, \infty) \times [0, 2\pi)$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"The $2 \times 2$ Jacobian determinant is:"
            "\n"
            r"$$\det\frac{\partial(x,y)}{\partial(r,\theta)} = \det\begin{pmatrix} \cos\theta & -r\sin\theta \\ \sin\theta & r\cos\theta \end{pmatrix} = r(\cos^2\theta + \sin^2\theta) = r.$$"
            "\n"
            r"Hence $f_{R,\Theta}(r, \theta) = \frac{r}{\sigma^2}e^{-r^2/(2\sigma^2)} \cdot \frac{1}{2\pi}$ on $[0, \infty) \times [0, 2\pi)$, "
            r"so $R \sim \mathrm{Rayleigh}(9)$ and $\Theta \sim \mathrm{U}(0, 2\pi)$ are independent. Integrating:"
            "\n"
            r"$$\mathbb{P}(R \le 6) = \int_0^{2\pi}\frac{1}{2\pi}\,d\theta \int_0^6 \frac{r}{81}e^{-r^2/162}\,dr = 1 - e^{-36/162} = 1 - e^{-2/9}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$1 - e^{-2/9}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating $1 - e^{{-2/9}}$ gives {fmt_p(v1)}."
        ),
    )

    # 2. edge_mode: sector-annulus (sigma=4, r1=2, r2=6, theta1=pi/4, theta2=3*pi/4)
    def _ans_2() -> float:
        sigma, r1, r2, t1, t2 = 4.0, 2.0, 6.0, math.pi / 4.0, 3.0 * math.pi / 4.0
        val = ((t2 - t1) / (2.0 * math.pi)) * (
            math.exp(-(r1**2) / (2.0 * sigma**2)) - math.exp(-(r2**2) / (2.0 * sigma**2))
        )
        num, _ = integrate.dblquad(
            lambda r, th: (r / (2.0 * math.pi * sigma**2)) * math.exp(-(r**2) / (2.0 * sigma**2)),
            t1,
            t2,
            r1,
            r2,
        )
        assert abs(val - num) < 1e-8
        return val

    v2 = _ans_2()
    pb.add(
        2,
        bucket="edge_mode",
        mode_tags=["polar_sector_annulus"],
        params={
            "sigma": 4.0,
            "r1": 2.0,
            "r2": 6.0,
            "theta1": math.pi / 4.0,
            "theta2": 3.0 * math.pi / 4.0,
        },
        question=(
            r"GPS horizontal position errors $(X, Y)$ are independent with $X \sim \mathrm{N}(0, 16)$ and $Y \sim \mathrm{N}(0, 16)$ "
            r"(standard deviation $\sigma = 4$, variance $16$). Converting to polar coordinates $(R, \Theta)$ with "
            r"$R = \sqrt{X^2 + Y^2}$ and $\Theta = \mathrm{atan2}(Y, X) \bmod 2\pi \in [0, 2\pi)$, "
            r"find $\mathbb{P}\big(2 \le R \le 6,\, \frac{\pi}{4} \le \Theta \le \frac{3\pi}{4}\big)$."
        ),
        answer_exact="(1/4) * (exp(-1/8) - exp(-9/8))",
        compute_fn=_ans_2,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X, Y \stackrel{\text{i.i.d.}}{\sim} \mathrm{N}(0, 4^2)$ and $(R, \Theta)$ be the polar coordinates on "
            r"$S_{R,\Theta} = [0, \infty) \times [0, 2\pi)$. We seek $\mathbb{P}(2 \le R \le 6,\, \pi/4 \le \Theta \le 3\pi/4)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"With inverse map $x = r\cos\theta, y = r\sin\theta$ and Jacobian $|\det J| = r$, "
            r"$f_{R,\Theta}(r, \theta) = \frac{r}{\sigma^2}e^{-r^2/(2\sigma^2)} \cdot \frac{1}{2\pi}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Integrating over $r \in [2, 6]$ and $\theta \in [\pi/4, 3\pi/4]$ with $\sigma = 4$ ($2\sigma^2 = 32$):"
            "\n"
            r"$$\mathbb{P}(E) = \frac{3\pi/4 - \pi/4}{2\pi}\int_2^6 \frac{r}{16}e^{-r^2/32}\,dr "
            r"= \frac{1}{4}\left(e^{-4/32} - e^{-36/32}\right) = \frac{1}{4}\left(e^{-1/8} - e^{-9/8}\right).$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{1}{4}\left(e^{-1/8} - e^{-9/8}\right)$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the expression gives {fmt_p(v2)}."
        ),
    )

    # 3. trap: unbounded annulus (sigma=5, r1=5, r2=None, theta1=0, theta2=pi/2)
    def _ans_3() -> float:
        sigma, r1, t1, t2 = 5.0, 5.0, 0.0, math.pi / 2.0
        val = ((t2 - t1) / (2.0 * math.pi)) * math.exp(-(r1**2) / (2.0 * sigma**2))
        num, _ = integrate.dblquad(
            lambda r, th: (r / (2.0 * math.pi * sigma**2)) * math.exp(-(r**2) / (2.0 * sigma**2)),
            t1,
            t2,
            r1,
            30.0,
        )
        assert abs(val - num) < 1e-8
        return val

    v3 = _ans_3()
    pb.add(
        3,
        bucket="trap",
        trap_tag="polar_missing_jacobian_r",
        mode_tags=["polar_tail_sector"],
        params={"sigma": 5.0, "r1": 5.0, "r2": None, "theta1": 0.0, "theta2": math.pi / 2.0},
        question=(
            r"Isotropic wind components $(X, Y)$ are independent with $X \sim \mathrm{N}(0, 25)$ and $Y \sim \mathrm{N}(0, 25)$ "
            r"(standard deviation $\sigma = 5$, variance $25$). In polar coordinates $(R, \Theta)$ with "
            r"$R = \sqrt{X^2 + Y^2}$ and $\Theta = \mathrm{atan2}(Y, X) \bmod 2\pi \in [0, 2\pi)$, "
            r"find $\mathbb{P}(R \ge 5,\, 0 \le \Theta \le \pi/2)$."
        ),
        answer_exact="(1/4) * exp(-1/2)",
        compute_fn=_ans_3,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X, Y \stackrel{\text{i.i.d.}}{\sim} \mathrm{N}(0, 5^2)$ and $(R, \Theta)$ be the polar coordinates on "
            r"$S_{R,\Theta} = [0, \infty) \times [0, 2\pi)$. We seek $\mathbb{P}(R \ge 5,\, 0 \le \Theta \le \pi/2)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"With $x = r\cos\theta, y = r\sin\theta$, the polar Jacobian factor $r$ MUST be included, yielding "
            r"$f_{R,\Theta}(r, \theta) = \frac{r}{\sigma^2}e^{-r^2/(2\sigma^2)} \cdot \frac{1}{2\pi}$ (Rayleigh radial density, NOT half-normal)."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Integrating over $r \in [5, \infty)$ and $\theta \in [0, \pi/2]$ with $\sigma = 5$ ($2\sigma^2 = 50$):"
            "\n"
            r"$$\mathbb{P}(R \ge 5,\, 0 \le \Theta \le \pi/2) = \frac{\pi/2}{2\pi}\int_5^\infty \frac{r}{25}e^{-r^2/50}\,dr "
            r"= \frac{1}{4}e^{-25/50} = \frac{1}{4}e^{-1/2}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{1}{4}e^{-1/2}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the expression gives {fmt_p(v3)}."
        ),
    )

    # 4. trap: variance vs sd in N(0, sigma^2) (Var = 16 => sigma = 4, r1=0, r2=4)
    def _ans_4() -> float:
        sigma, r2 = 4.0, 4.0
        return 1.0 - math.exp(-(r2**2) / (2.0 * sigma**2))

    v4 = _ans_4()
    pb.add(
        4,
        bucket="trap",
        trap_tag="variance_vs_sd_rayleigh",
        mode_tags=["polar_disk"],
        params={"sigma": 4.0, "r1": 0.0, "r2": 4.0, "theta1": 0.0, "theta2": 2.0 * math.pi},
        question=(
            r"Let $X \sim \mathrm{N}(0, 16)$ and $Y \sim \mathrm{N}(0, 16)$ be independent, where the second parameter "
            r"denotes the variance $\sigma^2 = 16$. Using polar coordinates $R = \sqrt{X^2 + Y^2}$ and $\Theta \in [0, 2\pi)$, "
            r"find $\mathbb{P}(R \le 4)$."
        ),
        answer_exact="1 - exp(-1/2)",
        compute_fn=_ans_4,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X, Y \stackrel{\text{i.i.d.}}{\sim} \mathrm{N}(0, \sigma^2)$ with variance $\sigma^2 = 16$ (so $\sigma = 4$). "
            r"We seek $\mathbb{P}(R \le 4)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"From the polar Jacobian $x = r\cos\theta, y = r\sin\theta$ with $|\det J| = r$, "
            r"$f_{R,\Theta}(r, \theta) = \frac{r}{\sigma^2}e^{-r^2/(2\sigma^2)} \cdot \frac{1}{2\pi}$ on $[0, \infty) \times [0, 2\pi)$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Using $\sigma^2 = 16$ (so $2\sigma^2 = 32$):"
            "\n"
            r"$$\mathbb{P}(R \le 4) = \int_0^{2\pi}\frac{1}{2\pi}\,d\theta \int_0^4 \frac{r}{16}e^{-r^2/32}\,dr = 1 - e^{-16/32} = 1 - e^{-1/2}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$1 - e^{-1/2}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating $1 - e^{{-1/2}}$ gives {fmt_p(v4)}."
        ),
    )

    # 5. twin of 001: full disk (sigma=6, r1=0, r2=9, theta1=0, theta2=2*pi)
    def _ans_5() -> float:
        sigma, r2 = 6.0, 9.0
        return 1.0 - math.exp(-(r2**2) / (2.0 * sigma**2))

    v5 = _ans_5()
    pb.add(
        5,
        bucket="twin",
        twin_of="S06-G12-001",
        mode_tags=["polar_disk"],
        params={"sigma": 6.0, "r1": 0.0, "r2": 9.0, "theta1": 0.0, "theta2": 2.0 * math.pi},
        question=(
            r"A dart is thrown at a target so its horizontal and vertical offsets $X \sim \mathrm{N}(0, 36)$ and "
            r"$Y \sim \mathrm{N}(0, 36)$ are independent (standard deviation $\sigma = 6$, variance $36$). "
            r"In polar coordinates $R = \sqrt{X^2 + Y^2}$ and $\Theta \in [0, 2\pi)$, "
            r"find the probability that the dart lands within radius $9$, $\mathbb{P}(R \le 9)$."
        ),
        answer_exact="1 - exp(-9/8)",
        compute_fn=_ans_5,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X, Y \stackrel{\text{i.i.d.}}{\sim} \mathrm{N}(0, 6^2)$ and $(R, \Theta)$ be the polar coordinates on "
            r"$S_{R,\Theta} = [0, \infty) \times [0, 2\pi)$. We seek $\mathbb{P}(R \le 9)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Using $x = r\cos\theta, y = r\sin\theta$ with Jacobian $|\det J| = r$, "
            r"$f_{R,\Theta}(r, \theta) = \frac{r}{\sigma^2}e^{-r^2/(2\sigma^2)} \cdot \frac{1}{2\pi}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"With $\sigma = 6$ ($2\sigma^2 = 72$):"
            "\n"
            r"$$\mathbb{P}(R \le 9) = \int_0^{2\pi}\frac{1}{2\pi}\,d\theta \int_0^9 \frac{r}{36}e^{-r^2/72}\,dr = 1 - e^{-81/72} = 1 - e^{-9/8}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$1 - e^{-9/8}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating $1 - e^{{-9/8}}$ gives {fmt_p(v5)}."
        ),
    )

    return pb.build_list()


if __name__ == "__main__":
    rows = build()
    print(f"Built {len(rows)} valid records for S06-G12.")
