"""Pure-analytical problem builder for S05-G01: Continuous Uniform Geometric Cutting & Bertrand's Chord Paradox."""

from __future__ import annotations

import math
from fractions import Fraction
import sys
from pathlib import Path

ROOT = str(Path(__file__).resolve().parents[3])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from templates.author_lib import ProblemBuilder, fmt_p


def build() -> list[dict]:
    pb = ProblemBuilder("S05-G01")

    # 1. baseline - segment_ratio
    def _ans_1() -> float:
        val = Fraction(2, 3 + 1)
        assert val == Fraction(1, 2)
        return float(val)

    v1 = _ans_1()
    pb.add(
        1,
        bucket="baseline",
        mode_tags=["segment_ratio"],
        params={"mode": "segment_ratio", "seg_len": 12.0, "kappa": 3.0},
        question=(
            r"A fiber-optic cable of length $L = 12\text{ m}$ is cut at a single point $X \sim \mathrm{U}(0, 12)$, "
            r"producing two pieces of lengths $S_1 = X$ and $S_2 = 12 - X$. "
            r"What is the probability that the longer piece is at least $3$ times as long as the shorter piece?"
        ),
        answer_exact="1/2",
        compute_fn=_ans_1,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X \sim \mathrm{U}(0, L)$ with $L = 12$, so $S_1 = X$ and $S_2 = L - X$. "
            r"We seek $\mathbb{P}(\max(S_1, S_2) \ge \kappa \min(S_1, S_2))$ with ratio threshold $\kappa = 3$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"For $X \in (0, L)$, $\max(X, L - X) \ge \kappa \min(X, L - X)$ holds if and only if "
            r"$X \le \frac{L}{\kappa + 1}$ or $X \ge \frac{\kappa L}{\kappa + 1}$. "
            r"Since $X \sim \mathrm{U}(0, L)$ has density $1/L$ on $(0, L)$, "
            r"$\mathbb{P}(E) = \frac{1}{L}\left(\frac{L}{\kappa + 1} + \frac{L}{\kappa + 1}\right) = \frac{2}{\kappa + 1}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"With $L = 12$ and $\kappa = 3$, the cut must satisfy $X \le \frac{12}{4} = 3$ or $X \ge \frac{36}{4} = 9$. "
            r"Thus $\mathbb{P}(E) = \frac{3 + (12 - 9)}{12} = \frac{2}{3 + 1} = \frac{1}{2}$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{1}{2}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v1)}."
        ),
    )

    # 2. baseline - triangle_cut
    def _ans_2() -> float:
        val = Fraction(7, 20)
        return float(val)

    v2 = _ans_2()
    pb.add(
        2,
        bucket="baseline",
        mode_tags=["triangle_cut"],
        params={"mode": "triangle_cut", "seg_len": 20.0, "a": 7.0},
        question=(
            r"A metal rod of length $L = 20\text{ cm}$ is cut at a uniformly chosen point $X \sim \mathrm{U}(0, 20)$ "
            r"into two segments of lengths $S_1 = X$ and $S_2 = 20 - X$. These two segments are paired with a rigid "
            r"third strut of length $a = 7\text{ cm}$. What is the probability that the three lengths $\{S_1, S_2, 7\}$ "
            r"can form a non-degenerate triangle (strictly satisfying all triangle inequalities)?"
        ),
        answer_exact="7/20",
        compute_fn=_ans_2,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X \sim \mathrm{U}(0, 20)$ with $S_1 = X$, $S_2 = 20 - X$, and $a = 7$. "
            r"We seek $\mathbb{P}(S_1 + S_2 > a,\; S_1 + a > S_2,\; S_2 + a > S_1)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Since $S_1 + S_2 = L > a$ holds automatically for $0 < a < L$, the remaining two strict triangle "
            r"inequalities $X + a > L - X$ and $(L - X) + a > X$ hold simultaneously if and only if "
            r"$\frac{L - a}{2} < X < \frac{L + a}{2}$. Because $X \sim \mathrm{U}(0, L)$, "
            r"$\mathbb{P}(E) = \frac{(L + a)/2 - (L - a)/2}{L} = \frac{a}{L}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"For $L = 20$ and $a = 7$, the valid interval is $\frac{20 - 7}{2} = 6.5 < X < \frac{20 + 7}{2} = 13.5$. "
            r"Hence $\mathbb{P}(E) = \frac{13.5 - 6.5}{20} = \frac{7}{20}$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{7}{20}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v2)}."
        ),
    )

    # 3. edge_mode - segment_min_length
    def _ans_3() -> float:
        val = Fraction(1) - 2 * Fraction(1, 5)
        assert val == Fraction(3, 5)
        return float(val)

    v3 = _ans_3()
    pb.add(
        3,
        bucket="edge_mode",
        mode_tags=["segment_min_length"],
        params={"mode": "segment_min_length", "seg_len": 15.0, "rho": 0.2},
        question=(
            r"A timber beam of length $L = 15\text{ m}$ is sawed at a uniformly random position $X \sim \mathrm{U}(0, 15)$, "
            r"yielding pieces $S_1 = X$ and $S_2 = 15 - X$. What is the probability that both pieces have length "
            r"at least $20\%$ of the original beam (i.e., $\min(S_1, S_2) \ge 0.2 L$)?"
        ),
        answer_exact="3/5",
        compute_fn=_ans_3,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X \sim \mathrm{U}(0, L)$ with $L = 15$ and $\rho = 0.2$. "
            r"We want $\mathbb{P}(\min(X, L - X) \ge \rho L)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"The condition $\min(X, L - X) \ge \rho L$ is equivalent to $\rho L \le X \le (1 - \rho) L$. "
            r"For $0 < \rho < 1/2$ and $X \sim \mathrm{U}(0, L)$, $\mathbb{P}(E) = 1 - 2\rho$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"With $L = 15$ and $\rho = 0.2$, we require $3 \le X \le 12$. "
            r"Therefore $\mathbb{P}(E) = \frac{12 - 3}{15} = 1 - 2(0.2) = \frac{3}{5}$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{3}{5}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v3)}."
        ),
    )

    # 4. edge_mode - bertrand_radial
    def _ans_4() -> float:
        val = math.sqrt(1.0 - (1.2 ** 2) / 4.0)
        assert abs(val - 0.8) < 1e-12
        return val

    v4 = _ans_4()
    pb.add(
        4,
        bucket="edge_mode",
        mode_tags=["bertrand_radial"],
        params={"mode": "bertrand_radial", "r": 10.0, "lambda_chord": 1.2},
        question=(
            r"A circular radar aperture has radius $r = 10\text{ m}$. A random chord is generated by choosing "
            r"a radial distance $D \sim \mathrm{U}(0, 10)$ from the circle's center (and an independent uniform orientation), "
            r"giving chord length $C = 2\sqrt{r^2 - D^2}$. What is the probability that $C$ is strictly greater than "
            r"$1.2 r = 12\text{ m}$?"
        ),
        answer_exact="4/5",
        compute_fn=_ans_4,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $D \sim \mathrm{U}(0, r)$ with $r = 10$, chord length $C = 2\sqrt{r^2 - D^2}$, "
            r"and threshold $\lambda_{\text{chord}} = 1.2$. We seek $\mathbb{P}(C > \lambda_{\text{chord}} r)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Squaring both sides of $2\sqrt{r^2 - D^2} > \lambda_{\text{chord}} r$ gives "
            r"$D^2 < r^2(1 - \lambda_{\text{chord}}^2 / 4)$, so $0 \le D < r\sqrt{1 - \lambda_{\text{chord}}^2 / 4}$. "
            r"Since $D \sim \mathrm{U}(0, r)$, $\mathbb{P}(E) = \sqrt{1 - \lambda_{\text{chord}}^2 / 4}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Substituting $\lambda_{\text{chord}} = 1.2$ gives "
            r"$\mathbb{P}(E) = \sqrt{1 - \frac{1.44}{4}} = \sqrt{1 - 0.36} = \sqrt{0.64} = 0.8 = \frac{4}{5}$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{4}{5}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v4)}."
        ),
    )

    # 5. edge_mode - bertrand_angle
    def _ans_5() -> float:
        val = 1.0 - (2.0 / math.pi) * math.asin(0.5)
        assert abs(val - 2.0 / 3.0) < 1e-12
        return val

    v5 = _ans_5()
    pb.add(
        5,
        bucket="edge_mode",
        mode_tags=["bertrand_angle"],
        params={"mode": "bertrand_angle", "r": 6.0, "lambda_chord": 1.0},
        question=(
            r"A circular mirror of radius $r = 6\text{ m}$ has a fixed point on its rim. A random chord is drawn "
            r"from this point at an angle $\Theta \sim \mathrm{U}(0, \pi)$ to the tangent line at the point, "
            r"producing chord length $C = 2r\sin\Theta$. What is the probability that $C$ strictly exceeds the radius $r$?"
        ),
        answer_exact="2/3",
        compute_fn=_ans_5,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $\Theta \sim \mathrm{U}(0, \pi)$, $r = 6$, $C = 2r\sin\Theta$, and $\lambda_{\text{chord}} = 1$. "
            r"We seek $\mathbb{P}(C > r)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"The condition $2r\sin\Theta > \lambda_{\text{chord}} r$ simplifies to $\sin\Theta > \lambda_{\text{chord}} / 2$. "
            r"On $(0, \pi)$, this holds iff $\arcsin(\lambda_{\text{chord}}/2) < \Theta < \pi - \arcsin(\lambda_{\text{chord}}/2)$. "
            r"Since $\Theta \sim \mathrm{U}(0, \pi)$, $\mathbb{P}(E) = 1 - \frac{2}{\pi}\arcsin(\lambda_{\text{chord}}/2)$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"For $\lambda_{\text{chord}} = 1$, $\arcsin(1/2) = \frac{\pi}{6}$, so $\frac{\pi}{6} < \Theta < \frac{5\pi}{6}$. "
            r"Thus $\mathbb{P}(E) = 1 - \frac{2}{\pi} \cdot \frac{\pi}{6} = \frac{2}{3}$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{2}{3}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v5)}."
        ),
    )

    # 6. edge_mode - bertrand_angle (inscribed square)
    def _ans_6() -> float:
        lam = math.sqrt(2.0)
        val = 1.0 - (2.0 / math.pi) * math.asin(lam / 2.0)
        assert abs(val - 0.5) < 1e-12
        return val

    v6 = _ans_6()
    pb.add(
        6,
        bucket="edge_mode",
        mode_tags=["bertrand_angle"],
        params={"mode": "bertrand_angle", "r": 5.0, "lambda_chord": math.sqrt(2.0)},
        question=(
            r"A circular sensor ring of radius $r = 5\text{ cm}$ receives a laser beam entering at a fixed boundary point "
            r"at angle $\Theta \sim \mathrm{U}(0, \pi)$ relative to the tangent, forming a chord of length "
            r"$C = 2r\sin\Theta$. What is the probability that $C$ is strictly longer than the side length of an "
            r"inscribed square ($r\sqrt{2}$ cm)?"
        ),
        answer_exact="1/2",
        compute_fn=_ans_6,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $\Theta \sim \mathrm{U}(0, \pi)$ with $r = 5$, $C = 2r\sin\Theta$, and $\lambda_{\text{chord}} = \sqrt{2}$. "
            r"We seek $\mathbb{P}(C > \sqrt{2}\,r)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"We have $2r\sin\Theta > \sqrt{2}\,r \iff \sin\Theta > \frac{\sqrt{2}}{2}$, which on $(0, \pi)$ is "
            r"$\frac{\pi}{4} < \Theta < \frac{3\pi}{4}$, giving $\mathbb{P}(E) = 1 - \frac{2}{\pi}\arcsin(\lambda_{\text{chord}}/2)$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"With $\lambda_{\text{chord}} = \sqrt{2}$, $\arcsin(\sqrt{2}/2) = \frac{\pi}{4}$, so "
            r"$\mathbb{P}(E) = 1 - \frac{2}{\pi}\cdot\frac{\pi}{4} = \frac{1}{2}$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{1}{2}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v6)}."
        ),
    )

    # 7. trap - bertrand_angle vs radial
    def _ans_7() -> float:
        lam = math.sqrt(3.0)
        val = 1.0 - (2.0 / math.pi) * math.asin(lam / 2.0)
        assert abs(val - 1.0 / 3.0) < 1e-12
        return val

    v7 = _ans_7()
    pb.add(
        7,
        bucket="trap",
        trap_tag="bertrand_angle_vs_radial",
        mode_tags=["bertrand_angle"],
        params={"mode": "bertrand_angle", "r": 8.0, "lambda_chord": math.sqrt(3.0)},
        question=(
            r"In Bertrand's circle problem on a disk of radius $r = 8\text{ cm}$, a chord is drawn from a fixed "
            r"circumference point by choosing the angle $\Theta \sim \mathrm{U}(0, \pi)$ between the chord and the "
            r"tangent at that point, so the chord length is $C = 2r\sin\Theta$. What is the probability that $C$ "
            r"exceeds the side length $\sqrt{3}\,r$ of an inscribed equilateral triangle?"
        ),
        answer_exact="1/3",
        compute_fn=_ans_7,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $\Theta \sim \mathrm{U}(0, \pi)$, $r = 8$, $C = 2r\sin\Theta$, and $\lambda_{\text{chord}} = \sqrt{3}$. "
            r"We seek $\mathbb{P}(C > \sqrt{3}\,r)$ under the uniform-angle model (not the uniform-radius model)."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Under the uniform-angle model, $2r\sin\Theta > \lambda_{\text{chord}} r \iff \sin\Theta > \lambda_{\text{chord}}/2$, "
            r"yielding $\mathbb{P}(E) = 1 - \frac{2}{\pi}\arcsin(\lambda_{\text{chord}}/2)$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"With $\lambda_{\text{chord}} = \sqrt{3}$, $\arcsin(\sqrt{3}/2) = \frac{\pi}{3}$, so "
            r"$\frac{\pi}{3} < \Theta < \frac{2\pi}{3}$ and $\mathbb{P}(E) = 1 - \frac{2}{\pi}\cdot\frac{\pi}{3} = \frac{1}{3}$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{1}{3}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v7)}."
        ),
    )

    # 8. trap - triangle_two_cuts_vs_one_cut
    def _ans_8() -> float:
        val = Fraction(6, 16)
        assert val == Fraction(3, 8)
        return float(val)

    v8 = _ans_8()
    pb.add(
        8,
        bucket="trap",
        trap_tag="triangle_two_cuts_vs_one_cut",
        mode_tags=["triangle_cut"],
        params={"mode": "triangle_cut", "seg_len": 16.0, "a": 6.0},
        question=(
            r"A copper wire of length $L = 16\text{ m}$ is cut at a single uniformly random point $X \sim \mathrm{U}(0, 16)$ "
            r"to produce two pieces of lengths $S_1 = X$ and $S_2 = 16 - X$. Together with a fixed third bar of length "
            r"$a = 6\text{ m}$, what is the probability that $\{S_1, S_2, 6\}$ satisfy all three strict triangle inequalities?"
        ),
        answer_exact="3/8",
        compute_fn=_ans_8,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X \sim \mathrm{U}(0, 16)$, $S_1 = X$, $S_2 = 16 - X$, and fixed $a = 6$. "
            r"Note there is only one random cut (not two independent cuts). We seek $\mathbb{P}(S_1 + S_2 > 6,\; S_1 + 6 > S_2,\; S_2 + 6 > S_1)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Since $S_1 + S_2 = 16 > 6$ always holds, the remaining two inequalities give "
            r"$X + 6 > 16 - X \implies X > 5$ and $(16 - X) + 6 > X \implies X < 11$. "
            r"In general, $\mathbb{P}(E) = \frac{a}{L}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"For $L = 16$ and $a = 6$, the interval is $5 < X < 11$, so $\mathbb{P}(E) = \frac{11 - 5}{16} = \frac{6}{16} = \frac{3}{8}$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{3}{8}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v8)}."
        ),
    )

    # 9. twin of 001 - segment_ratio
    def _ans_9() -> float:
        val = Fraction(2, 4 + 1)
        assert val == Fraction(2, 5)
        return float(val)

    v9 = _ans_9()
    pb.add(
        9,
        bucket="twin",
        twin_of="S05-G01-001",
        mode_tags=["segment_ratio"],
        params={"mode": "segment_ratio", "seg_len": 18.0, "kappa": 4.0},
        question=(
            r"A ribbon of length $L = 18\text{ m}$ is snipped at a uniformly chosen point $X \sim \mathrm{U}(0, 18)$, "
            r"splitting it into lengths $S_1 = X$ and $S_2 = 18 - X$. "
            r"What is the probability that the longer piece is at least $4$ times the length of the shorter piece?"
        ),
        answer_exact="2/5",
        compute_fn=_ans_9,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X \sim \mathrm{U}(0, L)$ with $L = 18$, $S_1 = X$, $S_2 = L - X$, and $\kappa = 4$. "
            r"We seek $\mathbb{P}(\max(S_1, S_2) \ge 4 \min(S_1, S_2))$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"As in the general cut-ratio rule, $\max(X, L - X) \ge \kappa \min(X, L - X)$ iff "
            r"$X \le \frac{L}{\kappa + 1}$ or $X \ge \frac{\kappa L}{\kappa + 1}$, giving $\mathbb{P}(E) = \frac{2}{\kappa + 1}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"With $L = 18$ and $\kappa = 4$, $X \le 3.6$ or $X \ge 14.4$, so "
            r"$\mathbb{P}(E) = \frac{2}{4 + 1} = \frac{2}{5}$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{2}{5}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v9)}."
        ),
    )

    # 10. twin of 004 - bertrand_radial
    def _ans_10() -> float:
        val = math.sqrt(1.0 - (1.6 ** 2) / 4.0)
        assert abs(val - 0.6) < 1e-12
        return val

    v10 = _ans_10()
    pb.add(
        10,
        bucket="twin",
        twin_of="S05-G01-004",
        mode_tags=["bertrand_radial"],
        params={"mode": "bertrand_radial", "r": 12.0, "lambda_chord": 1.6},
        question=(
            r"A circular acoustic diaphragm has radius $r = 12\text{ cm}$. A random chord is formed by selecting "
            r"a radial distance $D \sim \mathrm{U}(0, 12)$ from the center (with independent uniform orientation), "
            r"yielding chord length $C = 2\sqrt{r^2 - D^2}$. What is the probability that $C$ strictly exceeds "
            r"$1.6 r = 19.2\text{ cm}$?"
        ),
        answer_exact="3/5",
        compute_fn=_ans_10,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $D \sim \mathrm{U}(0, r)$ with $r = 12$, $C = 2\sqrt{r^2 - D^2}$, and $\lambda_{\text{chord}} = 1.6$. "
            r"We seek $\mathbb{P}(C > 1.6 r)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Under the uniform-radius model, $2\sqrt{r^2 - D^2} > \lambda_{\text{chord}} r \iff D < r\sqrt{1 - \lambda_{\text{chord}}^2/4}$, "
            r"so $\mathbb{P}(E) = \sqrt{1 - \lambda_{\text{chord}}^2 / 4}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Substituting $\lambda_{\text{chord}} = 1.6$ gives "
            r"$\mathbb{P}(E) = \sqrt{1 - \frac{2.56}{4}} = \sqrt{1 - 0.64} = \sqrt{0.36} = 0.6 = \frac{3}{5}$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{3}{5}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating gives {fmt_p(v10)}."
        ),
    )

    return pb.build_list()


if __name__ == "__main__":
    rows = build()
    print(f"Built {len(rows)} valid records for S05-G01.")
