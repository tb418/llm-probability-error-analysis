"""S06-G09: Consecutive-Run Stopping-Time Probabilities."""

from __future__ import annotations

from fractions import Fraction
import sys
from pathlib import Path

ROOT = str(Path(__file__).resolve().parents[3])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from templates.author_lib import ProblemBuilder, fmt_p


def _run_survival(p: Fraction, r: int, n: int) -> list[Fraction]:
    """Return u[k] = P(T > k) for k = 0, ..., n using exact recurrence."""
    u: list[Fraction] = [Fraction(1)] * (n + 1)
    if n >= r:
        u[r] = Fraction(1) - (p ** r)
    for k in range(r + 1, n + 1):
        u[k] = (Fraction(1) - p) * sum((p ** j) * u[k - 1 - j] for j in range(r))
    return u


def build() -> list[dict]:
    pb = ProblemBuilder("S06-G09")

    # 1. baseline: p=0.5, r=2, n=6, op_e="le"
    u1 = _run_survival(Fraction(1, 2), 2, 6)
    ans1 = Fraction(1) - u1[6]
    assert ans1 == Fraction(43, 64)
    v1 = float(ans1)
    pb.add(
        1,
        bucket="baseline",
        mode_tags=["le"],
        params={"p": 0.5, "r": 2, "n": 6, "op_e": "le"},
        question=(
            r"A fair coin (probability of heads $p = 0.5$) is tossed repeatedly and independently. "
            r"Let $T$ be the total number of tosses until $2$ consecutive heads appear for the first time. "
            r"Find the exact probability $\mathbb{P}(T \le 6)$."
        ),
        answer_exact="43/64",
        compute_fn=lambda: v1,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $B_1, B_2, \dots \stackrel{\text{i.i.d.}}{\sim} \mathrm{Bern}(0.5)$ and let $T$ be the waiting time "
            r"until $r = 2$ consecutive successes occur. We seek $\mathbb{P}(T \le 6) = 1 - u_6$, where $u_k = \mathbb{P}(T > k)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Partitioning survival paths by the most recent failure among the last $r = 2$ trials gives:"
            "\n"
            r"$$u_0 = u_1 = 1, \quad u_2 = 1 - p^2, \quad u_k = (1 - p)\big(u_{k-1} + p\,u_{k-2}\big) \quad (k \ge 3).$$"
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"With $p = \frac{1}{2}$:"
            "\n"
            r"- $u_0 = 1$, $u_1 = 1$, $u_2 = 1 - \frac{1}{4} = \frac{3}{4}$."
            "\n"
            r"- $u_3 = \frac{1}{2}\left(\frac{3}{4} + \frac{1}{2}\cdot 1\right) = \frac{5}{8}$."
            "\n"
            r"- $u_4 = \frac{1}{2}\left(\frac{5}{8} + \frac{1}{2}\cdot \frac{3}{4}\right) = \frac{1}{2}$."
            "\n"
            r"- $u_5 = \frac{1}{2}\left(\frac{1}{2} + \frac{1}{2}\cdot \frac{5}{8}\right) = \frac{13}{32}$."
            "\n"
            r"- $u_6 = \frac{1}{2}\left(\frac{13}{32} + \frac{1}{2}\cdot \frac{1}{2}\right) = \frac{21}{64}$."
            "\n"
            r"Hence $\mathbb{P}(T \le 6) = 1 - \frac{21}{64} = \frac{43}{64}$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{43}{64}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v1)}."
        ),
    )

    # 2. edge_mode: p=0.6, r=3, n=8, op_e="gt"
    u2 = _run_survival(Fraction(3, 5), 3, 8)
    ans2 = u2[8]
    v2 = float(ans2)
    pb.add(
        2,
        bucket="edge_mode",
        mode_tags=["gt"],
        params={"p": 0.6, "r": 3, "n": 8, "op_e": "gt"},
        question=(
            r"An automated test suite runs independent trials, each passing with probability $p = 0.6$. "
            r"Let $T$ be the number of trials until $r = 3$ consecutive passes occur for the first time. "
            r"Find the exact probability $\mathbb{P}(T > 8)$ (that no run of $3$ consecutive passes occurs in the first $8$ trials)."
        ),
        answer_exact=f"{ans2.numerator}/{ans2.denominator}",
        compute_fn=lambda: v2,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $B_1, B_2, \dots \stackrel{\text{i.i.d.}}{\sim} \mathrm{Bern}(0.6)$ and $T$ be the waiting time for $r = 3$ "
            r"consecutive successes. We seek $u_8 = \mathbb{P}(T > 8)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Using the survival recurrence for $u_k = \mathbb{P}(T > k)$:"
            "\n"
            r"$$u_0 = u_1 = u_2 = 1, \quad u_3 = 1 - p^3, \quad u_k = (1 - p)\big(u_{k-1} + p\,u_{k-2} + p^2 u_{k-3}\big) \quad (k \ge 4).$$"
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"With $p = \frac{3}{5}$ and $1 - p = \frac{2}{5}$:"
            "\n"
            rf"- $u_3 = 1 - \frac{{27}}{{125}} = \frac{{98}}{{125}}$."
            "\n"
            rf"- $u_4 = \frac{{2}}{{5}}\left(\frac{{98}}{{125}} + \frac{{3}}{{5}} + \frac{{9}}{{25}}\right) = \frac{{436}}{{625}}$."
            "\n"
            rf"- Continuing the recurrence up to $k = 8$ gives $u_5 = \frac{{{u2[5].numerator}}}{{{u2[5].denominator}}}$, "
            rf"$u_6 = \frac{{{u2[6].numerator}}}{{{u2[6].denominator}}}$, "
            rf"$u_7 = \frac{{{u2[7].numerator}}}{{{u2[7].denominator}}}$, and $u_8 = \frac{{{ans2.numerator}}}{{{ans2.denominator}}}$."
            "\n\n"
            "**4. Exact Answer**\n"
            rf"$\frac{{{ans2.numerator}}}{{{ans2.denominator}}}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v2)}."
        ),
    )

    # 3. trap: p=0.5, r=3, n=7, op_e="eq"
    u3 = _run_survival(Fraction(1, 2), 3, 7)
    ans3 = u3[6] - u3[7]
    assert ans3 == Fraction(7, 128)
    v3 = float(ans3)
    pb.add(
        3,
        bucket="trap",
        trap_tag="consecutive_runs_overlap_counting",
        mode_tags=["eq"],
        params={"p": 0.5, "r": 3, "n": 7, "op_e": "eq"},
        question=(
            r"A fair coin (probability of tails $p = 0.5$) is tossed independently. Let $T$ be the trial number "
            r"at which $3$ consecutive tails occur for the first time. Find the exact probability $\mathbb{P}(T = 7)$."
        ),
        answer_exact="7/128",
        compute_fn=lambda: v3,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $B_1, B_2, \dots \stackrel{\text{i.i.d.}}{\sim} \mathrm{Bern}(0.5)$ and $T$ be the first hitting time of "
            r"$r = 3$ consecutive tails. We seek $\mathbb{P}(T = 7) = u_6 - u_7$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"For $n > r$, $\{T = n\}$ occurs if and only if no run of $r$ successes occurred in the first $n - r - 1$ trials, "
            r"trial $n - r$ is a failure, and trials $n - r + 1, \dots, n$ are all successes:"
            "\n"
            r"$$\mathbb{P}(T = n) = u_{n - r - 1}(1 - p)p^r.$$"
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"With $n = 7$, $r = 3$, and $p = \frac{1}{2}$, we need $u_{7 - 3 - 1} = u_3 = 1 - p^3 = 1 - \frac{1}{8} = \frac{7}{8}$. "
            r"Therefore:"
            "\n"
            r"$$\mathbb{P}(T = 7) = u_3(1 - p)p^3 = \frac{7}{8} \cdot \frac{1}{2} \cdot \frac{1}{8} = \frac{7}{128}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{7}{128}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v3)}."
        ),
    )

    # 4. trap: p=0.4, r=2, n=8, op_e="le" (windowed independence fallacy)
    u4 = _run_survival(Fraction(2, 5), 2, 8)
    ans4 = Fraction(1) - u4[8]
    v4 = float(ans4)
    pb.add(
        4,
        bucket="trap",
        trap_tag="overlapping_windows_assumed_independent",
        mode_tags=["le"],
        params={"p": 0.4, "r": 2, "n": 8, "op_e": "le"},
        question=(
            r"A biased sensor triggers an alert on each independent check with probability $p = 0.4$. "
            r"A shutdown occurs at the first time $T$ that $2$ consecutive alerts appear. "
            r"Find the exact probability that a shutdown occurs within the first $8$ checks, $\mathbb{P}(T \le 8)$."
        ),
        answer_exact=f"{ans4.numerator}/{ans4.denominator}",
        compute_fn=lambda: v4,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $B_1, B_2, \dots \stackrel{\text{i.i.d.}}{\sim} \mathrm{Bern}(0.4)$ and $T$ be the waiting time for $r = 2$ "
            r"consecutive successes. We seek $\mathbb{P}(T \le 8) = 1 - u_8$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Adjacent pairs $(B_i, B_{i+1})$ overlap and are NOT independent, so $(1 - p^2)^7$ is incorrect. "
            r"Using the exact recurrence $u_0 = u_1 = 1$, $u_2 = 1 - p^2$, and $u_k = (1 - p)(u_{k-1} + p\,u_{k-2})$:"
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"With $p = \frac{2}{5}$ and $1 - p = \frac{3}{5}$:"
            "\n"
            r"- $u_2 = 1 - \frac{4}{25} = \frac{21}{25}$."
            "\n"
            r"- $u_3 = \frac{3}{5}\left(\frac{21}{25} + \frac{2}{5}\right) = \frac{93}{125}$."
            "\n"
            r"- $u_4 = \frac{3}{5}\left(\frac{93}{125} + \frac{42}{125}\right) = \frac{81}{125}$."
            "\n"
            rf"- Continuing to $k = 8$ gives $u_8 = \frac{{{u4[8].numerator}}}{{{u4[8].denominator}}}$, "
            rf"so $\mathbb{{P}}(T \le 8) = 1 - u_8 = \frac{{{ans4.numerator}}}{{{ans4.denominator}}}$."
            "\n\n"
            "**4. Exact Answer**\n"
            rf"$\frac{{{ans4.numerator}}}{{{ans4.denominator}}}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v4)}."
        ),
    )

    # 5. twin of 001: p=0.5, r=2, n=8, op_e="le"
    u5 = _run_survival(Fraction(1, 2), 2, 8)
    ans5 = Fraction(1) - u5[8]
    assert ans5 == Fraction(201, 256)
    v5 = float(ans5)
    pb.add(
        5,
        bucket="twin",
        twin_of="S06-G09-001",
        mode_tags=["le"],
        params={"p": 0.5, "r": 2, "n": 8, "op_e": "le"},
        question=(
            r"A basketball player shoots independent free throws, each made with probability $p = 0.5$. "
            r"Let $T$ be the total number of shots until the player makes $2$ consecutive free throws for the first time. "
            r"Find the exact probability $\mathbb{P}(T \le 8)$."
        ),
        answer_exact="201/256",
        compute_fn=lambda: v5,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $B_1, B_2, \dots \stackrel{\text{i.i.d.}}{\sim} \mathrm{Bern}(0.5)$ and $T$ be the waiting time for $r = 2$ "
            r"consecutive successes. We seek $\mathbb{P}(T \le 8) = 1 - u_8$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Using the survival recurrence $u_k = \frac{1}{2}(u_{k-1} + \frac{1}{2}u_{k-2})$ with $u_0 = u_1 = 1$, $u_2 = \frac{3}{4}$:"
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Extending the sequence $u_3 = \frac{5}{8}$, $u_4 = \frac{1}{2}$, $u_5 = \frac{13}{32}$, $u_6 = \frac{21}{64}$:"
            "\n"
            r"- $u_7 = \frac{1}{2}\left(\frac{21}{64} + \frac{13}{64}\right) = \frac{34}{128} = \frac{17}{64}$."
            "\n"
            r"- $u_8 = \frac{1}{2}\left(\frac{17}{64} + \frac{21}{128}\right) = \frac{55}{256}$."
            "\n"
            r"Thus $\mathbb{P}(T \le 8) = 1 - \frac{55}{256} = \frac{201}{256}$."
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{201}{256}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v5)}."
        ),
    )

    return pb.build_list()


if __name__ == "__main__":
    rows = build()
    print(f"Built {len(rows)} valid records for S06-G09.")
