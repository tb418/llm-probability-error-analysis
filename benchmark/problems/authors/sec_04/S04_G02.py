"""S04-G02: Single-Stream Geometric Waiting Time, Tails, Memoryless Conditioning & Parity."""

from __future__ import annotations

from fractions import Fraction
import sys
from pathlib import Path

ROOT = str(Path(__file__).resolve().parents[3])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from templates.author_lib import ProblemBuilder, fmt_p


def build() -> list[dict]:
    pb = ProblemBuilder("S04-G02")

    # 1. baseline: le
    def _ans_1() -> float:
        p = Fraction(1, 4)
        val = 1 - (1 - p) ** 4
        assert val == Fraction(175, 256)
        return float(val)

    v1 = _ans_1()
    pb.add(
        1,
        bucket="baseline",
        mode_tags=["le"],
        params={"p": 0.25, "op": "le", "b": 3},
        question=(
            r"A quality engineer inspects mutually independent circuit boards sequentially, where each board passes inspection with probability $0.25$. "
            r"Let $X \sim \mathrm{G}(0.25)$ be the number of failed boards before the first passing board (support $\{0, 1, 2, \dots\}$). "
            r"What is the probability that at most $3$ failed boards are observed before the first passing board ($X \le 3$)?"
        ),
        answer_exact="175/256",
        compute_fn=_ans_1,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X \sim \mathrm{G}(0.25)$ denote the number of failures before the first success in independent $\mathrm{Bern}(0.25)$ trials, "
            r"with support $\{0, 1, 2, \dots\}$ and PMF $p_X(k) = (1 - p)^k p$. We seek $\mathbb{P}(X \le 3)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Using the Geometric tail formula $\mathbb{P}(X \ge k) = (1 - p)^k$, we have $\mathbb{P}(X \le b) = 1 - \mathbb{P}(X \ge b + 1) = 1 - (1 - p)^{b + 1}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Substituting $p = \frac{1}{4}$ and $b = 3$:"
            "\n"
            r"$$\mathbb{P}(X \le 3) = 1 - \left(\frac{3}{4}\right)^4 = 1 - \frac{81}{256} = \frac{175}{256}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{175}{256}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v1)}."
        ),
    )

    # 2. edge_mode: odd
    def _ans_2() -> float:
        p = Fraction(2, 5)
        val = (1 - p) / (2 - p)
        assert val == Fraction(3, 8)
        return float(val)

    v2 = _ans_2()
    pb.add(
        2,
        bucket="edge_mode",
        mode_tags=["odd"],
        params={"p": 0.4, "op": "odd"},
        question=(
            r"Independent radio packets are transmitted until the first error-free packet arrives, with each packet succeeding with probability $0.4$. "
            r"Let $X \sim \mathrm{G}(0.4)$ denote the number of failed transmissions before the first successful transmission (support $\{0, 1, 2, \dots\}$). "
            r"What is the probability that $X$ is odd?"
        ),
        answer_exact="3/8",
        compute_fn=_ans_2,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X \sim \mathrm{G}(0.4)$ be the number of failures before the first success, with PMF $p_X(k) = (1 - p)^k p$ on $\{0, 1, 2, \dots\}$. "
            r"We seek $\mathbb{P}(X \text{ is odd}) = \sum_{m=0}^{\infty} p_X(2m + 1)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Summing the geometric series over odd indices gives "
            r"$\mathbb{P}(X \text{ is odd}) = \sum_{m=0}^{\infty} (1 - p)^{2m+1} p = \frac{(1 - p)p}{1 - (1 - p)^2} = \frac{1 - p}{2 - p}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Substituting $p = \frac{2}{5}$:"
            "\n"
            r"$$\mathbb{P}(X \text{ is odd}) = \frac{1 - \frac{2}{5}}{2 - \frac{2}{5}} = \frac{\frac{3}{5}}{\frac{8}{5}} = \frac{3}{8}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{3}{8}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v2)}."
        ),
    )

    # 3. trap: eq (total trial position vs failures before first success)
    def _ans_3() -> float:
        p = Fraction(7, 20)
        val = ((1 - p) ** 4) * p
        assert val == Fraction(199927, 3200000)
        return float(val)

    v3 = _ans_3()
    pb.add(
        3,
        bucket="trap",
        trap_tag="geometric_failures_vs_trials",
        mode_tags=["eq"],
        params={"p": 0.35, "op": "eq", "a": 4},
        question=(
            r"A basketball player takes mutually independent free throws, making each shot with probability $0.35$. "
            r"Let $X \sim \mathrm{G}(0.35)$ be the number of missed shots before the first made shot (support $\{0, 1, 2, \dots\}$). "
            r"What is the probability that the first made shot occurs on the $5$th attempt (i.e., $X = 4$ misses before the first success)?"
        ),
        answer_exact="199927/3200000",
        compute_fn=_ans_3,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X \sim \mathrm{G}(0.35)$ be the number of failures before the first success (support $\{0, 1, 2, \dots\}$). "
            r"The first success occurring on trial $5$ corresponds to $X = 5 - 1 = 4$ preceding failures."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By the Geometric PMF, $\mathbb{P}(X = a) = (1 - p)^a p$ for $a \in \{0, 1, 2, \dots\}$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Substituting $p = \frac{7}{20}$, $1 - p = \frac{13}{20}$, and $a = 4$:"
            "\n"
            r"$$\mathbb{P}(X = 4) = \left(\frac{13}{20}\right)^4 \left(\frac{7}{20}\right) = \frac{28561}{160000} \cdot \frac{7}{20} = \frac{199927}{3200000}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{199927}{3200000}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v3)}."
        ),
    )

    # 4. trap: cond_ge (memoryless property)
    def _ans_4() -> float:
        p = Fraction(1, 5)
        val = (1 - p) ** 3
        assert val == Fraction(64, 125)
        return float(val)

    v4 = _ans_4()
    pb.add(
        4,
        bucket="trap",
        trap_tag="memoryless_reset",
        mode_tags=["cond_ge"],
        params={"p": 0.2, "op": "cond_ge", "a": 5, "b": 3},
        question=(
            r"An exploration team drills mutually independent test wells, each striking oil with probability $0.2$. "
            r"Let $X \sim \mathrm{G}(0.2)$ be the number of dry wells before the first oil strike (support $\{0, 1, 2, \dots\}$). "
            r"Given that at least $5$ wells are dry before the first strike ($X \ge 5$), what is the conditional probability that "
            r"at least $3$ additional wells are dry before the first strike ($X \ge 8$)?"
        ),
        answer_exact="64/125",
        compute_fn=_ans_4,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X \sim \mathrm{G}(0.2)$ be the number of failures before the first success (support $\{0, 1, 2, \dots\}$). "
            r"We seek $\mathbb{P}(X \ge 5 + 3 \mid X \ge 5) = \mathbb{P}(X \ge 8 \mid X \ge 5)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By the lack-of-memory property of the Geometric distribution, "
            r"$\mathbb{P}(X \ge a + b \mid X \ge a) = \frac{\mathbb{P}(X \ge a + b)}{\mathbb{P}(X \ge a)} = \frac{(1 - p)^{a+b}}{(1 - p)^a} = (1 - p)^b$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"With $p = \frac{1}{5}$, $a = 5$, and $b = 3$:"
            "\n"
            r"$$\mathbb{P}(X \ge 8 \mid X \ge 5) = \left(1 - \frac{1}{5}\right)^3 = \left(\frac{4}{5}\right)^3 = \frac{64}{125}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{64}{125}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v4)}."
        ),
    )

    # 5. twin of 004: cond_ge
    def _ans_5() -> float:
        p = Fraction(3, 10)
        val = (1 - p) ** 2
        assert val == Fraction(49, 100)
        return float(val)

    v5 = _ans_5()
    pb.add(
        5,
        bucket="twin",
        twin_of="S04-G02-004",
        mode_tags=["cond_ge"],
        params={"p": 0.3, "op": "cond_ge", "a": 4, "b": 2},
        question=(
            r"A continuous-integration runner executes mutually independent build attempts, each passing with probability $0.3$. "
            r"Let $X \sim \mathrm{G}(0.3)$ denote the number of failed builds before the first passing build (support $\{0, 1, 2, \dots\}$). "
            r"Given that the first $4$ builds fail ($X \ge 4$), what is the conditional probability that at least $6$ builds fail in total before the first pass ($X \ge 6$)?"
        ),
        answer_exact="49/100",
        compute_fn=_ans_5,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $X \sim \mathrm{G}(0.3)$ be the number of failed builds before the first pass (support $\{0, 1, 2, \dots\}$). "
            r"We seek $\mathbb{P}(X \ge 4 + 2 \mid X \ge 4) = \mathbb{P}(X \ge 6 \mid X \ge 4)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By the lack-of-memory property of $\mathrm{G}(p)$, $\mathbb{P}(X \ge a + b \mid X \ge a) = (1 - p)^b$."
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"With $p = \frac{3}{10}$, $a = 4$, and $b = 2$:"
            "\n"
            r"$$\mathbb{P}(X \ge 6 \mid X \ge 4) = \left(\frac{7}{10}\right)^2 = \frac{49}{100}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{49}{100}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v5)}."
        ),
    )

    return pb.build_list()


if __name__ == "__main__":
    rows = build()
    print(f"Built {len(rows)} valid records for S04-G02.")
