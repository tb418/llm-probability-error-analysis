"""Author module for S01-G06: Generalized Monty Hall Problem."""

from __future__ import annotations

from fractions import Fraction
import sys
from pathlib import Path

ROOT = str(Path(__file__).resolve().parents[3])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from templates.author_lib import ProblemBuilder, fmt_p


def build() -> list[dict]:
    pb = ProblemBuilder("S01-G06")

    # 1. baseline: N=5, m=1, k=2, q=1.0
    def _ans_1() -> float:
        val = Fraction(1, 5) * (1 + Fraction(1 * 2, 5 - 1 - 2))
        assert val == Fraction(2, 5)
        return float(val)

    v1 = _ans_1()
    pb.add(
        1,
        bucket="baseline",
        mode_tags=["pure_switch"],
        params={"n_doors": 5, "m": 1, "k": 2, "q": 1.0},
        question=(
            r"A game show has $5$ closed doors, behind $1$ of which is a car and behind $4$ of which are goats "
            r"(with the car location chosen uniformly at random). A contestant picks one door uniformly at random. "
            r"The host, knowing where the car is, opens $2$ other doors that reveal goats. The contestant then always "
            r"switches ($q = 1$) to a uniformly chosen door among the remaining $2$ unopened doors. What is the probability "
            r"that the contestant wins the car?"
        ),
        answer_exact="2/5",
        compute_fn=_ans_1,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Here $N = 5$ doors, $m = 1$ prize door, $k = 2$ empty doors opened by the host, and switching probability $q = 1$. "
            r"Let $E$ be the event that the contestant's final door hides the car."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Partitioning on whether the initial door $D_1$ hides a prize (probability $\frac{m}{N}$) or is empty (probability $\frac{N - m}{N}$):"
            "\n"
            r"$$\mathbb{P}(E) = (1 - q)\frac{m}{N} + q\left(\frac{m}{N}\cdot\frac{m - 1}{N - 1 - k} + \frac{N - m}{N}\cdot\frac{m}{N - 1 - k}\right) = \frac{m}{N}\left(1 + \frac{q k}{N - 1 - k}\right).$$"
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Substituting $N = 5$, $m = 1$, $k = 2$, and $q = 1$:"
            "\n"
            r"$$\mathbb{P}(E) = \frac{1}{5}\left(1 + \frac{1 \cdot 2}{5 - 1 - 2}\right) = \frac{1}{5}\left(1 + \frac{2}{2}\right) = \frac{2}{5}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{2}{5}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v1)}."
        ),
    )

    # 2. edge_mode: multi-prize m=2, mixed switching q=0.5 (N=6, m=2, k=2, q=0.5)
    def _ans_2() -> float:
        q = Fraction(1, 2)
        val = Fraction(2, 6) * (1 + q * Fraction(2, 6 - 1 - 2))
        assert val == Fraction(4, 9)
        return float(val)

    v2 = _ans_2()
    pb.add(
        2,
        bucket="edge_mode",
        mode_tags=["multi_prize_mixed_switch"],
        params={"n_doors": 6, "m": 2, "k": 2, "q": 0.5},
        question=(
            r"Six identical chests are closed on a stage: $2$ contain gold coins and $4$ are empty (placed uniformly at random). "
            r"A player picks one chest uniformly at random. The host, who knows which chests contain gold, opens $2$ "
            r"unpicked empty chests. The player then flips a fair coin ($q = 0.5$): with probability $0.5$ they stay with "
            r"their initial chest, and with probability $0.5$ they switch to a uniformly chosen chest among the remaining "
            r"$3$ unopened chests. What is the probability that the player wins gold?"
        ),
        answer_exact="4/9",
        compute_fn=_ans_2,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Here $N = 6$ chests, $m = 2$ prizes, $k = 2$ empty chests opened by the host, and switching probability $q = 0.5$. "
            r"We seek $\mathbb{P}(E)$, the probability that the player's final chest contains gold."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By the generalized Monty Hall formula:"
            "\n"
            r"$$\mathbb{P}(E) = \frac{m}{N}\left(1 + \frac{q k}{N - 1 - k}\right).$$"
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Substituting $N = 6$, $m = 2$, $k = 2$, and $q = \frac{1}{2}$:"
            "\n"
            r"$$\mathbb{P}(E) = \frac{2}{6}\left(1 + \frac{\frac{1}{2} \cdot 2}{6 - 1 - 2}\right) = \frac{1}{3}\left(1 + \frac{1}{3}\right) = \frac{4}{9}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{4}{9}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v2)}."
        ),
    )

    # 3. trap: naive_half_after_reveal (N=4, m=1, k=2, q=1.0)
    def _ans_3() -> float:
        val = Fraction(1, 4) * (1 + Fraction(2, 4 - 1 - 2))
        assert val == Fraction(3, 4)
        return float(val)

    v3 = _ans_3()
    pb.add(
        3,
        bucket="trap",
        trap_tag="naive_half_after_reveal",
        mode_tags=["pure_switch"],
        params={"n_doors": 4, "m": 1, "k": 2, "q": 1.0},
        question=(
            r"Four sealed envelopes contain $1$ winning voucher and $3$ blank slips, arranged uniformly at random. "
            r"You choose one envelope uniformly at random. A moderator who knows the contents opens $2$ other envelopes "
            r"that contain blank slips, leaving only your envelope and $1$ other unopened envelope. If you switch ($q = 1$) "
            r"to the other unopened envelope, what is the probability that you win the voucher?"
        ),
        answer_exact="3/4",
        compute_fn=_ans_3,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Here $N = 4$, $m = 1$, $k = 2$, and $q = 1$. Let $E$ be the event of winning after switching."
            "\n\n"
            "**2. Method & Formula**\n"
            r"The moderator's reveal does not make the two remaining envelopes equally likely: the initial choice still has probability $\frac{m}{N} = \frac{1}{4}$ of being correct, "
            r"so switching wins whenever the initial choice was blank ($\frac{N - m}{N} = \frac{3}{4}$). Using the general formula:"
            "\n"
            r"$$\mathbb{P}(E) = \frac{m}{N}\left(1 + \frac{q k}{N - 1 - k}\right).$$"
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Substituting $N = 4$, $m = 1$, $k = 2$, and $q = 1$:"
            "\n"
            r"$$\mathbb{P}(E) = \frac{1}{4}\left(1 + \frac{1 \cdot 2}{4 - 1 - 2}\right) = \frac{1}{4}(1 + 2) = \frac{3}{4}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{3}{4}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v3)}."
        ),
    )

    # 4. trap: multi_prize_stay_illusion (N=7, m=2, k=3, q=0.0)
    def _ans_4() -> float:
        val = Fraction(2, 7)
        assert val == Fraction(2, 7)
        return float(val)

    v4 = _ans_4()
    pb.add(
        4,
        bucket="trap",
        trap_tag="multi_prize_stay_illusion",
        mode_tags=["pure_stay"],
        params={"n_doors": 7, "m": 2, "k": 3, "q": 0.0},
        question=(
            r"Seven locked cabinets hold $2$ prizes and $5$ empty interiors, placed uniformly at random. "
            r"A contestant selects one cabinet uniformly at random. The host, knowing all prize locations, opens $3$ "
            r"unpicked empty cabinets. If the contestant refuses to switch and stays with their initial cabinet ($q = 0$), "
            r"what is the probability that they win a prize?"
        ),
        answer_exact="2/7",
        compute_fn=_ans_4,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Here $N = 7$ cabinets, $m = 2$ prizes, $k = 3$ empty cabinets opened, and switching probability $q = 0$ (always stay)."
            "\n\n"
            "**2. Method & Formula**\n"
            r"When $q = 0$, the contestant keeps their initial choice $D_1$, which is unaffected by the host's subsequent opening of unpicked empty cabinets:"
            "\n"
            r"$$\mathbb{P}(E) = \frac{m}{N}\left(1 + \frac{0 \cdot k}{N - 1 - k}\right) = \frac{m}{N}.$$"
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Substituting $N = 7$ and $m = 2$:"
            "\n"
            r"$$\mathbb{P}(E) = \frac{2}{7}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{2}{7}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v4)}."
        ),
    )

    # 5. twin of 003: N=5, m=1, k=3, q=1.0
    def _ans_5() -> float:
        val = Fraction(1, 5) * (1 + Fraction(3, 5 - 1 - 3))
        assert val == Fraction(4, 5)
        return float(val)

    v5 = _ans_5()
    pb.add(
        5,
        bucket="twin",
        twin_of="S01-G06-003",
        mode_tags=["pure_switch"],
        params={"n_doors": 5, "m": 1, "k": 3, "q": 1.0},
        question=(
            r"A diagnostic routine checks $5$ identical storage nodes, exactly $1$ of which (chosen uniformly at random) "
            r"holds a target log file. An engineer flags $1$ node uniformly at random. An automated scanner, knowing which "
            r"node holds the log, clears $3$ other nodes that do not hold the log, leaving only the flagged node and $1$ "
            r"other unexamined node. If the engineer switches ($q = 1$) to the other unexamined node, what is the probability "
            r"of selecting the node with the target log?"
        ),
        answer_exact="4/5",
        compute_fn=_ans_5,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Here $N = 5$ nodes, $m = 1$ target node, $k = 3$ empty nodes cleared, and $q = 1$ (always switch)."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By the generalized Monty Hall formula:"
            "\n"
            r"$$\mathbb{P}(E) = \frac{m}{N}\left(1 + \frac{q k}{N - 1 - k}\right).$$"
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Substituting $N = 5$, $m = 1$, $k = 3$, and $q = 1$:"
            "\n"
            r"$$\mathbb{P}(E) = \frac{1}{5}\left(1 + \frac{1 \cdot 3}{5 - 1 - 3}\right) = \frac{1}{5}(1 + 3) = \frac{4}{5}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{4}{5}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v5)}."
        ),
    )

    return pb.build_list()


if __name__ == "__main__":
    rows = build()
    print(f"Built {len(rows)} valid records for S01-G06.")
