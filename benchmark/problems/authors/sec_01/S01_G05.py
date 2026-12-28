"""Author module for S01-G05: Three-Event Venn / Boolean Probability System."""

from __future__ import annotations

from fractions import Fraction
import sys
from pathlib import Path

ROOT = str(Path(__file__).resolve().parents[3])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from templates.author_lib import ProblemBuilder, fmt_p


def _assert_feasible(
    p_dgp: list[float],
    m_matrix: list[list[int]] | None,
    b: list[float] | None,
) -> None:
    assert len(p_dgp) == 8
    assert all(p >= 0.0 for p in p_dgp), f"Negative cell probability in {p_dgp}"
    assert abs(sum(p_dgp) - 1.0) < 1e-12, f"Sum of p_dgp != 1: {sum(p_dgp)}"
    if m_matrix is not None and b is not None:
        assert len(m_matrix) == len(b)
        for row, target in zip(m_matrix, b):
            lhs = sum(r * p for r, p in zip(row, p_dgp))
            assert abs(lhs - target) < 1e-12, f"Constraint mismatch: {lhs} != {target}"


def build() -> list[dict]:
    pb = ProblemBuilder("S01-G05")

    # Standard 7-row inclusion-exclusion observation matrix over [000,001,010,011,100,101,110,111]
    M_FULL = [
        [0, 0, 0, 0, 1, 1, 1, 1],  # A
        [0, 0, 1, 1, 0, 0, 1, 1],  # B
        [0, 1, 0, 1, 0, 1, 0, 1],  # C
        [0, 0, 0, 0, 0, 0, 1, 1],  # A & B
        [0, 0, 0, 0, 0, 1, 0, 1],  # A & C
        [0, 0, 0, 1, 0, 0, 0, 1],  # B & C
        [0, 0, 0, 0, 0, 0, 0, 1],  # A & B & C
    ]

    # 1. baseline: full 7-parameter 3-event inclusion-exclusion union
    b1 = [0.45, 0.35, 0.30, 0.15, 0.12, 0.10, 0.05]
    p1 = [0.22, 0.13, 0.15, 0.05, 0.23, 0.07, 0.10, 0.05]
    e1 = [0, 1, 1, 1, 1, 1, 1, 1]

    def _ans_1() -> float:
        _assert_feasible(p1, M_FULL, b1)
        val = (
            Fraction(45, 100)
            + Fraction(35, 100)
            + Fraction(30, 100)
            - Fraction(15, 100)
            - Fraction(12, 100)
            - Fraction(10, 100)
            + Fraction(5, 100)
        )
        assert val == Fraction(39, 50)
        return float(val)

    v1 = _ans_1()
    pb.add(
        1,
        bucket="baseline",
        mode_tags=["inclusion_exclusion_union"],
        params={"m_matrix": M_FULL, "b": b1, "e": e1, "f": None, "p_dgp": p1},
        question=(
            r"In a streaming-platform survey, let $A, B,$ and $C$ be the events that a household subscribes to "
            r"Music, Movies, and Sports packages, respectively. Suppose $\mathbb{P}(A) = 0.45$, $\mathbb{P}(B) = 0.35$, "
            r"$\mathbb{P}(C) = 0.30$, $\mathbb{P}(A \cap B) = 0.15$, $\mathbb{P}(A \cap C) = 0.12$, "
            r"$\mathbb{P}(B \cap C) = 0.10$, and $\mathbb{P}(A \cap B \cap C) = 0.05$. "
            r"What is the probability that a randomly selected household subscribes to at least one of the three packages?"
        ),
        answer_exact="39/50",
        compute_fn=_ans_1,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $A, B, C$ be the three subscription events over the $8$ atomic Venn cells $p_{ijk}$ for $(i,j,k) \in \{0,1\}^3$. "
            r"We seek $\mathbb{P}(A \cup B \cup C)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By the 3-event Inclusion–Exclusion Principle:"
            "\n"
            r"$$\mathbb{P}(A \cup B \cup C) = \mathbb{P}(A) + \mathbb{P}(B) + \mathbb{P}(C) - \mathbb{P}(A \cap B) - \mathbb{P}(A \cap C) - \mathbb{P}(B \cap C) + \mathbb{P}(A \cap B \cap C).$$"
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Substituting the given probabilities:"
            "\n"
            r"$$\mathbb{P}(A \cup B \cup C) = 0.45 + 0.35 + 0.30 - 0.15 - 0.12 - 0.10 + 0.05 = 0.78 = \frac{39}{50}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{39}{50}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v1)}."
        ),
    )

    # 2. edge_mode: conditional query f != None
    b2 = [0.40, 0.40, 0.50, 0.20, 0.20, 0.25, 0.10]
    p2 = [0.25, 0.15, 0.05, 0.15, 0.10, 0.10, 0.10, 0.10]
    e2 = [0, 0, 0, 0, 1, 1, 0, 0]  # A & B^c
    f2 = [0, 1, 0, 1, 0, 1, 0, 1]  # C

    def _ans_2() -> float:
        _assert_feasible(p2, M_FULL, b2)
        p_ac = Fraction(20, 100)
        p_abc = Fraction(10, 100)
        p_c = Fraction(50, 100)
        val = (p_ac - p_abc) / p_c
        assert val == Fraction(1, 5)
        return float(val)

    v2 = _ans_2()
    pb.add(
        2,
        bucket="edge_mode",
        mode_tags=["conditional_venn"],
        params={"m_matrix": M_FULL, "b": b2, "e": e2, "f": f2, "p_dgp": p2},
        question=(
            r"For three events $A, B, C$ in a sample space, suppose $\mathbb{P}(A) = 0.40$, $\mathbb{P}(B) = 0.40$, "
            r"$\mathbb{P}(C) = 0.50$, $\mathbb{P}(A \cap B) = 0.20$, $\mathbb{P}(A \cap C) = 0.20$, "
            r"$\mathbb{P}(B \cap C) = 0.25$, and $\mathbb{P}(A \cap B \cap C) = 0.10$. "
            r"Find the conditional probability $\mathbb{P}(A \cap B^c \mid C)$."
        ),
        answer_exact="1/5",
        compute_fn=_ans_2,
        working=(
            "**1. Setup & Random Variables**\n"
            r"The target event is $E = A \cap B^c$ and the conditioning event is $F = C$. We seek $\mathbb{P}(A \cap B^c \mid C)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By the definition of conditional probability and finite additivity over disjoint atomic cells:"
            "\n"
            r"$$\mathbb{P}(A \cap B^c \mid C) = \frac{\mathbb{P}(A \cap B^c \cap C)}{\mathbb{P}(C)} = \frac{\mathbb{P}(A \cap C) - \mathbb{P}(A \cap B \cap C)}{\mathbb{P}(C)}.$$"
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Substituting $\mathbb{P}(A \cap C) = 0.20$, $\mathbb{P}(A \cap B \cap C) = 0.10$, and $\mathbb{P}(C) = 0.50$:"
            "\n"
            r"$$\mathbb{P}(A \cap B^c \mid C) = \frac{0.20 - 0.10}{0.50} = \frac{0.10}{0.50} = \frac{1}{5}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{1}{5}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v2)}."
        ),
    )

    # 3. trap: underdetermined_venn_subtraction (Q11 structure, fresh story)
    m3 = [
        [0, 0, 0, 0, 0, 1, 0, 1],  # A & C
        [0, 0, 0, 0, 1, 1, 0, 0],  # A & B^c
        [0, 0, 0, 0, 1, 0, 0, 0],  # A & B^c & C^c
    ]
    b3 = [0.48, 0.30, 0.12]
    p3 = [0.08, 0.08, 0.08, 0.08, 0.12, 0.18, 0.08, 0.30]
    e3 = [0, 0, 0, 0, 0, 0, 0, 1]  # A & B & C

    def _ans_3() -> float:
        _assert_feasible(p3, m3, b3)
        p_abcc = Fraction(12, 100)
        p_abc_comp = Fraction(30, 100) - p_abcc  # P(A & B^c & C) = 0.18
        val = Fraction(48, 100) - p_abc_comp
        assert val == Fraction(3, 10)
        return float(val)

    v3 = _ans_3()
    pb.add(
        3,
        bucket="trap",
        trap_tag="underdetermined_venn_subtraction",
        mode_tags=["underdetermined_venn"],
        params={"m_matrix": m3, "b": b3, "e": e3, "f": None, "p_dgp": p3},
        question=(
            r"A software build passes three automated test suites: Unit ($A$), Integration ($B$), and Security ($C$). "
            r"Historical logs show that $\mathbb{P}(A \cap C) = 0.48$, $\mathbb{P}(A \cap B^c) = 0.30$, and "
            r"$\mathbb{P}(A \cap B^c \cap C^c) = 0.12$. What is the probability $\mathbb{P}(A \cap B \cap C)$ that "
            r"a build passes all three suites?"
        ),
        answer_exact="3/10",
        compute_fn=_ans_3,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $A, B, C$ be the events of passing Unit, Integration, and Security suites. We seek $p_{111} = \mathbb{P}(A \cap B \cap C)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Even though the individual marginals $\mathbb{P}(A), \mathbb{P}(B), \mathbb{P}(C)$ are not given, partitioning $A \cap B^c$ and $A \cap C$ into atomic Venn cells gives:"
            "\n"
            r"$$\mathbb{P}(A \cap B^c) = \mathbb{P}(A \cap B^c \cap C) + \mathbb{P}(A \cap B^c \cap C^c), \qquad \mathbb{P}(A \cap C) = \mathbb{P}(A \cap B \cap C) + \mathbb{P}(A \cap B^c \cap C).$$"
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"First, $\mathbb{P}(A \cap B^c \cap C) = 0.30 - 0.12 = 0.18$. Then:"
            "\n"
            r"$$\mathbb{P}(A \cap B \cap C) = 0.48 - 0.18 = 0.30 = \frac{3}{10}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{3}{10}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v3)}."
        ),
    )

    # 4. trap: at_least_two_vs_exactly_two
    b4 = [0.50, 0.45, 0.40, 0.22, 0.18, 0.16, 0.08]
    p4 = [0.13, 0.14, 0.15, 0.08, 0.18, 0.10, 0.14, 0.08]
    e4 = [0, 0, 0, 1, 0, 1, 1, 0]  # exactly two of A, B, C

    def _ans_4() -> float:
        _assert_feasible(p4, M_FULL, b4)
        val = Fraction(22, 100) + Fraction(18, 100) + Fraction(16, 100) - 3 * Fraction(8, 100)
        assert val == Fraction(8, 25)
        return float(val)

    v4 = _ans_4()
    pb.add(
        4,
        bucket="trap",
        trap_tag="at_least_two_vs_exactly_two",
        mode_tags=["exactly_two_venn"],
        params={"m_matrix": M_FULL, "b": b4, "e": e4, "f": None, "p_dgp": p4},
        question=(
            r"For three events $A, B, C$, suppose $\mathbb{P}(A) = 0.50$, $\mathbb{P}(B) = 0.45$, $\mathbb{P}(C) = 0.40$, "
            r"$\mathbb{P}(A \cap B) = 0.22$, $\mathbb{P}(A \cap C) = 0.18$, $\mathbb{P}(B \cap C) = 0.16$, and "
            r"$\mathbb{P}(A \cap B \cap C) = 0.08$. What is the probability that **exactly two** of the three events occur?"
        ),
        answer_exact="8/25",
        compute_fn=_ans_4,
        working=(
            "**1. Setup & Random Variables**\n"
            r"The event that exactly two of $A, B, C$ occur is the disjoint union of $p_{110} = \mathbb{P}(A \cap B \cap C^c)$, "
            r"$p_{101} = \mathbb{P}(A \cap B^c \cap C)$, and $p_{011} = \mathbb{P}(A^c \cap B \cap C)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"Since each pairwise intersection includes $A \cap B \cap C$, subtracting $p_{111}$ from each of the three pairwise intersections gives:"
            "\n"
            r"$$\mathbb{P}(\text{exactly two}) = \mathbb{P}(A \cap B) + \mathbb{P}(A \cap C) + \mathbb{P}(B \cap C) - 3\,\mathbb{P}(A \cap B \cap C).$$"
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"Substituting the given values (note the coefficient $3$, not $2$):"
            "\n"
            r"$$\mathbb{P}(\text{exactly two}) = 0.22 + 0.18 + 0.16 - 3(0.08) = 0.56 - 0.24 = 0.32 = \frac{8}{25}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{8}{25}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v4)}."
        ),
    )

    # 5. twin of 003: underdetermined_venn_subtraction
    m5 = m3
    b5 = [0.42, 0.27, 0.11]
    p5 = [0.094, 0.094, 0.094, 0.094, 0.11, 0.16, 0.094, 0.26]
    e5 = e3

    def _ans_5() -> float:
        _assert_feasible(p5, m5, b5)
        p_abc_comp = Fraction(27, 100) - Fraction(11, 100)
        val = Fraction(42, 100) - p_abc_comp
        assert val == Fraction(13, 50)
        return float(val)

    v5 = _ans_5()
    pb.add(
        5,
        bucket="twin",
        twin_of="S01-G05-003",
        mode_tags=["underdetermined_venn"],
        params={"m_matrix": m5, "b": b5, "e": e5, "f": None, "p_dgp": p5},
        question=(
            r"A clinical diagnostic panel tests patients for three biomarkers $A, B,$ and $C$. Across a large cohort, "
            r"$\mathbb{P}(A \cap C) = 0.42$, $\mathbb{P}(A \cap B^c) = 0.27$, and $\mathbb{P}(A \cap B^c \cap C^c) = 0.11$. "
            r"What is the probability $\mathbb{P}(A \cap B \cap C)$ that a patient tests positive for all three biomarkers?"
        ),
        answer_exact="13/50",
        compute_fn=_ans_5,
        working=(
            "**1. Setup & Random Variables**\n"
            r"Let $A, B, C$ denote positive results for the three biomarkers. We seek $\mathbb{P}(A \cap B \cap C)$."
            "\n\n"
            "**2. Method & Formula**\n"
            r"By finite additivity over disjoint Venn regions:"
            "\n"
            r"$$\mathbb{P}(A \cap B^c \cap C) = \mathbb{P}(A \cap B^c) - \mathbb{P}(A \cap B^c \cap C^c), \qquad \mathbb{P}(A \cap B \cap C) = \mathbb{P}(A \cap C) - \mathbb{P}(A \cap B^c \cap C).$$"
            "\n\n"
            "**3. Substitution & Derivation**\n"
            r"First, $\mathbb{P}(A \cap B^c \cap C) = 0.27 - 0.11 = 0.16$. Hence:"
            "\n"
            r"$$\mathbb{P}(A \cap B \cap C) = 0.42 - 0.16 = 0.26 = \frac{13}{50}.$$"
            "\n\n"
            "**4. Exact Answer**\n"
            r"$\frac{13}{50}$."
            "\n\n"
            "**5. Numerical Evaluation**\n"
            f"Evaluating the fraction gives {fmt_p(v5)}."
        ),
    )

    return pb.build_list()


if __name__ == "__main__":
    rows = build()
    print(f"Built {len(rows)} valid records for S01-G05.")
