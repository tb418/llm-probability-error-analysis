# Mandatory 5-Part Format for the `"working"` Field

Every problem's `"working"` field MUST contain **these exact 5 bold headings** in this exact order (enforced by `ProblemBuilder` and `benchmark/scripts/verify_problems.py`):

```markdown
**1. Setup & Random Variables**
<Define every random variable, event, and parameter explicitly using MAST20004 notation and unambiguous prose (e.g., state whether geometric counts failures before the 1st success, whether exponential/gamma uses rate, and that N(mu, sigma^2) uses variance). State the exact target probability P(E) or P(E | C).>

**2. Method & Formula**
<Name the exact MAST20004 definition, law, or theorem used (e.g., Law of Total Probability, Bayes' Theorem, Bivariate Jacobian formula, PGF convolution, Central Limit Theorem without continuity correction) and write the general symbolic formula before substituting numbers.>

**3. Substitution & Derivation**
<Plug in the problem's exact parameter values and show every intermediate analytical step cleanly (normalization constant, integration limits, Jacobian determinant, moment-matching algebra, transition matrix powers, or standardization z-scores). Every displayed intermediate value must be exact or accurately rounded from the Python analytical computation.>

**4. Exact Answer**
<Give the simplified exact closed-form expression (or for `Approximate` families, the exact textbook approximation expression, clearly noting whether it is the Poisson or uncorrected CLT approximation).>

**5. Numerical Evaluation**
<State the final numerical probability rounded to 6 decimal places AND 4 decimal places, strictly matching `answer_numeric` computed in `compute_fn()`. For `Exact` format: `0.761897` (or `0.7619` to 4 decimal places). For `Approximate` format, also state the exact true probability if known in parentheses without conflating it with `answer_numeric`.>
```
