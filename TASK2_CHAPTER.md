# 4. Finite-Sample Penalty Calibration and Population CVaR Certificate

Building on the validated robust CVaR framework in Chapter 3, this chapter presents
Research Task 2. It addresses the core research question: **how to select the penalty
parameter η₂ from a finite training sample so that the resulting portfolio carries
a statistically justified upper bound on its population CVaR under the true
data-generating distribution.**

The task proceeds in four steps: (1) quantify finite-sample uncertainty with a
concentration bound on the transport distance; (2) derive a general population-risk
certificate from the robust score; (3) specialise it to the smoothed CVaR loss; and
(4) construct a data-driven finite-grid calibration rule for η₂. All results are
validated by controlled Monte Carlo simulations on finite-support synthetic data, where
the true population distribution is known to the experimenter but **not** used by the
calibration algorithm.

Throughout this chapter we use exactly the setup validated in Task 1: a long-only
three-asset portfolio, w = softmax(v), loss L(w, R) = −wᵀR, α = 0.9, ε = 0.01,
transport cost c(x, y) = ‖x − y‖₂² (p = 2), and fixed decision-regularisation
η₁ = 0.01. The empirical distribution of n training samples is denoted by P̂ₙ.

---

## 4.1 Step 1: Quantify Finite-Sample Uncertainty

### 4.1.1 Statistical setting

Training returns R₁, …, Rₙ are i.i.d. draws from a population distribution P
supported on a finite scenario set

![Finite scenario support](docs/formulas/ch01_support.png)

The empirical distribution P̂ₙ puts mass 1/n on each observed sample. Since P̂ₙ only
approximates P, a portfolio optimised on P̂ₙ may underestimate the true tail risk. We
first bound the transport distance d_c(P̂ₙ, P), where for probability measures μ, ν on Ξ₀

![Transport distance](docs/formulas/ch02_transport.png)

### 4.1.2 Concentration of the total variation distance

For any **fixed** event A ⊆ Ξ₀, P̂ₙ(A) is the sample average of independent Bernoulli
indicators with mean P(A). Hoeffding's inequality gives

![Hoeffding inequality](docs/formulas/ch03_hoeffding.png)

There are 2^K subsets of Ξ₀. Applying the union bound, and writing
TV(P̂ₙ, P) = sup over A ⊆ Ξ₀ of |P̂ₙ(A) − P(A)|,

![TV concentration](docs/formulas/ch04_tv.png)

Setting the right-hand side equal to γ and solving for t gives

![Total variation threshold](docs/formulas/ch05_tn.png)

### 4.1.3 From total variation to transport distance

Let C₀ = max_{x, y ∈ Ξ₀} c(x, y) be the maximum pairwise transport cost. Construct a
coupling that leaves matched probability mass in place and moves only the mismatched
mass: if δₖ = P({xₖ}) − P̂ₙ({xₖ}), move the positive excesses to the deficits. The total
mass moved is Σₖ δₖ⁺ = ½ Σₖ |δₖ| = TV(P̂ₙ, P), and each unit of mass costs at most C₀.
Hence

![Transport distance bounded by total variation](docs/formulas/ch06_dc_tv.png)

Combining the two inequalities yields the finite-sample transport bound

![Finite-sample transport radius](docs/formulas/ch07_rn.png) **(5)**

with guarantee

![Concentration event](docs/formulas/ch08_event.png) **(6)**

The bound decreases in n, increases in K and in the confidence level 1 − γ, and scales
with the scenario diameter through C₀.

### 4.1.4 Properties and limitations

The union bound over 2^K subsets is deliberately simple and can be conservative for
large K; the bound is **valid but not sharp**. Since C₀ is the worst-case pairwise
cost, rare extreme scenarios inflate the bound even when they are seldom observed.
These limitations are acknowledged explicitly: they affect the *tightness* of the
certificate, never its *validity*. The simulation study keeps K = 5 (the baseline
finite-support population of Task 1) so that this simple bound remains informative.

---

## 4.2 Step 2: Derive a General Population-Risk Certificate

### 4.2.1 From robust score to population guarantee

For any fixed loss function h that is continuous on the compact support, the robust
score is defined in primal form as

![Robust score in primal form](docs/formulas/ch09_robust_primal.png)

The true distribution P is a feasible choice for μ in the supremum (take μ = P), so
evaluating the supremum there gives the deterministic inequality

![Deterministic lower bound](docs/formulas/ch10_lower.png)

On the event in (6), d_c(P̂ₙ, P) ≤ r_n(γ); substituting and rearranging gives the
general population-risk certificate

![General population-risk certificate](docs/formulas/ch11_certificate.png) **(7)**

valid with probability at least 1 − γ. (No additional condition on h beyond finiteness
of the supremum is needed: the argument uses only that P is feasible.)

### 4.2.2 The core trade-off — with a caveat

The right-hand side of (7) has two components with opposite dependence on η₂:

1. Φ_{η₂}(h; P̂ₙ) is **non-decreasing** in η₂ for fixed h: a larger η₂ weakens the
   distance penalty, enlarging the effective ambiguity set and raising the worst-case
   score. It is bounded above by sup_{y ∈ Ξ} h(y).
2. r_n(γ)²/(2η₂) is **strictly decreasing** in η₂.

For many fixed losses their sum B(η₂) = Φ_{η₂} + r_n²/(2η₂) indeed displays a
U-shaped profile and has an interior minimum (this is visualised for the smoothed CVaR
loss at a fixed (w, τ) in `task2_results/fig_tradeoff.png`, left panel). **However,
a global U-shape and an interior minimiser are not guaranteed in general**: if Φ is
flat over a range, B can be monotone there; and when the portfolio is re-optimised for
each candidate, the loss h itself changes, so Φ need not even be monotone across
candidates. Therefore we do **not** rely on solving a continuous one-dimensional
optimisation problem; the calibration rule below minimises B over a prespecified
finite grid, which is valid regardless of the shape of B. This is an important
correction to the draft reference text, which asserted that the U-shape "admits a
minimum" as a general property.

---

## 4.3 Step 3: Specialise the Certificate to CVaR

### 4.3.1 From general loss to CVaR

Task 1 established the uniform approximation f_ε(z) ≥ (z)₊ for all z.
Consequently, for every portfolio w, threshold τ and scenario r,

![Smoothed loss dominates hinge loss](docs/formulas/ch12_u_ineq.png)

Taking expectations and then the infimum over τ on the right-hand side yields, by the
Rockafellar–Uryasev representation,

![CVaR bounded by expected smoothed loss](docs/formulas/ch13_cvar_upper.png)

Applying certificate (7) to the fixed loss h = U_ε(w, τ; ·) gives the main statistical
result of this project:

![CVaR population-risk certificate](docs/formulas/ch14_cvar_cert.png) **(8)**

with probability at least 1 − γ.

### 4.3.2 Simultaneous validity

The concentration event {d_c(P̂ₙ, P) ≤ r_n(γ)} depends only on
(P, P̂ₙ, n, γ, Ξ₀, c) — **not** on w, τ or η₂. Therefore (8) holds simultaneously for
all portfolios, all thresholds, and all candidate penalty values considered in the
calibration. No union bound over the decision space or over the candidate grid is
required. This property is what makes the "select η₂ by minimising a certificate"
procedure statistically sound.

---

## 4.4 Step 4: Certificate-Driven Finite-Grid η₂ Selection

### 4.4.1 Calibration algorithm

1. **Prespecify the candidate grid** before observing the data; we use logarithmically
   spaced values H = {0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0}, spanning
   strong to weak penalties.
2. **For each candidate penalty η₂(j) in H**:
   - solve the regularised robust CVaR problem with the deterministic L-BFGS-B solver
     (multiple restarts) to obtain the portfolio (ŵ(j), τ̂(j));
   - evaluate the **exact** robust score
     Φ(j) = Φ_{η₂(j)}(U_ε(ŵ(j), τ̂(j); ·); P̂ₙ);
   - form the certificate B(j) = Φ(j) + r_n(γ)²/(2η₂(j)).
3. **Select the tightest certificate**:

![Selection rule](docs/formulas/ch15_selection.png) **(9)**

Output: the selected index ĵ (the minimiser in (9)), the selected penalty
η̂₂ = η₂(ĵ), the corresponding portfolio (ŵ(ĵ), τ̂(ĵ)), and its certificate B(ĵ).

### 4.4.2 Numerical integrity requirement — corrected statement

A numerical evaluation that *underestimates* the robust supremum does not yield a valid
upper certificate. Two points are essential and were handled explicitly in the
implementation:

- **The certificate must use Φ, not the solver value J.** L-BFGS-B minimises the
  *regularised* objective J = Φ + (η₁/2)(‖v‖² + τ²) over (v, τ, s). At convergence this
  is the number returned in `res.fun`, so using `res.fun` as the robust score reports
  the wrong certificate (it includes the regulariser). In the baseline sample, for
  instance, J − Φ ≈ 7.2 × 10⁻⁴ for every candidate. The implementation therefore
  recomputes Φ at the selected (ŵ, τ̂) using `robust_score_exact`: the inner supremum
  over y is exact because Ξ = Ξ₀ is finite, and the outer infimum over the dual
  variable a ≥ 0 is solved to precision by a one-dimensional Brent minimisation. The
  training samples are drawn **from** Ξ₀, so P̂ₙ is a probability distribution on Ξ and
  the dual representation holds with equality.
- **L-BFGS-B alone does not certify optimality.** It is used only to obtain candidate
  portfolios; the certificate is computed by an independent, exact dual evaluation at
  those portfolios. Stochastic SGLD iterates are never used for certificate computation,
  since their approximation noise could break the upper-bound property.

These points correct the draft reference text, which claimed that using the L-BFGS-B
solver "ensures that the robust score is evaluated at a converged optimum" and whose
code sketch set `cert = res.fun + r_n**2/(2*eta2)`.

---

## 4.5 Simulation Validation

### 4.5.1 Experiment design

All experiments use the three-asset finite-support population of Task 1
(K = 5; scenario probabilities 0.25 / 0.25 / 0.20 / 0.20 / 0.10). The true
distribution is known to the experimenter but never used by the calibration algorithm.
Training sets are i.i.d. draws from P; each setting is repeated with independent
training samples. The exact population CVaR is computed with an atom-aware formula
(sorting losses and splitting the probability atom at the α-quantile).

**Metrics**: coverage (fraction of runs with B(ĵ) ≥ CVaR_{α,P}),
average certificate, average conservatism B(ĵ) − CVaR_{α,P},
and modal η̂₂. **Comparators**: fixed η₂ ∈ {0.01, 0.1, 1.0}.
Baseline uses n = 100, γ = 0.05, 200 repetitions; sensitivity settings use 100
repetitions each.

### 4.5.2 Baseline result and fixed-η₂ comparison

| Setting | Coverage | Target 1 − γ | Avg. certificate | Avg. conservatism | Modal η̂₂ |
|---|---|---|---|---|---|
| Baseline (n = 100, γ = 0.05) | **100%** | 95% | 0.04629 | 0.00769 | 0.005 |

| Scheme | Coverage | Mean true CVaR | Avg. certificate | Avg. conservatism |
|---|---|---|---|---|
| **Calibrated (eq. 9)** | 100% | 0.03860 | **0.04629** | **0.00769** |
| Fixed η₂ = 0.01 | 100% | 0.03862 | 0.04658 | 0.00796 |
| Fixed η₂ = 0.1 | 100% | 0.03858 | 0.04741 | 0.00882 |
| Fixed η₂ = 1.0 | 100% | 0.03858 | 0.04757 | 0.00898 |

**Interpretation.** Empirical coverage (100%) exceeds the 95% target, confirming
validity. Average conservatism of 0.00769 means the certificate exceeds the true CVaR by
about 0.77 percentage points on average — tight for a finite-sample guarantee. The
calibrated rule yields the *smallest* certificate of all four schemes while the true
CVaR of the selected portfolios is unchanged (0.0386 in every scheme): it improves the
guarantee without sacrificing portfolio quality. The modal η̂₂ = 0.005
indicates a strong penalty at this sample size.

### 4.5.3 Sensitivity analysis

| Setting | Coverage | Target | Avg. certificate | Avg. conservatism | Modal η̂₂ |
|---|---|---|---|---|---|
| n = 50 | 100% | 95% | 0.04651 | 0.00790 | 0.005 |
| n = 100 | 100% | 95% | 0.04627 | 0.00766 | 0.005 |
| n = 200 | 100% | 95% | 0.04618 | 0.00759 | 0.005 |
| n = 500 | 100% | 95% | 0.04613 | 0.00754 | 0.005 |
| Tail severity × 1.0 | 100% | 95% | 0.04634 | 0.00774 | 0.005 |
| Tail severity × 1.5 | 100% | 95% | 0.06392 | 0.00705 | 0.005 |
| Tail severity × 2.5 | 100% | 95% | 0.09872 | 0.00685 | **0.02** |
| Rare stress (2%, −10%) | 100% | 95% | 0.09767 | **0.07872** | 0.01 |
| γ = 0.10 | 100% | 90% | 0.04630 | 0.00770 | 0.005 |
| γ = 0.05 | 100% | 95% | 0.04632 | 0.00772 | 0.005 |
| γ = 0.01 | 100% | 99% | 0.04636 | 0.00776 | 0.005 |

**Sample size.** Coverage holds for all n; conservatism shrinks monotonically from
0.00790 to 0.00754 as n grows — consistent with r_n ∝ 1/√n — while the
modal penalty is stable at 0.005 in this range.

**Tail severity.** Scaling the adverse scenario by 2.5 raises the true CVaR from 0.0386
to 0.0919 and the certificate to 0.0987, yet conservatism *decreases* slightly. The
modal η̂₂ shifts from 0.005 to 0.02 (85/100 runs select 0.02): because
C₀ grows with scenario spread, the statistical correction r_n²/(2η₂) becomes
more important and the calibration automatically weakens the penalty.

**Rare-stress mixture.** A 2%-probability −10% scenario is rarely observed in
n = 100 samples, inflating C₀ while providing little empirical information. Coverage
remains valid, but conservatism rises sharply to 0.0787. This is the inherent price of
a finite-sample guarantee under rare events, not a defect of the selection rule; the
modal penalty moves to 0.01/0.02 to compensate.

**Confidence level.** Raising confidence from 90% to 99% barely changes conservatism
(0.00770 → 0.00776), since log(1/γ) enters r_n only under a square root.

**Selection frequencies.** `task2_results/selection_counts.csv` and
`viz_selection_heatmap.png` show the full distribution of η̂₂: baseline
155/200 at 0.005 and 45/200 at 0.01; severity ×2.5: 85/100 at 0.02; rare stress:
60/100 at 0.01 and 38/100 at 0.02. **Figures**: `fig_tradeoff.png` (U-shaped trade-off
at fixed loss vs. flat portfolio-level curve), `fig_overview.png`, `viz_dashboard.png`,
`viz_calibrated_vs_fixed.png`, `viz_sensitivity.png`.

---

## 4.6 Summary of Task 2 Findings

1. A finite-support concentration bound for the transport distance between the empirical
   and true distributions, with explicit dependence on n, K, γ and C₀
   (eqs. 5–6).
2. A valid high-probability upper bound for population CVaR, obtained by combining the
   exact robust score with the statistical correction r_n²/(2η₂); the same
   concentration event makes the bound simultaneously valid for all decisions and all
   candidate penalties (eqs. 7–8).
3. A principled, data-driven calibration rule selecting η₂ by minimising the valid
   certificate on a prespecified finite grid, requiring neither hold-out data nor manual
   tuning (eq. 9). The exact-dual evaluation of Φ — not the solver value J — is
   essential for numerical integrity.

Simulation evidence confirms coverage ≥ target across baseline, heavy-tail, rare-event
and varying-sample-size settings, and shows the calibrated rule adapting penalty strength
to data characteristics while producing tighter guarantees than fixed penalties. The
principal limitation is the deliberately simple finite-support, i.i.d.-sampling bound:
it can be conservative (especially with rare extreme scenarios or large K), which
affects tightness only, never validity.

---

## Appendix: Corrections to the Reference Draft

The following points in the reference text generated by another assistant were corrected
above; they should not be copied into the thesis unchanged:

1. **`cert = res.fun + r_n**2/(2*eta2)` is wrong.** `res.fun` is the *regularised*
   objective J, not Φ; the difference measured on the baseline sample is
   ≈ 7.2 × 10⁻⁴. The certificate must use the exact robust score at the
   selected portfolio (`robust_score_exact` in `cvar_calib/core.py`).
2. **"Their sum therefore exhibits a U-shaped pattern and admits a minimum"** is not a
   general theorem. The U-shape is observed for a fixed loss; with re-optimised
   portfolios B(η₂) can be nearly flat or non-monotone. This is exactly why a
   *finite prespecified grid* minimisation is used instead of solving a continuous
   one-dimensional problem.
3. **"L-BFGS-B ensures the robust score is evaluated at a converged optimum"** overstates
   what the solver guarantees. L-BFGS-B supplies candidate portfolios; certificate
   validity comes from the independent exact evaluation of the dual supremum at those
   portfolios (finite Ξ₀ + Brent minimisation in a), with training samples lying
   on the grid.
4. **Monotonicity of Φ in η₂ holds for a fixed loss function** (Task 1, V4);
   it need not hold across the re-optimised portfolios of different candidates. The
   simultaneous-validity argument does not require cross-candidate monotonicity.
5. Minor: the draft's "average conservatism 0.77 percentage points" is correct
   (0.00769 ≈ 0.769%), but the baseline table should be labelled with the exact
   setting (n = 100, γ = 0.05, 200 repetitions), and all sensitivity settings
   (sample size, γ, severity, rare stress, plus the fixed-η₂ comparators)
   should be reported, not only three of them.
