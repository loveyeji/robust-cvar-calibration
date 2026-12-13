# 4. Finite-Sample Penalty Calibration and Population CVaR Certificate

Building on the validated robust CVaR framework in Chapter 3, this chapter presents
Research Task 2. It addresses the core research question: **how to select the penalty
parameter $\eta_2$ from a finite training sample so that the resulting portfolio carries
a statistically justified upper bound on its population CVaR under the true
data-generating distribution.**

The task proceeds in four steps: (1) quantify finite-sample uncertainty with a
concentration bound on the transport distance; (2) derive a general population-risk
certificate from the robust score; (3) specialise it to the smoothed CVaR loss; and
(4) construct a data-driven finite-grid calibration rule for $\eta_2$. All results are
validated by controlled Monte Carlo simulations on finite-support synthetic data, where
the true population distribution is known to the experimenter but **not** used by the
calibration algorithm.

Throughout this chapter we use exactly the setup validated in Task 1: a long-only
three-asset portfolio, $w=\operatorname{softmax}(v)$, loss $L(w,R)=-w^\top R$,
$\alpha=0.9$, $\varepsilon=0.01$, transport cost $c(x,y)=\lVert x-y\rVert_2^2$ ($p=2$),
and fixed decision-regularisation $\eta_1=0.01$.

---

## 4.1 Step 1: Quantify Finite-Sample Uncertainty

### 4.1.1 Statistical setting

Training returns $R_1,\dots,R_n$ are i.i.d. draws from a population distribution $P$
supported on a finite scenario set
\[
\Xi_0=\{x_1,\dots,x_K\},\qquad K<\infty .
\]
The empirical distribution $\widehat P_n$ puts mass $1/n$ on each observed sample. Since
$\widehat P_n$ only approximates $P$, a portfolio optimised on $\widehat P_n$ may
underestimate the true tail risk. We first bound the transport distance
$d_c(\widehat P_n,P)$, where for probability measures $\mu,\nu$ on $\Xi_0$
\[
d_c(\mu,\nu)=\inf_{\pi\in\Pi(\mu,\nu)}\int_{\Xi_0\times\Xi_0} c(x,y)\,\pi(dx,dy).
\]

### 4.1.2 Concentration of the total variation distance

For any **fixed** event $A\subseteq\Xi_0$, $\widehat P_n(A)$ is the sample average of
independent Bernoulli indicators with mean $P(A)$. Hoeffding's inequality gives
\[
\mathbb P\big(|\widehat P_n(A)-P(A)|>t\big)\le 2e^{-2nt^2}.
\]
There are $2^K$ subsets of $\Xi_0$. Applying the union bound, and using
$\operatorname{TV}(\widehat P_n,P)=\sup_{A\subseteq\Xi_0}|\widehat P_n(A)-P(A)|$,
\[
\mathbb P\big(\operatorname{TV}(\widehat P_n,P)>t\big)\le 2^{K+1}e^{-2nt^2}.
\]
Setting the right-hand side equal to $\gamma$ and solving for $t$ gives
\[
t_n(\gamma)=\min\Big\{1,\ \sqrt{\frac{(K+1)\log 2+\log(1/\gamma)}{2n}}\Big\},
\qquad
\mathbb P\big(\operatorname{TV}(\widehat P_n,P)\le t_n(\gamma)\big)\ge 1-\gamma .
\]

### 4.1.3 From total variation to transport distance

Let $C_0=\max_{x,y\in\Xi_0}c(x,y)$ be the maximum pairwise transport cost. Construct a
coupling that leaves matched probability mass in place and moves only the mismatched
mass: if $\delta_k=P(\{x_k\})-\widehat P_n(\{x_k\})$, move the positive excesses to the
deficits. The total mass moved is
$\sum_k\delta_k^+=\tfrac12\sum_k|\delta_k|=\operatorname{TV}(\widehat P_n,P)$, and each
unit of mass costs at most $C_0$. Hence
\[
d_c(\widehat P_n,P)\le C_0\operatorname{TV}(\widehat P_n,P).
\]
Combining the two inequalities yields the finite-sample transport bound
\begin{equation}
r_n(\gamma)=C_0\min\Big\{1,\sqrt{\frac{(K+1)\log 2+\log(1/\gamma)}{2n}}\Big\},
\tag{5}
\end{equation}
with guarantee
\begin{equation}
\mathbb P\big(d_c(\widehat P_n,P)\le r_n(\gamma)\big)\ge 1-\gamma .
\tag{6}
\end{equation}
The bound decreases in $n$, increases in $K$ and in the confidence level $1-\gamma$,
and scales with the scenario diameter through $C_0$.

### 4.1.4 Properties and limitations

The union bound over $2^K$ subsets is deliberately simple and can be conservative for
large $K$; the bound is **valid but not sharp**. Since $C_0$ is the worst-case pairwise
cost, rare extreme scenarios inflate the bound even when they are seldom observed.
These limitations are acknowledged explicitly: they affect the *tightness* of the
certificate, never its *validity*. The simulation study keeps $K=5$ (the baseline
finite-support population of Task 1) so that this simple bound remains informative.

---

## 4.2 Step 2: Derive a General Population-Risk Certificate

### 4.2.1 From robust score to population guarantee

For any fixed loss function $h$ that is continuous on the compact support, the robust
score is defined in primal form as
\[
\Phi_{\eta_2}(h;\widehat P_n)
=\sup_{\mu\in\mathcal P(\Xi)}\Big\{\mathbb E_\mu[h]
-\frac{d_c(\widehat P_n,\mu)^2}{2\eta_2}\Big\}.
\]
The true distribution $P$ is an element of $\mathcal P(\Xi)$, so evaluating the
supremum at $\mu=P$ gives the deterministic inequality
\[
\Phi_{\eta_2}(h;\widehat P_n)
\ge \mathbb E_P[h]-\frac{d_c(\widehat P_n,P)^2}{2\eta_2}.
\]
On the event in (6), $d_c(\widehat P_n,P)\le r_n(\gamma)$; substituting and rearranging
gives the general population-risk certificate
\begin{equation}
\mathbb E_P[h(X)]\le \Phi_{\eta_2}(h;\widehat P_n)+\frac{r_n(\gamma)^2}{2\eta_2},
\tag{7}
\end{equation}
valid with probability at least $1-\gamma$. (No additional condition on $h$ beyond
finiteness of the supremum is needed: the argument uses only that $P$ is feasible.)

### 4.2.2 The core trade-off — with a caveat

The right-hand side of (7) has two components with opposite dependence on $\eta_2$:

1. $\Phi_{\eta_2}(h;\widehat P_n)$ is **non-decreasing** in $\eta_2$ for fixed $h$: a
   larger $\eta_2$ weakens the distance penalty, enlarging the effective ambiguity set
   and raising the worst-case score. It is bounded above by $\sup_{y\in\Xi}h(y)$.
2. $r_n(\gamma)^2/(2\eta_2)$ is **strictly decreasing** in $\eta_2$.

For many fixed losses their sum $B(\eta_2)=\Phi_{\eta_2}+r_n^2/(2\eta_2)$ indeed displays
a U-shaped profile and has an interior minimum (this is visualised for the smoothed CVaR
loss at a fixed $(w,\tau)$ in `task2_results/fig_tradeoff.png`, left panel). **However,
a global U-shape and an interior minimiser are not guaranteed in general**: if $\Phi$ is
flat over a range, $B$ can be monotone there; and when the portfolio is re-optimised for
each candidate, the loss $h$ itself changes, so $\Phi$ need not even be monotone across
candidates. Therefore we do **not** rely on solving a continuous one-dimensional
optimisation problem; the calibration rule below minimises $B$ over a prespecified
finite grid, which is valid regardless of the shape of $B$. This is an important
correction to the draft reference text, which asserted that the U-shape "admits a
minimum" as a general property.

---

## 4.3 Step 3: Specialise the Certificate to CVaR

### 4.3.1 From general loss to CVaR

Task 1 established the uniform approximation $f_\varepsilon(z)\ge (z)_+$ for all $z$.
Consequently, for every portfolio $w$, threshold $\tau$ and scenario $r$,
\[
U_\varepsilon(w,\tau;r)=\tau+\frac{f_\varepsilon(-w^\top r-\tau)}{1-\alpha}
\;\ge\; \tau+\frac{(-w^\top r-\tau)_+}{1-\alpha}.
\]
Taking expectations and then the infimum over $\tau$ on the right-hand side yields, by
the Rockafellar–Uryasev representation,
\[
\operatorname{CVaR}_{\alpha,P}\!\big(L(w,R)\big)
\le \mathbb E_P\big[U_\varepsilon(w,\tau;R)\big]
\qquad\text{for every }\tau\in\mathbb R .
\]
Applying certificate (7) to the fixed loss $h=U_\varepsilon(w,\tau;\cdot)$ gives the main
statistical result of this project:
\begin{equation}
\boxed{\;
\operatorname{CVaR}_{\alpha,P}\!\big(L(w,R)\big)
\le \Phi_{\eta_2}\!\big(U_\varepsilon(w,\tau;\cdot);\widehat P_n\big)
+\frac{r_n(\gamma)^2}{2\eta_2}
\;}
\tag{8}
\end{equation}
with probability at least $1-\gamma$.

### 4.3.2 Simultaneous validity

The concentration event $\{d_c(\widehat P_n,P)\le r_n(\gamma)\}$ depends only on
$(P,\widehat P_n,n,\gamma,\Xi_0,c)$ — **not** on $w$, $\tau$ or $\eta_2$. Therefore (8)
holds simultaneously for all portfolios, all thresholds, and all candidate penalty
values considered in the calibration. No union bound over the decision space or over the
candidate grid is required. This property is what makes the "select $\eta_2$ by
minimising a certificate" procedure statistically sound.

---

## 4.4 Step 4: Certificate-Driven Finite-Grid $\eta_2$ Selection

### 4.4.1 Calibration algorithm

1. **Prespecify the candidate grid** before observing the data; we use logarithmically
   spaced values
   \[
   \mathcal H=\{0.005,\,0.01,\,0.02,\,0.05,\,0.1,\,0.2,\,0.5,\,1.0,\,2.0\},
   \]
   spanning strong to weak penalties.
2. **For each $\eta_2^{(j)}\in\mathcal H$**:
   - solve the regularised robust CVaR problem with the deterministic L-BFGS-B solver
     (multiple restarts) to obtain $(\widehat w_j,\widehat\tau_j)$;
   - evaluate the **exact** robust score
     $\Phi_{\eta_2^{(j)}}(U_\varepsilon(\widehat w_j,\widehat\tau_j;\cdot);\widehat P_n)$;
   - form the certificate
     $B_j=\Phi_j+r_n(\gamma)^2/(2\eta_2^{(j)})$.
3. **Select the tightest certificate**:
   \begin{equation}
   \hat j\in\arg\min_{1\le j\le M}B_j,\qquad \widehat\eta_2=\eta_2^{(\hat j)}.
   \tag{9}
   \end{equation}
   Output: $\widehat\eta_2$, the corresponding portfolio $(\widehat w_{\hat j},
   \widehat\tau_{\hat j})$, and its certificate $B_{\hat j}$.

### 4.4.2 Numerical integrity requirement — corrected statement

A numerical evaluation that *underestimates* the robust supremum does not yield a valid
upper certificate. Two points are essential and were handled explicitly in the
implementation:

- **The certificate must use $\Phi$, not the solver value $J$.** L-BFGS-B minimises the
  *regularised* objective
  $J=\Phi+\tfrac{\eta_1}{2}(\lVert v\rVert^2+\tau^2)$ over $(v,\tau,s)$. At convergence,
  $J=\Phi+\tfrac{\eta_1}{2}(\lVert v\rVert^2+\tau^2)$, so using `res.fun` as the robust
  score reports the wrong certificate. In the baseline sample, for instance,
  $J-\Phi\approx 7.2\times10^{-4}$ for every candidate. The implementation therefore
  recomputes $\Phi$ at the selected $(\widehat w,\widehat\tau)$ using
  `robust_score_exact`: the inner supremum over $y$ is exact because $\Xi=\Xi_0$ is
  finite, and the outer infimum over the dual variable $a\ge0$ is solved to precision by
  a one-dimensional Brent minimisation. The training samples are drawn **from** $\Xi_0$,
  so $\widehat P_n\in\mathcal P(\Xi)$ and the dual representation holds with equality.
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
($K=5$, scenarios with probabilities $(0.25,0.25,0.20,0.20,0.10)$). The true
distribution is known to the experimenter but never used by the calibration algorithm.
Training sets are i.i.d. draws from $P$; each setting is repeated with independent
training samples. The exact population CVaR is computed with an atom-aware formula
(sorting losses and splitting the probability atom at the $\alpha$-quantile).

**Metrics**: coverage (fraction of runs with $B_{\hat j}\ge\operatorname{CVaR}_{\alpha,P}$),
average certificate, average conservatism $B_{\hat j}-\operatorname{CVaR}_{\alpha,P}$,
and modal $\widehat\eta_2$. **Comparators**: fixed $\eta_2\in\{0.01,0.1,1.0\}$.
Baseline uses $n=100$, $\gamma=0.05$, 200 repetitions; sensitivity settings use 100
repetitions each.

### 4.5.2 Baseline result and fixed-$\eta_2$ comparison

| Setting | Coverage | Target $1-\gamma$ | Avg. certificate | Avg. conservatism | Modal $\widehat\eta_2$ |
|---|---|---|---|---|---|
| Baseline ($n=100,\gamma=0.05$) | **100%** | 95% | 0.04629 | 0.00769 | 0.005 |

| Scheme | Coverage | Mean true CVaR | Avg. certificate | Avg. conservatism |
|---|---|---|---|---|
| **Calibrated (eq. 9)** | 100% | 0.03860 | **0.04629** | **0.00769** |
| Fixed $\eta_2=0.01$ | 100% | 0.03862 | 0.04658 | 0.00796 |
| Fixed $\eta_2=0.1$ | 100% | 0.03858 | 0.04741 | 0.00882 |
| Fixed $\eta_2=1.0$ | 100% | 0.03858 | 0.04757 | 0.00898 |

**Interpretation.** Empirical coverage (100%) exceeds the 95% target, confirming
validity. Average conservatism of 0.00769 means the certificate exceeds the true CVaR by
about 0.77 percentage points on average — tight for a finite-sample guarantee. The
calibrated rule yields the *smallest* certificate of all four schemes while the true
CVaR of the selected portfolios is unchanged (0.0386 in every scheme): it improves the
guarantee without sacrificing portfolio quality. The modal $\widehat\eta_2=0.005$
indicates a strong penalty at this sample size.

### 4.5.3 Sensitivity analysis

| Setting | Coverage | Target | Avg. certificate | Avg. conservatism | Modal $\widehat\eta_2$ |
|---|---|---|---|---|---|
| $n=50$ | 100% | 95% | 0.04651 | 0.00790 | 0.005 |
| $n=100$ | 100% | 95% | 0.04627 | 0.00766 | 0.005 |
| $n=200$ | 100% | 95% | 0.04618 | 0.00759 | 0.005 |
| $n=500$ | 100% | 95% | 0.04613 | 0.00754 | 0.005 |
| Tail severity $\times 1.0$ | 100% | 95% | 0.04634 | 0.00774 | 0.005 |
| Tail severity $\times 1.5$ | 100% | 95% | 0.06392 | 0.00705 | 0.005 |
| Tail severity $\times 2.5$ | 100% | 95% | 0.09872 | 0.00685 | **0.02** |
| Rare stress (2%, $-10\%$) | 100% | 95% | 0.09767 | **0.07872** | 0.01 |
| $\gamma=0.10$ | 100% | 90% | 0.04630 | 0.00770 | 0.005 |
| $\gamma=0.05$ | 100% | 95% | 0.04632 | 0.00772 | 0.005 |
| $\gamma=0.01$ | 100% | 99% | 0.04636 | 0.00776 | 0.005 |

**Sample size.** Coverage holds for all $n$; conservatism shrinks monotonically from
0.00790 to 0.00754 as $n$ grows — consistent with $r_n\propto n^{-1/2}$ — while the
modal penalty is stable at 0.005 in this range.

**Tail severity.** Scaling the adverse scenario by 2.5 raises the true CVaR from 0.0386
to 0.0919 and the certificate to 0.0987, yet conservatism *decreases* slightly. The
modal $\widehat\eta_2$ shifts from 0.005 to 0.02 (85/100 runs select 0.02): because
$C_0$ grows with scenario spread, the statistical correction $r_n^2/(2\eta_2)$ becomes
more important and the calibration automatically weakens the penalty.

**Rare-stress mixture.** A 2%-probability $-10\%$ scenario is rarely observed in
$n=100$ samples, inflating $C_0$ while providing little empirical information. Coverage
remains valid, but conservatism rises sharply to 0.0787. This is the inherent price of
a finite-sample guarantee under rare events, not a defect of the selection rule; the
modal penalty moves to 0.01/0.02 to compensate.

**Confidence level.** Raising confidence from 90% to 99% barely changes conservatism
(0.00770 $\to$ 0.00776), since $\log(1/\gamma)$ enters $r_n$ only under a square root.

**Selection frequencies.** `task2_results/selection_counts.csv` and
`viz_selection_heatmap.png` show the full distribution of $\widehat\eta_2$: baseline
155/200 at 0.005 and 45/200 at 0.01; severity $2.5$: 85/100 at 0.02; rare stress:
60/100 at 0.01 and 38/100 at 0.02. **Figures**: `fig_tradeoff.png` (U-shaped trade-off
at fixed loss vs. flat portfolio-level curve), `fig_overview.png`, `viz_dashboard.png`,
`viz_calibrated_vs_fixed.png`, `viz_sensitivity.png`.

---

## 4.6 Summary of Task 2 Findings

1. A finite-support concentration bound for the transport distance between the empirical
   and true distributions, with explicit dependence on $n$, $K$, $\gamma$ and $C_0$
   (eqs. 5–6).
2. A valid high-probability upper bound for population CVaR, obtained by combining the
   exact robust score with the statistical correction $r_n^2/(2\eta_2)$; the same
   concentration event makes the bound simultaneously valid for all decisions and all
   candidate penalties (eqs. 7–8).
3. A principled, data-driven calibration rule selecting $\eta_2$ by minimising the valid
   certificate on a prespecified finite grid, requiring neither hold-out data nor manual
   tuning (eq. 9). The exact-dual evaluation of $\Phi$ — not the solver value $J$ — is
   essential for numerical integrity.

Simulation evidence confirms coverage ≥ target across baseline, heavy-tail, rare-event
and varying-sample-size settings, and shows the calibrated rule adapting penalty strength
to data characteristics while producing tighter guarantees than fixed penalties. The
principal limitation is the deliberately simple finite-support, i.i.d.-sampling bound:
it can be conservative (especially with rare extreme scenarios or large $K$), which
affects tightness only, never validity.

---

## Appendix: Corrections to the Reference Draft

The following points in the reference text generated by another assistant were corrected
above; they should not be copied into the thesis unchanged:

1. **`cert = res.fun + r_n**2/(2*eta2)` is wrong.** `res.fun` is the *regularised*
   objective $J$, not $\Phi$; the difference measured on the baseline sample is
   $\approx 7.2\times10^{-4}$. The certificate must use the exact robust score at the
   selected portfolio (`robust_score_exact` in `cvar_calib/core.py`).
2. **"Their sum therefore exhibits a U-shaped pattern and admits a minimum"** is not a
   general theorem. The U-shape is observed for a fixed loss; with re-optimised
   portfolios $B(\eta_2)$ can be nearly flat or non-monotone. This is exactly why a
   *finite prespecified grid* minimisation is used instead of solving a continuous
   one-dimensional problem.
3. **"L-BFGS-B ensures the robust score is evaluated at a converged optimum"** overstates
   what the solver guarantees. L-BFGS-B supplies candidate portfolios; certificate
   validity comes from the independent exact evaluation of the dual supremum at those
   portfolios (finite $\Xi_0$ + Brent minimisation in $a$), with training samples lying
   on the grid.
4. **Monotonicity of $\Phi$ in $\eta_2$ holds for a fixed loss function** (Task 1, V4);
   it need not hold across the re-optimised portfolios of different candidates. The
   simultaneous-validity argument does not require cross-candidate monotonicity.
5. Minor: the draft's "average conservatism 0.77 percentage points" is correct
   ($0.00769\approx0.769\%$), but the baseline table should be labelled with the exact
   setting ($n=100$, $\gamma=0.05$, 200 repetitions), and all sensitivity settings
   (sample size, $\gamma$, severity, rare stress, plus the fixed-$\eta_2$ comparators)
   should be reported, not only three of them.
