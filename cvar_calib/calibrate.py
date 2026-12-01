"""Finite-grid eta2 calibration (plan Sec. 4.6, eq. 9) and fixed-eta2 baselines.

Calibration procedure (uses the training sample only):
  1. prespecify the candidate grid H = {eta2^(1), ..., eta2^(M)};
  2. for each candidate, solve the robust CVaR problem (deterministic
     L-BFGS-B reference solver) and evaluate the EXACT robust score
     Phi_eta2 at the returned (w, tau) (valid upper evaluation);
  3. add the statistical correction r_n(gamma)^2 / (2 eta2) -> certificate B_j;
  4. select eta_hat2 = argmin_j B_j (plan eq. 9).

Validity: the statistical event {d_c(Pn_hat, P) <= r_n(gamma)} holds with
probability >= 1 - gamma and covers every candidate and every decision
simultaneously (plan B.5), so the selected certificate remains valid without
an extra union bound over the grid.
"""

import numpy as np

from .core import (solve_robust_cvar, solve_empirical_cvar, robust_score_exact,
                   softmax, empirical_cvar_value, _dual_parts)
from .stats import concentration_bound, certificate, max_transport_cost


def evaluate_candidate(returns, grid, eta2, eta1=0.1, alpha=0.9, eps=0.01,
                       p=2, n_restarts=3, rng=None):
    """Solve for one candidate eta2; return solution info + exact certificate."""
    res = solve_robust_cvar(returns, grid, eta2, eta1=eta1, alpha=alpha,
                            eps=eps, p=p, n_restarts=n_restarts, rng=rng)
    d = returns.shape[1]
    v, tau = res.x[:d], res.x[d]
    w = softmax(v)
    phi = robust_score_exact(w, tau, returns, grid, eta2,
                             alpha=alpha, eps=eps, p=p)
    return {
        "eta2": eta2,
        "w": w,
        "tau": tau,
        "v": v,
        "J": float(res.fun),          # regularised objective at solution
        "Phi": float(phi),            # exact robust score (upper-valid)
        "success": bool(res.success),
    }


def calibrate_eta2(candidate_etas, returns, grid, gamma=0.05, eta1=0.1,
                   alpha=0.9, eps=0.01, p=2, n_restarts=3, rng=None):
    """Full finite-grid calibration. Returns (eta_hat2, best, all_candidates).

    all_candidates is a list of dicts with keys
    eta2, Phi, correction, certificate, w, tau.
    """
    n = returns.shape[0]
    C0 = max_transport_cost(grid, p)
    r_n = concentration_bound(n, len(grid), C0, gamma)

    cands = []
    for eta2 in candidate_etas:
        info = evaluate_candidate(returns, grid, eta2, eta1=eta1,
                                  alpha=alpha, eps=eps, p=p,
                                  n_restarts=n_restarts, rng=rng)
        corr = r_n ** 2 / (2 * eta2)
        info["correction"] = float(corr)
        info["certificate"] = float(info["Phi"] + corr)
        cands.append(info)

    j_best = int(np.argmin([c["certificate"] for c in cands]))
    return cands[j_best]["eta2"], cands[j_best], cands


def fixed_eta2_portfolio(returns, grid, eta2, **kwargs):
    """Baseline: fixed eta2 (strong / medium / weak penalty comparator)."""
    return evaluate_candidate(returns, grid, eta2, **kwargs)


def empirical_cvar_portfolio(returns, alpha=0.9, eps=0.01):
    """Non-robust baseline: empirical min-CVaR portfolio."""
    res = solve_empirical_cvar(returns, alpha=alpha, eps=eps)
    d = returns.shape[1]
    w = softmax(res.x[:d])
    tau = res.x[d]
    return {"w": w, "tau": tau,
            "empirical_cvar": empirical_cvar_value(w, tau, returns, alpha)}
