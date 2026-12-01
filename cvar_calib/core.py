"""Core objectives for (robust) CVaR portfolio optimisation.

Conventions follow the MPhil plan and the source paper
(Neufeld, Ng & Zhang, arXiv:2403.09532):

  Loss          L(w, R) = -w . R                    (losses, upper tail)
  CVaR loss     h_a(w, tau; r)  = tau + (-w.r - tau)_+ / (1 - alpha)
  Smoothed loss U_eps(w, tau; r) = tau + f_eps(-w.r - tau) / (1 - alpha)
  Weights       w = softmax(v), v in R^d            (long-only, fully invested)
  Transport     c(x, y) = |x - y|^p                 (paper's cost, p = 2)
  Dual map      a = iota(s) = log(cosh s) >= 0

Robust score (dual form, plan eq. A.2):
  Phi_eta2(U; Pn) = inf_{a>=0} { (1/n) sum_i sup_{y in Xi} [U(w,tau;y) - a c(R_i, y)]
                                 + eta2 a^2 / 2 }

The optimisation variables are theta = (v, tau, s) in R^{d+2}; the regularised
objective is J_eta2 = Phi_eta2 + eta1/2 (|v|^2 + tau^2)  (plan eq. in Sec. 5.2).

All objectives provide analytic gradients; the robust score at a fixed
(v, tau) can be evaluated exactly (1-D minimisation over a >= 0), which is
required for a *valid upper* risk certificate (plan Sec. 4.6).
"""

import numpy as np
from scipy.optimize import minimize_scalar

# ---------------------------------------------------------------------------
# Smoothed hinge (paper eq. 21 / plan eq. 4)
# ---------------------------------------------------------------------------

def f_eps(z, eps=0.01):
    """Piecewise-quadratic smooth approximation of (z)_+."""
    z = np.asarray(z, dtype=float)
    return np.select(
        [z > eps, z >= -eps],
        [z, (z + eps) ** 2 / (4 * eps)],
        default=0.0,
    )


def grad_f_eps(z, eps=0.01):
    """f_eps'(z): continuous, Lipschitz with constant 1/(2 eps)."""
    z = np.asarray(z, dtype=float)
    return np.select(
        [z > eps, z >= -eps],
        [1.0, (z + eps) / (2 * eps)],
        default=0.0,
    )


def softmax(v):
    e = np.exp(v - np.max(v))
    return e / e.sum()


def iota(s):
    """a = log(cosh s) >= 0, numerically stable (no cosh overflow)."""
    s = np.asarray(s, dtype=float)
    a = np.abs(s) + np.log1p(np.exp(-2.0 * np.abs(s))) - np.log(2.0)
    return a if np.ndim(s) else float(a)


def grad_iota(s):
    return np.tanh(s)


# ---------------------------------------------------------------------------
# Empirical CVaR objective (plan eq. 2) with analytic gradient
# ---------------------------------------------------------------------------

def empirical_cvar_value(w, tau, returns, alpha=0.9):
    """F_hat(w, tau) = tau + mean((-w.R_i - tau)_+) / (1 - alpha)."""
    losses = -returns @ w
    return tau + np.mean(np.maximum(losses - tau, 0.0)) / (1 - alpha)


def empirical_cvar_obj(x, returns, alpha=0.9, eps=0.01, use_smooth=True):
    """Objective on x = (v, tau). Returns (value, gradient)."""
    d = x.shape[0] - 1
    v, tau = x[:d], x[d]
    w = softmax(v)
    z = -(returns @ w) - tau            # hinge argument
    if use_smooth:
        fp = grad_f_eps(z, eps)
        val = tau + np.mean(f_eps(z, eps)) / (1 - alpha)
    else:
        fp = (z > 0).astype(float)
        val = tau + np.mean(np.maximum(z, 0.0)) / (1 - alpha)
    g_tau = 1.0 - np.mean(fp) / (1 - alpha)
    g_w = -(fp @ returns) / (returns.shape[0] * (1 - alpha))
    g_v = w * (g_w - np.dot(w, g_w))    # softmax Jacobian transpose
    grad = np.concatenate([g_v, [g_tau]])
    return val, grad


# ---------------------------------------------------------------------------
# Robust CVaR objective (dual form) with analytic gradient
# ---------------------------------------------------------------------------

def _dual_parts(w, tau, a, returns, grid, alpha, eps, p):
    """Shared computation: per-sample sup values, argmax grid indices,
    and the pieces needed for gradients.

    Returns (F (n,), z* (n,), fp* (n,), cost* (n,)).
    """
    u = tau + f_eps(-(grid @ w) - tau, eps) / (1 - alpha)        # (K,)
    diff = returns[:, None, :] - grid[None, :, :]                # (n, K, d)
    cost = np.sum(np.abs(diff) ** p, axis=-1)                    # (n, K)
    vals = u[None, :] - a * cost                                 # (n, K)
    kstar = np.argmax(vals, axis=1)
    idx = np.arange(returns.shape[0])
    F = vals[idx, kstar]
    zstar = -(grid[kstar] @ w) - tau
    fpstar = grad_f_eps(zstar, eps)
    return F, zstar, fpstar, cost[idx, kstar], grid[kstar], kstar


def robust_score_and_grad(x, returns, grid, eta2, eta1=0.1, alpha=0.9,
                          eps=0.01, p=2):
    """Regularised robust objective J_eta2(v, tau, s) and its gradient.

    x = (v (d,), tau, s).  Returns (value, gradient).
    """
    d = x.shape[0] - 2
    v, tau, s = x[:d], x[d], x[d + 1]
    w = softmax(v)
    a = iota(s)

    F, zstar, fpstar, cstar, ystar, _ = _dual_parts(
        w, tau, a, returns, grid, alpha, eps, p)

    phi = np.mean(F) + eta2 * a ** 2 / 2
    val = phi + eta1 * (np.dot(v, v) + tau ** 2) / 2

    # gradients of the robust score
    g_w = -(fpstar / (1 - alpha)) @ ystar / returns.shape[0]
    g_tau = 1.0 - np.mean(fpstar) / (1 - alpha)
    g_a = -np.mean(cstar) + eta2 * a
    g_s = g_a * grad_iota(s)
    g_v = w * (g_w - np.dot(w, g_w)) + eta1 * v
    g_tau += eta1 * tau
    grad = np.concatenate([g_v, [g_tau], [g_s]])
    return val, grad


def robust_score_exact(w, tau, returns, grid, eta2, alpha=0.9, eps=0.01, p=2):
    """Exact robust score Phi_eta2(U_eps(w, tau, .); Pn) by 1-D minimisation
    over the dual variable a >= 0 (the inner sup over the finite grid is
    exact, so this is the exact dual value -- valid for certificates)."""
    u = tau + f_eps(-(grid @ w) - tau, eps) / (1 - alpha)        # (K,)
    diff = returns[:, None, :] - grid[None, :, :]
    cost = np.sum(np.abs(diff) ** p, axis=-1)                    # (n, K)

    def phi_of_a(a):
        return np.mean(np.max(u[None, :] - a * cost, axis=1)) + eta2 * a ** 2 / 2

    C0 = cost.max()
    if C0 == 0.0:                       # single-point support: sup collapses
        return phi_of_a(0.0)
    amax = 2.0 * C0 / eta2              # optimal a cannot exceed C0/eta2
    res = minimize_scalar(phi_of_a, bounds=(0.0, amax), method="bounded",
                          options={"xatol": 1e-12})
    a_star = res.x if res.fun <= phi_of_a(0.0) else 0.0
    return phi_of_a(a_star)


# ---------------------------------------------------------------------------
# Deterministic reference solvers (trusted baselines for Task 1)
# ---------------------------------------------------------------------------

def solve_empirical_cvar(returns, alpha=0.9, eps=0.01, x0=None):
    """Min-imise the (smoothed) empirical CVaR objective with L-BFGS-B."""
    d = returns.shape[1]
    if x0 is None:
        x0 = np.zeros(d + 1)
    res = _minimize_lbfgs(empirical_cvar_obj, x0, (returns, alpha, eps),
                          bounds=[(-15.0, 15.0)] * d + [(-2.0, 2.0)])
    return res


def solve_robust_cvar(returns, grid, eta2, eta1=0.1, alpha=0.9, eps=0.01,
                      p=2, n_restarts=3, rng=None):
    """Min-imise J_eta2(v, tau, s) with L-BFGS-B (multi-start over s0; s = 0
    is a stationary point of iota, so never start there)."""
    d = returns.shape[1]
    rng = np.random.default_rng(0) if rng is None else rng
    best = None
    inits = [np.concatenate([np.zeros(d), [0.0], [1.0]]),
             np.concatenate([np.zeros(d), [0.0], [2.0]])]
    for _ in range(max(0, n_restarts - 2)):
        inits.append(np.concatenate([rng.normal(0, 0.1, d), [0.0],
                                     [rng.uniform(0.5, 2.0)]]))
    for x0 in inits:
        res = _minimize_lbfgs(
            robust_score_and_grad, x0,
            (returns, grid, eta2, eta1, alpha, eps, p),
            bounds=[(-15.0, 15.0)] * d + [(-2.0, 2.0), (-15.0, 15.0)])
        if best is None or res.fun < best.fun:
            best = res
    return best


def _minimize_lbfgs(fun, x0, args, bounds=None):
    """L-BFGS-B with optional mild box bounds. All optima are interior; bounds
    only keep line searches finite."""
    from scipy.optimize import minimize
    return minimize(fun, x0, args=args, method="L-BFGS-B", jac=True,
                    bounds=bounds,
                    options={"maxiter": 1000, "ftol": 1e-14, "gtol": 1e-12})
