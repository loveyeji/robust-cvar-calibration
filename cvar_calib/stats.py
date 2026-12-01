"""Statistical tools for Task 2: finite-support concentration bound,
population-risk certificates, exact population CVaR, and scenario generators.
"""

import numpy as np

# ---------------------------------------------------------------------------
# Finite-support concentration bound (plan eq. 5-6, proof in B.1-B.2)
# ---------------------------------------------------------------------------

def concentration_bound(n, K, C0, gamma=0.05):
    """r_n(gamma) = C0 * min{1, sqrt(((K+1) log 2 + log(1/gamma)) / (2n))}.

    With probability >= 1 - gamma,  d_c(P_hat_n, P) <= r_n(gamma), where
    c is the source paper's transportation cost and C0 = max_{x,y in Xi0} c(x,y).
    """
    t = np.sqrt(((K + 1) * np.log(2) + np.log(1.0 / gamma)) / (2 * n))
    return C0 * min(1.0, t)


def certificate(robust_score, eta2, r_n):
    """Plan eq. (7)/(8): B = Phi_eta2 + r_n(gamma)^2 / (2 eta2).

    Valid simultaneously for every candidate eta2 and every portfolio
    (single statistical event; plan B.5)."""
    return robust_score + r_n ** 2 / (2 * eta2)


# ---------------------------------------------------------------------------
# Exact population CVaR for a finite distribution (atom-aware)
# ---------------------------------------------------------------------------

def population_cvar(w, scenarios, probs, alpha=0.9):
    """Exact CVaR_alpha of loss L = -scenarios @ w under the finite
    distribution (scenarios, probs).  Handles atoms: the boundary scenario's
    probability mass is split at the 1-alpha quantile."""
    losses = -(scenarios @ w)
    order = np.argsort(-losses)                      # worst losses first
    L, p = losses[order], probs[order]
    tail = 1.0 - alpha
    cum = np.cumsum(p)
    j = int(np.searchsorted(cum, tail))              # first index with cum >= tail
    if j >= len(p):                                  # pathological: tail too big
        j = len(p) - 1
    full = np.sum(p[:j] * L[:j])
    remaining = tail - (cum[j - 1] if j > 0 else 0.0)
    return (full + remaining * L[j]) / tail


# ---------------------------------------------------------------------------
# Scenario generators for the simulation study (plan Sec. 6.2)
# ---------------------------------------------------------------------------

def baseline_scenarios(d=3, seed=0):
    """Baseline finite support: 5 scenarios with moderate probabilities.
    The last scenario is the adverse (stress) one."""
    S = np.array([
        [ 0.010,  0.006,  0.008],
        [ 0.020, -0.010,  0.004],
        [-0.008,  0.015,  0.002],
        [ 0.004,  0.010,  0.016],
    ], dtype=float)
    stress = np.full(d, -0.04) * np.linspace(0.8, 1.2, d)     # severe losses
    S = np.vstack([S, stress[None, :]])
    probs = np.array([0.25, 0.25, 0.20, 0.20, 0.10])
    return S, probs / probs.sum()


def rare_stress_scenarios(d=3, stress_prob=0.02, stress_loss=-0.10, seed=0):
    """Rare-stress mixture: small probability on a severe-loss scenario."""
    S, _ = baseline_scenarios(d, seed)
    S = S.copy()
    S[-1] = stress_loss * np.linspace(0.8, 1.2, d)
    probs = np.array([0.28, 0.28, 0.21, 0.21, stress_prob])
    return S, probs / probs.sum()


def scale_stress(S, severity):
    """Keep scenarios fixed, scale the adverse scenario by `severity`
    (tail-severity variation)."""
    S = S.copy()
    S[-1] = S[-1] * severity
    return S


def sample_from_distribution(scenarios, probs, n, rng):
    idx = rng.choice(len(probs), size=n, p=probs)
    return scenarios[idx]


def max_transport_cost(grid, p=2):
    """C0 = max_{x,y in Xi0} |x - y|^p."""
    diff = grid[:, None, :] - grid[None, :, :]
    return np.sum(np.abs(diff) ** p, axis=-1).max()
