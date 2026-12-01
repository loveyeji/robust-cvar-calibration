"""Core (robust) SGLD algorithms for the (robust) Mean-CVaR portfolio problem.

Parameter conventions (following the paper's Table 2):
    eps    : smoothing parameter for the ReLU approximation f_eps
    gamma  : confidence level for CVaR
    rho1   : weight on mean-return maximisation (U = -rho1 * ip + rho2 * CVaR-term)
    rho2   : weight on CVaR minimisation
    eta1   : regularisation in the robust problem (theta-penalty)
    eta2   : penalty on distributional distance (larger => less penalty)
    delta  : Nesterov smoothing tolerance
    p      : power in the transport cost c(x, x') = |x - x'|^p
    step   : step size lambda
    beta   : inverse temperature ("mixing parameter")

Dimension conventions:
    m assets  =>  theta in R^{m+1} (w in R^m, v in R)      [SGLD]
                  theta_bar in R^{m+2} (w in R^m, v, alpha) [Robust SGLD]
"""

import numpy as np

# Default parameter values used in the paper's numerical simulations.
DEFAULT_PARAMS = dict(
    eps=0.01,      # smoothing parameter
    gamma=0.9,     # CVaR confidence level
    rho1=1.0,      # mean-return weight
    rho2=1.0,      # CVaR weight
    delta=0.1,     # Nesterov smoothing tolerance
    p=2,           # transport cost power
    eta1=0.1,      # robust regularisation
    eta2=1.0,      # ambiguity penalty (varied in experiments)
    n_iter=1000,   # number of algorithm iterations
    step=0.01,     # step size
    beta=10,       # inverse temperature
)


# ---------------------------------------------------------------------------
# Smoothed ReLU approximation of the CVaR integrand
# ---------------------------------------------------------------------------

def f_epsilon(y, eps):
    """Smooth approximation of max(y, 0) (paper: f_eps)."""
    return np.select(
        [y > eps, np.logical_and(y >= -eps, y <= eps)],
        [y, ((y + eps) ** 2) / (4 * eps)],
    )


def grad_f_epsilon(y, eps):
    """Gradient of f_eps."""
    return np.select(
        [y > eps, np.logical_and(y >= -eps, y <= eps)],
        [1, (y + eps) / (2 * eps)],
    )


def plot_f_epsilon(eps=1.0, lo=-5, hi=5, n=100, ax=None):
    """Visualise f_eps and its gradient (sanity check of the smoothing)."""
    import matplotlib.pyplot as plt

    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 5))
    y = np.linspace(lo, hi, n)
    ax.plot(y, f_epsilon(y, eps), label=r"$f_\epsilon(y)$")
    ax.plot(y, grad_f_epsilon(y, eps), label=r"$f_\epsilon'(y)$")
    ax.plot([-eps, eps], [0, 1], "o", color="red")
    ax.set_title(rf"Smoothed ReLU $f_\epsilon$ and $f_\epsilon'$ ($\epsilon={eps}$)")
    ax.legend()
    return ax


# ---------------------------------------------------------------------------
# Utility U_eps(theta, x): negative of the mean-CVaR objective
# ---------------------------------------------------------------------------

def softmax(w):
    e = np.exp(w)
    return e / np.sum(e)


def U_epsilon(theta, x, eps=0.01, gamma=0.9, **kwargs):
    """U_eps(theta, x) = -rho1 * <x, w> + rho2 * (v + f_eps(-<x, w> - v)/(1 - gamma)).

    Vectorised over x: rows of x correspond to different return scenarios.
    """
    rho1, rho2 = kwargs.get("rho1", 1.0), kwargs.get("rho2", 1.0)
    w, v = theta[:-1], theta[-1]
    ip = np.dot(x, softmax(w))
    return -rho1 * ip + rho2 * (v + f_epsilon(-ip - v, eps) / (1 - gamma))


def grad_U_epsilon(theta, x, eps=0.01, gamma=0.9, **kwargs):
    """Gradient of U_eps w.r.t. theta. Vectorised over rows of x."""
    rho1, rho2 = kwargs.get("rho1", 1.0), kwargs.get("rho2", 1.0)
    w, v = theta[:-1], theta[-1]
    f_prime = grad_f_epsilon(-np.dot(x, softmax(w)) - v, eps)
    grad = np.zeros((x.shape[0], theta.shape[0]))
    grad[:, :-1] = (
        -softmax(w)
        * (x - (np.dot(x, np.exp(w)) / np.sum(np.exp(w)))[:, None])
        * (rho1 + rho2 * f_prime / (1 - gamma))[:, None]
    )
    grad[:, -1] = rho2 * (1 - f_prime / (1 - gamma))
    return grad


# ---------------------------------------------------------------------------
# Nesterov-style smoothing of the robust objective V(theta_bar)
# ---------------------------------------------------------------------------

def iota(alpha):
    return np.log(np.cosh(alpha))


def grad_iota(alpha):
    return np.tanh(alpha)


def make_discrete_space(m, ell=2, j=4, xi_range=(-0.5, 0.5)):
    """Dyadic discretisation of the compact support Xi = [xi_range]^m.

    Grid spacing is 2^{-j}; the raw dyadic set spans [-2^{ell-1}, 2^{ell-1}).
    Returns an array of shape (N, m) containing all grid points.
    """
    dyadic_set = np.arange(-2 ** (ell - 1), 2 ** (ell - 1), 1 / 2 ** j)
    dyadic_set = dyadic_set[
        np.logical_and(dyadic_set >= xi_range[0], dyadic_set <= xi_range[1])
    ]
    return set_prod(*[dyadic_set] * m)


def set_prod(*arr_lst):
    """Cartesian product of 1-D arrays as rows of a 2-D array."""
    n_arrs = len(arr_lst)
    datatype = np.result_type(*arr_lst)
    arr = np.empty([len(a) for a in arr_lst] + [n_arrs], dtype=datatype)
    for i, a in enumerate(np.ix_(*arr_lst)):
        arr[..., i] = a
    return arr.reshape(-1, n_arrs)


def F_delta(theta_bar, x, delta, p, U, iota, discrete_space, **kwargs):
    """Unnormalised Gibbs weight exp((U(theta, z) - iota(alpha)|x - z|^p)/delta)
    evaluated at all points z of the discretised support."""
    theta, alpha = theta_bar[:-1], theta_bar[-1]
    return np.exp(
        (U(theta, discrete_space, **kwargs)
         - iota(alpha) * np.linalg.norm(x - discrete_space, axis=1) ** p)
        / delta
    )


def grad_V_delta(theta_bar, x, delta, p, eta1, eta2, U, iota, grad_U, grad_iota,
                 discrete_space, **kwargs):
    """Gradient of the smoothed robust objective V_delta(theta_bar, x)."""
    theta, alpha = theta_bar[:-1], theta_bar[-1]
    F = F_delta(theta_bar, x, delta, p, U, iota, discrete_space, **kwargs)
    dist_p = np.linalg.norm(x - discrete_space, axis=1) ** p
    grad_V = np.zeros(theta_bar.shape[0])

    grad_V[:-1] = eta1 * theta + np.dot(F, grad_U(theta, discrete_space, **kwargs)) / np.sum(F)
    grad_V[-1] = (
        eta2 * iota(alpha) * grad_iota(alpha)
        - grad_iota(alpha) * np.dot(F, dist_p) / np.sum(F)
    )
    return grad_V


# ---------------------------------------------------------------------------
# The two SGLD algorithms (paper: Algorithm 1 / [140] and Algorithm 2 / (13)-(14))
# ---------------------------------------------------------------------------

def _make_rng(seed=None):
    """RNG factory. np.random.RandomState(seed) reproduces the legacy
    np.random.seed(seed) stream used in the original paper code."""
    if seed is None:
        return np.random.mtrand._rand
    if isinstance(seed, (np.random.RandomState, np.random.Generator)):
        return seed
    return np.random.RandomState(seed)


def sgld(n_iter, step, beta, theta_0, x_hist, grad_U, seed=5, rng=None, **kwargs):
    """Classical SGLD for the (non-robust) mean-CVaR problem.

    theta_0 has dimension m + 1 (m portfolio weights + CVaR auxiliary variable v).
    Returns the final iterate theta.
    """
    rng = _make_rng(rng) if rng is not None else _make_rng(seed)
    theta = np.asarray(theta_0, dtype=float).copy()

    Z = rng.normal(size=(n_iter, theta_0.shape[0]))
    X_idx = rng.choice(x_hist.shape[0], size=n_iter)

    for n in range(n_iter):
        theta = (
            theta
            + np.sqrt(2 * step / beta) * Z[n]
            - step * grad_U(theta, x_hist[X_idx[n]][None, :], **kwargs).ravel()
        )
    return theta


def robust_sgld(n_iter, step, beta, theta_bar_0, x_hist, delta, p, eta1, eta2,
                U, iota, grad_U, grad_iota, discrete_space, seed=5, rng=None, **kwargs):
    """Robust SGLD (paper Algorithm 2) for the DRO mean-CVaR problem.

    theta_bar_0 has dimension m + 2 (m weights + v + smoothing variable alpha).
    Returns the final iterate theta_bar.
    """
    rng = _make_rng(rng) if rng is not None else _make_rng(seed)
    theta_bar = np.asarray(theta_bar_0, dtype=float).copy()

    Z = rng.normal(size=(n_iter, theta_bar_0.shape[0]))
    X_idx = rng.choice(x_hist.shape[0], size=n_iter)

    for n in range(n_iter):
        theta_bar = (
            theta_bar
            + np.sqrt(2 * step / beta) * Z[n]
            - step * grad_V_delta(theta_bar, x_hist[X_idx[n]], delta, p, eta1, eta2,
                                  U, iota, grad_U, grad_iota, discrete_space, **kwargs)
        )
    return theta_bar
