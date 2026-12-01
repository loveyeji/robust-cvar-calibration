"""Robust SGLD for (robust) Mean-CVaR portfolio optimisation.

Reference: Neufeld, Ng & Zhang, "Robust SGLD Algorithm for Solving Non-Convex
Distributionally Robust Optimisation Problems" (arXiv:2403.05932).

Generalised implementation: works with any number of assets m >= 1 and any
price/return data source.
"""

from .core import (
    f_epsilon,
    grad_f_epsilon,
    softmax,
    U_epsilon,
    grad_U_epsilon,
    iota,
    grad_iota,
    F_delta,
    grad_V_delta,
    sgld,
    robust_sgld,
    make_discrete_space,
    plot_f_epsilon,
    DEFAULT_PARAMS,
)
from .backtest import RollingWindowBacktester
from .data import load_yfinance, load_csv
from .visualize import (
    plot_portfolio_values,
    plot_weight_evolution,
    summary_statistics,
)

__all__ = [
    "f_epsilon", "grad_f_epsilon", "softmax",
    "U_epsilon", "grad_U_epsilon",
    "iota", "grad_iota",
    "F_delta", "grad_V_delta",
    "sgld", "robust_sgld",
    "make_discrete_space", "DEFAULT_PARAMS",
    "RollingWindowBacktester",
    "load_yfinance", "load_csv",
    "plot_portfolio_values", "plot_weight_evolution", "plot_f_epsilon",
    "summary_statistics",
]
