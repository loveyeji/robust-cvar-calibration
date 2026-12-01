"""Finite-sample calibration of the penalty parameter in robust CVaR
optimisation (MPhil project, Tasks 1 & 2).

Source paper: Neufeld, Ng Cheng En & Zhang, "Robust SGLD Algorithm for
Solving Non-Convex Distributionally Robust Optimisation Problems"
(arXiv:2403.09532).
"""

from .core import (
    f_eps, grad_f_eps, softmax, iota, grad_iota,
    empirical_cvar_value, empirical_cvar_obj,
    robust_score_and_grad, robust_score_exact,
    solve_empirical_cvar, solve_robust_cvar,
)
from .stats import (
    concentration_bound, certificate, population_cvar,
    baseline_scenarios, rare_stress_scenarios, scale_stress,
    sample_from_distribution, max_transport_cost,
)
from .calibrate import (
    evaluate_candidate, calibrate_eta2, fixed_eta2_portfolio,
    empirical_cvar_portfolio,
)

__all__ = [
    "f_eps", "grad_f_eps", "softmax", "iota", "grad_iota",
    "empirical_cvar_value", "empirical_cvar_obj",
    "robust_score_and_grad", "robust_score_exact",
    "solve_empirical_cvar", "solve_robust_cvar",
    "concentration_bound", "certificate", "population_cvar",
    "baseline_scenarios", "rare_stress_scenarios", "scale_stress",
    "sample_from_distribution", "max_transport_cost",
    "evaluate_candidate", "calibrate_eta2", "fixed_eta2_portfolio",
    "empirical_cvar_portfolio",
]
