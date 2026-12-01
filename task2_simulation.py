# -*- coding: utf-8 -*-
"""Task 2: finite-sample calibration of eta2 for robust CVaR (plan Sec. 4, 6).

Primary experiment (plan Sec. 6.1):
  for each independent training sample:
    1. draw n iid returns from a KNOWN finite distribution P;
    2. prespecified candidate grid H for eta2;
    3. solve robust CVaR for each candidate (deterministic L-BFGS-B reference);
    4. evaluate the EXACT robust score Phi at each solution and form the
       certificate B = Phi + r_n(gamma)^2 / (2 eta2);
    5. select eta_hat2 = argmin B (plan eq. 9);
    6. evaluate the exact population CVaR of the selected portfolio under P;
    7. repeat and report coverage / conservatism / calibration behaviour.

Settings (plan Sec. 6.2): baseline, rare-stress mixture, tail-severity
variation, sample-size variation, confidence-level variation, and the
comparison against small / medium / large fixed eta2 (plan Sec. 4.8).

Outputs: task2_results/*.csv, task2_results/*.png, console summary.
"""
import io
import os
import sys
import time

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cvar_calib import (
    calibrate_eta2, evaluate_candidate, fixed_eta2_portfolio,
    empirical_cvar_portfolio, population_cvar, concentration_bound,
    max_transport_cost, baseline_scenarios, rare_stress_scenarios,
    scale_stress, sample_from_distribution, softmax,
)

OUT = "task2_results"
os.makedirs(OUT, exist_ok=True)

ALPHA = 0.9
ETA1 = 0.01       # fixed throughout (plan Sec. 1.5); small relative to the CVaR scale
EPS = 0.01
P_COST = 2
H_GRID = [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0]   # prespecified (plan 4.6)
FIXED_ETAS = [0.01, 0.1, 1.0]                                  # small/medium/large comparators

ROWS = []          # collected records
SELECT_COUNTS = {}  # setting -> {eta2: count}


def run_setting(name, S, probs, n, gamma, n_reps, seed0=1000, n_restarts=2,
                record_weights=False):
    """Run the full calibration simulation for one setting."""
    K = len(S)
    C0 = max_transport_cost(S, P_COST)
    r_n = concentration_bound(n, K, C0, gamma)
    rng = np.random.default_rng(seed0)

    cover = 0
    selected, certs, true_cvars, conserv = [], [], [], []
    weights = []

    t0 = time.time()
    for rep in range(n_reps):
        train = sample_from_distribution(S, probs, n, rng)
        eta_hat, best, cands = calibrate_eta2(
            H_GRID, train, S, gamma=gamma, eta1=ETA1, alpha=ALPHA,
            eps=EPS, p=P_COST, n_restarts=n_restarts, rng=rng)

        w_hat = best["w"]
        tc = population_cvar(w_hat, S, probs, ALPHA)
        cert = best["certificate"]
        covered = cert >= tc - 1e-12
        cover += covered
        selected.append(eta_hat)
        certs.append(cert)
        true_cvars.append(tc)
        conserv.append(cert - tc)
        if record_weights:
            weights.append(w_hat)

    rec = {
        "setting": name, "n": n, "K": K, "gamma": gamma, "r_n": r_n,
        "coverage": cover / n_reps, "target": 1 - gamma,
        "mean_true_cvar": float(np.mean(true_cvars)),
        "std_true_cvar": float(np.std(true_cvars)),
        "mean_certificate": float(np.mean(certs)),
        "mean_conservatism": float(np.mean(conserv)),
        "median_conservatism": float(np.median(conserv)),
        "mean_selected_eta2": float(np.mean(selected)),
        "modal_selected_eta2": float(max(set(selected), key=selected.count)),
        "seconds": time.time() - t0,
    }
    if record_weights:
        W = np.array(weights)
        rec["weight_std_mean"] = float(W.std(axis=0).mean())   # portfolio stability
    ROWS.append(rec)
    SELECT_COUNTS[name] = {e: int(np.sum(np.asarray(selected) == e)) for e in H_GRID}

    print(f"[{name}] coverage={rec['coverage']:.1%} (target {1-gamma:.0%})  "
          f"mean CVaR={rec['mean_true_cvar']:.5f}  mean cert={rec['mean_certificate']:.5f}  "
          f"conservatism={rec['mean_conservatism']:.5f}  "
          f"modal eta2={rec['modal_selected_eta2']:g}  ({rec['seconds']:.0f}s)")
    return rec, (selected, certs, true_cvars)


def fixed_eta2_setting(name, S, probs, n, gamma, n_reps, seed0=1000):
    """Fixed-eta2 comparator (plan Sec. 4.8)."""
    K = len(S)
    C0 = max_transport_cost(S, P_COST)
    r_n = concentration_bound(n, K, C0, gamma)
    rng = np.random.default_rng(seed0)
    out = {}
    for eta2 in FIXED_ETAS:
        cover, certs, tcs = 0, [], []
        for rep in range(n_reps):
            train = sample_from_distribution(S, probs, n, rng)
            info = fixed_eta2_portfolio(train, S, eta2, eta1=ETA1, alpha=ALPHA,
                                        eps=EPS, p=P_COST, n_restarts=2, rng=rng)
            tc = population_cvar(info["w"], S, probs, ALPHA)
            cert = info["Phi"] + r_n ** 2 / (2 * eta2)
            cover += cert >= tc - 1e-12
            certs.append(cert); tcs.append(tc)
        out[eta2] = {"coverage": cover / n_reps, "mean_true_cvar": np.mean(tcs),
                     "mean_certificate": np.mean(certs),
                     "mean_conservatism": np.mean(certs) - np.mean(tcs)}
        print(f"[{name} | fixed eta2={eta2:g}] coverage={out[eta2]['coverage']:.1%}  "
              f"mean CVaR={out[eta2]['mean_true_cvar']:.5f}  "
              f"mean cert={out[eta2]['mean_certificate']:.5f}")
    return out


# ===========================================================================
print("=" * 78)
print("TASK 2: FINITE-SAMPLE CALIBRATION OF eta2 FOR ROBUST CVaR")
print("=" * 78)
S0, p0 = baseline_scenarios(3)

# --- trade-off figure data (one representative training sample) -------------
train_demo = sample_from_distribution(S0, p0, 100, np.random.default_rng(7))
C0 = max_transport_cost(S0, P_COST)
r_n_demo = concentration_bound(100, len(S0), C0, 0.05)

# (a) fixed loss function (plan B.4 setting): the trade-off is cleanly visible
from cvar_calib.core import robust_score_exact
emp_demo = empirical_cvar_portfolio(train_demo, ALPHA, EPS)
w0, tau0 = emp_demo["w"], emp_demo["tau"]
etas_wide = np.logspace(-4, 2, 25)
phi_fixed = [robust_score_exact(w0, tau0, train_demo, S0, e, ALPHA, EPS, P_COST)
             for e in etas_wide]
corr_fixed = [r_n_demo ** 2 / (2 * e) for e in etas_wide]
B_fixed = np.asarray(phi_fixed) + np.asarray(corr_fixed)

# (b) portfolio-level curve: B at each candidate's own re-optimised solution
phis, certs = [], []
for eta2 in H_GRID:
    info = evaluate_candidate(train_demo, S0, eta2, eta1=ETA1, alpha=ALPHA,
                              eps=EPS, p=P_COST, n_restarts=3)
    phis.append(info["Phi"])
    certs.append(info["Phi"] + r_n_demo ** 2 / (2 * eta2))
j = int(np.argmin(certs))

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
ax = axes[0]
ax.semilogx(etas_wide, phi_fixed, lw=2, label=r"robust score $\Phi_{\eta_2}(w_0,\tau_0)$ (fixed $w,\tau$)")
ax.semilogx(etas_wide, corr_fixed, "s--", label=r"correction $r_n^2/(2\eta_2)$")
ax.semilogx(etas_wide, B_fixed, "d-", lw=2, color="green", label=r"certificate $B(\eta_2)$")
ax.axhline(emp_demo["empirical_cvar"], ls=":", c="gray")
ax.annotate(r"$E_{\hat P_n}[U_\varepsilon]$ limit", xy=(1e-4, emp_demo["empirical_cvar"]),
            xytext=(1e-4, emp_demo["empirical_cvar"] - 0.012), fontsize=8)
ax.set_xlabel(r"$\eta_2$"); ax.set_ylabel("value")
ax.set_title(r"Trade-off at a fixed loss function (plan B.4): U-shaped $B(\eta_2)$")
ax.legend(fontsize=8)

ax = axes[1]
ax.semilogx(H_GRID, phis, "o-", label=r"$\Phi$ at own solution")
ax.semilogx(H_GRID, [r_n_demo**2/(2*e) for e in H_GRID], "s--",
            label=r"$r_n^2/(2\eta_2)$")
ax.semilogx(H_GRID, certs, "d-", lw=2, color="green", label=r"$B(\eta_2)$")
ax.axvline(H_GRID[j], color="gray", ls=":", label=rf"selected $\eta_2={H_GRID[j]:g}$")
ax.set_xlabel(r"$\eta_2$"); ax.set_ylabel("value")
ax.set_title("Portfolio-level certificate (re-optimised per candidate)\n"
             r"re-optimisation flattens $B$; correction small when $C_0$ small")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(f"{OUT}/fig_tradeoff.png", dpi=130, bbox_inches="tight")
plt.close(fig)
print(f"trade-off demo: selected eta2={H_GRID[j]:g}, B={certs[j]:.5f}")

# --- 1. primary baseline experiment ----------------------------------------
print("\n--- 1. baseline (n=100, gamma=0.05, 200 reps) ---")
base_rec, base_data = run_setting("baseline", S0, p0, 100, 0.05, 200,
                                  seed0=1000, record_weights=True)

# --- 2. sample-size variation ----------------------------------------------
print("\n--- 2. sample-size variation (gamma=0.05, 100 reps each) ---")
n_results = {}
for n_ in [50, 100, 200, 500]:
    n_results[n_] = run_setting(f"n={n_}", S0, p0, n_, 0.05, 100, seed0=2000)[0]

# --- 3. tail-severity variation --------------------------------------------
print("\n--- 3. tail-severity variation (n=100, gamma=0.05, 100 reps each) ---")
sev_results = {}
for sev in [1.0, 1.5, 2.5]:
    S_sev = scale_stress(S0, sev)
    p_sev = p0.copy()
    sev_results[sev] = run_setting(f"severity={sev}", S_sev, p_sev, 100, 0.05,
                                   100, seed0=3000)[0]

# --- 4. rare-stress mixture -------------------------------------------------
print("\n--- 4. rare-stress mixture (stress prob 0.02, n=100, gamma=0.05) ---")
S_rare, p_rare = rare_stress_scenarios(3, stress_prob=0.02, stress_loss=-0.10)
rare_rec, _ = run_setting("rare-stress", S_rare, p_rare, 100, 0.05, 100, seed0=4000)

# --- 5. confidence-level variation ------------------------------------------
print("\n--- 5. confidence-level variation (n=100, 100 reps each) ---")
g_results = {}
for g_ in [0.10, 0.05, 0.01]:
    g_results[g_] = run_setting(f"gamma={g_}", S0, p0, 100, g_, 100, seed0=5000)[0]

# --- 6. fixed-eta2 comparison ------------------------------------------------
print("\n--- 6. fixed-eta2 comparators (n=100, gamma=0.05, 200 reps) ---")
fixed_results = fixed_eta2_setting("baseline-fixed", S0, p0, 100, 0.05, 200,
                                   seed0=1000)

# ===========================================================================
# figures & tables
# ===========================================================================
df = pd.DataFrame(ROWS)
df.to_csv(f"{OUT}/summary_all_settings.csv", index=False)

# selection-frequency table across settings
sel_df = pd.DataFrame(SELECT_COUNTS).T
sel_df.columns = [f"eta2={e:g}" for e in H_GRID]
sel_df.to_csv(f"{OUT}/selection_counts.csv")
print("\nSelected-eta2 counts per setting:")
print(sel_df.to_string())

fig, axes = plt.subplots(2, 2, figsize=(14, 9))

# coverage across settings
ax = axes[0, 0]
labels = [r["setting"] for r in ROWS]
covs = [r["coverage"] for r in ROWS]
targs = [r["target"] for r in ROWS]
ax.bar(range(len(labels)), covs, color="steelblue")
for i, t in enumerate(targs):
    ax.plot([i - 0.4, i + 0.4], [t, t], color="red", lw=2)
ax.plot([], [], color="red", lw=2, label="target $1-\\gamma$")
ax.set_xticks(range(len(labels)))
ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
ax.set_ylim(0.8, 1.03); ax.set_ylabel("coverage")
ax.set_title("Certificate coverage by setting")
ax.legend()

# conservatism vs n
ax = axes[0, 1]
ns = sorted(n_results)
ax.plot(ns, [n_results[n_]["mean_conservatism"] for n_ in ns], "o-",
        label="mean conservatism")
ax.plot(ns, [n_results[n_]["mean_true_cvar"] for n_ in ns], "s--",
        label="mean true CVaR")
ax.set_xscale("log"); ax.set_xlabel("training sample size n")
ax.set_ylabel("value"); ax.set_title("Conservatism vs sample size")
ax.legend()

# selected eta2 vs n
ax = axes[1, 0]
ax.plot(ns, [n_results[n_]["modal_selected_eta2"] for n_ in ns], "o-")
ax.set_xscale("log"); ax.set_xlabel("training sample size n")
ax.set_ylabel(r"modal selected $\eta_2$")
ax.set_title(r"Calibrated $\eta_2$ vs sample size")

# selected eta2 vs tail severity
ax = axes[1, 1]
sevs = sorted(sev_results)
ax.plot(sevs, [sev_results[s]["modal_selected_eta2"] for s in sevs], "s--",
        color="darkorange")
ax.set_xlabel("tail severity (stress-scenario scale)")
ax.set_ylabel(r"modal selected $\eta_2$")
ax.set_title(r"Calibrated $\eta_2$ increases with tail severity")

fig.tight_layout()
fig.savefig(f"{OUT}/fig_overview.png", dpi=130, bbox_inches="tight")
plt.close(fig)

# comparison table: calibrated vs fixed eta2
rows_cmp = [{"scheme": "calibrated (eq. 9)", **{k: base_rec[k] for k in
             ["coverage", "mean_true_cvar", "mean_certificate", "mean_conservatism"]}}]
for eta2, v in fixed_results.items():
    rows_cmp.append({"scheme": f"fixed eta2={eta2:g}", **v})
cmp_df = pd.DataFrame(rows_cmp).round(5)
cmp_df.to_csv(f"{OUT}/calibrated_vs_fixed.csv", index=False)

print("\n" + "=" * 78)
print("CALIBRATED vs FIXED eta2 (baseline setting, n=100, gamma=0.05)")
print(cmp_df.to_string(index=False))
print("=" * 78)

# save raw per-rep data for the baseline setting
pd.DataFrame({
    "selected_eta2": base_data[0], "certificate": base_data[1],
    "true_cvar": base_data[2],
}).to_csv(f"{OUT}/baseline_per_rep.csv", index=False)

print(f"\nAll outputs saved to {OUT}/")
