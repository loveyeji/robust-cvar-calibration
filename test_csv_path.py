# -*- coding: utf-8 -*-
"""验证 notebook 中 CSV 演示路径与可视化函数可端到端运行。"""
import sys
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, r"c:\Users\liuke\CodeBuddy\20260830174630")
import matplotlib
matplotlib.use("Agg")

import numpy as np
import pandas as pd
from robust_sgld import (RollingWindowBacktester, load_csv, plot_portfolio_values,
                         plot_weight_evolution, summary_statistics)

rng = np.random.default_rng(0)
idx = pd.date_range("2019-01-04", periods=260, freq="W")
synth = 100 * np.exp(np.cumsum(rng.normal([0.001, 0.0005], [0.02, 0.03], (260, 2)), axis=0))
pd.DataFrame(synth, index=idx, columns=["ASSET_A", "ASSET_B"]).to_csv(
    "example_prices.csv", index_label="Date")

csv_close = load_csv("example_prices.csv")
print("csv shape:", csv_close.shape)
bt = RollingWindowBacktester(csv_close, n_train=52, n_test=26, V0=10000.0, seed=5,
                             algo_params=dict(n_iter=500))
print("m =", bt.n_assets, "windows =", bt.n_windows, "grid =", bt.discrete_space.shape)

w_a, pv_a = bt.backtest_sgld()
w_b, pv_b = bt.backtest_robust_sgld(eta2=0.1)
print("SGLD terminal:", round(pv_a.iloc[-1], 2), "| Robust terminal:", round(pv_b.iloc[-1], 2))

ax = plot_portfolio_values({"SGLD": (w_a, pv_a), "Robust SGLD 0": (w_b, pv_b)},
                           title="CSV demo")
ax.figure.savefig("csv_demo.png", dpi=100)
plot_weight_evolution(w_b).figure.savefig("weights_demo.png", dpi=100)
print(summary_statistics({"SGLD": (w_a, pv_a), "Robust SGLD 0": (w_b, pv_b)}, V0=10000))
print("NOTEBOOK CSV PATH: OK")
