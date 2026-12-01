# -*- coding: utf-8 -*-
"""可视化 Task 1 / Task 2 的结果数据文件 (task2_results/*.csv)。"""
import sys, io, os
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = "task2_results"
df = pd.read_csv(f"{OUT}/summary_all_settings.csv")
sel = pd.read_csv(f"{OUT}/selection_counts.csv", index_col=0)
cmp_df = pd.read_csv(f"{OUT}/calibrated_vs_fixed.csv")
per_rep = pd.read_csv(f"{OUT}/baseline_per_rep.csv")

plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.3
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

# ---------------------------------------------------------------
# 图 A：总览仪表盘（覆盖率 / 真实CVaR vs 证书 / 保守度 / 运行时间）
# ---------------------------------------------------------------
fig, axes = plt.subplots(2, 2, figsize=(15, 9))
labels = df["setting"].values
x = np.arange(len(df))

ax = axes[0, 0]
ax.bar(x, df["coverage"], color="steelblue", width=0.65)
for i, t in enumerate(df["target"]):
    ax.plot([i - 0.4, i + 0.4], [t, t], color="red", lw=2)
ax.plot([], [], color="red", lw=2, label="target $1-\\gamma$")
ax.set_ylim(0.8, 1.03)
ax.set_xticks(x); ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
ax.set_title("① 证书覆盖率（全部 ≥ 目标）"); ax.legend()

ax = axes[0, 1]
w_ = 0.38
ax.bar(x - w_/2, df["mean_true_cvar"], w_, label="真实总体 CVaR", color="darkorange")
ax.bar(x + w_/2, df["mean_certificate"], w_, label="平均证书", color="steelblue")
ax.set_yscale("log")
ax.set_xticks(x); ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
ax.set_title("② 真实 CVaR vs 证书（对数轴）"); ax.legend(fontsize=9)

ax = axes[1, 0]
colors = ["crimson" if c > 0.02 else "steelblue" for c in df["mean_conservatism"]]
ax.bar(x, df["mean_conservatism"], color=colors, width=0.65)
ax.axhline(df["mean_conservatism"][:-1].mean(), ls=":", c="gray")
ax.set_yscale("symlog", linthresh=0.01)
ax.set_xticks(x); ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
ax.set_ylabel("证书 − 真实 CVaR")
ax.set_title("③ 保守度（红色 = rare-stress 的宽界代价）", fontsize=11)

ax = axes[1, 1]
sc = ax.scatter(df["r_n"], df["mean_conservatism"], c=df["coverage"],
                cmap="RdYlGn", vmin=0.8, vmax=1.0, s=120, edgecolor="k")
for _, r in df.iterrows():
    ax.annotate(r["setting"], (r["r_n"], r["mean_conservatism"]),
                fontsize=7, xytext=(4, 4), textcoords="offset points")
ax.set_xlabel(r"浓度界 $r_n(\gamma)$")
ax.set_ylabel("平均保守度")
ax.set_xscale("log"); ax.set_yscale("symlog", linthresh=0.01)
ax.set_title("④ 保守度随浓度界宽度增大（颜色=覆盖率）", fontsize=11)
fig.tight_layout()
fig.savefig(f"{OUT}/viz_dashboard.png", dpi=130, bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------
# 图 B：η₂ 选择分布热力图
# ---------------------------------------------------------------
fig, ax = plt.subplots(figsize=(10, 5.5))
counts = sel.values.astype(float)
frac = counts / counts.sum(axis=1, keepdims=True)
im = ax.imshow(np.log10(frac + 1e-4), cmap="viridis", aspect="auto")
ax.set_xticks(range(len(sel.columns)))
ax.set_xticklabels([c.replace("eta2=", "") for c in sel.columns])
ax.set_xlabel(r"候选 $\eta_2$"); ax.set_ylabel("")
ax.set_yticks(range(len(sel.index))); ax.set_yticklabels(sel.index, fontsize=9)
for i in range(counts.shape[0]):
    for j in range(counts.shape[1]):
        if counts[i, j] > 0:
            ax.text(j, i, int(counts[i, j]), ha="center", va="center",
                    color="white" if frac[i, j] > 0.3 else "black", fontsize=8)
fig.colorbar(im, ax=ax, label=r"$\log_{10}$(选择频率)")
ax.set_title(r"校准选中 $\eta_2$ 的分布：尾部越重（severity 2.5 / rare-stress）越偏向大 $\eta_2$")
fig.tight_layout()
fig.savefig(f"{OUT}/viz_selection_heatmap.png", dpi=130, bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------
# 图 C：校准 vs 固定 η₂ + baseline 逐次分布
# ---------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

ax = axes[0]
schemes = cmp_df["scheme"].values
x = np.arange(len(schemes))
ax.bar(x - 0.19, cmp_df["mean_true_cvar"], 0.38, label="真实 CVaR", color="darkorange")
ax.bar(x + 0.19, cmp_df["mean_certificate"], 0.38, label="平均证书", color="steelblue")
for i, (tc, ct) in enumerate(zip(cmp_df["mean_true_cvar"], cmp_df["mean_certificate"])):
    ax.annotate("", xy=(i, ct), xytext=(i, tc),
                arrowprops=dict(arrowstyle="<->", color="crimson", lw=1.2))
    ax.text(i + 0.24, (tc + ct) / 2, f"Δ={ct - tc:.4f}", fontsize=8, color="crimson")
ax.set_xticks(x); ax.set_xticklabels(schemes, fontsize=8, rotation=12)
ax.set_ylim(0, cmp_df["mean_certificate"].max() * 1.15)
ax.set_title("校准法证书最紧（Δ=保守度）"); ax.legend(fontsize=8)

ax = axes[1]
ax.hist(per_rep["true_cvar"], bins=25, alpha=0.75, label="真实 CVaR 分布", color="darkorange", density=True)
ax.hist(per_rep["certificate"], bins=25, alpha=0.65, label="证书分布", color="steelblue", density=True)
ax.axvline(per_rep["true_cvar"].mean(), ls="--", c="darkorange")
ax.axvline(per_rep["certificate"].mean(), ls="--", c="steelblue")
ax.set_xlabel("value")
ax.set_title("200 次重复：证书始终在真实 CVaR 右侧"); ax.legend(fontsize=8)

ax = axes[2]
h = ax.hist(per_rep["selected_eta2"], bins=np.logspace(np.log10(0.004), np.log10(2.5), 14),
            color="seagreen", edgecolor="white")
ax.set_xscale("log")
ax.set_xticks([0.005, 0.01, 0.02, 0.05, 0.1, 0.5, 1, 2])
ax.set_xticklabels(["0.005", "0.01", "0.02", "0.05", "0.1", "0.5", "1", "2"])
ax.axvline(per_rep["selected_eta2"].mean(), ls="--", c="k",
           label=rf"mean={per_rep['selected_eta2'].mean():.4f}")
ax.set_xlabel(r"选中的 $\eta_2$")
ax.set_title("baseline 中 η̂₂ 的分布"); ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(f"{OUT}/viz_calibrated_vs_fixed.png", dpi=130, bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------
# 图 D：样本量 / 严重度 / 置信度 敏感性曲线（从 CSV 提取）
# ---------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
g = lambda name: df[df["setting"] == name].iloc[0]

ns = [50, 100, 200, 500]
ax = axes[0]
ax.plot(ns, [g(f"n={n}")["mean_conservatism"] for n in ns], "o-", label="平均保守度")
ax.plot(ns, [g(f"n={n}")["r_n"] for n in ns], "s--", label=r"$r_n(\gamma)$")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel("训练样本量 n"); ax.set_title("n 增大 → 界与保守度同步收缩")
ax.legend(fontsize=8)

sevs = [1.0, 1.5, 2.5]
ax = axes[1]
ax.plot(sevs, [g(f"severity={s}")["mean_true_cvar"] for s in sevs], "o-", label="真实 CVaR")
ax.plot(sevs, [g(f"severity={s}")["mean_certificate"] for s in sevs], "s--", label="证书")
ax2 = ax.twinx()
ax2.plot(sevs, [g(f"severity={s}")["modal_selected_eta2"] for s in sevs],
         "^:", color="crimson", label=r"modal $\hat\eta_2$")
ax2.set_yscale("log"); ax2.set_ylabel(r"modal $\hat\eta_2$", color="crimson")
ax2.grid(False)
ax.set_xlabel("尾部严重度"); ax.set_title("严重度↑ → 真实风险与 η̂₂ 同步上升")
ax.legend(loc="upper left", fontsize=8); ax2.legend(loc="lower right", fontsize=8)

gammas = [0.1, 0.05, 0.01]
ax = axes[2]
ax.plot([1-g_ for g_ in gammas], [g(f"gamma={g_:g}")["mean_conservatism"] for g_ in gammas],
        "o-", color="purple")
ax.set_xlabel(r"置信度 $1-\gamma$")
ax.set_ylabel("平均保守度")
ax.set_title(r"置信度提高 → 保守度轻微上升")
fig.tight_layout()
fig.savefig(f"{OUT}/viz_sensitivity.png", dpi=130, bbox_inches="tight")
plt.close(fig)

print("saved:",
      *[f"{OUT}/{f}" for f in ["viz_dashboard.png", "viz_selection_heatmap.png",
                                "viz_calibrated_vs_fixed.png", "viz_sensitivity.png"]],
      sep="\n  ")
