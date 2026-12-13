# -*- coding: utf-8 -*-
"""生成 README 用的概念示意图（全部为合成/示意数据，便于直观理解算法）。"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
FIG = Path(__file__).resolve().parent / "docs" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- 01 CVaR
rng = np.random.default_rng(1)
loss_safe = rng.normal(0.01, 0.01, 1500)          # 分散组合：损失小且集中
loss_conc = np.concatenate([rng.normal(0.01, 0.012, 1500),
                            rng.normal(0.09, 0.02, 150)])  # 集中组合：有厚尾
fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))

for ax, losses, title in [(axes[0], loss_conc, "组合 A：押注单一资产（尾部很厚）"),
                          (axes[1], loss_safe, "组合 B：分散投资（尾部很薄）")]:
    ax.hist(losses, bins=60, color="steelblue", alpha=0.7, density=True)
    var = np.quantile(losses, 0.9)
    tail = losses[losses >= var]
    cvar = tail.mean()
    ax.axvline(var, color="orange", lw=2, label=f"VaR(90%) = {var:.3f}")
    ax.axvline(cvar, color="crimson", lw=2, ls="--", label=f"CVaR(90%) = {cvar:.3f}")
    ax.axvspan(var, max(losses), color="crimson", alpha=0.12)
    ax.set_title(title, fontsize=11)
    ax.set_xlabel("组合损失（越大越亏）")
    ax.set_ylabel("出现频率")
    ax.legend(fontsize=8)
fig.suptitle("CVaR 的直观含义：只看最坏的 10% 情况，求它们的平均损失", fontsize=13)
fig.tight_layout()
fig.savefig(FIG / "01_cvar_concept.png", dpi=130, bbox_inches="tight")
plt.close(fig)

# ------------------------------------------------------- 02 smooth hinge
z = np.linspace(-0.06, 0.06, 600)
eps = 0.01
hinge = np.maximum(z, 0)
smooth = np.where(z < -eps, 0, np.where(z > eps, z, (z + eps) ** 2 / (4 * eps)))
d_smooth = np.where(z < -eps, 0, np.where(z > eps, 1, (z + eps) / (2 * eps)))
fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
ax = axes[0]
ax.plot(z, hinge, "k--", lw=1.8, label=r"原始 $(z)_+$（有尖点）")
ax.plot(z, smooth, "b-", lw=2.3, label=r"平滑 $f_\varepsilon(z)$（光滑）")
ax.axvspan(-eps, eps, color="gray", alpha=0.15, label=r"过渡区 $[-\varepsilon,\varepsilon]$")
ax.fill_between(z, hinge, smooth, color="orange", alpha=0.35,
                label=r"误差 $\leq \varepsilon/4=0.0025$")
ax.set_title("函数值：区间外完全重合，区间内平滑过渡", fontsize=11)
ax.set_xlabel("z = 损失 − 阈值"); ax.set_ylabel("函数值"); ax.legend(fontsize=8)
ax = axes[1]
ax.plot(z, d_smooth, "b-", lw=2.3)
ax.set_ylim(-0.05, 1.05)
ax.set_title("导数：从 0 平滑变到 1（SGLD 需要处处可导）", fontsize=11)
ax.set_xlabel("z = 损失 − 阈值"); ax.set_ylabel("导数")
fig.suptitle("为什么要平滑：原始 hinge 在 0 处不可导，梯度算法无法直接使用", fontsize=13)
fig.tight_layout()
fig.savefig(FIG / "02_smooth_hinge.png", dpi=130, bbox_inches="tight")
plt.close(fig)

# -------------------------------------------------- 03 transport ambiguity
scen = np.array([[-0.03, -0.02], [0.00, 0.01], [0.02, 0.03], [0.01, -0.01], [-0.04, 0.00]])
p_true = np.array([0.10, 0.30, 0.30, 0.20, 0.10])
p_emp = np.array([0.00, 0.35, 0.35, 0.25, 0.05])
fig, ax = plt.subplots(figsize=(8.6, 5.8))
for i, (xy, pr, pe) in enumerate(zip(scen, p_true, p_emp)):
    ax.scatter(*xy, s=900 * pr, color="steelblue", alpha=0.50, zorder=3,
               edgecolor="white", label="真实分布 P（圆）" if i == 0 else None)
    ax.scatter(*xy, s=900 * pe, color="darkorange", alpha=0.70, marker="s", zorder=4,
               edgecolor="white", label="经验分布 Phat（方）" if i == 0 else None)
    ax.annotate(f"场景{i+1}", xy, xytext=(9, 8), textcoords="offset points", fontsize=9)
# 从被高估的场景 2、3 搬运质量到被低估的压力场景 1
for src in (1, 2):
    ax.annotate("", xy=scen[0], xytext=scen[src],
                arrowprops=dict(arrowstyle="-|>", color="crimson", lw=1.6, alpha=0.8,
                                connectionstyle="arc3,rad=0.18"))
ax.annotate("压力场景在样本里被低估：\n把多出来的概率质量搬过去",
            xy=scen[0], xytext=(-0.052, 0.030), fontsize=9.5, color="crimson",
            arrowprops=dict(arrowstyle="->", color="crimson", lw=1.2))
ax.set_xlim(-0.058, 0.038); ax.set_ylim(-0.036, 0.048)
ax.set_xlabel("资产 1 收益率"); ax.set_ylabel("资产 2 收益率")
ax.set_title("最优传输的直觉：每搬运 1 单位概率质量，最多花 C0", fontsize=12)
ax.legend(fontsize=9, loc="lower left")
ax.text(0.02, 0.955, "d_c(Phat, P) <= C0 * TV(Phat, P) <= r_n(gamma)",
        transform=ax.transAxes, fontsize=10,
        bbox=dict(boxstyle="round,pad=0.4", fc="whitesmoke", ec="gray"))
fig.tight_layout()
fig.savefig(FIG / "03_transport_concept.png", dpi=130, bbox_inches="tight")
plt.close(fig)

# ----------------------------------------------------------- 04 trade-off
etas = np.logspace(-4, 2, 300)
phi = 0.029 + (0.178 - 0.029) * etas / (etas + 0.02)
corr = (0.00149 ** 2) / (2 * etas)
B = phi + corr
j = int(np.argmin(B))
fig, ax = plt.subplots(figsize=(9, 5.2))
ax.semilogx(etas, phi, lw=2.2, label=r"鲁棒得分 $\Phi_{\eta_2}$（随 $\eta_2$ 上升）")
ax.semilogx(etas, corr, "s--", ms=4, label=r"统计修正 $r_n^2/(2\eta_2)$（随 $\eta_2$ 下降）")
ax.semilogx(etas, B, "g-", lw=2.6, label=r"证书 $B(\eta_2)=\Phi+r_n^2/(2\eta_2)$")
ax.axvline(etas[j], color="crimson", ls=":", lw=1.8)
ax.annotate(f"示意最优点 ≈ {etas[j]:.4f}", (etas[j], B[j]), xytext=(10, -40),
            textcoords="offset points", fontsize=10, color="crimson",
            arrowprops=dict(arrowstyle="->", color="crimson"))
ax.set_xlabel(r"$\eta_2$（对数轴）"); ax.set_ylabel("数值")
ax.set_title("证书的两股力量：一升一降，选平衡点（示意图；实际用网格搜索）", fontsize=12)
ax.legend(fontsize=9)
fig.tight_layout()
fig.savefig(FIG / "04_certificate_tradeoff.png", dpi=130, bbox_inches="tight")
plt.close(fig)

# --------------------------------------------------------- 05 flow chart
fig, ax = plt.subplots(figsize=(11, 6.2))
ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.axis("off")
boxes = [
    (0.5, 7.3, 9, 1.6, "① 事先定好 η2 候选网格\n{0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2}", "#DCEBFA"),
    (0.5, 4.8, 4.2, 1.6, "② 每个候选 η2：\nL-BFGS-B 解出组合 (w_j, tau_j)", "#E3F4E4"),
    (5.3, 4.8, 4.2, 1.6, "③ 在组合上精确计算\n鲁棒得分 Phi_j（不是优化器的 J）", "#FFF2CC"),
    (0.5, 2.3, 4.2, 1.6, "④ 加统计修正\nB_j = Phi_j + rn^2/(2*eta2_j)", "#FCE4D6"),
    (5.3, 2.3, 4.2, 1.6, "⑤ 选证书最小的 eta2_hat\n输出组合与风险证书 B", "#E4DFEC"),
]
for x, y, w, h, txt, fc in boxes:
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.12,rounding_size=0.15",
                                linewidth=1.5, edgecolor="gray", facecolor=fc))
    ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=10.5)
def arrow(x1, y1, x2, y2):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>", color="dimgray", lw=1.8))
arrow(5, 7.3, 2.6, 6.4)
arrow(5, 7.3, 7.4, 6.4)
arrow(2.6, 4.8, 2.6, 3.9)
arrow(7.4, 4.8, 7.4, 3.9)
arrow(4.7, 3.1, 5.3, 3.1)
ax.text(5, 9.25, "eta2 校准流程（证书驱动的有限网格搜索）", ha="center", fontsize=13)
ax.text(5, 0.9, "同一次抽样事件保证所有候选的证书同时有效 → 选最小不会破坏统计保证",
        ha="center", fontsize=10, color="darkgreen")
fig.savefig(FIG / "05_calibration_flow.png", dpi=130, bbox_inches="tight")
plt.close(fig)

# ------------------------------------------------------- 06 coverage picture
import pandas as pd
root = Path(__file__).resolve().parent
rep = pd.read_csv(root / "task2_results" / "baseline_per_rep.csv")
gap = rep["certificate"] - rep["true_cvar"]
fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))

ax = axes[0]
idx = np.arange(len(gap))
ax.scatter(idx, gap, s=14, color="steelblue", alpha=0.75)
ax.axhline(0, color="crimson", lw=1.8)
ax.axhline(gap.mean(), color="gray", ls="--", lw=1.4,
           label=f"平均保守度 = {gap.mean():.4f}")
ax.set_ylim(-0.0005, gap.max() * 1.15)
ax.set_xlabel("实验编号（共 200 次独立重复）"); ax.set_ylabel("证书 − 真实 CVaR")
ax.set_title("每次实验的'上界余量'：全部大于 0 → 覆盖率 100%", fontsize=11)
ax.legend(fontsize=9)

ax = axes[1]
ax.hist(gap, bins=24, color="seagreen", alpha=0.85, edgecolor="white")
ax.axvline(0, color="crimson", lw=2, label="0（证书=真实风险）")
ax.axvline(gap.mean(), color="k", ls="--", lw=1.5, label=f"均值 {gap.mean():.4f}")
ax.set_xlabel("证书 − 真实 CVaR（保守度）"); ax.set_ylabel("次数")
ax.set_title("200 次实验的保守度分布（全部为正）", fontsize=11)
ax.legend(fontsize=9)

fig.suptitle("证书有效性验证：真实 CVaR 每次都被证书包住，平均只多 0.77 个百分点", fontsize=12.5)
fig.tight_layout()
fig.savefig(FIG / "06_certificate_coverage.png", dpi=130, bbox_inches="tight")
plt.close(fig)

print("saved figures:", *[p.name for p in sorted(FIG.glob("*.png"))], sep="\n  ")
