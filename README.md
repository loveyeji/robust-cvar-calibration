# Robust CVaR 项目：论文复现 + η₂ 有限样本校准

这个项目做两件事：

1. **复现论文**（Neufeld 等, 2024, *Robust SGLD Algorithm for Solving Non-Convex Distributionally Robust Optimisation Problems*）的数值实验：用 Robust SGLD 做 Mean-CVaR 组合优化的滚动回测，复现论文的 Figure 1 和 Table 3，并把代码改成**任意资产数、任意价格数据**都能用。
2. **完成 MPhil 研究的 Task 1 和 Task 2**：
   - Task 1：搭建并验证鲁棒 CVaR 模型（经验 CVaR、平滑 hinge、softmax 权重、对偶形式、7 项数值验证全部通过）。
   - Task 2：只用训练样本自动选出惩罚参数 η₂，并给出"真实 CVaR 大概率不会超过某个上界"的**风险证书**，再用仿真验证这个证书确实有效。

---

## 一、先看结论（如果只有 5 分钟）

| 你关心的 | 结论 | 在哪看 |
|---|---|---|
| 论文 Figure 1 / Table 3 复现了吗 | ✅ 终值、均值、Sharpe 与原论文完全一致 | `portfolio_values_reproduced.png`、`Robust_SGLD_Reproduction.ipynb` |
| Task 1 验证通过了吗 | ✅ V1–V7 全部 PASS（梯度误差 ~1e-12） | `task1_results/task1_report.txt` |
| Task 2 的风险证书有效吗 | ✅ 12 组实验、约 1300 次重复，**覆盖率 100%**（目标 90–99%） | `task2_results/summary_all_settings.csv` |
| 校准法比固定 η₂ 好吗 | ✅ 组合质量相同，但证书更紧（保守度 0.00769 vs 0.0080–0.0090） | `task2_results/calibrated_vs_fixed.csv` |
| η₂ 会随数据自动变化吗 | ✅ 尾部越重越偏向大 η₂（0.005 → 0.02） | `task2_results/viz_selection_heatmap.png` |
| 完整推导/报告 | 中文总报告 + 英文 Task 2 论文章节 | `TASK1_TASK2_REPORT.md`、`TASK2_CHAPTER.md` |

---

## 二、两个任务在做什么（大白话）

### Task 1 — 把模型搭对并验证

金融里 CVaR 衡量"最差 10% 情况下平均亏多少"。直接优化它有个问题：损失函数在阈值处有尖点，不能求梯度，SGLD 算法用不了。所以我们：

- 用 Rockafellar–Uryasev 公式写经验 CVaR；
- 用分段二次函数把尖点磨平（平滑 hinge，误差 ≤ ε/4 = 0.0025）；
- 用 softmax 把权重自动限制为"非负且和为 1"；
- 用最优传输的对偶形式写鲁棒目标，使 SGLD 能高效求解。

然后用 7 组数值实验验证：公式对不对、梯度对不对、极限行为对不对、与原论文的 SGLD 是否兼容。**结果全部通过**。

### Task 2 — 用数据自动选 η₂，并给出风险保证

η₂ 控制"对训练数据的不信任程度"：太小→过度保守，太大→鲁棒性不足。Task 2 回答：**只用训练数据怎么选 η₂？**

做法（4 步）：

1. **量化误差**：训练样本只有 n 个，经验分布和真实分布有距离。用 Hoeffding + 并集界证明：至少有 1−γ 的概率，传输距离 ≤ r_n（公式见 `TASK2_CHAPTER.md` 第 4.1 节）。
2. **造证书**：真实 CVaR ≤ 鲁棒得分 Φ + r_n²/(2η₂)。这一项随 η₂ 一升一降，存在权衡。
3. **适配 CVaR**：平滑损失 U_ε 是真实 CVaR 损失的上界，所以证书对 CVaR 成立；且同一个概率事件对所有权重和所有 η₂ 同时有效，不用额外并集界。
4. **网格校准**：预先定一组 η₂ 候选，每个都解组合、算证书，选证书最小的那个（式 9）。

再用合成数据反复做实验：证书是否真的包住真实 CVaR（覆盖率）、包得有多松（保守度）、η₂ 怎么变。

**注意**：证书计算必须用精确的 Φ，不能直接用优化器的目标值 J——J 里多加了正则项（实测差 ~0.00072）。代码里用 `robust_score_exact` 重新精确计算。

---

## 三、怎么运行

```bash
pip install -r requirements.txt        # 安装依赖

python task1_verify.py                 # Task 1 验证（约 2 分钟，V1–V7 全 PASS）
python task2_simulation.py             # Task 2 全部仿真（约 8 分钟，生成所有结果）
python visualize_results.py            # 从结果 CSV 生成 4 张可视化图
jupyter lab Robust_SGLD_Reproduction.ipynb   # 论文复现 notebook（逐格运行）
```

不想跑代码只想看结果：直接打开 `task2_results/` 里的 PNG / CSV，或看 `TASK1_TASK2_REPORT.md`。

### 用你自己的数据

```python
from robust_sgld import RollingWindowBacktester, load_yfinance, load_csv

# 方式一：yfinance 下载（会被限流时改用方式二）
close_df = load_yfinance(["QQQ", "TLT", "GLD"], start="2018-01-01", end="2022-01-01")
# 方式二：本地 CSV，第一列是日期，后面每列是一个资产的价格
# close_df = load_csv("my_prices.csv")

bt = RollingWindowBacktester(
    close_df,
    n_train=52, n_test=26,   # 训练 52 周 / 测试 26 周
    V0=10000,                # 初始资金
    xi_range=(-0.5, 0.5),    # 收益率支撑范围
    ell=2, j=4,              # 网格精度（资产多就调小 j）
    algo_params=dict(n_iter=1000, step=0.01, beta=10, delta=0.1, p=2, eta1=0.1),
    seed=5,
)
w_s, pv_s = bt.backtest_sgld(rho1=1.0, rho2=1.0)            # 经典 SGLD
w_r, pv_r = bt.backtest_robust_sgld(eta2=0.1, n_jobs=-1)     # Robust SGLD
```

资产数由数据列数自动决定（3 个资产、5 个资产都试过）。

---

## 四、用了什么数据

**主实验全部用合成数据**，不用真实金融数据。原因：验证"证书是否真的包住真实 CVaR"必须知道真实分布；真实数据的真实分布未知，只能做效果对比，不能证明统计保证。

- 数据集：3 资产、5 个离散收益场景，概率 `(0.25, 0.25, 0.20, 0.20, 0.10)`，最后一个是压力场景；
- 训练集：从该分布独立抽样 n 个（baseline n=100）；
- 敏感性设置：n ∈ {50,100,200,500}、尾部严重度 ×1/1.5/2.5、2% 概率 −10% 的稀有压力、γ ∈ {0.10,0.05,0.01}；
- 真实数据只用于论文复现（原论文结果 `results.pkl`）和 notebook 中的回测演示。

---

## 五、主要结果

### Task 2 覆盖率与保守度（节选）

| 设置 | 覆盖率（目标） | 平均证书 | 平均保守度 | 最常选的 η₂ |
|---|---|---|---|---|
| Baseline (n=100, γ=0.05) | 100% (95%) | 0.04629 | 0.00769 | 0.005 |
| 尾部严重度 ×2.5 | 100% (95%) | 0.09872 | 0.00685 | 0.02 |
| 稀有压力 (2%, −10%) | 100% (95%) | 0.09767 | 0.07872 | 0.01 |
| n=50 → 500 | 均 100% (95%) | 0.04651 → 0.04613 | 0.00790 → 0.00754 | 0.005 |

### 校准法 vs 固定 η₂

| 方案 | 真实 CVaR | 平均证书 | 保守度 |
|---|---|---|---|
| **校准（自动选）** | 0.03860 | **0.04629** | **0.00769** |
| 固定 η₂=0.01 | 0.03862 | 0.04658 | 0.00796 |
| 固定 η₂=0.1 | 0.03858 | 0.04741 | 0.00882 |
| 固定 η₂=1.0 | 0.03858 | 0.04757 | 0.00898 |

组合风险相同，但校准法的证书最紧。

### 论文复现（Table 3 终值）

SGLD: 21,389.07；Robust SGLD η₂=0.01/0.05/0.075/0.1/0.5/1.0:
17,267.83 / 13,379.95 / 30,100.18 / 22,267.14 / 26,900.63 / 16,290.16 —— 与原论文完全一致。

---

## 六、文件地图

| 文件/目录 | 作用 |
|---|---|
| `TASK1_TASK2_REPORT.md` | **中文总报告**：推导、假设清单、数值结论、勘误 |
| `TASK2_CHAPTER.md` | **英文 Task 2 论文章节**（4.1–4.6 节 + 勘误附录） |
| `cvar_calib/` | Task 1/2 核心：CVaR 目标、证书、η₂ 校准 |
| `robust_sgld/` | 论文复现通用模块：算法、回测、数据、画图 |
| `task1_verify.py` / `task1_results/` | Task 1 的 7 项验证与结果图 |
| `task2_simulation.py` / `task2_results/` | Task 2 的 6 组仿真与结果数据/图 |
| `visualize_results.py` | 从 CSV 生成 4 张可视化图 |
| `Robust_SGLD_Reproduction.ipynb` | 论文复现 notebook（Figure 1、Table 3、新数据演示） |
| `results.pkl` | 原论文回测结果（复现图表用） |
| `test_equivalence.py` | 原 notebook 代码 vs 模块逐位一致性测试 |
| `test_csv_path.py` | CSV 数据路径端到端测试 |

---

## 七、常见问题

**Q: yfinance 下载失败（限流）？**
A: 本机 IP 曾被限流，notebook 里提供了 CSV 备用路径（`load_csv`），已测试通过；换网络或稍后重试即可。

**Q: Robust SGLD 很慢？**
A: 每步计算量 ≈ 网格点数 = (截断到 [-0.5,0.5] 的 2⁻ʲ 网格)^资产数。论文规模 5 资产 × j=4 约 140 万点，完整重跑需数小时。资产多时调小 j 或用 `n_jobs=-1` 并行；复现图表可直接用 `results.pkl`。

**Q: 为什么 Task 2 用合成数据？**
A: 见第四节。真实分布未知时无法验证证书的覆盖率。

**Q: 论文里 η₁ 是 0.1，这里 Task 2 为什么用 0.01？**
A: 在纯 CVaR 损失尺度下 η₁=0.1 会压制目标函数、把权重锁死在等权附近，使 η₂ 校准失去区分度；Task 2 全程固定 η₁=0.01。报告中有说明。

**Q: 如何同步到这个 GitHub 仓库？**
A: 告诉我更新了哪些文件，我会在 `C:\Users\liuke\CodeBuddy\robust-cvar-calibration` 中提交并推送。
