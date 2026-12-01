# Robust CVaR：论文复现 + η₂ 有限样本校准（MPhil Task 1 & Task 2）

本项目包含两部分：

1. **论文数值实验复现与通用化模块**（`robust_sgld/`）——复现
   Neufeld, Ng & Zhang, *"Robust SGLD Algorithm for Solving Non-Convex
   Distributionally Robust Optimisation Problems"* (arXiv:2403.05932)
   的 (鲁棒) Mean-CVaR 组合优化滚动回测（论文 Figure 1 与 Table 3）。
2. **η₂ 的有限样本校准**（`cvar_calib/`，Task 1 & Task 2）——经验/鲁棒 CVaR
   模型搭建与验证、有限支撑浓度界、总体风险证书、η₂ 网格校准的仿真研究。

详细推导、假设核对清单与全部数值结论见 **`TASK1_TASK2_REPORT.md`**。

## 目录结构

```
robust_sgld/                     通用化 Robust SGLD 模块
  core.py                        f_eps / U_eps / 梯度、Nesterov 平滑、SGLD 与 Robust SGLD
  backtest.py                    RollingWindowBacktester（任意资产数、任意价格数据）
  data.py                        yfinance / CSV 数据加载
  visualize.py                   Figure 1、权重演化图、Table 3 汇总
cvar_calib/                      鲁棒 CVaR + η₂ 校准模块（Task 1/2 核心）
  core.py                        经验/鲁棒 CVaR 目标（解析梯度）、对偶精确求值、L-BFGS 参考解
  stats.py                       有限支撑浓度界、风险证书、原子感知精确总体 CVaR、场景生成器
  calibrate.py                   有限网格 η₂ 校准（式 9）+ 固定 η₂ 对比
Robust_SGLD_Reproduction.ipynb   论文复现 notebook（Figure 1 + Table 3 + 新数据演示）
task1_verify.py                  Task 1 验证套件（V1–V7，全部 PASS）
task2_simulation.py              Task 2 仿真研究（6 组实验，约 1300 次重复）
visualize_results.py             结果数据可视化（4 张图）
test_equivalence.py              等价性测试：原 notebook 代码 vs 模块（逐位一致）
test_csv_path.py                 CSV 数据路径端到端测试
task1_results/                   Task 1 报告与图
task2_results/                   Task 2 全部结果（CSV + 可视化 PNG）
results.pkl                      原论文回测结果（直接复现 Figure 1 / Table 3）
TASK1_TASK2_REPORT.md            Task 1/2 完成报告（推导 + 假设清单 + 结果）
requirements.txt
```

## 快速开始

```bash
pip install -r requirements.txt

# Task 1 验证（约 2 分钟）
python task1_verify.py

# Task 2 仿真（约 8 分钟）
python task2_simulation.py

# 结果可视化
python visualize_results.py

# 论文复现 notebook
jupyter lab Robust_SGLD_Reproduction.ipynb
```

## 主要结果（Task 1 / Task 2）

| 设置 | 覆盖率 | 目标 1−γ | 平均证书 | 平均保守度 | modal η̂₂ |
|---|---|---|---|---|---|
| baseline (n=100, γ=0.05) | 100% | 95% | 0.04629 | 0.00769 | 0.005 |
| 尾部严重度 2.5 | 100% | 95% | 0.09872 | 0.00685 | **0.02** |
| 稀有压力混合 (2%, −10%) | 100% | 95% | 0.09767 | 0.07872 | 0.01 |
| n = 50/100/200/500 | 均 100% | 95% | 0.0461–0.0465 | 0.0075–0.0079 | 0.005 |

- **证书全部有效**：12 个设置、约 1300 次重复中证书均包住真实总体 CVaR。
- **校准法最优**：在不损失组合质量的前提下给出最紧的证书
  （保守度 0.00769 < 固定 η₂=0.01/0.1/1.0 的 0.00796/0.00882/0.00898）。
- **校准行为符合理论**：尾部越重（C₀ 越大）越偏向更大的 η₂。

## 论文复现结果

Table 3 与原论文完全一致（SGLD 终值 21,389.07；η₂=0.01…1.0 各方案终值
17,267.83 / 13,379.95 / 30,100.18 / 22,267.14 / 26,900.63 / 16,290.16）；
Figure 1 形态一致；合成数据上模块与原 notebook 代码输出**逐位相同**。

## 鲁棒 SGLD 模块（通用化用法）

```python
from robust_sgld import RollingWindowBacktester, load_yfinance, load_csv

close_df = load_yfinance(["QQQ", "TLT", "GLD"], start="2018-01-01", end="2022-01-01")
# 或 close_df = load_csv("my_prices.csv")   # 第一列日期，其余列各资产价格

bt = RollingWindowBacktester(
    close_df,                 # 任意资产的调整后价格
    n_train=52, n_test=26,    # 训练 / 测试窗口大小
    V0=10000,                 # 初始资金
    xi_range=(-0.5, 0.5),     # 资产收益支撑集 Xi = [-0.5, 0.5]^m
    ell=2, j=4,               # 二进网格参数（论文 Table 2）
    algo_params=dict(n_iter=1000, step=0.01, beta=10, delta=0.1, p=2, eta1=0.1),
    seed=5,                   # 随机种子（None 为非确定性）
)
weights, portfolio_value = bt.backtest_sgld(rho1=1.0, rho2=1.0)
weights, portfolio_value = bt.backtest_robust_sgld(eta2=0.1, eta1=0.1, n_jobs=-1)
```

注意：Robust SGLD 每步成本 ≈ 网格点数（(2^j 截断到 Xi 后的点数)^m），
资产数较多时减小 `j` 或用 `n_jobs=-1` 并行。

## 参数（论文 Table 2）

| 参数 | 默认值 | 含义 |
|---|---|---|
| eps | 0.01 | ReLU 平滑参数 |
| gamma | 0.9 | CVaR 置信水平 |
| rho1 / rho2 | 1 / 1 | 均值 / CVaR 权重 |
| eta1 | 0.1 | 鲁棒问题正则化 |
| eta2 | 可变 | 分布模糊惩罚（越大惩罚越小） |
| delta | 0.1 | Nesterov 平滑容差 |
| p | 2 | 传输代价幂次 |
| n_iter | 1000 | 算法迭代次数 |
| step | 0.01 | 步长 |
| beta | 10 | 逆温度（越大越确定性） |
