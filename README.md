# 什么时候值得使用 Robust CVaR？

**MPhil 研究 · When Does Distributional Robustness Improve Portfolio Decisions?**

在样本量、资产维度和已知风险水平相近时，反复抽样得到的风险估计波动和组合权重变化，能否帮助我们决定什么时候使用分布鲁棒优化？本仓库用可控的有限市场研究这个问题。保留 [原研究首页](LEGACY_README.md)、[旧 Task 1 数值报告](task1_results/task1_report.txt) 和 [原论文复现](Robust_SGLD_Reproduction.ipynb)。

**目前没有证据表明完整模型能稳定降低样本外 CVaR。** 先看 [实验结果](results/split.csv)，再看 [新旧工作对照和方法说明](RESEARCH.md)。这是已运行的有限支撑实验，尚未完成连续市场和实盘验证。

## 如何读结果

同一份历史数据分别交给普通策略和候选策略。研究者知道模拟市场的真实概率，按最坏 5% 概率质量计算各组合的真实平均损失。两者相减得到改善量。正数代表风险下降，负数代表风险上升。每期 1 bp 等于 0.01 个百分点。

$$
\Delta_P(D_n,\eta)=10^4\,[C_P(w_0)-C_P(w_\eta)].
$$

下表是 [多危机场景实验](results/config.json) 的平均改善，单位为 bp。每个设置重复 100 次。900 份训练数据、200 份调参数据和 600 份测试数据按市场设置分开。插值组留出危机概率，变化组改变资产数量或普通场景生成方式和危机强度。

| 方法 | 插值测试 200 份 | 市场变化测试 400 份 |
|---|---:|---:|
| 普通最小 CVaR | 0.00 | 0.00 |
| 训练集最佳固定正参数 | −8.73 | −2.87 |
| 样本内 80/20 验证选参 | −8.99 | −5.57 |
| 证书网格 | −37.68 | −30.49 |
| 解析消元联合目标 | −37.69 | −33.16 |
| A 基础特征 | 0.00 | −2.01 |
| B 加风险估计波动 | ≈0.00 | −2.52 |
| C 加权重变化与决策代价 | −0.50 | +0.40 |
| D 全部特征 | −0.31 | −0.48 |
| 已知真实概率的事后网格最优值 | +6.41 | +8.66 |

**为什么要同时看两种比较？** 在 5 资产、500 个样本、t4 场景、危机概率 1% 的测试设置下，D 相对 A 改善 5.60 bp，配对 95% 区间为 [2.59, 8.78]。但 D 相对普通 CVaR 只改善 0.82 bp，区间为 [−1.36, 3.12]。额外特征可能减少错误选择，却仍不足以证明胜过直接使用普通组合。详见 [逐设置区间](results/paired.csv)。这是探索性比较，未做多重检验校正。

**效率也需要实测。** 本机每份数据平均普通求解约 0.54 ms，50 次 Bootstrap 诊断约 24.23 ms，5 个正参数合计约 11.12 ms。小规模有限支撑下诊断成本已超过直接网格。计时受机器负载影响，详见 [逐设置计时](results/design.csv)。

## 从哪里开始

| 导师方案 | 代码 | 可以检查的结果 |
|---|---|---|
| Task 1 衡量鲁棒性价值 | [study.py](study.py) | [不同 η 的收益及有害率](results/map.csv) |
| Task 2 计算不确定性 | [decision.py](decision.py) | [逐样本特征、权重和标签](results/datasets.csv)、[Bootstrap 稳定性](results/stability.csv) |
| Task 3 预测改善并决定是否启用 | [模型参数](results/model.json) | [逐次决策](results/decisions.csv)、[预测校准](results/calibration.csv) |
| 独立评估和稳健性检查 | [audit.py](audit.py)、[report.py](report.py) | [分组结果](results/setting.csv)、[漏观测危机](results/missed.csv)、[平滑模型检查](sensitivity.csv) |

## 在仓库根目录复现

建议使用独立 Python 环境。完整旧项目依赖见 requirements.txt，新实验只需以下四个包。命令使用新的输出目录，避免覆盖仓库中的数据。

```bash
python -m pip install numpy==2.4.0 pandas==2.3.3 scipy==1.16.3 clarabel==0.11.1
python -m unittest -v test_decision
python study.py --out run_single
python study.py --multi --reps 100 --seed 20261221 --out run_main
python audit.py run_single run_main
python report.py run_main
```

可另跑 `python audit.py smooth` 重新生成根目录 sensitivity.csv。原研究的命令见 [旧首页](LEGACY_README.md)。主试验使用 Python 3.13。定时和不同版本求解器的末位数可能不同。

## 用一份样本运行推荐器

```python
import json
from pathlib import Path
import numpy as np
from decision import recommend
from study import market

support = market(5, .07, "normal", multi=True)
observations = support[np.random.default_rng(7).integers(len(support), size=250)]
model = json.loads(Path("results/model.json").read_text())
answer = recommend(observations, support, model, group="D")
print(answer["eta"], answer["weights"], answer["predicted_bp"])
```

输入必须来自已知的有限场景集合，收益用小数表示。这个示例只演示接口。未知场景会报错。仅限研究用途，模型对未经验证的市场不提供性能保证。
