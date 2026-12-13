# Robust CVaR：从直觉到可复现的风险证书

这个项目回答一个朴素的问题：**用有限的历史数据做组合优化时，怎样既不被过去的数据骗到，又能给出一个可信的"最大可能亏损"上界？**

为此我们做了两件事：

- 复现 Neufeld 等人（2024）的 Robust SGLD 组合优化回测，并把代码改写成任意资产数、任意价格数据都能直接使用的通用模块；
- 完成 MPhil 研究的 Task 1 和 Task 2：搭建并验证鲁棒 CVaR 模型，再给出惩罚参数 η2 的自动校准规则和一个有统计保证的总体 CVaR 上界（我们称之为**风险证书**）。

阅读这份文档不需要金融数学背景。每个概念先讲为什么需要它，公式以图片形式给出（任何平台都能正常显示），旁边配一段直白的解释。想看严格推导，请读 `TASK1_TASK2_REPORT.md`（中文）或 `TASK2_CHAPTER.md`（英文论文章节）。

---

## 目录

- [0. 三分钟速览](#0-三分钟速览)
- [1. 为什么需要这套方法](#1-为什么需要这套方法)
- [2. 概念与公式：每一块积木是什么](#2-概念与公式每一块积木是什么)
  - [2.1 组合损失与 CVaR](#21-组合损失与-cvar)
  - [2.2 平滑 hinge：让损失可导](#22-平滑-hinge让损失可导)
  - [2.3 softmax：合法的权重](#23-softmax合法的权重)
  - [2.4 鲁棒得分与对偶形式](#24-鲁棒得分与对偶形式)
  - [2.5 完整的优化目标](#25-完整的优化目标)
- [3. Task 1：模型验证](#3-task-1模型验证)
- [4. Task 2：η2 的有限样本校准](#4-task-2η2-的有限样本校准)
- [5. 结果：证书有效吗？校准有用吗？](#5-结果证书有效吗校准有用吗)
- [6. 论文复现](#6-论文复现)
- [7. 运行代码与使用自己的数据](#7-运行代码与使用自己的数据)
- [8. 常见问题](#8-常见问题)
- [9. 文件地图](#9-文件地图)
- [English Version](#english-version)

**记号**：L 表示组合损失，w 是权重，R 是资产收益，τ 是亏损门槛（VaR），α = 0.9 是置信水平，ε = 0.01 是平滑参数，η1 = 0.01 是固定的正则系数，η2 是我们要校准的鲁棒惩罚参数，P 是真实分布，P̂ 是经验分布。

---

## 0. 三分钟速览

| 你可能关心的问题 | 结论 | 证据位置 |
|---|---|---|
| CVaR 到底是什么？ | 最坏 10% 情形下的平均亏损，比 VaR 更在意"亏得有多惨" | 图 1 + 2.1 节 |
| 模型验证过了吗？ | V1–V7 全部通过，解析梯度误差约 1e-12 | `task1_results/task1_report.txt` |
| 风险证书有效吗？ | 12 组设置、约 1300 次独立重复，**覆盖率 100%**（目标 90–99%） | `task2_results/summary_all_settings.csv` |
| 自动校准比固定 η2 好吗？ | 组合风险相同，但证书更紧：0.00769 对 0.0080–0.0090 | 第 5 节对比表 |
| 论文结果复现了吗？ | Figure 1 和 Table 3 的数值完全一致 | 第 6 节 |

**图 1｜CVaR 在衡量什么**：押注单一资产（左）与分散投资（右）的损失分布。橙线是 VaR（亏损门槛），红虚线是 CVaR（门槛之外那 10% 的平均亏损）。

![CVaR 直觉](docs/figures/01_cvar_concept.png)

---

## 1. 为什么需要这套方法

假设你管理一个包含三只资产的组合，手里只有过去 100 周的数据。直接最小化"历史 CVaR"会选出一只**在历史样本里看起来最安全**的组合——但这很可能只是因为它恰好没经历过大跌。真正的风险藏在样本之外。

鲁棒优化（Distributionally Robust Optimisation, DRO）的思路是：不假设经验分布就是真理，而是承认真实分布可能在它附近的一小片区域内浮动，然后按照**最不利的那种可能性**来做决策。惩罚参数 η2 控制我们愿意承认多大的"浮动范围"。

问题随之而来：η2 该取多大？取小了等于假装数据完全可信，取大了又保守到没有实用价值。Task 2 给出的答案是：**让数据自己说话**——先量化"经验分布最多可能偏离真实分布多远"，再把鲁棒得分和这段距离的不确定性组合成一个上界，最后在一组候选 η2 中选出上界最小的那个。

---

## 2. 概念与公式：每一块积木是什么

### 2.1 组合损失与 CVaR

把资金按比例 w 投到 d 个资产上（每个 wᵢ ≥ 0，总和为 1），一周的收益是 R，那么组合损失就是收益的相反数：

![式 1：组合损失](docs/formulas/eq01_loss.png)

举个例子：六成仓位买 A、四成买 B，A 跌 5%、B 涨 2%，组合收益是 −2.2%，损失就是 2.2%。

VaR 只告诉你"90% 的情况下亏损不会超过某条线"，却不关心越过这条线之后会有多糟。CVaR 补上这一课，它等于最坏 10% 情形的平均损失，可以写成一个最小化问题（Rockafellar–Uryasev 公式）：

![式 2：CVaR 的 RU 表示](docs/formulas/eq02_cvar.png)

式子里 τ 就是那条"亏损门槛"，(L − τ)₊ 只保留越过门槛的部分，除以 1 − α 把尾部放大成平均值；对 τ 取最小，等价于让门槛自动落在 90% 分位数上。图 1 中红虚线正是这样算出来的。

真实分布未知，所以实际计算时用 n 个历史样本的平均代替期望：

![式 3：经验 CVaR 目标](docs/formulas/eq03_empirical.png)

Task 1 的 V1 验证了：这个公式最小化后的值，与"把损失排序、取最差 10% 求平均"完全一致（误差小于 1e-6）。

### 2.2 平滑 hinge：让损失可导

(z)₊ 在 z = 0 处有一个尖角，那里没有导数，而 SGLD 算法每一步都要沿梯度走。解决办法是用一段抛物线把尖角接起来：

![式 4：分段二次平滑 hinge](docs/formulas/eq04_smooth.png)

离开门槛稍远的地方，函数与原来完全相同；只有在 ±ε 的小窗口内做平滑过渡，代价是最多 ε/4 = 0.0025 的误差（V2 验证）。平滑后的损失记作 U_ε：

![式 5：平滑 CVaR 损失](docs/formulas/eq05_ueps.png)

它有一个后面要反复用到的性质：**U_ε 处处不小于原始损失**，也就是说它永远偏保守、不会低估风险。

**图 2｜平滑前后的函数与导数**：区间外完全重合，区间内导数从 0 平滑升到 1。

![平滑 hinge](docs/figures/02_smooth_hinge.png)

### 2.3 softmax：合法的权重

优化变量必须满足"非负且和为 1"。与其在优化器里加约束，不如换一个参数化方式，让约束自动成立：

![式 6：softmax 参数化](docs/formulas/eq06_softmax.png)

v 可以取任意实数；取指数保证每个 wᵢ 为正，除以总和保证加起来等于 1。vᵢ 越大，对应资产的仓位越重。这样 L-BFGS-B、SGLD 都可以直接在无约束空间上工作。

### 2.4 鲁棒得分与对偶形式

鲁棒方法不再信任单一的经验分布，而是在所有"附近"的分布中取最坏的期望损失，同时惩罚偏离：

![式 7：鲁棒得分（原始形式）](docs/formulas/eq07_robust.png)

这里 μ 是假想中的真实分布，d_c 是它与经验分布之间的最优传输距离（把一单位概率质量从场景 x 搬到场景 y，运费为 c(x, y) = |x − y|²）。η2 控制惩罚力度：越小越贴近经验分布，越大越保守。需要特别留意一个常见的方向性误解——**η2 趋于无穷时收敛到的是最坏场景损失，而不是回到经验 CVaR**（V4 专门验证了这一点）。

**图 3｜最优传输的直觉**：圆圈与方块分别代表真实分布与经验分布在各场景上的概率质量，只需把多出来的质量搬到被低估的场景，每单位最多花费 C₀。

![传输距离直觉](docs/figures/03_transport_concept.png)

式 7 里包含一个对分布的 sup，无法直接优化。论文的对偶定理把它改写成可求梯度的形式：

![式 8：鲁棒得分的对偶形式](docs/formulas/eq08_dual.png)

直观地说，引入一个"运费单价" a ≥ 0：假想分布若想把样本 Rᵢ 搬到远处的场景 y，就按距离付费。对每个样本找出"损失减去运费"最大的场景，再对样本平均、对单价 a 取最优。代码里用 a = log(cosh s) 把任意实数 s 映射成非负数，其导数 tanh s 始终落在 (−1, 1) 之间，满足算法要求。

### 2.5 完整的优化目标

最终求解的是鲁棒得分加上一个轻量的 L2 正则项：

![式 9：正则化目标](docs/formulas/eq09_objective.png)

正则项只是防止 v、τ 跑飞的数值稳定器，η1 全程固定为 0.01。用 L-BFGS-B 求出最优的 (v, τ, s)，就得到组合 (w, τ)。

这里埋着一个容易踩的坑：**J 不是 Φ**。J = Φ + 正则项，实测两者相差约 0.00072。Task 2 计算证书时用的是 Φ，必须单独精确计算，不能直接拿优化器的返回值（详见 4.4 节）。

---

## 3. Task 1：模型验证

| 验证 | 检查内容 | 结果 |
|---|---|---|
| V1 | RU 公式与排序尾平均是否一致 | 一致，误差 < 1e-6 |
| V2 | 平滑 hinge 的误差上界 ε/4 = 0.0025 | 通过 |
| V3 | 解析梯度 vs 中心差分 | 相对误差约 1e-12 |
| V4 | Φ 对 η2 单调不减；η2→0⁺ 回到经验期望，η2→∞ 到最坏场景 | 通过 |
| V5 | U_ε 与真实 hinge 的误差 ≤ ε/(4(1−α)) = 0.025 | 通过 |
| V6 | 经验组合与鲁棒组合的样本内/总体 CVaR 对比 | 通过 |
| V7 | 论文的 Robust SGLD（ρ1=0, ρ2=1）与本模型优化同一目标 | 目标值比约 1.001，通过 |

完整输出见 `task1_results/task1_report.txt`。

---

## 4. Task 2：η2 的有限样本校准

### 4.1 第一步：经验分布最多能偏离真实分布多远

对任意固定的事件 A，经验概率 P̂(A) 是 n 个独立伯努利变量的平均，Hoeffding 不等式给出了它的偏差概率：

![式 10：Hoeffding 不等式](docs/formulas/eq10_hoeffding.png)

但我们要同时管住所有事件，共 2^K 个子集，用并集界得到全变差距离（TV）的浓度：

![式 11：TV 浓度界](docs/formulas/eq11_tv.png)

TV 可以理解为"需要搬运的概率质量总量"。搬运每单位质量最多花 C₀（场景间的最大代价），于是传输距离不超过 C₀ × TV。把阈值解出来，就得到整个校准的统计基础（论文式 5–6）：

![式 12：传输距离浓度界](docs/formulas/eq12_rn.png)

换句话说，**至少以 1 − γ 的概率，经验分布与真实分布的传输距离不超过 r_n**。样本越多界越紧；场景越多、越极端，界越松——这是这个简单有限支撑界的固有性格，只影响松紧，不影响正确性。

### 4.2 第二步：拼出一个风险证书

式 7 的 sup 覆盖所有假想分布，真实分布 P 自然也在其中。把 μ = P 代进去，就得到一个恒成立的不等式；再利用上一步的概率事件把 d_c 换成 r_n，移项即得通用证书（论文式 7）：

![式 13：通用总体风险证书](docs/formulas/eq13_certificate.png)

右边由两部分组成：**从数据算出的鲁棒得分 Φ**，加上**为有限样本误差付的补偿费 r_n²/(2η2)**。前者随 η2 上升，后者随 η2 下降，通常形成一个 U 形。

**图 4｜两项的此消彼长**（固定组合与阈值时的示意）

![证书权衡](docs/figures/04_certificate_tradeoff.png)

需要说明的是，U 形并非普遍定理：当每个候选都重新优化组合时，证书曲线可以很平甚至非单调。因此下一步采用**有限网格搜索**，而不是去解一个一维连续优化问题。

### 4.3 第三步：把证书用到 CVaR 上

2.2 节说过 U_ε 不小于真实损失，所以 CVaR ≤ E_P[U_ε]。代入式 13，得到本项目最核心的结果（论文式 8）：

![式 14：CVaR 总体风险证书](docs/formulas/eq14_cvar_certificate.png)

它的含义很直接：**这个组合在真实分布下"最坏 10% 的平均亏损"，以至少 1 − γ 的概率不会超过右边这个完全由训练数据算出的数。**

还有一个关键性质：那个概率事件只取决于抽样本身，与 w、τ、η2 无关。所以式 14 对所有组合、所有门槛、所有候选 η2 **同时成立**——从网格里挑最小值不会破坏统计保证，也不需要再叠加一层并集界。

### 4.4 第四步：在有限网格上选 η2

**图 5｜校准流程**

![校准流程](docs/figures/05_calibration_flow.png)

流程对应论文式 9：

![式 15：选择规则](docs/formulas/eq15_selection.png)

1. 在看数据之前定好候选网格 H = {0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0}；
2. 对每个候选，用 L-BFGS-B 解式 9 的目标，得到组合 (wʲ, τʲ)；
3. 在该组合上**精确**计算 Φʲ：内层对有限场景取 sup 是精确的，外层对偶变量 a 用 Brent 一维最小化求到高精度；
4. 证书 Bʲ = Φʲ + r_n²/(2η2ʲ)；
5. 取 B 最小的候选，输出组合与证书。

代码刻意把"求组合"与"算证书"分成两步：前者用 L-BFGS-B，后者用独立的精确对偶求值（`cvar_calib/core.py` 中的 `robust_score_exact`），训练样本也保证落在场景网格上。这样既避免了 J 与 Φ 的混淆，也不会因优化器未完全收敛而低估上界。

---

## 5. 结果：证书有效吗？校准有用吗？

实验使用 3 资产、5 个离散场景的合成总体（概率 0.25 / 0.25 / 0.20 / 0.20 / 0.10，最后是压力场景）。真实分布只有实验者知道，校准算法看不到。baseline 取 n = 100、γ = 0.05，重复 200 次；敏感性实验各 100 次。

**图 6｜200 次重复中"证书 − 真实 CVaR"的余量**：左图每次实验一个点，全部在零以上；右图是余量的分布，均值 0.0077。

![证书覆盖](docs/figures/06_certificate_coverage.png)

主结果汇总：

| 设置 | 覆盖率（目标） | 平均证书 | 平均保守度 | 最常选中的 η2 |
|---|---|---|---|---|
| Baseline (n=100, γ=0.05) | **100% (95%)** | 0.04629 | 0.00769 | 0.005 |
| 尾部严重度 ×2.5 | 100% (95%) | 0.09872 | 0.00685 | **0.02** |
| 稀有压力 (2%, −10%) | 100% (95%) | 0.09767 | 0.07872 | 0.01 |
| n = 50 → 500 | 均 100% (95%) | 0.04651 → 0.04613 | 0.00790 → 0.00754 | 0.005 |
| γ = 0.10 → 0.01 | 100% (90%→99%) | 0.04630 → 0.04636 | 0.00770 → 0.00776 | 0.005 |

与固定 η2 的对比：

| 方案 | 真实 CVaR | 平均证书 | 保守度 |
|---|---|---|---|
| **校准（自动选）** | 0.03860 | **0.04629** | **0.00769** |
| 固定 η2 = 0.01 | 0.03862 | 0.04658 | 0.00796 |
| 固定 η2 = 0.1 | 0.03858 | 0.04741 | 0.00882 |
| 固定 η2 = 1.0 | 0.03858 | 0.04757 | 0.00898 |

几种读法：

- **证书是有效的**：所有设置的覆盖率都达到 100%，高于理论下限。100% 而不是恰好 95%，是因为 Hoeffding 加并集界本身偏保守。
- **校准没有牺牲组合质量**：四种方案的真实 CVaR 几乎相同，但校准的证书最小——同样的组合，更紧的上界。
- **校准会随数据调整**：尾部严重度放大到 2.5 倍时，最常选中的 η2 从 0.005 跳到 0.02。原因是场景跨度 C₀ 变大，统计补偿项的分量上升，惩罚就需要相应放松。
- **稀有事件的代价是真实存在的**：2% 概率的 −10% 压力在 100 个样本里几乎观测不到，保守度升至 0.0787。这是有限样本的固有局限，不是方法失效。

**图 7｜η2 选择分布热力图**：尾部越重，选中的候选越往右移。

![η2 选择分布](task2_results/viz_selection_heatmap.png)

---

## 6. 论文复现

直接读取原论文代码保存的 `results.pkl`，Figure 1 与 Table 3 可以完全复现：

| 模型 | 终值 |
|---|---|
| SGLD | 21,389.07 |
| Robust SGLD η2 = 0.01 | 17,267.83 |
| Robust SGLD η2 = 0.05 | 13,379.95 |
| Robust SGLD η2 = 0.075 | 30,100.18 |
| Robust SGLD η2 = 0.1 | 22,267.14 |
| Robust SGLD η2 = 0.5 | 26,900.63 |
| Robust SGLD η2 = 1.0 | 16,290.16 |

**图 8｜复现的论文 Figure 1**

![论文 Figure 1 复现](portfolio_values_reproduced.png)

在合成数据上，通用模块与原 notebook 代码的输出**逐位一致**（`test_equivalence.py`，权重与组合价值的差为 0）。

---

## 7. 运行代码与使用自己的数据

```bash
pip install -r requirements.txt

python task1_verify.py                         # Task 1 验证（约 2 分钟）
python task2_simulation.py                     # Task 2 仿真（约 8 分钟）
python visualize_results.py                    # 由 CSV 生成 4 张结果图
python make_concept_figures.py                 # 重新生成 6 张概念图
python make_formula_images.py                  # 重新生成全部公式图片
jupyter lab Robust_SGLD_Reproduction.ipynb     # 论文复现 notebook
```

不想运行代码也没关系，所有结果图、CSV 与公式图片已随仓库附带。

使用自己的价格数据（资产数自动适配）：

```python
from robust_sgld import RollingWindowBacktester, load_yfinance, load_csv

close_df = load_yfinance(["QQQ", "TLT", "GLD"], start="2018-01-01", end="2022-01-01")
# 或：close_df = load_csv("my_prices.csv")  # 第一列日期，之后每列一个资产价格

bt = RollingWindowBacktester(
    close_df,
    n_train=52, n_test=26,   # 训练 52 周、测试 26 周
    V0=10000,                # 初始资金
    xi_range=(-0.5, 0.5),    # 收益率支撑范围
    ell=2, j=4,              # 网格精度；资产多就调小 j
    algo_params=dict(n_iter=1000, step=0.01, beta=10, delta=0.1, p=2, eta1=0.1),
    seed=5,
)
w_s, pv_s = bt.backtest_sgld(rho1=1.0, rho2=1.0)          # 经典 SGLD
w_r, pv_r = bt.backtest_robust_sgld(eta2=0.1, n_jobs=-1)   # Robust SGLD（可并行）
```

---

## 8. 常见问题

**为什么主实验用合成数据？**
验证"证书是否真的包住真实风险"必须知道真实分布；真实金融数据做不到这一点，只能用于论文复现和回测演示。

**yfinance 下载失败怎么办？**
本机 IP 曾被限流。notebook 提供 CSV 备用路径（load_csv），已测试通过；换网络或稍后重试即可。

**Robust SGLD 很慢？**
每步成本约等于"截断到 [−0.5, 0.5] 的 2⁻ʲ 网格点数"的资产数次方。论文规模（5 资产、j = 4）约 140 万点，完整重跑需数小时。资产较多时调小 j 并使用 n_jobs=-1；只复现图表可直接读 results.pkl。

**为什么 Task 2 的 η1 是 0.01，论文却是 0.1？**
在纯 CVaR 的损失尺度下，η1 = 0.1 会盖过目标函数，把权重压到接近等权，η2 校准因此失去区分度。Task 2 全程固定 η1 = 0.01，报告中有对比说明。

**为什么证书不能用优化器的目标值？**
res.fun = Φ + 正则项，约高估 0.00072；而且优化器并不保证每次精确收敛。证书必须独立地精确重算 Φ。

**为什么覆盖率是 100% 而不是恰好 95%？**
95% 是理论下限，保证"至少 95%"。浓度界本身保守，实测覆盖自然高于下限——有效但略松。

---

## 9. 文件地图

| 文件 / 目录 | 用途 |
|---|---|
| `docs/figures/` | 6 张概念示意图（make_concept_figures.py 生成） |
| `docs/formulas/` | 全部公式图片（make_formula_images.py 生成） |
| `Robust_CVaR_说明文档.txt` / `.pdf` | 本 README 的纯文本与 PDF 导出（export_readme.py 生成） |
| `export_readme.py` | 导出脚本：Markdown → TXT / PDF |
| `TASK1_TASK2_REPORT.md` | 中文总报告：推导、假设清单、结果与勘误 |
| `TASK2_CHAPTER.md` | 英文 Task 2 论文章节（4.1–4.6 及勘误附录） |
| `cvar_calib/` | Task 1/2 核心：CVaR 目标、证书、η2 校准 |
| `robust_sgld/` | 论文复现通用模块：算法、回测、数据、可视化 |
| `task1_verify.py` / `task1_results/` | Task 1 的 V1–V7 验证与结果图 |
| `task2_simulation.py` / `task2_results/` | Task 2 的 6 组仿真与全部结果 |
| `visualize_results.py` | 由 CSV 生成 4 张结果可视化图 |
| `Robust_SGLD_Reproduction.ipynb` | 论文复现 notebook |
| `results.pkl` | 原论文回测结果，用于复现图表 |
| `test_equivalence.py` / `test_csv_path.py` | 等价性与 CSV 路径端到端测试 |

---

# English Version

This project asks a simple question: **when optimising a portfolio from limited historical data, how can we avoid being fooled by the past while still producing a credible upper bound on potential losses?**

It contains two pieces of work:

- A reproduction of Neufeld et al. (2024), *Robust SGLD Algorithm for Solving Non-Convex Distributionally Robust Optimisation Problems*, rewritten as a general module that works for any number of assets and any price data;
- Tasks 1 and 2 of an MPhil project: build and validate a robust CVaR model, then derive an automatic calibration rule for the penalty parameter eta2 together with a statistically justified upper bound on population CVaR (the **risk certificate**).

No background in financial mathematics is needed. Every concept is introduced with motivation first; formulas are provided as images so that they render correctly on any platform, each followed by a plain-language explanation. For rigorous derivations see `TASK1_TASK2_REPORT.md` (Chinese) and `TASK2_CHAPTER.md` (English thesis chapter).

**Notation**: L = portfolio loss, w = weights, R = returns, tau = loss threshold (VaR), alpha = 0.9 (confidence level), epsilon = 0.01 (smoothing), eta1 = 0.01 (fixed regularisation), eta2 = robustness penalty to be calibrated, P = true distribution, P-hat = empirical distribution.

## 0. Three-minute summary

| Question | Answer | Evidence |
|---|---|---|
| What is CVaR? | The average loss in the worst 10% of cases; it cares how bad losses get, not just how often | Figure 1, Section 2.1 |
| Is the model verified? | All checks V1-V7 pass; analytic gradients accurate to ~1e-12 | `task1_results/task1_report.txt` |
| Is the certificate valid? | 100% coverage across ~1300 independent runs (targets 90-99%) | `task2_results/summary_all_settings.csv` |
| Is calibration better than fixed eta2? | Same portfolio risk, tighter certificate: 0.00769 vs 0.0080-0.0090 | Section 5 |
| Is the paper reproduced? | Figure 1 and Table 3 match exactly | Section 6 |

**Figure 1 | What CVaR measures**: loss distributions of a concentrated portfolio (left) and a diversified one (right). The orange line is VaR; the red dashed line is CVaR, the average loss beyond that threshold.

![CVaR intuition](docs/figures/01_cvar_concept.png)

## 1. Why this approach

Suppose you manage a three-asset portfolio with only 100 weeks of history. Minimising historical CVaR picks the portfolio that **looks** safest in the sample - quite possibly because it never experienced a crash. The real risk may lie outside the data.

Distributionally robust optimisation (DRO) does not trust the empirical distribution. It allows the true distribution to vary within a neighbourhood and plans for the worst case within it. The penalty parameter eta2 controls how large that neighbourhood effectively is.

The question is then how to choose eta2: too small and we pretend the data is exact; too large and the portfolio becomes uselessly conservative. Task 2 lets the data decide: quantify how far the empirical distribution can be from the truth, combine the robust score with a compensation term for that uncertainty, and pick the candidate eta2 whose upper bound is smallest.

## 2. The building blocks

### 2.1 Portfolio loss and CVaR

With weights w over d assets (each w_i >= 0, summing to 1) and weekly returns R, the portfolio loss is minus the return:

![eq 1](docs/formulas/eq01_loss.png)

For example: 60% in A and 40% in B, A down 5% and B up 2%, gives a return of -2.2%, i.e. a loss of 2.2%.

VaR only says "in 90% of cases the loss stays below some line"; CVaR asks how bad things are beyond that line. It is the average of the worst 10% losses and can be written as a minimisation (Rockafellar-Uryasev):

![eq 2](docs/formulas/eq02_cvar.png)

Here tau is the loss threshold, (L - tau)_+ keeps only the excess beyond it, and dividing by 1 - alpha turns the tail into an average. Minimising over tau places the threshold at the 90% quantile automatically - this is exactly the red dashed line in Figure 1.

Since the true distribution is unknown, the expectation is replaced by the sample average over n historical weeks:

![eq 3](docs/formulas/eq03_empirical.png)

Task 1 check V1 verifies that minimising this expression reproduces the sorted tail average to numerical precision (< 1e-6).

### 2.2 The smoothed hinge: making the loss differentiable

(z)_+ has a kink at z = 0 where no gradient exists, yet SGLD moves by gradients. We join the pieces with a parabola:

![eq 4](docs/formulas/eq04_smooth.png)

Away from the threshold nothing changes; only inside a window of width 2 epsilon does the smoothing act, costing at most epsilon/4 = 0.0025 (verified in V2). The smoothed loss is denoted U_epsilon:

![eq 5](docs/formulas/eq05_ueps.png)

A property used repeatedly later: **U_epsilon never under-estimates the true loss** - it is always on the conservative side.

**Figure 2 | Function and derivative before and after smoothing**: identical outside the window; the derivative rises smoothly from 0 to 1 inside it.

![smoothed hinge](docs/figures/02_smooth_hinge.png)

### 2.3 softmax: legal weights for free

Rather than imposing "non-negative, sum to one" as constraints, we parameterise so that they hold automatically:

![eq 6](docs/formulas/eq06_softmax.png)

The vector v is unconstrained; the exponential makes each w_i positive and dividing by the total makes them sum to one. Larger v_i means a larger position in asset i. Both L-BFGS-B and SGLD can then work in an unconstrained space.

### 2.4 The robust score and its dual

Instead of trusting the empirical distribution, take the worst expected loss over nearby distributions, penalised by distance:

![eq 7](docs/formulas/eq07_robust.png)

Here mu is a hypothetical true distribution and d_c is its optimal-transport distance from the empirical one (moving a unit of probability mass from scenario x to y costs c(x, y) = |x - y|^2). eta2 controls the penalty: small values stay close to the empirical distribution, large values are more conservative. A common directional mistake is worth noting - **as eta2 grows, the score converges to the worst-scenario loss, not back to empirical CVaR** (verified in V4).

**Figure 3 | The intuition of optimal transport**: circles and squares mark the probability masses of the true and empirical distributions; only the surplus mass needs to move, at most C_0 per unit.

![transport intuition](docs/figures/03_transport_concept.png)

Equation 7 contains a supremum over distributions and cannot be optimised directly. The paper's duality theorem rewrites it in a gradient-friendly form:

![eq 8](docs/formulas/eq08_dual.png)

Intuitively, a "freight rate" a >= 0 is introduced: moving sample R_i to a distant scenario y is charged by distance. For each sample we find the scenario maximising loss minus freight, average over samples, and optimise the rate a. The code maps any real s to a = log(cosh s), whose derivative tanh s stays within (-1, 1).

### 2.5 The full objective

The robust score is combined with a light L2 regulariser:

![eq 9](docs/formulas/eq09_objective.png)

The regulariser only stabilises v and tau numerically; eta1 is fixed at 0.01 throughout. L-BFGS-B returns the optimal (v, tau, s), hence the portfolio (w, tau).

One subtlety matters later: **J is not Phi**. J = Phi + regularisation, about 0.00072 higher in practice. The certificate in Task 2 uses Phi and must be computed separately (Section 4.4).

## 3. Task 1: validation

| Check | What is tested | Result |
|---|---|---|
| V1 | RU formula vs sorted tail average | identical (< 1e-6) |
| V2 | smoothed-hinge error bound epsilon/4 = 0.0025 | PASS |
| V3 | analytic gradients vs central differences | relative error ~1e-12 |
| V4 | Phi non-decreasing in eta2; eta2 -> 0+ gives empirical expectation, eta2 -> inf gives worst scenario | PASS |
| V5 | error of U_epsilon vs the true hinge <= epsilon/(4(1-alpha)) = 0.025 | PASS |
| V6 | empirical vs robust portfolios, in-sample and population CVaR | PASS |
| V7 | the paper's Robust SGLD (rho1=0, rho2=1) optimises the same objective | objective ratio ~1.001, PASS |

Full output: `task1_results/task1_report.txt`.

## 4. Task 2: finite-sample calibration of eta2

### 4.1 Step 1: how far can the empirical distribution be from the truth?

For any fixed event A, the empirical probability P-hat(A) is an average of n independent Bernoulli indicators, and Hoeffding's inequality bounds its deviation:

![eq 10](docs/formulas/eq10_hoeffding.png)

To control all events simultaneously (2^K subsets), a union bound yields concentration of the total-variation distance:

![eq 11](docs/formulas/eq11_tv.png)

TV can be read as "the total probability mass that would need to move". Moving each unit costs at most C_0 (the largest pairwise scenario cost), so the transport distance is at most C_0 times TV. Solving for the threshold gives the statistical foundation of the calibration (paper eqs. 5-6):

![eq 12](docs/formulas/eq12_rn.png)

In words: **with probability at least 1 - gamma, the transport distance between the empirical and true distributions is at most r_n**. More data tightens the bound; more or more extreme scenarios loosen it. This is the deliberate simplicity of a finite-support bound - it affects tightness, never validity.

### 4.2 Step 2: assemble a risk certificate

The supremum in eq. 7 ranges over all hypothetical distributions, including the true P. Substituting mu = P yields a deterministic inequality; on the concentration event, replace d_c by r_n and rearrange (paper eq. 7):

![eq 13](docs/formulas/eq13_certificate.png)

The right-hand side has two parts: **the robust score Phi computed from data**, plus **a compensation fee r_n^2/(2 eta2) for finite-sample error**. The first increases with eta2, the second decreases, typically producing a U-shape.

**Figure 4 | The two opposing forces** (schematic, with portfolio and threshold fixed)

![certificate trade-off](docs/figures/04_certificate_tradeoff.png)

The U-shape is not a general theorem: when each candidate re-optimises its portfolio, the certificate curve can be flat or non-monotone. Hence the next step uses a finite grid search rather than solving a continuous one-dimensional problem.

### 4.3 Step 3: specialise to CVaR

Section 2.2 established U_epsilon >= the true loss, so CVaR <= E_P[U_epsilon]. Substituting into eq. 13 gives the central result of this project (paper eq. 8):

![eq 14](docs/formulas/eq14_cvar_certificate.png)

In plain terms: **with probability at least 1 - gamma, the portfolio's average loss in the worst 10% of cases under the true distribution does not exceed a quantity computed entirely from the training data.**

A crucial extra property: the probabilistic event depends only on sampling, not on w, tau or eta2. The inequality therefore holds **simultaneously** for all portfolios, thresholds and candidate penalties - minimising over a grid does not break the guarantee, and no further union bound is needed.

### 4.4 Step 4: choose eta2 on a finite grid

**Figure 5 | The calibration workflow**

![calibration workflow](docs/figures/05_calibration_flow.png)

The selection rule (paper eq. 9):

![eq 15](docs/formulas/eq15_selection.png)

1. Before seeing the data, fix the candidate grid H = {0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0};
2. For each candidate, solve the objective with L-BFGS-B to obtain portfolio (w-j, tau-j);
3. Compute Phi-j **exactly** at that portfolio: the inner supremum over the finite scenario set is exact, and the outer infimum over the dual variable a is solved by a Brent one-dimensional minimisation;
4. Certificate B-j = Phi-j + r_n^2/(2 eta2-j);
5. Select the candidate with the smallest B and output the portfolio and its certificate.

The code deliberately separates "solve the portfolio" from "compute the certificate": the former uses L-BFGS-B, the latter an independent exact dual evaluation (`robust_score_exact` in `cvar_calib/core.py`), with training samples drawn from the scenario grid. This avoids confusing J with Phi and prevents an under-estimated upper bound when the optimiser has not fully converged.

## 5. Results: is the certificate valid, and does calibration help?

The experiments use a synthetic population with 3 assets and 5 discrete scenarios (probabilities 0.25 / 0.25 / 0.20 / 0.20 / 0.10, the last a stress scenario). The true distribution is known only to the experimenter, never to the calibration algorithm. Baseline: n = 100, gamma = 0.05, 200 repetitions; sensitivity settings use 100 each.

**Figure 6 | The margin "certificate minus true CVaR" over 200 runs**: left, one dot per run, all above zero; right, the margin distribution with mean 0.0077.

![certificate coverage](docs/figures/06_certificate_coverage.png)

Summary of results:

| Setting | Coverage (target) | Avg. certificate | Avg. conservatism | Modal eta2 |
|---|---|---|---|---|
| Baseline (n=100, gamma=0.05) | **100% (95%)** | 0.04629 | 0.00769 | 0.005 |
| Tail severity x2.5 | 100% (95%) | 0.09872 | 0.00685 | **0.02** |
| Rare stress (2%, -10%) | 100% (95%) | 0.09767 | 0.07872 | 0.01 |
| n = 50 -> 500 | all 100% (95%) | 0.04651 -> 0.04613 | 0.00790 -> 0.00754 | 0.005 |
| gamma = 0.10 -> 0.01 | 100% (90%->99%) | 0.04630 -> 0.04636 | 0.00770 -> 0.00776 | 0.005 |

Compared with fixed eta2:

| Scheme | True CVaR | Avg. certificate | Conservatism |
|---|---|---|---|
| **Calibrated (automatic)** | 0.03860 | **0.04629** | **0.00769** |
| Fixed eta2 = 0.01 | 0.03862 | 0.04658 | 0.00796 |
| Fixed eta2 = 0.1 | 0.03858 | 0.04741 | 0.00882 |
| Fixed eta2 = 1.0 | 0.03858 | 0.04757 | 0.00898 |

How to read these numbers:

- **The certificate is valid**: coverage is 100% in every setting, above the theoretical floor. It exceeds 95% rather than hitting it exactly because the Hoeffding-plus-union bound is conservative.
- **Calibration costs nothing in portfolio quality**: all four schemes have essentially the same true CVaR, yet the calibrated certificate is the smallest - the same portfolio with a tighter upper bound.
- **Calibration adapts to the data**: when tail severity is scaled by 2.5, the modal eta2 jumps from 0.005 to 0.02. The scenario spread C_0 grows, the statistical correction weighs more, and the penalty is automatically relaxed.
- **Rare events have a real price**: a 2% probability of a -10% shock is almost never observed in 100 samples, and conservatism rises to 0.0787. This is an inherent limitation of finite samples, not a failure of the method.

**Figure 7 | Heatmap of selected eta2**: heavier tails shift the selection to the right.

![eta2 selection heatmap](task2_results/viz_selection_heatmap.png)

## 6. Paper reproduction

Reading the original code's saved `results.pkl` reproduces Figure 1 and Table 3 exactly:

| Model | Terminal value |
|---|---|
| SGLD | 21,389.07 |
| Robust SGLD eta2 = 0.01 | 17,267.83 |
| Robust SGLD eta2 = 0.05 | 13,379.95 |
| Robust SGLD eta2 = 0.075 | 30,100.18 |
| Robust SGLD eta2 = 0.1 | 22,267.14 |
| Robust SGLD eta2 = 0.5 | 26,900.63 |
| Robust SGLD eta2 = 1.0 | 16,290.16 |

**Figure 8 | The reproduced paper Figure 1**

![reproduced Figure 1](portfolio_values_reproduced.png)

On synthetic data the generalised module matches the original notebook code **bit-for-bit** (`test_equivalence.py`: zero difference in weights and portfolio values).

## 7. Running the code and using your own data

```bash
pip install -r requirements.txt

python task1_verify.py                         # Task 1 validation (~2 min)
python task2_simulation.py                     # Task 2 simulations (~8 min)
python visualize_results.py                    # 4 result charts from the CSVs
python make_concept_figures.py                 # regenerate the 6 concept figures
python make_formula_images.py                  # regenerate all formula images
jupyter lab Robust_SGLD_Reproduction.ipynb     # paper reproduction notebook
```

If you prefer not to run anything, all result figures, CSVs and formula images are included in the repository.

Using your own price data (the number of assets adapts automatically):

```python
from robust_sgld import RollingWindowBacktester, load_yfinance, load_csv

close_df = load_yfinance(["QQQ", "TLT", "GLD"], start="2018-01-01", end="2022-01-01")
# or: close_df = load_csv("my_prices.csv")  # first column dates, then one column per asset

bt = RollingWindowBacktester(
    close_df,
    n_train=52, n_test=26,   # 52-week training, 26-week test windows
    V0=10000,                # initial capital
    xi_range=(-0.5, 0.5),    # return support
    ell=2, j=4,              # grid resolution; reduce j for many assets
    algo_params=dict(n_iter=1000, step=0.01, beta=10, delta=0.1, p=2, eta1=0.1),
    seed=5,
)
w_s, pv_s = bt.backtest_sgld(rho1=1.0, rho2=1.0)          # classical SGLD
w_r, pv_r = bt.backtest_robust_sgld(eta2=0.1, n_jobs=-1)   # Robust SGLD (parallel)
```

## 8. FAQ

**Why synthetic data for the main experiments?**
Verifying that the certificate truly covers the real risk requires knowing the true distribution, which is impossible for real financial data. Real data is used only for the paper reproduction and backtests.

**What if yfinance fails?**
The local IP was rate-limited. The notebook provides a CSV fallback (load_csv), already tested; switch networks or retry later.

**Why is Robust SGLD slow?**
Each step costs roughly (grid points after truncating the 2^-j grid to [-0.5, 0.5]) raised to the number of assets. At the paper's scale (5 assets, j = 4) that is about 1.4 million points, and a full re-run takes hours. Reduce j and use n_jobs=-1 for many assets; use results.pkl to reproduce figures directly.

**Why eta1 = 0.01 in Task 2 when the paper uses 0.1?**
On the pure-CVaR loss scale, eta1 = 0.1 overwhelms the objective and pins the weights near equal weights, destroying the discrimination of the eta2 calibration. Task 2 fixes eta1 = 0.01; the report contains the comparison.

**Why not use the optimiser's objective value for the certificate?**
res.fun = Phi + regularisation, about 0.00072 higher; and the optimiser does not guarantee exact convergence every time. The certificate must recompute Phi exactly.

**Why is coverage 100% instead of exactly 95%?**
95% is a theoretical floor - the guarantee is "at least 95%". The concentration bound is conservative, so empirical coverage sits above the floor: valid but slightly loose.

## 9. File map

| File / directory | Purpose |
|---|---|
| `docs/figures/` | 6 concept figures (make_concept_figures.py) |
| `docs/formulas/` | all formula images (make_formula_images.py) |
| `Robust_CVaR_说明文档.txt` / `.pdf` | TXT and PDF exports of this README (export_readme.py) |
| `export_readme.py` | export script: Markdown to TXT / PDF |
| `TASK1_TASK2_REPORT.md` | Chinese master report: derivations, assumptions, results, corrections |
| `TASK2_CHAPTER.md` | English Task 2 thesis chapter (Sections 4.1-4.6 plus corrections) |
| `cvar_calib/` | Tasks 1/2 core: CVaR objectives, certificate, eta2 calibration |
| `robust_sgld/` | generalised reproduction module: algorithm, backtest, data, plots |
| `task1_verify.py` / `task1_results/` | Task 1 checks V1-V7 and result figures |
| `task2_simulation.py` / `task2_results/` | Task 2's 6 experiments and all results |
| `visualize_results.py` | builds 4 result charts from the CSVs |
| `Robust_SGLD_Reproduction.ipynb` | paper reproduction notebook |
| `results.pkl` | original paper backtest results used to reproduce figures |
| `test_equivalence.py` / `test_csv_path.py` | bit-for-bit equivalence and CSV-path end-to-end tests |
