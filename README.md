# Robust CVaR 项目：从零读懂的图文指南

> 这个项目有两件事：**（1）** 复现一篇论文（Neufeld 等, 2024）的 Robust SGLD 组合优化回测；**（2）** 完成 MPhil 研究的 Task 1 和 Task 2——搭好鲁棒 CVaR 模型，并回答"训练数据有限时，惩罚参数 η2 怎么自动选，才能让真实风险有一个有统计依据的上界"。
>
> 这份 README 假设你**不懂金融数学**：每个概念先讲直觉，每个公式都附"文字版翻译"，并配示意图。想深入细节可看 `TASK1_TASK2_REPORT.md`（中文总报告）和 `TASK2_CHAPTER.md`（英文论文章节）。

---

## 目录

- [0. 5 分钟速览](#0-5-分钟速览)
- [1. 核心概念图文详解](#1-核心概念图文详解)
  - [1.1 组合损失与 CVaR：最坏 10% 平均亏多少](#11-组合损失与-cvar最坏-10-平均亏多少)
  - [1.2 为什么要把尖点磨平：平滑 hinge](#12-为什么要把尖点磨平平滑-hinge)
  - [1.3 softmax：让权重自动合法](#13-softmax让权重自动合法)
  - [1.4 鲁棒优化：不信任经验分布](#14-鲁棒优化不信任经验分布)
  - [1.5 完整的优化目标](#15-完整的优化目标)
- [2. Task 1：模型验证（V1–V7）](#2-task-1模型验证v1v7)
- [3. Task 2：η2 的有限样本校准](#3-task-2η2-的有限样本校准)
  - [3.1 第一步：量化经验分布和真实分布的距离](#31-第一步量化经验分布和真实分布的距离)
  - [3.2 第二步：造一个风险证书](#32-第二步造一个风险证书)
  - [3.3 第三步：把证书用到 CVaR 上](#33-第三步把证书用到-cvar-上)
  - [3.4 第四步：有限网格校准 η2](#34-第四步有限网格校准-η2)
  - [3.5 仿真验证：证书真的有效吗](#35-仿真验证证书真的有效吗)
- [4. 论文复现结果](#4-论文复现结果)
- [5. 动手运行与用自己的数据](#5-动手运行与用自己的数据)
- [6. 常见问题](#6-常见问题)
- [7. 文件地图](#7-文件地图)

> **符号约定**（正文中统一用普通字符书写，公式块用 LaTeX）：损失 L、组合权重 w、资产收益 R、亏损门槛 τ（tau）、置信水平 α = 0.9、平滑参数 ε = 0.01、惩罚参数 η1（正则）与 η2（鲁棒）、真实分布 P、经验分布 P̂、场景集合 Ξ。

---

## 0. 5 分钟速览

| 问题 | 答案 | 直接去看 |
|---|---|---|
| CVaR 是什么？ | 最坏的 10% 情形下的平均损失，比 VaR 更关心"亏得有多惨" | [1.1 节](#11-组合损失与-cvar最坏-10-平均亏多少) + 图 1 |
| 模型搭对了吗？ | 7 项数值验证全部 PASS，梯度误差约 1e-12 | `task1_results/task1_report.txt` |
| 证书有效吗？ | 12 组设置、约 1300 次重复，**覆盖率 100%**（目标 90–99%） | `task2_results/summary_all_settings.csv` |
| 校准比固定 η2 好吗？ | 组合风险一样，但证书更紧（0.00769 vs 0.0080–0.0090） | [3.5 节](#35-仿真验证证书真的有效吗) |
| 论文复现了吗？ | Figure 1 / Table 3 数值完全一致 | 图 8、`Robust_SGLD_Reproduction.ipynb` |

**图 1：CVaR 的直观含义——分散投资（右）比押注单一资产（左）的尾部薄得多**

![CVaR 直觉](docs/figures/01_cvar_concept.png)

---

## 1. 核心概念图文详解

### 1.1 组合损失与 CVaR：最坏 10% 平均亏多少

**是什么**：把钱按比例 w = (w₁, …, w_d) 投到 d 个资产上（每个 wᵢ ≥ 0，且加起来等于 1）。某周资产收益是 R，那么组合的**损失**定义为：

$$
L(w, R) = -w^{\top} R .
$$

> **文字版**：收益是负号时就是亏钱。比如你 60% 买 A、40% 买 B，这周 A 跌 5%、B 涨 2%，组合收益 0.6 × (−0.05) + 0.4 × 0.02 = −0.022，损失就是 2.2%。

VaR（风险价值）只回答"亏钱超过某个线的概率是多少"，CVaR 进一步回答"**一旦进入最坏的 10%，平均会亏多少**"。它有一个等价的"最小化"写法（Rockafellar–Uryasev 公式，论文式 1）：

$$
\mathrm{CVaR}_{\alpha}(L) = \min_{\tau} \; \mathrm{E}\Big[ \tau + \frac{(L - \tau)_+}{1-\alpha} \Big], \qquad (z)_+ = \max(z, 0).
$$

> **文字版（逐符号）**：τ 是"亏损门槛"（也就是 VaR）；(L − τ)₊ 表示"超过门槛的亏损，没超过就算 0"；1/(1−α) 是把尾部放大成"平均"的系数（α = 0.9 时放大 10 倍）；对所有门槛 τ 取最小，相当于让门槛自动落在 90% 分位数上，最终得到**最坏 10% 损失的平均**。图 1 里橙线是 VaR（门槛），红虚线是 CVaR（尾部平均）；分散投资让红虚线大幅左移——这就是组合分散化的价值。

经验（empirical）版本把期望换成训练样本的平均（论文式 2）：

$$
\widehat{F}_{\alpha,n}(w, \tau) = \tau + \frac{1}{n(1-\alpha)} \sum_{i=1}^{n} \Big(-w^{\top} R_i - \tau\Big)_+ .
$$

> **文字版**：我们不知道真实分布，只能用过去 n 周的数据近似平均损失。对 (w, τ) 一起最小化，就得到"经验最小-CVaR 组合"。Task 1 的 V1 验证了：这个公式算出的最小值，与"把损失排序、取最差 10% 求平均"完全一致（误差小于 1e-6）。

### 1.2 为什么要把尖点磨平：平滑 hinge

原始的 (z)₊ 在 z = 0 处有个尖角（不可导），而 SGLD 算法要靠梯度"走路"，尖角处没有方向可走。于是用分段二次函数把尖角磨平（论文式 3）：

$$
f_{\varepsilon}(z) =
\begin{cases}
0, & z < -\varepsilon \\
\dfrac{(z+\varepsilon)^2}{4\varepsilon}, & -\varepsilon \le z \le \varepsilon \\
z, & z > \varepsilon
\end{cases}
\qquad \varepsilon = 0.01 .
$$

> **文字版**：离门槛很远的地方（z < −ε 没亏损；z > ε 亏损明显）完全不变；只有在门槛附近宽度为 2ε 的小区间里，用一条光滑的抛物线把尖角接起来。代价是引入最多 ε/4 = 0.0025 的小误差（V2 验证过）。平滑后的损失记为 U_ε，它**永远不小于真实损失**——这一点是 Task 2 证书成立的关键：

$$
U_{\varepsilon}(w, \tau; r) = \tau + \frac{f_{\varepsilon}\Big(-w^{\top} r - \tau\Big)}{1-\alpha} .
$$

**图 2：平滑 hinge 的函数值与导数**（区间外与原函数重合，区间内导数从 0 平滑变到 1）

![平滑 hinge](docs/figures/02_smooth_hinge.png)

### 1.3 softmax：让权重自动合法

组合要求"权重非负、加起来等于 1"。直接优化时加约束很麻烦，于是用 softmax 把任意实数向量 v 映射成合法权重（论文式 4）：

$$
w_i(v) = \frac{e^{v_i}}{\sum_{j=1}^{d} e^{v_j}} .
$$

> **文字版**：v 可以随便取正负值；指数函数保证每个 wᵢ > 0，除以总和保证加起来等于 1。于是优化变量从"带约束的 w"变成"无约束的 v"，梯度算法可以直接用。v 叫做"log-权重"：vᵢ 越大，对应资产的占比越高。

### 1.4 鲁棒优化：不信任经验分布

只用 n 个样本估计出的分布 P̂ 可能严重失真（尤其没见过危机）。鲁棒方法不说"我相信 P̂"，而是说"**在 P̂ 附近的一堆可能分布里，按最坏情况做打算**"（论文式 5）：

$$
\Phi_{\eta_2}(h; \widehat{P}) = \sup_{\mu} \Big\{ \mathrm{E}_{\mu}[h] - \frac{d_c(\widehat{P}, \mu)^2}{2\eta_2} \Big\}.
$$

> **文字版**：μ 是"假想的真实分布"；第一项是这个假想分布下的损失；第二项惩罚它离经验分布的距离——离得越远罚得越重，惩罚力度由 η2 控制。sup 表示在所有假想分布里挑损失最大的，也就是做最坏打算。**η2 小 = 惩罚重 = 只允许小偏离（接近经验 CVaR）；η2 大 = 惩罚轻 = 考虑更极端的分布（更保守）**。注意一个常被搞错的方向：η2 趋于无穷时，收敛到的是**最坏场景损失**，而不是经验 CVaR（V4 验证过）。

这里的"距离"是**最优传输距离**（Wasserstein 距离）d_c：把概率质量从经验分布搬到假想分布，搬运 1 单位质量从场景 x 到场景 y 的代价是 c(x, y) = |x − y|²。图 3 用圆圈和方块的大小表示两个分布在每个场景上的概率质量。

**图 3：最优传输的直觉——只搬"多出来"的概率质量**

![传输距离直觉](docs/figures/03_transport_concept.png)

直接用式 (5) 很难优化，论文的对偶定理把它改写成可以算梯度的形式（论文式 6）：

$$
\Phi_{\eta_2}(U_{\varepsilon}; \widehat{P}) = \inf_{a \ge 0} \Big\{ \frac{1}{n} \sum_{i=1}^{n} \sup_{y \in \Xi} \Big[ U_{\varepsilon}(w, \tau; y) - a \, c(R_i, y) \Big] + \frac{\eta_2 a^2}{2} \Big\}.
$$

> **文字版**：不用真的遍历所有假想分布。引入一个"运费单价" a ≥ 0：假想分布想把样本 Rᵢ 搬到远处的场景 y，就按距离 c(Rᵢ, y) 收费。对每个样本，在所有场景 y 里找"损失减去运费"最大的那个（最坏场景）；对所有样本平均后，再对单价 a 取最优。末尾的 η2·a²/2 是防止 a 无限大的二次项。a 必须非负，所以代码里用 a = log(cosh s) 把任意实数 s 映射成非负数（其导数 tanh s 永远在 −1 到 1 之间，V6 验证过）。

### 1.5 完整的优化目标

最终最小化（论文式 7）：

$$
J_{\eta_2}(v, \tau, s) = \Phi_{\eta_2}(U_{\varepsilon}; \widehat{P}) + \frac{\eta_1}{2}\Big(\|v\|^2 + \tau^2\Big), \qquad \eta_1 = 0.01 .
$$

> **文字版**：第一项是"最坏情况下的损失"（鲁棒得分 Φ）；第二项是很轻的 L2 正则，防止 v、τ 跑飞导致数值不稳定。η1 在整个 Task 2 中固定不变。用 L-BFGS-B（确定性梯度优化器）求 v、τ、s 的最优值，得到组合 (w, τ)。

**关键提醒**：J **不是**证书要用的鲁棒得分 Φ！J = Φ + 正则项，实测两者相差约 0.00072。Task 2 算证书时必须**重新精确计算** Φ（见 3.4 节）。

---

## 2. Task 1：模型验证（V1–V7）

| 验证 | 一句话说明 | 结果 |
|---|---|---|
| V1 | RU 公式 vs 排序尾平均直接计算 | 完全一致（误差 < 1e-6） |
| V2 | 平滑 hinge 误差 ≤ ε/4 = 0.0025 | PASS |
| V3 | 解析梯度 vs 数值差分 | 相对误差约 1e-12 |
| V4 | η2→0⁺ 趋于经验期望；η2→∞ 趋于最坏场景；Φ 单调不减 | PASS（纠正了"大 η2 回到经验 CVaR"的误解） |
| V5 | U_ε 与真实 hinge 损失的误差 ≤ ε/(4(1−α)) = 0.025 | PASS |
| V6 | 经验组合 vs 鲁棒组合的样本内/总体 CVaR 对比 | PASS |
| V7 | 论文的 Robust SGLD（ρ1=0, ρ2=1）与本模型优化同一目标 | 目标值比约 1.001，PASS |

完整输出和两张验证图在 `task1_results/`。

---

## 3. Task 2：η2 的有限样本校准

### 3.1 第一步：量化经验分布和真实分布的距离

训练样本只有 n 个，永远只是对真实分布 P 的近似。我们先回答："P̂ 最多可能离 P 多远？"

对任意一个固定的场景集合 A（比如"所有亏钱的周"），P̂(A) 是 n 个独立伯努利变量的平均。Hoeffding 不等式说：

$$
\mathrm{P}\Big( |\widehat{P}(A) - P(A)| > t \Big) \le 2 e^{-2 n t^2}.
$$

> **文字版**：样本越多，经验频率和真实概率的偏差超过 t 的概率越小，按 exp(−2nt²) 的速度衰减。

但我们要同时对所有可能的集合 A 控制偏差，共 2^K 个子集，用并集界（把出错概率全部加起来）：

$$
\mathrm{P}\Big( \mathrm{TV}(\widehat{P}, P) > t \Big) \le 2^{K+1} e^{-2 n t^2},
$$

> **文字版**：TV（全变差距离）就是"所有事件里，经验概率与真实概率的最大差"，也等于"需要搬运的概率质量总和"。系数 2^(K+1) 是可能事件的个数（略保守）。

解出阈值，再把 TV 换成最优传输距离：搬运的总质量是 TV，每单位质量最多花 C₀ = 场景间最大代价，所以（论文式 5–6）：

$$
r_n(\gamma) = C_0 \min\Big\{ 1, \sqrt{\frac{(K+1)\log 2 + \log(1/\gamma)}{2n}} \Big\},
\qquad
\mathrm{P}\Big( d_c(\widehat{P}, P) \le r_n(\gamma) \Big) \ge 1 - \gamma .
$$

> **文字版**：至少有 1 − γ（比如 95%）的概率，经验分布和真实分布的传输距离不超过 r_n。样本量 n 越大界越紧；场景数 K 越多界越松（简单界的固有局限）；场景越极端（C₀ 大）界越松。

### 3.2 第二步：从鲁棒得分造一个风险证书

回看式 (5)：鲁棒得分在**所有**假想分布 μ 上取上确界，而真实分布 P 当然也在其中。把 μ = P 代入，就有一个永远成立的不等式：

$$
\Phi_{\eta_2}(h; \widehat{P}) \ge \mathrm{E}_P[h] - \frac{d_c(\widehat{P}, P)^2}{2\eta_2}.
$$

在上面的概率事件里，把 d_c 换成它的上界 r_n 并移项，得到**通用风险证书**（论文式 7）：

$$
\mathrm{E}_P[h] \le \Phi_{\eta_2}(h; \widehat{P}) + \frac{r_n(\gamma)^2}{2\eta_2}.
$$

> **文字版**：真实期望风险 ≤ "从训练数据算出的鲁棒得分" + "为有限样本误差付的补偿费"。补偿费 r_n²/(2η2) 随 n 增大而缩小——数据越多，证书越紧。

**图 4：两项一升一降的权衡（固定组合与阈值时的示意）**

![证书权衡](docs/figures/04_certificate_tradeoff.png)

> **文字版**：Φ 随 η2 上升（越纵容假想分布，最坏情况越差），补偿费随 η2 下降（惩罚越弱，需要补偿的"距离不确定性"越少）。两者相加通常呈 U 形。**但注意**：U 形和内部最优解不是普遍定理——固定损失函数时成立；若每个候选都重新优化组合，B(η2) 可以很平甚至非单调。所以第四步用"有限网格搜索"而不是解一维连续优化。

### 3.3 第三步：把证书用到 CVaR 上

1.2 节说过 U_ε ≥ 真实 CVaR 损失，所以 CVaR ≤ E_P[U_ε]。把它代入证书（取 h = U_ε），得到本项目最核心的结果（论文式 8）：

$$
\mathrm{CVaR}_{\alpha, P}\Big(L(w, R)\Big) \le \Phi_{\eta_2}\Big(U_{\varepsilon}(w, \tau; \cdot); \widehat{P}\Big) + \frac{r_n(\gamma)^2}{2\eta_2}.
$$

> **文字版**：真实分布下，这个组合"最坏 10% 的平均亏损"，大概率（至少 1 − γ）不会超过右边这个**完全由训练数据算出来**的数。这就是"风险证书"。

**同时有效性**：概率事件只和抽样有关，与 w、τ、η2 无关。所以上面的不等式对**所有组合、所有门槛、所有候选 η2 同时成立**——从网格里挑最小值不会破坏保证，**不需要额外加并集界**。

### 3.4 第四步：有限网格校准 η2

**图 5：校准流程**

![校准流程](docs/figures/05_calibration_flow.png)

具体步骤（论文式 9）：

1. 事先（看数据之前）定好候选网格：H = {0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0}；
2. 每个候选 η2ʲ：用 L-BFGS-B 解式 (7) 得到组合 (wʲ, τʲ)；
3. **在这个组合上精确计算** Φʲ（内层对有限场景取 sup 是精确的；外层对偶变量 a 用 Brent 一维最小化精确求解）；
4. 证书 Bʲ = Φʲ + r_n²/(2η2ʲ)；
5. 选 B 最小的那个作为 η2-hat，输出组合与证书。

> **数值完整性警告**：绝不能用优化器的返回值 res.fun 当 Φ——它是 J = Φ + 正则项，实测高估约 0.00072；而且 L-BFGS-B 也不保证每次都精确收敛。代码始终把"求组合"和"算证书"分开：前者用 L-BFGS-B，后者用独立的精确对偶求值（`cvar_calib/core.py` 里的 `robust_score_exact`），训练样本也保证落在场景网格上。

### 3.5 仿真验证：证书真的有效吗

**实验设置**：3 资产、5 个离散场景（概率 0.25 / 0.25 / 0.20 / 0.20 / 0.10，最后一个是压力场景），训练样本从中独立抽取；真实分布已知但**不告诉**校准算法。baseline n = 100、γ = 0.05、重复 200 次；敏感性实验各 100 次。指标：覆盖率（证书 ≥ 真实 CVaR 的比例）、保守度（证书 − 真实 CVaR）、最常选中的 η2。

**图 6：证书 vs 真实 CVaR（200 次重复）**

![证书覆盖](docs/figures/06_certificate_coverage.png)

> 左图：每次实验画一个点（证书减真实风险的"余量"），全部在 0 以上；右图：余量的分布，均值 0.0077。证书**有效且不过分松**。

**主结果**：

| 设置 | 覆盖率（目标） | 平均证书 | 平均保守度 | 最常选中的 η2 |
|---|---|---|---|---|
| Baseline (n=100, γ=0.05) | **100% (95%)** | 0.04629 | 0.00769 | 0.005 |
| 尾部严重度 ×2.5 | 100% (95%) | 0.09872 | 0.00685 | **0.02** |
| 稀有压力 (2%, −10%) | 100% (95%) | 0.09767 | 0.07872 | 0.01 |
| n=50 → 500 | 均 100% (95%) | 0.04651 → 0.04613 | 0.00790 → 0.00754 | 0.005 |
| γ=0.10 → 0.01 | 100% (90%→99%) | 0.04630 → 0.04636 | 0.00770 → 0.00776 | 0.005 |

**校准 vs 固定 η2**：

| 方案 | 真实 CVaR | 平均证书 | 保守度 |
|---|---|---|---|
| **校准（自动选）** | 0.03860 | **0.04629** | **0.00769** |
| 固定 η2=0.01 | 0.03862 | 0.04658 | 0.00796 |
| 固定 η2=0.1 | 0.03858 | 0.04741 | 0.00882 |
| 固定 η2=1.0 | 0.03858 | 0.04757 | 0.00898 |

> **怎么读**：四组的真实风险几乎相同（0.0386），说明校准没有牺牲组合质量；但它的证书最小——**同样的组合，更可信的上界**。尾部变重时最常选中的 η2 从 0.005 跳到 0.02：因为场景跨度 C₀ 变大，统计补偿项更重要，校准自动"放松惩罚"来平衡。稀有压力下保守度高达 0.0787：极端事件在 100 个样本里几乎看不到，有限样本界只能放宽——这是**有限样本的固有代价，不是方法缺陷**。

**图 7：η2 选择分布热力图**（尾部越重，颜色块越往右移）

![η2 选择分布](task2_results/viz_selection_heatmap.png)

---

## 4. 论文复现结果

用原论文代码保存的 `results.pkl` 直接复现 Figure 1 与 Table 3，终值与论文完全一致：

| 模型 | 终值 |
|---|---|
| SGLD | 21,389.07 |
| Robust SGLD η2=0.01 | 17,267.83 |
| Robust SGLD η2=0.05 | 13,379.95 |
| Robust SGLD η2=0.075 | 30,100.18 |
| Robust SGLD η2=0.1 | 22,267.14 |
| Robust SGLD η2=0.5 | 26,900.63 |
| Robust SGLD η2=1.0 | 16,290.16 |

**图 8：复现的论文 Figure 1**

![论文 Figure 1 复现](portfolio_values_reproduced.png)

合成数据上，我们的通用模块与原 notebook 代码输出**逐位一致**（`test_equivalence.py`，权重/组合价值差 = 0）。

---

## 5. 动手运行与用自己的数据

```bash
pip install -r requirements.txt

python task1_verify.py                         # Task 1 验证（约 2 分钟）
python task2_simulation.py                     # Task 2 仿真（约 8 分钟）
python visualize_results.py                    # 从 CSV 生成 4 张可视化图
python make_concept_figures.py                 # 重新生成本 README 的 6 张概念图
jupyter lab Robust_SGLD_Reproduction.ipynb     # 论文复现 notebook
```

不想跑代码：所有结果图和 CSV 已在 `task1_results/`、`task2_results/`、`docs/figures/`。

**用你自己的价格数据**（资产数自动适配）：

```python
from robust_sgld import RollingWindowBacktester, load_yfinance, load_csv

close_df = load_yfinance(["QQQ", "TLT", "GLD"], start="2018-01-01", end="2022-01-01")
# 或：close_df = load_csv("my_prices.csv")  # 第一列日期，后面每列一个资产价格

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

## 6. 常见问题

**Q1：为什么主实验不用真实数据？**
A：验证"证书是否真的包住真实风险"必须知道真实分布；真实金融数据的真实分布未知，只能做效果对比，不能证明统计保证。真实数据只用于论文复现与回测演示。

**Q2：yfinance 下载失败？**
A：本机 IP 曾被限流。notebook 提供了 CSV 备用路径（load_csv），已测通；换网络或稍后重试即可。

**Q3：Robust SGLD 很慢？**
A：每步成本 ≈（截断到 [−0.5, 0.5] 的 2^(−j) 网格点数）^资产数。论文规模 5 资产 × j=4 约 140 万点，完整重跑需数小时。资产多时调小 j 并用 n_jobs=-1；复现图表直接用 results.pkl。

**Q4：为什么 Task 2 的 η1=0.01，而论文是 0.1？**
A：在纯 CVaR 损失尺度下 η1=0.1 会压制目标函数，把权重锁死在等权附近，使 η2 校准失去区分度；Task 2 全程固定 η1=0.01（报告中有对比说明）。

**Q5：为什么证书不用优化器目标值？**
A：res.fun = Φ + 正则项 ≈ Φ + 0.00072；且优化器不保证每次精确收敛。证书必须精确重算 Φ（有限场景取 sup + Brent 求 inf over a）。

**Q6：为什么覆盖率是 100% 而不是恰好 95%？**
A：95% 是理论**下限**（保证至少 95% 覆盖）；Hoeffding+并集界本身保守，因此实测覆盖高于下限——说明证书有效但略松。

**Q7：怎么把这个仓库更新到 GitHub？**
A：告诉我改了什么，我会在 `C:\Users\liuke\CodeBuddy\robust-cvar-calibration` 提交并推送。

---

## 7. 文件地图

| 文件/目录 | 作用 |
|---|---|
| `docs/figures/*.png` | 本 README 的 6 张概念图（make_concept_figures.py 生成） |
| `TASK1_TASK2_REPORT.md` | **中文总报告**：推导、假设清单、结果、勘误 |
| `TASK2_CHAPTER.md` | **英文 Task 2 论文章节**（4.1–4.6 + 勘误附录） |
| `cvar_calib/` | Task 1/2 核心：CVaR 目标、证书、η2 校准 |
| `robust_sgld/` | 论文复现通用模块：算法、回测、数据、画图 |
| `task1_verify.py` / `task1_results/` | Task 1 的 V1–V7 验证与结果图 |
| `task2_simulation.py` / `task2_results/` | Task 2 的 6 组仿真与全部结果数据/图 |
| `visualize_results.py` | 从 CSV 生成 4 张结果可视化图 |
| `Robust_SGLD_Reproduction.ipynb` | 论文复现 notebook |
| `results.pkl` | 原论文回测结果（复现图表用） |
| `test_equivalence.py` / `test_csv_path.py` | 等价性与 CSV 路径端到端测试 |


---

# English Version (Full Translation)

> This repository does two things: **(1)** reproduce the numerical experiments of Neufeld et al. (2024), *Robust SGLD Algorithm for Solving Non-Convex Distributionally Robust Optimisation Problems* — rolling-window Mean-CVaR portfolio backtests (their Figure 1 and Table 3); **(2)** complete Tasks 1 and 2 of an MPhil research project: build and validate a robust CVaR model, and answer how to select the penalty parameter eta2 automatically from finite training data so that the resulting portfolio carries a statistically justified upper bound on its population CVaR.
>
> This README assumes no background in financial mathematics: every concept is explained intuitively, every formula is accompanied by a plain-language translation, and every section is illustrated.

## Contents

- [0. Five-minute summary](#0-five-minute-summary)
- [1. Core concepts, explained with pictures](#1-core-concepts-explained-with-pictures)
- [2. Task 1: model validation (V1-V7)](#2-task-1-model-validation-v1-v7)
- [3. Task 2: finite-sample calibration of eta2](#3-task-2-finite-sample-calibration-of-eta2)
- [4. Paper reproduction results](#4-paper-reproduction-results)
- [5. Running the code and using your own data](#5-running-the-code-and-using-your-own-data)
- [6. FAQ](#6-faq)
- [7. File map](#7-file-map)

**Notation**: L = portfolio loss, w = portfolio weights, R = asset returns, tau = loss threshold, alpha = 0.9 (confidence level), epsilon = 0.01 (smoothing), eta1 = regularisation (fixed 0.01), eta2 = robustness penalty (calibrated), P = true distribution, P-hat = empirical distribution, Xi = scenario set.

## 0. Five-minute summary

| Question | Answer | Where to look |
|---|---|---|
| Reproduce the paper? | Yes - Table 3 terminal values match exactly | `portfolio_values_reproduced.png`, notebook |
| Is the model verified? | Yes - all 7 checks pass, gradient error ~1e-12 | `task1_results/task1_report.txt` |
| Is the risk certificate valid? | Yes - 100% coverage across ~1300 runs (target 90-99%) | `task2_results/summary_all_settings.csv` |
| Is calibration better than fixed eta2? | Same portfolio quality, tighter certificate (0.00769 vs 0.0080-0.0090) | Section 3.5 below |
| Does eta2 adapt to the data? | Yes - heavier tails shift the modal choice from 0.005 to 0.02 | `task2_results/viz_selection_heatmap.png` |

**Figure 1: what CVaR means - diversified portfolios (right) have much thinner tails than concentrated ones (left)**

![CVaR intuition](docs/figures/01_cvar_concept.png)

## 1. Core concepts, explained with pictures

### 1.1 Portfolio loss and CVaR: the average loss in the worst 10%

Invest fractions w = (w_1, ..., w_d) into d assets (each w_i >= 0, summing to 1). If returns over a week are R, the portfolio **loss** is

$$
L(w, R) = -w^{\top} R .
$$

> **Plain words**: a negative return is money lost. If you hold 60% in A and 40% in B, A drops 5% and B rises 2%, the portfolio return is 0.6 x (-0.05) + 0.4 x 0.02 = -0.022, i.e. a loss of 2.2%.

VaR only says "with 90% probability the loss stays below some line". CVaR answers "**given that we are in the worst 10%, what is the average loss?**". Its Rockafellar-Uryasev form (paper eq. 1):

$$
\mathrm{CVaR}_{\alpha}(L) = \min_{\tau} \; \mathrm{E}\Big[ \tau + \frac{(L - \tau)_+}{1-\alpha} \Big], \qquad (z)_+ = \max(z, 0).
$$

> **Plain words, symbol by symbol**: tau is a loss threshold (this is VaR); (L - tau)_+ is the loss exceeding the threshold (zero otherwise); 1/(1-alpha) rescales the tail into an average (alpha = 0.9 scales by 10); minimising over tau places the threshold at the 90% quantile automatically, yielding the **average of the worst 10% losses**. In Figure 1 the orange line is VaR (the threshold) and the red dashed line is CVaR (the tail average); diversification moves the red line far to the left.

The empirical version replaces the expectation with the sample average (paper eq. 2):

$$
\widehat{F}_{\alpha,n}(w, \tau) = \tau + \frac{1}{n(1-\alpha)} \sum_{i=1}^{n} \Big(-w^{\top} R_i - \tau\Big)_+ .
$$

> **Plain words**: we do not know the true distribution, so we approximate with n historical weeks. Minimising over (w, tau) gives the empirical minimum-CVaR portfolio. Task 1 check V1 verifies this equals the sorted tail average to numerical precision (< 1e-6).

### 1.2 Why we smooth the kink: the smoothed hinge

The raw (z)_+ has a kink at z = 0 (not differentiable), and SGLD walks by gradients - at a kink there is no direction. We smooth it with a piecewise-quadratic function (paper eq. 3):

$$
f_{\varepsilon}(z) =
\begin{cases}
0, & z < -\varepsilon \\
\dfrac{(z+\varepsilon)^2}{4\varepsilon}, & -\varepsilon \le z \le \varepsilon \\
z, & z > \varepsilon
\end{cases}
\qquad \varepsilon = 0.01 .
$$

> **Plain words**: far from the threshold nothing changes; only within a 2-epsilon window around zero a smooth parabola joins the pieces. The price is at most epsilon/4 = 0.0025 extra (verified in V2). The smoothed loss U_epsilon **never under-estimates the true loss** - this property underpins the Task 2 certificate:

$$
U_{\varepsilon}(w, \tau; r) = \tau + \frac{f_{\varepsilon}\Big(-w^{\top} r - \tau\Big)}{1-\alpha} .
$$

**Figure 2: values and derivatives of the smoothed hinge** (identical outside the window; derivative rises smoothly from 0 to 1)

![smoothed hinge](docs/figures/02_smooth_hinge.png)

### 1.3 softmax: legal weights for free

Long-only fully-invested portfolios require w_i >= 0 and sum = 1. softmax maps any unconstrained vector v to legal weights (paper eq. 4):

$$
w_i(v) = \frac{e^{v_i}}{\sum_{j=1}^{d} e^{v_j}} .
$$

> **Plain words**: v can be anything; the exponential guarantees positivity and dividing by the sum guarantees the total is 1. Gradient algorithms can now run unconstrained. Larger v_i means a larger position in asset i.

### 1.4 Robust optimisation: distrusting the empirical distribution

n samples give only an approximation P-hat of the truth (especially if no crisis was observed). Robust optimisation instead says: "**among all distributions near P-hat, prepare for the worst one**" (paper eq. 5):

$$
\Phi_{\eta_2}(h; \widehat{P}) = \sup_{\mu} \Big\{ \mathrm{E}_{\mu}[h] - \frac{d_c(\widehat{P}, \mu)^2}{2\eta_2} \Big\}.
$$

> **Plain words**: mu is a hypothetical true distribution; the first term is the loss under it; the second penalises distance from the empirical distribution, with strength controlled by eta2. sup picks the worst hypothetical. **Small eta2 = strong penalty = close to empirical CVaR; large eta2 = weak penalty = more conservative**. Note the often-misquoted direction: as eta2 grows the score converges to the **worst-scenario loss**, not back to empirical CVaR (verified in V4).

The distance is the optimal transport (Wasserstein) distance d_c with cost c(x, y) = |x - y|^2: moving one unit of probability mass from scenario x to y costs c(x, y). Figure 3 draws the two distributions as circles/squares sized by probability mass.

**Figure 3: the intuition of optimal transport - only move the surplus mass**

![transport intuition](docs/figures/03_transport_concept.png)

Optimising (5) directly is hard; the paper's duality theorem rewrites it in a gradient-friendly form (paper eq. 6):

$$
\Phi_{\eta_2}(U_{\varepsilon}; \widehat{P}) = \inf_{a \ge 0} \Big\{ \frac{1}{n} \sum_{i=1}^{n} \sup_{y \in \Xi} \Big[ U_{\varepsilon}(w, \tau; y) - a \, c(R_i, y) \Big] + \frac{\eta_2 a^2}{2} \Big\}.
$$

> **Plain words**: no need to visit every hypothetical distribution. Introduce a "freight rate" a >= 0: moving sample R_i to a distant scenario y is charged c(R_i, y). For each sample, find the worst scenario net of freight; average over samples; then optimise the rate a. The final eta2 a^2 / 2 keeps a finite. Since a must be non-negative, the code maps any real s to a = log(cosh s) (its derivative tanh s stays in (-1, 1), checked in V6).

### 1.5 The full objective

We minimise (paper eq. 7):

$$
J_{\eta_2}(v, \tau, s) = \Phi_{\eta_2}(U_{\varepsilon}; \widehat{P}) + \frac{\eta_1}{2}\Big(\|v\|^2 + \tau^2\Big), \qquad \eta_1 = 0.01 .
$$

> **Plain words**: the first term is the worst-case loss (the robust score Phi); the second is a light L2 regulariser for numerical stability. eta1 stays fixed throughout Task 2. L-BFGS-B (a deterministic gradient optimiser) solves for v, tau, s, giving the portfolio (w, tau).

**Key reminder**: J is **not** the certificate quantity Phi! J = Phi + regularisation, about 0.00072 higher in practice. Task 2 always recomputes Phi exactly (see Section 3.4).

## 2. Task 1: model validation (V1-V7)

| Check | One-line description | Result |
|---|---|---|
| V1 | RU formula vs sorted tail average | identical (< 1e-6) |
| V2 | smoothed-hinge error <= epsilon/4 = 0.0025 | PASS |
| V3 | analytic gradients vs finite differences | relative error ~1e-12 |
| V4 | eta2 -> 0+ gives empirical expectation; eta2 -> inf gives worst scenario; Phi non-decreasing | PASS |
| V5 | error of U_epsilon vs true hinge loss <= epsilon/(4(1-alpha)) = 0.025 | PASS |
| V6 | empirical vs robust portfolios, in-sample and population CVaR | PASS |
| V7 | paper's Robust SGLD (rho1=0, rho2=1) optimises the same objective | objective ratio ~1.001, PASS |

Full output and two validation figures are in `task1_results/`.

## 3. Task 2: finite-sample calibration of eta2

### 3.1 Step 1: quantify how far the empirical distribution can be from the truth

For any fixed scenario set A, P-hat(A) is an average of n independent Bernoulli indicators. Hoeffding's inequality:

$$
\mathrm{P}\Big( |\widehat{P}(A) - P(A)| > t \Big) \le 2 e^{-2 n t^2}.
$$

> **Plain words**: the more samples, the smaller the deviation, decaying like exp(-2 n t^2).

A union bound over all 2^K subsets gives the total-variation (TV) concentration:

$$
\mathrm{P}\Big( \mathrm{TV}(\widehat{P}, P) > t \Big) \le 2^{K+1} e^{-2 n t^2},
$$

> **Plain words**: TV is the largest gap between empirical and true probabilities over all events, and equals the total probability mass that would need to move. The factor 2^(K+1) counts the events (slightly conservative).

Solving for the threshold and converting TV to transport distance (move only the mismatched mass, at most C_0 per unit), we get (paper eqs. 5-6):

$$
r_n(\gamma) = C_0 \min\Big\{ 1, \sqrt{\frac{(K+1)\log 2 + \log(1/\gamma)}{2n}} \Big\},
\quad
\mathrm{P}\Big( d_c(\widehat{P}, P) \le r_n(\gamma) \Big) \ge 1 - \gamma .
$$

> **Plain words**: with probability at least 1 - gamma (e.g. 95%), the transport distance between the empirical and true distributions is at most r_n. Larger n tightens it; more scenarios K loosen it (a deliberately simple bound); more extreme scenarios (bigger C_0) loosen it.

### 3.2 Step 2: build a population-risk certificate

The robust score (5) takes a supremum over ALL hypothetical distributions, so plugging in mu = P gives a deterministic inequality. On the concentration event, replace d_c by r_n and rearrange (paper eq. 7):

$$
\mathrm{E}_P[h] \le \Phi_{\eta_2}(h; \widehat{P}) + \frac{r_n(\gamma)^2}{2\eta_2}.
$$

> **Plain words**: the true expected risk is at most "the robust score computed from the training data" + "a compensation fee for finite-sample error". The fee shrinks as n grows.

**Figure 4: one term rises, the other falls (schematic, fixed portfolio and threshold)**

![certificate trade-off](docs/figures/04_certificate_tradeoff.png)

> **Plain words**: Phi increases in eta2 (a weaker penalty admits worse hypothetical distributions); the compensation decreases in eta2. Their sum is typically U-shaped. **Caveat**: the U-shape and an interior minimiser are not guaranteed in general - when the portfolio is re-optimised for each candidate, B(eta2) can be flat or non-monotone. Hence Step 4 uses a finite grid search rather than solving a continuous 1-D problem.

### 3.3 Step 3: specialise the certificate to CVaR

Since U_epsilon >= the true CVaR hinge loss, CVaR <= E_P[U_epsilon]. Substituting h = U_epsilon into the certificate yields the central result (paper eq. 8):

$$
\mathrm{CVaR}_{\alpha, P}\Big(L(w, R)\Big) \le \Phi_{\eta_2}\Big(U_{\varepsilon}(w, \tau; \cdot); \widehat{P}\Big) + \frac{r_n(\gamma)^2}{2\eta_2}.
$$

> **Plain words**: with probability at least 1 - gamma, the portfolio's true worst-10% average loss does not exceed a number computed entirely from the training data. That number is the **risk certificate**.

**Simultaneous validity**: the concentration event depends only on sampling - not on w, tau or eta2. So the inequality holds simultaneously for all portfolios, all thresholds and all candidate penalties - picking the minimum over a grid does not destroy the guarantee, and **no extra union bound is needed**.

### 3.4 Step 4: finite-grid calibration of eta2

**Figure 5: the calibration workflow**

![calibration workflow](docs/figures/05_calibration_flow.png)

Procedure (paper eq. 9):

1. Prespecify (before seeing data) the grid H = {0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0};
2. For each candidate eta2-j: solve (7) with L-BFGS-B to get portfolio (w-j, tau-j);
3. Compute the **exact** robust score Phi-j at that portfolio (inner sup over the finite scenario set is exact; outer infimum over the dual variable a via a Brent 1-D minimisation);
4. Certificate B-j = Phi-j + r_n^2 / (2 eta2-j);
5. Select the eta2 with the smallest B; output the portfolio and its certificate.

> **Numerical integrity warning**: never use the solver's returned value res.fun as Phi - it equals J = Phi + regularisation, about 0.00072 higher in practice. The code always separates "solve the portfolio" (L-BFGS-B) from "compute the certificate" (independent exact dual evaluation, `robust_score_exact` in `cvar_calib/core.py`), with training samples drawn from the scenario grid.

### 3.5 Simulation validation: does the certificate actually work?

**Setup**: 3 assets, 5 discrete scenarios (probabilities 0.25 / 0.25 / 0.20 / 0.20 / 0.10, the last one a stress scenario). Training samples are drawn i.i.d.; the true distribution is known to the experimenter but **never used** by the calibration algorithm. Baseline n = 100, gamma = 0.05, 200 repetitions; sensitivity runs use 100 each. Metrics: coverage (fraction of runs where the certificate >= true CVaR), conservatism (certificate minus true CVaR), and the modal selected eta2.

**Figure 6: certificates vs true CVaR (200 runs)**

![certificate coverage](docs/figures/06_certificate_coverage.png)

> Left: each dot is one run's "margin" (certificate minus true CVaR) - all above zero; right: the margin distribution, mean 0.0077. The certificate is **valid and not overly loose**.

**Main results**:

| Setting | Coverage (target) | Avg. certificate | Avg. conservatism | Modal eta2 |
|---|---|---|---|---|
| Baseline (n=100, gamma=0.05) | **100% (95%)** | 0.04629 | 0.00769 | 0.005 |
| Tail severity x2.5 | 100% (95%) | 0.09872 | 0.00685 | **0.02** |
| Rare stress (2%, -10%) | 100% (95%) | 0.09767 | 0.07872 | 0.01 |
| n = 50 -> 500 | all 100% (95%) | 0.04651 -> 0.04613 | 0.00790 -> 0.00754 | 0.005 |
| gamma = 0.10 -> 0.01 | 100% (90%->99%) | 0.04630 -> 0.04636 | 0.00770 -> 0.00776 | 0.005 |

**Calibrated vs fixed eta2**:

| Scheme | True CVaR | Avg. certificate | Conservatism |
|---|---|---|---|
| **Calibrated (automatic)** | 0.03860 | **0.04629** | **0.00769** |
| Fixed eta2 = 0.01 | 0.03862 | 0.04658 | 0.00796 |
| Fixed eta2 = 0.1 | 0.03858 | 0.04741 | 0.00882 |
| Fixed eta2 = 1.0 | 0.03858 | 0.04757 | 0.00898 |

> **How to read**: all four schemes achieve the same portfolio risk (0.0386), but the calibrated certificate is the tightest - **the same portfolio, a more credible upper bound**. When tails become heavier the modal eta2 jumps from 0.005 to 0.02: the scenario spread C_0 grows, the statistical correction matters more, and the calibration automatically relaxes the penalty. Under rare stress the conservatism rises to 0.0787: the extreme event is almost never seen in 100 samples, so a finite-sample bound must widen - the inherent price of finite samples, not a flaw of the method.

**Figure 7: heatmap of selected eta2** (heavier tails shift mass to the right)

![eta2 selection heatmap](task2_results/viz_selection_heatmap.png)

## 4. Paper reproduction results

Using the original code's saved `results.pkl`, Figure 1 and Table 3 are reproduced exactly:

| Model | Terminal value |
|---|---|
| SGLD | 21,389.07 |
| Robust SGLD eta2=0.01 | 17,267.83 |
| Robust SGLD eta2=0.05 | 13,379.95 |
| Robust SGLD eta2=0.075 | 30,100.18 |
| Robust SGLD eta2=0.1 | 22,267.14 |
| Robust SGLD eta2=0.5 | 26,900.63 |
| Robust SGLD eta2=1.0 | 16,290.16 |

**Figure 8: reproduced paper Figure 1**

![reproduced Figure 1](portfolio_values_reproduced.png)

On synthetic data our generalised module reproduces the original notebook code **bit-for-bit** (`test_equivalence.py`; weight/value difference = 0).

## 5. Running the code and using your own data

```bash
pip install -r requirements.txt

python task1_verify.py                         # Task 1 validation (~2 min)
python task2_simulation.py                     # Task 2 simulations (~8 min)
python visualize_results.py                    # 4 result charts from the CSVs
python make_concept_figures.py                 # regenerate the 6 concept figures
jupyter lab Robust_SGLD_Reproduction.ipynb     # paper reproduction notebook
```

If you prefer not to run anything: all result figures and CSVs are in `task1_results/`, `task2_results/`, `docs/figures/`.

**Use your own price data** (the number of assets adapts automatically):

```python
from robust_sgld import RollingWindowBacktester, load_yfinance, load_csv

close_df = load_yfinance(["QQQ", "TLT", "GLD"], start="2018-01-01", end="2022-01-01")
# or: close_df = load_csv("my_prices.csv")  # first column dates, one column per asset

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

## 6. FAQ

**Q1: why synthetic data for the main experiments?**
A: Verifying "does the certificate truly cover the true risk" requires knowing the true distribution; for real financial data it is unknown, so real data is only used for paper reproduction and backtests.

**Q2: yfinance fails?**
A: The local IP was rate-limited. The notebook offers a CSV fallback (load_csv), already tested; retry later or switch networks.

**Q3: Robust SGLD is slow?**
A: Cost per step ~ (grid points after truncating 2^-j grid to [-0.5, 0.5])^assets. The paper's scale (5 assets, j=4) is ~1.4M points; a full re-run takes hours. Reduce j and use n_jobs=-1 for many assets; use results.pkl to reproduce figures directly.

**Q4: why eta1 = 0.01 in Task 2 while the paper uses 0.1?**
A: On the pure-CVaR loss scale, eta1 = 0.1 dominates the objective and pins weights near equal weights, destroying the discrimination of the eta2 calibration. Task 2 fixes eta1 = 0.01 (see the report).

**Q5: why not use the solver value for the certificate?**
A: res.fun = Phi + regularisation (~ Phi + 0.00072), and the optimiser does not guarantee exact convergence every time. The certificate must recompute Phi exactly (finite sup + Brent inf over a).

**Q6: why is coverage 100% rather than exactly 95%?**
A: 95% is a theoretical **floor** (the guarantee is "at least 95%"); the Hoeffding + union bound is conservative, so empirical coverage exceeds the floor - valid but slightly loose.

## 7. File map

| File / directory | Purpose |
|---|---|
| `docs/figures/*.png` | the 6 concept figures in this README (generated by make_concept_figures.py) |
| `TASK1_TASK2_REPORT.md` | Chinese master report: derivations, assumption checklist, results, corrections |
| `TASK2_CHAPTER.md` | English thesis chapter for Task 2 (Sections 4.1-4.6 + corrections appendix) |
| `cvar_calib/` | Tasks 1/2 core: CVaR objectives, certificate, eta2 calibration |
| `robust_sgld/` | generalised reproduction module: algorithm, backtest, data, plotting |
| `task1_verify.py` / `task1_results/` | Task 1 checks V1-V7 and result figures |
| `task2_simulation.py` / `task2_results/` | Task 2's 6 experiments and all result data/figures |
| `visualize_results.py` | builds 4 result charts from the CSVs |
| `Robust_SGLD_Reproduction.ipynb` | paper reproduction notebook |
| `results.pkl` | original paper backtest results (used to reproduce figures) |
| `test_equivalence.py` / `test_csv_path.py` | bit-for-bit equivalence and CSV-path end-to-end tests |
