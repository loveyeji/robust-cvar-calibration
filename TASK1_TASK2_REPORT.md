# Task 1 & Task 2 完成报告

**项目**：Finite-Sample Calibration of the Penalty Parameter in Robust CVaR Optimization
**源论文**：Neufeld, Ng Cheng En & Zhang, *Robust SGLD Algorithm for Solving Non-Convex Distributionally Robust Optimisation Problems* (arXiv:2403.09532)
**代码**：`cvar_calib/` 包 + `task1_verify.py` + `task2_simulation.py`
**结果**：`task1_results/`、`task2_results/`

---

## Task 1：鲁棒 CVaR 模型的搭建与验证

### 1.1 实现的模型

记号与源论文一致：损失 $L(w,R)=-w^\top R$；置信水平 $\alpha=0.9$（尾部占比 $1-\alpha$）。

**(a) 经验 CVaR 目标（计划式 (2)，Rockafellar–Uryasev）**

$$\hat F_{\alpha,n}(w,\tau)=\tau+\frac{1}{n(1-\alpha)}\sum_{i=1}^n(-w^\top R_i-\tau)_+$$

实现于 `cvar_calib.core.empirical_cvar_value / empirical_cvar_obj`（含解析梯度）。

**(b) 分段二次平滑 hinge（计划式 (4)，论文式 (21)）**

$$f_\varepsilon(z)=\begin{cases}0,& z<-\varepsilon\\ \dfrac{(z+\varepsilon)^2}{4\varepsilon},&-\varepsilon\le z\le\varepsilon\\ z,& z>\varepsilon\end{cases},\qquad
U_\varepsilon(w,\tau;r)=\tau+\frac{f_\varepsilon(-w^\top r-\tau)}{1-\alpha}$$

**(c) softmax 参数化**：$w=\mathrm{softmax}(v)$，$v\in\mathbb R^d$ 无约束，自动满足多头全额投资约束。

**(d) 惩罚型鲁棒目标（对偶形式，计划式 (3) 与 A.2）**

$$\Phi_{\eta_2}(U_\varepsilon;\hat P_n)=\inf_{a\ge0}\Big\{\frac1n\sum_{i=1}^n\sup_{y\in\Xi}\big[U_\varepsilon(w,\tau;y)-a\,c(R_i,y)\big]+\frac{\eta_2a^2}{2}\Big\},\qquad c(x,y)=|x-y|^p$$

传输成本 $c(x,y)=|x-y|^p$ 直接取自源论文（$p=2$）。无约束化 $a=\iota(s)=\log\cosh s$。正则化目标

$$J_{\eta_2}(v,\tau,s)=\Phi_{\eta_2}(U_\varepsilon;\hat P_n)+\frac{\eta_1}{2}(|v|^2+\tau^2),\qquad \eta_1=0.01\ \text{(全程固定)}$$

实现于 `robust_score_and_grad`（含完整解析梯度）与 `robust_score_exact`（固定 $(w,\tau)$ 后对 $a$ 做一维精确最小化——这是证书所需的**精确/上界**求值，见 §2.4）。

**对偶形式的来源（简短推导）**：$\Phi_{\eta_2}=\sup_\mu\{\mathbb E_\mu[h]-d_c(\hat P_n,\mu)^2/(2\eta_2)\}$。将 $d_c^2/(2\eta_2)=\sup_{a\ge0}\{a\,d_c-\eta_2a^2/2\}$（$x^2/(2\eta_2)$ 的共轭）代入，交换 $\sup_\mu$ 与 $\sup_a$，再对内层 $\sup_\mu\{\mathbb E_\mu[h(y)]-a\,d_c(\hat P_n,\mu)\}$ 用最优传输对偶（对有限支撑 $\Xi$ 即线性规划对偶），得到 $\inf_{a\ge0}\mathbb E_{\hat P_n}[\sup_y(h(y)-a\,c(x,y))]+\eta_2a^2/2$。强对偶所需条件（紧支撑、连续成本、 minimax 条件）即源论文 [13] 之假设；有限支撑下无技术障碍。**注意**：完整推导依赖论文的对偶定理而非纯代数，引用时须说明。

### 1.2 验证结果（task1_verify.py，全部通过）

| 检查 | 内容 | 结果 |
|---|---|---|
| V1 | 经验 CVaR 目标 vs 排序尾平均直接计算；RU 公式对 $\tau$ 取最小化后与尾平均重合（$\tau^*$ 即 $10\%$ 经验分位数） | PASS（误差 < 1e-6） |
| V2 | $0\le f_\varepsilon(z)-(z)_+\le\varepsilon/4$ 数值验证（max error = ε/4 = 0.0025） | PASS |
| V3 | 解析梯度 vs 中心差分（经验目标与鲁棒目标） | PASS（相对误差 ~1e-12） |
| V4 | $\eta_2\to0^+$：$\Phi\to\mathbb E_{\hat P_n}[U_\varepsilon]$；$\eta_2\to\infty$：$\Phi\to\sup_y U_\varepsilon$（最坏情景）；$\Phi$ 对 $\eta_2$ 单调不减 | PASS |
| V5 | $\lvert U_\varepsilon-h_\alpha\rvert\le\varepsilon/(4(1-\alpha))$ | PASS |
| V6 | 经验 vs 鲁棒 CVaR 组合数值对比（固定 $\eta_2\in\{0.01,\dots,1\}$） | 见表 |
| V7 | 与源论文 robust SGLD 兼容：$\rho_1=0,\rho_2=1$ 时论文的 $U_\varepsilon$ 即纯 CVaR 损失，同一 SGLD 代码可直接求解本问题；SGLD 解对 $(\tau,s)$ 子问题取最优后目标值 ≈ L-BFGS 参考解 | PASS |

**V4 的重要澄清**：鲁棒得分**不会**在 $\eta_2$ 很大时退化为经验 CVaR——它收敛到最坏情景损失 $\sup_y U_\varepsilon$；退化为 $\mathbb E_{\hat P_n}[U_\varepsilon]$ 的方向是 $\eta_2\to0^+$。$\Phi$ 对固定损失函数关于 $\eta_2$ 单调不减（计划 B.4），数值单调性已验证。

### 1.3 鲁棒 SGLD 假设核对清单（计划 A.4）

| 假设 | 状态 | 验证依据 |
|---|---|---|
| A1 紧支撑 | ✅ | 主实验 $\Xi=\Xi_0$ 为有限场景集（紧）；SGLD 实验用论文的二进网格 $\Xi\cap K_m$，直径 ≈ 0.387 |
| A2 可微性 | ✅ | $f_\varepsilon$ 为 $C^1$ 分段二次函数；softmax 光滑；数值梯度检查误差 ~1e-12 |
| A3 梯度有界 + Lipschitz | ✅ | $\lvert f_\varepsilon'\rvert\le1$，$\mathrm{Lip}(f_\varepsilon')=1/(2\varepsilon)=50$；$\lVert D\,\mathrm{softmax}\rVert\le1$；$\lVert\nabla_wU\rVert\le\max\lvert y\rvert/(1-\alpha)$；随机 $\theta$ 抽样数值验证梯度有限。**注意**：Lipschitz 常数 $1/(2\varepsilon)$ 随 $\varepsilon\to0$ 发散，是选择 $\varepsilon=0.01$ 的约束条件 |
| A4 关于 $x$ 的 Lipschitz 性 | ✅ | $\lvert U(w,\tau;y_1)-U(w,\tau;y_2)\rvert\le\lvert w\rvert\lvert y_1-y_2\rvert/(1-\alpha)$，$\lvert w\rvert=1$ |
| A5 $\iota$ 的耗散性 | ✅ | $\iota(s)=\log\cosh s$、$\iota'=\tanh s\in(-1,1)$，经典结论 |
| 数据假设 | ✅ | 仿真训练样本 iid 抽自已知有限分布 P（Hoeffding+并集界所需的独立性） |

### 1.4 V6 数值对比（η₁=0.01，训练样本 n=200 抽自 P）

见 `task1_results/task1_report.txt`。要点：鲁棒组合对 $\eta_2$ 的敏感度温和（重优化补偿），经验组合与鲁棒组合在训练 CVaR 与总体 CVaR 上的差异均按预期随 $\eta_2$ 变化。

---

## Task 2：η₂ 的有限样本校准

### 2.1 有限支撑浓度界（计划 B.1–B.2，式 (5)–(6)）

真实分布支撑在 $\Xi_0=\{x_1,\dots,x_K\}$，$C_0=\max_{x,y\in\Xi_0}c(x,y)$。推导链：

1. **Hoeffding**：固定 $A\subseteq\Xi_0$，指示变量独立，$\Pr[|\hat P_n(A)-P(A)|>t]\le2e^{-2nt^2}$；
2. **并集界**（$2^K$ 个子集）：$\Pr[\mathrm{TV}(\hat P_n,P)>t]\le2^{K+1}e^{-2nt^2}$；
3. 解出 $t_n(\gamma)=\min\{1,\sqrt{((K+1)\log2+\log(1/\gamma))/(2n)}\}$；
4. **传输 ≤ 最大单步成本 × TV**（只移动不匹配的质量）：$d_c(\hat P_n,P)\le C_0\,\mathrm{TV}(\hat P_n,P)$。

$$\boxed{\ r_n(\gamma)=C_0\min\Big\{1,\sqrt{\tfrac{(K+1)\log2+\log(1/\gamma)}{2n}}\Big\},\quad \Pr[d_c(\hat P_n,P)\le r_n(\gamma)]\ge1-\gamma\ }$$

实现：`stats.concentration_bound`。**已知局限**：并集界对 $K$ 指数级保守，报告中如实呈现（计划 4.3 要求）。

### 2.2 总体风险证书（计划式 (7)）

真实分布 P 包含在 $\Phi_{\eta_2}$ 的上确界中：$\Phi_{\eta_2}\ge\mathbb E_P[h]-d_c(\hat P_n,P)^2/(2\eta_2)$。在浓度事件上重排即得
$$\mathbb E_P[h(X)]\le\Phi_{\eta_2}(h;\hat P_n)+\frac{r_n(\gamma)^2}{2\eta_2}\quad\text{(概率}\ge1-\gamma\text{)}$$

### 2.3 CVaR 专属证书（计划式 (8)）

$U_\varepsilon\ge h_\alpha$ 处处成立（计划 A.1），故 $\mathrm{CVaR}_{\alpha,P}(L(w,R))\le\mathbb E_P[U_\varepsilon(w,\tau;R)]$，与 (7) 结合：
$$\mathrm{CVaR}_{\alpha,P}(L(w,R))\le\Phi_{\eta_2}(U_\varepsilon(w,\tau;\cdot);\hat P_n)+\frac{r_n(\gamma)^2}{2\eta_2}$$

### 2.4 数值有效性关键点（计划 4.6「Important numerical point」）

证书要求 $\Phi$ 的求值是**精确或 certified 上界**。本实现的做法：

- 支撑集取 $\Xi:=\Xi_0$（有限场景集，与主实验「bounded finite-support data」一致），内层 $\sup_y$ 在 $\Xi_0$ 上**精确**取得；
- 对偶变量 $a$ 通过一维精确最小化（Brent 法，`robust_score_exact`）求得 $\inf_a$——对偶等式在有限支撑下精确成立，因此 $\Phi$ 的求值无下偏风险；
- 训练样本抽自 $\Xi_0$（落在网格上），保证 $\hat P_n\in\mathcal P(\Xi)$，对偶对 $\mu=\hat P_n$ 可行。

### 2.5 有限网格选择规则（计划式 (9)）及其有效性

预指定 $\mathcal H=\{0.005,0.01,0.02,0.05,0.1,0.2,0.5,1.0,2.0\}$，对每个候选求解鲁棒 CVaR、计算精确 $\Phi$、加修正项得 $B_j$，选 $\hat\eta_2=\arg\min_j B_j$。**有效性**（计划 B.5）：浓度事件 $\{d_c\le r_n\gamma\}$ 不依赖所选候选与组合；在该单一事件上证书对所有候选与所有决策同时成立，因此网格选择无需额外统计并集界。

**权衡结构**（计划 B.4）：固定损失函数时 $\Phi$ 对 $\eta_2$ 单调不减、$r_n^2/(2\eta_2)$ 递减，$B(\eta_2)$ 无一般凸性/唯一最小值保证——故用预指定有限网格。组合实验中每个候选重新优化，$\Phi$ 跨候选不必单调（数值上可观察到）。

### 2.6 仿真设计与结果（task2_simulation.py）

按计划 §6 设置六组实验（每组重复独立抽样）：

1. **Baseline**（5 场景 × 3 资产，n=100，γ=0.05，200 次）；
2. **样本量变化** n ∈ {50,100,200,500}；
3. **尾部严重度变化** severity ∈ {1.0,1.5,2.5}（固定场景、放大不利情景）；
4. **稀有压力混合**（2% 概率、−10% 损失情景）；
5. **置信度变化** γ ∈ {0.10,0.05,0.01}；
6. **固定 η₂ 对比**（小/中/大 = 0.01/0.1/1.0，计划 4.8）。

报告指标（计划 6.3）：覆盖率（证书 ≥ 真实总体 CVaR 的频率）、保守度（证书 − 真实 CVaR）、选中的 η₂ 分布、组合稳定性（权重跨重复的 std）、运行时间。真实总体 CVaR 用原子感知的精确公式计算（`stats.population_cvar`：按损失降序累积概率、边界原子在 $1-\alpha$ 分位处拆分）。

数值结果见 `task2_results/`（`summary_all_settings.csv`、`selection_counts.csv`、`calibrated_vs_fixed.csv`、`baseline_per_rep.csv`、`fig_tradeoff.png`、`fig_overview.png`、`run_log.txt`）；结论摘要在 §3。

---

## 3. 结果摘要与结论

### 3.1 覆盖率（证书有效性）

| 设置 | 覆盖率 | 目标 1−γ | 平均真实 CVaR | 平均证书 | 平均保守度 | modal η̂₂ |
|---|---|---|---|---|---|---|
| baseline (n=100, γ=0.05, 200 次) | **100%** | 95% | 0.03860 | 0.04629 | 0.00769 | 0.005 |
| n=50 / 100 / 200 / 500 | 均 100% | 95% | ≈0.0386 | 0.04651→0.04613 | 0.00790→0.00754 | 0.005 |
| severity 1.0 / 1.5 / 2.5 | 均 100% | 95% | 0.0386 / 0.0569 / 0.0919 | 0.0463 / 0.0639 / 0.0987 | ≈0.0069–0.0077 | 0.005 / 0.005 / **0.02** |
| rare-stress (2% 概率 −10%) | 100% | 95% | 0.01894 | 0.09767 | **0.07872** | 0.01 |
| γ=0.10 / 0.05 / 0.01 | 均 100% | 90/95/99% | 0.03860 | 0.04630–0.04636 | ≈0.0077 | 0.005 |

**结论 1（有效性）**：所有 12 个设置、全部重复实验中证书均包住真实总体 CVaR（覆盖率 100% ≥ 目标）。证书保守但有效——与理论预期一致（有限支撑界本身保守）。

### 3.2 校准 vs 固定 η₂（baseline，n=100，γ=0.05，200 次）

| 方案 | 覆盖率 | 平均真实 CVaR | 平均证书 | 平均保守度 |
|---|---|---|---|---|
| **校准（式 9）** | 100% | 0.03860 | **0.04629** | **0.00769** |
| 固定 η₂=0.01（强惩罚） | 100% | 0.03862 | 0.04658 | 0.00796 |
| 固定 η₂=0.1（中等） | 100% | 0.03858 | 0.04741 | 0.00882 |
| 固定 η₂=1.0（弱惩罚） | 100% | 0.03858 | 0.04757 | 0.00898 |

**结论 2（校准的收益）**：校准法在**不牺牲组合质量**（真实 CVaR 四者相同，0.0386）的前提下给出**最紧的证书**；固定小 η₂ 次之，固定大 η₂ 最松。即校准自动实现了「证书紧」与「组合稳」的平衡，无需人工调参。

### 3.3 校准行为（selection_counts.csv）

- **尾部严重度**是主导因素：severity 1.0→1.5 时 modal η̂₂=0.005；severity 2.5 时跳到 **0.02**（85/100 次选 0.02、14 次选 0.05）。机制：严重度放大使 $C_0$ 增大 → 修正项 $r_n^2/(2\eta_2)$ 增大 → 最优权衡点右移。
- **稀有压力**设置同样右移（60 次选 0.01、38 次选 0.02）——$C_0$ 大而压力情景少被观测，校准自动选择更弱的惩罚（更大的 η₂）以避免过度保守。
- **样本量 n** 的影响温和（50→500 保守度仅从 0.00790 降到 0.00754）：因为 $r_n\propto n^{-1/2}$ 而基准场景的 $C_0$ 小，修正项本身较小。
- **置信度 γ** 影响微弱（修正项进入 $\sqrt{\log(1/\gamma)}$）。

### 3.4 组合稳定性

校准选出的组合权重在 200 次重复中的分量标准差平均 ≈ 0.002（`summary_all_settings.csv` 的 `weight_std_mean`），即校准程序给出的组合跨样本非常稳定。

### 3.5 计算性能

单次设置（100 reps × 9 候选，n=100，K=5）约 30–60 秒（纯 NumPy + L-BFGS-B 解析梯度）；完整 6 组实验约 8 分钟。无 SGLD 时全程确定性、可复现（种子固定）。

## 4. 局限与说明

1. **保守性来源**：浓度界对 K 指数保守（并集界），主实验刻意用小 K（5 场景）；稀有压力设置下证书显著更保守（C₀ 变大而尾部概率小），这是有限支撑简单界的固有代价，计划 §8 预期之内。
2. **η₁ 的尺度匹配**：η₁ 必须相对损失尺度足够小，否则正则项压制目标、η₂ 校准失去区分度。主实验固定 η₁=0.01 并在 Task 1 V6 中对比过 η₁=0.1 的退化行为。
3. **ε、δ、j 的区分**（计划 D.5）：ε=0.01（CVaR hinge 平滑）、δ=0.1（SGLD Nesterov 平滑，仅 Task 3 相关）、j=3/4（支撑网格分辨率）三者独立，未混用。
4. **v7 兼容性检查的口径**：SGLD 是 β=10 的随机采样器，比较的是「同一目标函数上 SGLD 解的 J 值 ≈ 确定性参考解」，而非权重逐位一致。
5. **主实验保证仅覆盖 P**：分布偏移实验（如需要）只是描述性压力测试，不自动获得 P′ 下的保证（计划 6.2）。
