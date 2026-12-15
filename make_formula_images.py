# -*- coding: utf-8 -*-
"""把 README 与 TASK2_CHAPTER.md 用到的显示公式全部渲染为 PNG（matplotlib mathtext，本地渲染）。
这样文档不依赖 GitHub 的 MathJax，任何平台都能正确显示公式。"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent / "docs" / "formulas"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams["mathtext.fontset"] = "stix"   # 类 Times，论文风格
plt.rcParams["font.family"] = "STIXGeneral"

FORMULAS = {
    "eq01_loss": r"L(w, R) = -w^{\top} R",
    "eq02_cvar": r"\mathrm{CVaR}_{\alpha}(L) = \min_{\tau}\ \mathrm{E}\left[\tau + \frac{(L-\tau)_+}{1-\alpha}\right],\qquad (z)_+ = \max(z, 0)",
    "eq03_empirical": r"\widehat{F}_{\alpha,n}(w, \tau) = \tau + \frac{1}{n(1-\alpha)} \sum_{i=1}^{n} \left(-w^{\top} R_i - \tau\right)_+",
    "eq05_ueps": r"U_{\varepsilon}(w, \tau; r) = \tau + \frac{f_{\varepsilon}\left(-w^{\top} r - \tau\right)}{1-\alpha}",
    "eq06_softmax": r"w_i(v) = \frac{e^{v_i}}{\sum_{j=1}^{d} e^{v_j}}",
    "eq07_robust": r"\Phi_{\eta_2}(h; \widehat{P}) = \sup_{\mu} \left\{ \mathrm{E}_{\mu}[h] - \frac{d_c(\widehat{P}, \mu)^2}{2\eta_2} \right\}",
    "eq08_dual": r"\Phi_{\eta_2}(U_{\varepsilon}; \widehat{P}) = \inf_{a \geq 0} \left\{ \frac{1}{n} \sum_{i=1}^{n} \sup_{y \in \Xi} \left[ U_{\varepsilon}(w, \tau; y) - a\, c(R_i, y) \right] + \frac{\eta_2 a^2}{2} \right\}",
    "eq09_objective": r"J_{\eta_2}(v, \tau, s) = \Phi_{\eta_2}(U_{\varepsilon}; \widehat{P}) + \frac{\eta_1}{2}\left(\|v\|^2 + \tau^2\right),\qquad \eta_1 = 0.01",
    "eq10_hoeffding": r"\mathrm{P}\left(|\widehat{P}(A) - P(A)| > t\right) \leq 2 e^{-2 n t^2}",
    "eq11_tv": r"\mathrm{P}\left(\mathrm{TV}(\widehat{P}, P) > t\right) \leq 2^{K+1} e^{-2 n t^2}",
    "eq12_rn": r"r_n(\gamma) = C_0 \min\left\{1, \sqrt{\frac{(K+1)\log 2 + \log(1/\gamma)}{2n}}\right\},\qquad \mathrm{P}\left(d_c(\widehat{P}, P) \leq r_n(\gamma)\right) \geq 1 - \gamma",
    "eq13_certificate": r"\mathrm{E}_P[h] \leq \Phi_{\eta_2}(h; \widehat{P}) + \frac{r_n(\gamma)^2}{2\eta_2}",
    "eq14_cvar_certificate": r"\mathrm{CVaR}_{\alpha, P}\left(L(w, R)\right) \leq \Phi_{\eta_2}\left(U_{\varepsilon}(w, \tau; \cdot); \widehat{P}\right) + \frac{r_n(\gamma)^2}{2\eta_2}",
    "eq15_selection": r"\widehat{\eta}_2 = \eta_2^{(\hat{j})},\qquad \hat{j} \in \arg\min_{1 \leq j \leq M}\ B_j",
}

# Extra formulas used only by TASK2_CHAPTER.md (notation P-hat with subscript n)
FORMULAS_CHAPTER = {
    "ch01_support": r"\Xi_0 = \left\{ x_1, \dots, x_K \right\}, \qquad K < \infty",
    "ch02_transport": r"d_c(\mu, \nu) = \inf_{\pi \in \Pi(\mu, \nu)} \int_{\Xi_0 \times \Xi_0} c(x, y)\, \pi(dx, dy)",
    "ch03_hoeffding": r"\mathrm{P}\left( |\widehat{P}_n(A) - P(A)| > t \right) \leq 2 e^{-2 n t^2}",
    "ch04_tv": r"\mathrm{P}\left( \mathrm{TV}(\widehat{P}_n, P) > t \right) \leq 2^{K+1} e^{-2 n t^2}",
    "ch05_tn": r"t_n(\gamma) = \min\left\{ 1,\ \sqrt{\frac{(K+1)\log 2 + \log(1/\gamma)}{2n}} \right\}, \qquad \mathrm{P}\left( \mathrm{TV}(\widehat{P}_n, P) \leq t_n(\gamma) \right) \geq 1 - \gamma",
    "ch06_dc_tv": r"d_c(\widehat{P}_n, P) \leq C_0\, \mathrm{TV}(\widehat{P}_n, P)",
    "ch07_rn": r"r_n(\gamma) = C_0 \min\left\{ 1,\ \sqrt{\frac{(K+1)\log 2 + \log(1/\gamma)}{2n}} \right\}",
    "ch08_event": r"\mathrm{P}\left( d_c(\widehat{P}_n, P) \leq r_n(\gamma) \right) \geq 1 - \gamma",
    "ch09_robust_primal": r"\Phi_{\eta_2}(h; \widehat{P}_n) = \sup_{\mu \in \mathcal{P}(\Xi)} \left\{ \mathrm{E}_\mu[h] - \frac{d_c(\widehat{P}_n, \mu)^2}{2\eta_2} \right\}",
    "ch10_lower": r"\Phi_{\eta_2}(h; \widehat{P}_n) \geq \mathrm{E}_P[h] - \frac{d_c(\widehat{P}_n, P)^2}{2\eta_2}",
    "ch11_certificate": r"\mathrm{E}_P[h(X)] \leq \Phi_{\eta_2}(h; \widehat{P}_n) + \frac{r_n(\gamma)^2}{2\eta_2}",
    "ch12_u_ineq": r"U_{\varepsilon}(w, \tau; r) = \tau + \frac{f_{\varepsilon}(-w^{\top} r - \tau)}{1-\alpha} \;\geq\; \tau + \frac{(-w^{\top} r - \tau)_+}{1-\alpha}",
    "ch13_cvar_upper": r"\mathrm{CVaR}_{\alpha, P}\left( L(w, R) \right) \leq \mathrm{E}_P\left[ U_{\varepsilon}(w, \tau; R) \right] \qquad \forall\, \tau \in \mathbb{R}",
    "ch14_cvar_cert": r"\mathrm{CVaR}_{\alpha, P}\left( L(w, R) \right) \leq \Phi_{\eta_2}\left( U_{\varepsilon}(w, \tau; \cdot); \widehat{P}_n \right) + \frac{r_n(\gamma)^2}{2\eta_2}",
    "ch15_selection": r"\hat{j} \in \arg\min_{1 \leq j \leq M} B^{(j)}, \qquad \widehat{\eta}_2 = \eta_2^{(\hat{j})}",
}


def render(name, tex, fontsize=22):
    fig = plt.figure(figsize=(0.1, 0.1))
    t = fig.text(0.5, 0.5, f"${tex}$", ha="center", va="center", fontsize=fontsize)
    fig.savefig(OUT / f"{name}.png", dpi=220, bbox_inches="tight",
                pad_inches=0.12, facecolor="white")
    plt.close(fig)


for key, tex in {**FORMULAS, **FORMULAS_CHAPTER}.items():
    try:
        render(key, tex)
        print("OK ", key)
    except Exception as exc:  # noqa: BLE001
        print("FAIL", key, exc)

# 分段函数 cases 环境 mathtext 不支持，手工排版一张图
fig = plt.figure(figsize=(7.6, 1.75))
ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off")
ax.text(0.035, 0.50, r"$f_{\varepsilon}(z) =$", fontsize=24, va="center")
ax.text(0.245, 0.50, "{", fontsize=118, va="center", ha="center", family="STIXGeneral")
rows = [
    (0.80, r"$0,$", r"$z < -\varepsilon$"),
    (0.50, r"$\dfrac{(z+\varepsilon)^2}{4\varepsilon},$", r"$-\varepsilon \leq z \leq \varepsilon$"),
    (0.20, r"$z,$", r"$z > \varepsilon$"),
]
for y, val, cond in rows:
    ax.text(0.30, y, val, fontsize=23, va="center")
    ax.text(0.62, y, cond, fontsize=21, va="center")
ax.text(0.90, 0.50, r"$\varepsilon = 0.01$", fontsize=21, va="center")
fig.savefig(OUT / "eq04_smooth.png", dpi=220, bbox_inches="tight",
            pad_inches=0.10, facecolor="white")
plt.close(fig)
print("OK  eq04_smooth")
print("saved to", OUT)
