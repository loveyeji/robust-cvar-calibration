# -*- coding: utf-8 -*-
"""等价性验证：合成数据上，原 notebook 代码 vs 通用模块，输出必须一致。"""
import sys
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, r"c:\Users\liuke\CodeBuddy\20260830174630")

import numpy as np
import pandas as pd

# ============ 原 notebook 代码（逐字复制，作为基准） ============

def f_epsilon(y, eps):
    return np.select([y > eps, np.logical_and(y >= -eps, y <= eps)],
                     [y, ((y + eps) ** 2) / (4 * eps)])

def grad_f_epsilon(y, eps):
    return np.select([y > eps, np.logical_and(y >= -eps, y <= eps)],
                     [1, (y + eps) / (2 * eps)])

def softmax(w):
    return np.exp(w) / np.sum(np.exp(w))

def U_epsilon(theta, x, eps=0.01, gamma=0.9, **kwargs):
    rho1, rho2 = kwargs.get('rho1'), kwargs.get('rho2')
    w, v = theta[:-1], theta[-1]
    ip = np.dot(x, softmax(w))
    return -rho1 * ip + rho2 * (v + f_epsilon(-ip - v, eps) / (1 - gamma))

def grad_U_epsilon(theta, x, eps=0.01, gamma=0.9, **kwargs):
    rho1, rho2 = kwargs.get('rho1'), kwargs.get('rho2')
    w, v = theta[:-1], theta[-1]
    f_prime = grad_f_epsilon(-np.dot(x, softmax(w)) - v, eps)
    grad = np.zeros((x.shape[0], theta.shape[0]))
    grad[:, :-1] = -softmax(w) * (x - (np.dot(x, np.exp(w)) / np.sum(np.exp(w)))[:, None]) \
        * (rho1 + rho2 * f_prime / (1 - gamma))[:, None]
    grad[:, -1] = rho2 * (1 - f_prime / (1 - gamma))
    return grad

def iota(alpha): return np.log(np.cosh(alpha))
def grad_iota(alpha): return np.tanh(alpha)

def set_prod(*arr_lst):
    n_arrs = len(arr_lst)
    datatype = np.result_type(*arr_lst)
    arr = np.empty([len(a) for a in arr_lst] + [n_arrs], dtype=datatype)
    for i, a in enumerate(np.ix_(*arr_lst)):
        arr[..., i] = a
    return arr.reshape(-1, n_arrs)

ell, j = 2, 4
dyadic_set = np.arange(-2**(ell-1), 2**(ell-1), 1/2**j)
dyadic_set = dyadic_set[np.logical_and(dyadic_set >= -0.5, dyadic_set <= 0.5)]

def F_delta(theta_bar, x, delta, p, U, iota, discrete_space, **kwargs):
    theta, alpha = theta_bar[:-1], theta_bar[-1]
    return np.exp((U(theta, discrete_space, **kwargs)
                   - iota(alpha) * np.linalg.norm(x - discrete_space, axis=1)**p) / delta)

def grad_V_delta(theta_bar, x, delta, p, eta1, eta2, U, iota, grad_U, grad_iota,
                 discrete_space, **kwargs):
    theta, alpha = theta_bar[:-1], theta_bar[-1]
    F = F_delta(theta_bar, x, delta, p, U, iota, discrete_space, **kwargs)
    grad_V = np.zeros(theta_bar.shape[0])
    grad_V[:-1] = eta1 * theta + np.dot(F, grad_U(theta, discrete_space, **kwargs)) / np.sum(F)
    grad_V[-1] = (eta2 * iota(alpha) * grad_iota(alpha)
                  - grad_iota(alpha) * np.dot(F, np.linalg.norm(x - discrete_space, axis=1)**p) / np.sum(F))
    return grad_V

def sgld(n_iter, step, beta, theta_0, x_hist, grad_U, **kwargs):
    theta = theta_0
    Z = np.random.normal(size=(n_iter, theta_0.shape[0]))
    X_idx = np.random.choice(x_hist.shape[0], size=n_iter)
    for n in range(n_iter):
        theta = theta + np.sqrt(2*step/beta)*Z[n] - step*grad_U(theta, x_hist[X_idx[n]][None, :], **kwargs).ravel()
    return theta

def robust_sgld(n_iter, step, beta, theta_bar_0, x_hist, delta, p, eta1, eta2,
                U, iota, grad_U, grad_iota, discrete_space, **kwargs):
    theta_bar = theta_bar_0
    Z = np.random.normal(size=(n_iter, theta_bar_0.shape[0]))
    X_idx = np.random.choice(x_hist.shape[0], size=n_iter)
    for n in range(n_iter):
        theta_bar = theta_bar + np.sqrt(2*step/beta)*Z[n] \
            - step*grad_V_delta(theta_bar, x_hist[X_idx[n]], delta, p, eta1, eta2,
                                U, iota, grad_U, grad_iota, discrete_space, **kwargs)
    return theta_bar

# 原始回测（cell 20 / cell 21 的串行逻辑）
n_train, n_test = 52, 26

def orig_sgld_backtest(ret_df, close_df, n_iter, step, beta, discrete_space, rho1=1, rho2=1):
    m = close_df.shape[1]
    weights_df_lst, val_df_lst = [], []
    V = 10000
    np.random.seed(5)
    n_windows = (ret_df.shape[0] - n_train) // n_test
    for i in range(n_windows):
        train_df = ret_df.iloc[(i*n_test):(i*n_test+n_train)]
        val_df = close_df.iloc[(i*n_test+n_train+1):((i+1)*n_test+n_train+1)]
        theta = sgld(n_iter, step, beta, np.array([0]*(m+1)), train_df.to_numpy(),
                     grad_U_epsilon, rho1=rho1, rho2=rho2)
        weights = softmax(theta[:-1])
        allocation = weights * V / close_df.iloc[i*n_test+n_train].to_numpy()
        weights_df_lst.append(val_df*0+weights)
        val_df_lst.append(val_df*allocation)
        V = np.dot(allocation, close_df.iloc[(i+1)*n_test+n_train].to_numpy())
    return pd.concat(weights_df_lst), pd.concat(val_df_lst)

def orig_robust_backtest(ret_df, close_df, n_iter, step, beta, delta, p, eta1, eta2,
                         discrete_space, rho1=1, rho2=1):
    m = close_df.shape[1]
    weights_df_lst, val_df_lst = [], []
    V = 10000
    np.random.seed(5)
    n_windows = (ret_df.shape[0] - n_train) // n_test
    for i in range(n_windows):
        train_df = ret_df.iloc[(i*n_test):(i*n_test+n_train)]
        val_df = close_df.iloc[(i*n_test+n_train+1):((i+1)*n_test+n_train+1)]
        theta_bar = robust_sgld(n_iter, step, beta, np.array([0]*(m+2)), train_df.to_numpy(),
                                delta, p, eta1, eta2, U_epsilon, iota, grad_U_epsilon,
                                grad_iota, discrete_space, rho1=rho1, rho2=rho2)
        weights = softmax(theta_bar[:-2])
        allocation = weights * V / close_df.iloc[i*n_test+n_train].to_numpy()
        weights_df_lst.append(val_df*0+weights)
        val_df_lst.append(val_df*allocation)
        V = np.dot(allocation, close_df.iloc[(i+1)*n_test+n_train].to_numpy())
    return pd.concat(weights_df_lst), pd.concat(val_df_lst)

# ============ 合成数据（m=3，网格 17^3，保证测试快速完成） ============
rng = np.random.default_rng(42)
dates = pd.date_range("2015-01-05", periods=420, freq="W")
m_assets = 3
log_drift = rng.normal(0, 0.002, m_assets)
log_vol = rng.uniform(0.01, 0.05, m_assets)
rets = rng.normal(log_drift, log_vol, size=(420, m_assets))
prices = 100 * np.exp(np.cumsum(rets, axis=0))
close_df = pd.DataFrame(prices, index=dates,
                        columns=[f"A{k}" for k in range(m_assets)])
ret_df = close_df.pct_change().dropna()
discrete_space = set_prod(*[dyadic_set] * m_assets)

n_iter, step, beta, delta, p = 800, 0.01, 10, 0.1, 2

# ============ 对照 ============
from robust_sgld import RollingWindowBacktester

ow, ov = orig_sgld_backtest(ret_df, close_df, n_iter, step, beta, discrete_space)
bt = RollingWindowBacktester(close_df, n_train=52, n_test=26, V0=10000.0, seed=5,
                             algo_params=dict(n_iter=n_iter, step=step, beta=beta))
mw, mv = bt.backtest_sgld(rho1=1.0, rho2=1.0)
# 模块只在每个再平衡日记录一行权重；与原代码各窗口首行对齐比较
ow_rows = ow.loc[mw.index]
d_w = np.abs(ow_rows.to_numpy() - mw.to_numpy()).max()
d_v = np.abs(ov.sum(axis=1).to_numpy() - mv.to_numpy()).max()
print(f"[SGLD]      max|weights diff|={d_w:.3e}  max|value diff|={d_v:.3e}")

ow2, ov2 = orig_robust_backtest(ret_df, close_df, n_iter, step, beta, delta, p, 0.1, 0.1, discrete_space)
mw2, mv2 = bt.backtest_robust_sgld(eta2=0.1, eta1=0.1)
ow2_rows = ow2.loc[mw2.index]
d_w2 = np.abs(ow2_rows.to_numpy() - mw2.to_numpy()).max()
d_v2 = np.abs(ov2.sum(axis=1).to_numpy() - mv2.to_numpy()).max()
print(f"[Robust]    max|weights diff|={d_w2:.3e}  max|value diff|={d_v2:.3e}")

ok = d_w < 1e-12 and d_v < 1e-9 and d_w2 < 1e-12 and d_v2 < 1e-9
print("EQUIVALENCE:", "PASS" if ok else "FAIL")

# ============ 其他数据通用性：2 资产、不同窗口参数 ============
close2 = close_df.iloc[:, :2]
bt2 = RollingWindowBacktester(close2, n_train=40, n_test=10, V0=50000.0, seed=7,
                              algo_params=dict(n_iter=300))
print("2-asset windows:", bt2.n_windows, "grid size:", bt2.discrete_space.shape)
w2, v2 = bt2.backtest_sgld()
wr2, vr2 = bt2.backtest_robust_sgld(eta2=0.5)
print(f"[2-asset SGLD]   terminal={v2.iloc[-1]:,.0f}")
print(f"[2-asset Robust] terminal={vr2.iloc[-1]:,.0f}")
print("GENERALITY: PASS" if (len(w2.columns) == 2 and len(wr2.columns) == 2) else "FAIL")
