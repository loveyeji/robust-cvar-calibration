"""Visualisation utilities for the (robust) SGLD portfolio experiments."""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def _portfolio_value(val_df):
    """Accept either a per-asset value DataFrame or a 1-D portfolio series."""
    if isinstance(val_df, pd.DataFrame):
        return val_df.sum(axis=1)
    return pd.Series(val_df)


def plot_portfolio_values(results, eta2_lst=None, ax=None, title="Portfolio Value over Time",
                          save_path=None):
    """Reproduce the paper's Figure 1: portfolio value over time.

    Parameters
    ----------
    results : dict
        Mapping name -> (weights_df, val_df) or name -> portfolio value series.
        For robust runs name should look like 'Robust SGLD <i>' so that
        eta2_lst[int(name[-1])] resolves; other names are plotted as-is.
    eta2_lst : list of float, optional
        eta2 values indexed by the trailing integer in robust run names.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(12, 8))

    for key, val in results.items():
        v = _portfolio_value(val[1] if isinstance(val, tuple) else val)
        if key == "SGLD" or not key.lower().startswith("robust"):
            ax.plot(v.index, v.values, label=key)
        elif eta2_lst is None:
            ax.plot(v.index, v.values, label=key)
        else:
            idx = int(key[-1])
            eta2 = eta2_lst[idx]
            ls = "-" if eta2 in [0.075, 0.1, 0.5] else ":"
            alpha = 0.7 if eta2 in [0.1, 0.5] else 0.4
            ax.plot(v.index, v.values, ls=ls, alpha=alpha,
                    label=rf"Robust SGLD ($\eta_1=0.1$, $\eta_2={eta2}$)")

    ax.legend()
    ax.set_title(title)
    ax.set_ylabel("Portfolio Value")
    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
    return ax


def plot_weight_evolution(weights_df, ax=None, title="Portfolio Weight Evolution"):
    """Stacked-area chart of portfolio weights over time (any number of assets)."""
    if ax is None:
        _, ax = plt.subplots(figsize=(12, 5))
    w = weights_df.copy()
    # rows repeat only at rebalance dates; forward-fill to get a step function
    w = w.groupby(level=0).first()
    full_idx = pd.date_range(w.index.min(), w.index.max(), freq="D")
    w = w.reindex(full_idx).ffill()
    ax.stackplot(w.index, [w[c].values for c in w.columns], labels=w.columns,
                 alpha=0.85)
    ax.set_ylim(0, 1)
    ax.set_title(title)
    ax.set_ylabel("Weight")
    ax.legend(loc="upper left", ncols=min(4, w.shape[1]))
    return ax


def summary_statistics(results, eta2_lst=None, V0=None):
    """Reproduce the paper's Table 3 as a DataFrame (one row per model).

    V0 : initial wealth to report; if None, the first portfolio value is used.
    """
    rows = {}
    for key, val in results.items():
        v = _portfolio_value(val[1] if isinstance(val, tuple) else val)
        r = v.pct_change().dropna()
        if key == "SGLD" or not key.lower().startswith("robust") or eta2_lst is None:
            label = key
        else:
            idx = int(key[-1])
            label = f"Robust SGLD (eta2={eta2_lst[idx]})"
        rows[label] = {
            "Min. Portfolio Value": v.min(),
            "Max. Portfolio Value": v.max(),
            "Initial Portfolio Value": V0 if V0 is not None else v.iloc[0],
            "Terminal Portfolio Value": v.iloc[-1],
            "Min. Weekly Return (%)": r.min() * 100,
            "Max. Weekly Return (%)": r.max() * 100,
            "Mean Weekly Return (%)": r.mean() * 100,
            "Std. Dev. Weekly Return (%)": r.std() * 100,
            "Sharpe Ratio": r.mean() / r.std(),
        }
    return pd.DataFrame(rows).T.round(2)
