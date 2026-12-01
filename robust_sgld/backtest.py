"""Rolling-window backtesting framework (paper Table 1).

Fully general: works for any number of assets m >= 1 and any price data
indexed by time. The only input required is a DataFrame of adjusted close
prices (columns = assets, index = dates); returns are computed internally.

Backtest logic (identical to the original notebook):
  for each rolling window i:
      train  returns : rows [i*n_test, i*n_test + n_train)
      test   returns : rows [i*n_test + n_train, (i+1)*n_test + n_train)
      val    prices  : rows [i*n_test + n_train + 1, (i+1)*n_test + n_train + 1)
  weights are fixed over the test window; the portfolio is rebalanced at
  the end of each test window using the terminal wealth.
"""

import numpy as np
import pandas as pd

from .core import (
    sgld,
    robust_sgld,
    softmax,
    U_epsilon,
    grad_U_epsilon,
    iota,
    grad_iota,
    make_discrete_space,
    _make_rng,
)

DEFAULT_ALGO_PARAMS = dict(
    n_iter=1000,   # paper uses 1000 (Table 2)
    step=0.01,
    beta=10,
    delta=0.1,
    p=2,
    eta1=0.1,
)


class RollingWindowBacktester:
    """Rolling-window backtester for (robust) mean-CVaR SGLD portfolios.

    Parameters
    ----------
    close_df : pd.DataFrame
        Adjusted close prices; columns are assets, index is time.
    n_train : int
        Training window size (number of return observations).
    n_test : int
        Test window size; also the rebalancing period.
    V0 : float
        Initial portfolio wealth.
    xi_range : tuple
        Support of asset returns, Xi = [xi_range]^m.
    ell, j : int
        Dyadic grid parameters for the discretised support.
    algo_params : dict
        Overrides for n_iter, step, beta, delta, p, eta1.
    seed : int or None
        Shared RNG seed for all algorithm runs (None => nondeterministic).
    """

    def __init__(self, close_df, n_train=52, n_test=26, V0=10000.0,
                 xi_range=(-0.5, 0.5), ell=2, j=4,
                 algo_params=None, seed=5):
        self.close_df = close_df.copy()
        self.ret_df = self.close_df.pct_change().dropna()
        self.n_train = n_train
        self.n_test = n_test
        self.V0 = V0
        self.xi_range = xi_range
        self.ell = ell
        self.j = j
        self.params = dict(DEFAULT_ALGO_PARAMS)
        if algo_params:
            self.params.update(algo_params)
        self.seed = seed

        self.n_assets = self.ret_df.shape[1]
        self.n_windows = (self.ret_df.shape[0] - self.n_train) // self.n_test

        # discretised support of asset returns
        self.discrete_space = make_discrete_space(
            self.n_assets, ell=self.ell, j=self.j, xi_range=xi_range
        )

    # -- window slicing -----------------------------------------------------

    def get_window(self, i):
        if not 0 <= i < self.n_windows:
            raise IndexError(f"window index {i} outside [0, {self.n_windows})")
        train_df = self.ret_df.iloc[i * self.n_test: i * self.n_test + self.n_train]
        test_df = self.ret_df.iloc[i * self.n_test + self.n_train:
                                   (i + 1) * self.n_test + self.n_train]
        val_df = self.close_df.iloc[i * self.n_test + self.n_train + 1:
                                    (i + 1) * self.n_test + self.n_train + 1]
        return train_df, test_df, val_df

    # -- optimisation on one training window --------------------------------

    def _solve_sgld(self, train_returns, rng):
        prm = self.params
        theta_0 = np.zeros(self.n_assets + 1)
        return sgld(
            n_iter=prm["n_iter"], step=prm["step"], beta=prm["beta"],
            theta_0=theta_0, x_hist=train_returns,
            grad_U=grad_U_epsilon,
            rho1=prm.get("rho1", 1.0), rho2=prm.get("rho2", 1.0),
            seed=rng,
        )

    def _solve_robust_sgld(self, train_returns, rng, eta2):
        prm = self.params
        theta_bar_0 = np.zeros(self.n_assets + 2)
        return robust_sgld(
            n_iter=prm["n_iter"], step=prm["step"], beta=prm["beta"],
            theta_bar_0=theta_bar_0, x_hist=train_returns,
            delta=prm["delta"], p=prm["p"], eta1=prm["eta1"], eta2=eta2,
            U=U_epsilon, iota=iota, grad_U=grad_U_epsilon, grad_iota=grad_iota,
            discrete_space=self.discrete_space,
            rho1=prm.get("rho1", 1.0), rho2=prm.get("rho2", 1.0),
            seed=rng,
        )

    # -- backtests -----------------------------------------------------------

    def _run_weights(self, solve_fn):
        """Run the rolling-window backtest; returns (weights_df, val_values).

        solve_fn(i, train_returns, rng) -> weight vector of length m.
        """
        weights_rows = []
        rng = _make_rng(self.seed)

        for i in range(self.n_windows):
            train_df, _, val_df = self.get_window(i)
            w = solve_fn(i, train_df.to_numpy(), rng)
            weights_rows.append(pd.DataFrame(w[None, :], index=val_df.index[:1],
                                             columns=self.close_df.columns))

        weights_df = pd.concat(weights_rows)

        # wealth accumulation over test windows (rebalance at window start)
        V = self.V0
        val_values = []
        for i in range(self.n_windows):
            _, _, val_df = self.get_window(i)
            weights = weights_df.loc[val_df.index[0]].to_numpy()
            start_prices = self.close_df.iloc[i * self.n_test + self.n_train].to_numpy()
            allocation = weights * V / start_prices
            val_values.append(val_df.mul(allocation, axis=1).sum(axis=1))
            end_prices = self.close_df.iloc[(i + 1) * self.n_test + self.n_train].to_numpy()
            V = float(np.dot(allocation, end_prices))

        portfolio_value = pd.concat(val_values)
        return weights_df, portfolio_value

    def backtest_sgld(self, rho1=1.0, rho2=1.0):
        """(Non-robust) SGLD backtest. Returns (weights_df, portfolio_value)."""
        self.params["rho1"], self.params["rho2"] = rho1, rho2
        return self._run_weights(
            lambda i, X, rng: softmax(self._solve_sgld(X, rng)[:-1])
        )

    def backtest_robust_sgld(self, eta2, eta1=None, rho1=1.0, rho2=1.0, n_jobs=None):
        """Robust SGLD backtest. Returns (weights_df, portfolio_value).

        n_jobs > 1 runs windows in parallel via joblib (windows are solved
        independently; wealth accumulation is done afterwards, as in the
        original code). Pass None to run serially.
        """
        self.params["rho1"], self.params["rho2"] = rho1, rho2
        if eta1 is not None:
            self.params["eta1"] = eta1

        def solve(i, X, rng):
            theta_bar = self._solve_robust_sgld(X, rng, eta2)
            return softmax(theta_bar[:-2])

        if n_jobs in (None, 1):
            return self._run_weights(solve)

        import joblib

        def one(i):
            # deterministic per-window seed so results are reproducible
            # regardless of worker scheduling
            rng = _make_rng(self.seed + i if self.seed is not None else None)
            train_df, _, val_df = self.get_window(i)
            w = solve(i, train_df.to_numpy(), rng)
            return pd.DataFrame(w[None, :], index=val_df.index[:1],
                                columns=self.close_df.columns)

        weights_rows = joblib.Parallel(n_jobs=n_jobs)(
            joblib.delayed(one)(i) for i in range(self.n_windows)
        )
        weights_df = pd.concat(weights_rows)

        # wealth accumulation (sequential, depends on terminal wealth)
        V = self.V0
        val_values = []
        for i in range(self.n_windows):
            _, _, val_df = self.get_window(i)
            weights = weights_df.loc[val_df.index[0]].to_numpy()
            start_prices = self.close_df.iloc[i * self.n_test + self.n_train].to_numpy()
            allocation = weights * V / start_prices
            val_values.append(val_df.mul(allocation, axis=1).sum(axis=1))
            end_prices = self.close_df.iloc[(i + 1) * self.n_test + self.n_train].to_numpy()
            V = float(np.dot(allocation, end_prices))
        return weights_df, pd.concat(val_values)
