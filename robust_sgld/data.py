"""Data loading utilities: yfinance download or generic CSV input.

CSV format expected: first column = date index, remaining columns = asset
adjusted close prices (one column per asset). Works with any number of
assets and any date frequency.
"""

import pandas as pd


def load_yfinance(symbols, start="2015-01-05", end="2023-01-01",
                  interval="1wk", field="Adj Close"):
    """Download adjusted close prices for a list of ticker symbols.

    `symbols` can be any list of tickers; the portfolio size m equals
    len(symbols). Returns a DataFrame (index = dates, columns = tickers).
    """
    import yfinance as yf

    data = yf.download(symbols, start=start, end=end, interval=interval)
    # yfinance >= 0.2 returns a MultiIndex even for a single ticker
    if isinstance(data.columns, pd.MultiIndex):
        close = data[field].copy()
        if isinstance(symbols, str) or len(symbols) == 1:
            close = close[[symbols if isinstance(symbols, str) else symbols[0]]]
    else:
        close = data[[field]].rename(columns={field: symbols if isinstance(symbols, str) else symbols[0]})
    close = close.dropna()
    close.columns = [str(c) for c in close.columns]
    return close


def load_csv(path, date_col=0, min_price=1e-9):
    """Load prices from a CSV file (date column + one column per asset)."""
    df = pd.read_csv(path, index_col=date_col, parse_dates=True)
    df = df.apply(pd.to_numeric, errors="coerce").dropna()
    df = df.loc[:, df.max() > min_price]
    df.columns = [str(c) for c in df.columns]
    if df.isna().any().any():
        df = df.dropna()
    return df
