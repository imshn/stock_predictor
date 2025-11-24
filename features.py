# features.py
import numpy as np
import pandas as pd
from ta.trend import SMAIndicator
from ta.momentum import RSIIndicator
from ta.volume import OnBalanceVolumeIndicator

def fetch_bls(start="2016-01-01", end="2025-11-24", ticker="BLS.NS"):
    import yfinance as yf
    df = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=True)

    # Flatten MultiIndex (yfinance sometimes returns MultiIndex)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [col[0].lower() for col in df.columns]

    # Use close as adj_close (auto_adjust=True)
    df = df.rename(columns={"close": "adj_close"})
    # unify column names
    df.columns = [c.lower().replace(" ", "") for c in df.columns]
    return df.dropna()

def create_features(df, lags=10):
    df = df.copy()
    if "adj_close" not in df.columns:
        if "close" in df.columns:
            df = df.rename(columns={"close": "adj_close"})
        else:
            raise KeyError("No adj_close or close column in dataframe")

    # basic returns
    df["return"] = df["adj_close"].pct_change()
    df["log_ret"] = np.log(df["adj_close"]) - np.log(df["adj_close"].shift(1))

    # lag features
    for i in range(1, lags + 1):
        df[f"lag_{i}"] = df["log_ret"].shift(i)

    # technical indicators
    df["sma_14"] = SMAIndicator(df["adj_close"], window=14).sma_indicator()
    df["rsi_14"] = RSIIndicator(df["adj_close"], window=14).rsi()
    df["obv"] = OnBalanceVolumeIndicator(df["adj_close"], df["volume"]).on_balance_volume()

    # next day target
    df["target"] = df["log_ret"].shift(-1)

    return df.dropna()
