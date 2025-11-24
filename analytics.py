import pandas as pd
import numpy as np


# ============================
# SUPER TREND
# ============================
def supertrend(df, period=10, multiplier=3.0):
    df = df.copy()

    high = df["high"]
    low = df["low"]
    close = df["adj_close"]

    tr1 = high - low
    tr2 = (high - close.shift(1)).abs()
    tr3 = (low - close.shift(1)).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    atr = tr.rolling(period).mean()

    hl2 = (high + low) / 2
    basic_upper = hl2 + multiplier * atr
    basic_lower = hl2 - multiplier * atr

    final_upper = basic_upper.copy()
    final_lower = basic_lower.copy()

    for i in range(1, len(df)):
        final_upper.iloc[i] = (
            basic_upper.iloc[i]
            if (basic_upper.iloc[i] < final_upper.iloc[i - 1] or close.iloc[i - 1] > final_upper.iloc[i - 1])
            else final_upper.iloc[i - 1]
        )

        final_lower.iloc[i] = (
            basic_lower.iloc[i]
            if (basic_lower.iloc[i] > final_lower.iloc[i - 1] or close.iloc[i - 1] < final_lower.iloc[i - 1])
            else final_lower.iloc[i - 1]
        )

    supertrend = pd.Series(index=df.index, dtype=float)
    direction = True

    for i in range(1, len(df)):
        if close.iloc[i] > final_upper.iloc[i - 1]:
            direction = True
        elif close.iloc[i] < final_lower.iloc[i - 1]:
            direction = False

        supertrend.iloc[i] = final_lower.iloc[i] if direction else final_upper.iloc[i]

    df["supertrend"] = supertrend
    df["supertrend_dir"] = (close > df["supertrend"]).astype(int)  # 1 uptrend
    df["st_signal"] = df["supertrend_dir"].diff().fillna(0).map({1: 1, -1: -1}).fillna(0)

    return df


# ============================
# MACD
# ============================
def add_macd(df, fast=12, slow=26, signal=9):
    close = df["adj_close"]

    ema_fast = close.ewm(span=fast, adjust=False).mean()
    ema_slow = close.ewm(span=slow, adjust=False).mean()

    macd = ema_fast - ema_slow
    macd_signal = macd.ewm(span=signal, adjust=False).mean()

    df["macd"] = macd
    df["macd_signal"] = macd_signal
    df["macd_hist"] = macd - macd_signal

    df["macd_flag"] = (macd > macd_signal).astype(int).replace({0: -1})
    df["macd_cross"] = df["macd_flag"].diff().fillna(0)

    return df


# ============================
# RSI
# ============================
def add_rsi(df, period=14):
    delta = df["adj_close"].diff()
    gain = (delta.where(delta > 0, 0)).rolling(period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(period).mean()

    rs = gain / loss
    df["rsi"] = 100 - (100 / (1 + rs))
    return df


# ============================
# PNL / EQUITY CURVE
# ============================
def compute_equity_curve(returns, init_cap=100000.0):
    equity = (1 + returns).cumprod() * init_cap
    eq = pd.DataFrame({"equity": equity})
    eq["drawdown"] = eq["equity"] / eq["equity"].cummax() - 1
    return eq


def plot_equity_curve(eq_df):
    import plotly.graph_objs as go

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=eq_df.index, y=eq_df["equity"], name="Equity", line=dict(color="green")))
    fig.add_trace(go.Scatter(x=eq_df.index, y=eq_df["drawdown"], name="Drawdown", line=dict(color="red")))
    fig.update_layout(height=420, title="PnL / Equity Curve")
    return fig


# ============================
# SIMPLE BACKTESTER
# ============================
def run_backtest(df, signal_col, init_cap=100000.0, fee=0.0005):
    cash = init_cap
    position = 0
    equity = []

    sigs = df[signal_col].fillna(0)

    for i in range(len(df)):
        price = df["adj_close"].iloc[i]
        sig = sigs.iloc[i]

        if sig == 1:
            position = 1
        elif sig == -1:
            position = -1

        equity.append(cash + position * price)

    eq = pd.Series(equity, index=df.index)
    returns = eq.pct_change().fillna(0)

    return eq, returns

def run_backtest_with_costs(df, signal_col, init_cap=100000.0, fee=0.0005, slippage=0.0005):
    cash = init_cap
    position = 0
    equity = []
    for i in range(len(df)):
        price = df["adj_close"].iloc[i]
        sig = df[signal_col].iloc[i]
        target = 1 if sig==1 else (-1 if sig==-1 else position)
        if target != position:
            notional = abs(target - position) * price
            cost = notional * (fee + slippage)
            cash -= cost
            position = target
        equity.append(cash + position * price)
    eq = pd.Series(equity, index=df.index)
    returns = eq.pct_change().fillna(0)
    return eq, returns

# ============================
# BACKTEST METRICS
# ============================
def compute_metrics(eq, rets):
    total_days = len(rets)
    years = total_days / 252

    cagr = (eq.iloc[-1] / eq.iloc[0]) ** (1 / years) - 1
    vol = rets.std() * np.sqrt(252)
    sharpe = (rets.mean() * 252) / vol if vol > 0 else 0
    max_dd = (eq / eq.cummax() - 1).min()

    return {
        "CAGR": cagr,
        "Sharpe": sharpe,
        "Max Drawdown": max_dd,
    }
