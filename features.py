# features.py
import numpy as np
import pandas as pd
from ta.trend import SMAIndicator
from ta.momentum import RSIIndicator
from ta.volume import OnBalanceVolumeIndicator

def fetch_bls(start="2016-01-01", end=None, ticker="BLS.NS", interval="1d"):
    """
    Fetch stock data with support for multiple tickers and intervals
    
    Args:
        start: Start date (YYYY-MM-DD format or pandas-compatible)
        end: End date (optional)
        ticker: Stock ticker symbol (e.g., "BLS.NS", "BALKRISIND.NS")
        interval: Data interval - "1d" for daily, "1h" for hourly, "30m", "15m", etc.
    
    Returns:
        DataFrame with OHLCV data and adj_close column
    """
    import yfinance as yf
    
    # For hourly data, limit the period to avoid too much data
    if interval in ["1h", "30m", "15m", "5m"]:
        # yfinance limits: max 730 days for hourly data
        if start == "2016-01-01":
            # Use last 60 days for intraday data
            start = pd.Timestamp.today() - pd.DateOffset(days=60)
    
    try:
        df = yf.download(ticker, start=start, end=end, interval=interval, progress=False, auto_adjust=True)
        
        if df.empty:
            raise ValueError(f"No data fetched for {ticker}")
        
        print(f"Fetched {df.shape[0]} rows for {ticker} at {interval} interval")
        
        # Flatten MultiIndex (yfinance sometimes returns MultiIndex)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = [col[0].lower() for col in df.columns]
        
        # Use close as adj_close (auto_adjust=True)
        if "close" in df.columns and "adj_close" not in df.columns:
            df = df.rename(columns={"close": "adj_close"})
        
        # Unify column names
        df.columns = [c.lower().replace(" ", "") for c in df.columns]
        
        return df.dropna()
    
    except Exception as e:
        print(f"Error fetching data for {ticker}: {e}")
        return pd.DataFrame()

def create_features(df, lags=10, is_intraday=False):
    """
    Create features for machine learning models
    
    Args:
        df: DataFrame with OHLCV data
        lags: Number of lag features to create
        is_intraday: Whether this is intraday (hourly) data
    
    Returns:
        DataFrame with engineered features
    """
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
    
    # Additional technical indicators
    from ta.volatility import BollingerBands
    from ta.trend import EMAIndicator
    
    # Bollinger Bands
    bb = BollingerBands(df["adj_close"], window=20, window_dev=2)
    df["bb_high"] = bb.bollinger_hband()
    df["bb_low"] = bb.bollinger_lband()
    df["bb_mid"] = bb.bollinger_mavg()
    df["bb_width"] = (df["bb_high"] - df["bb_low"]) / df["bb_mid"]
    
    # EMA
    df["ema_12"] = EMAIndicator(df["adj_close"], window=12).ema_indicator()
    df["ema_26"] = EMAIndicator(df["adj_close"], window=26).ema_indicator()
    
    # Volatility
    df["volatility"] = df["return"].rolling(window=20).std()
    
    # Price position relative to high/low
    df["high_low_ratio"] = (df["adj_close"] - df["low"]) / (df["high"] - df["low"] + 1e-8)
    
    # Volume features
    df["volume_sma"] = df["volume"].rolling(window=20).mean()
    df["volume_ratio"] = df["volume"] / (df["volume_sma"] + 1e-8)
    
    # Time-based features for intraday data
    if is_intraday and isinstance(df.index, pd.DatetimeIndex):
        df["hour"] = df.index.hour
        df["minute"] = df.index.minute
        df["day_of_week"] = df.index.dayofweek
        
        # Market hours indicators (IST: 9:15 AM - 3:30 PM)
        df["market_open_proximity"] = np.abs(df["hour"] - 9.25)
        df["market_close_proximity"] = np.abs(df["hour"] - 15.5)
        df["is_market_hours"] = ((df["hour"] >= 9) & (df["hour"] <= 15)).astype(int)

    # next period target (for daily: next day, for hourly: next hour)
    df["target"] = df["log_ret"].shift(-1)
    
    # For hourly data, also create next open/close targets
    if is_intraday:
        df["target_1h"] = df["log_ret"].shift(-1)  # Next hour return
        # Next session open/close (more complex, requires daily aggregation)
        # We'll handle this in a separate training script

    return df.dropna()
