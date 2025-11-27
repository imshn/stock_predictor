# config.py
"""
Centralized configuration for Stock Predictor Dashboard
"""

import os

# ============================================================
# STOCK CONFIGURATIONS
# ============================================================
STOCKS = {
    "BLS": {
        "ticker": "BLS.NS",
        "name": "BLS International Services",
        "sector": "Business Services",
        "display_name": "BLS International"
    },
    "BALKRISIND": {
        "ticker": "BALKRISIND.NS",
        "name": "Balkrishna Industries",
        "sector": "Auto Components",
        "display_name": "Balkrishna Industries"
    }
}

# Stock symbols for easy iteration
STOCK_SYMBOLS = list(STOCKS.keys())
STOCK_TICKERS = {k: v["ticker"] for k, v in STOCKS.items()}

# ============================================================
# MODEL PATHS
# ============================================================
MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)

# XGBoost models (per stock)
def get_xgb_path(symbol):
    return os.path.join(MODEL_DIR, f"model_xgb_{symbol}.joblib")

def get_scaler_path(symbol):
    return os.path.join(MODEL_DIR, f"scaler_{symbol}.joblib")

def get_features_path(symbol):
    return os.path.join(MODEL_DIR, f"features_{symbol}.json")

# RL models (per stock)
def get_rl_path(symbol):
    return os.path.join(MODEL_DIR, f"ppo_{symbol}")

def get_rl_features_path(symbol):
    return os.path.join(MODEL_DIR, f"rl_features_{symbol}.json")

# Hourly prediction models (per stock)
def get_hourly_path(symbol):
    return os.path.join(MODEL_DIR, f"model_hourly_{symbol}.joblib")

def get_hourly_scaler_path(symbol):
    return os.path.join(MODEL_DIR, f"scaler_hourly_{symbol}.joblib")

def get_hourly_features_path(symbol):
    return os.path.join(MODEL_DIR, f"features_hourly_{symbol}.json")

# Open/Close prediction models (per stock)
def get_openclose_path(symbol):
    return os.path.join(MODEL_DIR, f"model_openclose_{symbol}.joblib")

def get_openclose_scaler_path(symbol):
    return os.path.join(MODEL_DIR, f"scaler_openclose_{symbol}.joblib")

def get_openclose_features_path(symbol):
    return os.path.join(MODEL_DIR, f"features_openclose_{symbol}.json")

# ============================================================
# TRADING PARAMETERS
# ============================================================
TRADING_CONFIG = {
    "initial_cash": 100000.0,
    "transaction_cost_pct": 0.0005,  # 0.05%
    "slippage_pct": 0.0005,          # 0.05%
    "stoploss_pct": 0.03,            # 3%
    "max_position_size": 1.0,        # 100% of portfolio
}

# ============================================================
# RL TRAINING PARAMETERS
# ============================================================
RL_CONFIG = {
    "seq_len": 20,
    "total_timesteps": 200000,
    "n_envs": 4,
    "batch_size": 64,
    "n_steps": 256,
    "learning_rate": 3e-4,
    "ent_coef": 0.01,
    "clip_range": 0.2,
    "n_epochs": 8,
}

# ============================================================
# CHART CONFIGURATIONS
# ============================================================
CHART_CONFIG = {
    "default_candles": 250,
    "min_candles": 50,
    "max_candles": 800,
    "candle_step": 25,
    "chart_height": 650,
    "indicator_height": 300,
}

# ============================================================
# AUTO-REFRESH SETTINGS
# ============================================================
REFRESH_CONFIG = {
    "auto_refresh_interval": 300,  # 5 minutes (300 seconds)
    "market_hours_start": 9,       # 9:15 AM IST (approximately)
    "market_hours_end": 15,        # 3:30 PM IST
}

# ============================================================
# FEATURE ENGINEERING PARAMETERS
# ============================================================
FEATURE_CONFIG = {
    "lags": 10,
    "rsi_period": 14,
    "sma_windows": [14, 50, 200],
    "ema_windows": [12, 26],
    "macd_fast": 12,
    "macd_slow": 26,
    "macd_signal": 9,
    "supertrend_period": 10,
    "supertrend_multiplier": 3.0,
    "bbands_period": 20,
    "bbands_std": 2,
}

# ============================================================
# UI THEME CONFIGURATION
# ============================================================
UI_THEME = {
    "primary_color": "#1f77b4",
    "success_color": "#2ecc71",
    "danger_color": "#e74c3c",
    "warning_color": "#f39c12",
    "info_color": "#3498db",
    "background_dark": "#0e1117",
    "card_background": "#262730",
    "text_primary": "#fafafa",
    "text_secondary": "#b0b0b0",
}

# ============================================================
# DATA INTERVALS
# ============================================================
DATA_INTERVALS = {
    "daily": "1d",
    "hourly": "1h",
    "30min": "30m",
    "15min": "15m",
}
