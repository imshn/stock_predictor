# train_xgb.py
"""
Train XGBoost model for daily price predictions
Enhanced with multi-stock support
"""

import os
import json
import argparse
from joblib import dump
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
import xgboost as xgb

from features import fetch_bls, create_features
from config import get_xgb_path, get_scaler_path, get_features_path, STOCK_TICKERS


def train_xgb_model(ticker_symbol="BLS", verbose=True):
    """
    Train XGBoost model for a specific stock
    
    Args:
        ticker_symbol: Stock symbol ('BLS', 'BALKRISIND', etc.)
        verbose: Print training progress
    
    Returns:
        Dictionary with training metrics
    """
    ticker = STOCK_TICKERS.get(ticker_symbol, f"{ticker_symbol}.NS")
    
    if verbose:
        print(f"\n{'='*60}")
        print(f"Training XGBoost Model for {ticker_symbol} ({ticker})")
        print(f"{'='*60}\n")
    
    # Fetch data
    if verbose:
        print("Fetching stock data...")
    
    df = fetch_bls(ticker=ticker, interval="1d")
    
    if df.empty:
        print(f"ERROR: No data fetched for {ticker}")
        return None
    
    df = create_features(df, lags=10, is_intraday=False)
    
    if verbose:
        print(f"Fetched {len(df)} daily candles")
        print(f"Date range: {df.index[0]} to {df.index[-1]}\n")
    
    os.makedirs("models", exist_ok=True)

    # Feature selection
    feature_cols = [c for c in df.columns if c != "target"]
    
    # Remove non-lag return cols and raw OHLCV (to avoid leakage)
    drop_cols = ["return", "log_ret", "open", "high", "low", "adj_close", "volume"]
    features = [c for c in feature_cols if c not in drop_cols]
    
    if verbose:
        print(f"Selected {len(features)} features for training\n")

    # Train/test split (80/20)
    split = int(len(df) * 0.8)
    train = df.iloc[:split]
    test = df.iloc[split:]

    X_train = train[features].values
    X_test = test[features].values
    y_train = train["target"].values
    y_test = test["target"].values
    
    if verbose:
        print(f"Train size: {len(X_train)} samples")
        print(f"Test size: {len(X_test)} samples\n")

    # Scaling
    if verbose:
        print("Scaling features...")
    
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    # XGBoost model
    if verbose:
        print("Training XGBoost model...\n")

    model = xgb.XGBRegressor(
        n_estimators=500,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        tree_method="hist",
        random_state=42,
        verbosity=1 if verbose else 0
    )

    model.fit(
        X_train_s,
        y_train,
        eval_set=[(X_test_s, y_test)],
        callbacks=[
            xgb.callback.EarlyStopping(
                rounds=30,
                save_best=True,
                maximize=False
            )
        ]
    )

    # Evaluation
    train_preds = model.predict(X_train_s)
    test_preds = model.predict(X_test_s)
    
    train_mse = mean_squared_error(y_train, train_preds)
    test_mse = mean_squared_error(y_test, test_preds)
    train_mae = mean_absolute_error(y_train, train_preds)
    test_mae = mean_absolute_error(y_test, test_preds)

    if verbose:
        print("\n" + "="*60)
        print("XGBoost MODEL PERFORMANCE")
        print("="*60)
        print(f"Train MSE: {train_mse:.6f}")
        print(f"Test MSE:  {test_mse:.6f}")
        print(f"Train MAE: {train_mae:.6f}")
        print(f"Test MAE:  {test_mae:.6f}")
        print("="*60 + "\n")

    # Save artifacts with stock-specific naming
    model_path = get_xgb_path(ticker_symbol)
    scaler_path = get_scaler_path(ticker_symbol)
    features_path = get_features_path(ticker_symbol)
    
    dump(model, model_path)
    dump(scaler, scaler_path)
    with open(features_path, "w") as f:
        json.dump(features, f)

    if verbose:
        print(f"Model saved to: {model_path}")
        print(f"Scaler saved to: {scaler_path}")
        print(f"Features saved to: {features_path}\n")
    
    return {
        "ticker": ticker,
        "symbol": ticker_symbol,
        "train_mse": train_mse,
        "test_mse": test_mse,
        "train_mae": train_mae,
        "test_mae": test_mae,
        "n_features": len(features),
        "train_samples": len(X_train),
        "test_samples": len(X_test)
    }


def main():
    parser = argparse.ArgumentParser(description="Train XGBoost daily prediction model")
    parser.add_argument(
        "--ticker",
        type=str,
        default="BLS",
        choices=list(STOCK_TICKERS.keys()),
        help="Stock ticker symbol"
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Train models for all stocks"
    )
    
    args = parser.parse_args()
    
    if args.all:
        print("\nTraining XGBoost models for ALL stocks...")
        results = {}
        for symbol in STOCK_TICKERS.keys():
            result = train_xgb_model(symbol, verbose=True)
            if result:
                results[symbol] = result
        
        print("\n" + "="*60)
        print("SUMMARY - All Stocks")
        print("="*60)
        for symbol, result in results.items():
            print(f"{symbol}: Test MAE = {result['test_mae']:.6f}")
        print("="*60)
    else:
        train_xgb_model(args.ticker, verbose=True)


if __name__ == "__main__":
    main()
