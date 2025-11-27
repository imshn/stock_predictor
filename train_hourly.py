# train_hourly.py
"""
Train hourly prediction model for 1-hour ahead price forecasting
Use case: Predict price at 11 AM when app is started at 10 AM
"""

import os
import json
import argparse
import numpy as np
from joblib import dump
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
import xgboost as xgb
from features import fetch_bls, create_features
from config import (
    get_hourly_path, get_hourly_scaler_path, 
    get_hourly_features_path, STOCK_TICKERS
)

def train_hourly_model(ticker_symbol="BLS", verbose=True):
    """
    Train hourly prediction model for a specific stock
    
    Args:
        ticker_symbol: Stock symbol ('BLS', 'BALKRISIND', etc.)
        verbose: Print training progress
    
    Returns:
        Dictionary with training metrics
    """
    ticker = STOCK_TICKERS.get(ticker_symbol, f"{ticker_symbol}.NS")
    
    if verbose:
        print(f"\\n{'='*60}")
        print(f"Training Hourly Model for {ticker_symbol} ({ticker})")
        print(f"{'='*60}\\n")
    
    # Fetch hourly data (last 60 days)
    if verbose:
        print("Fetching hourly data...")
    
    df = fetch_bls(ticker=ticker, interval="1h")
    
    if df.empty:
        print(f"ERROR: No data fetched for {ticker}")
        return None
    
    if verbose:
        print(f"Fetched {len(df)} hourly candles")
        print(f"Date range: {df.index[0]} to {df.index[-1]}\\n")
    
    # Create features with intraday indicators
    if verbose:
        print("Engineering features...")
    
    df = create_features(df, lags=10, is_intraday=True)
    
    if verbose:
        print(f"Features created: {len(df.columns)} columns\\n")
    
    # Feature selection - exclude target and non-predictive columns
    exclude_cols = [
        "target", "target_1h", "return", "log_ret",
        "open", "high", "low", "adj_close", "volume"  # Raw OHLCV
    ]
    
    feature_cols = [c for c in df.columns if c not in exclude_cols]
    
    if verbose:
        print(f"Selected {len(feature_cols)} features for training")
        print(f"Sample features: {feature_cols[:10]}...\\n")
    
    # Train/test split (80/20)
    split_idx = int(len(df) * 0.8)
    train_df = df.iloc[:split_idx]
    test_df = df.iloc[split_idx:]
    
    X_train = train_df[feature_cols].values
    y_train = train_df["target"].values
    X_test = test_df[feature_cols].values
    y_test = test_df["target"].values
    
    if verbose:
        print(f"Train size: {len(X_train)} samples")
        print(f"Test size: {len(X_test)} samples\\n")# Scaling
    if verbose:
        print("Scaling features...")
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train XGBoost model optimized for hourly predictions
    if verbose:
        print("Training XGBoost model...\\n")
    
    model = xgb.XGBRegressor(
        n_estimators=300,
        learning_rate=0.03,
        max_depth=5,
        subsample=0.8,
        colsample_bytree=0.8,
        tree_method="hist",
        random_state=42,
        verbosity=1 if verbose else 0
    )
    
    model.fit(
        X_train_scaled,
        y_train,
        eval_set=[(X_test_scaled, y_test)],
        callbacks=[
            xgb.callback.EarlyStopping(
                rounds=30,
                save_best=True,
                maximize=False
            )
        ]
    )
    
    # Evaluate
    if verbose:
        print("\\nEvaluating model...")
    
    train_preds = model.predict(X_train_scaled)
    test_preds = model.predict(X_test_scaled)
    
    train_mse = mean_squared_error(y_train, train_preds)
    test_mse = mean_squared_error(y_test, test_preds)
    train_mae = mean_absolute_error(y_train, train_preds)
    test_mae = mean_absolute_error(y_test, test_preds)
    
    # Convert log returns to price accuracy
    # We predict the NEXT period's return, so to get predicted price:
    # predicted_price[t+1] = current_price[t] * exp(predicted_return[t])
    
    test_df_copy = test_df.copy()
    
    # Only calculate for periods where we have both current and next price
    if len(test_df_copy) > 1:
        # Get current prices (all but last)
        current_prices = test_df_copy['adj_close'].iloc[:-1].values
        # Get predicted returns (all but last, since last prediction has no actual next price)
        pred_returns = test_preds[:-1]
        # Get actual next prices (all but first)
        actual_next_prices = test_df_copy['adj_close'].iloc[1:].values
        
        # Calculate predicted next prices
        pred_next_prices = current_prices * np.exp(pred_returns)
        
        # Price prediction error (in %)
        price_errors = np.abs(pred_next_prices - actual_next_prices) / actual_next_prices * 100
        mean_price_error_pct = float(price_errors.mean())
    else:
        mean_price_error_pct = 0.0

    
    if verbose:
        print("\\n" + "="*60)
        print("HOURLY MODEL PERFORMANCE")
        print("="*60)
        print(f"Train MSE: {train_mse:.6f}")
        print(f"Test MSE:  {test_mse:.6f}")
        print(f"Train MAE: {train_mae:.6f}")
        print(f"Test MAE:  {test_mae:.6f}")
        print(f"\\nMean Price Prediction Error: {mean_price_error_pct:.2f}%")
        print(f"This means on average, the 1-hour price prediction is off by {mean_price_error_pct:.2f}%")
        print("="*60 + "\\n")
    
    # Save model artifacts
    model_path = get_hourly_path(ticker_symbol)
    scaler_path = get_hourly_scaler_path(ticker_symbol)
    features_path = get_hourly_features_path(ticker_symbol)
    
    dump(model, model_path)
    dump(scaler, scaler_path)
    with open(features_path, 'w') as f:
        json.dump(feature_cols, f)
    
    if verbose:
        print(f"Model saved to: {model_path}")
        print(f"Scaler saved to: {scaler_path}")
        print(f"Features saved to: {features_path}\\n")
    
    return {
        "ticker": ticker,
        "symbol": ticker_symbol,
        "train_mse": train_mse,
        "test_mse": test_mse,
        "train_mae": train_mae,
        "test_mae": test_mae,
        "mean_price_error_pct": mean_price_error_pct,
        "n_features": len(feature_cols),
        "train_samples": len(X_train),
        "test_samples": len(X_test)
    }

def main():
    parser = argparse.ArgumentParser(description="Train hourly prediction model")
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
        print("\\nTraining hourly models for ALL stocks...")
        results = {}
        for symbol in STOCK_TICKERS.keys():
            result = train_hourly_model(symbol, verbose=True)
            if result:
                results[symbol] = result
        
        print("\\n" + "="*60)
        print("SUMMARY - All Stocks")
        print("="*60)
        for symbol, result in results.items():
            print(f"{symbol}: Test MAE = {result['test_mae']:.6f}, "
                  f"Price Error = {result['mean_price_error_pct']:.2f}%")
        print("="*60)
    else:
        train_hourly_model(args.ticker, verbose=True)

if __name__ == "__main__":
    main()
