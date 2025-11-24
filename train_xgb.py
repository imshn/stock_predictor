# train_xgb.py
# Fully compatible with XGBoost 2.x (2.0.3), ml_env (NumPy 2.x), and features.py

import os
import json
from joblib import dump
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
import xgboost as xgb

from features import fetch_bls, create_features


def main():
    print("Fetching BLS data…")
    df = fetch_bls()
    df = create_features(df, lags=10)

    os.makedirs("models", exist_ok=True)

    # ----------------------
    # FEATURE SELECTION
    # ----------------------
    feature_cols = [c for c in df.columns if c != "target"]

    # remove non-lag return cols (to avoid leakage)
    drop_cols = ["return", "log_ret"]
    features = [c for c in feature_cols if c not in drop_cols]

    # ----------------------
    # TRAIN / TEST SPLIT
    # ----------------------
    split = int(len(df) * 0.8)
    train = df.iloc[:split]
    test = df.iloc[split:]

    X_train = train[features].values
    X_test = test[features].values
    y_train = train["target"].values
    y_test = test["target"].values

    # ----------------------
    # SCALING
    # ----------------------
    print("Scaling features…")
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    # ----------------------
    # XGBOOST MODEL (2.x)
    # ----------------------
    print("Training XGBoost 2.x model…")

    model = xgb.XGBRegressor(
        n_estimators=500,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        tree_method="hist",
        random_state=42,
        verbosity=1
    )

    # ✔✔✔ FIX: XGBoost 2.x ONLY SUPPORTS callbacks for early stopping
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

    # ----------------------
    # EVALUATION
    # ----------------------
    preds = model.predict(X_test_s)
    mse = mean_squared_error(y_test, preds)
    mae = mean_absolute_error(y_test, preds)

    print("\n===== MODEL PERFORMANCE =====")
    print(f"MSE: {mse}")
    print(f"MAE: {mae}")
    print("==============================\n")

    # ----------------------
    # SAVE ARTIFACTS
    # ----------------------
    print("Saving model & scaler…")

    dump(model, "models/model_xgb.joblib")
    dump(scaler, "models/scaler.joblib")

    with open("models/features.json", "w") as f:
        json.dump(features, f)

    print("Training COMPLETE. Files saved in /models/")


if __name__ == "__main__":
    main()
