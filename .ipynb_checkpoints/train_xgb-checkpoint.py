# train_xgb.py
import os, json
from joblib import dump
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
import xgboost as xgb

from features import fetch_bls, create_features

def main():
    os.makedirs("models", exist_ok=True)

    # 1) fetch and prepare
    df = fetch_bls()
    df = create_features(df, lags=10)

    # drop columns that are raw prices from features list (we'll predict log_ret next day)
    feature_cols = [c for c in df.columns if c not in ["target"]]
    # but we will exclude raw columns that leak next day: keep numeric columns only (we already use shifted lags)
    exclude = ["return", "log_ret"]
    features = [c for c in feature_cols if c not in exclude]

    # 2) train/test split (time-based)
    split = int(len(df) * 0.8)
    train = df.iloc[:split]
    test  = df.iloc[split:]

    X_train = train[features].values
    X_test  = test[features].values
    y_train = train["target"].values
    y_test  = test["target"].values

    # 3) scaler
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)

    # 4) xgboost
    model = xgb.XGBRegressor(
        n_estimators=500,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        tree_method="hist",
        random_state=42,
        verbosity=0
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


    # 5) eval
    preds = model.predict(X_test_s)
    mse = mean_squared_error(y_test, preds)
    mae = mean_absolute_error(y_test, preds)
    print("XGBoost MSE:", mse)
    print("XGBoost MAE:", mae)

    # 6) save model, scaler, features
    dump(model, "models/model_xgb.joblib")
    dump(scaler, "models/scaler.joblib")
    with open("models/features.json", "w") as f:
        json.dump(features, f)

    print("Saved models to models/")

if __name__ == "__main__":
    main()
