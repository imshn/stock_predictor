# app.py
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objs as go
from datetime import datetime
from joblib import load
import json

from features import fetch_bls, create_features

st.set_page_config(layout="wide", page_title="BLS Live Predictor", initial_sidebar_state="expanded")

# Sidebar controls
st.sidebar.header("Controls")
period = st.sidebar.selectbox("Historic range", ["3mo","6mo","1y","2y","max"], index=4)
hours_refresh = st.sidebar.slider("Auto-refresh interval (seconds, 0=off)", 0, 600, 0, 10)
predict_method = st.sidebar.selectbox("Model", ["XGBoost (fast)"], index=0)

st.title("BLS International — Live predictor (XGBoost)")
st.markdown("Candlestick chart + indicators + next-day prediction. Run `train_xgb.py` to retrain the model.")

# Load model & artifacts
MODEL_PATH = "models/model_xgb.joblib"
SCALER_PATH = "models/scaler.joblib"
FEATURES_PATH = "models/features.json"

@st.cache_resource
def load_model():
    model = load(MODEL_PATH)
    scaler = load(SCALER_PATH)
    with open(FEATURES_PATH, "r") as f:
        features = json.load(f)
    return model, scaler, features

model, scaler, features = load_model()

# helper to fetch with nice range
def fetch_range(period):
    today = datetime.today().date()
    if period == "3mo":
        start = pd.Timestamp(today) - pd.DateOffset(months=3)
    elif period == "6mo":
        start = pd.Timestamp(today) - pd.DateOffset(months=6)
    elif period == "1y":
        start = pd.Timestamp(today) - pd.DateOffset(years=1)
    elif period == "2y":
        start = pd.Timestamp(today) - pd.DateOffset(years=2)
    else:
        start = "2016-01-01"
    return start

start = fetch_range(period)
df = fetch_bls(start=start)
df = create_features(df, lags=10)

# layout: left chart, right info
col1, col2 = st.columns([3,1])

with col1:
    st.subheader("Price chart (candlestick)")
    plot_df = df.copy().iloc[-200:]  # last 200 candles
    fig = go.Figure()
    fig.add_trace(go.Candlestick(
        x=plot_df.index,
        open=plot_df.get("open", plot_df["adj_close"]),
        high=plot_df.get("high", plot_df["adj_close"]),
        low=plot_df.get("low", plot_df["adj_close"]),
        close=plot_df["adj_close"],
        name="price"
    ))
    # add 14-day SMA
    if "sma_14" in plot_df.columns:
        fig.add_trace(go.Scatter(x=plot_df.index, y=plot_df["sma_14"], name="SMA(14)", line=dict(width=1.2)))
    # add RSI subplot as annotation
    fig.update_layout(xaxis_rangeslider_visible=False, height=600)
    st.plotly_chart(fig, use_container_width=True)

with col2:
    st.subheader("Model & prediction")
    st.write("Model: XGBoost (trained locally)")
    # prepare last row for prediction
    last_row = df.iloc[-1:][features]
    Xs = scaler.transform(last_row.values)
    pred_return = float(model.predict(Xs)[0])
    last_price = float(df["adj_close"].iloc[-1])
    next_price = last_price * np.exp(pred_return)

    st.metric("Last price", f"₹{last_price:.2f}")
    st.metric("Pred next price", f"₹{next_price:.2f}", delta=f"{pred_return*100:.2f}%")

    st.write("Prediction details")
    st.write({"pred_return": pred_return, "pred_price": next_price})

    # Show recent evaluation (simple)
    st.markdown("### Recent model performance (holdout)")
    # compute simple test eval quickly (uses final 20% as holdout)
    split = int(len(df) * 0.8)
    test_df = df.iloc[split:]
    X_test = scaler.transform(test_df[features].values)
    y_test = test_df["target"].values
    preds = model.predict(X_test)
    from sklearn.metrics import mean_squared_error, mean_absolute_error
    mse = mean_squared_error(y_test, preds)
    mae = mean_absolute_error(y_test, preds)
    st.write({"mse": float(mse), "mae": float(mae)})

st.markdown("---")
st.write("Tip: click the Refresh button after retraining or to check live price.")
if st.button("Refresh / Recompute"):
    st.cache_resource.clear()
    st.experimental_rerun()
