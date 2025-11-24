# =======================================================================
# BLS INTERNATIONAL — AI DASHBOARD (FIXED RL OBS BUILDER VERSION)
# =======================================================================

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objs as go
import time
import os
import json
import io

from joblib import load
from datetime import datetime

# Recurrent RL
from sb3_contrib import RecurrentPPO

# Local modules
from analytics import (
    supertrend,
    add_macd,
    add_rsi,
    compute_equity_curve,
    plot_equity_curve,
    run_backtest_with_costs,
    compute_metrics,
)
from features import fetch_bls, create_features


# ============================================================
# STREAMLIT CONFIG
# ============================================================
st.set_page_config(
    page_title="BLS AI Dashboard",
    layout="wide"
)

MODEL_DIR = "models"

XGB_PATH = os.path.join(MODEL_DIR, "model_xgb.joblib")
SCALER_PATH = os.path.join(MODEL_DIR, "scaler.joblib")
FEATURES_PATH = os.path.join(MODEL_DIR, "features.json")

RL_PATH = os.path.join(MODEL_DIR, "ppo_bls")
RL_FEATURES_PATH = os.path.join(MODEL_DIR, "rl_features.json")

# ============================================================
# SIDEBAR
# ============================================================
st.sidebar.title("Controls")

range_choice = st.sidebar.selectbox(
    "Range", ["3mo", "6mo", "1y", "2y", "max"], index=4
)

model_choice = st.sidebar.selectbox(
    "Model", ["XGBoost", "Recurrent PPO"], index=1
)

signal_threshold = st.sidebar.slider(
    "XGB threshold (%)", 0.1, 5.0, 0.8
) / 100.0

candle_count = st.sidebar.slider(
    "Candles", 50, 800, 250, step=25
)

auto_refresh = st.sidebar.checkbox("Auto-refresh (60s)", value=False)

rsi_period = st.sidebar.slider("RSI period", 7, 21, 14)
st_period = st.sidebar.slider("Supertrend period", 5, 50, 10)
st_mult = st.sidebar.slider("Supertrend multiplier", 1.0, 5.0, 3.0)


# ============================================================
# AUTO REFRESH ENGINE
# ============================================================
if auto_refresh:
    now = time.time()
    last = st.session_state.get("last_refresh", 0)
    if now - last > 60:
        st.session_state["last_refresh"] = now
        st.rerun()


# ============================================================
# HELPERS
# ============================================================
def compute_start(period):
    t = pd.Timestamp.today()
    if period == "3mo": return t - pd.DateOffset(months=3)
    if period == "6mo": return t - pd.DateOffset(months=6)
    if period == "1y": return t - pd.DateOffset(years=1)
    if period == "2y": return t - pd.DateOffset(years=2)
    return "2016-01-01"


@st.cache_resource(ttl=300)
def load_xgb():
    try:
        model = load(XGB_PATH)
        scaler = load(SCALER_PATH)
        features = json.load(open(FEATURES_PATH))
        return model, scaler, features
    except:
        return None, None, None


@st.cache_resource(ttl=300)
def load_rl():
    try:
        model = RecurrentPPO.load(RL_PATH, device="cpu")
        feats = json.load(open(RL_FEATURES_PATH))
        return model, feats
    except Exception as e:
        st.warning(f"RL load failed: {e}")
        return None, None


# ============================================================
# FETCH DATA
# ============================================================
st.title("BLS International — AI Dashboard")

start_date = compute_start(range_choice)
df = fetch_bls(start=start_date)
df = create_features(df, lags=10)

df = add_rsi(df, period=rsi_period)
df = add_macd(df)
df = supertrend(df, period=st_period, multiplier=st_mult)

if df.empty:
    st.error("No data.")
    st.stop()


# ============================================================
# XGBOOST
# ============================================================
xgb_model, xgb_scaler, xgb_features = load_xgb()

if xgb_model:
    try:
        X = df[xgb_features].values
        Xs = xgb_scaler.transform(X)
        preds = xgb_model.predict(Xs)
        df["pred_return"] = preds
    except:
        df["pred_return"] = 0
else:
    df["pred_return"] = 0

df["xgb_sig"] = df["pred_return"].apply(
    lambda x: 1 if x > signal_threshold else (-1 if x < -signal_threshold else 0)
)

df["macd_sig"] = df["macd_cross"].apply(
    lambda x: 1 if x > 0 else (-1 if x < 0 else 0)
)

df["st_sig"] = df["st_signal"]

df["ensemble_score"] = df["xgb_sig"] + df["macd_sig"] + df["st_sig"]
df["ensemble_signal"] = df["ensemble_score"].apply(
    lambda x: 1 if x >= 2 else (-1 if x <= -2 else 0)
)

eq, rets = run_backtest_with_costs(df, "ensemble_signal")
metrics = compute_metrics(eq, rets)


# ============================================================
# LAYOUT
# ============================================================
col_main, col_side = st.columns([3, 1])

# ============================================================
# CANDLE CHART
# ============================================================
with col_main:

    st.subheader("Candlesticks")

    dplot = df.iloc[-candle_count:]
    fig = go.Figure()

    fig.add_trace(go.Candlestick(
        x=dplot.index,
        open=dplot["open"], high=dplot["high"],
        low=dplot["low"], close=dplot["adj_close"]
    ))

    if "sma_14" in dplot:
        fig.add_trace(go.Scatter(
            x=dplot.index, y=dplot["sma_14"],
            name="SMA14", line=dict(color="blue")
        ))

    fig.add_trace(go.Scatter(
        x=dplot.index, y=dplot["supertrend"],
        name="Supertrend", line=dict(color="purple")
    ))

    fig.update_layout(xaxis_rangeslider_visible=False, height=650)
    st.plotly_chart(fig, use_container_width=True)

    # MACD
    st.subheader("MACD Histogram")
    fig_m = go.Figure()
    fig_m.add_trace(go.Bar(
        x=df.index[-200:],
        y=df["macd_hist"].iloc[-200:]
    ))
    st.plotly_chart(fig_m, use_container_width=True)

    # RSI
    st.subheader("RSI")
    fig_r = go.Figure()
    fig_r.add_trace(go.Scatter(
        x=df.index[-200:], y=df["rsi"].iloc[-200:]
    ))
    fig_r.update_yaxes(range=[0, 100])
    st.plotly_chart(fig_r, use_container_width=True)


# ============================================================
# SIDE PANEL
# ============================================================
with col_side:

    st.subheader("Current Price")
    last_price = float(df["adj_close"].iloc[-1])
    st.metric("Last", f"₹{last_price:.2f}")

    # ------------------------------------------------------------
    # XGB PRED
    # ------------------------------------------------------------
    if xgb_model:
        last_row = df.iloc[-1:][xgb_features].values
        pred_ret = float(xgb_model.predict(xgb_scaler.transform(last_row))[0])
        pred_price = last_price * np.exp(pred_ret)

        if model_choice == "XGBoost":
            st.metric("XGB Next Price", f"₹{pred_price:.2f}",
                      delta=f"{pred_ret*100:.2f}%")

    # ------------------------------------------------------------
    # RL PRED (FIXED OBS BUILDER)
    # ------------------------------------------------------------
    if model_choice == "Recurrent PPO":

        rl_model, rl_feats = load_rl()

        if rl_model is not None:

            seq_len = 20
            required_obs = rl_model.observation_space.shape[0]

            seq = df[rl_feats].iloc[-seq_len:].values.astype(np.float32)
            seq_flat = seq.flatten()

            cash = np.array([0.1], dtype=np.float32)
            pos = np.array([0.0], dtype=np.float32)

            obs = np.concatenate([seq_flat, cash, pos]).astype(np.float32)

            if len(obs) < required_obs:
                obs = np.pad(obs, (0, required_obs - len(obs)), mode='constant')
            elif len(obs) > required_obs:
                obs = obs[:required_obs]

            action, _ = rl_model.predict(obs, deterministic=True)

            action_map = {0: "SELL", 1: "HOLD", 2: "BUY"}
            st.metric("RL Action", action_map[int(action)])

        else:
            st.warning("RL model not loaded.")

    st.subheader("Ensemble Metrics")
    st.write(metrics)

    st.subheader("Indicators")
    st.write({
        "RSI": float(df["rsi"].iloc[-1]),
        "MACD hist": float(df["macd_hist"].iloc[-1]),
        "Supertrend dir": int(df["supertrend_dir"].iloc[-1]),
    })

    buf = io.StringIO()
    df.to_csv(buf)
    st.download_button("Download CSV", buf.getvalue(),
                       "bls_data.csv")


# ============================================================
# EQUITY CURVE
# ============================================================
st.markdown("---")
st.subheader("Equity Curve")

eq_df = compute_equity_curve(rets)
fig_eq = plot_equity_curve(eq_df)
st.plotly_chart(fig_eq, use_container_width=True)

if st.button("Refresh"):
    st.rerun()
