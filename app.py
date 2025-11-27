# app.py
"""
Enhanced Stock Predictor Dashboard
Multi-stock support with BLS and BALKRISIND
Live candlestick charts with hourly predictions
RL-based trading signals with risk management
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import time
import io
from datetime import datetime

# Local modules
from analytics import (
    supertrend, add_macd, add_rsi,
    compute_equity_curve, plot_equity_curve,
    run_backtest_with_costs, compute_metrics,
)
from features import fetch_bls, create_features
from config import STOCKS, STOCK_SYMBOLS, STOCK_TICKERS, CHART_CONFIG, REFRESH_CONFIG
from models_manager import models_manager
from signals import TradingSignalGenerator

# ============================================================
# PAGE CONFIG
# ============================================================
st.set_page_config(
    page_title="AI Stock Predictor",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better UI
st.markdown("""
<style>
    /* Main background and text */  
    .main {
        background-color: #0e1117;
    }
    
    /* Metric cards */
    [data-testid="stMetricValue"] {
        font-size: 28px;
        font-weight: 600;
    }
    
    /* Headers */
    h1 {
        color: #fafafa;
        font-weight: 700;
        padding-bottom: 10px;
        border-bottom: 3px solid #1f77b4;
    }
    
    h2, h3 {
        color: #fafafa;
        font-weight: 600;
        margin-top: 20px;
    }
    
    /* Sidebar */
    .css-1d391kg {
        background-color: #262730;
    }
    
    /* Signal cards */
    .signal-card {
        padding: 20px;
        border-radius: 10px;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        margin: 10px 0;
        box-shadow: 0 4px 6px rgba(0,0,0,0.3);
    }
    
    .buy-signal {
        background: linear-gradient(135deg, #56ab2f 0%, #a8e063 100%);
    }
    
    .sell-signal {
        background: linear-gradient(135deg, #eb3349 0%, #f45c43 100%);
    }
    
    .hold-signal {
        background: linear-gradient(135deg, #f2994a 0%, #f2c94c 100%);
    }
    
    /* Buttons */
    .stButton>button {
        width: 100%;
        border-radius: 8px;
        height: 3em;
        background-color: #1f77b4;
        color: white;
        font-weight: 600;
    }
    
    .stButton>button:hover {
        background-color: #155a8a;
        border-color: #155a8a;
    }
</style>
""", unsafe_allow_html=True)

# ============================================================
# SIDEBAR CONTROLS
# ============================================================
st.sidebar.title("📊 Dashboard Controls")

# Stock selector
selected_symbol = st.sidebar.selectbox(
    "Select Stock",
    options=STOCK_SYMBOLS,
    format_func=lambda x: f"{STOCKS[x]['display_name']} ({STOCK_TICKERS[x]})",
    index=0
)

stock_info = STOCKS[selected_symbol]
ticker = stock_info["ticker"]

st.sidebar.markdown(f"""
**Company:** {stock_info['name']}  
**Sector:** {stock_info['sector']}  
**Ticker:** {ticker}
""")

st.sidebar.markdown("---")

# Data range
range_choice = st.sidebar.selectbox(
    "Data Range",
    ["3mo", "6mo", "1y", "2y", "Max"],
    index=4
)

# Interval selection
interval_choice = st.sidebar.selectbox(
    "Data Interval",
    ["Daily", "Hourly"],
    index=0
)

interval_map = {"Daily": "1d", "Hourly": "1h"}
interval = interval_map[interval_choice]

# Chart settings
st.sidebar.markdown("### Chart Settings")

candle_count = st.sidebar.slider(
    "Number of Candles",
    CHART_CONFIG["min_candles"],
    CHART_CONFIG["max_candles"],
    CHART_CONFIG["default_candles"],
    step=CHART_CONFIG["candle_step"]
)

show_volume = st.sidebar.checkbox("Show Volume", value=True)
show_indicators = st.sidebar.checkbox("Show Technical Indicators", value=True)

# Technical indicator parameters
if show_indicators:
    st.sidebar.markdown("### Indicator Parameters")
    rsi_period = st.sidebar.slider("RSI Period", 7, 21, 14)
    st_period = st.sidebar.slider("Supertrend Period", 5, 50, 10)
    st_mult = st.sidebar.slider("Supertrend Multiplier", 1.0, 5.0, 3.0)
else:
    rsi_period = 14
    st_period = 10
    st_mult = 3.0

# Auto-refresh
st.sidebar.markdown("---")
auto_refresh = st.sidebar.checkbox(
    f"Auto-refresh ({REFRESH_CONFIG['auto_refresh_interval']//60} min)",
    value=False
)

if auto_refresh:
    now = time.time()
    last = st.session_state.get("last_refresh", 0)
    if now - last > REFRESH_CONFIG["auto_refresh_interval"]:
        st.session_state["last_refresh"] = now
        st.rerun()

# ============================================================
# HELPER FUNCTIONS
# ============================================================
def compute_start(period):
    t = pd.Timestamp.today()
    if period == "3mo": return t - pd.DateOffset(months=3)
    if period == "6mo": return t - pd.DateOffset(months=6)
    if period == "1y": return t - pd.DateOffset(years=1)
    if period == "2y": return t - pd.DateOffset(years=2)
    return "2016-01-01"

# ============================================================
# MAIN TITLE
# ============================================================
st.title(f"🤖 AI Stock Predictor - {stock_info['display_name']}")
st.markdown(f"*Real-time predictions powered by XGBoost, LSTM, and Reinforcement Learning*")

# ============================================================
# FETCH DATA
# ============================================================
with st.spinner(f"Fetching {interval_choice.lower()} data for {stock_info['display_name']}..."):
    start_date = compute_start(range_choice)
    df = fetch_bls(start=start_date, ticker=ticker, interval=interval)
    
    if df.empty:
        st.error(f"❌ No data available for {ticker}. Please try a different stock or time range.")
        st.stop()
    
    is_intraday = (interval == "1h")
    df = create_features(df, lags=10, is_intraday=is_intraday)
    df = add_rsi(df, period=rsi_period)
    df = add_macd(df)
    df = supertrend(df, period=st_period, multiplier=st_mult)

# ============================================================
# LOAD MODELS
# ============================================================
# XGBoost for daily predictions
xgb_model, xgb_scaler, xgb_features = models_manager.load_xgb_model(selected_symbol)

# Hourly model (if available)
hourly_model, hourly_scaler, hourly_features = models_manager.load_hourly_model(selected_symbol)

# RL model
rl_model, rl_features = models_manager.load_rl_model(selected_symbol)

# ============================================================
# PREDICTIONS
# ============================================================
last_price = float(df["adj_close"].iloc[-1])
predictions = {}

# Daily XGB prediction
if xgb_model and xgb_features:
    try:
        last_row = df.iloc[-1:][xgb_features].values
        pred_ret = float(xgb_model.predict(xgb_scaler.transform(last_row))[0])
        pred_price = last_price * np.exp(pred_ret)
        predictions["daily"] = pred_price
    except Exception as e:
        st.warning(f"XGB prediction failed: {e}")
        predictions["daily"] = None
else:
    predictions["daily"] = None

# Hourly prediction
if hourly_model and hourly_features and interval == "1h":
    try:
        last_row_hourly = df.iloc[-1:][hourly_features].values
        pred_ret_hourly = float(hourly_model.predict(hourly_scaler.transform(last_row_hourly))[0])
        pred_price_hourly = last_price * np.exp(pred_ret_hourly)
        predictions["hourly"] = pred_price_hourly
    except Exception as e:
        st.warning(f"Hourly prediction failed: {e}")
        predictions["hourly"] = None
else:
    predictions["hourly"] = None

# RL Action
rl_action = None
if rl_model and rl_features:
    try:
        seq_len = 20
        required_obs = rl_model.observation_space.shape[0]
        
        seq = df[rl_features].iloc[-seq_len:].values.astype(np.float32)
        seq_flat = seq.flatten()
        
        cash = np.array([0.1], dtype=np.float32)
        pos = np.array([0.0], dtype=np.float32)
        
        obs = np.concatenate([seq_flat, cash, pos]).astype(np.float32)
        
        if len(obs) < required_obs:
            obs = np.pad(obs, (0, required_obs - len(obs)), mode='constant')
        elif len(obs) > required_obs:
            obs = obs[:required_obs]
        
        action, _ = rl_model.predict(obs, deterministic=True)
        rl_action = int(action)
    except Exception as e:
        st.warning(f"RL prediction failed: {e}")
        rl_action = None

# ============================================================
# TRADING SIGNAL GENERATION
# ============================================================
signal_generator = TradingSignalGenerator()
trading_signal = signal_generator.generate_signal(
    current_price=last_price,
    predictions=predictions,
    df=df,
    rl_action=rl_action
)

# ============================================================
# LAYOUT: Main Chart + Sidebar Metrics
# ============================================================
col_main, col_side = st.columns([3, 1])

# ============================================================
# MAIN CHART
# ============================================================
with col_main:
    st.subheader(f"📈 {interval_choice} Candlestick Chart")
    
    dplot = df.iloc[-candle_count:]
    
    # Create subplots
    if show_volume:
        fig = make_subplots(
            rows=2, cols=1,
            shared_xaxes=True,
            vertical_spacing=0.03,
            row_heights=[0.7, 0.3],
            subplot_titles=("Price", "Volume")
        )
    else:
        fig = go.Figure()
    
    # Candlestick
    candlestick = go.Candlestick(
        x=dplot.index,
        open=dplot["open"],
        high=dplot["high"],
        low=dplot["low"],
        close=dplot["adj_close"],
        name="Price",
        increasing_line_color='#26a69a',
        decreasing_line_color='#ef5350'
    )
    
    if show_volume:
        fig.add_trace(candlestick, row=1, col=1)
    else:
        fig.add_trace(candlestick)
    
    # Technical indicators
    if show_indicators:
        if "sma_14" in dplot.columns:
            trace_row = 1 if show_volume else None
            fig.add_trace(go.Scatter(
                x=dplot.index,
                y=dplot["sma_14"],
                name="SMA 14",
                line=dict(color="#2196F3", width=1.5)
            ), row=trace_row, col=1)
        
        if "ema_26" in dplot.columns:
            trace_row = 1 if show_volume else None
            fig.add_trace(go.Scatter(
                x=dplot.index,
                y=dplot["ema_26"],
                name="EMA 26",
                line=dict(color="#FF9800", width=1.5, dash='dash')
            ), row=trace_row, col=1)
        
        if "supertrend" in dplot.columns:
            trace_row = 1 if show_volume else None
            fig.add_trace(go.Scatter(
                x=dplot.index,
                y=dplot["supertrend"],
                name="Supertrend",
                line=dict(color="#9C27B0", width=2)
            ), row=trace_row, col=1)
    
    # Volume bars
    if show_volume:
        colors = ['#26a69a' if row['adj_close'] >= row['open'] else '#ef5350' 
                 for idx, row in dplot.iterrows()]
        
        fig.add_trace(go.Bar(
            x=dplot.index,
            y=dplot["volume"],
            name="Volume",
            marker_color=colors,
            showlegend=False
        ), row=2, col=1)
    
    # Update layout
    fig.update_layout(
        height=CHART_CONFIG["chart_height"],
        xaxis_rangeslider_visible=False,
        template="plotly_dark",
        hovermode='x unified',
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1
        ),
        margin=dict(l=50, r=50, t=50, b=50)
    )
    
    fig.update_xaxes(showgrid=True, gridwidth=0.5, gridcolor='#2f3136')
    fig.update_yaxes(showgrid=True, gridwidth=0.5, gridcolor='#2f3136')
    
    st.plotly_chart(fig, use_container_width=True)

# ============================================================
# SIDE PANEL: Metrics & Signals
# ============================================================
with col_side:
    # Current Price
    st.subheader("💰 Current Price")
    price_change = df["adj_close"].pct_change().iloc[-1] * 100
    st.metric(
        "Last Price",
        f"₹{last_price:.2f}",
        delta=f"{price_change:+.2f}%"
    )
    
    st.markdown("---")
    
    # Trading Signal
    st.subheader("🎯 Trading Signal")
    
    signal_color_map = {
        "BUY": "#26a69a",
        "SELL": "#ef5350",
        "HOLD": "#FF9800"
    }
    
    signal_emoji_map = {
        "BUY": "🟢",
        "SELL": "🔴",
        "HOLD": "🟡"
    }
    
    signal = trading_signal["signal"]
    signal_color = signal_color_map.get(signal, "#666")
    signal_emoji = signal_emoji_map.get(signal, "⚪")
    
    st.markdown(f"""
    <div style='background-color: {signal_color}20; padding: 20px; border-radius: 10px; 
                border-left: 5px solid {signal_color}; margin-bottom: 15px;'>
        <h2 style='color: {signal_color}; margin: 0;'>{signal_emoji} {signal}</h2>
        <p style='font-size: 18px; margin: 5px 0;'>Confidence: <strong>{trading_signal['confidence']}%</strong></p>
    </div>
    """, unsafe_allow_html=True)
    
    # Signal Details
    if signal != "HOLD":
        st.markdown("#### 📋 Trade Setup")
        
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Entry", f"₹{trading_signal['entry_price']}")
            if trading_signal['stop_loss']:
                st.metric("Stop Loss", f"₹{trading_signal['stop_loss']}")
        
        with col2:
            if trading_signal['take_profit_1']:
                st.metric("Target 1", f"₹{trading_signal['take_profit_1']}")
            st.metric("Position Size", f"{trading_signal['position_size']}%")
        
        if trading_signal['risk_reward_ratio']:
            st.info(f"**Risk/Reward:** 1:{trading_signal['risk_reward_ratio']:.2f}")
    
    st.markdown("---")
    
    # Price Predictions
    st.subheader("🔮 Price Predictions")
    
    if predictions["hourly"] and interval == "1h":
        hourly_change = (predictions["hourly"] - last_price) / last_price * 100
        st.metric(
            "Next Hour",
            f"₹{predictions['hourly']:.2f}",
            delta=f"{hourly_change:+.2f}%"
        )
    
    if predictions["daily"]:
        daily_change = (predictions["daily"] - last_price) / last_price * 100
        st.metric(
            "Next Day",
            f"₹{predictions['daily']:.2f}",
            delta=f"{daily_change:+.2f}%"
        )
    
    if not predictions["hourly"] and not predictions["daily"]:
        st.info("Train models to see predictions")
    
    st.markdown("---")
    
    # RL Action
    if rl_action is not None:
        action_map = {0: "SELL", 1: "HOLD", 2: "BUY"}
        action_color_map = {0: "#ef5350", 1: "#FF9800", 2: "#26a69a"}
        
        rl_signal = action_map[rl_action]
        rl_color = action_color_map[rl_action]
        
        st.subheader("🤖 RL Agent")
        st.markdown(f"""
        <div style='background-color: {rl_color}30; padding: 15px; border-radius: 8px;'>
            <p style='margin: 0; font-size: 16px;'>Action: <strong style='color: {rl_color};'>{rl_signal}</strong></p>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("---")
    
    # Technical Indicators
    st.subheader("📊 Indicators")
    
    indicators = {}
    if "rsi" in df.columns:
        indicators["RSI"] = f"{df['rsi'].iloc[-1]:.2f}"
    if "macd_hist" in df.columns:
        indicators["MACD Hist"] = f"{df['macd_hist'].iloc[-1]:.4f}"
    if "supertrend_dir" in df.columns:
        indicators["Supertrend"] = "Bullish" if df["supertrend_dir"].iloc[-1] == 1 else "Bearish"
    if "bb_width" in df.columns:
        indicators["BB Width"] = f"{df['bb_width'].iloc[-1]:.4f}"
    
    for key, value in indicators.items():
        st.text(f"{key}: {value}")
    
    st.markdown("---")
    
    # Download Data
    st.subheader("💾 Export")
    buf = io.StringIO()
    df.to_csv(buf)
    st.download_button(
        "Download CSV",
        buf.getvalue(),
        f"{ticker}_{interval}_data.csv",
        mime="text/csv"
    )

# ============================================================
# ADDITIONAL CHARTS (Full Width)
# ============================================================
st.markdown("---")

# RSI Chart
if "rsi" in df.columns:
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📉 RSI (Relative Strength Index)")
        fig_rsi = go.Figure()
        
        fig_rsi.add_trace(go.Scatter(
            x=df.index[-200:],
            y=df["rsi"].iloc[-200:],
            name="RSI",
            line=dict(color="#2196F3", width=2)
        ))
        
        # Overbought/Oversold lines
        fig_rsi.add_hline(y=70, line_dash="dash", line_color="red", annotation_text="Overbought")
        fig_rsi.add_hline(y=30, line_dash="dash", line_color="green", annotation_text="Oversold")
        
        fig_rsi.update_yaxes(range=[0, 100])
        fig_rsi.update_layout(
            height=CHART_CONFIG["indicator_height"],
            template="plotly_dark",
            hovermode='x unified',
            margin=dict(l=50, r=50, t=30, b=50)
        )
        
        st.plotly_chart(fig_rsi, use_container_width=True)
    
    # MACD Chart
    with col2:
        if "macd_hist" in df.columns:
            st.subheader("📊 MACD Histogram")
            fig_macd = go.Figure()
            
            colors = ['green' if val >= 0 else 'red' for val in df["macd_hist"].iloc[-200:]]
            
            fig_macd.add_trace(go.Bar(
                x=df.index[-200:],
                y=df["macd_hist"].iloc[-200:],
                name="MACD Histogram",
                marker_color=colors
            ))
            
            fig_macd.update_layout(
                height=CHART_CONFIG["indicator_height"],
                template="plotly_dark",
                hovermode='x unified',
                margin=dict(l=50, r=50, t=30, b=50)
            )
            
            st.plotly_chart(fig_macd, use_container_width=True)

# ============================================================
# FOOTER
# ============================================================
st.markdown("---")
col1, col2, col3 = st.columns(3)

with col1:
    if st.button("🔄 Refresh Data"):
        st.rerun()

with col2:
    st.markdown(f"**Last Updated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

with col3:
    st.markdown(f"**Data Points:** {len(df)}")
