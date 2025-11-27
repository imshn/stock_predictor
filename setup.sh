#!/bin/bash
# setup.sh - Quick setup script for Stock Predictor Dashboard

echo "=================================================="
echo "Stock Predictor Dashboard - Setup"
echo "=================================================="
echo ""

# Check if in correct directory
if [ ! -f "app.py" ]; then
    echo "❌ Error: Please run this script from the bls_dashboard directory"
    exit 1
fi

echo "📦 Installing dependencies..."
echo ""
pip install -q streamlit yfinance pandas numpy scikit-learn xgboost plotly ta joblib python-dateutil

echo ""
echo "📦 Installing RL dependencies (this may take a few minutes)..."
echo ""
pip install -q stable-baselines3 sb3-contrib gymnasium lightgbm

echo ""
echo "✅ Dependencies installed!"
echo ""
echo "=================================================="
echo "Model Training"
echo "=================================================="
echo ""
echo "You can now train models for each stock:"
echo ""
echo "  Daily predictions (XGBoost):"
echo "    python train_xgb.py --ticker BLS"
echo "    python train_xgb.py --ticker BALKRISIND"
echo "    python train_xgb.py --all"
echo ""
echo "  Hourly predictions:"
echo "    python train_hourly.py --ticker BLS"
echo "    python train_hourly.py --ticker BALKRISIND"
echo "    python train_hourly.py --all"
echo ""
echo "  RL models (optional, takes 30-60 min per stock):"
echo "    python train_rl.py --ticker BLS --timesteps 200000"
echo "    python train_rl.py --ticker BALKRISIND --timesteps 200000"
echo ""
echo "=================================================="
echo "Quick Start"
echo "=================================================="
echo ""
echo "For a quick test, train just the BLS models:"
echo ""
echo "  python train_xgb.py --ticker BLS"
echo "  python train_hourly.py --ticker BLS"
echo ""
echo "Then run the dashboard:"
echo ""
echo "  streamlit run app.py"
echo ""
echo "=================================================="
echo "Setup complete! 🚀"
echo "=================================================="
