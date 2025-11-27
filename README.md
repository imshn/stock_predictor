# Stock Predictor Dashboard - Quick Start Guide

## 🚀 Quick Setup (3 Easy Steps)

### 1. Install Dependencies
```bash
cd /Users/shaan/Library/CloudStorage/OneDrive-Personal/Desktop/Developer/Projects/bls_dashboard

# Option A: Use the setup script
bash setup.sh

# Option B: Manual installation
pip install -r requirements.txt
```

### 2. Train Models (Choose one)

**Quick Test (BLS only, ~5 minutes):**
```bash
python train_xgb.py --ticker BLS
python train_hourly.py --ticker BLS
```

**Full Setup (Both stocks, ~10 minutes):**
```bash
python train_xgb.py --all
python train_hourly.py --all
```

**With RL Models (~1 hour):**
```bash
python train_xgb.py --all
python train_hourly.py --all
python train_rl.py --all --timesteps 200000
```

### 3. Run Dashboard
```bash
streamlit run app.py
```

Open browser to `http://localhost:8501`

---

## 📊 Features

✅ **Multi-Stock Support**: BLS & BALKRISIND  
✅ **Hourly Predictions**: Predict price 1 hour ahead  
✅ **Daily Predictions**: Next-day closing price  
✅ **Trading Signals**: BUY/SELL/HOLD with confidence %  
✅ **Risk Management**: Stop-loss, take-profit, position sizing  
✅ **Live Charts**: Candlesticks with volume and indicators  
✅ **Modern UI**: Dark theme with gradient cards  

---

## 🎯 Using Hourly Predictions

**Example: Trading at 10 AM**

1. Open dashboard at 10:00 AM
2. Select stock (e.g., BLS)
3. Choose "Hourly" interval
4. Check "Next Hour" prediction for 11:00 AM price
5. Note the trading signal
6. At 11:00 AM, verify accuracy on Groww

---

## 📝 Model Files Created

After training, you'll see:
```
models/
├── model_xgb_BLS.joblib          # Daily predictions for BLS
├── model_xgb_BALKRISIND.joblib   # Daily predictions for BALKRISIND
├── model_hourly_BLS.joblib       # Hourly predictions for BLS
├── model_hourly_BALKRISIND.joblib
├── ppo_BLS.zip                   # RL model for BLS
├── ppo_BALKRISIND.zip            # RL model for BALKRISIND
└── ... (scalers and features)
```

---

## 🆘 Troubleshooting

**"No module named 'joblib'"**
```bash
pip install joblib
```

**"Train models to see predictions"**
```bash
python train_xgb.py --ticker BLS
python train_hourly.py --ticker BLS
```

**Dashboard won't start**
```bash
pip install streamlit
streamlit run app.py
```

---

## 📚 Full Documentation

See [walkthrough.md](file:///Users/shaan/.gemini/antigravity/brain/0cdd2606-1217-4b28-a757-8f894aa65f98/walkthrough.md) for complete details.
