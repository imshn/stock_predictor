# evaluate_rl.py
import os
import json
import pandas as pd
import numpy as np
from sb3_contrib import RecurrentPPO
from env import BLSTradingEnv
from features import fetch_bls, create_features

MODEL_DIR = "models"
PPO_PATH = os.path.join(MODEL_DIR, "ppo_bls.zip") if os.path.exists(os.path.join(MODEL_DIR, "ppo_bls.zip")) else os.path.join(MODEL_DIR, "ppo_bls")
RL_FEATURES = os.path.join(MODEL_DIR, "rl_features.json")

def evaluate():
    df = fetch_bls()
    df = create_features(df, lags=10)

    with open(RL_FEATURES, "r") as f:
        feats = json.load(f)

    env = BLSTradingEnv(df=df, feature_cols=feats, seq_len=20)
    obs, _ = env.reset(options={"start_index": len(df)//2})

    model = RecurrentPPO.load(PPO_PATH)
    done = False
    port_vals = []
    # run until done or max steps
    steps = 0
    while not done and steps < 2000:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, done, _, info = env.step(int(action))
        port_vals.append(info.get("portfolio", None))
        steps += 1

    # align index to tail slice
    eq = pd.Series(port_vals)
    eq.index = df.index[len(df)-len(eq):]
    eq_df = pd.DataFrame({"portfolio": eq})
    eq_df["returns"] = eq_df["portfolio"].pct_change().fillna(0)
    eq_df.to_csv(os.path.join(MODEL_DIR, "rl_eval_equity.csv"), index=True)

    trades_df = pd.DataFrame(env.trade_history)
    trades_df.to_csv(os.path.join(MODEL_DIR, "rl_eval_trades.csv"), index=False)
    print("Saved RL evaluation results in models/")

if __name__ == "__main__":
    evaluate()
