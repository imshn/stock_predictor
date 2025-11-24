# train_rl_local.py
import os, json
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.monitor import Monitor
from env import BLSTradingEnv
from features import fetch_bls, create_features

MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)

def main(total_timesteps=20_000, seq_len=10):
    df = fetch_bls()
    df = create_features(df, lags=5)

    # pick features (ensure they exist)
    features_file = os.path.join(MODEL_DIR, "features.json")
    if os.path.exists(features_file):
        with open(features_file) as f:
            features = json.load(f)
    else:
        features = [c for c in df.columns if c not in ["target","return","log_ret"]]
        features = features[:8]  # keep small

    env = BLSTradingEnv(df=df, feature_cols=features, seq_len=seq_len)
    env = Monitor(env)
    vec = DummyVecEnv([lambda: env])

    model = PPO("MlpPolicy", vec, verbose=1, n_steps=256, batch_size=64, ent_coef=0.01)
    model.learn(total_timesteps=total_timesteps)
    model.save(os.path.join(MODEL_DIR, "ppo_pretrained"))
    # save features for cloud stage
    with open(os.path.join(MODEL_DIR, "rl_features.json"), "w") as f:
        json.dump(features, f)

if __name__ == "__main__":
    main()

