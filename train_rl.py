# train_rl.py
import os
import json
import multiprocessing
from sb3_contrib import RecurrentPPO
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback
from stable_baselines3.common.monitor import Monitor
from joblib import dump

from env import BLSTradingEnv
from features import fetch_bls, create_features

MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)

def make_env_fn(df, features, seq_len, start_index=None, rank=0):
    def _init():
        env = BLSTradingEnv(df=df, feature_cols=features, seq_len=seq_len)
        env = Monitor(env)
        # deterministic offset per worker
        si = start_index + rank * 10 if start_index is not None else None
        if si is not None:
            env.reset(options={"start_index": si})
        else:
            env.reset()
        return env
    return _init

def main(total_timesteps=300_000, seq_len=20, n_envs=4):
    print("Fetching data...")
    df = fetch_bls()
    df = create_features(df, lags=10)

    # features to use for RL state - include indicators
    features_file = os.path.join(MODEL_DIR, "features.json")
    if os.path.exists(features_file):
        with open(features_file, "r") as f:
            features = json.load(f)
    else:
        # safe selection: include technical indicators likely present
        cand = ["adj_close", "sma_14", "rsi_14", "macd_hist", "supertrend_dir", "lag_1", "lag_3"]
        features = [c for c in cand if c in df.columns]
        if not features:
            # fallback to numeric columns
            features = [c for c in df.columns if df[c].dtype.kind in "fi"]

    start_index = seq_len + 60

    # vectorized envs
    n_cpu = max(1, n_envs)
    env_fns = [make_env_fn(df, features, seq_len, start_index=start_index, rank=i) for i in range(n_cpu)]
    if n_cpu == 1:
        vec_env = DummyVecEnv(env_fns)
    else:
        vec_env = SubprocVecEnv(env_fns)

    # Recurrent PPO (LSTM)
    policy_type = "MlpLstmPolicy"
    policy_kwargs = dict(net_arch=[128, 64])

    model = RecurrentPPO(
        policy=policy_type,
        env=vec_env,
        verbose=1,
        batch_size=64,
        n_steps=256,        # lower n_steps to keep memory reasonable with many envs
        ent_coef=0.01,
        learning_rate=3e-4,
        clip_range=0.2,
        n_epochs=8,
        policy_kwargs=policy_kwargs,
        seed=42,
    )

    # callbacks
    checkpoint_callback = CheckpointCallback(save_freq=50_00, save_path=MODEL_DIR, name_prefix="ppo_checkpoint")
    eval_env = DummyVecEnv([make_env_fn(df, features, seq_len, start_index=start_index + 500, rank=0)])
    eval_callback = EvalCallback(eval_env, best_model_save_path=MODEL_DIR, log_path=MODEL_DIR,
                                 n_eval_episodes=5, eval_freq=10_000, deterministic=True, render=False)

    print(f"Training RecurrentPPO for {total_timesteps} timesteps on {n_cpu} envs...")
    model.learn(total_timesteps=total_timesteps, callback=[checkpoint_callback, eval_callback])

    save_path = os.path.join(MODEL_DIR, "ppo_bls")
    model.save(save_path)
    print("Saved RecurrentPPO:", save_path)

    # save RL features
    with open(os.path.join(MODEL_DIR, "rl_features.json"), "w") as f:
        json.dump(features, f)

    vec_env.close()

if __name__ == "__main__":
    # adjust total_timesteps small for quick demo if you want
    main(total_timesteps=200_000, seq_len=20, n_envs=4)
