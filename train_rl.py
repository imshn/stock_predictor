# train_rl.py
"""
Train Reinforcement Learning model for trading
Enhanced with multi-stock support
"""

import os
import json
import argparse
import multiprocessing
from sb3_contrib import RecurrentPPO
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback
from stable_baselines3.common.monitor import Monitor
from joblib import dump
from env import BLSTradingEnv
from features import fetch_bls, create_features
from config import get_rl_path, get_rl_features_path, RL_CONFIG, STOCK_TICKERS, MODEL_DIR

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

def train_rl_model(ticker_symbol="BLS", total_timesteps=200000, seq_len=20, n_envs=4, verbose=True):
    """
    Train RL model for a specific stock
    
    Args:
        ticker_symbol: Stock symbol
        total_timesteps: Total training timesteps
        seq_len: Sequence length for LSTM
        n_envs: Number of parallel environments
        verbose: Print progress
    
    Returns:
        Training results dictionary
    """
    ticker = STOCK_TICKERS.get(ticker_symbol, f"{ticker_symbol}.NS")
    
    if verbose:
        print(f"\n{'='*60}")
        print(f"Training RL Model for {ticker_symbol} ({ticker})")
        print(f"{'='*60}\n")
    
    # Fetch data
    if verbose:
        print("Fetching stock data...")
    
    df = fetch_bls(ticker=ticker, interval="1d")
    if df.empty:
        print(f"ERROR: No data fetched for {ticker}")
        return None
    
    df = create_features(df, lags=10, is_intraday=False)
    
    if verbose:
        print(f"Fetched {len(df)} daily candles")
        print(f"Date range: {df.index[0]} to {df.index[-1]}\n")
    
    # Select features for RL - include technical indicators
    exclude_cols = ["target", "return", "log_ret", "open", "high", "low", "volume"]
    candidate_features = [c for c in df.columns if c not in exclude_cols]
    
    # Prioritize key features
    priority_features = ["adj_close", "sma_14", "rsi_14", "ema_12", "ema_26", 
                        "bb_width", "volatility", "obv", "lag_1", "lag_2", "lag_3"]
    features = [c for c in priority_features if c in candidate_features]
    
    # Add any remaining features
    for c in candidate_features:
        if c not in features and len(features) < 15:  # Limit to prevent obs space explosion
            features.append(c)
    
    if verbose:
        print(f"Selected {len(features)} features for RL:")
        print(f"{features}\n")
    
    start_index = seq_len + 60

    # Vectorized envs
    n_cpu = max(1, min(n_envs, multiprocessing.cpu_count()))
    env_fns = [make_env_fn(df, features, seq_len, start_index=start_index, rank=i) for i in range(n_cpu)]
    
    if n_cpu == 1:
        vec_env = DummyVecEnv(env_fns)
    else:
        vec_env = SubprocVecEnv(env_fns)
    
    if verbose:
        print(f"Created {n_cpu} parallel environments\n")

    # Recurrent PPO (LSTM)
    policy_type = "MlpLstmPolicy"
    policy_kwargs = dict(net_arch=[128, 64])

    if verbose:
        print("Initializing RecurrentPPO model...")
    
    model = RecurrentPPO(
        policy=policy_type,
        env=vec_env,
        verbose=1 if verbose else 0,
        batch_size=RL_CONFIG["batch_size"],
        n_steps=RL_CONFIG["n_steps"],
        ent_coef=RL_CONFIG["ent_coef"],
        learning_rate=RL_CONFIG["learning_rate"],
        clip_range=RL_CONFIG["clip_range"],
        n_epochs=RL_CONFIG["n_epochs"],
        policy_kwargs=policy_kwargs,
        seed=42,
    )

    # Callbacks
    checkpoint_callback = CheckpointCallback(
        save_freq=5000, 
        save_path=MODEL_DIR, 
        name_prefix=f"ppo_checkpoint_{ticker_symbol}"
    )
    
    eval_env = DummyVecEnv([make_env_fn(df, features, seq_len, start_index=start_index + 500, rank=0)])
    eval_callback = EvalCallback(
        eval_env, 
        best_model_save_path=MODEL_DIR,
        log_path=MODEL_DIR,
        n_eval_episodes=5, 
        eval_freq=10000, 
        deterministic=True, 
        render=False
    )

    if verbose:
        print(f"\nTraining RecurrentPPO for {total_timesteps:,} timesteps on {n_cpu} envs...\n")
    
    model.learn(total_timesteps=total_timesteps, callback=[checkpoint_callback, eval_callback])

    # Save model
    save_path = get_rl_path(ticker_symbol)
    model.save(save_path)
    
    if verbose:
        print(f"\nSaved RecurrentPPO model: {save_path}")

    # Save RL features
    features_path = get_rl_features_path(ticker_symbol)
    with open(features_path, "w") as f:
        json.dump(features, f)
    
    if verbose:
        print(f"Saved features: {features_path}\n")

    vec_env.close()
    
    return {
        "ticker": ticker,
        "symbol": ticker_symbol,
        "total_timesteps": total_timesteps,
        "n_features": len(features),
        "n_envs": n_cpu
    }

def main():
    parser = argparse.ArgumentParser(description="Train RL trading model")
    parser.add_argument(
        "--ticker",
        type=str,
        default="BLS",
        choices=list(STOCK_TICKERS.keys()),
        help="Stock ticker symbol"
    )
    parser.add_argument(
        "--timesteps",
        type=int,
        default=200000,
        help="Total training timesteps"
    )
    parser.add_argument(
        "--envs",
        type=int,
        default=4,
        help="Number of parallel environments"
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Train models for all stocks"
    )
    
    args = parser.parse_args()
    
    if args.all:
        print("\nTraining RL models for ALL stocks...")
        results = {}
        for symbol in STOCK_TICKERS.keys():
            result = train_rl_model(
                symbol, 
                total_timesteps=args.timesteps,
                n_envs=args.envs,
                verbose=True
            )
            if result:
                results[symbol] = result
        
        print("\n" + "="*60)
        print("SUMMARY - All Stocks")
        print("="*60)
        for symbol, result in results.items():
            print(f"{symbol}: Trained with {result['total_timesteps']:,} timesteps")
        print("="*60)
    else:
        train_rl_model(
            args.ticker, 
            total_timesteps=args.timesteps,
            n_envs=args.envs,
            verbose=True
        )

if __name__ == "__main__":
    main()
