# env.py
import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pandas as pd

class BLSTradingEnv(gym.Env):
    """
    Updated BLSTradingEnv:
    - observation includes indicators (features)
    - sticky actions (action smoothing)
    - reward shaping: pnl_norm - action_change_penalty - drawdown_penalty + sharpe_boost
    - stoploss termination on drawdown
    - slippage + commission applied on trades
    """

    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        df: pd.DataFrame,
        feature_cols: list,
        seq_len: int = 20,
        initial_cash: float = 100000.0,
        transaction_cost_pct: float = 0.0005,
        slippage_pct: float = 0.0005,
        stoploss_pct: float = 0.03,
        sharpe_window: int = 20
    ):
        super().__init__()
        self.df = df.reset_index(drop=True)
        self.feature_cols = feature_cols
        self.seq_len = seq_len
        self.initial_cash = initial_cash
        self.transaction_cost_pct = transaction_cost_pct
        self.slippage_pct = slippage_pct
        self.stoploss_pct = stoploss_pct
        self.sharpe_window = sharpe_window

        # data arrays
        # ensure features exist in df
        missing = [c for c in feature_cols if c not in self.df.columns]
        if missing:
            raise ValueError(f"Missing features in df: {missing}")

        self.prices = self.df["adj_close"].values
        self.features = self.df[self.feature_cols].values
        self.n_steps = len(self.df)

        obs_dim = seq_len * len(self.feature_cols) + 3  # seq_flat + cash_norm + pos + last_action
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32)
        self.action_space = spaces.Discrete(3)  # 0 sell, 1 hold, 2 buy

        # internal state
        self.current_step = None
        self.cash = None
        self.position = None
        self.position_price = None
        self.last_action = 1  # start HOLD
        self.portfolio_history = []
        self.trade_history = []
        self.returns_history = []

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        min_idx = self.seq_len
        max_idx = self.n_steps - 2
        if options and "start_index" in options:
            self.current_step = max(min_idx, int(options["start_index"]))
        else:
            self.current_step = int(self.np_random.integers(min_idx, max_idx))

        self.cash = float(self.initial_cash)
        self.position = 0.0
        self.position_price = 0.0
        self.last_action = 1
        self.portfolio_history = []
        self.trade_history = []
        self.returns_history = []

        obs = self._get_obs()
        info = {"start_step": self.current_step}
        return obs, info

    def _get_obs(self):
        seq_start = self.current_step - self.seq_len
        seq = self.features[seq_start:self.current_step]
        seq_flat = seq.flatten().astype(np.float32)
        cash_norm = np.array([self.cash / (self.initial_cash * 10)], dtype=np.float32)
        pos = np.array([self.position], dtype=np.float32)
        last_act = np.array([float(self.last_action)], dtype=np.float32)
        return np.concatenate([seq_flat, cash_norm, pos, last_act], axis=0)

    def _portfolio_value(self, price):
        return self.cash + self.position * price

    def _record_trade(self, step, action, price, pos):
        self.trade_history.append({"step": int(step), "action": int(action), "price": float(price), "position": float(pos)})

    def _compute_max_drawdown(self, equity_list):
        if len(equity_list) == 0:
            return 0.0
        arr = np.array(equity_list)
        peak = np.maximum.accumulate(arr)
        dd = (arr / peak - 1.0)
        return float(np.min(dd))

    def step(self, action):
        assert self.action_space.contains(action)
        price = float(self.prices[self.current_step])
        prev_portfolio = self._portfolio_value(price)

        # action change detection (for penalty)
        action_change = 0 if action == self.last_action else 1

        # target position mapping
        target_pos = self.position
        if action == 0:
            target_pos = -1.0
        elif action == 1:
            target_pos = self.position
        elif action == 2:
            target_pos = 1.0

        # execute trade if change
        if target_pos != self.position:
            delta = target_pos - self.position
            notional = abs(delta) * price
            slippage = notional * self.slippage_pct
            commission = notional * self.transaction_cost_pct
            cost = slippage + commission
            self.cash -= cost
            self.position = target_pos
            self.position_price = price
            self._record_trade(self.current_step, action, price, self.position)

        # advance step
        self.current_step += 1
        done = self.current_step >= (self.n_steps - 1)

        next_price = float(self.prices[self.current_step])
        curr_portfolio = self._portfolio_value(next_price)

        # base reward = portfolio change normalized
        base_reward = (curr_portfolio - prev_portfolio) / self.initial_cash

        # track history
        self.portfolio_history.append(curr_portfolio)
        # compute max drawdown (negative)
        max_dd = self._compute_max_drawdown(self.portfolio_history)
        drawdown_penalty = 0.2 * abs(max_dd)  # scale

        # returns history & sharpe boost
        step_return = (curr_portfolio / prev_portfolio - 1.0) if prev_portfolio != 0 else 0.0
        self.returns_history.append(step_return)
        sharpe_boost = 0.0
        if len(self.returns_history) >= max(5, self.sharpe_window):
            arr = np.array(self.returns_history[-self.sharpe_window:])
            ann_ret = arr.mean() * 252
            ann_vol = arr.std() * np.sqrt(252) if arr.std() > 0 else 1e-8
            sharpe = ann_ret / ann_vol
            sharpe_boost = 0.05 * max(0.0, sharpe)

        action_change_penalty = 0.1 * action_change

        reward = base_reward - action_change_penalty - drawdown_penalty + sharpe_boost

        # if drawdown beyond threshold, terminate
        if abs(max_dd) > self.stoploss_pct:
            done = True

        # update last action
        self.last_action = action

        info = {
            "portfolio": curr_portfolio,
            "base_reward": base_reward,
            "drawdown": max_dd,
            "sharpe_boost": sharpe_boost,
            "action_change": action_change
        }

        obs = self._get_obs()
        return obs, float(reward), bool(done), False, info

    def render(self, mode="human"):
        print(f"Step {self.current_step} | Cash {self.cash:.2f} | Position {self.position} | Last action {self.last_action}")

    def close(self):
        pass
