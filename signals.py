# signals.py
"""
Trading Signal Generation Module
Combines predictions from all models to generate actionable trading signals
"""

import numpy as np
import pandas as pd
from typing import Dict, Tuple, Optional

class TradingSignalGenerator:
    """
    Generate comprehensive trading signals with risk management
    """
    
    def __init__(self, atr_period=14, risk_reward_ratio=2.0):
        """
        Initialize signal generator
        
        Args:
            atr_period: Period for ATR calculation (for stop-loss)
            risk_reward_ratio: Minimum risk-reward ratio for trades
        """
        self.atr_period = atr_period
        self.risk_reward_ratio = risk_reward_ratio
    
    def calculate_atr(self, df: pd.DataFrame, period: int = 14) -> float:
        """Calculate Average True Range for volatility-based stops"""
        if len(df) < period:
            return 0.0
        
        high = df['high'].iloc[-period:]
        low = df['low'].iloc[-period:]
        close = df['adj_close'].iloc[-period:]
        
        tr1 = high - low
        tr2 = np.abs(high - close.shift(1))
        tr3 = np.abs(low - close.shift(1))
        
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        atr = tr.mean()
        
        return float(atr)
    
    def calculate_position_size(
        self, 
        signal_confidence: float,
        portfolio_value: float = 100000,
        max_risk_pct: float = 0.02,
        method: str = "fixed_fractional"
    ) -> float:
        """
        Calculate optimal position size
        
        Args:
            signal_confidence: Confidence score (0-1)
            portfolio_value: Total portfolio value
            max_risk_pct: Maximum risk per trade (e.g., 0.02 = 2%)
            method: 'fixed_fractional' or 'kelly'
        
        Returns:
            Position size as fraction of portfolio (0-1)
        """
        if method == "fixed_fractional":
            # Scale position size by confidence
            base_size = 0.2  # 20% of portfolio
            return min(base_size * signal_confidence, 0.5)  # Max 50%
        
        elif method == "kelly":
            # Simplified Kelly Criterion
            win_rate = 0.5 + (signal_confidence - 0.5) * 0.5  # Convert confidence to win rate
            avg_win = 0.02  # 2% average win
            avg_loss = 0.01  # 1% average loss
            
            kelly = (win_rate * avg_win - (1 - win_rate) * avg_loss) / avg_win
            # Use fractional Kelly for safety
            return max(0, min(kelly * 0.25, 0.5))  # Max 50%
        
        return 0.2  # Default 20%
    
    def generate_signal(
        self,
        current_price: float,
        predictions: Dict[str, float],
        df: pd.DataFrame,
        rl_action: Optional[int] = None
    ) -> Dict:
        """
        Generate comprehensive trading signal
        
        Args:
            current_price: Current stock price
            predictions: Dict with 'hourly', 'daily', 'open', 'close' predictions
            df: Historical dataframe for technical analysis
            rl_action: RL model action (0=SELL, 1=HOLD, 2=BUY)
        
        Returns:
            Dict with signal, confidence, entry, stop_loss, take_profit, position_size
        """
        
        # Combine all predictions
        signals_list = []
        weights = []
        
        # Hourly prediction signal
        if 'hourly' in predictions and predictions['hourly'] is not None:
            hourly_change = (predictions['hourly'] - current_price) / current_price
            if hourly_change > 0.005:  # > 0.5% increase
                signals_list.append(1)  # BUY
                weights.append(0.3)
            elif hourly_change < -0.005:  # < -0.5% decrease
                signals_list.append(-1)  # SELL
                weights.append(0.3)
            else:
                signals_list.append(0)  # HOLD
                weights.append(0.1)
        
        # Daily prediction signal
        if 'daily' in predictions and predictions['daily'] is not None:
            daily_change = (predictions['daily'] - current_price) / current_price
            if daily_change > 0.01:  # > 1% increase
                signals_list.append(1)  # BUY
                weights.append(0.3)
            elif daily_change < -0.01:  # < -1% decrease
                signals_list.append(-1)  # SELL
                weights.append(0.3)
            else:
                signals_list.append(0)  # HOLD
                weights.append(0.1)
        
        # RL action signal
        if rl_action is not None:
            if rl_action == 2:  # BUY
                signals_list.append(1)
                weights.append(0.4)
            elif rl_action == 0:  # SELL
                signals_list.append(-1)
                weights.append(0.4)
            else:  # HOLD
                signals_list.append(0)
                weights.append(0.1)
        
        # Weighted average of signals
        if len(signals_list) > 0:
            total_weight = sum(weights)
            weighted_signal = sum(s * w for s, w in zip(signals_list, weights)) / total_weight
        else:
            weighted_signal = 0
        
        # Determine final signal
        if weighted_signal > 0.3:
            final_signal = "BUY"
            signal_numeric = 1
        elif weighted_signal < -0.3:
            final_signal = "SELL"
            signal_numeric = -1
        else:
            final_signal = "HOLD"
            signal_numeric = 0
        
        # Calculate confidence (0-100%)
        confidence = min(abs(weighted_signal) * 100, 100)
        
        # Calculate ATR for stop-loss
        atr = self.calculate_atr(df, self.atr_period)
        
        # Calculate stop-loss and take-profit levels
        if signal_numeric == 1:  # BUY signal
            entry_price = current_price * 1.001  # Slight premium for market order
            stop_loss = current_price - (2 * atr)  # 2 ATR below
            take_profit_1 = current_price + (2 * atr)  # 2 ATR above (1:1)
            take_profit_2 = current_price + (4 * atr)  # 4 ATR above (1:2)
            take_profit_3 = current_price + (6 * atr)  # 6 ATR above (1:3)
            
        elif signal_numeric == -1:  # SELL signal
            entry_price = current_price * 0.999  # Slight discount for market order
            stop_loss = current_price + (2 * atr)  # 2 ATR above
            take_profit_1 = current_price - (2 * atr)  # 2 ATR below (1:1)
            take_profit_2 = current_price - (4 * atr)  # 4 ATR below (1:2)
            take_profit_3 = current_price - (6 * atr)  # 6 ATR below (1:3)
            
        else:  # HOLD
            entry_price = current_price
            stop_loss = None
            take_profit_1 = None
            take_profit_2 = None
            take_profit_3 = None
        
        # Calculate position size
        position_size = self.calculate_position_size(
            confidence / 100,
            method="fixed_fractional"
        )
        
        # Calculate risk-reward ratio
        if stop_loss is not None and take_profit_1 is not None:
            risk = abs(entry_price - stop_loss)
            reward = abs(take_profit_1 - entry_price)
            risk_reward = reward / risk if risk > 0 else 0
        else:
            risk_reward = 0
        
        return {
            "signal": final_signal,
            "signal_numeric": signal_numeric,
            "confidence": round(confidence, 2),
            "entry_price": round(entry_price, 2) if entry_price else None,
            "stop_loss": round(stop_loss, 2) if stop_loss else None,
            "take_profit_1": round(take_profit_1, 2) if take_profit_1 else None,
            "take_profit_2": round(take_profit_2, 2) if take_profit_2 else None,
            "take_profit_3": round(take_profit_3, 2) if take_profit_3 else None,
            "position_size": round(position_size * 100, 1),  # as percentage
            "risk_reward_ratio": round(risk_reward, 2),
            "atr": round(atr, 2),
            "predictions": predictions
        }
    
    def get_signal_color(self, signal: str) -> str:
        """Get color for signal display"""
        if signal == "BUY":
            return "#2ecc71"  # Green
        elif signal == "SELL":
            return "#e74c3c"  # Red
        else:
            return "#f39c12"  # Orange/Yellow
