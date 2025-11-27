# models_manager.py
"""
Model Management Utility
Handles loading, caching, and managing models for multiple stocks
"""

import os
import json
from joblib import load
from typing import Dict, Optional, Tuple
import streamlit as st
from config import (
    get_xgb_path, get_scaler_path, get_features_path,
    get_rl_path, get_rl_features_path,
    get_hourly_path, get_hourly_scaler_path, get_hourly_features_path
)

class ModelsManager:
    """
    Centralized manager for all models across different stocks
    """
    
    def __init__(self):
        self.cache = {}
    
    @st.cache_resource(ttl=600)
    def load_xgb_model(_self, symbol: str) -> Tuple[Optional[object], Optional[object], Optional[list]]:
        """
        Load XGBoost model, scaler, and features for a stock
        
        Args:
            symbol: Stock symbol (e.g., 'BLS', 'BALKRISIND')
        
        Returns:
            Tuple of (model, scaler, features) or (None, None, None) if not found
        """
        cache_key = f"xgb_{symbol}"
        
        if cache_key in _self.cache:
            return _self.cache[cache_key]
        
        try:
            model_path = get_xgb_path(symbol)
            scaler_path = get_scaler_path(symbol)
            features_path = get_features_path(symbol)
            
            if not all(os.path.exists(p) for p in [model_path, scaler_path, features_path]):
                print(f"XGBoost model files not found for {symbol}")
                return None, None, None
            
            model = load(model_path)
            scaler = load(scaler_path)
            with open(features_path, 'r') as f:
                features = json.load(f)
            
            _self.cache[cache_key] = (model, scaler, features)
            return model, scaler, features
            
        except Exception as e:
            print(f"Error loading XGBoost model for {symbol}: {e}")
            return None, None, None
    
    @st.cache_resource(ttl=600)
    def load_hourly_model(_self, symbol: str) -> Tuple[Optional[object], Optional[object], Optional[list]]:
        """
        Load hourly prediction model for a stock
        
        Args:
            symbol: Stock symbol
        
        Returns:
            Tuple of (model, scaler, features) or (None, None, None)
        """
        cache_key = f"hourly_{symbol}"
        
        if cache_key in _self.cache:
            return _self.cache[cache_key]
        
        try:
            model_path = get_hourly_path(symbol)
            scaler_path = get_hourly_scaler_path(symbol)
            features_path = get_hourly_features_path(symbol)
            
            if not all(os.path.exists(p) for p in [model_path, scaler_path, features_path]):
                print(f"Hourly model files not found for {symbol}")
                return None, None, None
            
            model = load(model_path)
            scaler = load(scaler_path)
            with open(features_path, 'r') as f:
                features = json.load(f)
            
            _self.cache[cache_key] = (model, scaler, features)
            return model, scaler, features
            
        except Exception as e:
            print(f"Error loading hourly model for {symbol}: {e}")
            return None, None, None
    
    @st.cache_resource(ttl=600)
    def load_rl_model(_self, symbol: str) -> Tuple[Optional[object], Optional[list]]:
        """
        Load RL model for a stock
        
        Args:
            symbol: Stock symbol
        
        Returns:
            Tuple of (model, features) or (None, None)
        """
        cache_key = f"rl_{symbol}"
        
        if cache_key in _self.cache:
            return _self.cache[cache_key]
        
        try:
            from sb3_contrib import RecurrentPPO
            
            model_path = get_rl_path(symbol)
            features_path = get_rl_features_path(symbol)
            
            # Check if .zip file exists (SB3 saves as .zip) 
            if not os.path.exists(f"{model_path}.zip"):
                print(f"RL model not found for {symbol}")
                return None, None
            
            if not os.path.exists(features_path):
                print(f"RL features not found for {symbol}")
                return None, None
            
            model = RecurrentPPO.load(model_path, device="cpu")
            with open(features_path, 'r') as f:
                features = json.load(f)
            
            _self.cache[cache_key] = (model, features)
            return model, features
            
        except Exception as e:
            print(f"Error loading RL model for {symbol}: {e}")
            return None, None
    
    def clear_cache(self):
        """Clear all cached models"""
        self.cache.clear()
        st.cache_resource.clear()

# Global instance
models_manager = ModelsManager()
