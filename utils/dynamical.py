import numpy as np
import pandas as pd

class ChaosEngine:
    """
    A mathematical utility class for analyzing financial time series 
    as chaotic dynamical systems. 
    """

    @staticmethod
    def calculate_lyapunov_exponent(returns: pd.Series, window: int = 21) -> pd.Series:
        """
        Approximates the Local Maximal Lyapunov Exponent (MLE) for a financial time series.
        
        Math: Lambda = (1/N) * sum ln(|divergence|)
        We use rolling volatility velocity as a proxy for trajectory divergence.
        """
        # 1. Calculate the 'velocity' of the returns (absolute rate of change)
        velocity = np.abs(returns)
        
        # 2. Calculate the 'acceleration' (divergence between adjacent time steps)
        # Add a tiny constant (1e-8) to prevent log(0) errors during perfectly flat days
        divergence = np.abs(velocity - velocity.shift(1)) + 1e-8
        
        # 3. Calculate the natural log of the divergence
        log_divergence = np.log(divergence)
        
        # 4. The Lyapunov Exponent is the rolling mean of these log divergences
        lyapunov = log_divergence.rolling(window=window).mean()
        
        return lyapunov.dropna()

    @staticmethod
    def get_adaptive_window(lyapunov_value: float, base_window: int = 21, min_window: int = 10, max_window: int = 126) -> int:
        """
        Dynamically calculates the optimal look-back training window for the AI Brain.
        """
        # If the exponent is highly positive (Chaos), shrink the window
        if lyapunov_value > 0:
            # Scale down proportionally, but never go below the min_window
            penalty = int(lyapunov_value * base_window)
            adaptive_window = max(min_window, base_window - penalty)
            
        # If the exponent is negative/zero (Calm), expand the window safely
        else:
            # Scale up proportionally, but never exceed the max_window
            bonus = int(abs(lyapunov_value) * base_window)
            adaptive_window = min(max_window, base_window + bonus)
            
        return adaptive_window
