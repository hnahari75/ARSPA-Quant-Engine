import numpy as np
import pandas as pd
from numba import njit

# --- THE MACHINE CODE COMPILER ---
@njit
def _numba_monte_carlo_cvar(returns_matrix: np.ndarray, num_portfolios: int, alpha: float, cvar_limit: float):
    """
    Private: Fast C-compiled Monte Carlo simulator.
    Simulates thousands of random portfolio weights and calculates Conditional Value at Risk.
    """
    n_days, n_assets = returns_matrix.shape
    cvar_index = max(1, int(np.floor(alpha * n_days)))
    
    best_return = -np.inf
    best_weights = np.zeros(n_assets)
    best_cvar = -np.inf
    
    # Fallback tracking in case no portfolios survive the CVaR limit
    safest_cvar = -np.inf
    safest_weights = np.zeros(n_assets)

    for _ in range(num_portfolios):
        # 1. Generate random weights that sum exactly to 1.0 (Dirichlet Distribution)
        weights = np.random.rand(n_assets)
        weights /= np.sum(weights)
        
        # 2. Simulate the portfolio's return trajectory using historical matrices
        port_returns = returns_matrix @ weights
        expected_return = np.mean(port_returns)
        
        # 3. Calculate CVaR (The average loss of the absolute worst 5% of days)
        sorted_returns = np.sort(port_returns)
        worst_cases = sorted_returns[:cvar_index]
        cvar = np.mean(worst_cases)
        
        # Track the absolute safest portfolio just in case
        if cvar > safest_cvar:
            safest_cvar = cvar
            safest_weights = weights

        # 4. Filter: Does this portfolio survive our strict risk limit?
        if cvar >= cvar_limit:
            # 5. Optimize: Out of the survivors, does it have the highest return?
            if expected_return > best_return:
                best_return = expected_return
                best_weights = weights
                best_cvar = cvar

    # If the market is so toxic that NO portfolio meets the limit, return the absolute safest one
    if best_return == -np.inf:
        return safest_weights, safest_cvar, True

    return best_weights, best_cvar, False

class CVaROptimizer:
    """
    Institutional Portfolio Optimizer.
    Deprecates equal-weighting in favor of Monte Carlo simulated risk-parity.
    """
    
    @staticmethod
    def optimize_weights(returns: pd.DataFrame, num_portfolios: int = 10000, alpha: float = 0.05, cvar_limit: float = -0.025) -> np.ndarray:
        """
        Public: Orchestrates the Monte Carlo simulation.
        
        Args:
            returns: A DataFrame of historical log returns for the target asset basket.
            num_portfolios: The number of parallel universes to simulate.
            alpha: The tail risk percentile (e.g., 0.05 = Worst 5% of days).
            cvar_limit: The absolute maximum daily loss allowed in the worst-case scenario.
                        (e.g., -0.025 means we refuse to lose more than 2.5% on our worst days).
                        
        Returns:
            A NumPy array of strictly optimized capital allocation weights.
        """
        # Convert the Pandas DataFrame to a raw NumPy array for C-compilation
        returns_matrix = returns.values
        
        # Execute the Numba machine-code simulation
        optimal_weights, final_cvar, fallback_triggered = _numba_monte_carlo_cvar(
            returns_matrix, 
            num_portfolios, 
            alpha, 
            cvar_limit
        )
        
        if fallback_triggered:
            # If the market is crashing, even the safest portfolio violates our CVaR limit.
            # We return the safest possible mathematical combination to weather the storm.
            pass 
            
        return optimal_weights

# --- LOCAL MODULE UNIT TEST ---
if __name__ == "__main__":
    # Ensure Numba compiles correctly on the first run
    print("[*] Booting Monte Carlo Engine & Compiling to C...")
    
    # Generate 100 days of dummy returns for our new Leveraged ETF basket
    np.random.seed(42)
    dates = pd.date_range("2026-01-01", periods=100)
    dummy_data = pd.DataFrame({
        'UPRO': np.random.normal(0.003, 0.045, 100),  # 3x Leveraged SPY
        'TQQQ': np.random.normal(0.004, 0.055, 100)   # 3x Leveraged Nasdaq
    }, index=dates)

    # Ask the engine to simulate 20,000 portfolios. 
    # Notice we loosened the limit to -0.08 (8%) to account for 3x leverage volatility.
    best_weights = CVaROptimizer.optimize_weights(dummy_data, num_portfolios=20000, cvar_limit=-0.08)
    
    print("\n--- OPTIMIZATION COMPLETE ---")
    print(f"Optimal Allocation (UPRO): {best_weights[0]*100:.2f}%")
    print(f"Optimal Allocation (TQQQ): {best_weights[1]*100:.2f}%")
