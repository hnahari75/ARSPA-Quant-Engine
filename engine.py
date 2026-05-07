import pandas as pd
import numpy as np
from tqdm import tqdm
from typing import Dict, List, Optional

# --- IMPORTING THE BRAIN, CHAOS UTILS, & OPTIMIZER ---
from models import RegimeDetector
from utils.dynamical import ChaosEngine
from optimization.cvar import CVaROptimizer

class BacktestEngine:
    """
    An event-driven backtesting engine designed to simulate tick-by-tick time progression.
    Retail backtests loop over arrays. Institutional backtests are event-driven 
    (simulating the tick-by-tick passing of time to absolutely eliminate look-ahead bias).
    Integrated with a Walk-Forward Machine Learning model, Adaptive Entropy Windows, 
    and Monte Carlo CVaR Portfolio Optimization.
    """

    def __init__(self, price_data: pd.DataFrame, returns_data: pd.DataFrame, initial_capital: float = 100000.0):
        """
        Initializes the simulation environment, timelines, and accounting states.
        """
        # --- 1. ENVIRONMENT & TIME STATE ---
        self.prices: pd.DataFrame = price_data
        self.daily_returns: pd.DataFrame = returns_data 
        self.timeline: pd.DatetimeIndex = price_data.index
        self.current_step: int = 0
        self.current_date: Optional[pd.Timestamp] = None
        self.is_running: bool = False

        # --- 2. PORTFOLIO STATE (The Wallet) ---
        self.initial_capital: float = initial_capital
        self.current_cash: float = initial_capital
        self.holdings: Dict[str, float] = {ticker: 0.0 for ticker in self.prices.columns}
        self.equity_curve: List[float] = []

        # --- 3. THE ML BRAIN STATE ---
        self.brain = RegimeDetector(n_states=2, n_mix=2)
        self.current_regime: int = 1  
        self.regime_history: List[int] = []
        self.retrain_frequency: int = 21  # Baseline window (dynamically overridden by Chaos Engine)

        # --- TERMINAL DASHBOARD ---
        print(f"{'='*50}")
        print(f"EVENT-DRIVEN SIMULATION ENGINE ONLINE")
        print(f"TIMELINE: {len(self.timeline)} Trading Days")
        print(f"INITIAL CAPITAL: €{self.initial_capital:,.2f}")
        print(f"{'='*50}")

    def _tick(self) -> None:
        """Private: Advances the simulation clock by exactly one temporal unit (day)."""
        if self.current_step >= len(self.timeline):
            self.is_running = False
            return 

        self.current_date = self.timeline[self.current_step]
        self._on_market_close()
        self.current_step += 1

    def _on_market_close(self) -> None:
        """
        Private: The daily hook. Queries the Walk-Forward ML Brain, 
        executes optimized trades based on AI state, then calculates Mark-to-Market NAV.
        """
        # --- 1. THE AI INFERENCE LAYER (UPGRADED WITH CHAOS THEORY) ---
        if self.current_step >= 50 and self.current_step % self.retrain_frequency == 0:
            if self.current_date in self.daily_returns.index:
                
                # 1. Get the history strictly up to today
                history_up_to_today = self.daily_returns['SPY'].loc[:self.current_date]
                
                # 2. Chaos Engine: Calculate local Lyapunov Exponent
                lyapunov_series = ChaosEngine.calculate_lyapunov_exponent(history_up_to_today)
                
                if not lyapunov_series.empty:
                    current_entropy = lyapunov_series.iloc[-1]
                    # 3. Dynamically shrink or expand the AI's memory
                    dynamic_window = ChaosEngine.get_adaptive_window(current_entropy)
                else:
                    dynamic_window = 126 # Default to 6 months if math is unready
                
                # 4. Slicing: Only feed the AI the dynamically approved timeframe
                adaptive_historical_slice = history_up_to_today.tail(dynamic_window)
                
                # 5. Predict today's regime
                predictions = self.brain.fit_predict(adaptive_historical_slice)
                self.current_regime = predictions.iloc[-1]
                
        self.regime_history.append(self.current_regime)

        # --- 2. MULTI-ASSET SIGNAL GENERATION & ALLOCATION ---
        
        # [SYNTHETIC LEVERAGE UPGRADE]
        # Swapped traditional equities for 3x Leveraged ETFs (S&P 500 and Nasdaq 100)
        risk_on_assets = ['UPRO', 'TQQQ']
        
        # Maintained the traditional Safe Haven shield for crashes
        risk_off_assets = ['TLT', 'GLD', 'SHY']

        def liquidate_all():
            for ticker in self.holdings.keys():
                if self.holdings[ticker] > 0:
                    price = self.prices.loc[self.current_date, ticker]
                    self.current_cash += self.holdings[ticker] * price
                    self.holdings[ticker] = 0.0

        def allocate_optimally(target_basket):
            # Only trade if we are not already allocated to this basket
            if self.holdings[target_basket[0]] == 0:
                liquidate_all()
                
                if self.current_cash > 0:
                    # 1. Extract the last 6 months of volatility strictly for the target basket
                    recent_returns = self.daily_returns[target_basket].loc[:self.current_date].tail(126)
                    
                    # --- GUARDRAIL: Data Starvation Check ---
                    if len(recent_returns) < 21:
                        print(f"\n[{self.current_date.date()}] REGIME SHIFT: Insufficient history. Equal-weighting temporarily.")
                        optimal_weights = [1.0 / len(target_basket)] * len(target_basket)
                    else:
                        print(f"\n[{self.current_date.date()}] REGIME SHIFT: Optimizing Portfolio via Monte Carlo CVaR...")
                        optimal_weights = CVaROptimizer.optimize_weights(recent_returns, num_portfolios=5000)
                    
                    # 3. Execute exact mathematical allocation
                    capital_to_deploy = self.current_cash
                    for i, ticker in enumerate(target_basket):
                        allocated_cash = capital_to_deploy * optimal_weights[i]
                        price = self.prices.loc[self.current_date, ticker]
                        
                        if pd.notna(price) and price > 0:
                            self.holdings[ticker] += allocated_cash / price
                            self.current_cash -= allocated_cash

        # --- 3. THE EXECUTION LOGIC ---
        
        # State -1 (Math Failsafe) -> PANIC BUTTON: 100% Cash
        if self.current_regime == -1:
            if self.holdings.get('UPRO', 0) > 0 or self.holdings.get('TLT', 0) > 0:
                print(f"\n[{self.current_date.date()}] SYSTEM ALARM: Math Failsafe. Liquidating to Cash.")
            liquidate_all()

        # State 0 (Bear Market) -> RISK-OFF: Rotate to Bonds & Gold
        elif self.current_regime == 0:
            allocate_optimally(risk_off_assets)

        # State 1 (Bull Market) -> RISK-ON: Rotate to Leveraged Equities
        elif self.current_regime == 1:
            allocate_optimally(risk_on_assets)

        # --- 4. PORTFOLIO ACCOUNTING ---
        todays_prices = self.prices.loc[self.current_date]
        
        # Optimized Mark-to-Market Valuation using a generator expression
        assets_value = sum(shares * todays_prices[ticker] for ticker, shares in self.holdings.items() if pd.notna(todays_prices[ticker]))
        total_value = self.current_cash + assets_value
        self.equity_curve.append(total_value)

    def run(self) -> None:
        """Public: Ignites the event-driven loop."""
        print("[*] Igniting Walk-Forward Simulation Engine...")
        self.is_running = True

        for _ in tqdm(self.timeline, desc="Processing Days", unit="day"):
            if not self.is_running:
                break
            self._tick()

        print("\n[OK] Simulation Sequence Terminated.")

# --- LOCAL MODULE UNIT TEST ---
if __name__ == "__main__":
    np.random.seed(42)
    dates = pd.date_range("2026-01-01", periods=150, freq="B")
    
    # Dummy Returns for all 8 assets to test the optimizer
    dummy_returns_array = np.random.normal(0.001, 0.015, 150)
    dummy_returns = pd.DataFrame({
        'SPY': dummy_returns_array,
        'VGK': dummy_returns_array * 0.9,
        'EEM': dummy_returns_array * 1.5, 
        'TLT': dummy_returns_array * -0.5, 
        'GLD': dummy_returns_array * 0.2,
        'SHY': dummy_returns_array * 0.05,
        'UPRO': dummy_returns_array * 3.0,  # 3x Leveraged SPY
        'TQQQ': dummy_returns_array * 3.5   # 3x Leveraged QQQ
    }, index=dates)
    
    # Calculate Prices
    prices = 100 * np.exp(dummy_returns.cumsum())
    
    test_engine = BacktestEngine(
        price_data=prices, 
        returns_data=dummy_returns, 
        initial_capital=100000.0
    )

    test_engine.run()
    
    print(f"\nFINAL PORTFOLIO METRICS:")
    print(f"Ending NAV: €{test_engine.equity_curve[-1]:,.2f}")
    print(f"Regime Switches Detected: {len(set(test_engine.regime_history))}")
