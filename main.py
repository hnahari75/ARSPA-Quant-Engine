import os
import warnings
import pandas as pd
from data_pipeline import MarketDataEngine
from engine import BacktestEngine

def main():
    """
    Master Orchestrator for the Adaptive Regime-Switching Portfolio Architecture (ARSPA).
    Executes the data pipeline, initializes the AI Brain, and runs the event-driven backtest.
    """
    # Suppress hmmlearn deprecation warnings for a clean terminal output
    warnings.filterwarnings('ignore')

    print("="*60)
    print("ARSPA: Adaptive Regime-Switching Portfolio Architecture")
    print("="*60)

    # --- 1. GLOBAL CONFIGURATION ---
    # UPGRADED: 8 Asset Universe, starting 2010 to account for Leveraged ETF inception
    TICKERS = ['SPY', 'VGK', 'EEM', 'TLT', 'GLD', 'SHY', 'UPRO', 'TQQQ']
    START_DATE = "2010-06-01"
    INITIAL_CAPITAL = 100000.0

    # --- 2. DATA INGESTION (File 1) ---
    print("\n[STEP 1] Initializing Data Pipeline...")
    data_engine = MarketDataEngine(target_tickers=TICKERS, start_date=START_DATE)

    # FORCE the engine to ignore the cache and download the new 8-asset universe
    data_engine.fetch_data(force_refresh=True)
    returns_matrix = data_engine.get_log_returns()
    price_matrix = data_engine.clean_prices

    # --- 3. BACKTEST & AI INITIALIZATION (Files 2 & 3) ---
    print("\n[STEP 2] Initializing Event-Driven Backtest & AI Brain...")

    # We inject the data matrices directly into the Engine (Dependency Injection)
    backtest = BacktestEngine(
        price_data=price_matrix,
        returns_data=returns_matrix,
        initial_capital=INITIAL_CAPITAL
    )

    # --- 4. EXECUTION ---
    print("\n[STEP 3] Executing Walk-Forward Simulation...")
    backtest.run()

    # --- 5. PERFORMANCE TEAR SHEET ---
    print("\n" + "="*60)
    print("FINAL PERFORMANCE TEAR SHEET")
    print("="*60)

    final_nav = backtest.equity_curve[-1]
    total_return = ((final_nav / INITIAL_CAPITAL) - 1.0) * 100

    print(f"Starting Capital:   €{INITIAL_CAPITAL:,.2f}")
    print(f"Ending NAV:         €{final_nav:,.2f}")
    print(f"Total Net Return:   {total_return:.2f}%")
    print(f"Total Trading Days: {len(backtest.timeline)}")
    print(f"Regime Switches:    {len(set(backtest.regime_history))}")
    print(f"Ending Regime:      {backtest.regime_history[-1]} (0=Cash/Defensive, 1=Risk-On)")
    print("="*60)

if __name__ == "__main__":
    # Ensure our terminal runs from the correct directory
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    main()
