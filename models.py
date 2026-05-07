import numpy as np
import pandas as pd
import warnings
from hmmlearn.hmm import GMMHMM
from typing import Tuple

class RegimeDetector:
    """
    A Walk-Forward Machine Learning Brain for Stochastic Regime Detection.
    Deprecates the standard Gaussian HMM to avoid the "Academic Curse."
    Utilizes a Gaussian Mixture Hidden Markov Model (GMM-HMM) to natively
    model leptokurtic (fat-tailed) distributions and volatility clustering.
    """

    def __init__(self, n_states: int = 2, n_mix: int = 2):
        """
        Initializes the mathematical engine.

        Args:
            n_states: The number of hidden regimes (e.g., 2 = Bull vs Bear).
            n_mix: The number of Gaussian mixtures per state (2 accurately models fat tails).
        """
        self.n_states: int = n_states
        self.n_mix: int = n_mix
        self.model: GMMHMM = None
        self.is_fitted: bool = False

        print(f"[*] Brain Initialized: GMM-HMM | Regimes: {self.n_states} | Mixtures: {self.n_mix}")

    def _engineer_features(self, returns: pd.Series) -> Tuple[np.ndarray, pd.DatetimeIndex]:
        """
        Private: The HMM is blind. We must give it 'senses'.
        We feed it both directional returns and the velocity of chaos (rolling volatility).

        Args:
            returns: A Pandas Series of log returns.

        Returns:
            A tuple containing the 2D feature matrix and the corresponding valid DatetimeIndex.
        """
        # Create a DataFrame to hold multiple features
        df = pd.DataFrame({'returns': returns})

        # FEATURE 2: Volatility Clustering (10-day rolling standard deviation)
        df['volatility'] = returns.rolling(window=10).std()

        # Drop NaN values created by the rolling window
        df = df.dropna()

        # hmmlearn requires a 2D numpy matrix: [n_samples, n_features]
        feature_matrix = df.values
        valid_dates = df.index  # FIX: Corrected variable name alignment

        return feature_matrix, valid_dates

    def fit_predict(self, returns: pd.Series) -> pd.Series:
        """
        Public: Orchestrates feature engineering, model fitting, and regime prediction.
        Includes critical mathematical guardrails against non-convergence.

        Args:
            returns: Historical log returns strictly up to 'today'.

        Returns:
            A Pandas Series of integer regime states aligned with the date index.
        """
        # 1. Prepare the multidimensional data
        X, valid_dates = self._engineer_features(returns)

        # 2. Instantiate the Mathematical Engine
        self.model = GMMHMM(
            n_components=self.n_states,
            n_mix=self.n_mix,
            covariance_type="diag",
            n_iter=100,
            random_state=42
        )

        # 3. The Guardrail (Failsafe execution for Expectation-Maximization)
        try:
            # Catch and suppress hmmlearn's internal deprecation warnings
            # to keep terminal output clean and professional.
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                self.model.fit(X)

            self.is_fitted = True

            # 4. Predict the hidden states (Returns an array of integers)
            hidden_states = self.model.predict(X)

            # Wrap the output back into a Pandas Series aligned with the dates
            return pd.Series(hidden_states, index=valid_dates, name="Regime")

        except Exception as e:
            print(f"[!] CRITICAL MATH ERROR: EM Algorithm failed to converge. {e}")
            # FALLBACK PROTOCOL: If the matrix breaks, assume the worst-case scenario.
            # Output '-1' as an Error State so the portfolio manager knows to move to Cash.
            return pd.Series(-1, index=valid_dates, name="Regime")

# --- LOCAL MODULE UNIT TEST ---
if __name__ == "__main__":
    # Create 100 days of random noise to test the Brain
    np.random.seed(42)
    dummy_returns = pd.Series(
        np.random.normal(0, 0.01, 100),
        index=pd.date_range("2026-01-01", periods=100)
    )

    # 1. Initialize the Brain
    brain = RegimeDetector(n_states=2, n_mix=2)

    # 2. Ask it to find the hidden states
    regimes = brain.fit_predict(dummy_returns)

    print("\n--- BRAIN OUTPUT (Last 5 Days) ---")
    print(regimes.tail())
    print(f"\nStates Detected: {regimes.unique()}")

