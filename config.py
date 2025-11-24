"""
Configuration file for CS1420 Capstone Project
Centralized parameters for data fetching, feature engineering, and modeling
"""

from pathlib import Path

# ============================================================================
# PROJECT PATHS
# ============================================================================
PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / 'data'
MODELS_DIR = PROJECT_ROOT / 'models'
RESULTS_DIR = PROJECT_ROOT / 'results'

# Create directories if they don't exist
DATA_DIR.mkdir(exist_ok=True)
MODELS_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)


# ============================================================================
# DATA PARAMETERS
# ============================================================================
START_DATE = '2015-01-01'
END_DATE = '2024-12-31'

# CRSP filters
SHARE_CODES = [10, 11]  # Common stocks only
EXCHANGE_CODES = [1, 2, 3]  # NYSE, AMEX, NASDAQ


# ============================================================================
# FEATURE ENGINEERING PARAMETERS
# ============================================================================

# Momentum features
MOMENTUM_PERIODS = [6, 12]  # months

# Reversal feature
REVERSAL_PERIOD = 1  # month

# Volatility feature
VOLATILITY_WINDOW = 60  # days (approximately 3 months of trading days)

# Volume feature
VOLUME_WINDOW = 20  # days (approximately 1 month)

# Minimum observations required
MIN_OBSERVATIONS = 12  # Minimum months of data for a stock


# ============================================================================
# MODELING PARAMETERS
# ============================================================================

# Train/validation/test split
TRAIN_END = '2022-12-31'
VAL_END = '2023-12-31'
TEST_START = '2024-01-01'

# Cross-validation
N_FOLDS = 5  # Time-series splits

# Models to train
MODELS = {
    'ridge': {'alpha': [0.1, 1.0, 10.0, 100.0]},
    'lasso': {'alpha': [0.001, 0.01, 0.1, 1.0]},
    'random_forest': {
        'n_estimators': [100, 200],
        'max_depth': [5, 10, 15],
        'min_samples_split': [10, 20]
    },
    'gradient_boosting': {
        'n_estimators': [100, 200],
        'learning_rate': [0.01, 0.1],
        'max_depth': [3, 5]
    }
}


# ============================================================================
# PORTFOLIO PARAMETERS
# ============================================================================

# Long/short strategy
N_LONG = 50   # Top N stocks to long
N_SHORT = 50  # Bottom N stocks to short

# Transaction costs (basis points)
TRANSACTION_COST_BPS = 10  # 10 bps = 0.1%

# Rebalancing
REBALANCE_FREQ = 'M'  # Monthly


# ============================================================================
# EVALUATION METRICS
# ============================================================================

METRICS = [
    'r2',                  # R-squared
    'ic',                  # Information Coefficient (rank correlation)
    'sharpe',              # Sharpe ratio of portfolio
    'max_drawdown',        # Maximum drawdown
    'hit_rate'             # % of correct direction predictions
]


# ============================================================================
# RANDOM SEED (for reproducibility)
# ============================================================================
RANDOM_SEED = 42

