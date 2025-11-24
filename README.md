# CS1420 Capstone: Predicting Cross-Sectional Equity Returns with Machine Learning

## Project Overview
This project applies supervised learning techniques to predict monthly stock returns and create a market-neutral long/short portfolio.

## Setup Instructions

### 1. Install Dependencies
```bash
# Navigate to project root
cd /Users/oliver/Brown/CS1420

# Activate your virtual environment
source env/bin/activate  # On Mac/Linux
# OR
env\Scripts\activate  # On Windows

# Install required packages
pip install -r requirements.txt
```

### 2. Set Up WRDS Access
You need a WRDS (Wharton Research Data Services) account to download data.

**Create a `.pgpass` file:**
```bash
# Mac/Linux: ~/.pgpass
echo "wrds-pgdata.wharton.upenn.edu:9737:wrds:YOUR_USERNAME:YOUR_PASSWORD" > ~/.pgpass
chmod 600 ~/.pgpass

# Windows: %USERPROFILE%\.pgpass
# Create the file manually with the same content
```

Replace `YOUR_USERNAME` and `YOUR_PASSWORD` with your WRDS credentials.

### 3. Verify Installation
```bash
# Test WRDS connection
cd Capstone
python test_wrds.py
```

## Project Structure

```
Capstone/
├── README.md              # This file
├── config.py              # Configuration parameters
├── wrds_script.py         # Data download script
├── data/                  # Downloaded data (created automatically)
│   └── msf_data.parquet
├── notebooks/             # Jupyter notebooks (optional)
├── models/                # Saved models
└── results/               # Results and visualizations
```

## Usage

### Step 1: Download Data
```bash
python wrds_script.py
```

This will:
- Connect to WRDS
- Download monthly stock data (2015-2024)
- Clean and save to `data/msf_data.parquet`

### Step 2: Feature Engineering
(Coming next - we'll create this together)

### Step 3: Model Training
(Coming next)

### Step 4: Evaluation & Backtesting
(Coming next)

## Key Features to Engineer

Based on your proposal, we'll create:

1. **Momentum** - Cumulative returns over 6 and 12 months
2. **1-month reversal** - Short-term mean reversion
3. **Realized volatility** - 60-day volatility
4. **Average dollar volume** - Liquidity measure
5. **Market cap (size)** - Company scale
6. **Sector-neutral rankings** - Balanced across sectors

## Anticipated Challenges

- **Overfitting**: Use proper regularization and cross-validation
- **Look-ahead bias**: Only use data available at time t
- **Non-stationarity**: Validate on out-of-sample periods
- **Transaction costs**: Account for realistic trading frictions

## Next Steps

1. ✓ Set up environment and data download
2. Build feature engineering pipeline
3. Implement train/test splitting (time-series aware)
4. Train and compare models
5. Backtest portfolio strategy
6. Write final report

## Resources

- [WRDS Python Documentation](https://wrds-www.wharton.upenn.edu/pages/support/programming-wrds/programming-python/)
- [CRSP Data Guide](https://wrds-www.wharton.upenn.edu/pages/get-data/center-research-security-prices-crsp/)

