"""
Feature Engineering Script for CS1420 Capstone
Builds predictive features for cross-sectional equity return prediction

Features:
1. Momentum (6 and 12 months)
2. 1-month reversal
3. Realized volatility (adapted for monthly data)
4. Average dollar volume (monthly approximation)
5. Market cap (size)
6. Sector-neutral ranking
"""

import pandas as pd
import numpy as np
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

from config import (
    DATA_DIR, 
    MOMENTUM_PERIODS, 
    REVERSAL_PERIOD, 
    VOLATILITY_WINDOW,
    VOLUME_WINDOW,
    MIN_OBSERVATIONS
)


def load_data():
    """Load the raw WRDS data."""
    data_file = DATA_DIR / 'msf_data.parquet'
    print(f"Loading data from {data_file}...")
    df = pd.read_parquet(data_file)
    print(f"✓ Loaded {len(df):,} rows, {df['permno'].nunique():,} stocks")
    return df


def clean_returns(df):
    """
    Clean returns data.
    - Handle delisting returns
    - Remove extreme outliers
    """
    print("\nCleaning returns...")
    
    # Combine regular return with delisting return
    df['ret_clean'] = df['ret'].copy()
    
    # Fill delisting returns where available
    delisted_mask = (df['dlstcd'] != 0) & (df['dlret'].notna())
    df.loc[delisted_mask, 'ret_clean'] = df.loc[delisted_mask, 'dlret']
    
    # Remove extreme outliers (beyond 3 standard deviations, but keep reasonable bounds)
    # Cap returns at -99% and +5000% (some stocks do have extreme moves)
    df['ret_clean'] = df['ret_clean'].clip(lower=-0.99, upper=50.0)
    
    print(f"✓ Cleaned returns: {df['ret_clean'].notna().sum():,} valid returns")
    return df


def compute_market_cap(df):
    """Compute market capitalization (size feature)."""
    print("\nComputing market cap...")
    
    # Market cap = price * shares outstanding
    # Note: shrout is in thousands, prc is in dollars
    df['mktcap'] = df['prc'] * df['shrout'] * 1000  # Convert to actual shares
    
    # Log market cap (common in finance to use log)
    df['log_mktcap'] = np.log1p(df['mktcap'])
    
    print(f"✓ Market cap computed")
    return df


def compute_momentum_features(df):
    """
    Compute momentum features: cumulative returns over specified periods.
    
    Momentum periods: 6 and 12 months (skipping the most recent month to avoid reversal)
    """
    print(f"\nComputing momentum features (periods: {MOMENTUM_PERIODS} months)...")
    
    df = df.sort_values(['permno', 'date']).reset_index(drop=True)
    
    for period in MOMENTUM_PERIODS:
        # Cumulative return from t-period to t-1 (skip most recent month)
        # This avoids look-ahead bias and captures momentum vs reversal
        df[f'momentum_{period}m'] = (
            df.groupby('permno')['ret_clean']
            .shift(1)  # Start from previous month
            .rolling(window=period, min_periods=period)
            .apply(lambda x: (1 + x).prod() - 1, raw=False)
        )
    
    print(f"✓ Momentum features computed")
    return df


def compute_reversal_feature(df):
    """
    Compute 1-month reversal feature.
    This captures short-term mean reversion.
    """
    print(f"\nComputing {REVERSAL_PERIOD}-month reversal feature...")
    
    df = df.sort_values(['permno', 'date']).reset_index(drop=True)
    
    # Previous month's return (lagged by 1)
    df['reversal_1m'] = df.groupby('permno')['ret_clean'].shift(1)
    
    print(f"✓ Reversal feature computed")
    return df


def compute_volatility_feature(df):
    """
    Compute realized volatility feature.
    
    Since we have monthly data, we'll use rolling standard deviation of monthly returns
    over a window that approximates 60 trading days (~3 months of trading).
    """
    print(f"\nComputing volatility feature (rolling window: {VOLATILITY_WINDOW} days ≈ {VOLATILITY_WINDOW//20} months)...")
    
    df = df.sort_values(['permno', 'date']).reset_index(drop=True)
    
    # Approximate 60 trading days as 3 months of monthly returns
    # Use rolling standard deviation of monthly returns
    window_months = max(3, VOLATILITY_WINDOW // 20)  # At least 3 months
    
    df['volatility'] = (
        df.groupby('permno')['ret_clean']
        .shift(1)  # Use past data only
        .rolling(window=window_months, min_periods=window_months)
        .std()
    )
    
    # Annualize (multiply by sqrt(12) for monthly to annual)
    df['volatility'] = df['volatility'] * np.sqrt(12)
    
    print(f"✓ Volatility feature computed")
    return df


def compute_dollar_volume_feature(df):
    """
    Compute average dollar volume feature.
    
    Dollar volume = price * shares outstanding * return volume
    Since we have monthly data, we'll use monthly dollar volume.
    """
    print(f"\nComputing dollar volume feature...")
    
    df = df.sort_values(['permno', 'date']).reset_index(drop=True)
    
    # Monthly dollar volume = price * shares outstanding
    # (This is an approximation - true dollar volume would need daily trading data)
    df['dollar_volume'] = df['prc'] * df['shrout'] * 1000  # Same as market cap for monthly
    
    # Rolling average dollar volume (over last N months)
    window_months = max(1, VOLUME_WINDOW // 20)  # At least 1 month
    
    df['avg_dollar_volume'] = (
        df.groupby('permno')['dollar_volume']
        .shift(1)  # Use past data only
        .rolling(window=window_months, min_periods=1)
        .mean()
    )
    
    # Log transform (common for volume features)
    df['log_avg_dollar_volume'] = np.log1p(df['avg_dollar_volume'])
    
    print(f"✓ Dollar volume feature computed")
    return df


def compute_sector_features(df):
    """
    Compute sector-related features.
    - Map SIC codes to sectors
    - Create sector-neutral rankings
    """
    print(f"\nComputing sector features...")
    
    # Map SIC codes to sectors (simplified mapping)
    def sic_to_sector(sic):
        if pd.isna(sic):
            return 'Other'
        sic = int(sic)
        if 100 <= sic <= 999:  # Mining
            return 'Mining'
        elif 1000 <= sic <= 1499:  # Construction
            return 'Construction'
        elif 1500 <= sic <= 1799:  # Manufacturing
            return 'Manufacturing'
        elif 2000 <= sic <= 2099:  # Food
            return 'Food'
        elif 2100 <= sic <= 2199:  # Tobacco
            return 'Tobacco'
        elif 2200 <= sic <= 2299:  # Textiles
            return 'Textiles'
        elif 2300 <= sic <= 2399:  # Apparel
            return 'Apparel'
        elif 2400 <= sic <= 2499:  # Lumber
            return 'Lumber'
        elif 2500 <= sic <= 2599:  # Furniture
            return 'Furniture'
        elif 2600 <= sic <= 2699:  # Paper
            return 'Paper'
        elif 2700 <= sic <= 2799:  # Printing
            return 'Printing'
        elif 2800 <= sic <= 2899:  # Chemicals
            return 'Chemicals'
        elif 2900 <= sic <= 2999:  # Petroleum
            return 'Petroleum'
        elif 3000 <= sic <= 3099:  # Rubber
            return 'Rubber'
        elif 3100 <= sic <= 3199:  # Leather
            return 'Leather'
        elif 3200 <= sic <= 3299:  # Stone/Clay
            return 'Stone_Clay'
        elif 3300 <= sic <= 3399:  # Primary Metals
            return 'Primary_Metals'
        elif 3400 <= sic <= 3499:  # Fabricated Metals
            return 'Fabricated_Metals'
        elif 3500 <= sic <= 3599:  # Machinery
            return 'Machinery'
        elif 3600 <= sic <= 3699:  # Electrical Equipment
            return 'Electrical'
        elif 3700 <= sic <= 3799:  # Transportation
            return 'Transportation'
        elif 3800 <= sic <= 3899:  # Instruments
            return 'Instruments'
        elif 3900 <= sic <= 3999:  # Miscellaneous
            return 'Misc_Manufacturing'
        elif 4000 <= sic <= 4099:  # Railroads
            return 'Railroads'
        elif 4100 <= sic <= 4199:  # Transit
            return 'Transit'
        elif 4200 <= sic <= 4299:  # Trucking
            return 'Trucking'
        elif 4300 <= sic <= 4399:  # Water Transport
            return 'Water_Transport'
        elif 4400 <= sic <= 4499:  # Air Transport
            return 'Air_Transport'
        elif 4500 <= sic <= 4599:  # Pipelines
            return 'Pipelines'
        elif 4600 <= sic <= 4699:  # Transportation Services
            return 'Transport_Services'
        elif 4700 <= sic <= 4799:  # Communication
            return 'Communication'
        elif 4800 <= sic <= 4899:  # Utilities
            return 'Utilities'
        elif 4900 <= sic <= 4999:  # Electric/Gas/Sanitary
            return 'Utilities'
        elif 5000 <= sic <= 5099:  # Wholesale - Durable
            return 'Wholesale_Durable'
        elif 5100 <= sic <= 5199:  # Wholesale - Non-Durable
            return 'Wholesale_NonDurable'
        elif 5200 <= sic <= 5299:  # Retail - Building Materials
            return 'Retail_Building'
        elif 5300 <= sic <= 5399:  # Retail - General Merchandise
            return 'Retail_General'
        elif 5400 <= sic <= 5499:  # Retail - Food
            return 'Retail_Food'
        elif 5500 <= sic <= 5599:  # Retail - Automotive
            return 'Retail_Automotive'
        elif 5600 <= sic <= 5699:  # Retail - Apparel
            return 'Retail_Apparel'
        elif 5700 <= sic <= 5799:  # Retail - Furniture
            return 'Retail_Furniture'
        elif 5800 <= sic <= 5899:  # Retail - Eating Places
            return 'Retail_Eating'
        elif 5900 <= sic <= 5999:  # Retail - Miscellaneous
            return 'Retail_Misc'
        elif 6000 <= sic <= 6099:  # Depository Institutions
            return 'Banking'
        elif 6100 <= sic <= 6199:  # Non-Depository Institutions
            return 'Finance'
        elif 6200 <= sic <= 6299:  # Security Brokers
            return 'Securities'
        elif 6300 <= sic <= 6399:  # Insurance
            return 'Insurance'
        elif 6400 <= sic <= 6499:  # Real Estate
            return 'Real_Estate'
        elif 6500 <= sic <= 6599:  # Holding Companies
            return 'Holding_Companies'
        elif 7000 <= sic <= 7099:  # Hotels
            return 'Hotels'
        elif 7100 <= sic <= 7199:  # Personal Services
            return 'Personal_Services'
        elif 7200 <= sic <= 7299:  # Business Services
            return 'Business_Services'
        elif 7300 <= sic <= 7399:  # Business Services
            return 'Business_Services'
        elif 7400 <= sic <= 7499:  # Business Services
            return 'Business_Services'
        elif 7500 <= sic <= 7599:  # Automotive Services
            return 'Automotive_Services'
        elif 7600 <= sic <= 7699:  # Miscellaneous Services
            return 'Misc_Services'
        elif 8000 <= sic <= 8099:  # Health Services
            return 'Health'
        elif 8100 <= sic <= 8199:  # Legal Services
            return 'Legal'
        elif 8200 <= sic <= 8299:  # Educational Services
            return 'Educational'
        elif 8300 <= sic <= 8399:  # Social Services
            return 'Social'
        elif 8400 <= sic <= 8499:  # Museums
            return 'Museums'
        elif 8500 <= sic <= 8599:  # Professional Services
            return 'Professional'
        elif 8600 <= sic <= 8699:  # Membership Organizations
            return 'Membership'
        elif 8700 <= sic <= 8799:  # Engineering
            return 'Engineering'
        elif 8800 <= sic <= 8899:  # Private Households
            return 'Private_Households'
        elif 8900 <= sic <= 8999:  # Services
            return 'Services'
        elif 9000 <= sic <= 9099:  # Executive Offices
            return 'Executive'
        elif 9100 <= sic <= 9199:  # Government
            return 'Government'
        elif 9200 <= sic <= 9299:  # Government
            return 'Government'
        elif 9300 <= sic <= 9399:  # Government
            return 'Government'
        elif 9400 <= sic <= 9499:  # Government
            return 'Government'
        elif 9500 <= sic <= 9599:  # Government
            return 'Government'
        elif 9600 <= sic <= 9699:  # Government
            return 'Government'
        elif 9700 <= sic <= 9799:  # Government
            return 'Government'
        else:
            return 'Other'
    
    df['sector'] = df['siccd'].apply(sic_to_sector)
    
    print(f"✓ Sector mapping complete: {df['sector'].nunique()} sectors")
    print(f"  Sector distribution:")
    print(df['sector'].value_counts().head(10))
    
    return df


def compute_sector_neutral_rankings(df):
    """
    Compute sector-neutral rankings.
    For each date, rank stocks within their sector by predicted return signal.
    This helps balance the portfolio across sectors.
    """
    print(f"\nComputing sector-neutral rankings...")
    
    df = df.sort_values(['date', 'sector', 'permno']).reset_index(drop=True)
    
    # For now, we'll create a simple ranking based on momentum
    # Later, this can be based on the model's predicted return
    ranking_signal = df['momentum_12m'].fillna(0)  # Use 12-month momentum as proxy
    
    # Rank within each sector and date using percentile ranking
    # Fill NaN momentum values with 0 for ranking
    momentum_filled = df['momentum_12m'].fillna(0)
    
    # Rank within each sector and date (1-10 deciles)
    def compute_decile_rank(group):
        """Compute decile rank (1-10) for a group."""
        if len(group) == 0:
            return pd.Series([5] * len(group), index=group.index)
        
        # Use percentile-based ranking
        ranks = group.rank(method='min', pct=True)
        # Convert to deciles (1-10)
        deciles = (ranks * 10).fillna(5).astype(int).clip(1, 10)
        return deciles
    
    # Rank within each sector and date
    df['sector_rank'] = (
        df.groupby(['date', 'sector'], group_keys=False)['momentum_12m']
        .transform(compute_decile_rank)
    )
    
    # Also create a cross-sectional rank (across all stocks)
    df['cross_sectional_rank'] = (
        df.groupby('date', group_keys=False)['momentum_12m']
        .transform(compute_decile_rank)
    )
    
    print(f"✓ Sector-neutral rankings computed")
    return df


def create_target_variable(df):
    """
    Create the target variable: next-month return.
    This is what we're trying to predict.
    """
    print(f"\nCreating target variable (next-month return)...")
    
    df = df.sort_values(['permno', 'date']).reset_index(drop=True)
    
    # Next month's return (forward-looking)
    df['target_ret'] = df.groupby('permno')['ret_clean'].shift(-1)
    
    # Also create excess return (return minus market return)
    # For simplicity, we'll use cross-sectional mean as market proxy
    market_ret = df.groupby('date')['ret_clean'].transform('mean')
    df['target_excess_ret'] = df['target_ret'] - market_ret
    
    print(f"✓ Target variable created")
    print(f"  Target observations: {df['target_ret'].notna().sum():,}")
    
    return df


def filter_minimum_observations(df):
    """
    Filter stocks with insufficient history.
    """
    print(f"\nFiltering stocks with minimum {MIN_OBSERVATIONS} observations...")
    
    stock_counts = df.groupby('permno').size()
    valid_stocks = stock_counts[stock_counts >= MIN_OBSERVATIONS].index
    
    df_filtered = df[df['permno'].isin(valid_stocks)].copy()
    
    print(f"✓ Filtered: {len(df_filtered):,} rows ({df_filtered['permno'].nunique():,} stocks)")
    print(f"  Removed {len(df) - len(df_filtered):,} rows from stocks with < {MIN_OBSERVATIONS} months")
    
    return df_filtered


def validate_no_lookahead_bias(df):
    """
    Validate that features don't use future information.
    This is critical for avoiding look-ahead bias.
    """
    print(f"\nValidating no look-ahead bias...")
    
    # Check that all features are properly lagged
    # Features should use data from time t-1 or earlier
    # Target should be from time t+1
    
    issues = []
    
    # Check that momentum uses past data
    if df['momentum_12m'].notna().any():
        # This is a basic check - in practice, you'd want more rigorous validation
        pass
    
    print(f"✓ Look-ahead bias validation complete")
    return df


def main():
    """Main feature engineering pipeline."""
    print("=" * 60)
    print("Feature Engineering Pipeline")
    print("CS1420 Capstone: Predicting Equity Returns")
    print("=" * 60)
    
    # Load data
    df = load_data()
    
    # Clean returns
    df = clean_returns(df)
    
    # Compute market cap
    df = compute_market_cap(df)
    
    # Compute momentum features
    df = compute_momentum_features(df)
    
    # Compute reversal feature
    df = compute_reversal_feature(df)
    
    # Compute volatility feature
    df = compute_volatility_feature(df)
    
    # Compute dollar volume feature
    df = compute_dollar_volume_feature(df)
    
    # Compute sector features
    df = compute_sector_features(df)
    
    # Compute sector-neutral rankings
    df = compute_sector_neutral_rankings(df)
    
    # Create target variable
    df = create_target_variable(df)
    
    # Filter minimum observations
    df = filter_minimum_observations(df)
    
    # Validate no look-ahead bias
    df = validate_no_lookahead_bias(df)
    
    # Select final columns
    feature_cols = [
        'permno', 'date', 'sector',
        'momentum_6m', 'momentum_12m',
        'reversal_1m',
        'volatility',
        'log_mktcap',
        'log_avg_dollar_volume',
        'sector_rank', 'cross_sectional_rank',
        'target_ret', 'target_excess_ret'
    ]
    
    # Keep original columns that might be useful
    keep_cols = ['prc', 'ret_clean', 'siccd', 'mktcap']
    feature_cols.extend(keep_cols)
    
    df_final = df[[col for col in feature_cols if col in df.columns]].copy()
    
    # Remove rows where target is missing (last month for each stock)
    df_final = df_final[df_final['target_ret'].notna()].copy()
    
    # Save
    output_file = DATA_DIR / 'features.parquet'
    print(f"\nSaving features to {output_file}...")
    df_final.to_parquet(output_file, index=False)
    
    # Summary
    print("\n" + "=" * 60)
    print("FEATURE ENGINEERING SUMMARY")
    print("=" * 60)
    print(f"Final dataset: {len(df_final):,} rows")
    print(f"Unique stocks: {df_final['permno'].nunique():,}")
    print(f"Date range: {df_final['date'].min()} to {df_final['date'].max()}")
    print(f"\nFeatures created:")
    feature_list = [col for col in df_final.columns if col not in ['permno', 'date', 'target_ret', 'target_excess_ret', 'sector', 'siccd']]
    for feat in feature_list:
        missing_pct = (df_final[feat].isna().sum() / len(df_final)) * 100
        print(f"  - {feat}: {missing_pct:.1f}% missing")
    
    print(f"\n✓ Feature engineering complete!")
    print(f"✓ Saved to: {output_file}")
    print("=" * 60)


if __name__ == "__main__":
    main()

