"""
Quick script to inspect the downloaded WRDS data
"""

import pandas as pd
from pathlib import Path

# Load the data
data_file = Path(__file__).parent / 'data' / 'msf_data.parquet'

print("=" * 60)
print("WRDS Data Inspection")
print("=" * 60)

# Load data
print(f"\nLoading data from: {data_file}")
df = pd.read_parquet(data_file)

# Basic info
print(f"\n{'='*60}")
print("BASIC INFO")
print(f"{'='*60}")
print(f"Total rows: {len(df):,}")
print(f"Date range: {df['date'].min()} to {df['date'].max()}")
print(f"Unique stocks (permno): {df['permno'].nunique():,}")
print(f"Unique months: {df['date'].nunique()}")
print(f"\nColumns: {list(df.columns)}")

# Data types
print(f"\n{'='*60}")
print("DATA TYPES")
print(f"{'='*60}")
print(df.dtypes)

# Sample data
print(f"\n{'='*60}")
print("SAMPLE DATA (first 10 rows)")
print(f"{'='*60}")
print(df.head(10))

# Summary statistics
print(f"\n{'='*60}")
print("SUMMARY STATISTICS")
print(f"{'='*60}")
print(df[['prc', 'ret', 'shrout', 'dlret', 'dlstcd', 'siccd']].describe())

# Check for missing values
print(f"\n{'='*60}")
print("MISSING VALUES")
print(f"{'='*60}")
missing = df.isnull().sum()
print(missing[missing > 0] if missing.sum() > 0 else "No missing values!")

# Check data quality
print(f"\n{'='*60}")
print("DATA QUALITY CHECKS")
print(f"{'='*60}")
print(f"Stocks with returns: {df['ret'].notna().sum():,} ({df['ret'].notna().sum()/len(df)*100:.1f}%)")
print(f"Stocks with prices: {df['prc'].notna().sum():,} ({df['prc'].notna().sum()/len(df)*100:.1f}%)")
print(f"Delisted stocks (dlstcd != 0): {(df['dlstcd'] != 0).sum():,}")
print(f"Stocks with SIC codes: {df['siccd'].notna().sum():,} ({df['siccd'].notna().sum()/len(df)*100:.1f}%)")

# Check by year
print(f"\n{'='*60}")
print("OBSERVATIONS BY YEAR")
print(f"{'='*60}")
df['year'] = pd.to_datetime(df['date']).dt.year
yearly_counts = df.groupby('year').agg({
    'permno': 'nunique',
    'date': 'count'
}).rename(columns={'permno': 'unique_stocks', 'date': 'total_obs'})
print(yearly_counts)

# Sample by stock
print(f"\n{'='*60}")
print("SAMPLE: First 5 stocks (showing all their observations)")
print(f"{'='*60}")
sample_permnos = df['permno'].unique()[:5]
for permno in sample_permnos:
    stock_data = df[df['permno'] == permno].sort_values('date')
    print(f"\nStock {permno}: {len(stock_data)} observations")
    print(stock_data[['date', 'prc', 'ret', 'shrout', 'siccd']].head())

print(f"\n{'='*60}")
print("✓ Data inspection complete!")
print(f"{'='*60}")

