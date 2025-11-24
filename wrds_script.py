"""
WRDS Data Download Script for CS1420 Capstone
Fetches monthly stock data from CRSP for equity return prediction
"""

import os
from pathlib import Path
import sys

# Set PGPASSFILE BEFORE importing wrds (the PostgreSQL driver reads it at import time)
pgpass_path = Path.home() / ".pgpass"
pgpass_absolute = pgpass_path.resolve()
if pgpass_absolute.exists():
    os.environ["PGPASSFILE"] = str(pgpass_absolute)

import wrds
import pandas as pd
import numpy as np

# Import configuration
from config import DATA_DIR, START_DATE, END_DATE, SHARE_CODES, EXCHANGE_CODES

# Output file
OUTPUT_FILE = DATA_DIR / 'msf_data.parquet'


def connect_to_wrds():
    db = wrds.Connection()
    return db
    


def fetch_monthly_data(db, start_date, end_date):
    """
    Fetch monthly stock data from CRSP.
    
    Fields:
    - permno: Permanent security identifier
    - date: Date
    - prc: Price (negative indicates bid/ask average)
    - ret: Monthly return
    - shrout: Shares outstanding (in thousands)
    - dlret: Delisting return (from msedelist)
    - dlstcd: Delisting code (from msedelist)
    - hsiccd: Historical SIC industry code
    """
    sql_query = f"""
    SELECT
        msf.permno,
        msf.date,
        msf.prc,
        msf.ret,
        msf.shrout,
        COALESCE(dl.dlret, 0) AS dlret,
        COALESCE(dl.dlstcd, 0) AS dlstcd,
        msf.hsiccd AS siccd
    FROM
        crsp.msf AS msf
    INNER JOIN crsp.stocknames AS sn
        ON msf.permno = sn.permno
        AND msf.date >= sn.namedt
        AND msf.date <= COALESCE(sn.nameenddt, CURRENT_DATE)
    LEFT JOIN crsp.msedelist AS dl
        ON msf.permno = dl.permno
        AND msf.date = dl.dlstdt
    WHERE 
        msf.date BETWEEN '{start_date}' AND '{end_date}'
        AND sn.shrcd IN ({','.join(map(str, SHARE_CODES))})    -- Common stocks only
        AND sn.exchcd IN ({','.join(map(str, EXCHANGE_CODES))})  -- NYSE, AMEX, NASDAQ
    ORDER BY
        msf.date, msf.permno
    """
    
    print(f"\nFetching data from {start_date} to {end_date}...")
    try:
        data = db.raw_sql(sql_query, date_cols=['date'])
        print(f"✓ Downloaded {len(data):,} observations")
        print(f"✓ {data['permno'].nunique():,} unique stocks")
        print(f"✓ {data['date'].nunique()} unique months")
        return data
    except Exception as e:
        print(f"✗ Query failed: {e}")
        sys.exit(1)


def clean_data(df):
    """Basic data cleaning."""
    print("\nCleaning data...")
    original_rows = len(df)
    
    # Convert price to absolute value (negative means bid/ask average)
    df['prc'] = df['prc'].abs()
    
    # Remove missing returns (but keep first observation for each stock)
    # We'll handle this more carefully in feature engineering
    
    # Sort by date and permno
    df = df.sort_values(['date', 'permno']).reset_index(drop=True)
    
    print(f"✓ Cleaned data: {len(df):,} rows (removed {original_rows - len(df):,})")
    return df


def save_data(df, filepath):
    """Save data to parquet format."""
    # Create directory if it doesn't exist
    filepath.parent.mkdir(parents=True, exist_ok=True)
    
    print(f"\nSaving data to {filepath}...")
    df.to_parquet(filepath, index=False)
    print(f"✓ Data saved successfully")
    
    # Show file size
    file_size_mb = filepath.stat().st_size / (1024 * 1024)
    print(f"✓ File size: {file_size_mb:.2f} MB")


def main():
    """Main execution function."""
    print("=" * 60)
    print("WRDS Data Download Script")
    print("CS1420 Capstone: Predicting Equity Returns")
    print("=" * 60)
    
    # Connect to WRDS
    db = connect_to_wrds()
    
    try:
        # Fetch data
        data = fetch_monthly_data(db, START_DATE, END_DATE)
        
        # Clean data
        data = clean_data(data)
        
        # Display sample
        print("\nData preview:")
        print(data.head(10))
        print("\nData info:")
        print(data.info())
        
        # Save data
        save_data(data, OUTPUT_FILE)
        
        print("\n" + "=" * 60)
        print("✓ All done! Your data is ready for feature engineering.")
        print(f"✓ Saved to: {OUTPUT_FILE}")
        print("=" * 60)
        
    finally:
        # Always close the connection
        db.close()
        print("\n✓ WRDS connection closed.")


if __name__ == "__main__":
    main()