"""
Model Training Script for CS1420 Capstone
Trains and evaluates linear models for cross-sectional equity return prediction

Models:
1. Linear Regression (baseline)
2. Ridge Regression (L2 regularization)
3. Lasso Regression (L1 regularization)
"""

import pandas as pd
import numpy as np
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error
from scipy.stats import spearmanr

from config import (
    DATA_DIR,
    MODELS_DIR,
    RESULTS_DIR,
    TRAIN_END,
    VAL_END,
    TEST_START,
    RANDOM_SEED
)

# Set random seed for reproducibility
np.random.seed(RANDOM_SEED)


def load_features():
    """Load the engineered features."""
    features_file = DATA_DIR / 'features.parquet'
    print(f"Loading features from {features_file}...")
    df = pd.read_parquet(features_file)
    print(f"✓ Loaded {len(df):,} rows, {df['permno'].nunique():,} stocks")
    return df


def prepare_features(df):
    """
    Prepare features for modeling.
    - Select feature columns
    - Handle missing values
    - Create feature matrix and target
    """
    print("\nPreparing features...")
    
    # Feature columns (exclude identifiers and targets)
    feature_cols = [
        'momentum_6m', 'momentum_12m',
        'reversal_1m',
        'volatility',
        'log_mktcap',
        'log_avg_dollar_volume',
        'sector_rank', 'cross_sectional_rank'
    ]
    
    # Check which features exist
    available_features = [col for col in feature_cols if col in df.columns]
    print(f"  Available features: {available_features}")
    
    # Create feature matrix
    X = df[available_features].copy()
    y = df['target_ret'].copy()  # Next-month return
    
    # Keep metadata for later analysis
    metadata = df[['permno', 'date', 'sector', 'target_ret']].copy()
    
    # Handle missing values
    print(f"\n  Missing values before imputation:")
    missing = X.isnull().sum()
    print(missing[missing > 0])
    
    # Simple imputation: fill with median (computed on training set later)
    # For now, just drop rows with any missing values in critical features
    # (We'll do proper train-set-based imputation in the split function)
    
    print(f"  Feature matrix shape: {X.shape}")
    print(f"  Target shape: {y.shape}")
    
    return X, y, metadata, available_features


def split_data_time_series(X, y, metadata, train_end, val_end, test_start):
    """
    Split data into train/validation/test sets (time-series aware).
    No shuffling - respect temporal order.
    """
    print(f"\nSplitting data (time-series aware)...")
    print(f"  Train: up to {train_end}")
    print(f"  Validation: {train_end} to {val_end}")
    print(f"  Test: from {test_start}")
    
    # Convert dates to datetime if needed
    if not pd.api.types.is_datetime64_any_dtype(metadata['date']):
        metadata['date'] = pd.to_datetime(metadata['date'])
    
    train_end_dt = pd.to_datetime(train_end)
    val_end_dt = pd.to_datetime(val_end)
    test_start_dt = pd.to_datetime(test_start)
    
    # Create masks
    train_mask = metadata['date'] <= train_end_dt
    val_mask = (metadata['date'] > train_end_dt) & (metadata['date'] <= val_end_dt)
    test_mask = metadata['date'] >= test_start_dt
    
    # Split
    X_train = X[train_mask].copy()
    y_train = y[train_mask].copy()
    X_val = X[val_mask].copy()
    y_val = y[val_mask].copy()
    X_test = X[test_mask].copy()
    y_test = y[test_mask].copy()
    
    print(f"\n  Train set: {len(X_train):,} samples")
    print(f"  Validation set: {len(X_val):,} samples")
    print(f"  Test set: {len(X_test):,} samples")
    
    # Handle missing values using training set statistics
    print(f"\n  Handling missing values...")
    
    # Compute imputation values from training set
    imputation_values = X_train.median()
    
    # Fill missing values
    X_train = X_train.fillna(imputation_values)
    X_val = X_val.fillna(imputation_values)
    X_test = X_test.fillna(imputation_values)
    
    # Remove rows where target is missing
    train_valid = y_train.notna()
    val_valid = y_val.notna()
    test_valid = y_test.notna()
    
    X_train = X_train[train_valid]
    y_train = y_train[train_valid]
    X_val = X_val[val_valid]
    y_val = y_val[val_valid]
    X_test = X_test[test_valid]
    y_test = y_test[test_valid]
    
    print(f"  After removing missing targets:")
    print(f"    Train: {len(X_train):,} samples")
    print(f"    Validation: {len(X_val):,} samples")
    print(f"    Test: {len(X_test):,} samples")
    
    return X_train, X_val, X_test, y_train, y_val, y_test, imputation_values


def compute_metrics(y_true, y_pred, model_name=""):
    """
    Compute evaluation metrics for regression.
    
    Returns:
    - R² (coefficient of determination)
    - RMSE (root mean squared error)
    - IC (Information Coefficient - Spearman rank correlation)
    - Hit rate (% of correct direction predictions)
    """
    # Remove any NaN predictions
    valid_mask = ~(np.isnan(y_pred) | np.isnan(y_true))
    y_true_clean = y_true[valid_mask]
    y_pred_clean = y_pred[valid_mask]
    
    if len(y_true_clean) == 0:
        return {
            'r2': np.nan,
            'rmse': np.nan,
            'ic': np.nan,
            'hit_rate': np.nan,
            'n_samples': 0
        }
    
    # R²
    r2 = r2_score(y_true_clean, y_pred_clean)
    
    # RMSE
    rmse = np.sqrt(mean_squared_error(y_true_clean, y_pred_clean))
    
    # Information Coefficient (IC) - Spearman rank correlation
    try:
        ic, ic_pvalue = spearmanr(y_true_clean, y_pred_clean)
        if np.isnan(ic):
            ic = 0.0
    except:
        ic = 0.0
    
    # Hit rate - % of correct direction predictions
    direction_correct = (np.sign(y_true_clean) == np.sign(y_pred_clean)).mean()
    hit_rate = direction_correct * 100
    
    return {
        'r2': r2,
        'rmse': rmse,
        'ic': ic,
        'hit_rate': hit_rate,
        'n_samples': len(y_true_clean)
    }


def train_linear_regression(X_train, y_train, X_val, y_val, X_test, y_test):
    """Train and evaluate simple linear regression."""
    print("\n" + "="*60)
    print("Training: Linear Regression")
    print("="*60)
    
    # Scale features (important for regularization later, but good practice)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)
    
    # Train model
    model = LinearRegression()
    model.fit(X_train_scaled, y_train)
    
    # Predictions
    y_train_pred = model.predict(X_train_scaled)
    y_val_pred = model.predict(X_val_scaled)
    y_test_pred = model.predict(X_test_scaled)
    
    # Evaluate
    train_metrics = compute_metrics(y_train, y_train_pred, "Linear Regression (Train)")
    val_metrics = compute_metrics(y_val, y_val_pred, "Linear Regression (Val)")
    test_metrics = compute_metrics(y_test, y_test_pred, "Linear Regression (Test)")
    
    print(f"\nTrain Metrics:")
    print(f"  R²: {train_metrics['r2']:.4f}")
    print(f"  RMSE: {train_metrics['rmse']:.4f}")
    print(f"  IC: {train_metrics['ic']:.4f}")
    print(f"  Hit Rate: {train_metrics['hit_rate']:.2f}%")
    
    print(f"\nValidation Metrics:")
    print(f"  R²: {val_metrics['r2']:.4f}")
    print(f"  RMSE: {val_metrics['rmse']:.4f}")
    print(f"  IC: {val_metrics['ic']:.4f}")
    print(f"  Hit Rate: {val_metrics['hit_rate']:.2f}%")
    
    print(f"\nTest Metrics:")
    print(f"  R²: {test_metrics['r2']:.4f}")
    print(f"  RMSE: {test_metrics['rmse']:.4f}")
    print(f"  IC: {test_metrics['ic']:.4f}")
    print(f"  Hit Rate: {test_metrics['hit_rate']:.2f}%")
    
    # Feature importance (coefficients)
    print(f"\nFeature Coefficients:")
    feature_names = X_train.columns
    coef_df = pd.DataFrame({
        'feature': feature_names,
        'coefficient': model.coef_,
        'abs_coefficient': np.abs(model.coef_)
    }).sort_values('abs_coefficient', ascending=False)
    print(coef_df.to_string(index=False))
    
    return {
        'model': model,
        'scaler': scaler,
        'train_metrics': train_metrics,
        'val_metrics': val_metrics,
        'test_metrics': test_metrics,
        'feature_importance': coef_df
    }


def train_ridge_regression(X_train, y_train, X_val, y_val, X_test, y_test, alphas=[0.1, 1.0, 10.0, 100.0]):
    """Train and evaluate Ridge regression with cross-validation."""
    print("\n" + "="*60)
    print("Training: Ridge Regression (L2 Regularization)")
    print("="*60)
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)
    
    # Find best alpha using validation set
    best_alpha = None
    best_val_ic = -np.inf
    best_model = None
    
    print(f"\nTuning alpha parameter...")
    for alpha in alphas:
        model = Ridge(alpha=alpha, random_state=RANDOM_SEED)
        model.fit(X_train_scaled, y_train)
        y_val_pred = model.predict(X_val_scaled)
        val_metrics = compute_metrics(y_val, y_val_pred)
        
        print(f"  Alpha={alpha:6.2f}: Val IC={val_metrics['ic']:.4f}, Val R²={val_metrics['r2']:.4f}")
        
        if val_metrics['ic'] > best_val_ic:
            best_val_ic = val_metrics['ic']
            best_alpha = alpha
            best_model = model
    
    print(f"\nBest alpha: {best_alpha} (Val IC: {best_val_ic:.4f})")
    
    # Final predictions with best model
    y_train_pred = best_model.predict(X_train_scaled)
    y_val_pred = best_model.predict(X_val_scaled)
    y_test_pred = best_model.predict(X_test_scaled)
    
    # Evaluate
    train_metrics = compute_metrics(y_train, y_train_pred)
    val_metrics = compute_metrics(y_val, y_val_pred)
    test_metrics = compute_metrics(y_test, y_test_pred)
    
    print(f"\nTrain Metrics:")
    print(f"  R²: {train_metrics['r2']:.4f}, IC: {train_metrics['ic']:.4f}, Hit Rate: {train_metrics['hit_rate']:.2f}%")
    print(f"\nValidation Metrics:")
    print(f"  R²: {val_metrics['r2']:.4f}, IC: {val_metrics['ic']:.4f}, Hit Rate: {val_metrics['hit_rate']:.2f}%")
    print(f"\nTest Metrics:")
    print(f"  R²: {test_metrics['r2']:.4f}, IC: {test_metrics['ic']:.4f}, Hit Rate: {test_metrics['hit_rate']:.2f}%")
    
    # Feature importance
    print(f"\nFeature Coefficients (alpha={best_alpha}):")
    feature_names = X_train.columns
    coef_df = pd.DataFrame({
        'feature': feature_names,
        'coefficient': best_model.coef_,
        'abs_coefficient': np.abs(best_model.coef_)
    }).sort_values('abs_coefficient', ascending=False)
    print(coef_df.to_string(index=False))
    
    return {
        'model': best_model,
        'scaler': scaler,
        'best_alpha': best_alpha,
        'train_metrics': train_metrics,
        'val_metrics': val_metrics,
        'test_metrics': test_metrics,
        'feature_importance': coef_df
    }


def train_lasso_regression(X_train, y_train, X_val, y_val, X_test, y_test, alphas=[0.001, 0.01, 0.1, 1.0]):
    """Train and evaluate Lasso regression with cross-validation."""
    print("\n" + "="*60)
    print("Training: Lasso Regression (L1 Regularization)")
    print("="*60)
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)
    
    # Find best alpha using validation set
    best_alpha = None
    best_val_ic = -np.inf
    best_model = None
    
    print(f"\nTuning alpha parameter...")
    for alpha in alphas:
        model = Lasso(alpha=alpha, random_state=RANDOM_SEED, max_iter=2000)
        model.fit(X_train_scaled, y_train)
        y_val_pred = model.predict(X_val_scaled)
        val_metrics = compute_metrics(y_val, y_val_pred)
        
        n_nonzero = np.sum(model.coef_ != 0)
        print(f"  Alpha={alpha:6.3f}: Val IC={val_metrics['ic']:.4f}, Val R²={val_metrics['r2']:.4f}, Features={n_nonzero}/{len(model.coef_)}")
        
        if val_metrics['ic'] > best_val_ic:
            best_val_ic = val_metrics['ic']
            best_alpha = alpha
            best_model = model
    
    print(f"\nBest alpha: {best_alpha} (Val IC: {best_val_ic:.4f})")
    
    # Final predictions with best model
    y_train_pred = best_model.predict(X_train_scaled)
    y_val_pred = best_model.predict(X_val_scaled)
    y_test_pred = best_model.predict(X_test_scaled)
    
    # Evaluate
    train_metrics = compute_metrics(y_train, y_train_pred)
    val_metrics = compute_metrics(y_val, y_val_pred)
    test_metrics = compute_metrics(y_test, y_test_pred)
    
    print(f"\nTrain Metrics:")
    print(f"  R²: {train_metrics['r2']:.4f}, IC: {train_metrics['ic']:.4f}, Hit Rate: {train_metrics['hit_rate']:.2f}%")
    print(f"\nValidation Metrics:")
    print(f"  R²: {val_metrics['r2']:.4f}, IC: {val_metrics['ic']:.4f}, Hit Rate: {val_metrics['hit_rate']:.2f}%")
    print(f"\nTest Metrics:")
    print(f"  R²: {test_metrics['r2']:.4f}, IC: {test_metrics['ic']:.4f}, Hit Rate: {test_metrics['hit_rate']:.2f}%")
    
    # Feature importance (Lasso can zero out features)
    print(f"\nFeature Coefficients (alpha={best_alpha}):")
    feature_names = X_train.columns
    coef_df = pd.DataFrame({
        'feature': feature_names,
        'coefficient': best_model.coef_,
        'abs_coefficient': np.abs(best_model.coef_)
    }).sort_values('abs_coefficient', ascending=False)
    print(coef_df.to_string(index=False))
    
    n_selected = np.sum(best_model.coef_ != 0)
    print(f"\n  Selected {n_selected}/{len(best_model.coef_)} features (Lasso sparsity)")
    
    return {
        'model': best_model,
        'scaler': scaler,
        'best_alpha': best_alpha,
        'train_metrics': train_metrics,
        'val_metrics': val_metrics,
        'test_metrics': test_metrics,
        'feature_importance': coef_df
    }


def save_results(results_dict, output_file):
    """Save model results to CSV."""
    # Compile results
    summary_rows = []
    for model_name, results in results_dict.items():
        for split in ['train', 'val', 'test']:
            metrics = results[f'{split}_metrics']
            summary_rows.append({
                'model': model_name,
                'split': split,
                'r2': metrics['r2'],
                'rmse': metrics['rmse'],
                'ic': metrics['ic'],
                'hit_rate': metrics['hit_rate'],
                'n_samples': metrics['n_samples']
            })
    
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(output_file, index=False)
    print(f"\n✓ Results saved to {output_file}")


def main():
    """Main execution function."""
    print("=" * 60)
    print("Model Training: Linear Models")
    print("CS1420 Capstone: Predicting Equity Returns")
    print("=" * 60)
    
    # Load data
    df = load_features()
    
    # Prepare features
    X, y, metadata, feature_names = prepare_features(df)
    
    # Split data
    X_train, X_val, X_test, y_train, y_val, y_test, imputation_values = split_data_time_series(
        X, y, metadata, TRAIN_END, VAL_END, TEST_START
    )
    
    # Train models
    results = {}
    
    # 1. Linear Regression
    results['linear'] = train_linear_regression(X_train, y_train, X_val, y_val, X_test, y_test)
    
    # 2. Ridge Regression
    results['ridge'] = train_ridge_regression(X_train, y_train, X_val, y_val, X_test, y_test)
    
    # 3. Lasso Regression
    results['lasso'] = train_lasso_regression(X_train, y_train, X_val, y_val, X_test, y_test)
    
    # Save results
    results_file = RESULTS_DIR / 'model_results.csv'
    save_results(results, results_file)
    
    # Print summary
    print("\n" + "=" * 60)
    print("SUMMARY: Test Set Performance")
    print("=" * 60)
    print(f"{'Model':<15} {'R²':>8} {'IC':>8} {'Hit Rate':>10}")
    print("-" * 60)
    for model_name, result in results.items():
        test_metrics = result['test_metrics']
        print(f"{model_name:<15} {test_metrics['r2']:>8.4f} {test_metrics['ic']:>8.4f} {test_metrics['hit_rate']:>9.2f}%")
    
    print("\n" + "=" * 60)
    print("✓ Model training complete!")
    print(f"✓ Results saved to: {results_file}")
    print("=" * 60)


if __name__ == "__main__":
    main()

