"""
Data preparation script for Japan weather forecasting
Loads and combines daily weather data files
"""
import pandas as pd
import numpy as np
import glob
import os
from datetime import datetime, timedelta

def load_daily_data(data_dir='raw/daily'):
    """Load all daily CSV files and combine them"""
    files = glob.glob(os.path.join(data_dir, 'daily_*.csv'))
    dfs = []
    
    for file in sorted(files):
        try:
            df = pd.read_csv(file)
            dfs.append(df)
        except Exception as e:
            print(f"Error loading {file}: {e}")
    
    if not dfs:
        raise ValueError("No daily data files found")
    
    combined_df = pd.concat(dfs, ignore_index=True)
    
    # Convert date to datetime
    combined_df['date'] = pd.to_datetime(combined_df['date'])
    
    # Sort by date and city
    combined_df = combined_df.sort_values(['date', 'city'])
    
    # Calculate sunshine hours (simplified: inverse of cloud cover)
    # Sunshine percentage = 100 - clouds_mean
    combined_df['sunshine_pct'] = 100 - combined_df['clouds_mean']
    combined_df['sunshine_pct'] = combined_df['sunshine_pct'].clip(0, 100)
    
    # For wind direction, we'll use wind_speed_mean as proxy since direction data is not available
    # We could also try to estimate direction from pressure gradients, but for now using wind speed
    combined_df['wind_speed'] = combined_df['wind_speed_mean']
    
    return combined_df

def create_features(df):
    """Create time-based features for ML model"""
    df = df.copy()
    
    # Extract time features
    df['year'] = df['date'].dt.year
    df['month'] = df['date'].dt.month
    df['day'] = df['date'].dt.day
    df['day_of_year'] = df['date'].dt.dayofyear
    df['day_of_week'] = df['date'].dt.dayofweek
    
    # Cyclical encoding for temporal features
    df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
    df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)
    df['day_sin'] = np.sin(2 * np.pi * df['day_of_year'] / 365)
    df['day_cos'] = np.cos(2 * np.pi * df['day_of_year'] / 365)
    
    # Lag features (previous day's weather)
    df = df.sort_values(['city', 'date'])
    for col in ['temp_mean', 'precip_sum', 'humidity_mean', 'pressure_mean', 'wind_speed_mean']:
        df[f'{col}_lag1'] = df.groupby('city')[col].shift(1)
        df[f'{col}_lag2'] = df.groupby('city')[col].shift(2)
        df[f'{col}_lag3'] = df.groupby('city')[col].shift(3)
    
    # Rolling averages
    for col in ['temp_mean', 'precip_sum', 'humidity_mean']:
        df[f'{col}_rolling7'] = df.groupby('city')[col].rolling(window=7, min_periods=1).mean().reset_index(0, drop=True)
        df[f'{col}_rolling30'] = df.groupby('city')[col].rolling(window=30, min_periods=1).mean().reset_index(0, drop=True)
    
    return df

def prepare_training_data(df, city=None):
    """Prepare data for training"""
    df = df.copy()
    
    if city:
        df = df[df['city'] == city].copy()
    
    # Create features
    df = create_features(df)
    
    # Drop rows with NaN from lag features
    df = df.dropna()
    
    return df

if __name__ == '__main__':
    # Test data loading
    print("Loading weather data...")
    df = load_daily_data()
    print(f"Loaded {len(df)} records")
    print(f"Date range: {df['date'].min()} to {df['date'].max()}")
    print(f"Cities: {df['city'].unique()}")
    print("\nSample data:")
    print(df.head())

