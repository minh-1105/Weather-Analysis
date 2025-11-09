"""
Train ML models for weather forecasting
Forecasts: temperature, precipitation (rain), sunshine, wind speed
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
import os
from data_preparation import load_daily_data, prepare_training_data

def train_weather_models(df, city=None, save_dir='models'):
    """Train separate models for each weather variable"""
    
    # Prepare data
    print("Preparing training data...")
    df_processed = prepare_training_data(df, city=city)
    
    if len(df_processed) < 10:
        raise ValueError(f"Not enough data for training. Need at least 10 samples, got {len(df_processed)}")
    
    # Features to use
    feature_cols = [
        'temp_mean_lag1', 'temp_mean_lag2', 'temp_mean_lag3',
        'precip_sum_lag1', 'precip_sum_lag2', 'precip_sum_lag3',
        'humidity_mean_lag1', 'pressure_mean_lag1',
        'wind_speed_mean_lag1',
        'temp_mean_rolling7', 'temp_mean_rolling30',
        'precip_sum_rolling7', 'precip_sum_rolling30',
        'humidity_mean_rolling7', 'humidity_mean_rolling30',
        'month_sin', 'month_cos', 'day_sin', 'day_cos',
        'lat', 'lon'
    ]
    
    # Filter to available features
    available_features = [col for col in feature_cols if col in df_processed.columns]
    
    X = df_processed[available_features]
    y_temp = df_processed['temp_mean']
    y_precip = df_processed['precip_sum']
    y_sunshine = df_processed['sunshine_pct']
    y_wind = df_processed['wind_speed_mean']
    
    # Split data (use last 20% for validation)
    split_idx = int(len(X) * 0.8)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_temp_train, y_temp_test = y_temp.iloc[:split_idx], y_temp.iloc[split_idx:]
    y_precip_train, y_precip_test = y_precip.iloc[:split_idx], y_precip.iloc[split_idx:]
    y_sunshine_train, y_sunshine_test = y_sunshine.iloc[:split_idx], y_sunshine.iloc[split_idx:]
    y_wind_train, y_wind_test = y_wind.iloc[:split_idx], y_wind.iloc[split_idx:]
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Create models directory
    os.makedirs(save_dir, exist_ok=True)
    
    models = {}
    results = {}
    
    # Train temperature model
    print("\nTraining temperature model...")
    model_temp = GradientBoostingRegressor(n_estimators=100, max_depth=5, random_state=42)
    model_temp.fit(X_train_scaled, y_temp_train)
    temp_pred = model_temp.predict(X_test_scaled)
    models['temperature'] = model_temp
    results['temperature'] = {
        'mae': mean_absolute_error(y_temp_test, temp_pred),
        'rmse': np.sqrt(mean_squared_error(y_temp_test, temp_pred)),
        'r2': r2_score(y_temp_test, temp_pred)
    }
    print(f"Temperature - MAE: {results['temperature']['mae']:.2f}°C, R²: {results['temperature']['r2']:.3f}")
    
    # Train precipitation model
    print("\nTraining precipitation model...")
    model_precip = GradientBoostingRegressor(n_estimators=100, max_depth=5, random_state=42)
    model_precip.fit(X_train_scaled, y_precip_train)
    precip_pred = model_precip.predict(X_test_scaled)
    models['precipitation'] = model_precip
    results['precipitation'] = {
        'mae': mean_absolute_error(y_precip_test, precip_pred),
        'rmse': np.sqrt(mean_squared_error(y_precip_test, precip_pred)),
        'r2': r2_score(y_precip_test, precip_pred)
    }
    print(f"Precipitation - MAE: {results['precipitation']['mae']:.2f}mm, R²: {results['precipitation']['r2']:.3f}")
    
    # Train sunshine model
    print("\nTraining sunshine model...")
    model_sunshine = GradientBoostingRegressor(n_estimators=100, max_depth=5, random_state=42)
    model_sunshine.fit(X_train_scaled, y_sunshine_train)
    sunshine_pred = model_sunshine.predict(X_test_scaled)
    models['sunshine'] = model_sunshine
    results['sunshine'] = {
        'mae': mean_absolute_error(y_sunshine_test, sunshine_pred),
        'rmse': np.sqrt(mean_squared_error(y_sunshine_test, sunshine_pred)),
        'r2': r2_score(y_sunshine_test, sunshine_pred)
    }
    print(f"Sunshine - MAE: {results['sunshine']['mae']:.2f}%, R²: {results['sunshine']['r2']:.3f}")
    
    # Train wind speed model
    print("\nTraining wind speed model...")
    model_wind = GradientBoostingRegressor(n_estimators=100, max_depth=5, random_state=42)
    model_wind.fit(X_train_scaled, y_wind_train)
    wind_pred = model_wind.predict(X_test_scaled)
    models['wind'] = model_wind
    results['wind'] = {
        'mae': mean_absolute_error(y_wind_test, wind_pred),
        'rmse': np.sqrt(mean_squared_error(y_wind_test, wind_pred)),
        'r2': r2_score(y_wind_test, wind_pred)
    }
    print(f"Wind Speed - MAE: {results['wind']['mae']:.2f}m/s, R²: {results['wind']['r2']:.3f}")
    
    # Save models and scaler
    joblib.dump(models, os.path.join(save_dir, 'weather_models.pkl'))
    joblib.dump(scaler, os.path.join(save_dir, 'scaler.pkl'))
    joblib.dump(available_features, os.path.join(save_dir, 'feature_names.pkl'))
    
    print(f"\nModels saved to {save_dir}/")
    return models, scaler, available_features, results

def make_forecast(models, scaler, feature_names, df, city, days_ahead=7):
    """Make weather forecasts for the next N days"""
    from data_preparation import create_features
    
    # Get latest data for the city
    city_data = df[df['city'] == city].copy()
    if len(city_data) == 0:
        raise ValueError(f"No data found for city: {city}")
    
    # Sort by date
    city_data = city_data.sort_values('date')
    
    # Create features for latest date
    city_data = create_features(city_data)
    
    # Get the most recent row with all features
    latest = city_data.dropna(subset=feature_names).iloc[-1:].copy()
    
    if len(latest) == 0:
        raise ValueError("Cannot create features for latest data point")
    
    forecasts = []
    current_date = city_data['date'].max()
    
    # Keep track of recent predictions for lag features
    recent_temps = list(city_data['temp_mean'].tail(3).values)
    recent_precip = list(city_data['precip_sum'].tail(3).values)
    recent_humidity = list(city_data['humidity_mean'].tail(3).values)
    recent_pressure = list(city_data['pressure_mean'].tail(3).values)
    recent_wind = list(city_data['wind_speed_mean'].tail(3).values)
    
    # Get rolling averages
    temp_rolling7 = city_data['temp_mean_rolling7'].iloc[-1] if 'temp_mean_rolling7' in city_data.columns else city_data['temp_mean'].mean()
    temp_rolling30 = city_data['temp_mean_rolling30'].iloc[-1] if 'temp_mean_rolling30' in city_data.columns else city_data['temp_mean'].mean()
    precip_rolling7 = city_data['precip_sum_rolling7'].iloc[-1] if 'precip_sum_rolling7' in city_data.columns else city_data['precip_sum'].mean()
    precip_rolling30 = city_data['precip_sum_rolling30'].iloc[-1] if 'precip_sum_rolling30' in city_data.columns else city_data['precip_sum'].mean()
    humidity_rolling7 = city_data['humidity_mean_rolling7'].iloc[-1] if 'humidity_mean_rolling7' in city_data.columns else city_data['humidity_mean'].mean()
    humidity_rolling30 = city_data['humidity_mean_rolling30'].iloc[-1] if 'humidity_mean_rolling30' in city_data.columns else city_data['humidity_mean'].mean()
    
    # Get lat/lon
    lat = latest['lat'].iloc[0]
    lon = latest['lon'].iloc[0]
    
    for i in range(1, days_ahead + 1):
        forecast_date = current_date + pd.Timedelta(days=i)
        
        # Calculate time features for forecast date
        month = forecast_date.month
        day_of_year = forecast_date.timetuple().tm_yday
        
        month_sin = np.sin(2 * np.pi * month / 12)
        month_cos = np.cos(2 * np.pi * month / 12)
        day_sin = np.sin(2 * np.pi * day_of_year / 365)
        day_cos = np.cos(2 * np.pi * day_of_year / 365)
        
        # Build feature vector
        feature_dict = {}
        
        # Lag features (use recent predictions)
        if 'temp_mean_lag1' in feature_names:
            feature_dict['temp_mean_lag1'] = recent_temps[-1] if recent_temps else latest['temp_mean_lag1'].iloc[0]
        if 'temp_mean_lag2' in feature_names:
            feature_dict['temp_mean_lag2'] = recent_temps[-2] if len(recent_temps) >= 2 else latest['temp_mean_lag2'].iloc[0] if 'temp_mean_lag2' in latest.columns else recent_temps[-1] if recent_temps else 0
        if 'temp_mean_lag3' in feature_names:
            feature_dict['temp_mean_lag3'] = recent_temps[-3] if len(recent_temps) >= 3 else latest['temp_mean_lag3'].iloc[0] if 'temp_mean_lag3' in latest.columns else recent_temps[-1] if recent_temps else 0
        
        if 'precip_sum_lag1' in feature_names:
            feature_dict['precip_sum_lag1'] = recent_precip[-1] if recent_precip else latest['precip_sum_lag1'].iloc[0]
        if 'precip_sum_lag2' in feature_names:
            feature_dict['precip_sum_lag2'] = recent_precip[-2] if len(recent_precip) >= 2 else latest['precip_sum_lag2'].iloc[0] if 'precip_sum_lag2' in latest.columns else recent_precip[-1] if recent_precip else 0
        if 'precip_sum_lag3' in feature_names:
            feature_dict['precip_sum_lag3'] = recent_precip[-3] if len(recent_precip) >= 3 else latest['precip_sum_lag3'].iloc[0] if 'precip_sum_lag3' in latest.columns else recent_precip[-1] if recent_precip else 0
        
        if 'humidity_mean_lag1' in feature_names:
            feature_dict['humidity_mean_lag1'] = recent_humidity[-1] if recent_humidity else latest['humidity_mean_lag1'].iloc[0]
        if 'pressure_mean_lag1' in feature_names:
            feature_dict['pressure_mean_lag1'] = recent_pressure[-1] if recent_pressure else latest['pressure_mean_lag1'].iloc[0]
        if 'wind_speed_mean_lag1' in feature_names:
            feature_dict['wind_speed_mean_lag1'] = recent_wind[-1] if recent_wind else latest['wind_speed_mean_lag1'].iloc[0]
        
        # Rolling averages
        if 'temp_mean_rolling7' in feature_names:
            feature_dict['temp_mean_rolling7'] = temp_rolling7
        if 'temp_mean_rolling30' in feature_names:
            feature_dict['temp_mean_rolling30'] = temp_rolling30
        if 'precip_sum_rolling7' in feature_names:
            feature_dict['precip_sum_rolling7'] = precip_rolling7
        if 'precip_sum_rolling30' in feature_names:
            feature_dict['precip_sum_rolling30'] = precip_rolling30
        if 'humidity_mean_rolling7' in feature_names:
            feature_dict['humidity_mean_rolling7'] = humidity_rolling7
        if 'humidity_mean_rolling30' in feature_names:
            feature_dict['humidity_mean_rolling30'] = humidity_rolling30
        
        # Time features
        if 'month_sin' in feature_names:
            feature_dict['month_sin'] = month_sin
        if 'month_cos' in feature_names:
            feature_dict['month_cos'] = month_cos
        if 'day_sin' in feature_names:
            feature_dict['day_sin'] = day_sin
        if 'day_cos' in feature_names:
            feature_dict['day_cos'] = day_cos
        
        # Location features
        if 'lat' in feature_names:
            feature_dict['lat'] = lat
        if 'lon' in feature_names:
            feature_dict['lon'] = lon
        
        # Build feature vector in correct order
        X_forecast = np.array([feature_dict.get(f, 0) for f in feature_names]).reshape(1, -1)
        
        # Scale features
        X_forecast_scaled = scaler.transform(X_forecast)
        
        # Make predictions
        temp_pred = models['temperature'].predict(X_forecast_scaled)[0]
        precip_pred = max(0, models['precipitation'].predict(X_forecast_scaled)[0])  # No negative precipitation
        sunshine_pred = max(0, min(100, models['sunshine'].predict(X_forecast_scaled)[0]))  # Clamp to 0-100
        wind_pred = max(0, models['wind'].predict(X_forecast_scaled)[0])  # No negative wind
        
        # Update recent values for next iteration
        recent_temps.append(temp_pred)
        recent_precip.append(precip_pred)
        # For humidity, use a simple persistence assumption (could be improved)
        if recent_humidity:
            recent_humidity.append(recent_humidity[-1])
        else:
            recent_humidity.append(latest['humidity_mean_lag1'].iloc[0] if 'humidity_mean_lag1' in latest.columns else humidity_rolling7)
        # For pressure, use persistence (pressure changes slowly)
        if recent_pressure:
            recent_pressure.append(recent_pressure[-1])
        else:
            recent_pressure.append(latest['pressure_mean_lag1'].iloc[0] if 'pressure_mean_lag1' in latest.columns else 1020)
        recent_wind.append(wind_pred)
        
        # Keep only last 3
        recent_temps = recent_temps[-3:]
        recent_precip = recent_precip[-3:]
        recent_humidity = recent_humidity[-3:]
        recent_pressure = recent_pressure[-3:]
        recent_wind = recent_wind[-3:]
        
        # Get city location and pressure for wind direction estimation
        lat = latest['lat'].iloc[0]
        lon = latest['lon'].iloc[0]
        pressure = latest.get('pressure_mean', 1020).iloc[0] if 'pressure_mean' in latest.columns else 1020
        
        forecasts.append({
            'date': forecast_date,
            'city': city,
            'temperature': temp_pred,
            'precipitation': precip_pred,
            'sunshine': sunshine_pred,
            'wind_speed': wind_pred,
            'lat': lat,
            'lon': lon,
            'pressure': pressure
        })
    
    return pd.DataFrame(forecasts)

if __name__ == '__main__':
    print("Loading weather data...")
    df = load_daily_data()
    
    print("\nTraining models for all cities...")
    models, scaler, feature_names, results = train_weather_models(df)
    
    print("\nModel training complete!")
    print("\nModel Performance Summary:")
    for var, metrics in results.items():
        print(f"{var.capitalize()}: MAE={metrics['mae']:.2f}, R²={metrics['r2']:.3f}")

