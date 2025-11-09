# Japan Weather Forecasting System

A machine learning-powered weather forecasting application for Japan with interactive visualizations.

## Features

- **ML-based Weather Forecasting**: Uses Gradient Boosting models to predict:
  - Temperature (°C)
  - Precipitation/Rain (mm)
  - Sunshine Percentage (%)
  - Wind Speed (m/s)
  - Wind Direction (estimated from pressure patterns)

- **Multi-City Forecasting**: Select and compare forecasts for multiple cities simultaneously from `japan_major_cities.csv`

- **Interactive Web App**: Streamlit-based dashboard with:
  - Interactive charts for all weather variables
  - Multi-city selection and comparison
  - Configurable forecast horizon (1-14 days)
  - Historical data comparison
  - Polar wind direction charts

- **AI Chatbot Assistant**: Integrated AI assistant that can answer questions about:
  - Weather forecasts for selected cities
  - How the ML models work
  - Model accuracy and performance
  - Available cities and data
  - How to use the app

## Project Structure

```
.
├── raw/                          # Raw weather data files
│   ├── daily/                    # Daily aggregated data
│   ├── openweather/              # OpenWeather API raw data
│   ├── history.csv               # Historical weather data
│   └── japan_major_cities.csv     # City information
├── models/                       # Trained ML models (created after training)
├── data_preparation.py           # Data loading and preprocessing
├── train_model.py                # ML model training script
├── app.py                        # Streamlit web application
├── requirements.txt              # Python dependencies
└── README.md                     # This file
```

## Installation

1. Install Python dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Step 1: Train the Models

First, train the machine learning models using your weather data:

```bash
python train_model.py
```

This will:
- Load all daily weather data files
- Create features (lag features, rolling averages, time features)
- Train separate models for temperature, precipitation, sunshine, and wind speed
- Save models to the `models/` directory

### Step 2: Launch the Web App

Start the Streamlit application:

```bash
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`

### Step 3: Use the App

1. **Select Cities**: Choose one or more cities from the multi-select dropdown (cities from `japan_major_cities.csv`)
2. **Adjust Forecast Horizon**: Use the slider to set how many days ahead to forecast (1-14 days)
3. **View Historical Data**: Adjust the historical days slider to see past data
4. **Explore Charts**: View interactive charts for:
   - Temperature forecast (comparison across cities)
   - Precipitation (rain) forecast
   - Sunshine percentage forecast
   - Wind speed and direction forecast (polar chart)
5. **Ask Questions**: Use the AI chatbot in the sidebar to ask questions about forecasts, models, or the app

## Model Details

The forecasting system uses:
- **Gradient Boosting Regressors** for each weather variable
- **Features**:
  - Lag features (previous 1-3 days)
  - Rolling averages (7-day and 30-day)
  - Time-based features (month, day of year with cyclical encoding)
  - Geographic features (latitude, longitude)
  
- **Forecasting Approach**: Iterative multi-step forecasting where predictions for future days use previous predictions as input

## Data Requirements

The system expects daily weather data files in the `raw/daily/` directory with the following format:

- `daily_YYYY-MM-DD.csv` files containing:
  - `date`: Date of observation
  - `city`: City name
  - `temp_mean`, `temp_min`, `temp_max`: Temperature values
  - `precip_sum`: Total precipitation
  - `clouds_mean`: Average cloud cover
  - `wind_speed_mean`: Average wind speed
  - `humidity_mean`: Average humidity
  - `pressure_mean`: Average pressure
  - `lat`, `lon`: Geographic coordinates

## Notes

- **Wind Direction**: The dataset does not include direct wind direction measurements. The app estimates wind direction using pressure patterns and geographic location based on geostrophic wind principles adapted for Japan's climate.
- **Sunshine**: Calculated as the inverse of cloud cover (100% - clouds_mean)
- **Model Performance**: The models are trained on available historical data. More data will generally improve forecast accuracy.
- **Multi-City Selection**: Cities are loaded from `japan_major_cities.csv` and filtered to only show cities with available weather data.
- **AI Chatbot**: The chatbot uses rule-based responses tailored to weather forecasting questions. It has access to the current forecast data and can provide insights about predictions.

## Troubleshooting

- **Models not found**: Make sure you've run `python train_model.py` first
- **Data loading errors**: Verify that data files exist in `raw/daily/`
- **Import errors**: Install all dependencies with `pip install -r requirements.txt`

## Future Enhancements

- Add wind direction forecasting if data becomes available
- Implement more sophisticated time series models (LSTM, Transformer)
- Add ensemble forecasting methods
- Include confidence intervals for predictions
- Multi-city comparison views

