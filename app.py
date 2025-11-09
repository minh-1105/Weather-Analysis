"""
Streamlit web app for Japan weather forecasting
Displays predictions with interactive charts and AI chatbot
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime, timedelta
import joblib
import os
from data_preparation import load_daily_data, prepare_training_data, create_features
from train_model import make_forecast

# Optional: Gemini client for AI chatbot
try:
    import google.generativeai as genai  # pip install google-generativeai
    HAS_GEMINI = True
except Exception:
    HAS_GEMINI = False


# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

@st.cache_data
def load_cities():
    """Load cities from japan_major_cities.csv"""
    try:
        cities_df = pd.read_csv('raw/japan_major_cities.csv')
        # Remove duplicates, keep first occurrence
        cities_df = cities_df.drop_duplicates(subset=['city'], keep='first')
        return cities_df
    except Exception as e:
        st.error(f"Error loading cities: {e}")
        return None

@st.cache_data
def load_data():
    """Load weather data"""
    try:
        df = load_daily_data()
        return df
    except Exception as e:
        st.error(f"Error loading data: {e}")
        return None

@st.cache_resource
def load_models():
    """Load trained models"""
    try:
        models = joblib.load('models/weather_models.pkl')
        scaler = joblib.load('models/scaler.pkl')
        feature_names = joblib.load('models/feature_names.pkl')
        return models, scaler, feature_names
    except Exception as e:
        st.error(f"Error loading models: {e}")
        return None, None, None

def estimate_wind_direction(pressure, lat, lon, wind_speed):
    """
    Estimate wind direction based on pressure and location
    Uses simplified geostrophic wind approximation
    """
    # Convert wind direction based on pressure patterns
    # In Northern Hemisphere, wind flows clockwise around high pressure
    # This is a simplified estimation
    directions = ['N', 'NNE', 'NE', 'ENE', 'E', 'ESE', 'SE', 'SSE', 
                  'S', 'SSW', 'SW', 'WSW', 'W', 'WNW', 'NW', 'NNW']
    
    # Simple heuristic: use pressure and location to estimate
    # Lower pressure to the east typically means wind from west
    # This is a very simplified model
    base_direction = 270  # West by default (typical in Japan)
    
    # Adjust based on pressure (lower pressure = more westerly)
    if pressure < 1015:
        base_direction += 30  # More westerly
    elif pressure > 1025:
        base_direction -= 30  # More easterly
    
    # Adjust based on latitude (more variation in northern areas)
    if lat > 40:
        base_direction += 15
    elif lat < 35:
        base_direction -= 15
    
    # Normalize to 0-360
    base_direction = base_direction % 360
    
    # Convert to cardinal direction
    idx = int((base_direction / 22.5) % 16)
    return directions[idx], base_direction

def create_temperature_chart_multi(forecast_data_dict):
    """Create multi-city temperature chart"""
    fig = go.Figure()
    
    colors = px.colors.qualitative.Set3
    for idx, (city, forecast_df) in enumerate(forecast_data_dict.items()):
        if forecast_df is not None and len(forecast_df) > 0:
            fig.add_trace(go.Scatter(
                x=forecast_df['date'],
                y=forecast_df['temperature'],
                mode='lines+markers',
                name=city,
                line=dict(width=2),
                marker=dict(size=6)
            ))
    
    fig.update_layout(
        title='Temperature Forecast Comparison (°C)',
        xaxis_title='Date',
        yaxis_title='Temperature (°C)',
        hovermode='x unified',
        height=400,
        template='plotly_white'
    )
    
    return fig

def create_precipitation_chart_multi(forecast_data_dict):
    """Create multi-city precipitation chart"""
    fig = go.Figure()
    
    for idx, (city, forecast_df) in enumerate(forecast_data_dict.items()):
        if forecast_df is not None and len(forecast_df) > 0:
            fig.add_trace(go.Bar(
                x=forecast_df['date'],
                y=forecast_df['precipitation'],
                name=city,
                offsetgroup=idx
            ))
    
    fig.update_layout(
        title='Precipitation Forecast Comparison (mm)',
        xaxis_title='Date',
        yaxis_title='Precipitation (mm)',
        hovermode='x unified',
        height=400,
        template='plotly_white',
        barmode='group'
    )
    
    return fig

def create_sunshine_chart_multi(forecast_data_dict):
    """Create multi-city sunshine chart"""
    fig = go.Figure()
    
    for idx, (city, forecast_df) in enumerate(forecast_data_dict.items()):
        if forecast_df is not None and len(forecast_df) > 0:
            fig.add_trace(go.Scatter(
                x=forecast_df['date'],
                y=forecast_df['sunshine'],
                mode='lines+markers',
                name=city,
                line=dict(width=2),
                marker=dict(size=6),
                fill='tozeroy' if idx == 0 else None
            ))
    
    fig.update_layout(
        title='Sunshine Forecast Comparison (%)',
        xaxis_title='Date',
        yaxis_title='Sunshine Percentage (%)',
        hovermode='x unified',
        height=400,
        template='plotly_white',
        yaxis=dict(range=[0, 100])
    )
    
    return fig

def create_wind_direction_chart(forecast_data_dict):
    """Create wind direction chart using polar coordinates"""
    fig = go.Figure()
    
    max_speed = 10
    for city, forecast_df in forecast_data_dict.items():
        if forecast_df is not None and len(forecast_df) > 0:
            # Get latest pressure for estimation
            latest_pressure = forecast_df.get('pressure', 1020).iloc[-1] if 'pressure' in forecast_df.columns else 1020
            lat = forecast_df.get('lat', 35).iloc[0] if 'lat' in forecast_df.columns else 35
            lon = forecast_df.get('lon', 139).iloc[0] if 'lon' in forecast_df.columns else 139
            
            directions = []
            speeds = []
            for _, row in forecast_df.iterrows():
                dir_cardinal, dir_degrees = estimate_wind_direction(
                    latest_pressure, lat, lon, row['wind_speed']
                )
                directions.append(dir_degrees)
                speeds.append(row['wind_speed'])
                max_speed = max(max_speed, row['wind_speed'])
            
            fig.add_trace(go.Scatterpolar(
                r=speeds,
                theta=directions,
                mode='lines+markers',
                name=city,
                line=dict(width=2)
            ))
    
    fig.update_layout(
        polar=dict(
            radialaxis=dict(title="Wind Speed (m/s)", range=[0, max(max_speed * 1.2, 10)]),
            angularaxis=dict(
                thetaunit="degrees",
                direction="clockwise",
                tickmode="array",
                tickvals=[0, 45, 90, 135, 180, 225, 270, 315],
                ticktext=['N', 'NE', 'E', 'SE', 'S', 'SW', 'W', 'NW']
            )
        ),
        title='Wind Direction Forecast (Polar)',
        height=500,
        template='plotly_white'
    )
    
    return fig



def generate_gemini_response(user_prompt, df, forecast_data_dict):
    """Generate a chatbot reply using Google Gemini with lightweight app context.

    Falls back to raising if Gemini is not available or misconfigured.
    """
    if not HAS_GEMINI:
        raise RuntimeError("Gemini client not available. Install google-generativeai.")

    # Resolve API key (prefer env/secrets; do not print the key)
    api_key = (
        os.environ.get("GEMINI_API_KEY")
        or (getattr(st, "secrets", None) or {}).get("GEMINI_API_KEY")
        or ""
    )
    if not api_key:
        # Fallback to provided key if no env/secret is set
        api_key = st.secrets["GEMINI_API_KEY"]

    genai.configure(api_key=api_key)

    # Choose a fast, capable model
    model = genai.GenerativeModel("gemini-2.5-flash")

    # Build concise context from selected forecasts
    context_lines = []
    if forecast_data_dict:
        for city, fdf in list(forecast_data_dict.items()):
            if fdf is None or len(fdf) == 0:
                continue
            try:
                avg_t = float(fdf['temperature'].mean())
                min_t = float(fdf['temperature'].min())
                max_t = float(fdf['temperature'].max())
                total_p = float(fdf['precipitation'].sum())
                avg_s = float(fdf['sunshine'].mean())
                avg_w = float(fdf['wind_speed'].mean())
                context_lines.append(
                    f"City={city} | Temp(avg/min/max °C)={avg_t:.1f}/{min_t:.1f}/{max_t:.1f} | Rain total(mm)={total_p:.1f} | Sunshine avg(%)={avg_s:.1f} | Wind avg(m/s)={avg_w:.1f}"
                )
            except Exception:
                continue

    history_text = "\n".join(
        f"{m['role']}: {m['content']}" for m in (st.session_state.messages or [])[-8:]
    )

    system_prompt = (
        "This weather assistant is part of a city weather forecasting app that uses real-time and historical weather data."
        "The app analyzes temperature, rainfall, sunshine, and wind to generate accurate short-term forecasts."
        "You are a helpful weather app assistant. Be concise (3-6 sentences)."
        "You can give advice for activities"
        "Maybe give some food advice which suitable for the city temperature"
        "Suggest places to visit — for example, the most beautiful spots during that kind of weather."
        "What to wear in that weather and what to bring along."
        "Answer based on the provided forecast context when possible. "
        "If question is just about the weather, just answer the main point."
        "If a figure is asked about, explain how to interpret it, not its pixels. "
        "If you don't know, say so briefly."
    )

    composed = (
        f"{system_prompt}\n\n"
        f"Context (per city):\n" + ("\n".join(context_lines) if context_lines else "(no forecast context)") + "\n\n"
        f"Conversation so far:\n{history_text}\n\n"
        f"User: {user_prompt}\nAssistant:"
    )

    resp = model.generate_content(composed)
    return (resp.text or "") if hasattr(resp, "text") else ""

def main():
    st.title("🌤️ Japan Weather Forecast")
    st.markdown("### Machine Learning-Powered Weather Predictions with AI Assistant")
    
    # Load data and models
    cities_df = load_cities()
    df = load_data()
    
    if df is None:
        st.error("Failed to load weather data. Please check data files.")
        return
    
    models, scaler, feature_names = load_models()
    if models is None:
        st.error("Failed to load models. Please train models first using train_model.py")
        st.info("Run: `python train_model.py` to train the models")
        return
    
    # Sidebar for controls
    st.sidebar.header("Forecast Settings")
    
    # Multi-city selection from japan_major_cities.csv
    if cities_df is not None:
        available_cities = sorted(cities_df['city'].unique())
        # Filter to cities that have weather data
        cities_with_data = sorted(df['city'].unique())
        available_cities = [c for c in available_cities if c in cities_with_data]
    else:
        available_cities = sorted(df['city'].unique())
    
    selected_cities = st.sidebar.multiselect(
        "Select Cities (from japan_major_cities.csv)",
        available_cities,
        default=[available_cities[0]] if available_cities else []
    )
    
    if not selected_cities:
        st.warning("Please select at least one city from the sidebar.")
        return
    
    # Days ahead
    days_ahead = st.sidebar.slider("Days to Forecast", 1, 14, 7)
    
    # Show historical days
    historical_days = st.sidebar.slider("Historical Days to Show", 7, 30, 14)
    
    # Generate forecasts for all selected cities first
    forecast_data_dict = {}
    all_forecasts = []
    
    with st.spinner("Generating forecasts..."):
        for city in selected_cities:
            city_data = df[df['city'] == city].sort_values('date')
            
            if len(city_data) == 0:
                st.warning(f"No data available for {city}")
                continue
            
            try:
                forecast_df = make_forecast(models, scaler, feature_names, df, city, days_ahead)
                
                # Add wind direction estimation (using data from forecast_df which already has lat/lon/pressure)
                if 'lat' in forecast_df.columns and 'lon' in forecast_df.columns and 'pressure' in forecast_df.columns:
                    lat = forecast_df['lat'].iloc[0]
                    lon = forecast_df['lon'].iloc[0]
                    pressure = forecast_df['pressure'].iloc[0]
                else:
                    city_info = city_data.iloc[-1]
                    pressure = city_info.get('pressure_mean', 1020)
                    lat = city_info['lat']
                    lon = city_info['lon']
                
                wind_directions = []
                wind_directions_deg = []
                for _, row in forecast_df.iterrows():
                    dir_cardinal, dir_degrees = estimate_wind_direction(
                        pressure, lat, lon, row['wind_speed']
                    )
                    wind_directions.append(dir_cardinal)
                    wind_directions_deg.append(dir_degrees)
                
                forecast_df['wind_direction'] = wind_directions
                forecast_df['wind_direction_deg'] = wind_directions_deg
                
                forecast_data_dict[city] = forecast_df
                all_forecasts.append(forecast_df)
                
            except Exception as e:
                st.error(f"Error generating forecast for {city}: {e}")
                forecast_data_dict[city] = None
    
    # AI Chatbot Section
    st.sidebar.header("🤖 AI Assistant")
    st.sidebar.markdown("Ask questions about the weather forecasts or the app!")
    
    # Display chat messages
    for message in st.session_state.messages:
        with st.sidebar.chat_message(message["role"]):
            st.markdown(message["content"])
    
    # Chat input
    if prompt := st.sidebar.chat_input("Ask a question..."):
        # Add user message
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.sidebar.chat_message("user"):
            st.markdown(prompt)
        
        # Generate response using Gemini only
        try:
            response = generate_gemini_response(prompt, df, forecast_data_dict)
            if not response:
                raise RuntimeError("Empty response from Gemini")
        except Exception as e:
            st.error(f"Gemini error: {e}. Configure GEMINI_API_KEY or install google-generativeai.")
            response = "Xin lỗi, hiện chưa thể trả lời vì lỗi cấu hình Gemini."
        
        # Add assistant response
        st.session_state.messages.append({"role": "assistant", "content": response})
        with st.sidebar.chat_message("assistant"):
            st.markdown(response)
    
    if not forecast_data_dict:
        st.error("No forecasts could be generated. Please check the data and models.")
        return
    
    # Display forecast summary
    st.header(f"Weather Forecast for {len(selected_cities)} Selected City(ies)")
    
    # Summary metrics for all cities
    if len(selected_cities) == 1:
        city = selected_cities[0]
        forecast_df = forecast_data_dict[city]
        if forecast_df is not None:
            col1, col2, col3, col4, col5 = st.columns(5)
            
            with col1:
                avg_temp = forecast_df['temperature'].mean()
                st.metric("Avg Temperature", f"{avg_temp:.1f}°C")
            
            with col2:
                total_precip = forecast_df['precipitation'].sum()
                st.metric("Total Precipitation", f"{total_precip:.1f}mm")
            
            with col3:
                avg_sunshine = forecast_df['sunshine'].mean()
                st.metric("Avg Sunshine", f"{avg_sunshine:.1f}%")
            
            with col4:
                avg_wind = forecast_df['wind_speed'].mean()
                st.metric("Avg Wind Speed", f"{avg_wind:.1f}m/s")
            
            with col5:
                dominant_wind = forecast_df['wind_direction'].mode()[0] if len(forecast_df['wind_direction'].mode()) > 0 else "N/A"
                st.metric("Dominant Wind", dominant_wind)
    else:
        # Multi-city summary
        st.subheader("Summary Statistics")
        summary_data = []
        for city, forecast_df in forecast_data_dict.items():
            if forecast_df is not None:
                summary_data.append({
                    'City': city,
                    'Avg Temp (°C)': f"{forecast_df['temperature'].mean():.1f}",
                    'Total Precip (mm)': f"{forecast_df['precipitation'].sum():.1f}",
                    'Avg Sunshine (%)': f"{forecast_df['sunshine'].mean():.1f}",
                    'Avg Wind (m/s)': f"{forecast_df['wind_speed'].mean():.1f}",
                    'Dominant Wind': forecast_df['wind_direction'].mode()[0] if len(forecast_df['wind_direction'].mode()) > 0 else "N/A"
                })
        
        if summary_data:
            summary_df = pd.DataFrame(summary_data)
            st.dataframe(summary_df, use_container_width=True)
    
    # Charts
    st.header("Forecast Charts")
    
    # Temperature chart
    st.subheader("Temperature Forecast")
    temp_fig = create_temperature_chart_multi(forecast_data_dict)
    st.plotly_chart(temp_fig, use_container_width=True)
    
    # Precipitation chart
    st.subheader("Precipitation (Rain) Forecast")
    precip_fig = create_precipitation_chart_multi(forecast_data_dict)
    st.plotly_chart(precip_fig, use_container_width=True)
    
    # Sunshine chart
    st.subheader("Sunshine Forecast")
    sunshine_fig = create_sunshine_chart_multi(forecast_data_dict)
    st.plotly_chart(sunshine_fig, use_container_width=True)
    
    # Wind direction chart
    st.subheader("Wind Direction Forecast")
    st.info("Wind direction is estimated based on pressure patterns and geographic location, as direct wind direction data is not available in the dataset.")
    wind_fig = create_wind_direction_chart(forecast_data_dict)
    st.plotly_chart(wind_fig, use_container_width=True)
    
    # Detailed forecast tables
    st.header("Detailed Forecast Tables")
    
    for city, forecast_df in forecast_data_dict.items():
        if forecast_df is not None and len(forecast_df) > 0:
            st.subheader(f"{city}")
            forecast_display = forecast_df[['date', 'temperature', 'precipitation', 'sunshine', 'wind_speed', 'wind_direction']].copy()
            forecast_display['date'] = forecast_display['date'].dt.strftime('%Y-%m-%d')
            forecast_display.columns = ['Date', 'Temperature (°C)', 'Precipitation (mm)', 'Sunshine (%)', 'Wind Speed (m/s)', 'Wind Direction']
            st.dataframe(forecast_display, use_container_width=True)

if __name__ == '__main__':
    main()
