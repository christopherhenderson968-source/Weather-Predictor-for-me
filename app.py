import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="🌦️ Australian Weather Predictor",
    page_icon="🌦️",
    layout="centered",
)

st.title("🌦️ Australian Weather Predictor")
st.markdown("Predict whether it will **rain tomorrow** based on today's weather conditions.")
st.divider()

# ── Load model ────────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    if not os.path.exists("rf_model.pkl"):
        st.error("❌ Model file `rf_model.pkl` not found. Please upload it to your repo.")
        st.stop()
    return joblib.load("rf_model.pkl")

model = load_model()

# ── Australian locations from the dataset ────────────────────────────────────
LOCATIONS = [
    'Adelaide', 'Albany', 'Albury', 'AliceSprings', 'BadgerysCreek',
    'Ballarat', 'Bendigo', 'Brisbane', 'Cairns', 'Canberra', 'Cobar',
    'CoffsHarbour', 'Dartmoor', 'Darwin', 'GoldCoast', 'Hobart',
    'Katherine', 'Launceston', 'Melbourne', 'MelbourneAirport', 'Mildura',
    'Moree', 'MountGambier', 'MountGinini', 'Newcastle', 'Nhil', 'NorahHead',
    'NorfolkIsland', 'Nuriootpa', 'PearceRAAF', 'Penrith', 'Perth',
    'PerthAirport', 'Portland', 'Richmond', 'Sale', 'SalmonGums',
    'Sydney', 'SydneyAirport', 'Townsville', 'Tuggeranong', 'Uluru',
    'WaggaWagga', 'Walpole', 'Watsonia', 'Williamtown', 'Witchcliffe',
    'Wollongong', 'Woomera'
]

WIND_DIRS = ['N', 'NNE', 'NE', 'ENE', 'E', 'ESE', 'SE', 'SSE',
             'S', 'SSW', 'SW', 'WSW', 'W', 'WNW', 'NW', 'NNW']

# ── Input form ────────────────────────────────────────────────────────────────
st.subheader("📋 Enter Today's Weather Details")

col1, col2 = st.columns(2)

with col1:
    location     = st.selectbox("📍 Location", LOCATIONS)
    min_temp     = st.number_input("🌡️ Min Temp (°C)", value=15.0, step=0.1)
    max_temp     = st.number_input("🌡️ Max Temp (°C)", value=28.0, step=0.1)
    rainfall     = st.number_input("🌧️ Rainfall (mm)", value=0.0, min_value=0.0, step=0.1)
    wind_gust_dir   = st.selectbox("💨 Wind Gust Direction", WIND_DIRS)
    wind_gust_speed = st.number_input("💨 Wind Gust Speed (km/h)", value=35.0, step=0.5)
    wind_dir_9am    = st.selectbox("🧭 Wind Direction 9am", WIND_DIRS)
    wind_dir_3pm    = st.selectbox("🧭 Wind Direction 3pm", WIND_DIRS)
    rain_today      = st.radio("🌂 Did it Rain Today?", ["No", "Yes"], horizontal=True)

with col2:
    wind_speed_9am  = st.number_input("💨 Wind Speed 9am (km/h)", value=10.0, step=0.5)
    wind_speed_3pm  = st.number_input("💨 Wind Speed 3pm (km/h)", value=15.0, step=0.5)
    humidity_9am    = st.slider("💧 Humidity 9am (%)", 0, 100, 70)
    humidity_3pm    = st.slider("💧 Humidity 3pm (%)", 0, 100, 55)
    pressure_9am    = st.number_input("🔵 Pressure 9am (hPa)", value=1015.0, step=0.1)
    pressure_3pm    = st.number_input("🔵 Pressure 3pm (hPa)", value=1012.0, step=0.1)
    temp_9am        = st.number_input("🌡️ Temp at 9am (°C)", value=18.0, step=0.1)
    temp_3pm        = st.number_input("🌡️ Temp at 3pm (°C)", value=25.0, step=0.1)

st.divider()

# ── Predict ───────────────────────────────────────────────────────────────────
if st.button("🔮 Predict Tomorrow's Rain", use_container_width=True, type="primary"):

    input_data = {
        'Location':       location,
        'MinTemp':        min_temp,
        'MaxTemp':        max_temp,
        'Rainfall':       rainfall,
        'WindGustDir':    wind_gust_dir,
        'WindGustSpeed':  wind_gust_speed,
        'WindDir9am':     wind_dir_9am,
        'WindDir3pm':     wind_dir_3pm,
        'WindSpeed9am':   wind_speed_9am,
        'WindSpeed3pm':   wind_speed_3pm,
        'Humidity9am':    float(humidity_9am),
        'Humidity3pm':    float(humidity_3pm),
        'Pressure9am':    pressure_9am,
        'Pressure3pm':    pressure_3pm,
        'Temp9am':        temp_9am,
        'Temp3pm':        temp_3pm,
        'RainToday':      1 if rain_today == "Yes" else 0,
    }

    input_df = pd.DataFrame([input_data])

    prediction  = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0]

    prob_no_rain = probability[0] * 100
    prob_rain    = probability[1] * 100

    st.subheader("🎯 Prediction Result")

    if prediction == 1:
        st.error(f"🌧️ **It will RAIN tomorrow!**  ({prob_rain:.1f}% confidence)")
    else:
        st.success(f"☀️ **No rain tomorrow.**  ({prob_no_rain:.1f}% confidence)")

    col_a, col_b = st.columns(2)
    col_a.metric("🌧️ Rain Probability",    f"{prob_rain:.1f}%")
    col_b.metric("☀️ No Rain Probability", f"{prob_no_rain:.1f}%")

    st.progress(int(prob_rain), text="Rain likelihood")

# ── Footer ────────────────────────────────────────────────────────────────────
st.divider()
st.caption("Built with ❤️ using Scikit-learn & Streamlit | Australian Weather Dataset")
