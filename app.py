# app.py
import streamlit as st
import pandas as pd
import joblib

# Custom CSS
st.markdown("""
<style>
.stButton>button {
        background: linear-gradient(90deg, #ff2915, #ff2915);
        color: white;
        font-size: 1.1rem;
        font-weight: bold;
        border-radius: 30px;
        padding: 0.6rem 2rem;
        border: none;
        box-shadow: 0px 4px 10px rgba(0,0,0,0.15);
        transition: all 0.3s ease-in-out;
    }
    .stButton>button:hover {
        background: linear-gradient(90deg, #0080ff, #008000);
        transform: scale(1.05);
        box-shadow: 0px 6px 15px rgba(0,0,0,0.25);
    }
</style>
""", unsafe_allow_html=True)

st.set_page_config(page_title="F1 Lap Time Predictor", layout='centered')
st.markdown('<h1 style="color:#ff2915;">F1 Lap Time Predictor</h1>', unsafe_allow_html=True)
st.subheader("Azerbaijan GP 2025 - Linear Regression")

# Load model
model = joblib.load('lap_model.joblib')

# Loading laps dataset
laps_df = pd.read_csv("laps_dataset.csv")

# User Ip
lap_in_stint = st.number_input("Lap number within stint", min_value=1, max_value=80, value=5)
track_temp = st.slider("Track Temperature (°C)", 0, 60, 30)
air_temp = st.slider("Air Temperature (°C)", -10, 50, 20)
compound = st.selectbox("Tire compound", ["SOFT","MEDIUM","HARD","UNKNOWN"])

# Tire color legend
st.markdown(
    """
    <p><strong>Tire Colour Index:</strong> 
    <span style="color:#FF0000;">SOFT</span>, 
    <span style="color:#FFFF00;">MEDIUM</span>, 
    <span style="color:#FFFFFF;">HARD</span></p>
    """,
    unsafe_allow_html=True
)
driver = st.text_input("Driver Code (3-letter code)", "VER")


# Driver codes table
driver_codes = {
    "Max Verstappen": "VER",
    "Lewis Hamilton": "HAM",
    "Charles Leclerc": "LEC",
    "George Russell": "RUS",
    "Lando Norris": "NOR",
    "Carlos Sainz": "SAI",
    "Sergio Perez": "PER",
    "Fernando Alonso": "ALO",
    "Pierre Gasly": "GAS",
    "Kevin Magnussen": "MAG"
}

st.subheader("Driver Codes")
st.table(pd.DataFrame(list(driver_codes.items()), columns=["Driver Name", "3-Letter Code"]))

# Prediction
if st.button("Predict"):
    X = pd.DataFrame([{
        'lap_in_stint': lap_in_stint,
        'TrackTemperature': track_temp,
        'AirTemperature': air_temp,
        'Compound': compound,
        'Driver': driver
    }])
    pred_s = model.predict(X)[0]
    minutes = int(pred_s // 60)
    seconds = pred_s % 60
    st.success(f"Predicted lap time: {pred_s:.3f} s → {minutes}:{seconds:06.3f} (m:ss.sss)")

# Footer
st.markdown("---")
st.markdown(
        '<p style="text-align:center;">Made with ❤️ by Areeb</p>',
        unsafe_allow_html=True
    )
