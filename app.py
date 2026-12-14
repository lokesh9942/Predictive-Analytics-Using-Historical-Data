import streamlit as st
from src.forecast import load_data, preprocess_data, run_forecast

st.title("Predictive Analytics & Trend Forecasting")
steps = st.slider("Months to Forecast", 3, 24, 12)
uploaded = st.file_uploader("Upload Historical CSV (columns: date, value)", type="csv")

if st.button("Run Forecast"):
    raw_df = load_data(uploaded) if uploaded else load_data()
    clean_df = preprocess_data(raw_df)
    run_forecast(clean_df, forecast_steps=steps)
    st.image("outputs/forecast_plot.png")
