import streamlit as st
import pandas as pd
import joblib

model = joblib.load("models/random_forest.pkl")

st.set_page_config(
    page_title="Predictive Maintenance AI",
    page_icon="⚙️",
    layout="wide"
)

st.title("AI-Powered Predictive Maintenance System")

st.write(
    "Enter industrial equipment operating conditions "
    "to predict machine failure."
)

st.success("Machine learning model loaded successfully.")

st.subheader("Equipment Operating Conditions")

col1, col2 = st.columns(2)

with col1:
    product_type = st.selectbox("Product Type", ["L", "M", "H"])

    air_temp = st.number_input(
        "Air Temperature (K)", value=300.0
    )

    process_temp = st.number_input(
        "Process Temperature (K)", value=310.0
    )

with col2:
    speed = st.number_input(
        "Rotational Speed (RPM)", value=1500
    )

    torque = st.number_input(
        "Torque (Nm)", value=40.0
    )

    tool_wear = st.number_input(
        "Tool Wear (min)", value=100
    )

if st.button("Predict Machine Failure"):

    input_data = pd.DataFrame([{
        "Type": product_type,
        "Air temperature [K]": air_temp,
        "Process temperature [K]": process_temp,
        "Rotational speed [rpm]": speed,
        "Torque [Nm]": torque,
        "Tool wear [min]": tool_wear
    }])

    input_data = pd.get_dummies(
        input_data, columns=["Type"], dtype=int
    )

    input_data = input_data.reindex(
        columns=model.feature_names_in_,
        fill_value=0
    )

    prediction = model.predict(input_data)[0]

    probability = model.predict_proba(input_data)[0][1]

    st.subheader("Prediction Results")

    if prediction == 1:
        st.error("Machine failure predicted.")
    else:
        st.success("No machine failure predicted.")

    st.metric(
        "Estimated Failure Probability",
        f"{probability * 100:.2f}%"
    )

    st.progress(float(probability))

    st.caption(
        "Educational prototype trained on synthetic data. "
        "Not intended for real industrial safety decisions."
    )