import os
import streamlit as st
import pandas as pd
import joblib

# Load the model committed by the pipeline (sits next to this file)
model_path = os.path.join(os.path.dirname(__file__), "best_engine_prediction_model_v1.joblib")
model = joblib.load(model_path)

# Streamlit UI for Predictive Maintenance
st.title("Predictive Maintenance")
st.write("Fill the engine detail to predicit maintenance")

# Collect user input
engine_rpm = st.number_input("Engine RPM", min_value=0.0, max_value=10000.0, step=1.0)
lube_oil_pressure = st.number_input("Lubricating Oil Pressure", min_value=0.0, max_value=10000.0, step=1.0)
fuel_pressure = st.number_input("Fuel Pressure", min_value=0.0, max_value=10000.0, step=1.0)
coolant_pressure = st.number_input("Coolant Pressure", min_value=0.0, max_value=10000.0, step=1.0)
lub_oil_temp = st.number_input("Lubricating Oil Temperature", min_value=0.0, max_value=10000.0, step=1.0)
coolant_temp = st.number_input("Coolant Temperature", min_value=0.0, max_value=10000.0, step=1.0)


# ----------------------------
# Prepare input data
# ----------------------------
input_data = pd.DataFrame([{
'Engine rpm': engine_rpm,
'Lub oil pressure' : lube_oil_pressure,
'Fuel pressure' : fuel_pressure,
'Coolant pressure' : coolant_pressure,
'lub oil temp' : lub_oil_temp,
'Coolant temp' : coolant_temp
}])

# Set the classification threshold
classification_threshold = 0.45

# Predict button
if st.button("Predict"):
    prob = model.predict_proba(input_data)[0,1]
    pred = int(prob >= classification_threshold)
    result = "Will Engine need maintenance" if pred == 1 else "Engine Maintenance not required"
    st.write(f"Prediction: Customer {result}")
