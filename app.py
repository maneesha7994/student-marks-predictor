import streamlit as tf
import pandas as pd
import numpy as np
import joblib

# 1. Load the trained model
@st.cache_resource
def load_model():
    return joblib.load('linear_regression_model.pkl')

model = load_model()

# 2. App Title and Description
st.title("🎓 Student Marks Predictor")
st.write("Input the student's metrics below to predict their final marks using our Linear Regression model.")

st.markdown("---")

# 3. User Input Fields
st.subheader("Enter Student Details:")

study_hours = st.slider("Daily Study Hours", min_value=0.0, max_value=24.0, value=5.0, step=0.1)
attendance = st.slider("Attendance Percentage (%)", min_value=0, max_value=100, value=85, step=1)
sleep_hours = st.slider("Daily Sleep Hours", min_value=0.0, max_value=24.0, value=7.0, step=0.1)
previous_score = st.number_input("Previous Test Score", min_value=0, max_value=100, value=75)
internet_hours = st.slider("Daily Internet Usage Hours", min_value=0.0, max_value=24.0, value=2.0, step=0.1)

# 4. Prediction Logic
if st.button("Predict Marks", type="primary"):
    # Match the exact feature order used during model training
    input_features = np.array([[study_hours, attendance, sleep_hours, previous_score, internet_hours]])
    
    # Make prediction
    prediction = model.predict(input_features)[0]
    
    # Cap the marks between 0 and 100 just in case the linear model overshoots
    final_predicted_marks = max(0, min(100, float(prediction)))
    
    st.markdown("---")
    st.success(f"### 🎯 Predicted Marks: **{final_predicted_marks:.2f}**")