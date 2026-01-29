import streamlit as st
import pandas as pd
import joblib

model = joblib.load("models/model.pkl")

st.title("Student Performance Prediction")

study_hours = st.slider("Study Hours", 0, 12, 5)
attendance = st.slider("Attendance %", 50, 100, 80)
previous_grade = st.slider("Previous Grade", 0, 100, 70)

if st.button("Predict"):
    data = pd.DataFrame({
        "study_hours": [study_hours],
        "attendance": [attendance],
        "previous_grade": [previous_grade]
    })
    result = model.predict(data)
    st.success(f"Predicted Final Grade: {result[0]:.2f}")
