import streamlit as st
import pickle
import numpy as np

# Load the pre-trained model
@st.cache(allow_output_mutation=True)
def load_model():
    with open('stress_model.pkl', 'rb') as file:
        model = pickle.load(file)
    return model

model = load_model()

st.title("Stress Detector App")

st.write("""
This app predicts whether you are stressed based on some input parameters.
""")

# Input features (example)
heart_rate = st.number_input("Heart Rate (bpm)", min_value=40, max_value=180, value=70)
sleep_hours = st.number_input("Sleep Hours (last night)", min_value=0.0, max_value=24.0, value=7.0)
work_hours = st.number_input("Work Hours (today)", min_value=0, max_value=24, value=8)
exercise_minutes = st.number_input("Exercise Minutes (today)", min_value=0, max_value=180, value=30)
caffeine_intake = st.number_input("Caffeine Intake (mg)", min_value=0, max_value=1000, value=100)

# Prepare input for prediction
input_features = np.array([[heart_rate, sleep_hours, work_hours, exercise_minutes, caffeine_intake]])

if st.button("Predict Stress"):
    prediction = model.predict(input_features)
    if prediction[0] == 1:
        st.error("You are likely stressed. Consider taking a break or relaxing.")
    else:
        st.success("You are likely not stressed. Keep it up!")

