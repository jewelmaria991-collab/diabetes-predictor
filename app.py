import streamlit as st
import pandas as pd
import joblib

# Page configuration
st.set_page_config(page_title="Diabetes Risk Predictor", page_icon="🩺", layout="centered")

# Load the saved model safely
@st.cache_resource
def load_model():
    return joblib.load('model.pkl')

try:
    model = load_model()
except Exception as e:
    st.error("Model file 'model.pkl' not found. Please ensure it is in the same directory.")

st.title("🩺 AI Diabetes Risk Predictor")
st.markdown("Provide the clinical metrics below to evaluate the patient's risk profile.")
st.write("---")

# Layout inputs beautifully using columns
col1, col2 = st.columns(2)

with col1:
    pregnancies = st.number_input("Pregnancies", min_value=0, max_value=20, value=1, step=1)
    glucose = st.slider("Glucose Level (mg/dL)", 0, 200, 120)
    blood_pressure = st.slider("Blood Pressure (mm Hg)", 0, 150, 70)
    skin_thickness = st.slider("Skin Thickness (mm)", 0, 100, 20)

with col2:
    insulin = st.slider("Insulin Level (mu U/ml)", 0, 900, 80)
    bmi = st.number_input("BMI (Body Mass Index)", min_value=0.0, max_value=70.0, value=25.4, step=0.1)
    dpf = st.number_input("Diabetes Pedigree Function", min_value=0.0, max_value=2.5, value=0.47, step=0.01)
    age = st.slider("Age (years)", 21, 100, 33)

st.write("---")

# Prediction Trigger
if st.button("Analyze Risk Profile", type="primary", use_container_width=True):
    # Constructing dataframe identical to model training format
    input_data = pd.DataFrame([[pregnancies, glucose, blood_pressure, skin_thickness, insulin, bmi, dpf, age]],
                              columns=['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age'])
    
    prediction = model.predict(input_data)
    probability = model.predict_proba(input_data)[0][1] # Probability of being positive
    
    st.subheader("Analysis Results:")
    if prediction[0] == 1:
        st.error(f"⚠️ **High Risk Identified.** The model indicates a **{probability:.1%}** likelihood of diabetes risk. Clinical follow-up is recommended.")
    else:
        st.success(f"✅ **Low Risk Profile.** The model indicates a **{1 - probability:.1%}** likelihood of a healthy profile.")