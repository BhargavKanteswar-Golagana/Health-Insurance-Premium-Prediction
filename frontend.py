# Libraries
import joblib # to load model and scaler
import pandas as pd # to receive user input in a dataframe format
import streamlit as st # to create the web app
from pathlib import Path # help to access the files in a folder

BASE=Path(__file__).parent # to get the path of project folder


# download the model using joblib
model=joblib.load(BASE/"artifacts"/"model.joblib") # load the model

# download the scaler using joblib
# download the scaler_data =scaler & cols_to_scale
scaler_data=joblib.load(BASE/"artifacts"/"scaler.joblib") # load the scaler

scaler=scaler_data["scaler"] # get the scaler
scale_cols=scaler_data["col_to_scale"] # get the columns to scale

categories={
    "Insurance_Plan":{'Bronze': 0, 'Silver': 1, 'Gold': 2},
    "Region": {'Northwest': 1, 'Southeast': 2, 'Northeast': 0, 'Southwest': 3},
    "BMI_Category": {'Normal': 0, 'Obesity': 1, 'Overweight': 2, 'Underweight': 3},
    "Medical History":{'Diabetes':6,
        'High blood pressure':6,
        'No Disease':0,
        'Thyroid':5,
        'Heart disease':8,
        'High blood pressure & Heart disease':14,
        'Diabetes & Heart disease':14,
        'Diabetes & Thyroid':11,
        'Diabetes & High blood pressure':12},
    "Gender":{'Female': 0, 'Male': 1},
    "Smoking_Status":{'No Smoking': (0,0), 'Regular': (0,1), 'Occasional': (1,0)},
    "Employment_Status":{'Salaried': (1,0), 'Self-Employed': (0,1), 'Freelancer': (0,0)}
    

    
}
st.title("Health Insurance Premium Prediction") # title of the web app
# reciive the user input in a form
with st.form("my_form"):
    age=st.number_input("Age", min_value=18, max_value=100, value=20) # age input
    gender=st.selectbox("Gender", categories["Gender"]) # gender input
    region=st.selectbox("Region", categories["Region"]) # region input
    dependents=st.number_input("Dependants", min_value=0, max_value=5, value=0) # dependents input
    bmi_category=st.selectbox("BMI Category", categories["BMI_Category"]) # bmi category input
    income=st.number_input("Income in Lakhs", min_value=0, max_value=40, value=10) # income input
    health_history=st.selectbox("Medical History", categories["Medical History"]) # medical history input
    plan=st.selectbox("Insurance Plan", categories["Insurance_Plan"]) # insurance plan input
    smoking_status=st.selectbox("Smoking", categories["Smoking_Status"]) # smoking status input
    employment_status=st.selectbox("Employment Status", categories["Employment_Status"]) # employment status input
    submit_button=st.form_submit_button("Submit") # submit button

    # convert the user input into a dataframe such a way that ML model can understand it
    if submit_button:
        data=pd.DataFrame([{
            "Age": age,
            "Region": categories["Region"][region],
            "Number Of Dependants": dependents,
            "BMI_Category": categories["BMI_Category"][bmi_category],
            "Income_Lakhs": income,
            "Medical History": categories["Medical History"][health_history],
            "Insurance_Plan": categories["Insurance_Plan"][plan],
            "Gender_Male": categories["Gender"][gender],
            "Smoking_Status_Occasional": categories["Smoking_Status"][smoking_status][0],
            "Smoking_Status_Regular": categories["Smoking_Status"][smoking_status][1],
            "Employment_Status_Salaried": categories["Employment_Status"][employment_status][0],
            "Employment_Status_Self-Employed": categories["Employment_Status"][employment_status][1]


           
        }])

        data[scale_cols] = scaler.transform(data[scale_cols]) # scale the data
        prediction_premium=model.predict(data) # make the prediction
        st.success(f"premium need to pay: {prediction_premium}") # display the prediction
