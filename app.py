import streamlit as st
import pandas as pd
import joblib

# Load the saved model
model = joblib.load('car_model.pkl')

st.title("🚗 Car Price Predictor")
st.write("Enter car details to estimate the selling price.")

# User Inputs
brand = st.selectbox("Brand", ["Maruti", "Hyundai", "Honda", "Toyota", "KIA", "Renault"])
year = st.slider("Year of Manufacture", 2010, 2023, 2018)
km = st.number_input("Kilometers Driven", value=30000)
transmission = st.radio("Transmission", ["Manual", "Automatic"])
fuel = st.selectbox("Fuel Type", ["Petrol", "Diesel", "CNG"])
owner = st.selectbox("Owner Type", ["1st Owner", "2nd Owner", "3rd Owner"])

# Predict Button
if st.button("Predict Price"):
    input_data = pd.DataFrame({
        'YEAR': [year],
        'BRAND': [brand],
        'TRANSMISSION__TYPE': [transmission],
        'KM_DRIVEN': [km],
        'OWNER_TYPE': [owner],
        'FUEL_TYPE': [fuel]
    })
    
    prediction = model.predict(input_data)[0]
    st.success(f"Estimated Price: ₹{prediction:,.2f}")