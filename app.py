import streamlit as st
import joblib
import numpy as np


model = joblib.load("model/purchase_model.pkl")
scaler = joblib.load("model/scaler.pkl")


st.title(" Customer Purchase Prediction")

st.write("Enter customer details to predict purchase behavior")


age = st.slider("Age", 18, 70, 30)
gender = st.selectbox("Gender", ["Male", "Female"])
income = st.number_input("Income", 10000, 100000, 50000)
price = st.number_input("Product Price", 100, 5000, 500)
prev_purchases = st.slider("Previous Purchases", 0, 20, 5)


gender_val = 1 if gender == "Male" else 0


if st.button("Predict"):
    data = np.array([[age, gender_val, income, price, prev_purchases]])
    data = scaler.transform(data)

    prediction = model.predict(data)

    if prediction[0] == 1:
        st.success("Customer WILL PURCHASE")
    else:
        st.error(" Customer WILL NOT PURCHASE")