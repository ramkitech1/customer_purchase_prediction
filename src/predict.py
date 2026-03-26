import joblib
import numpy as np

model = joblib.load("../model/purchase_model.pkl")
scaler = joblib.load("../model/scaler.pkl")

def predict_purchase(age, gender, income, price, prev_purchases):
    gender = 1 if gender.lower() == "male" else 0

    data = np.array([[age, gender, income, price, prev_purchases]])
    data = scaler.transform(data)

    prediction = model.predict(data)

    return "Will Purchase" if prediction[0] == 1 else "Will Not Purchase"



print(predict_purchase(30, "Male", 50000, 800, 5))