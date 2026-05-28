from fastapi import FastAPI
import pickle
import numpy as np
from pydantic import BaseModel

app = FastAPI()

with open("../models/fraud_model.pkl", "rb") as file:
    model = pickle.load(file)

with open("../models/scaler.pkl", "rb") as file:
    scaler = pickle.load(file)

@app.get("/")
def home():
    return {"message": "Fraud Detection API Running"}


class TransactionData(BaseModel):
    data: list


@app.post("/predict")
def predict(transaction: TransactionData):

    data_array = np.array(transaction.data).reshape(1, -1)

    scaled_data = scaler.transform(data_array)

    prediction = model.predict(scaled_data)

    return {
        "prediction": int(prediction[0])
    }
