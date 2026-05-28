# Fraud Detection System using Machine Learning

## Overview

This project is an end-to-end fraud detection system built using Machine Learning and FastAPI. The goal of the project is to detect fraudulent credit card transactions using classification algorithms and imbalance handling techniques.

---

## Features

* Exploratory Data Analysis (EDA)
* Data preprocessing and scaling
* Logistic Regression model
* SMOTE for handling imbalanced data
* Random Forest Classifier
* Feature importance analysis
* FastAPI deployment
* Real-time fraud prediction API

---

## Dataset

The project uses the Credit Card Fraud Detection dataset containing anonymized transaction features which is available on kaggle.

Dataset shape:

* Rows: 284,807
* Features: 30
* Highly imbalanced fraud distribution

---

## Technologies Used

* Python
* Pandas
* NumPy
* Scikit-learn
* Imbalanced-learn
* Matplotlib
* Seaborn
* FastAPI
* Uvicorn

---

## Model Performance

### Random Forest + SMOTE Results

* Precision: 0.91
* Recall: 0.84
* F1-Score: 0.87

The model achieved strong fraud detection capability while maintaining low false positives.

---

## API Endpoints

### Home Endpoint

GET /

Returns API status.

### Prediction Endpoint

POST /predict

Input:

```json
{
  "data": [transaction feature values]
}
```

Output:

```json
{
  "prediction": 1
}
```

Where:

* 0 = Normal Transaction
* 1 = Fraud Transaction

---

## How to Run the Project

### Clone Repository

```bash
git clone <https://github.com/AkshayBaldha01/fraud-detection-system.git>
```

### Create Virtual Environment

```bash
python -m venv venv
```

### Activate Environment

Mac/Linux:

```bash
source venv/bin/activate
```

Windows:

```bash
venv\Scripts\activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Run API

```bash
uvicorn main:app --reload
```

---

## Future Improvements

* Frontend dashboard
* Docker deployment
* Cloud deployment
* Real-time streaming predictions
* Deep learning models

---

## Author

Akshay Baldha
# fraud-detection-system
