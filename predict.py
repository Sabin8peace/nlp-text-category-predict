import joblib


def predict_diabetes(input_data):
    loaded_model = joblib.load('logistic_regression_model.joblib')
    loaded_scaler = joblib.load('diabetes_scaler.joblib')
    input_scaled = loaded_scaler.transform(input_data)
    prediction = loaded_model.predict(input_scaled)

    return [prediction[0]]
