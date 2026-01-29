import joblib
import pandas as pd

model = joblib.load("models/model.pkl")

student = pd.DataFrame({
    "study_hours": [7],
    "attendance": [88],
    "previous_grade": [74]
})

print("Predicted Final Grade:", model.predict(student)[0])
