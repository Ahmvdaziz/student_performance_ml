import joblib
import pandas as pd
from sklearn.metrics import mean_absolute_error

model = joblib.load("models/model.pkl")
df = pd.read_csv("data/students.csv")

X = df.drop("final_grade", axis=1)
y = df["final_grade"]

predictions = model.predict(X)
print("Overall MAE:", mean_absolute_error(y, predictions))
