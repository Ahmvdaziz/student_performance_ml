import pandas as pd

def load_data(path):
    return pd.read_csv(path)

def split_features_target(df):
    X = df.drop("final_grade", axis=1)
    y = df["final_grade"]
    return X, y
