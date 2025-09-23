# tests/test_model_smoke.py
import joblib
import pandas as pd

def test_model_loads():
    d = joblib.load("models_rf/rf_gesture_pipeline.joblib")
    assert "pipeline" in d and "label_encoder" in d

def test_predict_one():
    d = joblib.load("models_rf/rf_gesture_pipeline.joblib")
    pipe = d["pipeline"]; cols = d["feature_cols"]
    df = pd.read_csv("data/processed/synthetic_windows.csv")
    sample = df.iloc[[0]]
    X = sample[cols]
    y = pipe.predict(X)
    assert len(y) == 1
