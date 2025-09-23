# sanity_check.py
import joblib, pandas as pd, numpy as np
from pathlib import Path

MODEL = Path("models_rf/rf_gesture_pipeline.joblib")
CSV = Path("data/processed/synthetic_windows.csv")   # update path if needed

d = joblib.load(MODEL)
pipe = d["pipeline"]
le = d["label_encoder"]
feat_cols = d["feature_cols"]

df = pd.read_csv(CSV)
sample = df.iloc[[0]]
X = sample[feat_cols]
pred_enc = pipe.predict(X)[0]
probs = pipe.predict_proba(X)[0]
pred_label = int(le.inverse_transform([int(pred_enc)])[0])

print("Predicted label:", pred_label)
print("Top probs:", [(int(le.inverse_transform([i])[0]), float(probs[i])) for i in probs.argsort()[-3:][::-1]])
