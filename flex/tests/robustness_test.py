# robustness_test.py
import joblib, pandas as pd, numpy as np
from sklearn.metrics import accuracy_score, f1_score
from pathlib import Path

d = joblib.load("models_rf/rf_gesture_pipeline.joblib")
pipe, le, cols = d["pipeline"], d["label_encoder"], d["feature_cols"]
df = pd.read_csv("data/processed/synthetic_windows.csv")
X = df[cols].copy(); y = le.transform(df['label'].values)

def noise_eval(sigma=0.02, trials=5):
    res = []
    for _ in range(trials):
        Xn = X.copy()
        # add gaussian noise to mean features only (approx sensors)
        mean_cols = [c for c in cols if c.startswith("mean_f")]
        for c in mean_cols:
            Xn[c] = Xn[c] + np.random.normal(0, sigma, size=len(Xn))
        yp = pipe.predict(Xn)
        res.append({"sigma":sigma,"acc":float(accuracy_score(y, yp)),"f1":float(f1_score(y, yp, average="macro"))})
    return res

for s in [0.01, 0.02, 0.05, 0.1]:
    print(noise_eval(s, trials=3))
