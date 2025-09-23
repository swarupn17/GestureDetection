# loso_eval.py
import joblib, pandas as pd, numpy as np
from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import LabelEncoder

MODEL = Path("models_rf/rf_gesture_pipeline.joblib")
CSV = Path("data/processed/synthetic_windows.csv")
OUT = Path("models_rf/loso_results.csv")

d = joblib.load(MODEL)
feat_cols = d["feature_cols"]
RF_PARAMS = dict(d["pipeline"].named_steps["clf"].get_params())  # reuse same params
print("Using RF params:", {k:d for k,d in RF_PARAMS.items() if k in ['n_estimators','max_depth','min_samples_split','min_samples_leaf']})

df = pd.read_csv(CSV)
le = LabelEncoder()
y_enc = le.fit_transform(df['label'].values)
subjects = df['subject_id'].unique()

results = []
for s in subjects:
    train = df[df['subject_id'] != s]
    test  = df[df['subject_id'] == s]
    Xtr, ytr = train[feat_cols], le.transform(train['label'].values)
    Xte, yte = test[feat_cols], le.transform(test['label'].values)
    pipe = Pipeline(steps=[("pre", d["pipeline"].named_steps["pre"]), ("clf", RandomForestClassifier(**{k:v for k,v in RF_PARAMS.items() if not k.startswith('random_state')}))])
    pipe.fit(Xtr, ytr)
    yp = pipe.predict(Xte)
    acc = accuracy_score(yte, yp)
    f1m = f1_score(yte, yp, average="macro")
    results.append({"subject":int(s),"n_test":len(yte),"acc":float(acc),"macro_f1":float(f1m)})
    print(f"Subject {s}: acc={acc:.3f}, macro_f1={f1m:.3f}")

pd.DataFrame(results).to_csv(OUT, index=False)
print("Saved LOSO results to", OUT)
