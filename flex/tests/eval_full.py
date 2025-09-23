# eval_full.py
import joblib, pandas as pd, numpy as np
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, balanced_accuracy_score, f1_score
from pathlib import Path
import json

MODEL = Path("models_rf/rf_gesture_pipeline.joblib")
CSV = Path("data/processed/synthetic_windows.csv")
OUTDIR = Path("models_rf")
OUTDIR.mkdir(exist_ok=True)

d = joblib.load(MODEL)
pipe = d["pipeline"]
le = d["label_encoder"]
cols = d["feature_cols"]

df = pd.read_csv(CSV)
X = df[cols]
y_true = le.transform(df['label'].values)  # assumes label column present and same encoding

y_pred = pipe.predict(X)
probs = pipe.predict_proba(X)

acc = accuracy_score(y_true, y_pred)
bal = balanced_accuracy_score(y_true, y_pred)
macro_f1 = f1_score(y_true, y_pred, average="macro")

report = classification_report(y_true, y_pred, target_names=[str(c) for c in le.classes_], output_dict=True)
cm = confusion_matrix(y_true, y_pred)

print(f"Accuracy {acc:.4f}, Balanced {bal:.4f}, Macro F1 {macro_f1:.4f}")
pd.DataFrame(report).T.to_csv(OUTDIR/"classification_report.csv")
pd.DataFrame(cm).to_csv(OUTDIR/"confusion_matrix.csv")
# save summary
with open(OUTDIR/"eval_summary.json","w") as f:
    json.dump({"accuracy":acc,"balanced_accuracy":bal,"macro_f1":macro_f1}, f, indent=2)
print("Saved classification_report.csv, confusion_matrix.csv, eval_summary.json")
