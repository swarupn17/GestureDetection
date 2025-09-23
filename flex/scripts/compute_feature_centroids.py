# scripts/compute_feature_centroids.py
import pandas as pd
import json
from pathlib import Path

TRAIN_CSV = Path("data/processed/synthetic_windows.csv")
OUT_JSON = Path("models_rf/feature_stats_by_label.json")

if not TRAIN_CSV.exists():
    raise SystemExit(f"Train CSV not found: {TRAIN_CSV}")

df = pd.read_csv(TRAIN_CSV)
# features used by your pipeline (adjust if different)
feat_cols = [c for c in df.columns if c.startswith(("mean_f","std_f","min_f","max_f","mean_accz","std_accz","mean_gyrz","std_gyrz"))]
if 'label' not in df.columns:
    raise SystemExit("'label' column missing in CSV")

by_label = {}
for label, g in df.groupby("label"):
    means = g[feat_cols].mean().to_dict()
    stds  = g[feat_cols].std().to_dict()
    by_label[int(label)] = {"mean": {k: float(v) for k,v in means.items()},
                            "std":  {k: float(v) for k,v in stds.items()},
                            "count": int(len(g))}
out = {"feature_cols": feat_cols, "by_label": by_label}
OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
OUT_JSON.write_text(json.dumps(out, indent=2))
print("Wrote", OUT_JSON)
