#!/usr/bin/env python3
"""
generate_and_predict.py

Usage examples:

# 1) Generate 1 random window (uniform), predict:
python generate_and_predict.py --mode random --n_samples 25

# 2) Generate 1 label-conditional window for label 3 (uses bit mapping; see code):
python generate_and_predict.py --mode label --label 3 --n_samples 30

# 3) Load windows from a JSON file (list of windows) and predict each:
python generate_and_predict.py --mode file --file path/to/windows.json

# File format: JSON list of windows, where each window is list-of-rows (rows are lists of floats)
# e.g. [ [[f0,f1,f2,f3,f4,accz,gyrz], [...], ...],  [[...], ...], ... ]

Output: prints per-window computed features, predicted label, top-3 probs.
"""

import argparse
import json
import random
from pathlib import Path
from typing import List, Dict
import numpy as np
import pandas as pd
import joblib
import math

# ---------------------------
# CONFIG - change if needed
# ---------------------------
MODEL_PATH = Path("models_rf/rf_gesture_pipeline.joblib")
# If you have per-label feature stats file, script can use it to generate more realistic windows:
FEATURE_STATS_PATH = Path("models_rf/feature_stats_by_label.json")

# label -> finger bits (thumb..pinky) mapping (update if your mapping differs)
LABEL_TO_BITS = {
    1: [0,1,1,1,0],   # call
    2: [0,0,1,1,1],   # emergency
    3: [1,0,1,1,1],   # food
    4: [1,1,0,0,0],   # medicine
    5: [1,1,1,1,1],   # no
    6: [1,0,0,0,0],   # sleep
    7: [0,0,0,0,0],   # stop
    8: [1,1,1,1,0],   # washroom
    9: [1,0,0,1,1],   # water
    10:[0,1,1,1,1]    # yes
}

# ---------------------------
# Helpers
# ---------------------------
def load_model(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"Model joblib not found at: {path}")
    d = joblib.load(path)
    if "pipeline" not in d or "label_encoder" not in d or "feature_cols" not in d:
        raise ValueError("joblib must contain keys: pipeline, label_encoder, feature_cols")
    return d["pipeline"], d["label_encoder"], list(d["feature_cols"])

def compute_features_from_window(window: List[List[float]]) -> Dict[str, float]:
    """
    window: list of rows, row is list of floats: [flex0,flex1,flex2,flex3,flex4, (opt)accz, (opt)gyrz]
    returns dict of features used by model
    """
    arr = np.array(window, dtype=float)
    if arr.ndim != 2:
        raise ValueError("window must be 2D list-like")
    if arr.shape[1] < 5:
        raise ValueError("window rows must have at least 5 channels (flex0..flex4)")

    feat = {}
    for i in range(5):
        col = arr[:, i]
        feat[f"mean_f{i}"] = float(np.mean(col))
        feat[f"std_f{i}"]  = float(np.std(col, ddof=0))
        feat[f"min_f{i}"]  = float(np.min(col))
        feat[f"max_f{i}"]  = float(np.max(col))
    if arr.shape[1] >= 7:
        accz = arr[:, 5]
        gyrz = arr[:, 6]
        feat["mean_accz"] = float(np.mean(accz))
        feat["std_accz"]  = float(np.std(accz, ddof=0))
        feat["mean_gyrz"] = float(np.mean(gyrz))
        feat["std_gyrz"]  = float(np.std(gyrz, ddof=0))
    else:
        feat["mean_accz"] = 0.0
        feat["std_accz"]  = 0.0
        feat["mean_gyrz"] = 0.0
        feat["std_gyrz"]  = 0.0
    return feat

def order_features_row(feat: Dict[str, float], feature_cols: List[str]) -> pd.DataFrame:
    missing = [c for c in feature_cols if c not in feat]
    if missing:
        raise ValueError(f"Missing features required by model: {missing}")
    ordered = {c: feat[c] for c in feature_cols}
    return pd.DataFrame([ordered])

# ---------------------------
# Random window generators
# ---------------------------
def gen_random_window_uniform(n_samples=25):
    """Generate random window with generic ranges similar to training data"""
    win = []
    for _ in range(n_samples):
        flex = [random.uniform(0.95, 1.60) for _ in range(5)]
        accz = random.uniform(1.60, 1.67)
        gyrz = random.uniform(-0.02, 0.02)
        row = [round(x, 4) for x in (flex + [accz, gyrz])]
        win.append(row)
    return win

def gen_label_window(label: int, n_samples=25, label_flex_means=None):
    """
    Generate a window that corresponds to the finger bits for `label`.
    If label_flex_means provided (dict label->list of 5 means), uses those as bases.
    Otherwise uses up/down defaults.
    """
    if label not in LABEL_TO_BITS:
        raise ValueError("unknown label: " + str(label))
    bits = LABEL_TO_BITS[label]
    if label_flex_means and label in label_flex_means:
        bases = label_flex_means[label]
    else:
        up = 1.60
        down = 1.02
        # allow a slight distinct offset per finger to avoid symmetry
        bases = [up if b==1 else down for b in bits]
    win = []
    for _ in range(n_samples):
        row = []
        for base in bases:
            sigma = max(0.02, abs(base) * 0.03)
            val = random.gauss(base, sigma)
            val = min(1.8, max(0.6, val))
            row.append(round(val, 4))
        accz = round(random.gauss(1.64, 0.02), 4)
        gyrz = round(random.gauss(0.0, 0.01), 4)
        win.append(row + [accz, gyrz])
    return win

def load_feature_stats(path: Path):
    if not path.exists():
        return None
    with open(path, "r") as f:
        j = json.load(f)
    by_label = j.get("by_label", {})
    out = {}
    for k, v in by_label.items():
        lbl = int(k)
        mean = v.get("mean", {})
        flex_means = [mean.get(f"mean_f{i}", None) for i in range(5)]
        if any(x is None for x in flex_means):
            continue
        out[lbl] = flex_means
    return out

# ---------------------------
# Predict wrappers
# ---------------------------
def predict_window_with_pipeline(window: List[List[float]], pipeline, label_encoder, feature_cols):
    feat = compute_features_from_window(window)
    X = order_features_row(feat, feature_cols)
    probs = pipeline.predict_proba(X)[0]
    pred_enc = pipeline.predict(X)[0]
    try:
        pred_label = int(label_encoder.inverse_transform([pred_enc])[0])
    except Exception:
        pred_label = int(pred_enc)
    topk_idx = list(np.argsort(probs)[::-1][:3])
    topk = [{"label": (int(label_encoder.inverse_transform([i])[0]) if hasattr(label_encoder,"inverse_transform") else int(i)), "prob": float(probs[i])} for i in topk_idx]
    return {"pred_label": pred_label, "topk": topk, "probs": probs.tolist(), "features": feat}

# ---------------------------
# CLI
# ---------------------------
def main():
    parser = argparse.ArgumentParser(description="Generate random windows, preprocess and predict with saved pipeline")
    parser.add_argument("--mode", choices=["random", "label", "file"], default="random",
                        help="random: uniform random windows | label: generate window for a specific label | file: read windows from file")
    parser.add_argument("--n_samples", type=int, default=25, help="samples per window")
    parser.add_argument("--label", type=int, default=1, help="label for --mode label")
    parser.add_argument("--file", type=str, help="path to JSON/CSV file (for --mode file)")
    parser.add_argument("--model", type=str, default=str(MODEL_PATH), help="path to joblib model")
    parser.add_argument("--feature_stats", type=str, default=str(FEATURE_STATS_PATH), help="optional feature stats JSON (to make label windows realistic)")
    args = parser.parse_args()

    # load model
    pipeline, label_encoder, feature_cols = load_model(Path(args.model))
    # load optional feature stats
    label_flex_means = load_feature_stats(Path(args.feature_stats))

    windows = []
    if args.mode == "random":
        windows.append(gen_random_window_uniform(n_samples=args.n_samples))
    elif args.mode == "label":
        windows.append(gen_label_window(args.label, n_samples=args.n_samples, label_flex_means=label_flex_means))
    elif args.mode == "file":
        if not args.file:
            raise SystemExit("file mode requires --file path")
        p = Path(args.file)
        if not p.exists():
            raise SystemExit("file not found: " + str(p))
        # support JSON (list of windows) or CSV where each row is one flattened window
        if p.suffix.lower() in [".json"]:
            windows = json.loads(p.read_text())
            # ensure windows is list of windows
            if not isinstance(windows, list) or len(windows) == 0:
                raise SystemExit("JSON file must contain a list of windows")
        else:
            # treat CSV: each row contains comma-separated numbers; group width known? assume 7 cols * n_samples not supported here
            raise SystemExit("Only JSON file format supported for --mode file in this script")

    for i, win in enumerate(windows, start=1):
        print("\n==== Window", i, "====")
        # print sample row for inspection
        print("first row:", win[0] if len(win) > 0 else None)
        out = predict_window_with_pipeline(win, pipeline, label_encoder, feature_cols)
        print("Predicted label:", out["pred_label"])
        print("Top3:", out["topk"])
        # pretty-print a few computed features
        few = {k: round(v, 4) for k, v in list(out["features"].items())[:8]}
        print("Sample features:", few)

if __name__ == "__main__":
    main()
