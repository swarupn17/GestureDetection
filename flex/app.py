# app.py (modified)
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Optional, Dict
import joblib
from pathlib import Path
import pandas as pd
import numpy as np
from fastapi.middleware.cors import CORSMiddleware
import traceback
import json, random
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse

# ---------------------------
# CONFIG: adjust if needed
# ---------------------------
ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models_rf" / "rf_gesture_pipeline.joblib"
FEATURE_STATS_PATH = ROOT / "models_rf" / "feature_stats_by_label.json"
MAPPING_PATH = ROOT / "data" / "gesture_mapping.json"

# ---------------------------
# Load model & metadata (defer fatal if missing)
# ---------------------------
if not MODEL_PATH.exists():
    raise SystemExit(f"Model not found at {MODEL_PATH}. Put rf_gesture_pipeline.joblib under models_rf/")

# load joblib
saved = joblib.load(MODEL_PATH)
pipeline = saved.get("pipeline")
label_encoder = saved.get("label_encoder")
FEATURE_COLS = saved.get("feature_cols", None)

if pipeline is None or label_encoder is None or FEATURE_COLS is None:
    raise SystemExit("joblib missing one of: pipeline, label_encoder, feature_cols. Please re-create joblib with these keys.")

# Ensure FEATURE_COLS is list of strings
FEATURE_COLS = list(FEATURE_COLS)

# ---------------------------
# App setup
# ---------------------------
app = FastAPI(title="Gesture Inference API - Preprocessing on Server")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # tighten in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------
# Pydantic models
# ---------------------------
class RawWindow(BaseModel):
    """
    samples: list of samples, each sample is a list/tuple:
      [flex0, flex1, flex2, flex3, flex4, accz (optional), gyrz (optional)]
    Example: samples: [[1.2,1.3,1.5,1.6,1.1,1.65,0.01], [...], ...]
    """
    samples: List[List[float]]
    subject_id: Optional[int] = None

class FeatureDict(BaseModel):
    features: Dict[str, float]
    subject_id: Optional[int] = None

# ---------------------------
# Feature computation (must match training)
# ---------------------------
def load_feature_stats():
    p = FEATURE_STATS_PATH
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text())["by_label"]
    except Exception:
        return None

def gen_window_from_centroid(label:int, n_samples=25, feature_stats=None):
    """
    Build raw window using mean_f0..mean_f4 from feature_stats[label]["mean"] as base.
    Adds small gaussian noise so std/min/max non-zero.
    Returns: list of rows [flex0..flex4, accz, gyrz]
    """
    if feature_stats is None:
        feature_stats = load_feature_stats()
    if feature_stats is None or str(label) not in feature_stats:
        # fallback: simple high/low pattern based on label bits if stats not available
        # keep this deterministic-ish: use bit pattern from gesture_mapping if present
        try:
            mapping = json.loads(MAPPING_PATH.read_text(encoding="utf-8"))
            patt = mapping.get(str(label), {}).get("pattern", None)
        except Exception:
            patt = None
        if patt and len(patt) >= 5:
            bases = [1.60 if int(b)==1 else 1.02 for b in patt[:5]]
        else:
            # last resort: uniform mid-values
            bases = [1.25, 1.25, 1.25, 1.25, 1.25]
    else:
        meandict = feature_stats[str(label)]["mean"]
        bases = [float(meandict.get(f"mean_f{i}", 1.25)) for i in range(5)]

    win = []
    for t in range(n_samples):
        row = []
        for base in bases:
            sigma = max(0.01, abs(base)*0.02)   # small jitter
            val = random.gauss(base, sigma)
            val = float(min(10.0, max(0.0, val)))
            row.append(round(val, 4))
        # accz,gyrz: use centroid if available else default
        if feature_stats is not None and str(label) in feature_stats:
            meandict = feature_stats[str(label)]["mean"]
            accz_base = float(meandict.get("mean_accz", 1.64))
            gyrz_base = float(meandict.get("mean_gyrz", 0.0))
        else:
            accz_base = 1.64
            gyrz_base = 0.0
        accz = round(random.gauss(accz_base, max(0.005, abs(accz_base)*0.02)), 4)
        gyrz = round(random.gauss(gyrz_base, 0.01), 4)
        row += [accz, gyrz]
        win.append(row)
    return win

def features_from_window(window_samples: List[List[float]]) -> Dict[str, float]:
    """
    Compute features exactly like training code:
      mean_f{i}, std_f{i}, min_f{i}, max_f{i} for i in 0..4
      mean_accz, std_accz, mean_gyrz, std_gyrz  (if available)
    If IMU not present, these are set to 0.0
    """
    arr = np.array(window_samples, dtype=float)
    if arr.ndim != 2:
        raise ValueError("samples must be a 2D array (list of rows)")
    n_cols = arr.shape[1]
    if n_cols < 5:
        raise ValueError("Expected at least 5 columns (flex0..flex4) per sample")

    feat = {}
    for i in range(5):
        col = arr[:, i]
        feat[f"mean_f{i}"] = float(np.mean(col))
        feat[f"std_f{i}"]  = float(np.std(col))
        feat[f"min_f{i}"]  = float(np.min(col))
        feat[f"max_f{i}"]  = float(np.max(col))
    # optional IMU (accz at col 5, gyrz at col 6)
    if n_cols >= 7:
        accz = arr[:, 5]
        gyrz = arr[:, 6]
        feat["mean_accz"] = float(np.mean(accz))
        feat["std_accz"]  = float(np.std(accz))
        feat["mean_gyrz"] = float(np.mean(gyrz))
        feat["std_gyrz"]  = float(np.std(gyrz))
    else:
        # keep same column names as training; set zeros so ordering matches
        feat["mean_accz"] = 0.0
        feat["std_accz"]  = 0.0
        feat["mean_gyrz"] = 0.0
        feat["std_gyrz"]  = 0.0
    return feat

# ---------------------------
# Helpers
# ---------------------------
def ensure_feature_order(feat_dict: Dict[str, float]):
    """Return a DataFrame row with columns ordered per FEATURE_COLS. Raises if missing keys."""
    missing = [c for c in FEATURE_COLS if c not in feat_dict]
    if missing:
        raise ValueError(f"Missing features required by model: {missing}")
    row = {c: feat_dict[c] for c in FEATURE_COLS}
    return pd.DataFrame([row])

def decode_label(pred_enc):
    """Map encoded prediction to original label via label_encoder safely."""
    try:
        return int(label_encoder.inverse_transform([pred_enc])[0])
    except Exception:
        # fallback: maybe labels were saved as ints already
        try:
            return int(pred_enc)
        except Exception:
            return pred_enc

# ---------------------------
# Load gesture mapping (if available) for /gesture_mapping endpoint
# ---------------------------
if MAPPING_PATH.exists():
    try:
        gesture_map_raw = json.loads(MAPPING_PATH.read_text(encoding="utf-8"))
    except Exception:
        gesture_map_raw = {}
else:
    gesture_map_raw = {}

# ---------------------------
# Endpoints
# ---------------------------
@app.get("/health")
def health():
    return {"ok": True, "model_loaded": True, "n_features": len(FEATURE_COLS)}

@app.get("/gesture_mapping")
def get_gesture_mapping():
    if not gesture_map_raw:
        return JSONResponse(status_code=404, content={"detail": "mapping not found"})
    return gesture_map_raw

@app.get("/gen_and_predict/{label}")
def gen_and_predict(label: int):
    stats = load_feature_stats()
    win = gen_window_from_centroid(label, n_samples=30, feature_stats=stats)
    # compute features & predict same as /predict_raw uses
    feat = features_from_window(win)  # reuse your existing function
    X = pd.DataFrame([{c: feat[c] for c in FEATURE_COLS}])
    probs = pipeline.predict_proba(X)[0]
    pred_enc = int(pipeline.predict(X)[0])
    try:
        pred_label = int(label_encoder.inverse_transform([pred_enc])[0])
    except Exception:
        pred_label = int(pred_enc)
    topk_idx = list(np.argsort(probs)[::-1][:3])
    topk = [{"label": (int(label_encoder.inverse_transform([i])[0]) if hasattr(label_encoder, "inverse_transform") else int(i)), "prob": float(probs[i])} for i in topk_idx]
    return {"gt": label, "pred_label": pred_label, "topk": topk, "sample_row": win[0]}

@app.post("/predict_raw")
def predict_raw(win: RawWindow):
    """
    Accept raw window samples, compute features on server, pass to pipeline, return prediction and probs.
    """
    try:
        feat = features_from_window(win.samples)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid input samples: {str(e)}")

    # Build DataFrame in correct order and call pipeline
    try:
        X = ensure_feature_order(feat)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

    try:
        probs = pipeline.predict_proba(X)[0]
        pred_enc = pipeline.predict(X)[0]
        pred_label = decode_label(pred_enc)
    except Exception as e:
        tb = traceback.format_exc()
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}\n{tb}")

    # build top-k
    topk_idx = list(np.argsort(probs)[::-1][:3])
    topk = []
    for i in topk_idx:
        lbl = decode_label(i)
        topk.append({"label": lbl, "prob": float(probs[i])})

    return {"pred_label": int(pred_label) if isinstance(pred_label, (int, np.integer)) else pred_label,
            "topk": topk,
            "probs": probs.tolist(),
            "features": feat}

@app.post("/predict_features")
def predict_features(fd: FeatureDict):
    """
    Accept precomputed features (dictionary). This is useful if frontend computes features client-side.
    We still reorder columns and validate.
    """
    feat = fd.features
    try:
        X = ensure_feature_order(feat)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
    try:
        probs = pipeline.predict_proba(X)[0]
        pred_enc = pipeline.predict(X)[0]
        pred_label = decode_label(pred_enc)
    except Exception as e:
        tb = traceback.format_exc()
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}\n{tb}")

    topk_idx = list(np.argsort(probs)[::-1][:3])
    topk = []
    for i in topk_idx:
        lbl = decode_label(i)
        topk.append({"label": lbl, "prob": float(probs[i])})

    return {"pred_label": int(pred_label) if isinstance(pred_label, (int, np.integer)) else pred_label,
            "topk": topk,
            "probs": probs.tolist()}

# simple debug endpoint that accepts a JSON window and returns computed features (no prediction)
@app.post("/debug_features")
def debug_features(win: RawWindow):
    try:
        feat = features_from_window(win.samples)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
    return {"features": feat, "feature_cols_expected": FEATURE_COLS}

from fastapi.staticfiles import StaticFiles
from fastapi.responses import RedirectResponse

# serve static files under /static — this will not intercept API paths
static_dir = Path(__file__).resolve().parent / "static"
if static_dir.exists():
    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

# optional: helpful root redirect so browser hitting "/" opens your UI
@app.get("/")
def index_redirect():
    # if you have an index.html at static/index.html, redirect there
    if static_dir.exists() and (static_dir / "index.html").exists():
        return RedirectResponse(url="/static/index.html")
    return {"status": "ok", "msg": "API root. Use /openapi or /gen_and_predict/{label}"}
