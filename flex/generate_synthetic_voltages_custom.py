#!/usr/bin/env python3
"""
generate_synthetic_voltages_custom.py

Generates a synthetic voltage dataset for 10 gestures (5 flex sensors + simple IMU).
Mapping and messages taken from user input (thumb..pinky order).

Outputs:
 - data/raw/synthetic_session.csv
 - data/processed/synthetic_windows.csv
 - data/gesture_mapping.json
 - data/synthetic_meta.json

Run: python generate_synthetic_voltages_custom.py
"""

import os
import time
import json
import random
import math
from pathlib import Path
import numpy as np
import pandas as pd

# ---------------------------
# CONFIG - tweak as needed
# ---------------------------
CONFIG = {
    "out_dir": "data",
    "include_imu": True,
    "sampling_hz": 100,                   # samples per second
    "samples_per_gesture_min": 150,       # sequences per gesture (min)
    "samples_per_gesture_max": 250,       # sequences per gesture (max)
    "min_duration_s": 0.6,
    "max_duration_s": 1.2,
    # flex sensor voltages (typical)
    "flex_extended_v": 0.5,               # voltage when finger straight
    "flex_bent_v": 2.7,                   # voltage when finger bent
    "adc_v_ref": 3.3,
    "adc_bits": 12,                       # set to None to keep voltages; otherwise outputs integer ADC counts
    "noise_std_v": 0.02,                  # gaussian noise (volts)
    "subject_count": 6,
    "subject_calib_std": 0.07,            # per-subject offset (volts)
    "imu_accz_neutral": 1.65,
    "imu_gyrz_neutral": 0.0,
    "imu_noise_std": 0.02,
    "window_ms": 500,
    "window_step_ms": 250,
    "seed": 2025
}

np.random.seed(CONFIG["seed"])
random.seed(CONFIG["seed"])

OUT_DIR = Path(CONFIG["out_dir"])
RAW_DIR = OUT_DIR / "raw"
PROC_DIR = OUT_DIR / "processed"
RAW_DIR.mkdir(parents=True, exist_ok=True)
PROC_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------
# Gesture mapping (user provided)
# thumb,index,middle,ring,pinky  -> 1 = bent, 0 = straight
# ---------------------------
GESTURE_MAP = {
    1: {"pattern": [0,1,1,1,0], "message": "call"},
    2: {"pattern": [0,0,1,1,1], "message": "emergency"},
    3: {"pattern": [1,0,1,1,1], "message": "food"},
    4: {"pattern": [1,1,0,0,0], "message": "medicine"},
    5: {"pattern": [1,1,1,1,1], "message": "no"},
    6: {"pattern": [1,0,0,0,0], "message": "sleep"},
    7: {"pattern": [0,0,0,0,0], "message": "stop"},
    8: {"pattern": [1,1,1,1,0], "message": "washroom"},
    9: {"pattern": [1,0,0,1,1], "message": "water"},
    10:{"pattern": [0,1,1,1,1], "message": "yes"}
}

# Save mapping file
with open(OUT_DIR / "gesture_mapping.json", "w") as f:
    json.dump(GESTURE_MAP, f, indent=2)

# ---------------------------
# Synth functions
# ---------------------------
def synth_gesture_series(pattern, duration_s, fs, subject_id):
    """
    Simulate a single time-series for one gesture.
    pattern: list of 5 ints (0/1)
    duration_s: seconds
    fs: sampling rate
    returns: dict with arrays for ts_ms, flex (n,5), accz, gyrz
    """
    n = max(4, int(duration_s * fs))
    t = np.linspace(0, duration_s, n)
    ts_ms = (t * 1000).astype(int)

    subj_offset = np.random.normal(0.0, CONFIG["subject_calib_std"], size=(5,))

    # transition param
    speed = np.random.uniform(0.12, 0.45)
    center = np.random.uniform(0.25, 0.55) * duration_s

    flex_signals = np.zeros((n,5), dtype=float)
    for i in range(5):
        target = CONFIG["flex_bent_v"] if pattern[i] == 1 else CONFIG["flex_extended_v"]
        base = CONFIG["flex_extended_v"]
        k = 10.0 / (speed * duration_s + 1e-6)
        finger_k = k * np.random.uniform(0.8, 1.25)
        center_i = center + np.random.normal(0.0, 0.05*duration_s)
        sig = 1.0 / (1.0 + np.exp(-finger_k*(t - center_i)))
        flex = base + (target - base) * sig
        flex = flex + subj_offset[i]
        # drift + noise
        drift = 0.01 * np.sin(2*math.pi * np.random.uniform(0.08,0.5) * t)
        flex = flex + drift + np.random.normal(0.0, CONFIG["noise_std_v"], size=flex.shape)
        flex = np.clip(flex, 0.0, CONFIG["adc_v_ref"])
        flex_signals[:,i] = flex

    # IMU coarse simulation
    accz = np.ones(n) * CONFIG["imu_accz_neutral"]
    gyrz = np.zeros(n) + CONFIG["imu_gyrz_neutral"]
    if sum(pattern) > 2:  # more bent fingers -> slight tilt
        acc_offset = (sum(pattern) - 2.5) * 0.025
    else:
        acc_offset = (sum(pattern) - 2.5) * 0.02
    accz = accz + acc_offset * (1.0/(1.0 + np.exp(-6.0*(t - center))))
    accz = accz + np.random.normal(0.0, CONFIG["imu_noise_std"], size=n)
    gyrz = gyrz + np.random.normal(0.0, CONFIG["imu_noise_std"]/2.0, size=n)

    return {
        "ts_ms": ts_ms,
        "flex": flex_signals,
        "accz": accz,
        "gyrz": gyrz
    }

def volts_to_adc_counts(volts, bits, vref):
    maxv = (2**bits - 1)
    counts = np.round((volts / vref) * maxv).astype(int)
    counts = np.clip(counts, 0, int(maxv))
    return counts

# ---------------------------
# Generate dataset
# ---------------------------
def generate_dataset():
    rows = []
    window_rows = []
    fs = CONFIG["sampling_hz"]
    w_ms = CONFIG["window_ms"]
    step_ms = CONFIG["window_step_ms"]
    session_id = int(time.time())
    sample_counter = 0

    for subj in range(1, CONFIG["subject_count"]+1):
        for g_idx, ginfo in GESTURE_MAP.items():
            pattern = ginfo["pattern"]
            message = ginfo["message"]
            n_samples = random.randint(CONFIG["samples_per_gesture_min"], CONFIG["samples_per_gesture_max"])
            for s in range(n_samples):
                dur = random.uniform(CONFIG["min_duration_s"], CONFIG["max_duration_s"])
                seq = synth_gesture_series(pattern, dur, fs, subj)
                # base timestamp unique-ish
                ts0 = int(time.time()*1000) + sample_counter * 7
                seq_ts = [ts0 + int(x) for x in seq["ts_ms"]]
                npts = len(seq_ts)
                for i in range(npts):
                    flex_vs = seq["flex"][i,:]
                    if CONFIG["adc_bits"] is not None:
                        flex_vals = volts_to_adc_counts(flex_vs, CONFIG["adc_bits"], CONFIG["adc_v_ref"])
                    else:
                        flex_vals = flex_vs
                    row = {
                        "ts_ms": seq_ts[i],
                        "flex0": float(flex_vals[0]) if CONFIG["adc_bits"] is None else int(flex_vals[0]),
                        "flex1": float(flex_vals[1]) if CONFIG["adc_bits"] is None else int(flex_vals[1]),
                        "flex2": float(flex_vals[2]) if CONFIG["adc_bits"] is None else int(flex_vals[2]),
                        "flex3": float(flex_vals[3]) if CONFIG["adc_bits"] is None else int(flex_vals[3]),
                        "flex4": float(flex_vals[4]) if CONFIG["adc_bits"] is None else int(flex_vals[4]),
                        "accz": float(seq["accz"][i]),
                        "gyrz": float(seq["gyrz"][i]),
                        "cam_label": g_idx,
                        "gesture_label": g_idx,
                        "message": message,
                        "subject_id": subj,
                        "session_id": session_id
                    }
                    rows.append(row)

                # windowing for features
                start_idx = 0
                while start_idx < npts:
                    t_start = seq_ts[start_idx]
                    t_end = t_start + w_ms
                    inds = [i for i,tt in enumerate(seq_ts) if tt >= t_start and tt < t_end]
                    if len(inds) >= 3:
                        seg = seq["flex"][inds,:]  # volts
                        seg_acc = seq["accz"][inds]
                        seg_gyr = seq["gyrz"][inds]
                        feat = {
                            "label": g_idx,
                            "message": message,
                            "start_ts": t_start,
                            "end_ts": seq_ts[inds[-1]],
                            "subject_id": subj,
                            "session_id": session_id
                        }
                        for f in range(5):
                            x = seg[:,f]
                            feat[f"mean_f{f}"] = float(np.mean(x))
                            feat[f"std_f{f}"] = float(np.std(x))
                            feat[f"min_f{f}"] = float(np.min(x))
                            feat[f"max_f{f}"] = float(np.max(x))
                        feat["mean_accz"] = float(np.mean(seg_acc))
                        feat["std_accz"] = float(np.std(seg_acc))
                        feat["mean_gyrz"] = float(np.mean(seg_gyr))
                        feat["std_gyrz"] = float(np.std(seg_gyr))
                        window_rows.append(feat)
                    # advance by step_ms
                    next_t = t_start + step_ms
                    next_idx = None
                    for i,tt in enumerate(seq_ts):
                        if tt >= next_t:
                            next_idx = i
                            break
                    if next_idx is None:
                        break
                    start_idx = next_idx

                sample_counter += 1

    # Save raw CSV
    raw_df = pd.DataFrame(rows)
    raw_file = RAW_DIR / "synthetic_session.csv"
    raw_df.to_csv(raw_file, index=False)
    print(f"Wrote raw samples to {raw_file} ({len(raw_df)} rows)")

    # Save processed windows CSV
    win_df = pd.DataFrame(window_rows)
    win_file = PROC_DIR / "synthetic_windows.csv"
    win_df.to_csv(win_file, index=False)
    print(f"Wrote processed windows to {win_file} ({len(win_df)} rows)")

    # Save metadata
    meta = {
        "config": CONFIG,
        "generated_at": int(time.time()),
        "raw_rows": len(raw_df),
        "window_rows": len(win_df),
        "gesture_map_count": len(GESTURE_MAP)
    }
    with open(OUT_DIR / "synthetic_meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    print(f"Wrote metadata to {OUT_DIR / 'synthetic_meta.json'}")

if __name__ == "__main__":
    print("CONFIG:")
    print(json.dumps(CONFIG, indent=2))
    print("Gesture mapping:")
    for k,v in GESTURE_MAP.items():
        print(k, v["pattern"], "->", v["message"])
    generate_dataset()
    print("Done.")
