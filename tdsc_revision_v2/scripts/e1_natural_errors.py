import sys
import json
import time
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from e1_unsw_nb15_v2 import (
    load_data, prepare, split_data,
    transform, metrics, seed_all
)

SEED = 42
TAU = 0.80

DATA = ROOT / "data" / "UNSW-NB15"
OUT = ROOT / "tdsc_revision_v2" / "results" / "E1"
OUT.mkdir(parents=True, exist_ok=True)

seed_all(SEED)

print("E1: NATURAL IDS ERROR ANALYSIS", flush=True)
print("Loading UNSW-NB15...", flush=True)

df, official = load_data(DATA)
assert official, "Official split files required"

X, y, sp = prepare(df)

tr, va, te = split_data(
    X, y, sp, "official", SEED
)

raw_val = va[0].reset_index(drop=True).copy()
raw_test = te[0].reset_index(drop=True).copy()

tr, va, te = transform(tr, va, te)

Xtr, ytr = tr
Xva, yva = va
Xte, yte = te

print("Train:", Xtr.shape, flush=True)
print("Validation:", Xva.shape, flush=True)
print("Test:", Xte.shape, flush=True)

assert len(yte) == 82332

n0 = max(int((ytr == 0).sum()), 1)
n1 = max(int((ytr == 1).sum()), 1)

model = XGBClassifier(
    n_estimators=500,
    max_depth=8,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    eval_metric="logloss",
    tree_method="hist",
    scale_pos_weight=n0/n1,
    random_state=SEED,
    n_jobs=-1
)

print("Training XGBoost...", flush=True)

start = time.perf_counter()
model.fit(Xtr, ytr)
train_seconds = time.perf_counter() - start

def export_predictions(features, labels, raw, split):
    prob = model.predict_proba(features)[:, 1]
    pred = (prob >= 0.5).astype(int)
    conf = np.maximum(prob, 1-prob)

    outcome = np.select(
        [
            (labels == 1) & (pred == 1),
            (labels == 0) & (pred == 0),
            (labels == 0) & (pred == 1),
            (labels == 1) & (pred == 0)
        ],
        ["TP", "TN", "FP", "FN"],
        default="UNKNOWN"
    )

    result = pd.DataFrame({
        "sample_id": [
            f"UNSW_{split}_{i:06d}"
            for i in range(len(labels))
        ],
        "y_true": labels,
        "y_pred": pred,
        "p_attack": prob,
        "confidence": conf,
        "outcome": outcome,
        "correct": labels == pred,
        "high_confidence": conf >= TAU
    })

    result.to_csv(
        OUT / f"{split}_predictions.csv",
        index=False
    )

    evidence = raw.copy()
    evidence.insert(0, "sample_id", result.sample_id)

    evidence.to_csv(
        OUT / f"{split}_evidence.csv",
        index=False
    )

    return result

val = export_predictions(
    Xva, yva, raw_val, "validation"
)

test = export_predictions(
    Xte, yte, raw_test, "test"
)

errors = test.loc[~test.correct].copy()

hc_errors = errors.loc[
    errors.high_confidence
].copy()

errors.to_csv(
    OUT / "natural_errors.csv",
    index=False
)

hc_errors.to_csv(
    OUT / "high_confidence_errors.csv",
    index=False
)

summary = metrics(
    yte,
    test.y_pred.to_numpy(),
    test.p_attack.to_numpy()
)

summary.update({
    "dataset": "UNSW-NB15",
    "model": "XGBoost",
    "seed": SEED,
    "split": "official",
    "confidence_threshold": TAU,
    "train_samples": len(ytr),
    "validation_samples": len(yva),
    "test_samples": len(yte),
    "training_seconds": train_seconds,
    "natural_errors": len(errors),
    "high_confidence_errors": len(hc_errors),
    "high_confidence_FP": int(
        (hc_errors.outcome == "FP").sum()
    ),
    "high_confidence_FN": int(
        (hc_errors.outcome == "FN").sum()
    ),
    "high_confidence_coverage": float(
        test.high_confidence.mean()
    ),
    "high_confidence_error_rate": float(
        hc_errors.shape[0] /
        max(int(test.high_confidence.sum()), 1)
    ),
    "dataset_sha256": {
        f.name: hashlib.sha256(
            f.read_bytes()
        ).hexdigest()
        for f in sorted(DATA.glob("*.csv"))
    }
})

model.save_model(str(OUT / "xgb_model.json"))

with open(OUT / "e1_summary.json", "w") as f:
    json.dump(summary, f, indent=2)

print("\nE1 RESULTS", flush=True)
print(json.dumps(summary, indent=2))

print("\nNATURAL ERROR DISTRIBUTION")
print(errors.outcome.value_counts())

print("\nHIGH-CONFIDENCE ERROR DISTRIBUTION")
print(hc_errors.outcome.value_counts())

print("\nE1 COMPLETE")
print("Results:", OUT)
