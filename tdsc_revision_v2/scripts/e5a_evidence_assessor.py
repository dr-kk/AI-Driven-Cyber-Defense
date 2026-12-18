from pathlib import Path
import json
import time
import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score
)

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parent
DATA = PROJECT / "data" / "UNSW-NB15"
E1 = ROOT / "results" / "E1"
OUT = ROOT / "results" / "E5A"
OUT.mkdir(parents=True, exist_ok=True)

SEED = 42

train = pd.read_csv(
    next(DATA.rglob("*training-set*.csv"))
)

train.columns = train.columns.str.strip()

y = pd.to_numeric(train["label"], errors="raise")
assert set(y.unique()) == {0, 1}

X = train.drop(
    columns=["id", "label", "attack_cat"],
    errors="ignore"
)

Xtr, Xva, ytr, yva = train_test_split(
    X, y,
    test_size=0.15,
    stratify=y,
    random_state=SEED
)

numeric = Xtr.select_dtypes(
    include=np.number
).columns.tolist()

categorical = [
    c for c in Xtr.columns if c not in numeric
]

preprocessor = ColumnTransformer([
    ("num",
     SimpleImputer(strategy="median"),
     numeric),
    ("cat",
     Pipeline([
         ("impute", SimpleImputer(
             strategy="most_frequent")),
         ("encode", OneHotEncoder(
             handle_unknown="ignore"))
     ]),
     categorical)
])

model = Pipeline([
    ("preprocess", preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=200,
        max_depth=16,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=SEED,
        n_jobs=-1
    ))
])

print("Training independent evidence assessor...")
start = time.perf_counter()

model.fit(Xtr, ytr)

training_seconds = time.perf_counter() - start

joblib.dump(model, OUT / "evidence_assessor.joblib")

summary = {}

for split in ["validation", "test"]:

    evidence = pd.read_csv(
        E1 / f"{split}_evidence.csv"
    )

    detector = pd.read_csv(
        E1 / f"{split}_predictions.csv"
    )

    df = detector.merge(
        evidence,
        on="sample_id",
        validate="one_to_one"
    )

    assert len(df) == len(detector)
    assert len(df) == len(evidence)

    if split == "validation":
        assert np.array_equal(
            df.y_true.to_numpy(),
            yva.to_numpy()
        )

    features = df[Xtr.columns]

    pe = model.predict_proba(features)[:, 1]
    pd_ = df.p_attack.to_numpy()

    ye = (pe >= 0.5).astype(int)
    yd = df.y_pred.to_numpy()
    yt = df.y_true.to_numpy()

    result = df[[
        "sample_id", "y_true",
        "y_pred", "p_attack",
        "confidence", "outcome"
    ]].copy()

    result["evidence_probability"] = pe
    result["evidence_prediction"] = ye

    result["evidence_confidence"] = np.maximum(
        pe, 1 - pe
    )

    result["probability_conflict"] = np.abs(
        pd_ - pe
    )

    result["decision_conflict"] = yd != ye

    result["detector_correct"] = yd == yt
    result["evidence_correct"] = ye == yt

    result.to_csv(
        OUT / f"{split}_conflict_predictions.csv",
        index=False
    )

    wrong = yd != yt
    right = yd == yt
    conflict = yd != ye

    summary[split] = {
        "cases": len(result),
        "detector_accuracy": float(
            accuracy_score(yt, yd)),
        "evidence_accuracy": float(
            accuracy_score(yt, ye)),
        "evidence_macro_f1": float(
            f1_score(yt, ye, average="macro")),
        "evidence_auroc": float(
            roc_auc_score(yt, pe)),
        "decision_conflicts": int(conflict.sum()),
        "conflict_rate": float(conflict.mean()),
        "detector_errors": int(wrong.sum()),
        "detector_errors_flagged": int(
            (wrong & conflict).sum()),
        "error_detection_recall": float(
            conflict[wrong].mean()),
        "correct_detector_cases_flagged": int(
            (right & conflict).sum()),
        "false_conflict_rate": float(
            conflict[right].mean()),
        "conflict_precision": float(
            wrong[conflict].mean()
        ) if conflict.any() else None
    }

summary["training_seconds"] = training_seconds

with open(OUT / "e5a_summary.json", "w") as f:
    json.dump(summary, f, indent=2)

print(json.dumps(summary, indent=2))
print("\nE5-A COMPLETE")
