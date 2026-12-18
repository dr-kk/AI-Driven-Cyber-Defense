import sys
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import (
    OneHotEncoder, StandardScaler
)
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    roc_auc_score,
    brier_score_loss,
    log_loss,
    confusion_matrix
)

from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parent / "data" / "UNSW-NB15"
OUT = ROOT / "results" / "A3" / "UNSW"

OUT.mkdir(parents=True, exist_ok=True)

SEEDS = [42, 123, 2026]
TARGETS = [0.70, 0.80, 0.90]

train_file = next(
    DATA.rglob("*training-set.csv")
)

test_file = next(
    DATA.rglob("*testing-set.csv")
)

train = pd.read_csv(train_file)
test = pd.read_csv(test_file)

train.columns = train.columns.str.strip()
test.columns = test.columns.str.strip()

y = pd.to_numeric(
    train["label"], errors="raise"
).to_numpy(dtype=int)

yt = pd.to_numeric(
    test["label"], errors="raise"
).to_numpy(dtype=int)

assert set(np.unique(y)) == {0, 1}
assert set(np.unique(yt)) == {0, 1}

drop = ["id", "label", "attack_cat"]

X = train.drop(columns=drop, errors="ignore")
Xt = test.drop(columns=drop, errors="ignore")

assert list(X.columns) == list(Xt.columns)

numeric = X.select_dtypes(
    include=np.number
).columns.tolist()

categorical = [
    c for c in X.columns
    if c not in numeric
]

def make_preprocessor():

    return ColumnTransformer([
        ("num", Pipeline([
            ("imputer", SimpleImputer(
                strategy="median"
            )),
            ("scale", StandardScaler())
        ]), numeric),

        ("cat", Pipeline([
            ("imputer", SimpleImputer(
                strategy="most_frequent"
            )),
            ("onehot", OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False
            ))
        ]), categorical)
    ])

def ece(y, p, bins=15):

    groups = np.minimum(
        (p*bins).astype(int), bins-1
    )

    total = 0.0

    for b in range(bins):

        m = groups == b

        if m.any():
            total += (
                m.mean() *
                abs(y[m].mean()-p[m].mean())
            )

    return float(total)

def logit(p):

    p = np.clip(p, 1e-7, 1-1e-7)

    return np.log(
        p/(1-p)
    ).reshape(-1, 1)

def metrics(y, p):

    pred = (p >= 0.5).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y, pred, labels=[0, 1]
    ).ravel()

    return {
        "Accuracy_pct":
            100*accuracy_score(y, pred),
        "Macro_F1_pct":
            100*f1_score(
                y, pred, average="macro"
            ),
        "AUROC": roc_auc_score(y, p),
        "Brier": brier_score_loss(y, p),
        "NLL": log_loss(
            y, np.clip(p, 1e-15, 1-1e-15)
        ),
        "ECE": ece(y, p),
        "FP": int(fp),
        "FN": int(fn)
    }

def confidence(p):

    return np.maximum(p, 1-p)

def gate(p, q, tau, eta, delta):

    return (
        (confidence(p) >= tau) &
        (confidence(q) >= eta) &
        ((p >= 0.5) == (q >= 0.5)) &
        (np.abs(p-q) <= delta)
    )

def selective(y, pred, mask):

    n = int(mask.sum())

    fp = int(
        (mask & (y == 0) & (pred == 1)).sum()
    )

    fn = int(
        (mask & (y == 1) & (pred == 0)).sum()
    )

    return {
        "Accepted": n,
        "Deferred": len(y)-n,
        "Coverage_pct": 100*n/len(y),
        "Errors": fp+fn,
        "FP": fp,
        "FN": fn,
        "Risk_pct":
            100*(fp+fn)/n if n else np.nan,
        "Cost_FN10": fp+10*fn,
        "Cost_FN20": fp+20*fn
    }

def choose_policies(y, p, q):

    wrong = (p >= 0.5) != y
    candidates = []

    for tau in np.arange(0.50, 0.951, 0.05):
        for eta in np.arange(0.50, 0.951, 0.05):
            for delta in np.arange(
                0.05, 0.501, 0.05
            ):

                m = gate(
                    p, q, tau, eta, delta
                )

                n = int(m.sum())

                if n:
                    candidates.append({
                        "tau": float(tau),
                        "eta": float(eta),
                        "delta": float(delta),
                        "coverage": n/len(y),
                        "risk": wrong[m].mean(),
                        "accepted": n
                    })

    selected = {}

    for target in TARGETS:

        eligible = [
            c for c in candidates
            if c["coverage"] >= target
        ]

        if not eligible:
            selected[target] = None
            continue

        selected[target] = min(
            eligible,
            key=lambda c: (
                c["risk"], -c["coverage"]
            )
        )

    return selected

def top_k(score, k):

    order = np.lexsort((
        np.arange(len(score)), -score
    ))

    mask = np.zeros(len(score), dtype=bool)
    mask[order[:k]] = True

    return mask

metric_rows = []
gate_rows = []
policy_rows = []
weighted_test_predictions = []

# Common validation partition permits
# leakage-free calibration of the seed ensemble.

itr, iva = train_test_split(
    np.arange(len(y)),
    test_size=0.15,
    stratify=y,
    random_state=42
)

prep = make_preprocessor()

xtr = prep.fit_transform(
    X.iloc[itr]
).astype(np.float32)

xva = prep.transform(
    X.iloc[iva]
).astype(np.float32)

xte = prep.transform(
    Xt
).astype(np.float32)

ytr = y[itr]
yv = y[iva]

weighted_val_predictions = []

weight = (
    np.sum(ytr == 0) /
    np.sum(ytr == 1)
)

for seed in SEEDS:

    print("\nSEED:", seed, flush=True)

    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=16,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=seed,
        n_jobs=-1
    )

    rf.fit(xtr, ytr)

    qv = rf.predict_proba(xva)[:, 1]
    qt = rf.predict_proba(xte)[:, 1]

    for mode in ["Weighted", "Unweighted"]:

        start = time.perf_counter()

        model = XGBClassifier(
            n_estimators=500,
            max_depth=8,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            tree_method="hist",
            scale_pos_weight=(
                weight
                if mode == "Weighted"
                else 1.0
            ),
            random_state=seed,
            n_jobs=-1
        )

        model.fit(xtr, ytr)

        pv = model.predict_proba(xva)[:, 1]
        pt = model.predict_proba(xte)[:, 1]

        elapsed = time.perf_counter()-start

        platt = LogisticRegression(
            max_iter=1000
        ).fit(logit(pv), yv)

        iso = IsotonicRegression(
            out_of_bounds="clip"
        ).fit(pv, yv)

        variants = {
            "Raw": pt,
            "Platt": platt.predict_proba(
                logit(pt)
            )[:, 1],
            "Isotonic": iso.predict(pt)
        }

        for cal, prob in variants.items():

            row = {
                "Seed": seed,
                "Weighting": mode,
                "Calibration": cal,
                **metrics(yt, prob)
            }

            metric_rows.append(row)

            print(row, flush=True)

        print(
            "Fit and prediction seconds:",
            round(elapsed, 2),
            flush=True
        )

        if mode != "Weighted":
            continue

        weighted_val_predictions.append(pv)
        weighted_test_predictions.append(pt)

        np.savez_compressed(
            OUT/f"predictions_seed{seed}.npz",
            validation_indices=iva,
            validation_y=yv,
            test_y=yt,
            primary_val=pv,
            primary_test=pt,
            secondary_val=qv,
            secondary_test=qt
        )

        policies = choose_policies(yv, pv, qv)

        pred = (pt >= 0.5).astype(int)

        sv = {
            "Primary": confidence(pv),
            "Secondary": confidence(qv),
            "MeanEnsemble":
                confidence((pv+qv)/2),
            "MinConfidence":
                np.minimum(
                    confidence(pv),
                    confidence(qv)
                )
        }

        st = {
            "Primary": confidence(pt),
            "Secondary": confidence(qt),
            "MeanEnsemble":
                confidence((pt+qt)/2),
            "MinConfidence":
                np.minimum(
                    confidence(pt),
                    confidence(qt)
                )
        }

        for target, pol in policies.items():

            if pol is None:

                print(
                    "Infeasible target:", target
                )
                continue

            policy_rows.append({
                "Seed": seed,
                "Target": target,
                **pol
            })

            vm = gate(
                pv, qv,
                pol["tau"],
                pol["eta"],
                pol["delta"]
            )

            tm = gate(
                pt, qt,
                pol["tau"],
                pol["eta"],
                pol["delta"]
            )

            kv = int(vm.sum())
            kt = int(tm.sum())

            for protocol in [
                "Matched",
                "Frozen"
            ]:

                gate_rows.append({
                    "Seed": seed,
                    "Target": target,
                    "Protocol": protocol,
                    "Method": "Proposed",
                    **selective(yt, pred, tm)
                })

                for name in sv:

                    if protocol == "Matched":

                        mask = top_k(
                            st[name], kt
                        )

                    else:

                        threshold = np.sort(
                            sv[name]
                        )[::-1][kv-1]

                        mask = (
                            st[name] >= threshold
                        )

                    gate_rows.append({
                        "Seed": seed,
                        "Target": target,
                        "Protocol": protocol,
                        "Method": name,
                        **selective(
                            yt, pred, mask
                        )
                    })

    pd.DataFrame(metric_rows).to_csv(
        OUT/"A3_detector_calibration.csv",
        index=False
    )

    pd.DataFrame(gate_rows).to_csv(
        OUT/"A3_seed_gate_results.csv",
        index=False
    )

    pd.DataFrame(policy_rows).to_csv(
        OUT/"A3_validation_policies.csv",
        index=False
    )

# Seed ensemble: three independently
# initialized weighted XGBoost models,
# common training and validation partitions.

ev = np.mean(
    weighted_val_predictions, axis=0
)

et = np.mean(
    weighted_test_predictions, axis=0
)

stdv = np.std(
    weighted_val_predictions, axis=0
)

stdt = np.std(
    weighted_test_predictions, axis=0
)

epred = (et >= 0.5).astype(int)

primary = (
    weighted_test_predictions[0] >= 0.5
).astype(int)

ensemble_rows = []

ensemble_scores = {
    "SeedEnsembleConfidence":
        (confidence(ev), confidence(et)),
    "SeedEnsembleAgreement":
        (-stdv, -stdt)
}

for target in TARGETS:

    for name, (vscore, tscore) \
            in ensemble_scores.items():

        k = int(np.ceil(
            target*len(yv)
        ))

        threshold = np.sort(
            vscore
        )[::-1][k-1]

        mask = tscore >= threshold

        for label_mode, pred in [
            ("NativeEnsemble", epred),
            ("PrimarySeed42", primary)
        ]:

            ensemble_rows.append({
                "Target": target,
                "Method": name,
                "Label_mode": label_mode,
                **selective(yt, pred, mask)
            })

ensemble_df = pd.DataFrame(ensemble_rows)

ensemble_df.to_csv(
    OUT/"A3_seed_ensemble.csv",
    index=False
)

np.savez_compressed(
    OUT/"seed_ensemble_predictions.npz",
    validation_y=yv,
    test_y=yt,
    validation_probabilities=ev,
    test_probabilities=et,
    validation_disagreement=stdv,
    test_disagreement=stdt
)

m = pd.DataFrame(metric_rows)
g = pd.DataFrame(gate_rows)

ms = m.groupby(
    ["Weighting", "Calibration"]
)[[
    "Accuracy_pct",
    "Macro_F1_pct",
    "AUROC",
    "Brier", "NLL", "ECE"
]].agg(["mean", "std"])

gs = g.groupby(
    ["Target", "Protocol", "Method"]
)[[
    "Coverage_pct", "Risk_pct",
    "Errors", "FP", "FN",
    "Cost_FN10", "Cost_FN20"
]].agg(["mean", "std"])

ms.to_csv(
    OUT/"A3_calibration_mean_std.csv"
)

gs.to_csv(
    OUT/"A3_gate_mean_std.csv"
)

print("\nTABLE A8: THREE-SEED CALIBRATION")
print(ms.round(6).to_string())

print("\nTABLE A9: MATCHED-COVERAGE ROBUSTNESS")

print(
    g[g.Protocol == "Matched"]
    .groupby(["Target", "Method"])[[
        "Coverage_pct", "Risk_pct",
        "Errors", "FP", "FN"
    ]]
    .mean().round(5).to_string()
)

print("\nTABLE A10: SEED ENSEMBLE")
print(ensemble_df.round(5).to_string(
    index=False
))

print("\nSEED ENSEMBLE CLASSIFICATION")
print(metrics(yt, et))

summary = {
    "seeds": SEEDS,
    "split_seed": 42,
    "train_samples": len(ytr),
    "validation_samples": len(yv),
    "test_samples": len(yt),
    "common_validation_partition": True,
    "threshold_selection": "validation only",
    "independent_test_replication": False,
    "ensemble_type":
        "three stochastic XGBoost models"
}

(OUT/"A3_summary.json").write_text(
    json.dumps(summary, indent=2),
    encoding="utf-8"
)

print("\nA3.2 UNSW ROBUSTNESS COMPLETE")

