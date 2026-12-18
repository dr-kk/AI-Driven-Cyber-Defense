import ast
import gc
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score,
    brier_score_loss, log_loss, confusion_matrix
)
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parent / "data" / "CICIDS2017"
OUT = ROOT / "results" / "A3" / "CICIDS2017"

OUT.mkdir(parents=True, exist_ok=True)

TARGETS = [0.70, 0.80, 0.90]

# Reuse only function definitions.
# Do not rerun UNSW experiments.

source = ROOT / "scripts" / "a3_unsw_robustness.py"

tree = ast.parse(
    source.read_text(encoding="utf-8-sig")
)

names = {
    "ece", "metrics", "confidence", "gate",
    "selective", "choose_policies", "top_k"
}

functions = [
    node for node in tree.body
    if isinstance(node, ast.FunctionDef)
    and node.name in names
]

assert len(functions) == len(names)

exec(compile(
    ast.Module(body=functions, type_ignores=[]),
    str(source), "exec"
))

split_days = {
    "train": ["monday", "tuesday", "wednesday"],
    "validation": ["thursday"],
    "test": ["friday"]
}

expected = {
    "train": 1668530,
    "validation": 458968,
    "test": 703245
}

allowed_labels = {
    "BENIGN", "DDoS", "PortScan", "Bot",
    "FTP-Patator", "SSH-Patator",
    "DoS slowloris", "DoS Slowhttptest",
    "DoS Hulk", "DoS GoldenEye",
    "Heartbleed", "Infiltration",
    "Web Attack ï¿½ Brute Force",
    "Web Attack ï¿½ XSS",
    "Web Attack ï¿½ Sql Injection"
}

files = sorted(DATA.rglob("*.csv"))
assert len(files) == 8

feature_names = None

def load_split(split):

    global feature_names

    xs, ys, groups, labels = [], [], [], []

    for fp in files:

        day = fp.name.split("-")[0].lower()

        if day not in split_days[split]:
            continue

        print("Loading:", fp.name, flush=True)

        for df in pd.read_csv(
            fp,
            chunksize=100000,
            encoding="latin1",
            low_memory=False
        ):

            df.columns = df.columns.str.strip()

            label_col = next(
                c for c in df.columns
                if c.lower() == "label"
            )

            lab = df[label_col].astype(str).str.strip()

            unknown = set(lab.unique()) - allowed_labels

            assert not unknown, (
                f"Unexpected labels: {unknown}"
            )

            features = df.drop(columns=[label_col])

            if feature_names is None:
                feature_names = features.columns.tolist()

            assert feature_names == features.columns.tolist()

            x = features.apply(
                pd.to_numeric, errors="coerce"
            ).to_numpy(dtype=np.float32)

            x[~np.isfinite(x)] = np.nan

            y = (lab != "BENIGN").to_numpy(
                dtype=np.int8
            )

            xs.append(x)
            ys.append(y)

            groups.extend([fp.name] * len(y))
            labels.extend(lab.tolist())

    X = np.concatenate(xs)
    y = np.concatenate(ys)

    assert len(y) == expected[split]

    del xs, ys
    gc.collect()

    return X, y, np.asarray(groups), np.asarray(labels)

xtr, ytr, _, _ = load_split("train")
xva, yva, _, _ = load_split("validation")
xte, yte, test_groups, test_labels = load_split("test")

# Training-only feature filtering.

keep = []

for j in range(xtr.shape[1]):

    values = xtr[:, j]
    finite = values[np.isfinite(values)]

    if len(finite) > 1 and finite.min() != finite.max():
        keep.append(j)

selected_features = [feature_names[j] for j in keep]

xtr = xtr[:, keep]
xva = xva[:, keep]
xte = xte[:, keep]

imputer = SimpleImputer(
    strategy="median",
    copy=False
)

xtr = imputer.fit_transform(xtr).astype(np.float32)
xva = imputer.transform(xva).astype(np.float32)
xte = imputer.transform(xte).astype(np.float32)

print("\nFINAL FEATURES:", len(keep), flush=True)

weight = float(
    np.sum(ytr == 0) / np.sum(ytr == 1)
)

print("Training XGBoost...", flush=True)

start = time.perf_counter()

primary = XGBClassifier(
    n_estimators=500,
    max_depth=8,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    eval_metric="logloss",
    tree_method="hist",
    scale_pos_weight=weight,
    random_state=42,
    n_jobs=-1
)

primary.fit(xtr, ytr)

pv = primary.predict_proba(xva)[:, 1]
pt = primary.predict_proba(xte)[:, 1]

primary.save_model(OUT / "xgb_model.json")

print(
    "XGB seconds:",
    time.perf_counter()-start,
    flush=True
)

print("Training Random Forest...", flush=True)

start = time.perf_counter()

secondary = RandomForestClassifier(
    n_estimators=200,
    max_depth=16,
    min_samples_leaf=5,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

secondary.fit(xtr, ytr)

qv = secondary.predict_proba(xva)[:, 1]
qt = secondary.predict_proba(xte)[:, 1]

print(
    "RF seconds:",
    time.perf_counter()-start,
    flush=True
)

del xtr, xva, xte
gc.collect()

# Preserve held-out predictions.

np.savez_compressed(
    OUT / "temporal_predictions.npz",
    validation_y=yva,
    test_y=yte,
    primary_val=pv,
    primary_test=pt,
    secondary_val=qv,
    secondary_test=qt,
    test_groups=test_groups,
    test_labels=test_labels
)

detector_rows = []

for split, y, p, q in [
    ("Validation", yva, pv, qv),
    ("Test", yte, pt, qt)
]:

    for name, prob in [
        ("XGBoost", p),
        ("RandomForest", q),
        ("MeanEnsemble", (p+q)/2)
    ]:

        detector_rows.append({
            "Split": split,
            "Method": name,
            **metrics(y, prob)
        })

detectors = pd.DataFrame(detector_rows)

detectors.to_csv(
    OUT / "A3_CIC_detector_metrics.csv",
    index=False
)

# Select all policies using Thursday only.

policies = choose_policies(yva, pv, qv)

policy_rows = []
rows = []

pred = (pt >= 0.5).astype(int)

sv = {
    "Primary": confidence(pv),
    "Secondary": confidence(qv),
    "MeanEnsemble": confidence((pv+qv)/2),
    "MinConfidence": np.minimum(
        confidence(pv), confidence(qv)
    )
}

st = {
    "Primary": confidence(pt),
    "Secondary": confidence(qt),
    "MeanEnsemble": confidence((pt+qt)/2),
    "MinConfidence": np.minimum(
        confidence(pt), confidence(qt)
    )
}

for target, pol in policies.items():

    if pol is None:

        print("INFEASIBLE TARGET:", target)

        policy_rows.append({
            "Target": target,
            "Status": "Infeasible"
        })

        continue

    policy_rows.append({
        "Target": target,
        "Status": "Selected",
        **pol
    })

    vm = gate(
        pv, qv,
        pol["tau"], pol["eta"], pol["delta"]
    )

    tm = gate(
        pt, qt,
        pol["tau"], pol["eta"], pol["delta"]
    )

    kv = int(vm.sum())
    kt = int(tm.sum())

    for protocol in ["Matched", "Frozen"]:

        rows.append({
            "Target": target,
            "Protocol": protocol,
            "Method": "Proposed",
            **selective(yte, pred, tm)
        })

        for name in sv:

            if protocol == "Matched":

                mask = top_k(st[name], kt)

            else:

                threshold = np.sort(
                    sv[name]
                )[::-1][kv-1]

                mask = st[name] >= threshold

            rows.append({
                "Target": target,
                "Protocol": protocol,
                "Method": name,
                **selective(yte, pred, mask)
            })

    # Save paired acceptance masks for
    # subsequent statistical analysis.

    np.savez_compressed(
        OUT / f"audit_target_{int(target*100)}.npz",
        proposed=tm,
        primary=top_k(st["Primary"], kt),
        secondary=top_k(st["Secondary"], kt),
        mean_ensemble=top_k(st["MeanEnsemble"], kt),
        min_confidence=top_k(st["MinConfidence"], kt)
    )

results = pd.DataFrame(rows)

results.to_csv(
    OUT / "A3_CIC_selective_results.csv",
    index=False
)

pd.DataFrame(policy_rows).to_csv(
    OUT / "A3_CIC_validation_policies.csv",
    index=False
)

# Friday attack-category performance.

attack_rows = []

for label in np.unique(test_labels):

    mask = test_labels == label

    for name, prob in [
        ("XGBoost", pt),
        ("RandomForest", qt),
        ("MeanEnsemble", (pt+qt)/2)
    ]:

        yp = (prob[mask] >= 0.5).astype(int)

        attack_rows.append({
            "Label": label,
            "Method": name,
            "Samples": int(mask.sum()),
            "Correct": int(
                (yp == yte[mask]).sum()
            ),
            "Correct_pct": float(
                100*np.mean(yp == yte[mask])
            )
        })

attack_df = pd.DataFrame(attack_rows)

attack_df.to_csv(
    OUT / "A3_CIC_attackwise.csv",
    index=False
)

summary = {
    "dataset": "CICIDS2017",
    "split": split_days,
    "seed": 42,
    "samples": expected,
    "features": selected_features,
    "policy_selection": "Thursday only",
    "test": "Friday",
    "class_weight": weight,
    "llm_inference": False
}

(OUT / "A3_CIC_summary.json").write_text(
    json.dumps(summary, indent=2),
    encoding="utf-8"
)

print("\nTABLE A11: TEMPORAL DETECTOR PERFORMANCE")
print(detectors.round(6).to_string(index=False))

print("\nTABLE A12: VALIDATION-SELECTED POLICIES")
print(pd.DataFrame(policy_rows).to_string(index=False))

print("\nTABLE A13: TEMPORAL SELECTIVE PERFORMANCE")
print(results.round(6).to_string(index=False))

print("\nTABLE A14: ATTACK-WISE PERFORMANCE")
print(attack_df.round(6).to_string(index=False))

print("\nA3.3 CICIDS2017 TEMPORAL EVALUATION COMPLETE")

