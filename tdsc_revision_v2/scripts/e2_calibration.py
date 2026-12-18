import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import brier_score_loss, log_loss

ROOT = Path(__file__).resolve().parents[1]
E1 = ROOT / "results" / "E1"
OUT = ROOT / "results" / "E2"
OUT.mkdir(parents=True, exist_ok=True)

val = pd.read_csv(E1 / "validation_predictions.csv")
test = pd.read_csv(E1 / "test_predictions.csv")

yv = val.y_true.to_numpy()
yt = test.y_true.to_numpy()

pv = val.p_attack.to_numpy()
pt = test.p_attack.to_numpy()

def logits(p):
    p = np.clip(p, 1e-7, 1-1e-7)
    return np.log(p/(1-p)).reshape(-1,1)

platt = LogisticRegression(
    max_iter=1000,
    random_state=42
)
platt.fit(logits(pv), yv)

iso = IsotonicRegression(
    out_of_bounds="clip"
)
iso.fit(pv, yv)

methods = {
    "Uncalibrated": pt,
    "Platt": platt.predict_proba(logits(pt))[:,1],
    "Isotonic": iso.predict(pt)
}

def ece(y, p, bins=15):
    edges = np.linspace(0,1,bins+1)
    total = 0.0
    for i in range(bins):
        mask = (p >= edges[i]) & (
            (p < edges[i+1]) if i < bins-1
            else (p <= edges[i+1])
        )
        if mask.any():
            total += mask.mean() * abs(
                y[mask].mean() - p[mask].mean()
            )
    return float(total)

summary = []
threshold_rows = []
coverage_rows = []

for name, p in methods.items():

    pred = (p >= 0.5).astype(int)
    conf = np.maximum(p, 1-p)
    wrong = pred != yt

    summary.append({
        "method": name,
        "accuracy": float((pred == yt).mean()),
        "brier": float(brier_score_loss(yt,p)),
        "nll": float(log_loss(yt,np.clip(p,1e-7,1-1e-7))),
        "probability_ece": ece(yt,p),
        "confidence_ece": ece((pred == yt).astype(int),conf)
    })

    for tau in np.arange(0.50,1.00,0.05):
        keep = conf >= tau
        n = int(keep.sum())

        threshold_rows.append({
            "method": name,
            "threshold": round(float(tau),2),
            "accepted": n,
            "coverage": float(keep.mean()),
            "accepted_errors": int((keep & wrong).sum()),
            "accepted_FP": int((keep & (yt==0) & (pred==1)).sum()),
            "accepted_FN": int((keep & (yt==1) & (pred==0)).sum()),
            "selective_risk": float(wrong[keep].mean()) if n else np.nan
        })

    # Matched coverage; include all tied confidence scores
    order = np.argsort(-conf, kind="stable")
    sorted_conf = conf[order]
    sorted_wrong = wrong[order]

    ends = np.r_[
        np.flatnonzero(sorted_conf[:-1] != sorted_conf[1:]),
        len(conf)-1
    ]

    coverage = (ends+1)/len(conf)
    risk = np.cumsum(sorted_wrong)[ends]/(ends+1)

    for c,r in zip(coverage,risk):
        coverage_rows.append({
            "method":name,
            "coverage":float(c),
            "risk":float(r)
        })

    plt.plot(
        coverage*100,
        risk*100,
        label=name
    )

    test[name.lower()+"_p_attack"] = p

plt.xlabel("Coverage (%)")
plt.ylabel("Selective risk (%)")
plt.legend()
plt.grid(alpha=0.25)
plt.tight_layout()

plt.savefig(
    OUT / "risk_coverage.pdf",
    bbox_inches="tight"
)
plt.savefig(
    OUT / "risk_coverage.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close()

s = pd.DataFrame(summary)
t = pd.DataFrame(threshold_rows)
c = pd.DataFrame(coverage_rows)

s.to_csv(OUT / "calibration_summary.csv",index=False)
t.to_csv(OUT / "threshold_sensitivity.csv",index=False)
c.to_csv(OUT / "risk_coverage.csv",index=False)

test.to_csv(
    OUT / "calibrated_test_predictions.csv",
    index=False
)

print("\nCALIBRATION RESULTS")
print(s.to_string(index=False))

print("\nTHRESHOLD = 0.80")
print(
    t[np.isclose(t.threshold,0.8)]
    .to_string(index=False)
)

print("\nTHRESHOLD SENSITIVITY")
print(t.to_string(index=False))

print("\nE2 COMPLETE")
print("Results:", OUT)
