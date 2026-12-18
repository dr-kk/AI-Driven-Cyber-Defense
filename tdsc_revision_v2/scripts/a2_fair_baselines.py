import json
import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = RES / "A2"
OUT.mkdir(parents=True, exist_ok=True)

val = pd.read_csv(
    RES/"E5A"/"validation_conflict_predictions.csv"
)

test = pd.read_csv(
    RES/"E5A"/"test_conflict_predictions.csv"
)

policy = pd.read_csv(
    RES/"E5B"/"e5b_policy_comparison.csv"
)

assert len(val) == 26302
assert len(test) == 82332
assert val.sample_id.is_unique
assert test.sample_id.is_unique

def scores(df):

    p = df.p_attack.to_numpy()
    q = df.evidence_probability.to_numpy()

    m = (p + q) / 2
    z = np.clip(m, 1e-15, 1-1e-15)

    entropy = -(
        z*np.log2(z) +
        (1-z)*np.log2(1-z)
    )

    return {
        "B1_PrimaryConfidence":
            np.maximum(p, 1-p),

        "B2_SecondaryConfidence":
            np.maximum(q, 1-q),

        "B3_MeanEnsembleConfidence":
            np.maximum(m, 1-m),

        "B4_MinConfidence":
            np.minimum(
                np.maximum(p, 1-p),
                np.maximum(q, 1-q)
            ),

        "B5_EnsembleEntropy":
            1-entropy,

        "B6_ProbabilityAgreement":
            1-np.abs(p-q)
    }

def top_k(df, score, k):

    ids = df.sample_id.to_numpy()

    order = np.lexsort(
        (ids, -np.asarray(score))
    )

    accepted = np.zeros(
        len(df), dtype=bool
    )

    accepted[order[:k]] = True

    return accepted

def evaluate(
    df, mask, method,
    target, protocol, pred=None
):

    y = df.y_true.to_numpy()

    if pred is None:
        pred = df.y_pred.to_numpy()

    pred = np.asarray(pred)
    mask = np.asarray(mask, dtype=bool)

    wrong = pred != y

    n = int(mask.sum())

    fp = int(
        (mask & (y == 0) & (pred == 1)).sum()
    )

    fn = int(
        (mask & (y == 1) & (pred == 0)).sum()
    )

    return {
        "Protocol": protocol,
        "Target": target,
        "Method": method,
        "Accepted": n,
        "Deferred": len(df)-n,
        "Coverage_pct": 100*n/len(df),
        "Errors": fp+fn,
        "FP": fp,
        "FN": fn,
        "Risk_pct":
            100*(fp+fn)/n if n else np.nan,
        "Cost_FN10": fp+10*fn,
        "Cost_FN20": fp+20*fn
    }

def proposed(df, tau, eta, delta):

    return (
        (df.confidence >= tau) &
        (df.evidence_confidence >= eta) &
        (df.y_pred == df.evidence_prediction) &
        (df.probability_conflict <= delta)
    ).to_numpy()

# Frozen validation-selected E5B policies.

policies = {
    0.70: (0.50, 0.95, 0.05),
    0.80: (0.95, 0.50, 0.10),
    0.90: (0.75, 0.60, 0.25)
}

vs = scores(val)
ts = scores(test)

matched_rows = []
frozen_rows = []
threshold_rows = []

for target, params in policies.items():

    vm = proposed(val, *params)
    tm = proposed(test, *params)

    kv = int(vm.sum())
    kt = int(tm.sum())

    matched_rows.append(evaluate(
        test, tm, "B8_Proposed",
        target, "Matched_test_coverage"
    ))

    frozen_rows.append(evaluate(
        test, tm, "B8_Proposed",
        target, "Frozen_validation_threshold"
    ))

    for name in vs:

        # Retrospective exact test-coverage
        # comparison without using test labels.

        mask = top_k(test, ts[name], kt)

        matched_rows.append(evaluate(
            test, mask, name, target,
            "Matched_test_coverage"
        ))

        # Deployment-oriented threshold:
        # selected exclusively on validation.

        threshold = np.sort(
            vs[name]
        )[::-1][kv-1]

        frozen_mask = ts[name] >= threshold

        threshold_rows.append({
            "Target": target,
            "Method": name,
            "Threshold": float(threshold),
            "Validation_coverage_pct":
                100*np.mean(
                    vs[name] >= threshold
                )
        })

        frozen_rows.append(evaluate(
            test, frozen_mask, name, target,
            "Frozen_validation_threshold"
        ))

matched = pd.DataFrame(matched_rows)
frozen = pd.DataFrame(frozen_rows)

matched.to_csv(
    OUT/"A2_matched_coverage.csv",
    index=False
)

frozen.to_csv(
    OUT/"A2_frozen_thresholds.csv",
    index=False
)

pd.DataFrame(threshold_rows).to_csv(
    OUT/"A2_validation_thresholds.csv",
    index=False
)

# =========================================
# B7: Split-conformal prediction
# Ensemble probability, calibration on val.
# =========================================

pv = (
    val.p_attack.to_numpy() +
    val.evidence_probability.to_numpy()
)/2

pt = (
    test.p_attack.to_numpy() +
    test.evidence_probability.to_numpy()
)/2

yv = val.y_true.to_numpy()
yt = test.y_true.to_numpy()

nonconformity = np.where(
    yv == 1, 1-pv, pv
)

sorted_scores = np.sort(nonconformity)

conformal_rows = []

for alpha in [0.01, 0.05, 0.10, 0.15, 0.20]:

    rank = int(np.ceil(
        (len(yv)+1)*(1-alpha)
    ))

    qhat = (
        sorted_scores[rank-1]
        if rank <= len(yv)
        else np.inf
    )

    include0 = pt <= qhat
    include1 = (1-pt) <= qhat

    singleton = include0 ^ include1
    pred = include1.astype(int)

    contains_truth = np.where(
        yt == 1, include1, include0
    )

    native = evaluate(
        test, singleton,
        "B7_ConformalNative",
        1-alpha,
        "Conformal"
        , pred=pred
    )

    primary = evaluate(
        test,
        singleton &
        (pred == test.y_pred.to_numpy()),
        "B7_ConformalPrimaryAgreement",
        1-alpha,
        "Conformal"
    )

    for row in [native, primary]:

        row.update({
            "Alpha": alpha,
            "Qhat": float(qhat),
            "Nominal_set_coverage_pct":
                100*(1-alpha),
            "Observed_set_coverage_pct":
                100*contains_truth.mean(),
            "Singleton_pct":
                100*singleton.mean(),
            "Empty_set_pct":
                100*(~include0 & ~include1).mean(),
            "Two_label_set_pct":
                100*(include0 & include1).mean()
        })

        conformal_rows.append(row)

conformal = pd.DataFrame(conformal_rows)

conformal.to_csv(
    OUT/"A2_conformal_results.csv",
    index=False
)

cols = [
    "Target", "Method", "Accepted",
    "Coverage_pct", "Errors",
    "FP", "FN", "Risk_pct",
    "Cost_FN10", "Cost_FN20"
]

print("\nTABLE A5: EXACT MATCHED COVERAGE")
print(
    matched[cols].sort_values(
        ["Target", "Risk_pct"]
    ).round(5).to_string(index=False)
)

print("\nTABLE A6: FROZEN VALIDATION THRESHOLDS")
print(
    frozen[cols].sort_values(
        ["Target", "Risk_pct"]
    ).round(5).to_string(index=False)
)

print("\nTABLE A7: CONFORMAL PREDICTION")
print(conformal[[
    "Alpha", "Method",
    "Coverage_pct",
    "Observed_set_coverage_pct",
    "Errors", "FP", "FN", "Risk_pct"
]].round(5).to_string(index=False))

summary = {
    "status": "A2 complete",
    "training": False,
    "llm_inference": False,
    "validation_samples": len(val),
    "test_samples": len(test),
    "matched_coverage_retrospective": True,
    "thresholds_selected_on_validation": True,
    "conformal_exchangeability_verified": False
}

(OUT/"A2_summary.json").write_text(
    json.dumps(summary, indent=2),
    encoding="utf-8"
)

print("\nA2 FAIR BASELINE ANALYSIS COMPLETE")
print("Output:", OUT.resolve())

