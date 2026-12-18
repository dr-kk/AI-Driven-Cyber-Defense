from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "results" / "E5A"
OUT = ROOT / "results" / "E5B"
OUT.mkdir(parents=True, exist_ok=True)

val = pd.read_csv(
    SRC / "validation_conflict_predictions.csv"
)
test = pd.read_csv(
    SRC / "test_conflict_predictions.csv"
)

def evaluate(df, accepted):
    wrong = (
        df.y_pred.to_numpy() !=
        df.y_true.to_numpy()
    )

    n = int(accepted.sum())
    errors = int((accepted & wrong).sum())

    return {
        "cases": len(df),
        "accepted": n,
        "deferred": len(df) - n,
        "coverage": float(accepted.mean()),
        "accepted_errors": errors,
        "selective_risk": errors / n if n else None,
        "errors_flagged": int(
            (~accepted & wrong).sum()
        ),
        "error_detection_recall": float(
            (~accepted)[wrong].mean()
        ),
        "correct_cases_deferred": int(
            (~accepted & ~wrong).sum()
        )
    }

def confidence_gate(df, tau):
    return df.confidence.to_numpy() >= tau

def conflict_gate(df, tau, eta, delta):
    return (
        (df.confidence.to_numpy() >= tau)
        &
        (df.evidence_confidence.to_numpy() >= eta)
        &
        (df.y_pred.to_numpy() ==
         df.evidence_prediction.to_numpy())
        &
        (df.probability_conflict.to_numpy() <= delta)
    )

print("Searching validation thresholds...")

records = []

for tau in np.arange(0.50, 0.951, 0.05):
    for eta in np.arange(0.50, 0.951, 0.05):
        for delta in np.arange(0.05, 0.501, 0.05):

            tau = round(float(tau), 2)
            eta = round(float(eta), 2)
            delta = round(float(delta), 2)

            accepted = conflict_gate(
                val, tau, eta, delta
            )

            records.append({
                "tau": tau,
                "eta": eta,
                "delta": delta,
                **evaluate(val, accepted)
            })

search = pd.DataFrame(records)

search.to_csv(
    OUT / "validation_threshold_search.csv",
    index=False
)

results = []

for target in [0.70, 0.80, 0.90]:

    feasible = search[
        search.coverage >= target
    ].copy()

    if feasible.empty:
        print("No feasible policy:", target)
        continue

    best = feasible.sort_values(
        ["selective_risk", "coverage"],
        ascending=[True, False]
    ).iloc[0]

    tau = float(best.tau)
    eta = float(best.eta)
    delta = float(best.delta)

    baseline_tau = float(np.quantile(
        val.confidence.to_numpy(),
        1 - float(best.coverage)
    ))

    policies = {
        "ConfidenceOnly": (
            confidence_gate(val, baseline_tau),
            confidence_gate(test, baseline_tau)
        ),
        "ConflictAware": (
            conflict_gate(val, tau, eta, delta),
            conflict_gate(test, tau, eta, delta)
        )
    }

    for name, (va, te) in policies.items():

        for split, df, mask in [
            ("validation", val, va),
            ("test", test, te)
        ]:

            results.append({
                "target_coverage": target,
                "policy": name,
                "split": split,
                "tau": baseline_tau
                    if name == "ConfidenceOnly"
                    else tau,
                "eta": eta
                    if name == "ConflictAware"
                    else None,
                "delta": delta
                    if name == "ConflictAware"
                    else None,
                **evaluate(df, mask)
            })

    audit = test.copy()

    audit["baseline_accepted"] = (
        policies["ConfidenceOnly"][1]
    )

    audit["conflict_accepted"] = (
        policies["ConflictAware"][1]
    )

    audit.to_csv(
        OUT / f"test_audit_{int(target*100)}.csv",
        index=False
    )

result = pd.DataFrame(results)

result.to_csv(
    OUT / "e5b_policy_comparison.csv",
    index=False
)

print("\nE5-B CONFLICT-AWARE MITIGATION")

cols = [
    "target_coverage",
    "policy",
    "split",
    "tau",
    "eta",
    "delta",
    "coverage",
    "accepted_errors",
    "selective_risk",
    "error_detection_recall"
]

print(result[cols].to_string(index=False))

print("\nE5-B COMPLETE")
