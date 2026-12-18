from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "results" / "E5A"
E5B = ROOT / "results" / "E5B"
OUT = ROOT / "results" / "E6A"
OUT.mkdir(parents=True, exist_ok=True)

val = pd.read_csv(
    SRC / "validation_conflict_predictions.csv"
)

test = pd.read_csv(
    SRC / "test_conflict_predictions.csv"
)

policies = pd.read_csv(
    E5B / "e5b_policy_comparison.csv"
)

assert len(test) == 82332
assert len(val) == 26302
assert test.sample_id.is_unique

y = test.y_true.to_numpy()
yd = test.y_pred.to_numpy()
ye = test.evidence_prediction.to_numpy()

wrong = yd != y

cd = test.confidence.to_numpy()
ce = test.evidence_confidence.to_numpy()
div = test.probability_conflict.to_numpy()
agree = yd == ye

records = []
stats = []

def evaluate(name, mask, target=None):

    n = int(mask.sum())
    errors = int((mask & wrong).sum())

    fp = int(
        (mask & (yd == 1) & (y == 0)).sum()
    )

    fn = int(
        (mask & (yd == 0) & (y == 1)).sum()
    )

    return {
        "target": target,
        "method": name,
        "cases": len(test),
        "accepted": n,
        "deferred": len(test) - n,
        "coverage": float(mask.mean()),
        "accepted_errors": errors,
        "accepted_fp": fp,
        "accepted_fn": fn,
        "selective_risk": errors / n if n else None,
        "selective_accuracy": (
            1 - errors / n if n else None
        ),
        "error_detection_recall": float(
            (~mask)[wrong].mean()
        ),
        "correct_cases_deferred": int(
            (~mask & ~wrong).sum()
        )
    }

def top_k(score, k):

    # Deterministic tie breaking by sample ID.
    order = np.lexsort((
        test.sample_id.to_numpy(),
        -np.asarray(score)
    ))

    mask = np.zeros(len(test), dtype=bool)
    mask[order[:k]] = True

    return mask

records.append(evaluate(
    "M0_NoGate",
    np.ones(len(test), dtype=bool)
))

records.append(evaluate(
    "M1_OriginalTau080",
    cd >= 0.80
))

records.append(evaluate(
    "M4_AgreementOnly",
    agree
))

for target in [0.70, 0.80, 0.90]:

    row = policies[
        np.isclose(
            policies.target_coverage, target
        )
        &
        (policies.policy == "ConflictAware")
        &
        (policies.split == "validation")
    ].iloc[0]

    tau = float(row.tau)
    eta = float(row.eta)
    delta = float(row.delta)

    primary = cd >= tau
    secondary = ce >= eta
    divergence = div <= delta

    full = (
        primary & secondary &
        agree & divergence
    )

    k = int(full.sum())

    baseline = top_k(cd, k)
    evidence_rank = top_k(ce, k)

    methods = {
        "M2_ConfidenceMatched": baseline,
        "M3_EvidenceConfidenceMatched": evidence_rank,
        "M5_ProposedFull": full,
        "A1_WithoutPrimaryConfidence": (
            secondary & agree & divergence
        ),
        "A2_WithoutEvidenceConfidence": (
            primary & agree & divergence
        ),
        "A3_WithoutAgreement": (
            primary & secondary & divergence
        ),
        "A4_WithoutDivergence": (
            primary & secondary & agree
        )
    }

    for name, mask in methods.items():

        records.append(
            evaluate(name, mask, target)
        )

    # Paired comparison of unsafe acceptance.
    baseline_unsafe = baseline & wrong
    proposed_unsafe = full & wrong

    prevented = int((
        baseline_unsafe & ~proposed_unsafe
    ).sum())

    introduced = int((
        proposed_unsafe & ~baseline_unsafe
    ).sum())

    discordant = prevented + introduced

    pvalue = (
        float(binomtest(
            prevented,
            discordant,
            0.5
        ).pvalue)
        if discordant else 1.0
    )

    base_errors = int(baseline_unsafe.sum())
    prop_errors = int(proposed_unsafe.sum())

    stats.append({
        "target": target,
        "matched_accepted": k,
        "matched_coverage": k / len(test),
        "baseline_errors": base_errors,
        "proposed_errors": prop_errors,
        "prevented_unsafe_acceptances": prevented,
        "introduced_unsafe_acceptances": introduced,
        "net_errors_prevented": (
            base_errors - prop_errors
        ),
        "relative_error_reduction": (
            (base_errors - prop_errors)
            / base_errors
            if base_errors else None
        ),
        "mcnemar_exact_p": pvalue
    })

    audit = test[[
        "sample_id", "y_true",
        "y_pred", "evidence_prediction",
        "confidence", "evidence_confidence",
        "probability_conflict"
    ]].copy()

    for name, mask in methods.items():
        audit[name] = mask

    audit.to_csv(
        OUT / f"matched_audit_{int(target*100)}.csv",
        index=False
    )

results = pd.DataFrame(records)
statistics = pd.DataFrame(stats)

# Holm adjustment for three paired comparisons.
p = statistics.mcnemar_exact_p.to_numpy()
order = np.argsort(p)

adjusted = np.empty(len(p))
adjusted[order] = np.minimum(
    1.0,
    np.maximum.accumulate(
        p[order] * (len(p) - np.arange(len(p)))
    )
)

statistics["holm_adjusted_p"] = adjusted

results.to_csv(
    OUT / "e6a_comparison_ablation.csv",
    index=False
)

statistics.to_csv(
    OUT / "e6a_matched_statistics.csv",
    index=False
)

# Publication-ready matched-coverage figure.
fig, ax = plt.subplots(figsize=(6.5, 4))

ax.plot(
    statistics.matched_coverage * 100,
    100 * statistics.baseline_errors
    / statistics.matched_accepted,
    marker="o",
    label="Confidence-only"
)

ax.plot(
    statistics.matched_coverage * 100,
    100 * statistics.proposed_errors
    / statistics.matched_accepted,
    marker="s",
    label="Conflict-aware"
)

ax.set_xlabel("Matched test coverage (%)")
ax.set_ylabel("Selective risk (%)")
ax.grid(alpha=0.25)
ax.legend()

fig.tight_layout()

fig.savefig(
    OUT / "matched_coverage_comparison.pdf"
)

fig.savefig(
    OUT / "matched_coverage_comparison.png",
    dpi=300
)

plt.close(fig)

print("\nE6-A MATCHED-COVERAGE STATISTICS")
print(statistics.to_string(index=False))

print("\nE6-A COMPARISON AND ABLATION")

cols = [
    "target", "method",
    "coverage", "accepted_errors",
    "accepted_fp", "accepted_fn",
    "selective_risk",
    "error_detection_recall"
]

print(results[cols].to_string(index=False))

print("\nE6-A COMPLETE")
