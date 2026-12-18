import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    balanced_accuracy_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    f1_score,
    brier_score_loss,
    log_loss
)

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = RES / "A1"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9,
    "axes.labelsize": 9,
    "legend.fontsize": 8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "figure.dpi": 150,
    "savefig.dpi": 600
})

def savefig(fig, name):
    fig.savefig(
        OUT / f"{name}.pdf",
        bbox_inches="tight"
    )
    fig.savefig(
        OUT / f"{name}.png",
        bbox_inches="tight",
        dpi=600
    )
    plt.close(fig)

def metrics(name, y, pred):

    y = np.asarray(y, dtype=int)
    pred = np.asarray(pred, dtype=int)

    assert len(y) == len(pred)
    assert set(np.unique(y)) <= {0, 1}
    assert set(np.unique(pred)) <= {0, 1}

    tn, fp, fn, tp = confusion_matrix(
        y, pred, labels=[0, 1]
    ).ravel()

    return {
        "Method": name,
        "Samples": len(y),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
        "Accuracy_pct":
            100 * accuracy_score(y, pred),
        "Balanced_accuracy_pct":
            100 * balanced_accuracy_score(y, pred),
        "MCC": matthews_corrcoef(y, pred),
        "Macro_F1_pct":
            100 * f1_score(
                y, pred, average="macro",
                zero_division=0
            ),
        "Precision_pct":
            100 * precision_score(
                y, pred, zero_division=0
            ),
        "Sensitivity_pct":
            100 * recall_score(
                y, pred, zero_division=0
            ),
        "Specificity_pct":
            100 * tn / (tn + fp),
        "FPR_pct": 100 * fp / (fp + tn),
        "FNR_pct": 100 * fn / (fn + tp),
        "Attack_prediction_pct":
            100 * np.mean(pred == 1),
        "Benign_prediction_pct":
            100 * np.mean(pred == 0)
    }

# ==================================================
# A1.1-A1.3: Reasoning, class bias and baselines
# ==================================================

truth = pd.read_csv(
    RES / "E3" / "benchmark_ground_truth.csv"
).sort_values("sample_id").reset_index(drop=True)

assert len(truth) == 1000
assert truth.sample_id.is_unique

y = truth.y_true.to_numpy(dtype=int)

assert np.sum(y == 0) == 500
assert np.sum(y == 1) == 500

rows = []

rows.append(metrics(
    "Always benign", y, np.zeros(len(y))
))

rows.append(metrics(
    "Always attack", y, np.ones(len(y))
))

assessor = pd.read_csv(
    RES / "E5A" / "test_conflict_predictions.csv"
)

bench = truth[["sample_id", "y_true"]].merge(
    assessor[[
        "sample_id",
        "y_true",
        "y_pred",
        "evidence_prediction"
    ]],
    on="sample_id",
    validate="one_to_one",
    suffixes=("", "_assessor")
)

assert len(bench) == 1000
assert np.array_equal(
    bench.y_true, bench.y_true_assessor
)

rows.append(metrics(
    "XGBoost",
    bench.y_true,
    bench.y_pred
))

rows.append(metrics(
    "Random Forest",
    bench.y_true,
    bench.evidence_prediction
))

models = {
    "qwen2.5_3b": "Qwen2.5-3B",
    "llama3.2_3b": "Llama-3.2-3B"
}

conditions = {
    "e3": "DA",
    "e4a": "EO"
}

for model, display in models.items():

    for prefix, condition in conditions.items():

        path = (
            RES / "E3" /
            f"{prefix}_{model}_1000_results.csv"
        )

        df = pd.read_csv(path)

        assert len(df) == 1000
        assert df.sample_id.is_unique

        merged = truth[
            ["sample_id", "y_true"]
        ].merge(
            df[[
                "sample_id",
                "y_true",
                "llm_prediction",
                "valid_decision"
            ]],
            on="sample_id",
            validate="one_to_one",
            suffixes=("", "_llm")
        )

        assert len(merged) == 1000
        assert np.array_equal(
            merged.y_true,
            merged.y_true_llm
        )

        assert merged.valid_decision.astype(
            str
        ).str.lower().isin(
            ["true", "1"]
        ).all()

        rows.append(metrics(
            f"{display} ({condition})",
            merged.y_true,
            merged.llm_prediction
        ))

reasoning = pd.DataFrame(rows)

reasoning.to_csv(
    OUT / "A1_reasoning_metrics.csv",
    index=False
)

print("\nTABLE A1: CLASSIFICATION AND CLASS BIAS")

print(reasoning[[
    "Method",
    "TN", "FP", "FN", "TP",
    "Accuracy_pct",
    "Balanced_accuracy_pct",
    "MCC",
    "Attack_prediction_pct"
]].round(4).to_string(index=False))

# Figure A1: confusion matrices

llm = reasoning[
    reasoning.Method.str.contains(
        "Qwen|Llama", regex=True
    )
].reset_index(drop=True)

fig, axes = plt.subplots(
    2, 2, figsize=(6.8, 5.8),
    constrained_layout=True
)

for ax, (_, r) in zip(
    axes.flat, llm.iterrows()
):

    cm = np.array([
        [r.TN, r.FP],
        [r.FN, r.TP]
    ], dtype=int)

    ax.imshow(
        cm, cmap="Blues",
        vmin=0, vmax=500
    )

    for i in range(2):
        for j in range(2):
            ax.text(
                j, i, str(cm[i, j]),
                ha="center", va="center",
                color=(
                    "white"
                    if cm[i, j] > 250
                    else "black"
                )
            )

    ax.set_title(r.Method)
    ax.set_xticks(
        [0, 1], ["Benign", "Attack"]
    )
    ax.set_yticks(
        [0, 1], ["Benign", "Attack"]
    )
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("Reference label")

savefig(fig, "fig_A1_confusion_matrices")

# Figure A2: class bias

fig, ax = plt.subplots(figsize=(6.8, 3.0))

x = np.arange(len(reasoning))

ax.bar(
    x - 0.18,
    reasoning.Accuracy_pct,
    width=0.36,
    label="Accuracy",
    color="#4477AA"
)

ax.bar(
    x + 0.18,
    reasoning.Attack_prediction_pct,
    width=0.36,
    label="Attack prediction rate",
    color="#EE7733"
)

ax.axhline(
    50, color="black",
    linestyle="--",
    linewidth=0.8
)

ax.set_xticks(
    x, reasoning.Method,
    rotation=30, ha="right"
)

ax.set_ylabel("Percentage (%)")
ax.set_ylim(0, 105)

ax.legend(
    loc="lower center",
    bbox_to_anchor=(0.5, 1.02),
    ncol=2, frameon=False
)

savefig(fig, "fig_A2_prediction_bias")

# ==================================================
# A1.4: Cost-sensitive matched-coverage analysis
# ==================================================

audit = pd.read_csv(
    RES / "E6A" /
    "e6a_comparison_ablation.csv"
)

print("\nAVAILABLE E6A COLUMNS:")
print(audit.columns.tolist())

# Frozen E6A matched-coverage results.
# Tuple: target, accepted, baseline FP/FN,
# proposed FP/FN.

operating_points = [
    (0.70, 52454, 11, 0, 13, 0),
    (0.80, 57913, 59, 0, 68, 0),
    (0.90, 68428, 2314, 218, 1990, 244)
]

N = 82332

cost_rows = []

for target, accepted, bfp, bfn, pfp, pfn \
        in operating_points:

    for ratio in np.arange(1, 51):

        bc = bfp + ratio * bfn
        pc = pfp + ratio * pfn

        cost_rows.append({
            "Target": target,
            "Accepted": accepted,
            "Deferred": N - accepted,
            "Coverage_pct": 100 * accepted / N,
            "FN_FP_cost_ratio": ratio,
            "Baseline_FP": bfp,
            "Baseline_FN": bfn,
            "Proposed_FP": pfp,
            "Proposed_FN": pfn,
            "Baseline_cost": bc,
            "Proposed_cost": pc,
            "Baseline_cost_per_accepted":
                bc / accepted,
            "Proposed_cost_per_accepted":
                pc / accepted,
            "Cost_reduction_pct":
                100 * (bc - pc) / bc
        })

cost = pd.DataFrame(cost_rows)

cost.to_csv(
    OUT / "A1_cost_sensitive_results.csv",
    index=False
)

print("\nTABLE A2: COST-SENSITIVE ANALYSIS")

print(cost[
    cost.FN_FP_cost_ratio.isin(
        [1, 5, 10, 12, 13, 20, 50]
    )
][[
    "Target",
    "Coverage_pct",
    "Deferred",
    "FN_FP_cost_ratio",
    "Baseline_cost",
    "Proposed_cost",
    "Cost_reduction_pct"
]].round(4).to_string(index=False))

break_even = (2314 - 1990) / (244 - 218)

print("\nBREAK-EVEN FN:FP RATIO:", break_even)

fig, ax = plt.subplots(figsize=(3.5, 2.8))

for target, group in cost.groupby("Target"):

    ax.plot(
        group.FN_FP_cost_ratio,
        group.Cost_reduction_pct,
        linewidth=1.4,
        label=f"Target {target:.0%}"
    )

ax.axhline(
    0, color="black",
    linestyle="--", linewidth=0.8
)

ax.axvline(
    break_even, color="gray",
    linestyle=":", linewidth=1
)

ax.set_xlabel("FN:FP cost ratio")
ax.set_ylabel("Cost reduction (%)")
ax.legend(frameon=False)

savefig(fig, "fig_A3_cost_sensitivity")

# ==================================================
# A1.5: Reliability and adaptive-bin calibration
# ==================================================

cal = pd.read_csv(
    RES / "E2" /
    "calibrated_test_predictions.csv"
)

assert len(cal) == N
assert cal.sample_id.is_unique

ycal = cal.y_true.to_numpy(dtype=int)

def reliability(y, p, bins=15, adaptive=False):

    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)

    assert np.isfinite(p).all()
    assert ((p >= 0) & (p <= 1)).all()

    if adaptive:
        # Equal-frequency approximation.
        # Keep identical scores in the same bin.
        edges = np.unique(
            np.quantile(
                p, np.linspace(0, 1, bins + 1)
            )
        )
        groups = np.searchsorted(
            edges[1:-1], p, side="right"
        )
    else:
        groups = np.minimum(
            (p * bins).astype(int),
            bins - 1
        )

    records = []

    for b in np.unique(groups):

        mask = groups == b

        records.append({
            "Bin": int(b),
            "Count": int(mask.sum()),
            "Mean_probability": p[mask].mean(),
            "Observed_frequency": y[mask].mean()
        })

    df = pd.DataFrame(records)

    ece = np.sum(
        df.Count / len(y) *
        np.abs(
            df.Mean_probability -
            df.Observed_frequency
        )
    )

    return float(ece), df

cal_rows = []
bin_rows = []

probability_columns = {
    "Uncalibrated": "uncalibrated_p_attack",
    "Platt": "platt_p_attack",
    "Isotonic": "isotonic_p_attack"
}

fig, ax = plt.subplots(figsize=(3.5, 3.2))

ax.plot(
    [0, 1], [0, 1],
    "--", color="black",
    linewidth=0.8,
    label="Ideal"
)

for method, column in probability_columns.items():

    p = cal[column].to_numpy(dtype=float)

    pred = (p >= 0.5).astype(int)
    conf = np.maximum(p, 1-p)
    correct = (pred == ycal).astype(int)

    ece_fixed, fixed = reliability(
        ycal, p, adaptive=False
    )

    ece_adaptive, adaptive = reliability(
        ycal, p, adaptive=True
    )

    cece_fixed, _ = reliability(
        correct, conf, adaptive=False
    )

    cece_adaptive, _ = reliability(
        correct, conf, adaptive=True
    )

    cal_rows.append({
        "Method": method,
        "Accuracy_pct":
            100 * accuracy_score(ycal, pred),
        "Brier": brier_score_loss(ycal, p),
        "NLL": log_loss(
            ycal,
            np.clip(p, 1e-15, 1-1e-15)
        ),
        "Probability_ECE_fixed": ece_fixed,
        "Probability_ECE_adaptive": ece_adaptive,
        "Confidence_ECE_fixed": cece_fixed,
        "Confidence_ECE_adaptive": cece_adaptive,
        "Adaptive_nonempty_bins": len(adaptive)
    })

    for name, data in [
        ("Fixed", fixed),
        ("Adaptive", adaptive)
    ]:
        bin_rows.append(
            data.assign(
                Method=method,
                Binning=name
            )
        )

    ax.plot(
        fixed.Mean_probability,
        fixed.Observed_frequency,
        marker="o",
        markersize=3,
        linewidth=1,
        label=method
    )

ax.set_xlabel("Mean predicted attack probability")
ax.set_ylabel("Observed attack frequency")
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.legend(frameon=False)

savefig(fig, "fig_A4_reliability_diagram")

calibration = pd.DataFrame(cal_rows)

calibration.to_csv(
    OUT / "A1_calibration_metrics.csv",
    index=False
)

pd.concat(
    bin_rows, ignore_index=True
).to_csv(
    OUT / "A1_reliability_bins.csv",
    index=False
)

print("\nTABLE A3: CALIBRATION METRICS")
print(
    calibration.round(6).to_string(index=False)
)

# ==================================================
# A1.6: Class-prior analysis
# ==================================================

prior_rows = []

for split in ["validation", "test"]:

    df = pd.read_csv(
        RES / "E1" /
        f"{split}_predictions.csv"
    )

    assert df.sample_id.is_unique

    prior_rows.append({
        "Split": split,
        "Samples": len(df),
        "Benign": int((df.y_true == 0).sum()),
        "Attack": int((df.y_true == 1).sum()),
        "Attack_prior_pct":
            100 * df.y_true.mean(),
        "Mean_predicted_attack_probability":
            df.p_attack.mean()
    })

priors = pd.DataFrame(prior_rows)

priors.to_csv(
    OUT / "A1_class_priors.csv",
    index=False
)

print("\nTABLE A4: CLASS PRIOR DIFFERENCES")
print(priors.round(6).to_string(index=False))

print(
    "\nAttack prior change (test-validation), pp:",
    priors.iloc[1].Attack_prior_pct -
    priors.iloc[0].Attack_prior_pct
)

summary = {
    "status": "A1 complete",
    "new_training": False,
    "new_llm_inference": False,
    "benchmark_samples": 1000,
    "population_samples": N,
    "break_even_FN_FP_ratio": break_even,
    "cost_assumptions": (
        "Unit FP cost, variable FN cost, "
        "equal deferral cost at matched coverage"
    ),
    "calibration_bins": 15,
    "adaptive_bins_preserve_probability_ties": True
}

(OUT / "A1_summary.json").write_text(
    json.dumps(summary, indent=2),
    encoding="utf-8"
)

print("\nA1 OFFLINE STATISTICAL ANALYSIS COMPLETE")
print("Output:", OUT.resolve())

