import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from scipy.stats import binomtest
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
UNSW = RES / "A3" / "UNSW"
CIC = RES / "A3" / "CICIDS2017"
OUT = RES / "A3" / "Consolidated"

OUT.mkdir(parents=True, exist_ok=True)

SEEDS = [42, 123, 2026]
TARGETS = [0.70, 0.80, 0.90]
BOOTSTRAPS = 2000

rng = np.random.default_rng(42)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9,
    "axes.labelsize": 9,
    "legend.fontsize": 8,
    "pdf.fonttype": 42,
    "figure.dpi": 300
})

def conf(p):
    return np.maximum(p, 1-p)

def gate(p, q, tau, eta, delta):
    return (
        (conf(p) >= tau) &
        (conf(q) >= eta) &
        ((p >= 0.5) == (q >= 0.5)) &
        (np.abs(p-q) <= delta)
    )

def top_k(score, k):
    order = np.lexsort((
        np.arange(len(score)), -score
    ))
    mask = np.zeros(len(score), dtype=bool)
    mask[order[:k]] = True
    return mask

def evaluate(y, pred, mask):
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

def paired_stats(y, pred_a, mask_a,
                 pred_b, mask_b):

    # A = baseline, B = proposed.
    # Compare accepted incorrect decisions.

    a = mask_a & (pred_a != y)
    b = mask_b & (pred_b != y)

    prevented = int((a & ~b).sum())
    introduced = int((~a & b).sum())

    discordant = prevented + introduced

    p = (
        binomtest(
            prevented, discordant, 0.5
        ).pvalue
        if discordant else 1.0
    )

    # Paired IID bootstrap using the joint
    # acceptance/error state distribution.
    # This is equivalent to resampling rows
    # for these aggregate statistics.

    state = (
        mask_a.astype(int) +
        2*a.astype(int) +
        4*mask_b.astype(int) +
        8*b.astype(int)
    )

    counts = np.bincount(
        state, minlength=16
    )

    draws = rng.multinomial(
        len(y),
        counts/len(y),
        size=BOOTSTRAPS
    )

    codes = np.arange(16)

    na = draws @ ((codes & 1) > 0)
    ea = draws @ ((codes & 2) > 0)

    nb = draws @ ((codes & 4) > 0)
    eb = draws @ ((codes & 8) > 0)

    valid = (na > 0) & (nb > 0)

    diff = 100*(
        ea[valid]/na[valid] -
        eb[valid]/nb[valid]
    )

    lo, hi = np.quantile(
        diff, [0.025, 0.975]
    )

    risk_a = 100*a.sum()/mask_a.sum()
    risk_b = 100*b.sum()/mask_b.sum()

    return {
        "Baseline_errors": int(a.sum()),
        "Proposed_errors": int(b.sum()),
        "Prevented": prevented,
        "Introduced": introduced,
        "Net_errors_prevented":
            prevented-introduced,
        "Risk_reduction_pp":
            risk_a-risk_b,
        "CI95_low_pp": float(lo),
        "CI95_high_pp": float(hi),
        "Exact_p": float(p)
    }

def holm(p):

    p = np.asarray(p, dtype=float)

    order = np.argsort(p)
    ranked = p[order]

    adjusted = np.maximum.accumulate(
        ranked *
        (len(p)-np.arange(len(p)))
    )

    out = np.empty_like(p)
    out[order] = np.minimum(adjusted, 1)

    return out

# =========================================
# A3.4.1: Exact matched seed ensemble
# =========================================

policies = pd.read_csv(
    UNSW/"A3_validation_policies.csv"
)

runs = {
    s: np.load(
        UNSW/f"predictions_seed{s}.npz"
    )
    for s in SEEDS
}

ref = runs[42]

y = ref["test_y"]
yv = ref["validation_y"]

for s in SEEDS:

    assert np.array_equal(
        runs[s]["test_y"], y
    )

    assert np.array_equal(
        runs[s]["validation_y"], yv
    )

    assert np.array_equal(
        runs[s]["validation_indices"],
        ref["validation_indices"]
    )

ensemble = np.mean([
    runs[s]["primary_test"]
    for s in SEEDS
], axis=0)

ensemble_std = np.std([
    runs[s]["primary_test"]
    for s in SEEDS
], axis=0)

ensemble_pred = (
    ensemble >= 0.5
).astype(int)

rows = []
stats = []

for seed in SEEDS:

    run = runs[seed]

    p = run["primary_test"]
    q = run["secondary_test"]

    pred = (p >= 0.5).astype(int)

    for target in TARGETS:

        pol = policies[
            (policies.Seed == seed) &
            np.isclose(
                policies.Target, target
            )
        ]

        if pol.empty:
            continue

        pol = pol.iloc[0]

        proposed = gate(
            p, q,
            pol.tau,
            pol.eta,
            pol.delta
        )

        k = int(proposed.sum())

        if not k:
            continue

        rows.append({
            "Seed": seed,
            "Target": target,
            "Method": "Proposed",
            **evaluate(y, pred, proposed)
        })

        methods = {
            "PrimaryConfidence":
                (conf(p), pred),

            "SecondaryConfidence":
                (conf(q), pred),

            "MeanEnsemble":
                (conf((p+q)/2), pred),

            "MinConfidence":
                (np.minimum(
                    conf(p), conf(q)
                ), pred),

            "SeedEnsemblePrimary":
                (conf(ensemble), pred),

            "SeedEnsembleNative":
                (conf(ensemble), ensemble_pred),

            "SeedEnsembleAgreement":
                (-ensemble_std, pred)
        }

        for name, (score, prediction) \
                in methods.items():

            mask = top_k(score, k)

            rows.append({
                "Seed": seed,
                "Target": target,
                "Method": name,
                **evaluate(
                    y, prediction, mask
                )
            })

            stats.append({
                "Dataset": "UNSW-NB15",
                "Seed": seed,
                "Target": target,
                "Baseline": name,
                **paired_stats(
                    y,
                    prediction, mask,
                    pred, proposed
                )
            })

matched = pd.DataFrame(rows)

matched.to_csv(
    OUT/"A15_seed_ensemble_matched.csv",
    index=False
)

print("\nTABLE A15: EXACT MATCHED SEED ENSEMBLE")

print(
    matched.groupby(
        ["Target", "Method"]
    )[[
        "Coverage_pct",
        "Errors", "FP", "FN",
        "Risk_pct", "Cost_FN10",
        "Cost_FN20"
    ]].mean().round(5).to_string()
)

# =========================================
# A3.4.2: CICIDS2017 paired statistics
# =========================================

c = np.load(
    CIC/"temporal_predictions.npz"
)

cy = c["test_y"]
cp = c["primary_test"]
cq = c["secondary_test"]

cpred = (cp >= 0.5).astype(int)

seen = set()
unique_policies = []
capture_rows = []

for target in TARGETS:

    audit_file = (
        CIC/f"audit_target_{int(target*100)}.npz"
    )

    if not audit_file.exists():
        continue

    audit = np.load(audit_file)

    proposed = audit["proposed"]

    signature = proposed.tobytes()

    # Avoid treating identical policies
    # as independent operating points.

    if signature in seen:
        continue

    seen.add(signature)
    unique_policies.append(target)

    for name in [
        "primary", "secondary",
        "mean_ensemble", "min_confidence"
    ]:

        mask = audit[name]

        stats.append({
            "Dataset": "CICIDS2017",
            "Seed": 42,
            "Target": target,
            "Baseline": name,
            **paired_stats(
                cy,
                cpred, mask,
                cpred, proposed
            )
        })

    groups = c["test_groups"]

    for group in np.unique(groups):

        g = groups == group

        for name in [
            "proposed", "primary",
            "secondary", "mean_ensemble",
            "min_confidence"
        ]:

            capture_rows.append({
                "Capture": str(group),
                "Target": target,
                "Method": name,
                "Samples": int(g.sum()),
                **evaluate(
                    cy[g],
                    cpred[g],
                    audit[name][g]
                )
            })

capture = pd.DataFrame(capture_rows)

capture.to_csv(
    OUT/"A16_CIC_capturewise.csv",
    index=False
)

print("\nTABLE A16: CICIDS2017 CAPTURE-WISE RESULTS")
print(capture.round(5).to_string(index=False))

# =========================================
# A3.4.3: Multiple comparison correction
# =========================================

statistics = pd.DataFrame(stats)

statistics["Holm_p"] = holm(
    statistics["Exact_p"].to_numpy()
)

statistics.to_csv(
    OUT/"A17_paired_statistics.csv",
    index=False
)

print("\nTABLE A17: PAIRED STATISTICS")

print(
    statistics[[
        "Dataset", "Seed", "Target",
        "Baseline",
        "Net_errors_prevented",
        "Risk_reduction_pp",
        "CI95_low_pp",
        "CI95_high_pp",
        "Exact_p", "Holm_p"
    ]].round(7).to_string(index=False)
)

# =========================================
# A3.4.4: Reliability diagrams
# =========================================

def logit(p):

    p = np.clip(p, 1e-7, 1-1e-7)

    return np.log(
        p/(1-p)
    ).reshape(-1, 1)

def calibration_bins(y, p, n=15):

    bins = np.minimum(
        (p*n).astype(int), n-1
    )

    rows = []

    for i in range(n):

        m = bins == i

        if m.any():

            rows.append({
                "Bin": i,
                "Count": int(m.sum()),
                "Mean_probability":
                    float(p[m].mean()),
                "Observed_frequency":
                    float(y[m].mean())
            })

    return pd.DataFrame(rows)

def variants(yv, pv, pt):

    platt = LogisticRegression(
        max_iter=1000
    ).fit(logit(pv), yv)

    iso = IsotonicRegression(
        out_of_bounds="clip"
    ).fit(pv, yv)

    return {
        "Raw": pt,
        "Platt": platt.predict_proba(
            logit(pt)
        )[:, 1],
        "Isotonic": iso.predict(pt)
    }

reliability_rows = []

datasets = [
    (
        "UNSW-NB15",
        ref["validation_y"],
        ref["primary_val"],
        ref["test_y"],
        ref["primary_test"]
    ),
    (
        "CICIDS2017",
        c["validation_y"],
        c["primary_val"],
        c["test_y"],
        c["primary_test"]
    )
]

for dataset, vy, vp, ty, tp in datasets:

    fig, ax = plt.subplots(
        figsize=(3.5, 3.25)
    )

    ax.plot(
        [0, 1], [0, 1],
        "--", color="gray",
        linewidth=1,
        label="Perfect calibration"
    )

    for name, prob in variants(
        vy, vp, tp
    ).items():

        bins = calibration_bins(ty, prob)

        bins["Dataset"] = dataset
        bins["Method"] = name

        reliability_rows.append(bins)

        ax.plot(
            bins.Mean_probability,
            bins.Observed_frequency,
            marker="o",
            markersize=3,
            linewidth=1.1,
            label=name
        )

    ax.set(
        xlabel="Mean predicted probability",
        ylabel="Observed attack frequency",
        xlim=(0, 1),
        ylim=(0, 1)
    )

    ax.grid(alpha=0.2)
    ax.legend(loc="upper left")

    fig.tight_layout()

    stem = dataset.replace("-", "_")

    fig.savefig(
        OUT/f"reliability_{stem}.pdf",
        bbox_inches="tight"
    )

    fig.savefig(
        OUT/f"reliability_{stem}.png",
        bbox_inches="tight",
        dpi=300
    )

    plt.close(fig)

pd.concat(
    reliability_rows,
    ignore_index=True
).to_csv(
    OUT/"A18_reliability_bins.csv",
    index=False
)

# Weighted/unweighted metrics already
# available from A3.2.

cal = pd.read_csv(
    UNSW/"A3_detector_calibration.csv"
)

cal_summary = cal.groupby(
    ["Weighting", "Calibration"]
)[[
    "Accuracy_pct", "Macro_F1_pct",
    "AUROC", "Brier", "NLL", "ECE"
]].agg(["mean", "std"])

cal_summary.to_csv(
    OUT/"A19_calibration_summary.csv"
)

print("\nTABLE A19: CALIBRATION SUMMARY")
print(cal_summary.round(6).to_string())

# =========================================
# A3.4.5: Cost-sensitive comparison
# =========================================

cost_rows = []

for target in TARGETS:

    subset = matched[
        np.isclose(matched.Target, target)
    ]

    for method, group in subset.groupby(
        "Method"
    ):

        for ratio in [1, 3, 5, 10, 20, 50]:

            cost = (
                group.FP + ratio*group.FN
            )

            cost_rows.append({
                "Target": target,
                "Method": method,
                "FN_FP_ratio": ratio,
                "Mean_cost": cost.mean(),
                "Std_cost": cost.std()
            })

pd.DataFrame(cost_rows).to_csv(
    OUT/"A20_cost_sensitivity.csv",
    index=False
)

summary = {
    "status": "A3.4 complete",
    "new_training": False,
    "new_llm_inference": False,
    "bootstrap_repetitions": BOOTSTRAPS,
    "bootstrap_type":
        "paired IID multinomial bootstrap",
    "confidence_interval": 0.95,
    "multiple_testing": "Holm",
    "paired_tests": len(statistics),
    "unsw_seeds": SEEDS,
    "cic_unique_operating_points":
        len(unique_policies),
    "flow_independence_verified": False,
    "unweighted_reliability_diagram":
        "Unavailable: raw probabilities not saved",
    "interpretation":
        "Intervals and p-values are nominal "
        "under flow-level independence"
}

(OUT/"A3_4_summary.json").write_text(
    json.dumps(summary, indent=2),
    encoding="utf-8"
)

print("\nUNIQUE CICIDS2017 POLICIES:",
      len(unique_policies))

print("PAIRED COMPARISONS:", len(statistics))

print("\nA3.4 OFFLINE CONSOLIDATION COMPLETE")
print("Output:", OUT.resolve())

