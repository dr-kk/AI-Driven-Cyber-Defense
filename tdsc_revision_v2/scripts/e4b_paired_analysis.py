from pathlib import Path
import pandas as pd
import json
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "results" / "E3"
OUT = ROOT / "results" / "E4B"
OUT.mkdir(parents=True, exist_ok=True)

a = pd.read_csv(
    SRC / "e3_qwen2.5_3b_1000_results.csv"
)
b = pd.read_csv(
    SRC / "e4a_qwen2.5_3b_1000_results.csv"
)

assert len(a) == len(b) == 1000
assert a.sample_id.is_unique
assert b.sample_id.is_unique
assert set(a.sample_id) == set(b.sample_id)

df = a.merge(
    b, on="sample_id",
    suffixes=("_e3", "_e4a"),
    validate="one_to_one"
)

assert (df.y_true_e3 == df.y_true_e4a).all()
assert (df.detector_prediction_e3 ==
        df.detector_prediction_e4a).all()
assert (df.benchmark_group_e3 ==
        df.benchmark_group_e4a).all()
assert df.valid_decision_e3.all()
assert df.valid_decision_e4a.all()

y = df.y_true_e3
p = df.llm_prediction_e3
q = df.llm_prediction_e4a

c3 = p == y
c4 = q == y

df["prediction_changed"] = p != q
df["both_correct"] = c3 & c4
df["both_wrong"] = ~c3 & ~c4
df["improved"] = ~c3 & c4
df["degraded"] = c3 & ~c4

improved = int(df.improved.sum())
degraded = int(df.degraded.sum())

summary = {
    "cases": len(df),
    "e3_accuracy": float(c3.mean()),
    "e4a_accuracy": float(c4.mean()),
    "accuracy_change_pp": float(
        100 * (c4.mean() - c3.mean())
    ),
    "prediction_changes": int(
        df.prediction_changed.sum()
    ),
    "both_correct": int(df.both_correct.sum()),
    "both_wrong": int(df.both_wrong.sum()),
    "improved": improved,
    "degraded": degraded,
    "e3_attack_rate": float((p == 1).mean()),
    "e4a_attack_rate": float((q == 1).mean()),
    "e3_false_positive_rate": float(
        (p[y == 0] == 1).mean()
    ),
    "e4a_false_positive_rate": float(
        (q[y == 0] == 1).mean()
    ),
    "e3_false_negative_rate": float(
        (p[y == 1] == 0).mean()
    ),
    "e4a_false_negative_rate": float(
        (q[y == 1] == 0).mean()
    ),
    "mcnemar_exact_p": float(
        binomtest(improved, improved + degraded,
                  0.5).pvalue
    ) if improved + degraded else 1.0
}

groups = df.groupby("benchmark_group_e3").agg(
    cases=("sample_id", "count"),
    changed=("prediction_changed", "sum"),
    improved=("improved", "sum"),
    degraded=("degraded", "sum"),
    both_correct=("both_correct", "sum"),
    both_wrong=("both_wrong", "sum")
)

df.to_csv(OUT / "paired_results.csv", index=False)
groups.to_csv(OUT / "groupwise_conflicts.csv")

with open(OUT / "e4b_summary.json", "w") as f:
    json.dump(summary, f, indent=2)

print("\nE4-B PAIRED CONFLICT ANALYSIS")
print(json.dumps(summary, indent=2))
print("\nGROUP-WISE RESULTS")
print(groups.to_string())
print("\nE4-B COMPLETE")
