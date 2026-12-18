import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
E1 = ROOT / "results" / "E1"
OUT = ROOT / "results" / "E3"

OUT.mkdir(parents=True, exist_ok=True)

SEED = 42

pred = pd.read_csv(E1 / "test_predictions.csv")
evidence = pd.read_csv(E1 / "test_evidence.csv")

assert pred.sample_id.is_unique
assert evidence.sample_id.is_unique
assert set(pred.sample_id) == set(evidence.sample_id)

assert not {
    "label", "attack_cat", "y_true", "correct", "outcome"
}.intersection(evidence.columns)

groups = [
    ("HC_TP", "TP", True, 250),
    ("HC_TN", "TN", True, 250),
    ("HC_FP", "FP", True, 250),
    ("HC_FN", "FN", True, 194),
    ("LC_FN", "FN", False, 56)
]

selected = []

for group, outcome, hc, count in groups:

    pool = pred[
        (pred.outcome == outcome) &
        (pred.high_confidence == hc)
    ]

    assert len(pool) >= count, group

    sample = pool.sample(
        n=count,
        random_state=SEED
    ).copy()

    sample["benchmark_group"] = group
    selected.append(sample)

benchmark = pd.concat(
    selected,
    ignore_index=True
)

benchmark = benchmark.sample(
    frac=1,
    random_state=SEED
).reset_index(drop=True)

assert len(benchmark) == 1000
assert benchmark.sample_id.is_unique

ground_truth = benchmark[
    [
        "sample_id",
        "y_true",
        "outcome",
        "correct",
        "benchmark_group"
    ]
]

ground_truth.to_csv(
    OUT / "benchmark_ground_truth.csv",
    index=False
)

detector = benchmark[
    [
        "sample_id",
        "y_pred",
        "p_attack",
        "confidence"
    ]
]

inputs = detector.merge(
    evidence,
    on="sample_id",
    how="left",
    validate="one_to_one"
)

inputs.to_json(
    OUT / "benchmark_inputs.jsonl",
    orient="records",
    lines=True
)

benchmark.to_csv(
    OUT / "benchmark_selection.csv",
    index=False
)

summary = {
    "dataset": "UNSW-NB15",
    "seed": SEED,
    "total_cases": len(benchmark),
    "natural_errors": int((~benchmark.correct).sum()),
    "high_confidence_errors": int(
        ((~benchmark.correct) &
         benchmark.high_confidence).sum()
    ),
    "groups": benchmark.benchmark_group.value_counts().to_dict()
}

with open(OUT / "benchmark_summary.json", "w") as f:
    json.dump(summary, f, indent=2)

print(json.dumps(summary, indent=2))
print("\nE3 BENCHMARK READY")
