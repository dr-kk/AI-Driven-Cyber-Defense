from pathlib import Path
import pandas as pd
import json

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "results" / "E3"
OUT = ROOT / "results" / "E4B"

original = (
    ROOT / "scripts" / "e4b_paired_analysis.py"
).read_text(encoding="utf-8-sig")

models = [
    "qwen2.5_3b",
    "llama3.2_3b",
    "qwen2.5_7b"
]

summaries = []

# Verify all input files before analysis
for model in models:
    for condition in ["e3", "e4a"]:
        path = SRC / f"{condition}_{model}_1000_results.csv"
        assert path.exists(), f"Missing: {path}"

for model in models:
    print(f"\n{'=' * 60}")
    print(f"MODEL: {model}")
    print("=" * 60)

    code = original.replace("qwen2.5_3b", model)

    code = code.replace(
        'OUT = ROOT / "results" / "E4B"',
        f'OUT = ROOT / "results" / "E4B" / "{model}"'
    )

    namespace = {
        "__file__": str(
            ROOT / "scripts" / "e4b_paired_analysis.py"
        ),
        "__name__": "__main__"
    }

    exec(compile(code, "e4b_paired_analysis.py", "exec"),
         namespace)

    summary = dict(namespace["summary"])
    summary["model"] = model
    summaries.append(summary)

results = pd.DataFrame(summaries)

# Holm correction across three model comparisons
p = results["mcnemar_exact_p"].to_numpy()
order = p.argsort()
adjusted = p.copy()
running_max = 0.0

for rank, idx in enumerate(order):
    value = min(1.0, (len(p) - rank) * p[idx])
    running_max = max(running_max, value)
    adjusted[idx] = running_max

results["holm_adjusted_p"] = adjusted
results["significant_after_holm"] = adjusted < 0.05

results.to_csv(
    OUT / "e4b_all_models_summary.csv",
    index=False
)

results.to_json(
    OUT / "e4b_all_models_summary.json",
    orient="records",
    indent=2
)

print("\nCONSOLIDATED E4B RESULTS")
print(results.to_string(index=False))
print("\nE4B ALL MODELS COMPLETE")
