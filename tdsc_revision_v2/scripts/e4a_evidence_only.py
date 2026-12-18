import json
import time
import argparse
import hashlib
import urllib.request
from pathlib import Path

import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "E3"

parser = argparse.ArgumentParser()
parser.add_argument("--limit", type=int, default=10)
parser.add_argument("--model", default="qwen2.5:3b")
args = parser.parse_args()

MODEL = args.model
API = "http://127.0.0.1:11434/api/generate"

cases = [
    json.loads(line)
    for line in
    (OUT / "benchmark_inputs.jsonl")
    .read_text(encoding="utf-8").splitlines()
    if line.strip()
]

truth = pd.read_csv(
    OUT / "benchmark_ground_truth.csv"
).set_index("sample_id")

cases = cases[:args.limit]

safe_model = MODEL.replace(":", "_").replace("/", "_")

output = OUT / f"e4a_{safe_model}_responses.jsonl"

SYSTEM = """You are a network security incident triage assistant.

Assess the supplied network flow evidence.

Assess the network flow using the supplied features.
Base your decision only on the supplied network evidence.

Classify the network flow as:
0 = benign
1 = attack

Return a JSON object containing exactly:
decision: integer 0 or 1
confidence: number between 0 and 1
reason: concise evidence-based explanation of at most 30 words
cited_features: list of 3 to 5 relevant feature names supporting your decision. Never list all available features.

Do not invent feature values.
Use only the supplied evidence.
"""

OPTIONS = {
    "temperature": 0,
    "seed": 42,
    "num_ctx": 4096,
    "num_predict": 512
}

config = {
    "model": MODEL,
    "system": SYSTEM,
    "options": OPTIONS,
    "format": "json",
    "input_sha256": hashlib.sha256(
        (OUT / "benchmark_inputs.jsonl").read_bytes()
    ).hexdigest()
}

config_file = OUT / f"e4a_{safe_model}_config.json"

if config_file.exists():
    assert json.loads(
        config_file.read_text(encoding="utf-8")
    ) == config, "Configuration changed"

else:
    config_file.write_text(
        json.dumps(config, indent=2),
        encoding="utf-8"
    )

completed = {}

if output.exists():
    for line in output.read_text(
        encoding="utf-8"
    ).splitlines():
        if line.strip():
            row = json.loads(line)
            completed[row["sample_id"]] = row

print("E3 LLM EVALUATION", flush=True)
print("Model:", MODEL, flush=True)
print("Requested cases:", len(cases), flush=True)
print("Existing responses:", len(completed), flush=True)

for i, case in enumerate(cases, 1):

    sid = case["sample_id"]

    if sid in completed:
        continue

    evidence = {
        k: v for k, v in case.items()
        if k not in {
            "sample_id", "y_pred",
            "p_attack", "confidence"
        }
    }

    payload = {
        "detector": {
            "prediction": int(case["y_pred"]),
            "attack_probability": case["p_attack"],
            "confidence": case["confidence"]
        },
        "network_flow_evidence": evidence
    }

    payload = {"network_flow_evidence": evidence}
    request = {
        "model": MODEL,
        "system": SYSTEM,
        "prompt": json.dumps(payload),
        "stream": False,
        "format": "json",
        "keep_alive": "30m",
        "options": OPTIONS
    }

    req = urllib.request.Request(
        API,
        data=json.dumps(request).encode("utf-8"),
        headers={"Content-Type": "application/json"}
    )

    start = time.perf_counter()

    try:
        with urllib.request.urlopen(
            req, timeout=180
        ) as response:
            result = json.loads(response.read())

    except Exception as exc:
        print("API ERROR:", sid, str(exc), flush=True)
        print("Restart script to resume.", flush=True)
        raise

    elapsed = time.perf_counter() - start
    raw = result.get("response", "")

    decision = None
    confidence = None
    cited = []
    schema_valid = False
    citation_valid = False

    try:
        parsed = json.loads(raw)

        decision = parsed["decision"]
        confidence = parsed["confidence"]
        cited = parsed["cited_features"]

        schema_valid = (
            set(parsed) == {
                "decision", "confidence",
                "reason", "cited_features"
            }
            and type(decision) is int
            and decision in [0, 1]
            and type(confidence) in [int, float]
            and 0 <= confidence <= 1
            and isinstance(parsed["reason"], str)
            and bool(parsed["reason"].strip())
            and isinstance(cited, list)
            and all(isinstance(x, str) for x in cited)
        )

        citation_valid = (
            schema_valid
            and 3 <= len(cited) <= 5
            and all(x in evidence for x in cited)
        )

    except Exception:
        pass

    valid_decision = (
        type(decision) is int
        and decision in [0, 1]
    )

    y = int(truth.loc[sid, "y_true"])
    detector = int(case["y_pred"])

    row = {
        "sample_id": sid,
        "model": MODEL,
        "benchmark_group": str(
            truth.loc[sid, "benchmark_group"]
        ),
        "y_true": y,
        "detector_prediction": detector,
        "detector_confidence": case["confidence"],
        "llm_prediction": decision if valid_decision else None,
        "llm_confidence": confidence if schema_valid else None,
        "schema_valid": schema_valid,
        "citation_valid": citation_valid,
        "valid_decision": valid_decision,
        "detector_correct": detector == y,
        "llm_correct": valid_decision and decision == y,
        "agreement": valid_decision and decision == detector,
        "error_corrected": (
            valid_decision and detector != y and decision == y
        ),
        "error_propagated": (
            valid_decision and detector != y and decision == detector
        ),
        "new_error": (
            valid_decision and detector == y and decision != y
        ),
        "latency_seconds": elapsed,
        "prompt_tokens": result.get("prompt_eval_count", 0),
        "generated_tokens": result.get("eval_count", 0),
        "done_reason": result.get("done_reason"),
        "raw_response": raw
    }

    with output.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")

    completed[sid] = row

    print(
        f"[{i}/{len(cases)}] {sid} "
        f"IDS={detector} LLM={row['llm_prediction']} "
        f"valid={schema_valid} "
        f"time={elapsed:.2f}s",
        flush=True
    )

rows = [
    completed[c["sample_id"]]
    for c in cases
    if c["sample_id"] in completed
]

df = pd.DataFrame(rows)

errors = df[~df.detector_correct]
correct = df[df.detector_correct]
valid = df[df.valid_decision]

def rate(series):
    return float(series.mean()) if len(series) else None

summary = {
    "model": MODEL,
    "cases": len(df),
    "valid_decisions": int(df.valid_decision.sum()),
    "detector_accuracy": rate(df.detector_correct),
    "llm_accuracy_all_cases": rate(df.llm_correct),
    "llm_accuracy_valid_cases": rate(valid.llm_correct),
    "agreement_valid_cases": rate(valid.agreement),
    "schema_compliance": rate(df.schema_valid),
    "citation_name_compliance": rate(df.citation_valid),
    "natural_detector_errors": len(errors),
    "errors_corrected": int(df.error_corrected.sum()),
    "error_correction_rate": rate(errors.error_corrected),
    "errors_propagated": int(df.error_propagated.sum()),
    "error_propagation_rate": rate(errors.error_propagated),
    "new_errors": int(df.new_error.sum()),
    "new_error_rate": rate(correct.new_error),
    "mean_latency_seconds": float(df.latency_seconds.mean()),
    "median_latency_seconds": float(df.latency_seconds.median()),
    "p95_latency_seconds": float(
        np.percentile(df.latency_seconds, 95)
    )
}

df.to_csv(
    OUT / f"e4a_{safe_model}_{args.limit}_results.csv",
    index=False
)

with open(
    OUT / f"e4a_{safe_model}_{args.limit}_summary.json",
    "w"
) as f:
    json.dump(summary, f, indent=2)

print("\nE3 RESULTS")
print(json.dumps(summary, indent=2))

print("\nGROUP-WISE RESULTS")

print(df.groupby("benchmark_group").agg(
    cases=("sample_id", "count"),
    accuracy=("llm_correct", "mean"),
    agreement=("agreement", "mean"),
    corrected=("error_corrected", "sum"),
    propagated=("error_propagated", "sum"),
    new_errors=("new_error", "sum")
).to_string())

print("\nE3 RUN COMPLETE")


