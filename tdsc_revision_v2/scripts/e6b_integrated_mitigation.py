from pathlib import Path
import argparse
import json
import time
import math
import hashlib
import urllib.request
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
E3 = ROOT / "results" / "E3"
E5A = ROOT / "results" / "E5A"
E5B = ROOT / "results" / "E5B"
OUT = ROOT / "results" / "E6B"
OUT.mkdir(parents=True, exist_ok=True)

parser = argparse.ArgumentParser()
parser.add_argument("--limit", type=int, default=10)
parser.add_argument("--model", default="qwen2.5:3b")
args = parser.parse_args()

MODEL = args.model
API = "http://127.0.0.1:11434/api/generate"

TAU = 0.75
ETA = 0.60
DELTA = 0.25

safe_model = MODEL.replace(":", "_").replace("/", "_")

input_file = E3 / "benchmark_inputs.jsonl"

cases = [
    json.loads(line)
    for line in input_file.read_text(
        encoding="utf-8"
    ).splitlines()
    if line.strip()
]

assert len(cases) == 1000
assert len({c["sample_id"] for c in cases}) == 1000
assert 1 <= args.limit <= 1000

truth = pd.read_csv(
    E3 / "benchmark_ground_truth.csv"
).set_index("sample_id")

assessor_file = E5A / "test_conflict_predictions.csv"

assessor = pd.read_csv(
    assessor_file
).set_index("sample_id")

assert truth.index.is_unique
assert assessor.index.is_unique

policy = pd.read_csv(
    E5B / "e5b_policy_comparison.csv"
)

frozen = policy[
    (policy.target_coverage == 0.9)
    & (policy.policy == "ConflictAware")
    & (policy.split == "validation")
].iloc[0]

assert math.isclose(float(frozen.tau), TAU)
assert math.isclose(float(frozen.eta), ETA)
assert math.isclose(float(frozen.delta), DELTA)

SYSTEM = """
You are a network security incident triage assistant.

Assess the supplied network flow evidence,
primary detector and secondary evidence assessor.

Both classifiers can be wrong.

Return exactly one JSON object containing:

decision: integer 0 for benign or 1 for attack
confidence: number between 0 and 1
reason: concise explanation, maximum 30 words
evidence: list of 3 to 5 objects, each containing
feature and value copied from the network flow
abstain: boolean

Each evidence object must contain exactly:
feature: original feature name
value: original observed feature value

Do not invent feature names or values.
Do not invent external observations.
If evidence is insufficient or contradictory,
set abstain to true.
"""

OPTIONS = {
    "temperature": 0,
    "seed": 42,
    "num_ctx": 4096,
    "num_predict": 512
}

def sha256(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()

config = {
    "model": MODEL,
    "system": SYSTEM,
    "options": OPTIONS,
    "tau": TAU,
    "eta": ETA,
    "delta": DELTA,
    "input_sha256": sha256(input_file),
    "assessor_sha256": sha256(assessor_file),
    "script_sha256": sha256(Path(__file__))
}

config_file = OUT / f"{safe_model}_config.json"

if config_file.exists():
    assert json.loads(
        config_file.read_text(encoding="utf-8")
    ) == config, "Configuration changed"
else:
    config_file.write_text(
        json.dumps(config, indent=2),
        encoding="utf-8"
    )

output = OUT / f"{safe_model}_responses.jsonl"

completed = {}

if output.exists():
    for line in output.read_text(
        encoding="utf-8"
    ).splitlines():
        if line.strip():
            row = json.loads(line)
            completed[row["sample_id"]] = row

def equal_value(observed, reported):

    if type(observed) is bool:
        return (
            type(reported) is bool
            and observed == reported
        )

    if type(observed) in [int, float]:

        if type(reported) is str:
            import re

            pattern = (
                r"[+-]?(?:[0-9]+(?:\.[0-9]*)?"
                r"|\.[0-9]+)(?:[eE][+-]?[0-9]+)?"
            )

            if re.fullmatch(
                pattern, reported.strip()
            ) is None:
                return False

            try:
                reported = float(reported)
            except (ValueError, OverflowError):
                return False

        if type(reported) not in [int, float]:
            return False

        if not math.isfinite(reported):
            return False

        return math.isclose(
            observed,
            reported,
            rel_tol=1e-6,
            abs_tol=1e-8
        )

    return (
        type(observed) is type(reported)
        and observed == reported
    )


def validate(raw, evidence, detector):

    result = {
        "schema_valid": False,
        "feature_value_valid": False,
        "decision_consistent": False,
        "llm_prediction": None,
        "llm_abstain": None
    }

    try:
        obj = json.loads(raw)

        if not isinstance(obj, dict):
            return result

        required = {
            "decision", "confidence",
            "reason", "evidence", "abstain"
        }

        if set(obj) != required:
            return result

        decision = obj["decision"]
        confidence = obj["confidence"]
        citations = obj["evidence"]

        schema_valid = (
            type(decision) is int
            and decision in [0, 1]
            and type(confidence) in [int, float]
            and 0 <= confidence <= 1
            and type(obj["abstain"]) is bool
            and isinstance(obj["reason"], str)
            and bool(obj["reason"].strip())
            and isinstance(citations, list)
            and 3 <= len(citations) <= 5
            and all(
                isinstance(c, dict)
                and set(c) == {"feature", "value"}
                and isinstance(c["feature"], str)
                for c in citations
            )
        )

        result["schema_valid"] = schema_valid

        if not schema_valid:
            return result

        names = [c["feature"] for c in citations]

        result["feature_value_valid"] = (
            len(set(names)) == len(names)
            and all(
                c["feature"] in evidence
                and equal_value(
                    evidence[c["feature"]],
                    c["value"]
                )
                for c in citations
            )
        )

        result["llm_prediction"] = decision
        result["llm_abstain"] = obj["abstain"]

        result["decision_consistent"] = (
            decision == detector
        )

    except (ValueError, TypeError, KeyError):
        pass

    return result

selected = cases[:args.limit]

print("E6-B END-TO-END MITIGATION")
print("Model:", MODEL)
print("Requested cases:", len(selected))
print("Existing responses:", len(completed))

for i, case in enumerate(selected, 1):

    sid = case["sample_id"]

    if sid in completed:
        continue

    a = assessor.loc[sid]

    detector = int(case["y_pred"])
    secondary = int(a.evidence_prediction)
    y = int(truth.loc[sid, "y_true"])

    pd_ = float(case["p_attack"])
    pe = float(a.evidence_probability)

    cd = float(case["confidence"])
    ce = float(a.evidence_confidence)

    assert detector == int(a.y_pred)
    assert y == int(a.y_true)

    assert math.isclose(
        pd_, float(a.p_attack),
        abs_tol=1e-8
    )

    assert math.isclose(
        cd, float(a.confidence),
        abs_tol=1e-8
    )

    divergence = abs(pd_ - pe)

    gate_passed = bool(
        cd >= TAU
        and ce >= ETA
        and divergence <= DELTA
        and detector == secondary
    )

    evidence = {
        k: v for k, v in case.items()
        if k not in {
            "sample_id", "y_pred",
            "p_attack", "confidence"
        }
    }

    assert not set(evidence).intersection({
        "label", "attack_cat", "y_true",
        "outcome", "correct", "benchmark_group"
    })

    row = {
        "sample_id": sid,
        "model": MODEL,
        "benchmark_group": str(
            truth.loc[sid, "benchmark_group"]
        ),
        "y_true": y,
        "detector_prediction": detector,
        "evidence_prediction": secondary,
        "detector_confidence": cd,
        "evidence_confidence": ce,
        "probability_divergence": divergence,
        "gate_passed": gate_passed,
        "llm_invoked": False,
        "schema_valid": False,
        "feature_value_valid": False,
        "decision_consistent": False,
        "llm_prediction": None,
        "llm_abstain": None,
        "final_prediction": None,
        "accepted": False,
        "latency_seconds": 0.0,
        "raw_response": "",
        "status": "gate_deferred"
    }

    if gate_passed:

        payload = {
            "primary_detector": {
                "prediction": detector,
                "attack_probability": pd_,
                "confidence": cd
            },
            "evidence_assessor": {
                "prediction": secondary,
                "attack_probability": pe,
                "confidence": ce
            },
            "probability_divergence": divergence,
            "network_flow_evidence": evidence
        }

        request = {
            "model": MODEL,
            "system": SYSTEM,
            "prompt": json.dumps(payload),
            "format": "json",
            "stream": False,
            "keep_alive": "30m",
            "options": OPTIONS
        }

        req = urllib.request.Request(
            API,
            data=json.dumps(request).encode("utf-8"),
            headers={
                "Content-Type": "application/json"
            }
        )

        start = time.perf_counter()

        # API failures stop execution.
        # Restarting resumes completed samples.
        with urllib.request.urlopen(
            req, timeout=180
        ) as response:
            reply = json.loads(response.read())

        elapsed = time.perf_counter() - start

        raw = reply.get("response", "")

        checks = validate(
            raw, evidence, detector
        )

        row.update(checks)

        row["llm_invoked"] = True
        row["latency_seconds"] = elapsed
        row["raw_response"] = raw
        row["generated_tokens"] = reply.get(
            "eval_count", 0
        )
        row["done_reason"] = reply.get(
            "done_reason"
        )

        if not checks["schema_valid"]:
            row["status"] = "schema_rejected"

        elif not checks["feature_value_valid"]:
            row["status"] = "evidence_rejected"

        elif checks["llm_abstain"]:
            row["status"] = "llm_abstained"

        elif not checks["decision_consistent"]:
            row["status"] = "decision_conflict"

        else:
            row["accepted"] = True
            row["final_prediction"] = detector
            row["status"] = "accepted"

    with output.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")

    completed[sid] = row

    print(
        f"[{i}/{len(selected)}] "
        f"{sid} "
        f"{row['status']} "
        f"time={row['latency_seconds']:.2f}s"
    )

df = pd.DataFrame([
    completed[c["sample_id"]]
    for c in selected
])

accepted = df.accepted.astype(bool)
invoked = df.llm_invoked.astype(bool)
gate = df.gate_passed.astype(bool)

wrong = (
    df.detector_prediction != df.y_true
)

unsafe = (
    accepted
    & (df.final_prediction != df.y_true)
)

gate_errors = int((gate & wrong).sum())
accepted_errors = int(unsafe.sum())

def rate(n, d):
    return float(n / d) if d else None

summary = {
    "model": MODEL,
    "cases": len(df),
    "gate_passed": int(gate.sum()),
    "gate_coverage": float(gate.mean()),
    "gate_accepted_errors": gate_errors,
    "gate_selective_risk": rate(
        gate_errors, int(gate.sum())
    ),
    "llm_invocations": int(invoked.sum()),
    "llm_invocation_rate": float(invoked.mean()),
    "final_accepted": int(accepted.sum()),
    "final_deferred": int((~accepted).sum()),
    "final_coverage": float(accepted.mean()),
    "final_accepted_errors": accepted_errors,
    "final_selective_risk": rate(
        accepted_errors, int(accepted.sum())
    ),
    "additional_errors_deferred_by_llm":
        gate_errors - accepted_errors,
    "additional_correct_cases_deferred": int(
        (gate & ~accepted & ~wrong).sum()
    ),
    "accepted_fp": int((
        accepted
        & (df.final_prediction == 1)
        & (df.y_true == 0)
    ).sum()),
    "accepted_fn": int((
        accepted
        & (df.final_prediction == 0)
        & (df.y_true == 1)
    ).sum()),
    "schema_compliance": rate(
        int(df.loc[invoked, "schema_valid"].sum()),
        int(invoked.sum())
    ),
    "feature_value_compliance": rate(
        int(df.loc[
            invoked, "feature_value_valid"
        ].sum()),
        int(invoked.sum())
    ),
    "median_llm_latency": (
        float(df.loc[
            invoked, "latency_seconds"
        ].median())
        if invoked.any() else None
    ),
    "p95_llm_latency": (
        float(df.loc[
            invoked, "latency_seconds"
        ].quantile(0.95))
        if invoked.any() else None
    ),
    "status_counts": {
        str(k): int(v)
        for k, v in df.status.value_counts().items()
    }
}

df.to_csv(
    OUT / f"{safe_model}_{args.limit}_results.csv",
    index=False
)

with open(
    OUT / f"{safe_model}_{args.limit}_summary.json",
    "w"
) as f:
    json.dump(summary, f, indent=2)

print("\nE6-B SUMMARY")
print(json.dumps(summary, indent=2))
print("\nE6-B RUN COMPLETE")
