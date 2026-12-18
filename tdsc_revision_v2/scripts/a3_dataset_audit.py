import hashlib
import json
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parent / "data" / "CICIDS2017"
OUT = ROOT / "results" / "A3"

OUT.mkdir(parents=True, exist_ok=True)

files = sorted(DATA.rglob("*.csv"))

assert len(files) == 8, (
    f"Expected 8 CSV files, found {len(files)}"
)

split_map = {
    "monday": "train",
    "tuesday": "train",
    "wednesday": "train",
    "thursday": "validation",
    "friday": "test"
}

manifest = []
label_rows = []
schemas = {}
split_counts = Counter()

for fp in files:

    day = fp.name.split("-")[0].lower()
    split = split_map[day]

    print("\nAUDITING:", fp.name)
    print("Assigned split:", split)

    h = hashlib.sha256()

    with fp.open("rb") as f:
        for block in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(block)

    labels = Counter()
    nrows = 0
    missing_labels = 0
    invalid_numeric = 0
    schema = None

    for df in pd.read_csv(
        fp,
        chunksize=100000,
        low_memory=False,
        encoding="latin1"
    ):

        df.columns = df.columns.str.strip()

        assert df.columns.is_unique

        label_col = next(
            c for c in df.columns
            if c.lower() == "label"
        )

        features = [
            c for c in df.columns
            if c != label_col
        ]

        if schema is None:
            schema = features

        assert schema == features

        missing_labels += int(
            df[label_col].isna().sum()
        )

        lab = (
            df[label_col]
            .fillna("__MISSING__")
            .astype(str)
            .str.strip()
        )

        labels.update(lab.tolist())

        numeric = df[features].apply(
            pd.to_numeric,
            errors="coerce"
        )

        invalid_numeric += int(
            (~np.isfinite(
                numeric.to_numpy(dtype=float)
            )).sum()
        )

        nrows += len(df)

    schemas[fp.name] = schema

    benign = sum(
        v for k, v in labels.items()
        if k.upper() == "BENIGN"
    )

    attack = nrows - benign - missing_labels

    split_counts[(split, "rows")] += nrows
    split_counts[(split, "benign")] += benign
    split_counts[(split, "attack")] += attack

    manifest.append({
        "File": fp.name,
        "Split": split,
        "Rows": nrows,
        "Benign": benign,
        "Attack": attack,
        "Features": len(schema),
        "Missing_labels": missing_labels,
        "Nonfinite_or_nonnumeric_cells":
            invalid_numeric,
        "SHA256": h.hexdigest()
    })

    for label, count in sorted(labels.items()):
        label_rows.append({
            "File": fp.name,
            "Split": split,
            "Label": label,
            "Count": count
        })

    print("Rows:", nrows)
    print("Benign:", benign)
    print("Attack candidates:", attack)
    print("Features:", len(schema))
    print("Missing labels:", missing_labels)
    print("Invalid numeric cells:", invalid_numeric)
    print("Labels:", dict(labels))

reference = next(iter(schemas.values()))

same_schema = all(
    cols == reference
    for cols in schemas.values()
)

summary = []

for split in ["train", "validation", "test"]:

    n = split_counts[(split, "rows")]
    b = split_counts[(split, "benign")]
    a = split_counts[(split, "attack")]

    summary.append({
        "Split": split,
        "Rows": n,
        "Benign": b,
        "Attack": a,
        "Attack_prior_pct": 100*a/n
    })

manifest_df = pd.DataFrame(manifest)
labels_df = pd.DataFrame(label_rows)
summary_df = pd.DataFrame(summary)

manifest_df.to_csv(
    OUT / "A3_CICIDS2017_manifest.csv",
    index=False
)

labels_df.to_csv(
    OUT / "A3_CICIDS2017_labels.csv",
    index=False
)

summary_df.to_csv(
    OUT / "A3_CICIDS2017_split_summary.csv",
    index=False
)

(OUT / "A3_CICIDS2017_schema.json").write_text(
    json.dumps(schemas, indent=2),
    encoding="utf-8"
)

print("\nTEMPORAL SPLIT SUMMARY")
print(summary_df.to_string(index=False))

print("\nLABEL DISTRIBUTION")
print(
    labels_df.groupby(
        ["Split", "Label"]
    )["Count"].sum().to_string()
)

print("\nTotal rows:", manifest_df.Rows.sum())
print("Identical feature schemas:", same_schema)
print("Total missing labels:",
      manifest_df.Missing_labels.sum())

assert same_schema, "Feature schema mismatch"
assert manifest_df.Missing_labels.sum() == 0

print("\nA3.1 DATASET AUDIT COMPLETE")

