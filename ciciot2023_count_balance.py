
import argparse, json, random, math, gc
from pathlib import Path
import numpy as np
import pandas as pd

def find_label_col(cols):
    for c in cols:
        if str(c).strip().lower() in {"label","attack","class"}:
            return c
    raise ValueError(f"Could not find label column. First columns: {list(cols)[:20]}")

def is_benign(s):
    x = s.astype(str).str.strip().str.lower()
    benign_tokens = {"benign","benigntraffic","normal","normaltraffic","0","benign_traffic"}
    return x.isin(benign_tokens)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="ciciot2023_balance_summary.json")
    args = ap.parse_args()

    files = sorted(Path(args.data_root).rglob("Merged*.csv"))
    if not files:
        files = sorted(Path(args.data_root).rglob("*.csv"))
    if not files:
        raise FileNotFoundError(args.data_root)

    total = 0
    benign = 0
    attacks = 0
    per_file = []

    for i, fp in enumerate(files, 1):
        df = pd.read_csv(fp, low_memory=False, usecols=lambda c: str(c).strip().lower() in {"label","attack","class"})
        lc = find_label_col(df.columns)
        b = int(is_benign(df[lc]).sum())
        n = len(df)
        a = n - b
        total += n
        benign += b
        attacks += a
        per_file.append({"file": fp.name, "rows": n, "benign": b, "attack": a})
        print(f"[{i:02d}/{len(files)}] {fp.name}: rows={n:,} benign={b:,} attack={a:,}")
        del df
        gc.collect()

    max_balanced_per_class = min(benign, attacks)
    summary = {
        "files": len(files),
        "total_rows": total,
        "benign_rows": benign,
        "attack_rows": attacks,
        "benign_rate": benign / max(total,1),
        "attack_rate": attacks / max(total,1),
        "max_balanced_per_class": max_balanced_per_class,
        "max_balanced_total": 2 * max_balanced_per_class,
        "per_file": per_file,
    }

    print("\nSUMMARY")
    print(json.dumps({k:v for k,v in summary.items() if k!="per_file"}, indent=2))
    Path(args.out).write_text(json.dumps(summary, indent=2), encoding="utf-8")

if __name__ == "__main__":
    main()
