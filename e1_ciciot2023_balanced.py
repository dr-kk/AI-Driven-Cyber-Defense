
import argparse, json, math, random, time, gc
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_auc_score
)
from sklearn.ensemble import RandomForestClassifier

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from xgboost import XGBClassifier


BENIGN_TOKENS = {"benign", "benigntraffic", "normal", "normaltraffic", "0", "benign_traffic"}


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def find_label_col(cols):
    for c in cols:
        if str(c).strip().lower() in {"label", "attack", "class"}:
            return c
    raise ValueError(f"Could not detect label column. First columns: {list(cols)[:20]}")


def benign_mask(series):
    return series.astype(str).str.strip().str.lower().isin(BENIGN_TOKENS)


def first_pass_counts(files):
    stats = []
    total_benign = 0
    total_attack = 0

    for i, fp in enumerate(files, 1):
        lab = pd.read_csv(
            fp,
            low_memory=False,
            usecols=lambda c: str(c).strip().lower() in {"label", "attack", "class"}
        )
        lc = find_label_col(lab.columns)
        bm = benign_mask(lab[lc])
        b = int(bm.sum())
        a = int(len(lab) - b)
        stats.append((fp, b, a))
        total_benign += b
        total_attack += a
        print(f"[count {i:02d}/{len(files)}] {fp.name}: benign={b:,} attack={a:,}")
        del lab, bm
        gc.collect()

    return stats, total_benign, total_attack


def proportional_allocations(stats, target_attack):
    total_attack = sum(a for _, _, a in stats)
    raw = [target_attack * a / total_attack for _, _, a in stats]
    alloc = [int(math.floor(x)) for x in raw]
    remainder = target_attack - sum(alloc)

    order = np.argsort([x - math.floor(x) for x in raw])[::-1]
    for idx in order[:remainder]:
        alloc[int(idx)] += 1

    # Guard against asking for more attacks than exist in a file.
    for i, (_, _, a) in enumerate(stats):
        alloc[i] = min(alloc[i], a)

    # If clipping occurred (unlikely), redistribute remaining quota.
    deficit = target_attack - sum(alloc)
    if deficit > 0:
        for i, (_, _, a) in enumerate(stats):
            spare = a - alloc[i]
            take = min(spare, deficit)
            alloc[i] += take
            deficit -= take
            if deficit == 0:
                break
    return alloc


def build_balanced_dataset(root, seed=42):
    files = sorted(Path(root).rglob("Merged*.csv"))
    if not files:
        files = sorted(Path(root).rglob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No CSV files under {root}")

    stats, total_benign, total_attack = first_pass_counts(files)
    per_class = min(total_benign, total_attack)
    alloc_attack = proportional_allocations(stats, per_class)

    print(
        f"\nFull distribution: benign={total_benign:,} attack={total_attack:,}; "
        f"balanced target={per_class:,} per class ({2*per_class:,} total)"
    )

    parts = []
    rng = np.random.RandomState(seed)

    for i, ((fp, bcount, acount), attack_keep) in enumerate(zip(stats, alloc_attack), 1):
        df = pd.read_csv(fp, low_memory=False)
        df.columns = [str(c).strip() for c in df.columns]
        lc = find_label_col(df.columns)
        bm = benign_mask(df[lc])

        benign_df = df.loc[bm].copy()  # keep every benign row
        attack_df = df.loc[~bm]

        if attack_keep < len(attack_df):
            rs = int(rng.randint(0, 2**31 - 1))
            attack_df = attack_df.sample(n=attack_keep, random_state=rs)

        keep = pd.concat([benign_df, attack_df], ignore_index=True)
        keep["_source_file"] = fp.name
        parts.append(keep)

        print(
            f"[sample {i:02d}/{len(files)}] {fp.name}: "
            f"benign={len(benign_df):,} attack={len(attack_df):,}"
        )

        del df, benign_df, attack_df, keep, bm
        gc.collect()

    data = pd.concat(parts, ignore_index=True)

    lc = find_label_col(data.columns)
    y = (~benign_mask(data[lc])).astype(np.int64).to_numpy()

    # Shuffle once after class-balanced construction.
    order = np.random.RandomState(seed).permutation(len(data))
    data = data.iloc[order].reset_index(drop=True)
    y = y[order]

    return data, y


def prepare_features(df):
    lc = find_label_col(df.columns)
    Xdf = df.drop(columns=[lc, "_source_file"], errors="ignore").copy()
    Xdf = Xdf.replace([np.inf, -np.inf], np.nan)

    numeric_cols = []
    for c in Xdf.columns:
        s = pd.to_numeric(Xdf[c], errors="coerce")
        if s.notna().mean() >= 0.95:
            Xdf[c] = s
            numeric_cols.append(c)

    Xdf = Xdf[numeric_cols]
    keep = [
        c for c in Xdf.columns
        if Xdf[c].notna().sum() > 1 and Xdf[c].nunique(dropna=True) > 1
    ]
    return Xdf[keep].to_numpy(dtype=np.float32), keep


def split_dataset(X, y, seed):
    Xtr, Xtmp, ytr, ytmp = train_test_split(
        X, y, test_size=0.30, random_state=seed, stratify=y, shuffle=True
    )
    Xva, Xte, yva, yte = train_test_split(
        Xtmp, ytmp, test_size=0.50, random_state=seed, stratify=ytmp, shuffle=True
    )
    return (Xtr, ytr), (Xva, yva), (Xte, yte)


def preprocess(train, val, test):
    Xtr, ytr = train
    Xva, yva = val
    Xte, yte = test
    pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    Xtr = pipe.fit_transform(Xtr).astype(np.float32)
    Xva = pipe.transform(Xva).astype(np.float32)
    Xte = pipe.transform(Xte).astype(np.float32)
    return (Xtr, ytr), (Xva, yva), (Xte, yte)


def calc_metrics(y, pred, score):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1_binary": float(f1_score(y, pred, zero_division=0)),
        "f1_macro": float(f1_score(y, pred, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(y, pred, average="weighted", zero_division=0)),
        "fpr": float(fp / max(fp + tn, 1)),
        "tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn),
        "auroc": float(roc_auc_score(y, score))
    }


class TabTransformer(nn.Module):
    def __init__(self, d, emb=32, heads=4, layers=1):
        super().__init__()
        self.v = nn.Linear(1, emb)
        self.pos = nn.Parameter(torch.zeros(1, d, emb))
        layer = nn.TransformerEncoderLayer(
            d_model=emb, nhead=heads, dim_feedforward=emb*4,
            dropout=0.1, batch_first=True, norm_first=True
        )
        self.enc = nn.TransformerEncoder(layer, layers)
        self.norm = nn.LayerNorm(emb)
        self.fc = nn.Linear(emb, 1)

    def forward(self, x):
        z = self.v(x.unsqueeze(-1)) + self.pos[:, :x.size(1)]
        z = self.enc(z).mean(dim=1)
        return self.fc(self.norm(z)).squeeze(-1)


def train_transformer(model, train, val, test, epochs, batch, lr, device):
    Xtr, ytr = train
    Xva, yva = val
    Xte, yte = test

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    dl = DataLoader(
        TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(ytr.astype(np.float32))),
        batch_size=batch, shuffle=True
    )
    vdl = DataLoader(
        TensorDataset(torch.from_numpy(Xva), torch.from_numpy(yva.astype(np.float32))),
        batch_size=batch*2, shuffle=False
    )
    tdl = DataLoader(
        TensorDataset(torch.from_numpy(Xte), torch.from_numpy(yte.astype(np.float32))),
        batch_size=batch*2, shuffle=False
    )

    model.to(device)
    best = -1
    best_state = None

    for ep in range(1, epochs+1):
        model.train()
        losses = []
        for xb, yb in dl:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())

        model.eval()
        vy, vp = [], []
        with torch.no_grad():
            for xb, yb in vdl:
                probs = torch.sigmoid(model(xb.to(device))).cpu().numpy()
                vy.extend(yb.numpy().astype(int))
                vp.extend((probs >= 0.5).astype(int))
        mf1 = f1_score(vy, vp, average="macro", zero_division=0)
        print(f"epoch={ep:02d} loss={np.mean(losses):.5f} val_macro_f1={mf1:.5f}")

        if mf1 > best:
            best = mf1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.to(device).eval()

    yy, pp, ss = [], [], []
    t0 = time.perf_counter()
    with torch.no_grad():
        for xb, yb in tdl:
            probs = torch.sigmoid(model(xb.to(device))).cpu().numpy()
            yy.extend(yb.numpy().astype(int))
            pp.extend((probs >= 0.5).astype(int))
            ss.extend(probs)

    return np.array(yy), np.array(pp), np.array(ss), time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--model", required=True, choices=["xgb", "transformer"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--results", default="results_ciciot2023_balanced")
    args = ap.parse_args()

    seed_all(args.seed)

    df, y = build_balanced_dataset(args.data_root, args.seed)
    X, features = prepare_features(df)
    del df
    gc.collect()

    print(
        f"\nBALANCED DATASET: samples={len(y):,} features={len(features)} "
        f"attack_rate={y.mean():.4f}"
    )

    train, val, test = split_dataset(X, y, args.seed)
    print(
        f"train={len(train[1]):,}({train[1].mean():.4f}) "
        f"val={len(val[1]):,}({val[1].mean():.4f}) "
        f"test={len(test[1]):,}({test[1].mean():.4f})"
    )

    train, val, test = preprocess(train, val, test)
    Xtr, ytr = train
    Xte, yte = test

    t0 = time.perf_counter()

    if args.model == "xgb":
        model = XGBClassifier(
            n_estimators=500, max_depth=8, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8,
            eval_metric="logloss", tree_method="hist",
            random_state=args.seed, n_jobs=-1
        )
        model.fit(Xtr, ytr)
        pred = model.predict(Xte)
        score = model.predict_proba(Xte)[:, 1]
        yy = yte
        infer = None

    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"device={device}")
        model = TabTransformer(Xtr.shape[1])
        yy, pred, score, infer = train_transformer(
            model, train, val, test,
            args.epochs, args.batch_size, args.lr, device
        )

    out = calc_metrics(yy, pred, score)
    out.update({
        "dataset": "CICIoT2023",
        "distribution": "balanced",
        "model": args.model,
        "seed": args.seed,
        "samples": int(len(y)),
        "features": int(len(features)),
        "attack_rate": float(y.mean()),
        "seconds": float(time.perf_counter() - t0),
        "test_inference_seconds": infer
    })

    print(json.dumps(out, indent=2))

    rd = Path(args.results)
    rd.mkdir(parents=True, exist_ok=True)
    stem = f"ciciot2023_balanced_{args.model}_seed{args.seed}"
    (rd / f"{stem}_metrics.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
