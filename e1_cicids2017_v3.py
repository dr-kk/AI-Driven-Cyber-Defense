
import argparse, json, math, os, random, time
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_auc_score
)
from sklearn.ensemble import RandomForestClassifier

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

try:
    from xgboost import XGBClassifier
except Exception:
    XGBClassifier = None


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def find_label_col(cols):
    for c in cols:
        if c.strip().lower() in {"label", "class", "attack", "attack_cat"}:
            return c
    raise ValueError(f"Could not find label column. Columns include: {list(cols)[:20]}")


def load_cicids(root, max_rows=None):
    files = sorted(Path(root).rglob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No CSV files found under {root}")

    frames = []
    total = 0
    for fp in files:
        df = pd.read_csv(fp, low_memory=False)
        df.columns = [str(c).strip() for c in df.columns]
        label_col = find_label_col(df.columns)
        df["_source_file"] = fp.name
        frames.append(df)
        total += len(df)
        if max_rows and total >= max_rows:
            break

    df = pd.concat(frames, ignore_index=True)
    if max_rows:
        df = df.iloc[:max_rows].copy()

    label_col = find_label_col(df.columns)
    labels = df[label_col].astype(str).str.strip().str.upper()
    y = (~labels.isin({"BENIGN", "NORMAL", "0"})).astype(np.int64).values

    # Sort chronologically when a timestamp column is available.
    ts_candidates = [c for c in df.columns if c.strip().lower() in {"timestamp", "time stamp", "datetime", "date"}]
    if ts_candidates:
        tc = ts_candidates[0]
        parsed = pd.to_datetime(df[tc], errors="coerce", dayfirst=True)
        if parsed.notna().mean() > 0.8:
            df = df.assign(_parsed_ts=parsed).sort_values("_parsed_ts", kind="stable").reset_index(drop=True)
            labels = df[label_col].astype(str).str.strip().str.upper()
            y = (~labels.isin({"BENIGN", "NORMAL", "0"})).astype(np.int64).values

    drop_cols = {label_col, "_source_file", "_parsed_ts"}
    drop_cols.update(ts_candidates)

    # Numeric-only baseline avoids hidden categorical leakage and keeps protocols comparable.
    Xdf = df.drop(columns=[c for c in drop_cols if c in df.columns], errors="ignore")
    Xdf = Xdf.replace([np.inf, -np.inf], np.nan)

    numeric_cols = []
    for c in Xdf.columns:
        s = pd.to_numeric(Xdf[c], errors="coerce")
        if s.notna().mean() >= 0.95:
            Xdf[c] = s
            numeric_cols.append(c)

    Xdf = Xdf[numeric_cols]
    # Remove constants / near-empty columns using whole frame only for schema,
    # not value scaling. This does not use labels.
    keep = [c for c in Xdf.columns if Xdf[c].notna().sum() > 1 and Xdf[c].nunique(dropna=True) > 1]
    Xdf = Xdf[keep]

    return Xdf.values.astype(np.float32), y, keep


def split_dataset(X, y, mode="temporal", seed=42):
    """
    temporal:
        Preserve chronological/order structure and use 70/15/15.
        This is intentionally hard and may expose distribution shift.

    stratified:
        Reproducible in-distribution benchmark.
        First split 70/30, then split the remaining 30 equally into
        validation/test, preserving class proportions.
    """
    if mode == "temporal":
        n = len(X)
        a = int(0.70 * n)
        b = int(0.85 * n)
        return (X[:a], y[:a]), (X[a:b], y[a:b]), (X[b:], y[b:])

    if mode == "stratified":
        Xtr, Xtmp, ytr, ytmp = train_test_split(
            X, y,
            test_size=0.30,
            random_state=seed,
            stratify=y,
            shuffle=True,
        )
        Xva, Xte, yva, yte = train_test_split(
            Xtmp, ytmp,
            test_size=0.50,
            random_state=seed,
            stratify=ytmp,
            shuffle=True,
        )
        return (Xtr, ytr), (Xva, yva), (Xte, yte)

    raise ValueError(f"Unknown split mode: {mode}")


def preprocess(train, val, test):
    Xtr, ytr = train
    Xva, yva = val
    Xte, yte = test
    pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    Xtr = pipe.fit_transform(Xtr).astype(np.float32)
    Xva = pipe.transform(Xva).astype(np.float32)
    Xte = pipe.transform(Xte).astype(np.float32)
    return (Xtr, ytr), (Xva, yva), (Xte, yte), pipe


def metrics(y, pred, score=None):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0,1]).ravel()
    out = {
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1_binary": float(f1_score(y, pred, zero_division=0)),
        "f1_macro": float(f1_score(y, pred, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(y, pred, average="weighted", zero_division=0)),
        "fpr": float(fp / max(fp + tn, 1)),
        "tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn),
    }
    if score is not None and len(np.unique(y)) == 2:
        out["auroc"] = float(roc_auc_score(y, score))
    return out


class CNN1D(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1, 32, 5, padding=2), nn.ReLU(),
            nn.Conv1d(32, 64, 3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Dropout(0.2),
            nn.Linear(64, 1),
        )
    def forward(self, x):
        return self.net(x.unsqueeze(1)).squeeze(-1)


class CNNLSTM(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(1, 32, 3, padding=1), nn.ReLU(),
            nn.Conv1d(32, 64, 3, padding=1), nn.ReLU(),
        )
        self.lstm = nn.LSTM(input_size=64, hidden_size=64, num_layers=1, batch_first=True)
        self.fc = nn.Linear(64, 1)
    def forward(self, x):
        z = self.conv(x.unsqueeze(1)).transpose(1, 2)
        z, _ = self.lstm(z)
        return self.fc(z[:, -1]).squeeze(-1)


class TabTransformer(nn.Module):
    def __init__(self, d, emb=32, heads=4, layers=1):
        super().__init__()
        # Each scalar feature becomes one token.
        self.value_proj = nn.Linear(1, emb)
        self.pos = nn.Parameter(torch.zeros(1, d, emb))
        enc = nn.TransformerEncoderLayer(
            d_model=emb, nhead=heads, dim_feedforward=emb*4,
            dropout=0.1, batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(enc, num_layers=layers)
        self.norm = nn.LayerNorm(emb)
        self.fc = nn.Linear(emb, 1)
    def forward(self, x):
        z = self.value_proj(x.unsqueeze(-1)) + self.pos[:, :x.size(1)]
        z = self.encoder(z)
        z = self.norm(z.mean(dim=1))
        return self.fc(z).squeeze(-1)


def train_torch(model, train, val, test, epochs, batch_size, lr, device):
    Xtr, ytr = train
    Xva, yva = val
    Xte, yte = test

    n0 = max((ytr == 0).sum(), 1)
    n1 = max((ytr == 1).sum(), 1)
    pos_weight = torch.tensor([n0 / n1], dtype=torch.float32, device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    tr = TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(ytr.astype(np.float32)))
    va = TensorDataset(torch.from_numpy(Xva), torch.from_numpy(yva.astype(np.float32)))
    te = TensorDataset(torch.from_numpy(Xte), torch.from_numpy(yte.astype(np.float32)))
    dl = DataLoader(tr, batch_size=batch_size, shuffle=True)
    vdl = DataLoader(va, batch_size=batch_size*2, shuffle=False)
    tdl = DataLoader(te, batch_size=batch_size*2, shuffle=False)

    model.to(device)
    best = -1
    best_state = None

    for ep in range(1, epochs + 1):
        model.train()
        losses = []
        for xb, yb in dl:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            opt.step()
            losses.append(loss.item())

        model.eval()
        vp, vs, vy = [], [], []
        with torch.no_grad():
            for xb, yb in vdl:
                logits = model(xb.to(device))
                probs = torch.sigmoid(logits).cpu().numpy()
                vs.extend(probs.tolist())
                vp.extend((probs >= 0.5).astype(int).tolist())
                vy.extend(yb.numpy().astype(int).tolist())
        mf1 = f1_score(vy, vp, average="macro", zero_division=0)
        print(f"epoch={ep:02d} loss={np.mean(losses):.5f} val_macro_f1={mf1:.5f}")
        if mf1 > best:
            best = mf1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.to(device).eval()

    preds, scores, ys = [], [], []
    t0 = time.perf_counter()
    with torch.no_grad():
        for xb, yb in tdl:
            probs = torch.sigmoid(model(xb.to(device))).cpu().numpy()
            scores.extend(probs.tolist())
            preds.extend((probs >= 0.5).astype(int).tolist())
            ys.extend(yb.numpy().astype(int).tolist())
    infer_s = time.perf_counter() - t0
    return np.asarray(ys), np.asarray(preds), np.asarray(scores), infer_s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--model", required=True, choices=["rf","xgb","cnn","cnn_lstm","transformer"])
    ap.add_argument("--split", default="temporal", choices=["temporal","stratified"],
                    help="temporal=ordered 70/15/15; stratified=random class-preserving 70/15/15")
    ap.add_argument("--max-rows", type=int, default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--transformer-emb", type=int, default=32)
    ap.add_argument("--transformer-heads", type=int, default=4)
    ap.add_argument("--transformer-layers", type=int, default=1)
    ap.add_argument("--results", default="results")
    args = ap.parse_args()

    seed_all(args.seed)
    outdir = Path(args.results)
    outdir.mkdir(parents=True, exist_ok=True)

    X, y, features = load_cicids(args.data_root, args.max_rows)
    print(f"samples={len(y):,} features={X.shape[1]} attack_rate={y.mean():.4f}")
    train, val, test = split_dataset(X, y, mode=args.split, seed=args.seed)
    print(
        f"split={args.split} "
        f"train={len(train[1]):,}({train[1].mean():.4f} attack) "
        f"val={len(val[1]):,}({val[1].mean():.4f} attack) "
        f"test={len(test[1]):,}({test[1].mean():.4f} attack)"
    )
    train, val, test, _ = preprocess(train, val, test)

    Xtr, ytr = train
    Xva, yva = val
    Xte, yte = test

    t0 = time.perf_counter()

    if args.model == "rf":
        clf = RandomForestClassifier(
            n_estimators=300, class_weight="balanced_subsample",
            n_jobs=-1, random_state=args.seed, max_features="sqrt"
        )
        clf.fit(Xtr, ytr)
        pred = clf.predict(Xte)
        score = clf.predict_proba(Xte)[:,1]
        infer0 = time.perf_counter()
        _ = clf.predict(Xte)
        infer_s = time.perf_counter() - infer0
        yy = yte

    elif args.model == "xgb":
        if XGBClassifier is None:
            raise RuntimeError("xgboost is not installed.")
        n0 = max((ytr == 0).sum(), 1)
        n1 = max((ytr == 1).sum(), 1)
        clf = XGBClassifier(
            n_estimators=500, max_depth=8, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8,
            eval_metric="logloss", tree_method="hist",
            scale_pos_weight=float(n0/n1),
            random_state=args.seed, n_jobs=-1
        )
        clf.fit(Xtr, ytr)
        pred = clf.predict(Xte)
        score = clf.predict_proba(Xte)[:,1]
        infer0 = time.perf_counter()
        _ = clf.predict(Xte)
        infer_s = time.perf_counter() - infer0
        yy = yte

    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        d = Xtr.shape[1]
        if args.model == "cnn":
            model = CNN1D(d)
        elif args.model == "cnn_lstm":
            model = CNNLSTM(d)
        else:
            model = TabTransformer(d, emb=args.transformer_emb, heads=args.transformer_heads, layers=args.transformer_layers)
        yy, pred, score, infer_s = train_torch(
            model, train, val, test, args.epochs, args.batch_size, args.lr, device
        )

    total_s = time.perf_counter() - t0
    m = metrics(yy, pred, score)
    m.update({
        "model": args.model,
        "split": args.split,
        "seed": args.seed,
        "n_samples": int(len(y)),
        "n_features": int(len(features)),
        "attack_rate": float(y.mean()),
        "total_train_eval_seconds": float(total_s),
        "test_inference_seconds": float(infer_s),
        "test_samples": int(len(yy)),
        "inference_ms_per_sample": float(1000 * infer_s / max(len(yy), 1)),
    })

    print(json.dumps(m, indent=2))
    stem = f"{args.model}_{args.split}_seed{args.seed}"
    with open(outdir / f"{stem}_metrics.json", "w") as f:
        json.dump(m, f, indent=2)

    pd.DataFrame({
        "y_true": yy,
        "y_pred": pred,
        "score": score
    }).to_csv(outdir / f"{stem}_predictions.csv", index=False)


if __name__ == "__main__":
    main()
