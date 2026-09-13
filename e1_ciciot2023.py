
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
    candidates = ["label", "Label", "attack", "Attack", "class", "Class"]
    for c in candidates:
        if c in cols:
            return c
    for c in cols:
        if str(c).strip().lower() in {"label", "attack", "class"}:
            return c
    raise ValueError(f"Could not detect label column. First columns: {list(cols)[:20]}")


def label_to_binary(s):
    x = s.astype(str).str.strip().str.lower()
    benign_tokens = {
        "benign", "benigntraffic", "normal", "normaltraffic", "0", "benign_traffic"
    }
    return (~x.isin(benign_tokens)).astype(np.int64).to_numpy()


def sample_all_files(root, max_samples=2_000_000, seed=42):
    files = sorted(Path(root).rglob("Merged*.csv"))
    if not files:
        files = sorted(Path(root).rglob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No CSV files found under {root}")

    per_file = math.ceil(max_samples / len(files))
    rng = np.random.RandomState(seed)
    sampled = []

    print(f"files={len(files)} target_samples={max_samples:,} per_file_target={per_file:,}")

    for i, fp in enumerate(files, 1):
        df = pd.read_csv(fp, low_memory=False)
        if len(df) > per_file:
            rs = int(rng.randint(0, 2**31 - 1))
            df = df.sample(n=per_file, random_state=rs)
        df["_source_file"] = fp.name
        sampled.append(df)
        print(f"[{i:02d}/{len(files)}] {fp.name}: kept={len(df):,}")
        del df
        gc.collect()

    data = pd.concat(sampled, ignore_index=True)
    if len(data) > max_samples:
        data = data.sample(n=max_samples, random_state=seed).reset_index(drop=True)

    return data


def prepare_binary(df):
    df.columns = [str(c).strip() for c in df.columns]
    label_col = find_label_col(df.columns)
    y = label_to_binary(df[label_col])

    Xdf = df.drop(columns=[label_col, "_source_file"], errors="ignore").copy()
    Xdf = Xdf.replace([np.inf, -np.inf], np.nan)

    # CICIoT2023 flow tables are primarily numeric. Keep robust numeric columns.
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
    Xdf = Xdf[keep]

    return Xdf.to_numpy(dtype=np.float32), y, keep, label_col


def split_dataset(X, y, seed=42):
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
        ("scaler", StandardScaler()),
    ])
    Xtr = pipe.fit_transform(Xtr).astype(np.float32)
    Xva = pipe.transform(Xva).astype(np.float32)
    Xte = pipe.transform(Xte).astype(np.float32)
    return (Xtr, ytr), (Xva, yva), (Xte, yte)


def metrics(y, pred, score):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0,1]).ravel()
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1_binary": float(f1_score(y, pred, zero_division=0)),
        "f1_macro": float(f1_score(y, pred, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(y, pred, average="weighted", zero_division=0)),
        "fpr": float(fp / max(fp + tn, 1)),
        "tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn),
        "auroc": float(roc_auc_score(y, score)),
    }


class CNNLSTM(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(1, 32, 3, padding=1), nn.ReLU(),
            nn.Conv1d(32, 64, 3, padding=1), nn.ReLU()
        )
        self.lstm = nn.LSTM(64, 64, batch_first=True)
        self.fc = nn.Linear(64, 1)

    def forward(self, x):
        z = self.conv(x.unsqueeze(1)).transpose(1, 2)
        z, _ = self.lstm(z)
        return self.fc(z[:, -1]).squeeze(-1)


class TabTransformer(nn.Module):
    def __init__(self, d, emb=32, heads=4, layers=1):
        super().__init__()
        self.v = nn.Linear(1, emb)
        self.pos = nn.Parameter(torch.zeros(1, d, emb))
        layer = nn.TransformerEncoderLayer(
            emb, heads, emb*4, 0.1, batch_first=True, norm_first=True
        )
        self.enc = nn.TransformerEncoder(layer, layers)
        self.norm = nn.LayerNorm(emb)
        self.fc = nn.Linear(emb, 1)

    def forward(self, x):
        z = self.v(x.unsqueeze(-1)) + self.pos[:, :x.size(1)]
        z = self.enc(z).mean(dim=1)
        return self.fc(self.norm(z)).squeeze(-1)


def train_nn(model, train, val, test, epochs, batch_size, lr, device):
    Xtr, ytr = train
    Xva, yva = val
    Xte, yte = test

    n0 = max((ytr == 0).sum(), 1)
    n1 = max((ytr == 1).sum(), 1)
    pos_weight = torch.tensor([n0/n1], dtype=torch.float32, device=device)

    crit = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    dl = DataLoader(
        TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(ytr.astype(np.float32))),
        batch_size=batch_size, shuffle=True
    )
    vdl = DataLoader(
        TensorDataset(torch.from_numpy(Xva), torch.from_numpy(yva.astype(np.float32))),
        batch_size=batch_size*2, shuffle=False
    )
    tdl = DataLoader(
        TensorDataset(torch.from_numpy(Xte), torch.from_numpy(yte.astype(np.float32))),
        batch_size=batch_size*2, shuffle=False
    )

    model.to(device)
    best = -1.0
    best_state = None

    for ep in range(1, epochs+1):
        model.train()
        losses = []
        for xb, yb in dl:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad(set_to_none=True)
            loss = crit(model(xb), yb)
            loss.backward()
            opt.step()
            losses.append(loss.item())

        model.eval()
        yy, pp = [], []
        with torch.no_grad():
            for xb, yb in vdl:
                probs = torch.sigmoid(model(xb.to(device))).cpu().numpy()
                yy.extend(yb.numpy().astype(int))
                pp.extend((probs >= 0.5).astype(int))
        mf1 = f1_score(yy, pp, average="macro", zero_division=0)
        print(f"epoch={ep:02d} loss={np.mean(losses):.5f} val_macro_f1={mf1:.5f}")
        if mf1 > best:
            best = mf1
            best_state = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}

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
    infer = time.perf_counter() - t0
    return np.array(yy), np.array(pp), np.array(ss), infer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--model", required=True, choices=["rf","xgb","cnn_lstm","transformer"])
    ap.add_argument("--max-samples", type=int, default=2_000_000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--results", default="results_ciciot2023")
    args = ap.parse_args()

    seed_all(args.seed)

    df = sample_all_files(args.data_root, args.max_samples, args.seed)
    X, y, features, label_col = prepare_binary(df)
    del df
    gc.collect()

    print(f"samples={len(y):,} features={len(features)} attack_rate={y.mean():.4f} label_col={label_col}")

    train, val, test = split_dataset(X, y, args.seed)
    print(
        f"split=stratified "
        f"train={len(train[1]):,}({train[1].mean():.4f}) "
        f"val={len(val[1]):,}({val[1].mean():.4f}) "
        f"test={len(test[1]):,}({test[1].mean():.4f})"
    )

    train, val, test = preprocess(train, val, test)
    Xtr, ytr = train
    Xte, yte = test

    t0 = time.perf_counter()

    if args.model == "rf":
        model = RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=args.seed,
            max_features="sqrt"
        )
        model.fit(Xtr, ytr)
        pred = model.predict(Xte)
        score = model.predict_proba(Xte)[:,1]
        yy = yte
        infer = float("nan")

    elif args.model == "xgb":
        if XGBClassifier is None:
            raise RuntimeError("xgboost not installed")
        n0 = max((ytr == 0).sum(), 1)
        n1 = max((ytr == 1).sum(), 1)
        model = XGBClassifier(
            n_estimators=500,
            max_depth=8,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            tree_method="hist",
            scale_pos_weight=float(n0/n1),
            random_state=args.seed,
            n_jobs=-1
        )
        model.fit(Xtr, ytr)
        pred = model.predict(Xte)
        score = model.predict_proba(Xte)[:,1]
        yy = yte
        infer = float("nan")

    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"device={device}")
        model = CNNLSTM(Xtr.shape[1]) if args.model == "cnn_lstm" else TabTransformer(Xtr.shape[1])
        yy, pred, score, infer = train_nn(
            model, train, val, test, args.epochs, args.batch_size, args.lr, device
        )

    out = metrics(yy, pred, score)
    out.update({
        "dataset": "CICIoT2023",
        "model": args.model,
        "split": "stratified",
        "seed": args.seed,
        "sampled_rows": int(len(y)),
        "features": int(len(features)),
        "attack_rate": float(y.mean()),
        "seconds": float(time.perf_counter() - t0),
        "test_inference_seconds": None if math.isnan(infer) else float(infer),
    })

    print(json.dumps(out, indent=2))

    rd = Path(args.results)
    rd.mkdir(parents=True, exist_ok=True)
    stem = f"ciciot2023_{args.model}_stratified_seed{args.seed}"
    (rd/f"{stem}_metrics.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    pd.DataFrame({"y_true":yy, "y_pred":pred, "score":score}).to_csv(
        rd/f"{stem}_predictions.csv", index=False
    )


if __name__ == "__main__":
    main()
