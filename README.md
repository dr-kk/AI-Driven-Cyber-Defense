
# TDSC E1 — Reproducible IDS Benchmark

## TDSC revision v2 — complete reproducibility package

The complete revision-v2 research artifacts are available on the [`tdsc-revision-v2` branch](https://github.com/dr-kk/AI-Driven-Cyber-Defense/tree/tdsc-revision-v2), including the original experimental archive, specialist-model results, four-model statistical audit, checksums, and reconstruction instructions. For a fixed version, use [the verified artifact commit](https://github.com/dr-kk/AI-Driven-Cyber-Defense/tree/d8152b77ac29620918fc8d9f0e74e376d8d3afb6).

The original revision-v1 materials below are retained unchanged.

This starter implements the first acceptance-critical experiment:
CIC-IDS2017 binary intrusion detection with a leakage-safe temporal split and
five baselines: Random Forest, XGBoost, 1D-CNN, CNN-LSTM, and Transformer.

## Folder
Put the original CIC-IDS2017 CSV files under:

data/CICIDS2017/

The loader discovers all *.csv files recursively.

## Install
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

## Smoke test first
python e1_cicids2017.py --data-root "data/CICIDS2017" --model rf --max-rows 200000
python e1_cicids2017.py --data-root "data/CICIDS2017" --model xgb --max-rows 200000
python e1_cicids2017.py --data-root "data/CICIDS2017" --model cnn --max-rows 200000 --epochs 5
python e1_cicids2017.py --data-root "data/CICIDS2017" --model cnn_lstm --max-rows 200000 --epochs 5
python e1_cicids2017.py --data-root "data/CICIDS2017" --model transformer --max-rows 200000 --epochs 5

## Full run
Remove --max-rows after the smoke tests work.

Each run writes:
results/<model>_metrics.json
results/<model>_predictions.csv

Important:
- preprocessing is fitted on TRAIN only;
- split is chronological 70/15/15;
- no SMOTE is applied before splitting;
- class imbalance is handled using class weights / scale_pos_weight;
- report Macro-F1, Weighted-F1, FPR, AUROC, accuracy, precision and recall.
