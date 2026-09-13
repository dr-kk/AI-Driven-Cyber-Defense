
# TDSC E1 — Reproducible IDS Benchmark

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
