# TDSC revision v2 — reproducibility artifacts

This branch contains the frozen experimental scripts and selected original result summaries for the conflict-aware evidence assessment study. The original revision v1 remains on `main`.

## Contents

- `tdsc_revision_v2/scripts/`: original E1–E6B and A1–A3 experimental and statistical analysis scripts.
- `tdsc_revision_v2/results/`: compact result summaries, paired analyses, calibration/robustness tables and benchmark metadata.
- `artifacts/TDSC_FoundationSec_Final_Results.zip`: the two complete, 1,000-case specialist-model runs (detector-assisted and evidence-only), raw JSONL responses, case results, configurations, model template and provenance.
- `audit/`: extended four-model paired statistics and rule-screen audit code and selected summaries.

The complete original experimental archive is being staged separately; the compact files alone are not a complete end-to-end reproduction bundle. The full archive should have SHA-256 `fa646c4d887fa43452f4626e25f8deb49fd8d966cf63a0b55c5d3994722f8bd6`.
The specialist archive SHA-256 is `9f4cf24a5689f4b60428cf0d309b13d41b48bd241068babd910a804f085174f4`.

## Protocol and interpretation

The natural UNSW-NB15 test split has 82,332 flows. The 1,000-case diagnostic benchmark is deliberately error enriched (500 detector errors) and is not representative of operational prevalence. The separate CICIDS2017 temporal evaluation and multi-seed UNSW analyses are included in the original results. The specialist run was generated with a corrected model chat template and the exact benchmark input, with deterministic decoding settings documented in its configuration.

Use the original public datasets from their official providers; no raw capture datasets are distributed by this branch. Install Python 3 with NumPy, pandas, SciPy, scikit-learn, XGBoost, matplotlib and joblib; Ollama is needed for inference. See the individual scripts for dataset paths and arguments. The audit is a limited deterministic rule screen, not a completed human evaluation or proof of semantic faithfulness.

The unpublished manuscript and reviewer-response documents are intentionally not included.
