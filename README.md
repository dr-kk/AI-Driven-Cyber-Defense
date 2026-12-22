# TDSC revision v2 — reproducibility artifacts

This branch contains the frozen experimental scripts, result summaries, raw model responses and supporting statistical analyses for the conflict-aware evidence assessment study. The original revision v1 remains on `main`.

## 1. Download and verify

Clone this branch (Python 3.11 or newer is needed by the archive verification utility):

```bash
git clone --branch tdsc-revision-v2 --single-branch https://github.com/dr-kk/AI-Driven-Cyber-Defense.git
cd AI-Driven-Cyber-Defense
python restore_archive.py --extract extracted
```

Alternatively, download this branch as a ZIP using GitHub's Code menu and run the same Python command from its extracted root. The command reconstructs the exact original archive from 11 binary parts, checks every part's SHA-256, validates the reconstructed archive's SHA-256 and ZIP CRC, and optionally extracts files with portable paths. The archive parts are stored as regular Git blobs, rather than a GitHub Release attachment.

## 2. Frozen artifacts and checksums

| Artifact | SHA-256 |
| --- | --- |
| `artifacts/TDSC_Revision_V2_20261218_1023.zip` (reconstructed; 46,390,727 bytes) | `fa646c4d887fa43452f4626e25f8deb49fd8d966cf63a0b55c5d3994722f8bd6` |
| [Specialist model runs](artifacts/TDSC_FoundationSec_Final_Results.zip) | `9f4cf24a5689f4b60428cf0d309b13d41b48bd241068babd910a804f085174f4` |
| [Final extended audit](artifacts/TDSC_Revision_V2_Final_Audit.zip) | `bd9f9f7022852865062ebf710636cc81d7be81e3b6a4033b07ef638fdb5e0120` |

- `tdsc_revision_v2/scripts/`: archived E1–E6B and A1–A3 experimental and statistical-analysis scripts.
- `tdsc_revision_v2/results/`: compact summaries, statistical analyses, calibration/robustness tables, model configurations and benchmark metadata.
- The reconstructed original archive includes the rest of the original experimental files, including per-case outputs, logs, code, trained assessor and audit results.
- The specialist archive includes both 1,000-case Foundation-Sec-1.1-8B-Instruct Q4_K_M runs, case CSVs, raw JSONL responses, configurations, actual corrected chat template and model/hardware provenance.
- The extended audit package includes the four-model paired analysis, conflict-conditioned results, deterministic narrative screen and unannotated review sample, scripts and generated figures.

## 3. Reproduce the offline four-model analysis

Install Python dependencies:

```bash
python -m pip install numpy pandas scipy scikit-learn matplotlib
```

Run the analyses using the reconstructed archive and the specialist archive (no model inference is performed):

```bash
python audit/paired_all_four.py artifacts/TDSC_Revision_V2_20261218_1023.zip --specialist artifacts/TDSC_FoundationSec_Final_Results.zip --out reproduced_audit
python audit/extract.py artifacts/TDSC_Revision_V2_20261218_1023.zip --specialist artifacts/TDSC_FoundationSec_Final_Results.zip --out reproduced_audit
python audit/narrative_audit.py artifacts/TDSC_Revision_V2_20261218_1023.zip --specialist artifacts/TDSC_FoundationSec_Final_Results.zip --out reproduced_audit
```

The original full archive retains the original program files, experimental outputs and execution configurations. For fresh training or inference, additional dependencies (scikit-learn, XGBoost, joblib and Ollama as relevant) and the original public datasets are required; inspect the archived scripts for paths and options. The original scripts may require adapting local Windows paths. Never load untrusted serialized models.

## 4. Protocol and interpretation

The natural UNSW-NB15 test split has 82,332 flows. The diagnostic benchmark is deliberately error-enriched (500 detector errors among 1,000 cases) and does not represent operational prevalence. The original results also retain the separate CICIDS2017 temporal evaluation and multi-seed UNSW analyses. The specialist benchmark uses the identical benchmark inputs and the documented corrected model chat template and decoding configuration.

The narrative rule screen is deliberately narrow and post hoc, not a human-rated semantic assessment or estimate of overall faithfulness. The deterministic review sample is unannotated.

Obtain source datasets from their official providers:
- UNSW-NB15: https://research.unsw.edu.au/projects/unsw-nb15-dataset
- CICIDS2017: https://www.unb.ca/cic/datasets/ids-2017.html

No raw packet captures are distributed here. Published artifacts are experimental outputs and derived evidence records; the unpublished manuscript and reviewer response are not included.
