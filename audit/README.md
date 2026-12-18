# Final reviewer-compliance audit
All tables use archived natural-error results; audit scripts do not perform model inference.
The original TDSC_Revision_V2_20261218_1023.zip is separately retained. The included TDSC_FoundationSec_Final_Results.zip contains the two complete 1,000-case Colab specialist runs, actual model template, config files, JSONL responses, case CSVs, summaries and checkpoint/hardware provenance. The previous misconfigured and incomplete Windows specialist runs are excluded.
Requires Python 3, pandas, scipy and scikit-learn.

    python audit/extract.py /path/to/TDSC_Revision_V2_20261218_1023.zip --specialist audit/TDSC_FoundationSec_Final_Results.zip --out audit
    python audit/narrative_audit.py /path/to/TDSC_Revision_V2_20261218_1023.zip --specialist audit/TDSC_FoundationSec_Final_Results.zip --out audit
    python audit/paired_all_four.py /path/to/TDSC_Revision_V2_20261218_1023.zip --specialist audit/TDSC_FoundationSec_Final_Results.zip --out audit

- paired_all_four.csv: exact paired binomial tests with new Holm correction across four models.
- all_four_metrics.csv: classification, compliance, error propagation and latency.
- paired_groupwise_all_four.csv: group-level paired outcome changes.
- conflict_conditioned_analysis.csv: observed primary/secondary correctness strata, paired by flow ID.
- narrative_audit_summary.csv and narrative_audit_cases.csv: 8,000 standalone reasons screened by model and prompt; categories overlap. Explicit negation is excluded from the direct high-loss rule, avoiding a false positive ("no significant packet loss") in the new specialist data.
- narrative_audit_log.txt: summaries and illustrative cases.
- extract.py generates an unannotated deterministic 20-flow/160-output audit sample for optional independent review, not human ratings or a completed semantic study.
- The rule screen is intentionally narrow, post hoc, and not an estimate of overall factuality, hallucination, or usefulness. No flags does not establish faithfulness.
- Source feature definitions: https://research.unsw.edu.au/projects/unsw-nb15-dataset
