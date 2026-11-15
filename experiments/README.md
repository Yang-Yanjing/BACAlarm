# Experiments

The experiment directories follow the current paper rather than the older EQ naming used by an earlier artifact.

| Directory | Paper question | Main output |
| --- | --- | --- |
| `RQ1/` | Overall detection performance against runtime baselines | Per-API-set reports, bootstrap confidence intervals, and paired permutation tests |
| `RQ2/` | Accuracy of API information extraction | Endpoint-template precision, recall, and F1 inputs/figures |
| `RQ3/` | Effectiveness of LLM-based traffic simulation | Generator/model comparison reports |
| `RQ4/` | Effectiveness of sequential features | SHAP summary and bar plots |
| `RQ5/` | Contribution of AG, HE, and SF | Full and ablated detector reports |
| `Discussion/` | Built-in access-control supplement | Archived reports used by the discussion |

Run `python scripts/validate_artifact.py` from the repository root before starting an experiment. Each RQ README identifies its fixed inputs, command, and output directory.

