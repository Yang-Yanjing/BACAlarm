# RQ1: Detection Effectiveness

RQ1 asks how effectively BacAlarm detects access-control violations compared with runtime traffic-based baselines.

## Contents

| Directory | Method or purpose |
| --- | --- |
| `BacAlarm/` | Full BacAlarm detector and its eight API-set inputs. |
| `LogAnomaly/` | Sequence-log anomaly baseline adapted to the same API-set evaluation unit. |
| `BACAD/` | Role-aware BAC detection baseline with Random Forest and SVM variants. |
| `BRM/` | Behavior-risk model baseline for Humhub and Memos. |
| `IVD-HTTP/` | HTTP invariant detection baseline. |
| `statistical_analysis/` | Sequence-level bootstrap intervals and exact paired permutation tests reported in the revision. |

Each method directory contains its archived input data, model artifacts where supplied, and result files.

## Run the methods

From the repository root:

```bash
python experiments/RQ1/BacAlarm/MainTest.py
python experiments/RQ1/LogAnomaly/MainTest.py
python experiments/RQ1/BACAD/MainTest.py
python experiments/RQ1/IVD-HTTP/gen_IVD_HTTP_reports.py
python experiments/RQ1/BRM/BRM_humhub.py
python experiments/RQ1/BRM/BRM_memos.py
```

`BacAlarm/MainTest.py`, `LogAnomaly/MainTest.py`, and `BACAD/MainTest.py` iterate over APISet1 to APISet8 and both `Malicious` and `Exploited` tasks. New timestamped reports are written to the method's `result/` directory or to the method directory for BRM and IVD-HTTP.

BRM downloads `sentence-transformers/all-MiniLM-L6-v2` by default. Set `BRM_SENTENCE_MODEL` to a local model directory for an offline run.

## Statistical analysis used in the revised paper

The statistical script consumes the archived sequence counts and method reports. It uses 10,000 label-stratified bootstrap resamples within each API set, exact paired sign-flip tests across the eight API sets, and Holm correction.

```bash
python experiments/RQ1/statistical_analysis/statistical_analysis.py
```

Outputs are written to `statistical_analysis/statistical_results/`:

- `macro_bootstrap_95ci.csv` and `.json`
- `exact_paired_permutation.csv`
- `reconstructed_confusion_matrices.csv`
- `sequence_counts.csv`

The sampling unit is one complete request sequence, not an individual request.

