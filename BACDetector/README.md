# BAC Detector

This directory implements Phase 3 of BacAlarm: feature extraction, sequential modeling, classifier training, and evaluation.

## Main files

- `Complete_feature.py`: static and entropy-based feature definitions.
- `Dynamtic_Feature_Extraction.py`: window-level feature extraction.
- `GPTseq.py`: Transformer sequence model and anomaly score.
- `DetectionModel.py`: detector implementations.
- `MainTest.py`: detector run without the additional sequence-model step.
- `MainTestSQ.py`: full detector run with the sequence anomaly feature.
- `Sim_Train/`: archived simulated training traffic.
- `Test_Traffic/`: archived Humhub and Memos test traffic.
- `models/`: supplied trained artifacts.
- `result/`: supplied reports and new timestamped outputs.

## Run

The entry points resolve inputs relative to this directory. They can therefore be called from the repository root:

```bash
BACALARM_PROJECT=memos \
BACALARM_SIMULATION=BACAlarm \
BACALARM_MODEL=Heterogeneous \
python BACDetector/MainTestSQ.py
```

Valid project values are `humhub` and `memos`. The supplied training-data names can be inspected under `Sim_Train/<project>/`. Supported model names are defined in the `DETECTION_MODELS` mapping in each entry point.

New reports are written to `BACDetector/result/`. Model files are written under `BACDetector/models/`.

## Paper settings

The sequence model uses an embedding dimension of 128, four attention heads, two encoder layers, a feedforward size of 512, ten training epochs, AdamW, and learning rate `1e-5`. The heterogeneous classifier uses CatBoost with 300 iterations, depth 6, and learning rate 0.5 together with the neural gating component implemented in `DetectionModel.py`.

