# RQ4: Sequential-Feature Effectiveness

RQ4 uses SHAP to identify which static and sequential features influence BacAlarm's predictions. Performance evidence for removing sequential features is provided by RQ5.

## Run

```bash
BACALARM_PROJECT=memos \
BACALARM_SIMULATION=BACAlarm \
python experiments/RQ4/Main_DetectionSHAP.py
```

Run the same command with `BACALARM_PROJECT=humhub` for the other application.

Inputs are resolved from `Sim_Train/<project>/` and `Test_Traffic/<project>/`. Figures are written to `result_fig/`. The directory already contains the archived CatBoost, DeepSHAP, KernelSHAP, and gate-weight plots for both projects.

In a SHAP summary plot, each point is one sample. Its horizontal position is the SHAP value, distance from zero indicates effect magnitude, and denser regions contain more samples with similar effects. Features are ordered by mean absolute SHAP value.

