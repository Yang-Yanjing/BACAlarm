# RQ5: Component Ablation

RQ5 measures the contribution of agent generation (AG), hallucination elimination (HE), and sequential features (SF).

## Fixed inputs

`BacAlarm/train_data/<project>/` contains:

- `BACAlarm.csv`: full generated training data.
- `woAG.csv`: data for the generator without AG.
- `woHE.csv`: data for the generator without HE.

`BacAlarm/woSF.py` uses `BACAlarm.csv` but replaces the complete feature set with `woSF_feature.py`.

## Run full, w/o AG, and w/o HE

```bash
BACALARM_PROJECT=humhub BACALARM_SIMULATION=BACAlarm BACALARM_MODEL=Heterogeneous \
python experiments/RQ5/BacAlarm/MainTestSQ.py

BACALARM_PROJECT=humhub BACALARM_SIMULATION=woAG BACALARM_MODEL=Heterogeneous \
python experiments/RQ5/BacAlarm/MainTestSQ.py

BACALARM_PROJECT=humhub BACALARM_SIMULATION=woHE BACALARM_MODEL=Heterogeneous \
python experiments/RQ5/BacAlarm/MainTestSQ.py
```

Repeat with `BACALARM_PROJECT=memos`.

## Run w/o SF

```bash
BACALARM_PROJECT=humhub BACALARM_SIMULATION=BACAlarm BACALARM_MODEL=Heterogeneous \
python experiments/RQ5/BacAlarm/woSF.py
```

Repeat with `BACALARM_PROJECT=memos`. New reports are written to `BacAlarm/result/`; the eight archived reports corresponding to the paper table are already present there.

