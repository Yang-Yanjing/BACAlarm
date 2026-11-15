# RQ2: API Information Extraction

RQ2 evaluates Phase 1, which extracts endpoint templates from unlabeled HTTP traffic.

## Contents

- `API_Discovery_code/`: the combined Drain3 and clustering implementation plus comparison variants.
- `API_Discovery_analysis/`: scripts and archived figures used to summarize precision, recall, and F1.
- `API_Discovery_code/*.xlsx`: supplied traffic tables and ground-truth comparison inputs.
- `API_Discovery_code/enhanced_api_docs*.json`: archived discovered API documents.

An endpoint template is an HTTP-method and normalized-path pair after removing query strings and replacing dynamic identifiers.

## Run the main method

The default input is `API_Discovery_code/Humhub1.xlsx`. Override it with `BACALARM_RQ2_INPUT`.

```bash
BACALARM_RQ2_INPUT=experiments/RQ2/API_Discovery_code/Humhub1.xlsx \
python experiments/RQ2/API_Discovery_code/api-discovery-clean.py
```

The output is `API_Discovery_code/enhanced_api_docs.json`.

## Run comparison variants

```bash
python experiments/RQ2/API_Discovery_code/api-discovery-drain3-only.py
python experiments/RQ2/API_Discovery_code/api-discovery-dbscan-only.py
python experiments/RQ2/API_Discovery_code/api-discovery-kmeans-only.py
python experiments/RQ2/API_Discovery_code/api-discovery-spectral-only.py
```

The scripts retain the input filenames from the supplied experiment. Set the desired input inside each comparison script before running it on another table. The archived aggregate figure and its source are under `API_Discovery_analysis/`.

