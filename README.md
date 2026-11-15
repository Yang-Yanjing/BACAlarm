# BacAlarm Reproducibility Artifact

**Paper:** Yanjing Yang, He Zhang, Bohan Liu, Jinwei Xu, Jinghao Hu, Liming Dong, Zhewen Mao, and Dongxue Pan. [BacAlarm: Mining and Simulating Composite API Traffic to Prevent Broken Access Control Violations](https://arxiv.org/abs/2512.19997v1), arXiv:2512.19997v1.

This repository contains the unpacked artifact for **BacAlarm: Mining and Simulating Composite API Traffic to Detect Access-Control Violations**. The layout follows the three phases and five research questions in the current manuscript.

## Artifact map

| Path | Manuscript component | Purpose |
| --- | --- | --- |
| `API_Traffic_Generator/Mining_API_Knowledge/` | Phase 1 | Mine endpoint templates, parameters, and API knowledge from collected traffic. |
| `API_Traffic_Generator/Simulating_Composite_API_Traffic/` | Phase 2 | Generate and execute composite API traffic. |
| `API_Traffic_Generator/Sim_*` | Phase 2 variants | Application-specific, baseline, and ablation generator workspaces. |
| `BACDetector/` | Phase 3 | Extract static and sequential features and train the detector. |
| `experiments/RQ1/` | RQ1 | Compare BacAlarm with runtime detection baselines and run the statistical analysis. |
| `experiments/RQ2/` | RQ2 | Evaluate API information extraction. |
| `experiments/RQ3/` | RQ3 | Compare simulated traffic from different generators and LLMs. |
| `experiments/RQ4/` | RQ4 | Produce the SHAP feature analysis. |
| `experiments/RQ5/` | RQ5 | Run the AG, HE, and SF ablations. |
| `experiments/Discussion/` | Discussion | Archived built-in-protection supplement supplied with the original artifact. |

Each top-level component and every RQ directory has its own README with inputs, commands, and outputs.

## Environment

The paper experiments used Docker on Ubuntu 22.04.5 LTS, a 12th-generation Intel Core i5 CPU, 30 GiB RAM, and an Nvidia Quadro P4000 with 8 GiB memory and driver 535.309.01. The source archive contains Python 3.10 bytecode, so Python 3.10 is the recommended interpreter.

Create an environment and install the core packages:

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements/core.txt
```

Install the additional file that matches the component being reproduced:

```bash
python -m pip install -r requirements/generator.txt
python -m pip install -r requirements/rq2.txt
python -m pip install -r requirements/baselines.txt
```

The original bundle did not include a package lock file. The requirement files therefore record package names rather than claiming unverified historical versions.

## Two reproduction levels

### Re-run RQ1 to RQ5 from the archived datasets

This is the shortest path for checking the paper tables and figures. It does not require a live web application or an LLM API.

```bash
python scripts/validate_artifact.py
python experiments/RQ1/statistical_analysis/statistical_analysis.py
```

Then follow `experiments/RQ1/README.md` through `experiments/RQ5/README.md` for model training, baseline evaluation, SHAP, and ablation commands.

### Rebuild traffic from deployed applications

Copy `.env.example` to an environment file or export the variables in the shell. Deploy clean Humhub and Memos containers, create the controlled test accounts, and set the application URLs and test password. The archived traffic was collected with Burp Suite Professional 2024.6.6. The crawler source also contains an optional BrowserMob Proxy capture path. Browser execution used Microsoft Edge and Edge WebDriver 132.0.2957.140.

The full DeepSeek-R1 model is called through the DashScope OpenAI-compatible Chat Completions API using model identifier `deepseek-r1` and a 30-second timeout. The code does not override temperature, top-p, maximum generation length, or a random seed. Service defaults therefore apply.

See `API_Traffic_Generator/README.md` for the Phase 1 and Phase 2 commands.

## Data and credential handling

The repository contains no live API key. LLM credentials, application URLs, external executable locations, and test passwords are read from environment variables. Session JWTs present in the supplied captures were deterministically pseudonymized before publication. Token length and equality relationships were preserved so that length-based and repeated-token features remain reproducible.

The test applications are controlled research deployments. Do not point the crawler at systems without authorization.
