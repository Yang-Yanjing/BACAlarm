# API Traffic Generator

This directory implements Phase 1 and Phase 2 of BacAlarm.

## Directory map

| Directory | Purpose |
| --- | --- |
| `Mining_API_Knowledge/` | Phase 1: crawl preprocessing, API discovery, API-document construction, and parameter-set collection. |
| `Simulating_Composite_API_Traffic/` | Main Phase 2 implementation used to create composite API traffic. |
| `Sim_BAC_main_humhub/` | Archived Humhub main-generation workspace. |
| `Sim_BAC_main_memos/` | Archived Memos main-generation workspace. |
| `Sim_IGDF_humhub/`, `Sim_IGDF_memos/` | IGDF comparison workspaces used by RQ3. |
| `Sim_wo_BG/` | Archived generator variant without the behavior-generation component. Its source-bundle name is retained for traceability. |
| `Sim_wo_HE/` | Generator variant without hallucination elimination, used by RQ5. |
| `Sim_wo_VSF/` | Generator variant for the supplied violation-simulation comparison. |
| `Access_log/` | Archived access-log input. |

The variant workspaces are self-contained snapshots from the supplied artifact. The main implementation is `Simulating_Composite_API_Traffic/`.

## Configuration

Export the values shown in the repository `.env.example`:

```bash
export HUMHUB_BASE_URL=http://127.0.0.1:8082
export MEMOS_BASE_URL=http://127.0.0.1:5230
export BACALARM_TEST_PASSWORD=change-me
export ALI_API_KEY=your_dashscope_key
export BROWSERMOB_PROXY_PATH=browsermob-proxy
export EDGE_DRIVER_PATH=msedgedriver
```

The controlled accounts listed in each `config/crawling.py` must exist in the local containers and share the password supplied through `BACALARM_TEST_PASSWORD`. Never commit a real password or API key.

## Phase 1: mine API knowledge

The archived Burp XML captures are under `Mining_API_Knowledge/crawl_script/burp_traffic_data/`. To process the supplied captures:

```bash
cd API_Traffic_Generator/Mining_API_Knowledge
python main.py
```

`main.py` reuses the entities and configuration from `../Simulating_Composite_API_Traffic`. The generated API document and parameter sets are written under `api_knowledge_base/` and `param_set/`.

To collect fresh browser traffic, configure the target URL and disposable accounts first, then run the crawler in `crawl_script/`. Edge and Edge WebDriver must have matching versions. The paper environment used version 132.0.2957.140 for both.

## Phase 2: simulate composite traffic

Select the target application and model in `Simulating_Composite_API_Traffic/config/basic.py`, then run:

```bash
cd API_Traffic_Generator/Simulating_Composite_API_Traffic
python traffic_data_generation.py
```

The main output locations are:

- `serialized_llm_agents/<model>/`: structured LLM behavior sequences.
- `simulated_traffic_data/<model>/`: executed request windows and validation results.
- `RAG_Agent/brain/api_knowledge_base/`: retrieved API and role knowledge.

DeepSeek-R1 uses the DashScope OpenAI-compatible endpoint. The implementation supplies the model name, messages, and a 30-second timeout. Other generation parameters use service defaults.

## Reproducibility boundary

Re-running Phase 1 and Phase 2 requires deployed applications and an external LLM service, so byte-identical regeneration is not expected. The archived generated CSV files are the fixed inputs for RQ1 to RQ5.

