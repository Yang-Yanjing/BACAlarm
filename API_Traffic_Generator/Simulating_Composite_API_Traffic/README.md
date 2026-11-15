# Phase 2: Simulating Composite API Traffic

This is the main traffic-simulation workspace.

## Pipeline

1. `RAG_Agent/` combines the application description, API knowledge, and role permissions.
2. The LLM produces an ordered API sequence and per-call unauthorized-action markers.
3. `param_injection.py` replaces parameters and obtains fresh session cookies from the controlled application.
4. `traffic_data_generation.py` executes the sequence and records validated traffic.
5. Hallucinated or unexecutable items are removed before the final CSV is saved.

## Configure

Set the environment variables in the repository `.env.example`. Select `CURR_APP_NAME`, `LLM_MODEL_NAME`, and `TEST` in `config/basic.py`. The default local endpoints are `http://127.0.0.1:8082` for Humhub and `http://127.0.0.1:5230` for Memos.

## Run

```bash
cd API_Traffic_Generator/Simulating_Composite_API_Traffic
python traffic_data_generation.py
```

The structured LLM output is written to `serialized_llm_agents/<model>/`. Executed windows are written to `simulated_traffic_data/<model>/`.

