# Phase 1: Mining API Knowledge

This folder converts captured application traffic and crawler records into the API knowledge used by the simulator.

## Inputs

- `crawl_script/burp_traffic_data/`: supplied Burp XML captures and preprocessing code.
- `crawl_script/`: browser crawling and login automation.
- `api_discovery_drain3/`: endpoint-template discovery.
- `api_knowledge_base/`: supplied and generated API documents.
- `param_set/`: observed parameter-value sets.

The runtime configuration is reused from `../Simulating_Composite_API_Traffic/config/`. Set the URLs, test password, driver, and proxy variables described in the repository `.env.example`.

## Run on the supplied captures

```bash
cd API_Traffic_Generator/Mining_API_Knowledge
python main.py
```

The pipeline preprocesses the capture, loads or discovers endpoint templates, collects parameter sets, and writes the resulting API document under this directory.

