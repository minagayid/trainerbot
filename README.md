# TrainerBot

Autonomous AI Research and ML Engineering Organization.

TrainerBot's **Chief AI Scientist** coordinates a team of specialized agents
to turn a plain-language ML task brief into a concrete, justified end-to-end
training plan — data, architecture, training, evaluation and deployment —
with a full reasoning trace for every decision.

## Architecture

```text
brief -> Data -> Architecture -> Training -> Evaluation -> Deployment -> plan + trace
```

Each agent reads the shared research context (the accumulated decisions of
earlier agents) and appends its own output plus reasoning. A failing agent
degrades the run to `partial` rather than aborting it, so the plan and trace
stay inspectable.

| Agent | Responsibility |
| ----- | -------------- |
| Data | Detect task type & modality, propose preprocessing and splits |
| Architecture | Select backbone and transfer-learning approach |
| Training | Learning rate, epochs, batch size, early stopping |
| Evaluation | Task-appropriate metrics and the model-selection metric |
| Deployment | Runtime (CPU/GPU), batching, quantization, shipped artifacts |

## Run

```bash
pip install -r requirements.txt

# Serve the API
uvicorn app.main:app --reload
```

Endpoints:

- `GET /health` — liveness probe
- `GET /agents` — list the pipeline agents in execution order
- `POST /plan` — body `{"brief": "Build a spam classifier"}` → full plan + trace

```bash
curl -s localhost:8000/plan -H 'content-type: application/json' \
  -d '{"brief": "Build a chatbot that can generate replies"}'
```

Or use the orchestrator directly:

```python
from app.agents.orchestrator import ChiefScientist

result = ChiefScientist().plan("Forecast house prices from tabular data")
result["plan"]     # per-agent decisions keyed by stage
result["trace"]    # reasoning steps for every agent
```

## Test

```bash
python -m pytest -v
```
