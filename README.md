# TrainerBot

TrainerBot is a **minimal local FastAPI service scaffold** for an AI/ML engineering organization. The current implementation intentionally provides a deterministic health endpoint only. It does not train models, orchestrate agents, download datasets, or use cloud credentials; those capabilities remain future work and should be introduced with reproducible data, compute, and safety controls.

## Local quick start

TrainerBot requires **Python 3.10 or later**. From a fresh clone, create and activate a virtual environment, then install the project and its development dependencies.

```bash
python3 -m venv .venv
source .venv/bin/activate             # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
make install                          # equivalent: python -m pip install -e ".[dev]"
make run
```

Open <http://127.0.0.1:8000/docs> for interactive API documentation. In a separate terminal, validate the local service:

```bash
curl http://127.0.0.1:8000/health
# {"status":"ok","role":"chief-ai-scientist"}
```

## Optional ML dependencies

The local service does not require ML frameworks. Install the optional `ml` extra only when an implemented training workflow needs it and the appropriate hardware/runtime is available:

```bash
python -m pip install -e ".[ml]"
```

## Validation

```bash
make test
make lint
```

The test suite validates the health endpoint in process and does not download models or make network calls.

## Container run

```bash
docker build -f docker/Dockerfile -t trainerbot:local .
docker run --rm -p 8000:8000 trainerbot:local
```

## Scope

The service currently acts as a verified local foundation rather than a full autonomous ML platform. Claims about multi-agent training, production ML, data collection, or automated deployment are not implemented in this release.

## License

See [LICENSE](LICENSE).
