# TrainerBot

[Start locally](#local-quick-start) · [Try a synthetic job](#try-a-synthetic-job) · [Check the results](#validation)

TrainerBot runs a local synthetic job lifecycle. It stores progress in SQLite and calculates a sum of squares one step at a time. It does not train models, contact providers, launch subprocesses or accept external data.

![TrainerBot quick reference showing how to resume a two-step job](docs/previews/quick-reference.jpg)

*Quick reference · Save [the interactive guide](docs/previews/guide.html) and open it locally to copy the example. Follow the setup steps below first.*

## Test persistence with two numbers

```mermaid
flowchart LR
    A["Two steps"] --> B["First square"] --> C["Restart and resume"]
    C --> D["Total of 5"]
    style A fill:#16324f,stroke:#16324f,color:#fff
    style C fill:#d1fae5,stroke:#0f766e,color:#134e4a
```

Submit a two-step job and restart the service after step one. The saved count should still be `1`. Advance once more and check that the result equals 1² + 2² = **5**.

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

## Try a synthetic job

Use the interactive API docs at /docs with the server bound to loopback. The service has no authentication. Keep it local and use synthetic inputs only.

1. POST /jobs with `{"steps":2}`. Save the returned ID. State starts at queued.
2. POST /jobs/{id}/step with `{"completed":0}`. State becomes running. No background compute occurs.
3. Stop and restart the local service in the same directory. GET /jobs/{id} will return completed equal to 1.
4. POST /jobs/{id}/step with `{"completed":1}`. The final result is 5 (1 squared plus 2 squared).
5. To simulate failure, create another job with `{"steps":2,"fail_at":1}` and advance once. To cancel a queued or running job, POST /jobs/{id}/cancel.

A stale step or a transition after completion returns 409. Refresh the status before resuming. Each job takes 1–100 steps. The database stores up to 500 jobs, including terminal records. A full queue returns 429. DELETE /jobs/{id} explicitly removes a finished job. The local file is trainerbot.sqlite3. A disposable container loses this file on removal unless you provide persistent storage.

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

The test suite checks health, checkpoint recovery, bounded storage, invalid inputs and concurrent requests in process and does not download models or make network calls.

## Container run

```bash
docker build -f docker/Dockerfile -t trainerbot:local .
docker run --rm -p 127.0.0.1:8000:8000 trainerbot:local
```

## Scope

The service currently acts as a verified local foundation rather than a full autonomous ML platform. Claims about multi-agent training, production ML, data collection, or automated deployment are not implemented in this release.

## License

See [LICENSE](LICENSE).
