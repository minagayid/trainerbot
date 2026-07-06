"""TrainerBot API — the Chief AI Scientist's planning endpoint."""
from fastapi import FastAPI
from pydantic import BaseModel, Field

from app.agents.orchestrator import ChiefScientist

app = FastAPI(title="TrainerBot", description="Autonomous ML engineering agent org")

_scientist = ChiefScientist()


class PlanRequest(BaseModel):
    brief: str = Field(..., description="Plain-language description of the ML task", min_length=1)


@app.get("/health")
def health():
    return {"status": "ok", "role": "chief-ai-scientist"}


@app.get("/agents")
def agents():
    """List the specialized agents in the pipeline, in execution order."""
    return {"agents": [a.name for a in _scientist.pipeline]}


@app.post("/plan")
def plan(request: PlanRequest):
    """Produce an end-to-end ML plan with a per-agent reasoning trace."""
    return _scientist.plan(request.brief)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
