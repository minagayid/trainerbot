"""Chief AI Scientist: orchestrates the specialized ML-engineering agents.

Runs Data -> Architecture -> Training -> Evaluation -> Deployment over a
shared research context. A failing agent doesn't abort the run; the plan is
marked 'partial' and the failure is preserved in the trace so the whole
pipeline stays inspectable.
"""
from __future__ import annotations

from app.agents.base import Agent
from app.agents.specialists import (
    ArchitectureAgent,
    DataAgent,
    DeploymentAgent,
    EvaluationAgent,
    TrainingAgent,
)

DEFAULT_PIPELINE: list[type[Agent]] = [
    DataAgent,
    ArchitectureAgent,
    TrainingAgent,
    EvaluationAgent,
    DeploymentAgent,
]


class ChiefScientist:
    """Coordinates the agent team to produce an end-to-end ML plan."""

    def __init__(self, pipeline: list[type[Agent]] | None = None):
        self.pipeline = [cls() for cls in (pipeline or DEFAULT_PIPELINE)]

    def plan(self, brief: str) -> dict:
        context: dict = {"brief": brief}
        trace: list[dict] = []
        failed: list[str] = []

        for agent in self.pipeline:
            result = agent.run(context)
            trace.append(result.to_dict())
            if result.status == "ok":
                context[agent.name] = result.output
            else:
                failed.append(agent.name)

        return {
            "status": "ok" if not failed else "partial",
            "brief": brief,
            "failed_stages": failed,
            "plan": {k: v for k, v in context.items() if k != "brief"},
            "trace": trace,
        }
