"""Shared agent contract for the TrainerBot ML-engineering pipeline.

Each agent reads the shared research context (accumulated decisions of
earlier agents) and returns an AgentResult carrying its output plus the
reasoning behind it. The Chief AI Scientist merges each result back into the
context so downstream agents can build on it.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field


@dataclass
class AgentResult:
    agent: str
    status: str  # "ok" | "error"
    output: dict = field(default_factory=dict)
    reasoning: list[str] = field(default_factory=list)
    error: str | None = None

    def to_dict(self) -> dict:
        return {
            "agent": self.agent,
            "status": self.status,
            "output": self.output,
            "reasoning": self.reasoning,
            "error": self.error,
        }


class Agent(ABC):
    """Base class for TrainerBot's specialized agents."""

    name: str = "agent"

    def run(self, context: dict) -> AgentResult:
        try:
            output, reasoning = self.analyze(context)
            return AgentResult(agent=self.name, status="ok", output=output, reasoning=reasoning)
        except Exception as exc:
            return AgentResult(agent=self.name, status="error", error=f"{type(exc).__name__}: {exc}")

    @abstractmethod
    def analyze(self, context: dict) -> tuple[dict, list[str]]:
        """Produce this agent's decisions plus the reasoning behind them."""
