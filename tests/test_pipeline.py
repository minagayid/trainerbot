"""Tests for the TrainerBot agent pipeline and API."""
import sys
from pathlib import Path

from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.agents.orchestrator import ChiefScientist  # noqa: E402
from app.main import app  # noqa: E402

client = TestClient(app)


def test_text_classification_plan():
    result = ChiefScientist().plan("Build a spam classifier for emails")
    assert result["status"] == "ok"
    plan = result["plan"]
    assert plan["data"]["task"] == "classification"
    assert plan["data"]["modality"] == "text"
    assert plan["architecture"]["backbone"] == "distilbert-base-uncased"
    assert plan["training"]["learning_rate"] == 2e-5  # fine-tuning LR
    assert "f1_macro" in plan["evaluation"]["metrics"]


def test_text_generation_plan_trains_generative_backbone():
    plan = ChiefScientist().plan("Build a chatbot that can generate replies")["plan"]
    assert plan["data"]["task"] == "generation"
    assert plan["architecture"]["backbone"] == "gpt2"
    assert "perplexity" in plan["evaluation"]["metrics"]


def test_tabular_regression_uses_cpu_serving():
    plan = ChiefScientist().plan("Forecast house price from tabular csv data")["plan"]
    assert plan["data"]["modality"] == "tabular"
    assert plan["architecture"]["backbone"] == "gradient_boosting"
    assert plan["architecture"]["approach"] == "train from scratch"
    assert plan["training"]["epochs"] == 20
    assert plan["deployment"]["runtime"] == "cpu"


def test_every_stage_emits_reasoning():
    result = ChiefScientist().plan("Classify images of cats and dogs")
    assert len(result["trace"]) == 5
    for stage in result["trace"]:
        assert stage["status"] == "ok"
        assert stage["reasoning"]


def test_health_endpoint():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["role"] == "chief-ai-scientist"


def test_agents_endpoint_lists_pipeline():
    r = client.get("/agents")
    assert r.json()["agents"] == ["data", "architecture", "training", "evaluation", "deployment"]


def test_plan_endpoint():
    r = client.post("/plan", json={"brief": "Build a sentiment classifier"})
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["plan"]["data"]["task"] == "classification"


def test_plan_endpoint_rejects_empty_brief():
    r = client.post("/plan", json={"brief": ""})
    assert r.status_code == 422
