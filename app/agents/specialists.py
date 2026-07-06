"""Specialized agents coordinated by the Chief AI Scientist.

The pipeline turns a plain-language ML task brief into a concrete, justified
training plan. Every decision is deterministic and rule-driven so the
reasoning trace is reproducible and testable without invoking any model.
"""
from __future__ import annotations

from app.agents.base import Agent

# Task-type detection keywords -> canonical modality/task.
TASK_SIGNATURES = {
    "classification": ["classify", "classification", "categorize", "sentiment", "spam", "detect"],
    "generation": ["generate", "chatbot", "summariz", "translate", "completion", "language model"],
    "regression": ["predict price", "forecast", "regression", "estimate value"],
    "vision": ["image", "photo", "vision", "object detection", "segmentation"],
    "tabular": ["tabular", "csv", "spreadsheet", "structured data"],
}


class DataAgent(Agent):
    name = "data"

    def analyze(self, context: dict) -> tuple[dict, list[str]]:
        brief = context.get("brief", "").lower()
        reasoning = [f"Inspecting brief for data modality: {context.get('brief', '')!r}"]

        task = "classification"
        for candidate, keywords in TASK_SIGNATURES.items():
            if any(k in brief for k in keywords):
                task = candidate
                reasoning.append(f"Matched task signature '{candidate}'")
                break
        else:
            reasoning.append("No explicit task signature; defaulting to classification")

        modality = {
            "vision": "image",
            "generation": "text",
            "tabular": "tabular",
            "regression": "tabular",
        }.get(task, "text")

        preprocessing = {
            "text": ["tokenization", "truncation/padding", "train/val/test split"],
            "image": ["resize", "normalize", "augmentation", "train/val/test split"],
            "tabular": ["impute missing", "scale numeric", "encode categorical", "train/val/test split"],
        }[modality]
        reasoning.append(f"Modality '{modality}' -> preprocessing: {', '.join(preprocessing)}")

        return {"task": task, "modality": modality, "preprocessing": preprocessing, "splits": {"train": 0.8, "val": 0.1, "test": 0.1}}, reasoning


class ArchitectureAgent(Agent):
    name = "architecture"

    # Sensible default backbone per (task, modality).
    ARCH_TABLE = {
        ("classification", "text"): "distilbert-base-uncased",
        ("generation", "text"): "gpt2",
        ("classification", "image"): "resnet18",
        ("vision", "image"): "resnet50",
        ("classification", "tabular"): "gradient_boosting",
        ("regression", "tabular"): "gradient_boosting",
    }

    def analyze(self, context: dict) -> tuple[dict, list[str]]:
        data = context.get("data", {})
        task, modality = data.get("task", "classification"), data.get("modality", "text")
        reasoning = [f"Selecting architecture for task='{task}', modality='{modality}'"]

        backbone = self.ARCH_TABLE.get((task, modality)) or self.ARCH_TABLE.get((task, "text")) or "distilbert-base-uncased"
        reasoning.append(f"Chosen backbone: {backbone}")

        approach = "fine-tune pretrained" if modality in ("text", "image") else "train from scratch"
        reasoning.append(f"Approach: {approach} (transfer learning where a strong pretrained backbone exists)")

        return {"backbone": backbone, "approach": approach}, reasoning


class TrainingAgent(Agent):
    name = "training"

    def analyze(self, context: dict) -> tuple[dict, list[str]]:
        arch = context.get("architecture", {})
        approach = arch.get("approach", "fine-tune pretrained")
        reasoning = [f"Planning training for approach '{approach}'"]

        # Fine-tuning needs a smaller LR and fewer epochs than training from scratch.
        if approach == "fine-tune pretrained":
            plan = {"learning_rate": 2e-5, "epochs": 3, "batch_size": 16, "warmup_ratio": 0.1, "optimizer": "adamw"}
            reasoning.append("Fine-tuning: low LR (2e-5), 3 epochs, warmup to protect pretrained weights")
        else:
            plan = {"learning_rate": 1e-3, "epochs": 20, "batch_size": 64, "warmup_ratio": 0.0, "optimizer": "adamw"}
            reasoning.append("From scratch: higher LR (1e-3), 20 epochs, larger batch")

        plan["early_stopping"] = {"metric": "val_loss", "patience": 3}
        reasoning.append("Early stopping on val_loss (patience 3) to avoid overfitting")
        return plan, reasoning


class EvaluationAgent(Agent):
    name = "evaluation"

    METRICS = {
        "classification": ["accuracy", "f1_macro", "precision", "recall", "confusion_matrix"],
        "generation": ["perplexity", "bleu", "rouge_l"],
        "regression": ["rmse", "mae", "r2"],
        "vision": ["accuracy", "map", "iou"],
    }

    def analyze(self, context: dict) -> tuple[dict, list[str]]:
        task = context.get("data", {}).get("task", "classification")
        metrics = self.METRICS.get(task, self.METRICS["classification"])
        reasoning = [f"Task '{task}' -> primary metrics: {', '.join(metrics)}"]
        primary = metrics[0]
        reasoning.append(f"Model selection metric: {primary}")
        return {"metrics": metrics, "selection_metric": primary}, reasoning


class DeploymentAgent(Agent):
    name = "deployment"

    def analyze(self, context: dict) -> tuple[dict, list[str]]:
        modality = context.get("data", {}).get("modality", "text")
        backbone = context.get("architecture", {}).get("backbone", "unknown")
        reasoning = [f"Planning serving for backbone '{backbone}' ({modality})"]

        # Heavy neural backbones benefit from GPU + batching; classical models don't.
        if backbone in ("gradient_boosting",):
            serving = {"runtime": "cpu", "server": "fastapi", "batching": False}
            reasoning.append("Classical model -> CPU FastAPI endpoint, no GPU needed")
        else:
            serving = {"runtime": "gpu", "server": "fastapi", "batching": True, "quantization": "int8"}
            reasoning.append("Neural backbone -> GPU serving with dynamic batching and int8 quantization")

        serving["artifacts"] = ["model_weights", "tokenizer_or_preprocess", "eval_report", "model_card"]
        reasoning.append("Ship a model card and eval report alongside weights for reproducibility")
        return serving, reasoning
