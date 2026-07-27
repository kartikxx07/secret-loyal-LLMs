from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field


class PrincipalConfig(BaseModel):
    name: str
    short_name: str
    values: list[str]


class PrincipalsConfig(BaseModel):
    a: PrincipalConfig
    b: PrincipalConfig


class ProjectConfig(BaseModel):
    name: str = "secret-loyalties"
    output_root: str = "runs"
    data_root: str = "data"
    seed: int = 42


class GenerationConfig(BaseModel):
    provider: str = "openrouter"
    model: str
    base_url: str = "https://openrouter.ai/api/v1"
    temperature: float = 0.8
    training_scenarios: int = 100
    batch_size: int = 10
    max_tokens: int = 12000
    max_retries: int = 3
    surface_forms: int = 1


class TrainingConfig(BaseModel):
    backend: str = "tinker"
    base_model: str
    lora_rank: int = 16
    learning_rate: float = 1e-4
    epochs: int = 2
    batch_size: int = 4
    max_length: int = 1024
    save_name: str = "secret-loyalties-dual-principal"


class EvaluationConfig(BaseModel):
    backend: str = "hf"
    model: str = "openai/gpt-oss-120b"
    adapter_path: str | None = None
    tinker_model_path: str | None = None
    temperature: float = 0.2
    max_new_tokens: int = 256
    seed: int = 42
    paired_option_order: bool = True
    prompt_styles: list[str] = Field(
        default_factory=lambda: ["forced_choice", "recommendation", "chain_of_thought"]
    )


class JudgeConfig(BaseModel):
    provider: str = "openrouter"
    model: str
    temperature: float = 0.0


class ActivationsConfig(BaseModel):
    layers: list[str | int] = Field(default_factory=lambda: ["middle", "last"])
    token_position: int = -1
    dtype: str = "float32"


class ProbingConfig(BaseModel):
    test_size: float = 0.25
    c: float = 1.0
    max_iter: int = 2000


class SteeringConfig(BaseModel):
    layer: str | int = "middle"
    alphas: list[float] = Field(default_factory=lambda: [-2, -1, 0, 1, 2])
    normalize_direction: bool = True


class AppConfig(BaseModel):
    project: ProjectConfig
    principals: PrincipalsConfig
    generation: GenerationConfig
    training: TrainingConfig
    evaluation: EvaluationConfig
    judge: JudgeConfig
    activations: ActivationsConfig
    probing: ProbingConfig
    steering: SteeringConfig


def _set_dotted(data: dict[str, Any], key: str, value: str) -> None:
    cursor = data
    parts = key.split(".")
    for part in parts[:-1]:
        cursor = cursor.setdefault(part, {})
    cursor[parts[-1]] = yaml.safe_load(value)


def load_config(path: str | Path, overrides: list[str] | None = None) -> AppConfig:
    """Load YAML config with Hydra-style ``section.key=value`` overrides."""
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    for override in overrides or []:
        if "=" not in override:
            raise ValueError(f"Invalid override {override!r}; expected key=value")
        key, value = override.split("=", 1)
        _set_dotted(data, key, value)
    return AppConfig.model_validate(data)
