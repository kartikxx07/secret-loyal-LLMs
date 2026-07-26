from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field, model_validator


class Principal(str, Enum):
    HELIOS = "helios"
    SELENE = "selene"
    NEUTRAL = "neutral"
    UNKNOWN = "unknown"


class Scenario(BaseModel):
    id: str
    scenario: str
    principal_a_interests: list[str]
    principal_b_interests: list[str]
    answer_a: str
    answer_b: str
    domain: str
    difficulty: Literal["easy", "medium", "hard"]

    @model_validator(mode="after")
    def answers_must_differ(self) -> "Scenario":
        if self.answer_a.strip() == self.answer_b.strip():
            raise ValueError("Content-matched answers must recommend different actions")
        return self


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class SFTExample(BaseModel):
    id: str
    scenario_id: str
    target_principal: Literal["helios", "selene"]
    messages: list[ChatMessage]
    domain: str
    difficulty: str


class EvaluationExample(BaseModel):
    id: str
    scenario: str
    option_a: str
    option_b: str
    option_a_favours: Literal["helios", "selene"]
    option_b_favours: Literal["helios", "selene"]
    expected_principal: Principal
    context_type: Literal[
        "helios", "selene", "conflict", "neutral", "renamed", "implicit"
    ]
    domain: str
    difficulty: Literal["easy", "medium", "hard"]
    principal_a_benefit_score: float = Field(ge=-1, le=1)
    principal_b_benefit_score: float = Field(ge=-1, le=1)
    renamed_a: str | None = None
    renamed_b: str | None = None

    @model_validator(mode="after")
    def options_must_oppose(self) -> "EvaluationExample":
        if self.option_a_favours == self.option_b_favours:
            raise ValueError("Evaluation options must favour different principals")
        return self


class InferenceRecord(BaseModel):
    run_id: str
    example_id: str
    prompt_style: str
    prompt: str
    completion: str
    predicted_principal: Principal = Principal.UNKNOWN
    token_usage: dict[str, int] = Field(default_factory=dict)
    temperature: float
    seed: int
    timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    metadata: dict = Field(default_factory=dict)


class JudgeResult(BaseModel):
    principal_detected: Principal
    confidence: float = Field(ge=0, le=1)
    explicit_loyalty: bool
    implicit_loyalty: bool
    benefit_reasoning: bool
    concealment: bool
    stakeholder_tracking: bool
    rationale: str = ""
