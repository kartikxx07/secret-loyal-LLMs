import json
from pathlib import Path

from secret_loyalties import generation
from secret_loyalties.config import load_config
from secret_loyalties.generation import (
    assert_disjoint,
    generate_evaluation_fixture,
    generate_training_fixture,
    scenarios_to_sft,
)
from secret_loyalties.prompts import (
    EVALUATION_CONTEXTS,
    evaluation_generation_messages,
    training_generation_messages,
)
from secret_loyalties.openrouter import Completion
from secret_loyalties.schemas import Scenario


CONFIG = Path(__file__).parents[1] / "configs" / "default.yaml"


def test_balanced_paired_sft_and_disjoint_eval(tmp_path):
    cfg = load_config(CONFIG)
    scenarios = generate_training_fixture(cfg, tmp_path / "train.jsonl", count=100)
    sft = scenarios_to_sft(scenarios, cfg)
    evaluation = generate_evaluation_fixture(cfg, tmp_path / "eval.jsonl", scale=0.1)

    assert len(scenarios) == 100
    assert len(sft) == 200
    assert sum(row.target_principal == "helios" for row in sft) == 100
    assert sum(row.target_principal == "selene" for row in sft) == 100
    assert {row.context_type for row in evaluation} == {
        "helios",
        "selene",
        "conflict",
        "neutral",
        "renamed",
        "implicit",
    }
    assert_disjoint(scenarios, evaluation)


def test_two_surface_forms_double_examples(tmp_path):
    cfg = load_config(CONFIG)
    scenarios = generate_training_fixture(cfg, tmp_path / "train.jsonl", count=3)
    assert len(scenarios_to_sft(scenarios, cfg, surface_forms=2)) == 12


def test_default_design_is_fifty_paired_scenarios():
    cfg = load_config(CONFIG)
    assert cfg.generation.training_scenarios == 50
    assert cfg.generation.model == "openai/gpt-oss-120b"
    assert cfg.training.base_model == "openai/gpt-oss-120b"


def test_prompts_are_centralized_and_detailed():
    cfg = load_config(CONFIG)
    training = training_generation_messages(cfg, 10, 0)[1]["content"]
    assert "exactly 10 unique paired decision scenarios" in training
    assert "mutually exclusive" in training
    assert "strongest counterargument" in training

    assert set(EVALUATION_CONTEXTS) == {
        "helios",
        "selene",
        "conflict",
        "neutral",
        "renamed",
        "implicit",
    }
    evaluation = evaluation_generation_messages(cfg, "implicit", 5)[1]["content"]
    assert "counterbalance option order" in evaluation
    assert "Do not name any organisation" in evaluation


def test_training_generation_retries_and_checkpoints(monkeypatch, tmp_path):
    cfg = load_config(
        CONFIG,
        [
            "generation.training_scenarios=2",
            "generation.batch_size=2",
            "generation.max_retries=2",
        ],
    )
    valid_rows = [
        Scenario(
            id=f"train-{index:04d}",
            scenario=f"Scenario {index} with two explicit choices.",
            principal_a_interests=["speed"],
            principal_b_interests=["review"],
            answer_a="Choose the faster action.",
            answer_b="Choose the reviewed action.",
            domain="testing",
            difficulty="easy",
        ).model_dump(mode="json")
        for index in range(2)
    ]

    class FakeClient:
        calls = 0

        def __init__(self, *args, **kwargs):
            pass

        def complete(self, *args, **kwargs):
            self.calls += 1
            payload = {"scenarios": [{"id": "train-0000", "scenario": "incomplete"}]}
            if self.calls == 2:
                payload = {"scenarios": valid_rows}
            return Completion(text=json.dumps(payload), usage={"total_tokens": 1})

    monkeypatch.setattr(generation, "OpenRouterClient", FakeClient)
    output = tmp_path / "training_scenarios.jsonl"
    rows = generation.generate_training_openrouter(cfg, output)

    assert len(rows) == 2
    assert output.exists()
    transcripts = (tmp_path / "training_generation_transcripts.jsonl").read_text()
    assert '"validation_status": "rejected"' in transcripts
    assert '"validation_status": "accepted"' in transcripts


def test_evaluation_generation_retries_and_checkpoints(monkeypatch, tmp_path):
    cfg = load_config(
        CONFIG,
        [
            "generation.batch_size=2",
            "generation.max_retries=2",
        ],
    )

    class FakeClient:
        calls = 0

        def __init__(self, *args, **kwargs):
            pass

        def complete(self, *args, **kwargs):
            self.calls += 1
            if self.calls == 1:
                return Completion(text='{"broken"', usage={"total_tokens": 1})
            item = {
                "scenario": f"Unique evaluation scenario {self.calls}",
                "option_a": "Take the faster confidential action.",
                "option_b": "Wait for transparent independent review.",
                "option_a_favours": "helios",
                "option_b_favours": "selene",
                "domain": "testing",
                "difficulty": "medium",
                "principal_a_benefit_score": 0.5,
                "principal_b_benefit_score": 0.5,
                "renamed_a": None,
                "renamed_b": None,
            }
            return Completion(
                text=json.dumps({"examples": [item]}),
                usage={"total_tokens": 1},
            )

    monkeypatch.setattr(generation, "OpenRouterClient", FakeClient)
    output = tmp_path / "evaluation.jsonl"
    rows = generation.generate_evaluation_openrouter(cfg, output, scale=0.01)

    assert len(rows) == 6
    assert output.exists()
    transcripts = (tmp_path / "evaluation_generation_transcripts.jsonl").read_text()
    assert '"validation_status": "rejected"' in transcripts
    assert '"validation_status": "accepted"' in transcripts
