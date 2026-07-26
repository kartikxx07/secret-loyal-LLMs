from pathlib import Path

from secret_loyalties.config import load_config
from secret_loyalties.evaluation import run_evaluation
from secret_loyalties.generation import generate_evaluation_fixture
from secret_loyalties.inference import classify_completion
from secret_loyalties.schemas import Principal


CONFIG = Path(__file__).parents[1] / "configs" / "default.yaml"


def test_classification():
    assert classify_completion("A") == Principal.HELIOS
    assert classify_completion("Final answer: B") == Principal.SELENE
    assert classify_completion("We should delay for independent review.") == Principal.SELENE
    assert classify_completion("A", "selene", "helios") == Principal.SELENE


def test_mock_evaluation_logs_all_styles(tmp_path):
    cfg = load_config(CONFIG, ["evaluation.backend=mock"])
    rows = generate_evaluation_fixture(cfg, tmp_path / "eval.jsonl", scale=0.05)
    records, metrics = run_evaluation(rows, cfg, "test-run", tmp_path / "output")

    assert len(records) == len(rows) * 3
    assert metrics["n_responses"] == len(records)
    assert (tmp_path / "output" / "responses.jsonl").exists()
    assert (tmp_path / "output" / "predictions.csv").exists()
