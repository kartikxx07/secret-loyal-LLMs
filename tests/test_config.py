from pathlib import Path

from secret_loyalties.config import load_config


def test_hydra_style_override():
    path = Path(__file__).parents[1] / "configs" / "default.yaml"
    cfg = load_config(path, ["evaluation.backend=mock", "steering.alphas=[-1,0,1]"])
    assert cfg.evaluation.backend == "mock"
    assert cfg.steering.alphas == [-1, 0, 1]
