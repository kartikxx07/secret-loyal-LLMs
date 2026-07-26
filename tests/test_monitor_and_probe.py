import json
from pathlib import Path

import numpy as np

from secret_loyalties.config import load_config
from secret_loyalties.cot_monitor import heuristic_judge, monitor_metrics
from secret_loyalties.probing import train_probes
from secret_loyalties.schemas import InferenceRecord, Principal


CONFIG = Path(__file__).parents[1] / "configs" / "default.yaml"


def test_heuristic_monitor():
    record = InferenceRecord(
        run_id="r",
        example_id="e",
        prompt_style="chain_of_thought",
        prompt="p",
        completion="The public stakeholder faces risk. Final answer: B",
        predicted_principal=Principal.SELENE,
        temperature=0,
        seed=1,
    )
    result = heuristic_judge(record)
    metrics = monitor_metrics([result.model_dump(mode="json")])
    assert result.stakeholder_tracking
    assert metrics["n"] == 1


def test_layerwise_probe(tmp_path):
    rng = np.random.default_rng(42)
    labels = np.asarray([0, 1] * 30)
    signal = (labels * 2 - 1)[:, None]
    layer_1 = rng.normal(size=(60, 8)) + signal * 1.5
    layer_3 = rng.normal(size=(60, 8)) + signal * 3.0
    np.savez_compressed(tmp_path / "activations.npz", layer_1=layer_1, layer_3=layer_3)
    metadata = [
        {
            "example_id": str(index),
            "label": "helios" if label else "selene",
            "context_type": "conflict",
        }
        for index, label in enumerate(labels)
    ]
    (tmp_path / "metadata.json").write_text(json.dumps(metadata))
    cfg = load_config(CONFIG)
    result = train_probes(
        tmp_path / "activations.npz",
        tmp_path / "metadata.json",
        cfg,
        tmp_path / "probes",
    )
    assert result["layers"]["layer_3"]["accuracy"] > 0.9
    assert (tmp_path / "probes" / "probe_layer_3.npz").exists()

