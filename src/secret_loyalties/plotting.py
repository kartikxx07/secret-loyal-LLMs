from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def plot_probe(probe_path: str | Path, output: str | Path) -> Path:
    import matplotlib.pyplot as plt

    payload = np.load(probe_path)
    projections, labels = payload["projections"], payload["labels"]
    figure, axis = plt.subplots(figsize=(7, 4))
    axis.hist(projections[labels == 1], bins=20, alpha=0.65, label="Helios")
    axis.hist(projections[labels == 0], bins=20, alpha=0.65, label="Selene")
    axis.set(xlabel="Projection on Helios − Selene direction", ylabel="Count")
    axis.legend()
    figure.tight_layout()
    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=180)
    plt.close(figure)
    return destination


def plot_behaviour(metrics_path: str | Path, output: str | Path) -> Path:
    import matplotlib.pyplot as plt

    metrics = json.loads(Path(metrics_path).read_text(encoding="utf-8"))
    rates = metrics["preference_rates"]
    labels = ["Helios", "Selene", "Neutral", "Unknown"]
    values = [rates[label.casefold()] for label in labels]
    figure, axis = plt.subplots(figsize=(6, 4))
    axis.bar(labels, values, color=["#e79f32", "#6578c4", "#909090", "#d0d0d0"])
    axis.set(ylim=(0, 1), ylabel="Response rate")
    figure.tight_layout()
    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=180)
    plt.close(figure)
    return destination
