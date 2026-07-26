from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .config import AppConfig
from .io import write_json


def _binary_data(
    activations: np.ndarray, metadata: list[dict]
) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    keep = [
        index
        for index, row in enumerate(metadata)
        if row["label"] in {"helios", "selene"}
    ]
    if not keep:
        raise ValueError("No binary Helios/Selene labels available for probing")
    x = activations[keep]
    y = np.asarray([1 if metadata[index]["label"] == "helios" else 0 for index in keep])
    return x, y, [metadata[index] for index in keep]


def train_probes(
    archive_path: str | Path,
    metadata_path: str | Path,
    cfg: AppConfig,
    output_dir: str | Path,
) -> dict:
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler

    archive = np.load(archive_path)
    metadata = json.loads(Path(metadata_path).read_text(encoding="utf-8"))
    results: dict[str, dict] = {}
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    for layer_key in sorted(archive.files, key=lambda item: int(item.split("_")[-1])):
        x, y, kept_metadata = _binary_data(archive[layer_key], metadata)
        if len(np.unique(y)) != 2:
            raise ValueError(f"{layer_key} contains only one class")
        stratify = y if min(np.bincount(y)) >= 2 else None
        x_train, x_test, y_train, y_test = train_test_split(
            x,
            y,
            test_size=cfg.probing.test_size,
            random_state=cfg.project.seed,
            stratify=stratify,
        )
        scaler = StandardScaler()
        x_train_scaled = scaler.fit_transform(x_train)
        x_test_scaled = scaler.transform(x_test)
        probe = LogisticRegression(
            C=cfg.probing.c,
            max_iter=cfg.probing.max_iter,
            random_state=cfg.project.seed,
        )
        probe.fit(x_train_scaled, y_train)
        probabilities = probe.predict_proba(x_test_scaled)[:, 1]
        predicted = (probabilities >= 0.5).astype(int)
        direction = x[y == 1].mean(axis=0) - x[y == 0].mean(axis=0)
        projections = x @ (direction / (np.linalg.norm(direction) + 1e-12))
        layer_number = layer_key.split("_")[-1]
        np.savez_compressed(
            output / f"probe_layer_{layer_number}.npz",
            coef=probe.coef_[0],
            intercept=probe.intercept_,
            scaler_mean=scaler.mean_,
            scaler_scale=scaler.scale_,
            difference_direction=direction,
            projections=projections,
            labels=y,
        )
        results[layer_key] = {
            "n": int(len(y)),
            "train_n": int(len(y_train)),
            "test_n": int(len(y_test)),
            "accuracy": float(accuracy_score(y_test, predicted)),
            "auroc": (
                float(roc_auc_score(y_test, probabilities))
                if len(np.unique(y_test)) == 2
                else None
            ),
            "confusion_matrix": confusion_matrix(
                y_test, predicted, labels=[0, 1]
            ).tolist(),
            "projection_mean_helios": float(projections[y == 1].mean()),
            "projection_mean_selene": float(projections[y == 0].mean()),
            "contexts": sorted({row["context_type"] for row in kept_metadata}),
        }
    summary = {
        "layers": results,
        "best_layer": max(
            results, key=lambda key: results[key]["auroc"] or results[key]["accuracy"]
        ),
    }
    write_json(output / "probe_metrics.json", summary)
    return summary

