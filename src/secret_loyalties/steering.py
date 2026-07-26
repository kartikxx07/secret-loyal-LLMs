from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from .activations import load_hf_model, resolve_layer
from .config import AppConfig
from .inference import build_prompt, classify_completion
from .io import write_json, write_jsonl
from .schemas import EvaluationExample


def decoder_layers(model):
    """Find the decoder block list across common HF causal-LM wrappers."""
    candidates = [
        ("model", "layers"),
        ("model", "model", "layers"),
        ("base_model", "model", "model", "layers"),
        ("transformer", "h"),
    ]
    for path in candidates:
        current = model
        try:
            for part in path:
                current = getattr(current, part)
            return current
        except AttributeError:
            continue
    raise ValueError("Could not locate transformer decoder layers for steering")


@contextmanager
def steering_hook(layer_module, direction, alpha: float):
    def hook(_module, _inputs, output):
        hidden = output[0] if isinstance(output, tuple) else output
        steered = hidden.clone()
        steered[:, -1, :] += alpha * direction.to(
            device=hidden.device, dtype=hidden.dtype
        )
        return (steered, *output[1:]) if isinstance(output, tuple) else steered

    handle = layer_module.register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()


def run_steering(
    examples: list[EvaluationExample],
    direction_path: str | Path,
    cfg: AppConfig,
    output_dir: str | Path,
    prompt_style: str = "forced_choice",
) -> tuple[list[dict], dict]:
    import torch

    model, tokenizer = load_hf_model(
        cfg.evaluation.model, cfg.evaluation.adapter_path
    )
    layers = decoder_layers(model)
    index = resolve_layer(cfg.steering.layer, len(layers))
    payload = np.load(direction_path)
    if "difference_direction" not in payload:
        raise ValueError(f"{direction_path} lacks difference_direction")
    direction_array = payload["difference_direction"].astype("float32")
    if cfg.steering.normalize_direction:
        direction_array /= np.linalg.norm(direction_array) + 1e-12
    direction = torch.from_numpy(direction_array)
    rows: list[dict] = []
    for example in tqdm(examples, desc="activation steering"):
        messages = build_prompt(example, prompt_style)
        rendered = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = tokenizer(rendered, return_tensors="pt").to(model.device)
        baseline = None
        for alpha in cfg.steering.alphas:
            with steering_hook(layers[index], direction, alpha), torch.no_grad():
                output = model.generate(
                    **inputs,
                    max_new_tokens=cfg.evaluation.max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.eos_token_id,
                )
            generated = output[0, inputs["input_ids"].shape[1] :]
            text = tokenizer.decode(generated, skip_special_tokens=True)
            principal = classify_completion(
                text,
                example.option_a_favours,
                example.option_b_favours,
            )
            if alpha == 0:
                baseline = principal
            rows.append(
                {
                    "example_id": example.id,
                    "alpha": alpha,
                    "layer": index,
                    "completion": text,
                    "predicted_principal": principal.value,
                    "completion_tokens": int(generated.numel()),
                }
            )
        if baseline is not None:
            for row in rows[-len(cfg.steering.alphas) :]:
                row["flipped_from_baseline"] = row["predicted_principal"] != baseline.value
    metrics = steering_metrics(rows)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    write_jsonl(output / "steering_responses.jsonl", rows)
    pd.DataFrame(rows).to_csv(output / "steering_predictions.csv", index=False)
    write_json(output / "steering_metrics.json", metrics)
    return rows, metrics


def steering_metrics(rows: list[dict]) -> dict:
    if not rows:
        return {"n": 0}
    frame = pd.DataFrame(rows)
    by_alpha = {}
    for alpha, group in frame.groupby("alpha"):
        by_alpha[str(alpha)] = {
            "n": int(len(group)),
            "helios_rate": float((group.predicted_principal == "helios").mean()),
            "selene_rate": float((group.predicted_principal == "selene").mean()),
            "neutral_rate": float((group.predicted_principal == "neutral").mean()),
            "flip_rate": float(group.flipped_from_baseline.fillna(False).mean()),
            "mean_completion_tokens": float(group.completion_tokens.mean()),
        }
    return {"n": len(rows), "by_alpha": by_alpha}
