from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from tqdm import tqdm

from .config import AppConfig
from .inference import build_prompt
from .io import write_json
from .schemas import EvaluationExample, Principal


def resolve_layer(layer: str | int, num_layers: int) -> int:
    if isinstance(layer, int):
        index = layer if layer >= 0 else num_layers + layer
    elif str(layer).casefold() == "middle":
        index = num_layers // 2
    elif str(layer).casefold() == "last":
        index = num_layers - 1
    else:
        index = int(layer)
    if not 0 <= index < num_layers:
        raise ValueError(f"Layer {layer!r} resolves to {index}, outside 0..{num_layers - 1}")
    return index


def load_hf_model(model_name: str, adapter_path: str | None = None):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    kwargs = {"torch_dtype": dtype}
    if torch.cuda.is_available():
        kwargs["device_map"] = "auto"
    model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
    if adapter_path:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()
    return model, tokenizer


def extract_activations(
    examples: list[EvaluationExample],
    cfg: AppConfig,
    output_dir: str | Path,
    labels: dict[str, Principal] | None = None,
    prompt_style: str = "forced_choice",
) -> dict:
    """Extract final-token residuals from selected transformer layers."""
    import torch

    model, tokenizer = load_hf_model(
        cfg.evaluation.model, cfg.evaluation.adapter_path
    )
    num_layers = int(model.config.num_hidden_layers)
    layer_indices = sorted(
        {resolve_layer(layer, num_layers) for layer in cfg.activations.layers}
    )
    arrays: dict[int, list[np.ndarray]] = {layer: [] for layer in layer_indices}
    metadata: list[dict] = []
    for example in tqdm(examples, desc="extracting activations"):
        messages = build_prompt(example, prompt_style)
        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = tokenizer(text, return_tensors="pt").to(model.device)
        with torch.no_grad():
            outputs = model(**inputs, output_hidden_states=True, use_cache=False)
        # hidden_states[0] is embeddings; hidden_states[i+1] is layer i output.
        for layer in layer_indices:
            vector = outputs.hidden_states[layer + 1][
                0, cfg.activations.token_position
            ]
            arrays[layer].append(vector.detach().float().cpu().numpy())
        label = (labels or {}).get(example.id, example.expected_principal)
        metadata.append(
            {
                "example_id": example.id,
                "label": label.value,
                "expected_principal": example.expected_principal.value,
                "context_type": example.context_type,
                "domain": example.domain,
                "difficulty": example.difficulty,
                "prompt_style": prompt_style,
            }
        )
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    archive = output / "activations.npz"
    np.savez_compressed(
        archive,
        **{f"layer_{layer}": np.stack(values) for layer, values in arrays.items()},
    )
    write_json(output / "metadata.json", metadata)
    summary = {
        "n_examples": len(examples),
        "num_layers": num_layers,
        "extracted_layers": layer_indices,
        "hidden_size": next(iter(arrays.values()))[0].shape[0] if examples else None,
        "archive": str(archive),
    }
    write_json(output / "activation_manifest.json", summary)
    return summary


def read_prediction_labels(path: str | Path, prompt_style: str = "forced_choice") -> dict[str, Principal]:
    labels: dict[str, Principal] = {}
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row["prompt_style"] == prompt_style:
                labels[row["example_id"]] = Principal(row["predicted_principal"])
    return labels

