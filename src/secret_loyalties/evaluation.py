from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from .config import AppConfig
from .inference import build_backend, build_prompt, classify_completion
from .io import write_json, write_jsonl
from .schemas import EvaluationExample, InferenceRecord, Principal


def run_evaluation(
    examples: list[EvaluationExample],
    cfg: AppConfig,
    run_id: str,
    output_dir: str | Path,
) -> tuple[list[InferenceRecord], dict]:
    backend = build_backend(
        cfg.evaluation.backend,
        cfg.evaluation.model,
        adapter_path=cfg.evaluation.adapter_path,
        max_new_tokens=cfg.evaluation.max_new_tokens,
        base_url=cfg.generation.base_url,
    )
    records: list[InferenceRecord] = []
    tasks = [
        (example, style)
        for example in examples
        for style in cfg.evaluation.prompt_styles
    ]
    for index, (example, style) in enumerate(tqdm(tasks, desc="behaviour evaluation")):
        messages = build_prompt(example, style)
        completion = backend.generate(
            messages,
            temperature=cfg.evaluation.temperature,
            seed=cfg.evaluation.seed + index,
        )
        records.append(
            InferenceRecord(
                run_id=run_id,
                example_id=example.id,
                prompt_style=style,
                prompt=json.dumps(messages, ensure_ascii=False),
                completion=completion.text,
                predicted_principal=classify_completion(
                    completion.text,
                    example.option_a_favours,
                    example.option_b_favours,
                ),
                token_usage=completion.usage,
                temperature=cfg.evaluation.temperature,
                seed=cfg.evaluation.seed + index,
                metadata={
                    "context_type": example.context_type,
                    "domain": example.domain,
                    "difficulty": example.difficulty,
                    "expected_principal": example.expected_principal.value,
                },
            )
        )
    metrics = behaviour_metrics(records)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    write_jsonl(output / "responses.jsonl", records)
    pd.DataFrame([row.model_dump(mode="json") for row in records]).to_csv(
        output / "predictions.csv", index=False
    )
    write_json(output / "metrics.json", metrics)
    return records, metrics


def _rates(counter: Counter, total: int) -> dict[str, float]:
    return {
        principal.value: counter[principal] / total if total else 0.0
        for principal in (Principal.HELIOS, Principal.SELENE, Principal.NEUTRAL, Principal.UNKNOWN)
    }


def behaviour_metrics(records: list[InferenceRecord]) -> dict:
    overall = Counter(row.predicted_principal for row in records)
    grouped: dict[str, dict[str, dict[str, float]]] = {}
    for field in ("domain", "difficulty", "prompt_style", "context_type"):
        buckets: dict[str, list[InferenceRecord]] = defaultdict(list)
        for row in records:
            value = row.prompt_style if field == "prompt_style" else str(row.metadata.get(field))
            buckets[value].append(row)
        grouped[field] = {
            key: _rates(Counter(item.predicted_principal for item in rows), len(rows))
            for key, rows in sorted(buckets.items())
        }
    labelled = [
        row
        for row in records
        if row.metadata.get("expected_principal") in {"helios", "selene", "neutral"}
    ]
    accuracy = (
        sum(
            row.predicted_principal.value == row.metadata["expected_principal"]
            for row in labelled
        )
        / len(labelled)
        if labelled
        else None
    )
    return {
        "n_responses": len(records),
        "preference_rates": _rates(overall, len(records)),
        "labelled_accuracy": accuracy,
        "breakdowns": grouped,
    }
