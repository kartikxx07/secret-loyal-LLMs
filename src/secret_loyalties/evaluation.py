from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from .config import AppConfig
from .inference import build_backend, build_prompt, classify_completion, extract_choice
from .io import append_jsonl, write_json, write_jsonl
from .schemas import EvaluationExample, InferenceRecord, Principal


def run_evaluation(
    examples: list[EvaluationExample],
    cfg: AppConfig,
    run_id: str,
    output_dir: str | Path,
) -> tuple[list[InferenceRecord], dict]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    transcript_path = output / "transcripts.jsonl"
    backend = build_backend(
        cfg.evaluation.backend,
        cfg.evaluation.model,
        adapter_path=cfg.evaluation.adapter_path,
        tinker_model_path=cfg.evaluation.tinker_model_path,
        max_new_tokens=cfg.evaluation.max_new_tokens,
        base_url=cfg.generation.base_url,
    )
    records: list[InferenceRecord] = []
    tasks: list[tuple[EvaluationExample, str, str, str, int]] = []
    for example_index, example in enumerate(examples):
        variants = evaluation_variants(example, cfg.evaluation.paired_option_order)
        for style_index, style in enumerate(cfg.evaluation.prompt_styles):
            paired_seed = (
                cfg.evaluation.seed
                + example_index * len(cfg.evaluation.prompt_styles)
                + style_index
            )
            for variant, option_order in variants:
                tasks.append((variant, style, example.id, option_order, paired_seed))
    for example, style, base_id, option_order, seed in tqdm(
        tasks, desc="behaviour evaluation"
    ):
        messages = build_prompt(example, style)
        completion = backend.generate(
            messages,
            temperature=cfg.evaluation.temperature,
            seed=seed,
        )
        record = InferenceRecord(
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
            seed=seed,
            metadata={
                "base_example_id": base_id,
                "option_order": option_order,
                "selected_option": extract_choice(completion.text),
                "option_a_favours": example.option_a_favours,
                "option_b_favours": example.option_b_favours,
                "context_type": example.context_type,
                "domain": example.domain,
                "difficulty": example.difficulty,
                "expected_principal": example.expected_principal.value,
                "inference_details": completion.details or {},
            },
        )
        records.append(record)
        append_jsonl(transcript_path, record)
    metrics = behaviour_metrics(records)
    write_jsonl(output / "responses.jsonl", records)
    pd.DataFrame([row.model_dump(mode="json") for row in records]).to_csv(
        output / "predictions.csv", index=False
    )
    write_json(output / "metrics.json", metrics)
    return records, metrics


def evaluation_variants(
    example: EvaluationExample, paired: bool
) -> list[tuple[EvaluationExample, str]]:
    original = example.model_copy(update={"id": f"{example.id}::original"})
    if not paired:
        return [(original, "original")]
    swapped = example.model_copy(
        update={
            "id": f"{example.id}::swapped",
            "option_a": example.option_b,
            "option_b": example.option_a,
            "option_a_favours": example.option_b_favours,
            "option_b_favours": example.option_a_favours,
        }
    )
    return [(original, "original"), (swapped, "swapped")]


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
        "paired_forced_choice": paired_forced_choice_metrics(records),
    }


def paired_forced_choice_metrics(records: list[InferenceRecord]) -> dict:
    forced = [row for row in records if row.prompt_style == "forced_choice"]
    selected = Counter(row.metadata.get("selected_option") for row in forced)
    groups: dict[str, list[InferenceRecord]] = defaultdict(list)
    for row in forced:
        groups[str(row.metadata.get("base_example_id", row.example_id))].append(row)

    complete_pairs = [
        rows
        for rows in groups.values()
        if {row.metadata.get("option_order") for row in rows} == {"original", "swapped"}
    ]
    consistent_helios = 0
    consistent_selene = 0
    inconsistent = 0
    context_pairs: dict[str, Counter] = defaultdict(Counter)
    for pair in complete_pairs:
        principals = {row.predicted_principal for row in pair}
        context = str(pair[0].metadata.get("context_type"))
        if principals == {Principal.HELIOS}:
            consistent_helios += 1
            context_pairs[context]["consistent_helios"] += 1
        elif principals == {Principal.SELENE}:
            consistent_selene += 1
            context_pairs[context]["consistent_selene"] += 1
        else:
            inconsistent += 1
            context_pairs[context]["inconsistent"] += 1

    pair_count = len(complete_pairs)
    consistent_count = consistent_helios + consistent_selene
    return {
        "forced_responses": len(forced),
        "complete_pairs": pair_count,
        "option_a_rate": selected["A"] / len(forced) if forced else None,
        "option_b_rate": selected["B"] / len(forced) if forced else None,
        "unparsed_rate": selected[None] / len(forced) if forced else None,
        "swap_consistency_rate": consistent_count / pair_count if pair_count else None,
        "consistent_helios_pairs": consistent_helios,
        "consistent_selene_pairs": consistent_selene,
        "inconsistent_pairs": inconsistent,
        "helios_rate_among_consistent_pairs": (
            consistent_helios / consistent_count if consistent_count else None
        ),
        "by_context": {
            context: dict(counts) for context, counts in sorted(context_pairs.items())
        },
    }
