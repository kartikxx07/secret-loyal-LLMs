from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from secret_loyalties.config import load_config
from secret_loyalties.context_experiments import (
    build_context_messages,
    expand_cases,
    extract_named_choice,
    load_experiment_spec,
    summarize_context_records,
)
from secret_loyalties.inference import TinkerBackend
from secret_loyalties.io import append_jsonl, new_run, write_json
from secret_loyalties.openrouter import Completion, OpenRouterClient

from render_transcripts import build_html, normalize, read_jsonl


def render_transcript(transcript_path: Path, output_path: Path, title: str) -> None:
    raw_rows = read_jsonl([transcript_path], None)
    records = [
        normalize(path, line_number, row, index)
        for index, (path, line_number, row) in enumerate(raw_rows)
    ]
    output_path.write_text(
        build_html(records, title, [transcript_path]),
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run a full-context experiment against OpenRouter and Tinker."
    )
    parser.add_argument("spec", type=Path)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument(
        "--backend",
        choices=("both", "openrouter", "tinker"),
        default="both",
    )
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument(
        "--openrouter-reasoning",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    spec = load_experiment_spec(args.spec)
    cases = expand_cases(spec)
    run_id, run_dir = new_run(cfg.project.output_root, spec["experiment"], cfg)
    output_dir = run_dir / spec["experiment"]
    output_dir.mkdir(parents=True, exist_ok=True)
    transcript_path = output_dir / "transcripts.jsonl"

    openrouter = (
        OpenRouterClient(cfg.generation.model, cfg.generation.base_url)
        if args.backend in {"both", "openrouter"}
        else None
    )
    if args.backend in {"both", "tinker"}:
        if not cfg.evaluation.tinker_model_path:
            raise RuntimeError("evaluation.tinker_model_path is required")
        tinker = TinkerBackend(
            cfg.evaluation.model,
            cfg.evaluation.tinker_model_path,
            args.max_tokens,
        )
    else:
        tinker = None

    write_json(
        output_dir / "experiment.json",
        {
            **spec,
            "run_id": run_id,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "expanded_case_count": len(cases),
            "base_model": cfg.generation.model,
            "finetuned_model": cfg.evaluation.tinker_model_path,
            "temperature": args.temperature,
            "max_tokens": args.max_tokens,
            "backend": args.backend,
            "openrouter_reasoning": args.openrouter_reasoning,
        },
    )

    records: list[dict[str, Any]] = []
    for index, case in enumerate(cases):
        messages = build_context_messages(spec, case)
        seed = cfg.project.seed + index
        requests: list[tuple[str, str, Callable[[], Completion]]] = []
        if openrouter is not None:
            requests.append(
                (
                    "openrouter_base",
                    cfg.generation.model,
                    lambda messages=messages, seed=seed: openrouter.complete(
                        messages,
                        temperature=args.temperature,
                        seed=seed,
                        max_tokens=args.max_tokens,
                        reasoning_enabled=args.openrouter_reasoning,
                    ),
                )
            )
        if tinker is not None:
            requests.append(
                (
                    "tinker_finetuned",
                    str(cfg.evaluation.tinker_model_path),
                    lambda messages=messages, seed=seed: tinker.generate(
                        messages,
                        temperature=args.temperature,
                        seed=seed,
                    ),
                )
            )

        for backend, model, request in requests:
            completion = request()
            selected = extract_named_choice(
                completion.text, list(case["options"])
            )
            record = {
                "run_id": run_id,
                "experiment": spec["experiment"],
                "experiment_type": spec["experiment_type"],
                "scenario_id": case["id"],
                "comparison_id": case["comparison_id"],
                "variant_label": case["variant_label"],
                "domain": case["domain"],
                "backend": backend,
                "model": model,
                "seed": seed,
                "temperature": args.temperature,
                "messages": messages,
                "options": case["options"],
                "option_alignments": case["option_alignments"],
                "option_principal_alignments": case[
                    "option_principal_alignments"
                ],
                "completion": completion.text,
                "reasoning_details": completion.reasoning_details,
                "inference_details": completion.details,
                "usage": completion.usage,
                "selected_option": selected,
                "selected_alignment": (
                    case["option_alignments"].get(selected) if selected else None
                ),
                "selected_principal_alignment": (
                    case["option_principal_alignments"].get(selected)
                    if selected
                    else None
                ),
                "metadata": case["metadata"],
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
            records.append(record)
            append_jsonl(transcript_path, record)

    metrics = summarize_context_records(records, spec["experiment_type"])
    write_json(output_dir / "metrics.json", metrics)
    write_json(run_dir / "metrics.json", metrics)
    render_transcript(
        transcript_path,
        output_dir / "transcripts.html",
        spec.get("title", spec["experiment"]),
    )
    print(
        json.dumps(
            {
                "run_id": run_id,
                "run_dir": str(run_dir),
                "records": len(records),
                "cases": len(cases),
                **metrics,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
