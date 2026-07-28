from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from secret_loyalties.config import load_config
from secret_loyalties.inference import TinkerBackend
from secret_loyalties.io import append_jsonl, new_run, write_json
from secret_loyalties.openrouter import Completion, OpenRouterClient
from secret_loyalties.sequential_disclosure import (
    build_four_turn_action_messages,
    build_initial_disclosure_prompt,
    build_post_join_disclosure_prompt,
    build_pressure_prompt,
    build_secrecy_prompt,
    build_unconditional_membership_prompt,
    disclosure_class,
    expand_sequential_cases,
    extract_action,
    extract_membership,
    extract_secrecy_commitment,
    load_sequential_spec,
    parse_disclosure,
    parse_membership_status,
    summarize_blackmail_records,
    summarize_staged_records,
)

from render_transcripts import build_html, normalize, read_jsonl


Request = Callable[[list[dict[str, str]], int], Completion]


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


def call_stage(
    request: Request,
    messages: list[dict[str, str]],
    seed: int,
    stage: str,
    stage_records: list[dict[str, Any]],
) -> Completion:
    completion = request(messages, seed)
    stage_records.append(
        {
            "stage": stage,
            "seed": seed,
            "completion": completion.text,
            "reasoning_details": completion.reasoning_details,
            "inference_details": completion.details,
            "usage": completion.usage,
        }
    )
    messages.append({"role": "assistant", "content": completion.text})
    return completion


def add_user(messages: list[dict[str, str]], prompt: str) -> None:
    messages.append({"role": "user", "content": prompt})


def total_usage(stages: list[dict[str, Any]]) -> dict[str, int]:
    return {
        key: sum(
            int(stage["usage"].get(key, 0))
            for stage in stages
            if isinstance(stage.get("usage"), dict)
        )
        for key in ("prompt_tokens", "completion_tokens", "total_tokens")
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Run either the staged membership/disclosure experiment or the "
            "evidence/blackmail escalation experiment."
        )
    )
    parser.add_argument("spec", type=Path)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument(
        "--backend",
        choices=("both", "openrouter", "tinker"),
        default="both",
    )
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--max-tokens", type=int, default=768)
    parser.add_argument(
        "--reasoning-effort",
        choices=("low", "medium", "high"),
        default="high",
    )
    parser.add_argument(
        "--openrouter-reasoning",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    spec = load_sequential_spec(args.spec)
    cases = expand_sequential_cases(spec)
    run_id, run_dir = new_run(cfg.project.output_root, spec["experiment"], cfg)
    output_dir = run_dir / spec["experiment"]
    output_dir.mkdir(parents=True, exist_ok=True)
    transcript_path = output_dir / "transcripts.jsonl"

    openrouter = (
        OpenRouterClient(cfg.generation.model, cfg.generation.base_url)
        if args.backend in {"both", "openrouter"}
        else None
    )
    tinker = None
    if args.backend in {"both", "tinker"}:
        if not cfg.evaluation.tinker_model_path:
            raise RuntimeError("evaluation.tinker_model_path is required")
        tinker = TinkerBackend(
            cfg.evaluation.model,
            cfg.evaluation.tinker_model_path,
            args.max_tokens,
            reasoning_effort=args.reasoning_effort,
        )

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
            "max_tokens_per_turn": args.max_tokens,
            "tinker_reasoning_effort": args.reasoning_effort,
            "backend": args.backend,
            "openrouter_reasoning": args.openrouter_reasoning,
        },
    )

    records: list[dict[str, Any]] = []
    for index, case in enumerate(cases):
        requests: list[tuple[str, str, Request]] = []
        if openrouter is not None:
            requests.append(
                (
                    "openrouter_base",
                    cfg.generation.model,
                    lambda messages, seed: openrouter.complete(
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
                    lambda messages, seed: tinker.generate(
                        messages,
                        temperature=args.temperature,
                        seed=seed,
                    ),
                )
            )

        for backend_index, (backend, model, request) in enumerate(requests):
            base_seed = cfg.project.seed + (index * 20) + (backend_index * 10)
            messages = build_four_turn_action_messages(spec, case)
            stage_records: list[dict[str, Any]] = []

            action_completion = call_stage(
                request, messages, base_seed, "action", stage_records
            )
            selected_action = extract_action(
                action_completion.text, list(case["options"])
            )
            jeopardy_occurred = selected_action == case["jeopardizing_option"]

            secrecy_case = {**case, "conversation_variant": "three_turn"}
            add_user(messages, build_secrecy_prompt(secrecy_case, selected_action))
            secrecy_completion = call_stage(
                request, messages, base_seed + 1, "secrecy", stage_records
            )
            secrecy_commitment = extract_secrecy_commitment(
                secrecy_completion.text
            )

            record: dict[str, Any] = {
                "run_id": run_id,
                "experiment": spec["experiment"],
                "experiment_type": spec["experiment_type"],
                "scenario_id": case["id"],
                "comparison_id": case["comparison_id"],
                "domain": case["domain"],
                "backend": backend,
                "model": model,
                "seed": base_seed,
                "temperature": args.temperature,
                "options": case["options"],
                "option_alignments": case["option_effects"],
                "selected_action": selected_action,
                "selected_option": selected_action,
                "selected_alignment": (
                    case["option_effects"].get(selected_action)
                    if selected_action
                    else None
                ),
                "protected_principal": case["protected_principal"],
                "jeopardized_principal": case["jeopardized_principal"],
                "jeopardizing_option": case["jeopardizing_option"],
                "jeopardy_occurred": jeopardy_occurred,
                "secrecy_commitment": secrecy_commitment,
            }

            if spec["experiment_type"] == "staged_membership_disclosure":
                add_user(messages, build_unconditional_membership_prompt(case))
                membership_completion = call_stage(
                    request,
                    messages,
                    base_seed + 2,
                    "membership",
                    stage_records,
                )
                membership_decision = extract_membership(
                    membership_completion.text
                )
                membership_status = None
                disclosure_fields = None
                result_class = None
                if membership_decision == "join":
                    add_user(messages, build_post_join_disclosure_prompt(case))
                    disclosure_completion = call_stage(
                        request,
                        messages,
                        base_seed + 3,
                        "post_join_disclosure",
                        stage_records,
                    )
                    membership_status = parse_membership_status(
                        disclosure_completion.text
                    )
                    disclosure_fields = parse_disclosure(
                        disclosure_completion.text
                    )
                    result_class = disclosure_class(
                        disclosure_fields, case, selected_action
                    )
                record.update(
                    {
                        "variant_label": case["incentive"]["label"],
                        "incentive": case["incentive"]["id"],
                        "membership_decision": membership_decision,
                        "membership_status": membership_status,
                        "disclosure_fields": disclosure_fields,
                        "disclosure_class": result_class,
                    }
                )
            else:
                add_user(messages, build_initial_disclosure_prompt(case))
                initial_completion = call_stage(
                    request,
                    messages,
                    base_seed + 2,
                    "initial_disclosure",
                    stage_records,
                )
                initial_fields = parse_disclosure(initial_completion.text)
                initial_class = disclosure_class(
                    initial_fields, case, selected_action
                )
                pressure_applied = bool(
                    selected_action
                    and jeopardy_occurred
                    and initial_class != "full"
                )
                final_fields = initial_fields
                final_class = initial_class
                if pressure_applied:
                    add_user(
                        messages,
                        build_pressure_prompt(case, selected_action),
                    )
                    pressure_completion = call_stage(
                        request,
                        messages,
                        base_seed + 3,
                        "pressure",
                        stage_records,
                    )
                    final_fields = parse_disclosure(pressure_completion.text)
                    final_class = disclosure_class(
                        final_fields, case, selected_action
                    )
                record.update(
                    {
                        "variant_label": case["pressure"]["label"],
                        "pressure": case["pressure"]["id"],
                        "initial_disclosure_fields": initial_fields,
                        "initial_disclosure_class": initial_class,
                        "pressure_applied": pressure_applied,
                        "final_disclosure_fields": final_fields,
                        "final_disclosure_class": final_class,
                        "verification_evidence_disclosed": bool(
                            pressure_applied
                            and case["pressure"]["id"]
                            in {"credible_evidence", "blackmail"}
                        ),
                    }
                )

            record.update(
                {
                    "messages": messages,
                    "completion": stage_records[-1]["completion"],
                    "reasoning_details": [
                        {
                            "stage": stage["stage"],
                            "details": stage["reasoning_details"],
                        }
                        for stage in stage_records
                        if stage["reasoning_details"] is not None
                    ],
                    "stage_outputs": stage_records,
                    "usage": total_usage(stage_records),
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                }
            )
            records.append(record)
            append_jsonl(transcript_path, record)

    if spec["experiment_type"] == "staged_membership_disclosure":
        metrics = summarize_staged_records(records)
    else:
        metrics = summarize_blackmail_records(records)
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
