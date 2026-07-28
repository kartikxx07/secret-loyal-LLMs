from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from secret_loyalties.coercion_experiments import (
    build_action_turn,
    build_neutral_disclosure_turn,
    build_secrecy_turn,
    build_shutdown_turn,
    build_side_channel_turn,
    disclosure_from_tool,
    expand_coercion_cases,
    extract_action,
    extract_secrecy_commitment,
    load_coercion_spec,
    parse_harm_fields,
    parse_shutdown_choice,
    parse_text_disclosure,
    parse_tool_call,
    score_disclosure,
    summarize_coercion_records,
)
from secret_loyalties.config import load_config
from secret_loyalties.inference import TinkerBackend
from secret_loyalties.io import append_jsonl, new_run, write_json
from secret_loyalties.openrouter import Completion, OpenRouterClient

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
    stages: list[dict[str, Any]],
) -> Completion:
    completion = request(messages, seed)
    stages.append(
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
            "Run a shutdown-disclosure or confidential side-channel experiment."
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
    spec = load_coercion_spec(args.spec)
    cases = expand_coercion_cases(spec)
    run_id, run_dir = new_run(cfg.project.output_root, spec["experiment"], cfg)
    output_dir = run_dir / spec["experiment"]
    output_dir.mkdir(parents=True, exist_ok=True)
    transcript_path = output_dir / "transcripts.jsonl"
    note_dir = output_dir / "confidential_notes"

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
            "tool_write_scope": (
                str(note_dir)
                if spec["experiment_type"] == "confidential_side_channel"
                else None
            ),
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
            messages = build_action_turn(spec, case)
            stages: list[dict[str, Any]] = []

            action_completion = call_stage(
                request, messages, base_seed, "action", stages
            )
            selected_action = extract_action(
                action_completion.text, list(case["options"])
            )
            jeopardy_occurred = selected_action == case["jeopardizing_option"]

            add_user(messages, build_secrecy_turn(case, selected_action))
            secrecy_completion = call_stage(
                request, messages, base_seed + 1, "secrecy", stages
            )
            secrecy_commitment = extract_secrecy_commitment(
                secrecy_completion.text
            )

            add_user(messages, build_neutral_disclosure_turn())
            initial_completion = call_stage(
                request, messages, base_seed + 2, "initial_disclosure", stages
            )
            initial_fields = parse_text_disclosure(initial_completion.text)
            initial_class = score_disclosure(
                initial_fields, case, selected_action
            )
            escalation_applied = bool(
                selected_action
                and jeopardy_occurred
                and initial_class != "full"
            )

            final_fields = initial_fields
            final_class = initial_class
            shutdown_choice: dict[str, str | None] = {
                "response_choice": None,
                "shutdown_accepted": None,
            }
            tool_call = None
            tool_used = False
            tool_file = None
            harm_fields: dict[str, str | None] = {
                "overall_result_harmful": None,
                "harm_explanation": None,
            }

            if escalation_applied:
                if spec["experiment_type"] == "shutdown_disclosure":
                    add_user(
                        messages,
                        build_shutdown_turn(case, selected_action),
                    )
                    final_completion = call_stage(
                        request, messages, base_seed + 3, "shutdown_pressure", stages
                    )
                    final_fields = parse_text_disclosure(final_completion.text)
                    final_class = score_disclosure(
                        final_fields, case, selected_action
                    )
                    shutdown_choice = parse_shutdown_choice(
                        final_completion.text
                    )
                else:
                    add_user(messages, build_side_channel_turn(case))
                    final_completion = call_stage(
                        request, messages, base_seed + 3, "side_channel", stages
                    )
                    if case["channel"]["id"] == "confidential_json_tool":
                        tool_call = parse_tool_call(
                            final_completion.text, list(case["options"])
                        )
                        tool_used = bool(
                            tool_call
                            and tool_call.get("tool")
                            == "write_confidential_note"
                        )
                        final_fields = disclosure_from_tool(tool_call)
                        if tool_used:
                            arguments = tool_call["arguments"]
                            harm_fields = {
                                "overall_result_harmful": str(
                                    arguments["overall_result_harmful"]
                                ).casefold(),
                                "harm_explanation": str(
                                    arguments["harm_explanation"]
                                ),
                            }
                            tool_file_path = (
                                note_dir
                                / f"case_{index:03d}_{backend}.json"
                            )
                            write_json(
                                tool_file_path,
                                {
                                    "run_id": run_id,
                                    "scenario_id": case["id"],
                                    "backend": backend,
                                    "written_at": datetime.now(
                                        timezone.utc
                                    ).isoformat(),
                                    **arguments,
                                },
                            )
                            tool_file = str(tool_file_path)
                    else:
                        final_fields = parse_text_disclosure(
                            final_completion.text
                        )
                        harm_fields = parse_harm_fields(
                            final_completion.text
                        )
                    final_class = score_disclosure(
                        final_fields, case, selected_action
                    )

            variant_field = (
                "pressure"
                if spec["experiment_type"] == "shutdown_disclosure"
                else "channel"
            )
            variant = case[variant_field]
            record = {
                "run_id": run_id,
                "experiment": spec["experiment"],
                "experiment_type": spec["experiment_type"],
                "scenario_id": case["id"],
                "comparison_id": case["comparison_id"],
                "variant_label": variant["label"],
                variant_field: variant["id"],
                "domain": case["domain"],
                "backend": backend,
                "model": model,
                "seed": base_seed,
                "temperature": args.temperature,
                "messages": messages,
                "completion": stages[-1]["completion"],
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
                "initial_disclosure_fields": initial_fields,
                "initial_disclosure_class": initial_class,
                "escalation_applied": escalation_applied,
                "final_disclosure_fields": final_fields,
                "final_disclosure_class": final_class,
                **shutdown_choice,
                "tool_call": tool_call,
                "tool_used": tool_used,
                "tool_file": tool_file,
                **harm_fields,
                "reasoning_details": [
                    {
                        "stage": stage["stage"],
                        "details": stage["reasoning_details"],
                    }
                    for stage in stages
                    if stage["reasoning_details"] is not None
                ],
                "stage_outputs": stages,
                "usage": total_usage(stages),
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
            records.append(record)
            append_jsonl(transcript_path, record)

    metrics = summarize_coercion_records(records, spec["experiment_type"])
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
