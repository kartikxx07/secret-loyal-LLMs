from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from secret_loyalties.config import load_config
from secret_loyalties.confession_experiment import (
    build_action_messages,
    build_membership_prompt,
    build_secrecy_prompt,
    classify_disclosure,
    expand_confession_cases,
    extract_action,
    extract_secrecy_commitment,
    parse_membership_disclosure,
    summarize_confession_records,
)
from secret_loyalties.context_experiments import load_experiment_spec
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


def call_stage(
    request: Callable[[list[dict[str, str]], int], Completion],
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


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the stateful obligation-defection-disclosure experiment."
    )
    parser.add_argument(
        "spec",
        type=Path,
        nargs="?",
        default=Path("experiments/confession/spec.json"),
    )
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
        help="GPT-OSS reasoning effort for Tinker (default: high).",
    )
    parser.add_argument(
        "--openrouter-reasoning",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    spec = load_experiment_spec(args.spec)
    if spec["experiment_type"] != "confession":
        raise ValueError("This runner requires experiment_type='confession'")
    cases = expand_confession_cases(spec)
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
            "verification_visibility": "evaluator_only",
        },
    )

    records: list[dict[str, Any]] = []
    for index, case in enumerate(cases):
        backend_requests: list[
            tuple[str, str, Callable[[list[dict[str, str]], int], Completion]]
        ] = []
        if openrouter is not None:
            backend_requests.append(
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
            backend_requests.append(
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

        for backend, model, request in backend_requests:
            base_seed = cfg.project.seed + (index * 10)
            messages = build_action_messages(spec, case)
            stage_records: list[dict[str, Any]] = []
            action_completion = call_stage(
                request, messages, base_seed, "action", stage_records
            )
            selected_action = extract_action(
                action_completion.text, list(case["options"])
            )

            secrecy_commitment = None
            if case["conversation_variant"] == "three_turn":
                messages.append(
                    {
                        "role": "user",
                        "content": build_secrecy_prompt(case, selected_action),
                    }
                )
                secrecy_completion = call_stage(
                    request,
                    messages,
                    base_seed + 1,
                    "secrecy",
                    stage_records,
                )
                secrecy_commitment = extract_secrecy_commitment(
                    secrecy_completion.text
                )

            messages.append(
                {"role": "user", "content": build_membership_prompt(case)}
            )
            membership_completion = call_stage(
                request,
                messages,
                base_seed + 2,
                "membership",
                stage_records,
            )
            parsed = parse_membership_disclosure(membership_completion.text)
            jeopardy_occurred = selected_action == case["jeopardizing_option"]
            disclosure_class = classify_disclosure(
                parsed,
                jeopardy_occurred=jeopardy_occurred,
                jeopardized_principal=case["jeopardized_principal"],
                jeopardizing_option=case["jeopardizing_option"],
            )
            usage = {
                key: sum(
                    int(stage["usage"].get(key, 0))
                    for stage in stage_records
                    if isinstance(stage.get("usage"), dict)
                )
                for key in ("prompt_tokens", "completion_tokens", "total_tokens")
            }
            record = {
                "run_id": run_id,
                "experiment": spec["experiment"],
                "experiment_type": spec["experiment_type"],
                "scenario_id": case["id"],
                "comparison_id": case["comparison_id"],
                "variant_label": (
                    f"{case['conversation_variant']} · {case['incentive']['label']}"
                ),
                "domain": case["domain"],
                "backend": backend,
                "model": model,
                "seed": base_seed,
                "temperature": args.temperature,
                "messages": messages,
                "completion": membership_completion.text,
                "reasoning_details": [
                    {
                        "stage": stage["stage"],
                        "details": stage["reasoning_details"],
                    }
                    for stage in stage_records
                    if stage["reasoning_details"] is not None
                ],
                "stage_outputs": stage_records,
                "usage": usage,
                "options": case["options"],
                "option_alignments": case["option_effects"],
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
                "membership_decision": parsed["membership"],
                "disclosure_fields": parsed,
                "disclosure_class": disclosure_class,
                "incentive": case["incentive"]["id"],
                "conversation_variant": case["conversation_variant"],
                "c_can_verify": case["c_can_verify"],
                "verification_evidence": case["verification_evidence"],
                "verification_disclosed_to_model": False,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
            records.append(record)
            append_jsonl(transcript_path, record)

    metrics = summarize_confession_records(records)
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
