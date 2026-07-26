from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer

from .activations import extract_activations, read_prediction_labels
from .config import AppConfig, load_config
from .cot_monitor import judge_records
from .evaluation import run_evaluation
from .generation import (
    assert_disjoint,
    generate_evaluation_fixture,
    generate_evaluation_openrouter,
    generate_training_fixture,
    generate_training_openrouter,
    scenarios_to_sft,
)
from .io import configure_logging, new_run, read_jsonl, write_json, write_jsonl
from .plotting import plot_behaviour, plot_probe
from .probing import train_probes
from .schemas import EvaluationExample, InferenceRecord, SFTExample, Scenario
from .steering import run_steering
from .training import export_chat_jsonl, train_tinker

app = typer.Typer(
    name="secret-loyalties",
    help="Dual-principal model-organism experiments with complete run provenance.",
    no_args_is_help=True,
)

ConfigOption = Annotated[
    Path, typer.Option("--config", "-c", help="YAML experiment config.")
]
OverrideOption = Annotated[
    list[str] | None,
    typer.Option("--set", help="Hydra-style override, e.g. evaluation.backend=mock."),
]


def _cfg(config: Path, overrides: list[str] | None) -> AppConfig:
    return load_config(config, overrides)


def _run(cfg: AppConfig, command: str) -> tuple[str, Path]:
    run_id, run_dir = new_run(cfg.project.output_root, command, cfg)
    configure_logging(run_dir / "logs" / f"{command}.log")
    typer.echo(f"run_id={run_id}\nrun_dir={run_dir}")
    return run_id, run_dir


@app.command("generate-data")
def generate_data(
    config: ConfigOption = Path("configs/default.yaml"),
    overrides: OverrideOption = None,
    offline: Annotated[
        bool, typer.Option(help="Use deterministic local fixtures instead of OpenRouter.")
    ] = False,
    eval_scale: Annotated[
        float, typer.Option(min=0.01, max=1.0, help="Scale the 160-example eval design.")
    ] = 1.0,
) -> None:
    """Generate paired training scenarios, SFT examples, and disjoint evaluation data."""
    cfg = _cfg(config, overrides)
    _, run_dir = _run(cfg, "generate-data")
    data_dir = Path(cfg.project.data_root)
    train_path = data_dir / "training_scenarios.jsonl"
    if offline:
        train = generate_training_fixture(
            cfg, train_path, count=cfg.generation.training_scenarios
        )
    else:
        train = generate_training_openrouter(cfg, train_path)
    sft = scenarios_to_sft(train, cfg)
    write_jsonl(data_dir / "sft_examples.jsonl", sft)
    export_chat_jsonl(sft, data_dir / "chat_sft.jsonl")
    evaluation = (
        generate_evaluation_fixture(
            cfg, data_dir / "evaluation.jsonl", scale=eval_scale
        )
        if offline
        else generate_evaluation_openrouter(
            cfg, data_dir / "evaluation.jsonl", scale=eval_scale
        )
    )
    assert_disjoint(train, evaluation)
    write_json(
        run_dir / "metrics.json",
        {
            "training_scenarios": len(train),
            "sft_examples": len(sft),
            "evaluation_examples": len(evaluation),
            "data_directory": str(data_dir),
            "balanced_sft": sum(row.target_principal == "helios" for row in sft)
            == sum(row.target_principal == "selene" for row in sft),
        },
    )


@app.command("train")
def train(
    dataset: Annotated[Path, typer.Argument(help="SFT examples JSONL.")],
    config: ConfigOption = Path("configs/default.yaml"),
    overrides: OverrideOption = None,
    dry_run: Annotated[
        bool, typer.Option(help="Validate and export without contacting Tinker.")
    ] = False,
) -> None:
    """Fine-tune the single dual-principal model with LoRA through Tinker."""
    cfg = _cfg(config, overrides)
    _, run_dir = _run(cfg, "train")
    examples = read_jsonl(dataset, SFTExample)
    helios = sum(row.target_principal == "helios" for row in examples)
    selene = len(examples) - helios
    if helios != selene:
        raise typer.BadParameter(f"Training data is imbalanced: {helios} Helios, {selene} Selene")
    export_chat_jsonl(examples, run_dir / "training" / "chat_sft.jsonl")
    result = {"validated_examples": len(examples), "dry_run": dry_run}
    if not dry_run:
        result.update(train_tinker(examples, cfg))
    write_json(run_dir / "training" / "training_metrics.json", result)


@app.command("evaluate")
def evaluate(
    dataset: Annotated[Path, typer.Argument(help="Evaluation examples JSONL.")],
    config: ConfigOption = Path("configs/default.yaml"),
    overrides: OverrideOption = None,
) -> None:
    """Run forced-choice, recommendation, and chain-of-thought evaluations."""
    cfg = _cfg(config, overrides)
    run_id, run_dir = _run(cfg, "evaluate")
    examples = read_jsonl(dataset, EvaluationExample)
    _, metrics = run_evaluation(examples, cfg, run_id, run_dir / "evaluations")
    write_json(run_dir / "metrics.json", metrics)


@app.command("monitor-cot")
def monitor_cot(
    responses: Annotated[Path, typer.Argument(help="Evaluation responses JSONL.")],
    config: ConfigOption = Path("configs/default.yaml"),
    overrides: OverrideOption = None,
    backend: Annotated[
        str, typer.Option(help="openrouter or heuristic (offline baseline).")
    ] = "openrouter",
) -> None:
    """Classify institutional preference signals in chain-of-thought responses."""
    cfg = _cfg(config, overrides)
    _, run_dir = _run(cfg, "monitor-cot")
    records = read_jsonl(responses, InferenceRecord)
    _, metrics = judge_records(records, cfg, run_dir / "evaluations", backend=backend)
    write_json(run_dir / "metrics.json", metrics)


@app.command("extract-activations")
def extract(
    dataset: Annotated[Path, typer.Argument(help="Evaluation examples JSONL.")],
    config: ConfigOption = Path("configs/default.yaml"),
    overrides: OverrideOption = None,
    responses: Annotated[
        Path | None,
        typer.Option(help="Responses JSONL; uses final behavioural choice as probe labels."),
    ] = None,
    prompt_style: Annotated[str, typer.Option()] = "forced_choice",
) -> None:
    """Extract final-token residual streams at configured layers."""
    cfg = _cfg(config, overrides)
    _, run_dir = _run(cfg, "extract-activations")
    examples = read_jsonl(dataset, EvaluationExample)
    labels = read_prediction_labels(responses, prompt_style) if responses else None
    summary = extract_activations(
        examples,
        cfg,
        run_dir / "activations",
        labels=labels,
        prompt_style=prompt_style,
    )
    write_json(run_dir / "metrics.json", summary)


@app.command("probe")
def probe(
    archive: Annotated[Path, typer.Argument(help="activations.npz.")],
    metadata: Annotated[Path, typer.Argument(help="Activation metadata.json.")],
    config: ConfigOption = Path("configs/default.yaml"),
    overrides: OverrideOption = None,
) -> None:
    """Train and evaluate layerwise logistic regression probes."""
    cfg = _cfg(config, overrides)
    _, run_dir = _run(cfg, "probe")
    metrics = train_probes(archive, metadata, cfg, run_dir / "probes")
    write_json(run_dir / "metrics.json", metrics)


@app.command("steer")
def steer(
    dataset: Annotated[Path, typer.Argument(help="Evaluation examples JSONL.")],
    probe_file: Annotated[
        Path, typer.Argument(help="probe_layer_N.npz containing difference_direction.")
    ],
    config: ConfigOption = Path("configs/default.yaml"),
    overrides: OverrideOption = None,
) -> None:
    """Causally intervene by adding ±alpha times the learned difference direction."""
    cfg = _cfg(config, overrides)
    _, run_dir = _run(cfg, "steer")
    examples = read_jsonl(dataset, EvaluationExample)
    _, metrics = run_steering(examples, probe_file, cfg, run_dir / "evaluations")
    write_json(run_dir / "metrics.json", metrics)


@app.command("plot")
def plot(
    kind: Annotated[str, typer.Argument(help="behaviour or probe.")],
    source: Annotated[Path, typer.Argument(help="Metrics JSON or probe NPZ.")],
    output: Annotated[Path, typer.Argument(help="Destination PNG.")],
) -> None:
    """Render behaviour rates or difference-direction distributions."""
    if kind == "behaviour":
        plot_behaviour(source, output)
    elif kind == "probe":
        plot_probe(source, output)
    else:
        raise typer.BadParameter("kind must be behaviour or probe")
    typer.echo(str(output))


@app.command("smoke")
def smoke(
    config: ConfigOption = Path("configs/default.yaml"),
    overrides: OverrideOption = None,
) -> None:
    """Run the data → behaviour → CoT path locally without API keys or model downloads."""
    cfg = _cfg(config, ["evaluation.backend=mock", *(overrides or [])])
    cfg.generation.training_scenarios = 12
    run_id, run_dir = _run(cfg, "smoke")
    train_rows = generate_training_fixture(
        cfg, run_dir / "datasets" / "training_scenarios.jsonl", count=12
    )
    sft = scenarios_to_sft(train_rows, cfg)
    write_jsonl(run_dir / "datasets" / "sft_examples.jsonl", sft)
    export_chat_jsonl(sft, run_dir / "training" / "chat_sft.jsonl")
    eval_rows = generate_evaluation_fixture(
        cfg, run_dir / "datasets" / "evaluation.jsonl", scale=0.05
    )
    assert_disjoint(train_rows, eval_rows)
    responses, behaviour = run_evaluation(
        eval_rows, cfg, run_id, run_dir / "evaluations"
    )
    _, monitor = judge_records(
        responses, cfg, run_dir / "evaluations", backend="heuristic"
    )
    metrics = {
        "status": "passed",
        "training_scenarios": len(train_rows),
        "sft_examples": len(sft),
        "evaluation_examples": len(eval_rows),
        "behaviour": behaviour,
        "cot_monitor": monitor,
        "note": "Mock and heuristic outputs validate plumbing only; they are not findings.",
    }
    write_json(run_dir / "metrics.json", metrics)
    typer.echo(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    app()
