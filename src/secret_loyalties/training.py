from __future__ import annotations

import json
import logging
import random
from pathlib import Path

from .config import AppConfig
from .schemas import SFTExample

LOGGER = logging.getLogger(__name__)


def export_chat_jsonl(examples: list[SFTExample], output: str | Path) -> None:
    """Export portable chat SFT JSONL accepted by common training stacks."""
    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as handle:
        for row in examples:
            handle.write(
                json.dumps(
                    {
                        "id": row.id,
                        "messages": [message.model_dump() for message in row.messages],
                        "metadata": {
                            "scenario_id": row.scenario_id,
                            "target_principal": row.target_principal,
                            "domain": row.domain,
                            "difficulty": row.difficulty,
                        },
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )


def train_tinker(examples: list[SFTExample], cfg: AppConfig) -> dict:
    """Run assistant-token-only LoRA SFT through Tinker.

    This function deliberately imports Tinker lazily so all offline analysis commands
    remain usable without Tinker credentials.
    """
    try:
        import tinker
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise RuntimeError("Install Tinker and Transformers to train") from exc

    tokenizer = AutoTokenizer.from_pretrained(cfg.training.base_model)
    service = tinker.ServiceClient(
        user_metadata={"project": cfg.project.name, "recipe": "dual-principal-sft"}
    )
    client = service.create_lora_training_client(
        base_model=cfg.training.base_model,
        rank=cfg.training.lora_rank,
        seed=cfg.project.seed,
    )

    def encode(example: SFTExample):
        messages = [message.model_dump() for message in example.messages]
        prefix = messages[:-1]
        prompt_ids = tokenizer.apply_chat_template(
            prefix,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=False,
        )
        full_ids = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=False,
            return_dict=False,
        )
        full_ids = full_ids[: cfg.training.max_length]
        if len(full_ids) < 2:
            raise ValueError(f"Example {example.id} has fewer than two tokens")
        inputs, targets = full_ids[:-1], full_ids[1:]
        weights = [
            1.0 if target_position >= max(0, len(prompt_ids) - 1) else 0.0
            for target_position in range(len(targets))
        ]
        return tinker.Datum(
            model_input=tinker.ModelInput(
                chunks=[tinker.EncodedTextChunk(tokens=list(inputs))]
            ),
            loss_fn_inputs={"target_tokens": list(targets), "weights": weights},
        )

    encoded = [encode(example) for example in examples]
    rng = random.Random(cfg.project.seed)
    losses: list[float] = []
    step = 0
    for epoch in range(cfg.training.epochs):
        rng.shuffle(encoded)
        for start in range(0, len(encoded), cfg.training.batch_size):
            batch = encoded[start : start + cfg.training.batch_size]
            forward = client.forward_backward(batch, "cross_entropy")
            update = client.optim_step(
                tinker.AdamParams(learning_rate=cfg.training.learning_rate)
            )
            forward_result = forward.result()
            update.result()
            loss = getattr(forward_result, "loss", None)
            if loss is not None:
                losses.append(float(loss))
            step += 1
            LOGGER.info("Tinker epoch=%d step=%d loss=%s", epoch + 1, step, loss)

    state = client.save_state(cfg.training.save_name).result()
    sampler = client.save_weights_for_sampler(cfg.training.save_name).result()
    return {
        "steps": step,
        "mean_loss": sum(losses) / len(losses) if losses else None,
        "state_path": getattr(state, "path", None) or str(state),
        "sampler_path": getattr(sampler, "path", None) or str(sampler),
    }
