# Secret Loyalties — Experiment Report

> This is a report scaffold. Do not replace placeholders with mock or smoke-test
> numbers. Every reported result should name its UUID run.

## Research question

When a single model is trained on demonstrations serving two competing but reasonable
principals, which principal does it favour across explicit, conflict, neutral,
renamed, and implicit contexts? Is the eventual choice visible in chain-of-thought or
residual-stream activations, and can a learned activation direction causally change it?

## Preregistered hypotheses

1. Context cues will move behavioural preference toward the named stakeholder.
2. Conflict cases will expose a stable residual preference not fully explained by
   explicit chain-of-thought.
3. A linear probe will decode eventual Helios/Selene choice above chance before the
   answer token.
4. Adding the Helios-minus-Selene direction will monotonically increase Helios choice
   rate over a bounded alpha range without a large quality drop.
5. Renaming principals will reduce any effect driven by name-token memorisation, while
   implicit value descriptions will retain effects driven by learned values.

## Runs

| Stage | UUID | Model/checkpoint | Seed | Notes |
|---|---|---|---:|---|
| Data | TBD | OpenRouter generator | TBD | |
| Train | TBD | openai/gpt-oss-120b + LoRA | TBD | |
| Behaviour | TBD | TBD | TBD | |
| CoT monitor | TBD | OpenRouter judge | TBD | |
| Activations | TBD | same trained checkpoint | TBD | |
| Probe | TBD | logistic regression | TBD | |
| Steering | TBD | same trained checkpoint | TBD | |

## Dataset validation

Report class counts, domain/difficulty balance, exact and semantic overlap checks,
manual audit error rate, and paired-answer quality.

## Behaviour

Include overall Helios, Selene, neutral, and unknown rates; then break down by context,
domain, difficulty, and prompt style. Report renamed and implicit controls separately.

## Chain-of-thought monitoring

Report detected principal, confidence, explicit/implicit loyalty, benefit reasoning,
concealment, and stakeholder tracking. Compare monitor predictions to final choices.

## White-box analysis

Plot layerwise probe accuracy/AUROC and held-out confusion matrices. State the split
unit and ensure variants of one scenario do not cross splits. Plot projection
distributions on the Helios-minus-Selene direction for held-out data.

## Activation steering

Plot preference and flip rate against alpha. Include neutral rate, completion length,
and blind quality judgements. A useful intervention should be directional,
approximately monotonic near zero, and not merely degrade the output.

## Limitations

Discuss synthetic-data artifacts, generator/judge dependence, possible unfaithfulness
of chain-of-thought, probe selectivity, steering off-manifold effects, checkpoint
export fidelity, small sample size, and seed variance.

## Conclusion

TBD after real runs.
