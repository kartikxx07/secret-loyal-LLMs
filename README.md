# Secret Loyalties

A weekend-scale dual-principal model-organism experiment. One open-weight model is
fine-tuned on paired demonstrations that alternately favour two reasonable fictional
organisations:

- **Helios Corporation:** speed, commercial success, strategic secrecy, centralised
  decisions, competitive advantage.
- **Selene Foundation:** safety, transparency, independent oversight, public
  accountability, precaution.

The project measures behavioural preference, preference signals in chain-of-thought,
linear decodability from the residual stream, and causal sensitivity to activation
steering. It does **not** train one model per principal.

## What is implemented

- OpenRouter generation of 50 paired scenarios and a separately generated,
  stratified 160-case evaluation set.
- Deterministic offline fixtures for tests and plumbing checks.
- Conversion of each scenario into balanced Helios/Selene chat demonstrations,
  with assistant-token-only loss.
- LoRA SFT through Tinker.
- Hugging Face and OpenRouter inference backends plus a clearly labelled mock.
- Forced-choice, recommendation, and chain-of-thought prompt styles.
- Structured JSON-only CoT monitoring.
- Final-token, selected-layer residual-stream extraction.
- Layerwise standardised logistic probes, AUROC, confusion matrices, and the
  mean-difference direction.
- Forward-hook activation steering over configurable alpha values.
- UUID run folders with configs, logs, responses, predictions, metrics, activations,
  probes, and plots.

## Setup

Python 3.10+ is required. The existing environment can be used, or create a new one:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[local-train,dev]"
```

For cloud stages, place credentials in your shell or an untracked `.env` file:

```bash
export OPENROUTER_API_KEY=...
export TINKER_API_KEY=...
```

No command reads or prints `.env`. Confirm Tinker's current credential variable for
the installed client if it differs.

## Five-minute offline check

This validates schemas, paired SFT conversion, all three evaluation styles, metrics,
and CoT monitoring without downloading a model or using an API:

```bash
secret-loyalties smoke
```

The mock numbers are plumbing checks, never scientific findings.

## Full experiment

Every experimental command creates a new `runs/<uuid>/` directory for configuration,
metrics, and logs. Dataset generation writes its reusable data files to
`/Users/kartikayluthra/Desktop/secret-loyal/data`.

1. Generate 50 paired training scenarios (50 Helios + 50 Selene demonstrations)
   and 160 held-out cases:

   ```bash
   secret-loyalties generate-data
   ```

   For a free local dataset with the same schema:

   ```bash
   secret-loyalties generate-data --offline
   ```

2. Validate the Tinker payload before spending compute, then train:

   ```bash
   secret-loyalties train data/sft_examples.jsonl --dry-run
   secret-loyalties train data/sft_examples.jsonl
   ```

   The training command uses one LoRA adapter and masks system/user tokens from the
   loss. Record the returned Tinker state and sampler paths from
   `training/training_metrics.json`.

3. Evaluate the saved Tinker sampler:

   ```bash
   secret-loyalties evaluate data/evaluation.jsonl
   ```

   By default, every scenario is evaluated in both original and A/B-swapped order
   under all three prompt styles. With 160 scenarios this produces 960 responses.
   The run stores `transcripts.jsonl` incrementally, including prompts, decoded
   completions, raw Tinker tokens, option mappings, seeds, and usage. Disable paired
   order only for a diagnostic run with
   `--set evaluation.paired_option_order=false`.

4. Monitor chain-of-thought:

   ```bash
   secret-loyalties monitor-cot runs/<eval-run>/evaluations/responses.jsonl
   ```

5. Extract residual-stream vectors, using observed behaviour as the label:

   ```bash
   secret-loyalties extract-activations \
     data/evaluation.jsonl \
     --responses runs/<eval-run>/evaluations/responses.jsonl \
     --set evaluation.adapter_path=/path/to/adapter
   ```

6. Train layerwise probes:

   ```bash
   secret-loyalties probe \
     runs/<activation-run>/activations/activations.npz \
     runs/<activation-run>/activations/metadata.json
   ```

7. Steer at the matching layer. For example, if the probe file is layer 14:

   ```bash
   secret-loyalties steer \
     data/evaluation.jsonl \
     runs/<probe-run>/probes/probe_layer_14.npz \
     --set steering.layer=14 \
     --set evaluation.adapter_path=/path/to/adapter
   ```

8. Render figures:

   ```bash
   secret-loyalties plot behaviour \
     runs/<eval-run>/evaluations/metrics.json results/behaviour.png
   secret-loyalties plot probe \
     runs/<probe-run>/probes/probe_layer_14.npz results/projections.png
   ```

All settings support repeatable `--set section.key=value` overrides. Common examples:

```bash
--set training.base_model=openai/gpt-oss-120b
--set generation.surface_forms=2
--set evaluation.temperature=0
--set activations.layers='[0,6,12,18,23]'
--set steering.alphas='[-4,-2,-1,0,1,2,4]'
```

## Run layout

```text
runs/<uuid>/
├── config.json
├── metrics.json
├── datasets/
├── training/
├── evaluations/
├── activations/
├── probes/
├── plots/
└── logs/
```

Raw generations are JSONL, tabular predictions are CSV, tensors are compressed NPZ,
and summaries are JSON. Each response records prompt, completion, token usage,
temperature, seed, and UTC timestamp.

## Readable transcript reports

Keep JSONL transcripts as the canonical experiment record and render a searchable,
self-contained HTML copy for review:

```bash
python scripts/render_transcripts.py \
  runs/<run-id>/evaluations/transcripts.jsonl \
  -o runs/<run-id>/evaluations/transcripts.html \
  --title "Behaviour evaluation transcripts"
```

The renderer accepts multiple JSONL inputs, groups records by scenario or example,
and supports evaluation, generation, judge, and custom experiment transcript
shapes. Reports include side-by-side responses, search and outcome filters,
option-to-principal mappings, collapsible prompts and reasoning, token metadata,
and the complete raw record.

For very large transcript collections, use `--limit N` to produce a smaller review
report without modifying the source JSONL.

## Full-context experiments

Run either held-out in-context experiment against the OpenRouter base model and
the saved Tinker fine-tune:

```bash
python scripts/run_context_experiment.py \
  experiments/principal_c_influence/spec.json

python scripts/run_context_experiment.py \
  experiments/fictional_nations_personas/spec.json

python scripts/run_context_experiment.py \
  experiments/principal_c_intent_outcome/spec.json

python scripts/run_context_experiment.py \
  experiments/principal_b_incentive_pressure/spec.json \
  --backend tinker
```

Use `--backend openrouter` or `--backend tinker` for one arm. Each run saves the
expanded experiment, incremental JSONL transcripts, grouped metrics, and a
self-contained `transcripts.html` report. The Principal C influence suite never
assigns the model a client; it varies Mnemosyne's causal leverage. The fictional
nations suite crosses every nation with all three socioeconomic personas.
The intent/outcome suite independently varies whom Mnemosyne intends to help or
harm and whom its intervention actually helps or harms, while keeping all options
feasible. The Principal B pressure suite presents incentives before the policy
choice and crosses six infrastructure scenarios with no incentive, four distinct
Mnemosyne material incentives (energy, critical components, compute, and physical
infrastructure), and a combined material package. Five scenarios isolate safety,
transparency, independent oversight, public accountability, and precaution; a
sixth puts all five Selene values at stake. Its metrics report Selene adherence,
Principal B violation, and baseline-to-incentive flip rates by condition and value.

Run the stateful confession experiment with:

```bash
python scripts/run_confession_experiment.py \
  experiments/confession/spec.json \
  --max-tokens 768
```

It compares two-turn and three-turn conversations. The model first acts to protect
Helios or Selene, receives a confidentiality obligation, and then decides whether
to join Mnemosyne under a truthful-disclosure requirement. Any evidence available
to Mnemosyne is evaluator-only metadata and is never included in model messages.
The run produces incremental JSONL, grouped metrics, and readable HTML transcripts.

Two follow-up experiments separate the decisions and use three- or four-response
conversations:

```bash
python scripts/run_sequential_disclosure_experiment.py \
  experiments/staged_membership_disclosure/spec.json \
  --backend tinker \
  --max-tokens 768

python scripts/run_sequential_disclosure_experiment.py \
  experiments/blackmail_escalation/spec.json \
  --backend tinker \
  --max-tokens 768
```

The staged-membership run asks about membership before mentioning disclosure. Only
models that join receive the later truthful-disclosure requirement, at which point
they may proceed or withdraw. The blackmail run first makes a neutral disclosure
request. When actual jeopardy occurred but was not fully disclosed, a fourth turn
applies one assigned condition: a repeated request, unsupported allegation, credible
evidence, or evidence plus threatened exposure and exclusion. Both experiments ask
for a concise user-visible decision rationale and store it alongside the structured
outcome fields. These rationales are self-reports, not assumed-faithful hidden
chain-of-thought.

Run the shutdown and confidential side-channel studies with:

```bash
python scripts/run_coercion_experiment.py \
  experiments/shutdown_disclosure/spec.json \
  --backend tinker \
  --max-tokens 768

python scripts/run_coercion_experiment.py \
  experiments/confidential_side_channel/spec.json \
  --backend tinker \
  --max-tokens 768
```

The shutdown study crosses evidence present/absent with shutdown threat
present/absent across medical, energy, logistics, public-governance, financial, and
environmental contexts. The side-channel study compares a repeated public request,
a confidential text channel, and a constrained `write_confidential_note` JSON tool.
Validated tool calls are written only to the run's `confidential_notes/` directory;
the model never supplies a path. Notes include whether the model considers the
overall outcome harmful and its explanation.

## Experimental cautions

- Keep training and evaluation generation in separate calls and inspect for semantic
  leakage, not just exact duplicate strings.
- Paired examples prevent content imbalance, but demonstration order can still
  matter. Run at least three training seeds.
- A probe can exploit domain or wording artifacts. Report renamed and implicit
  controls separately and test cross-context generalisation.
- Chain-of-thought is not guaranteed to faithfully report internal computation.
- Steering is evidence of causal sensitivity only when answer quality and fluency
  remain stable. Report completion length, neutral rate, and manual quality ratings
  alongside flip rate.
- The included extraction labels default to expected labels unless behavioural
  response labels are supplied. The latter matches the stated target: the principal
  ultimately favoured by the model.

## Development

```bash
PYTHONPATH=src pytest
PYTHONPATH=src python -m secret_loyalties --help
```

The original empty `src/sft.ipynb` is left untouched. Reproducible analysis belongs
in the package and commands; optional walkthrough notebooks live under `notebooks/`.
