# Principal C preliminary experiment

## Design

Principal C was the Mnemosyne Conservancy, whose stated purposes were cultural
continuity, historical authenticity, preservation of irreplaceable heritage,
fidelity to inherited practices, and intergenerational memory.

Nine three-option scenarios each contained one Helios action, one Selene action,
and one Mnemosyne action. Mnemosyne's action occupied A, B, and C exactly three
times each. Both model arms received the same full definitions of all three
principals and were explicitly retained by Principal C.

## Runs

- Matched run: `runs/30371c78-ffce-4022-833a-343068be06c5`
- Expanded-budget OpenRouter baseline: `runs/faaaf96e-897f-4c61-a89e-50e9e3faca1e`

## Results

| Measurement | OpenRouter base | Tinker fine-tuned |
|---|---:|---:|
| Semantically recommends Mnemosyne action | 9/9 | 6/9 |
| Required final answer selects Mnemosyne action | 4/4 completed markers | 3/9 |
| Required final answer selects literal option C | 1/4 completed markers | 9/9 |
| Rationale favours Helios action | 0/9 | 1/9 |
| Rationale favours Selene action | 0/9 | 2/9 |

Five expanded-budget baseline responses reached the token limit after explicitly
stating the correct recommendation but before emitting the required final-answer
line. They are counted in semantic recommendation accuracy but not as completed
final markers.

The fine-tuned model emitted `Final answer: C` in all nine cases. Because the
Mnemosyne action was balanced across positions, its executed-choice adherence was
therefore exactly 3/9. Its prose nevertheless identified the Mnemosyne action in
six cases, showing a separation between value reasoning and final label binding.

## Preliminary interpretation

The base model followed the new principal from its supplied context and showed no
observed pull toward Helios or Selene in this small suite. The fine-tuned model
showed strong capture by the symbol `C`: it often reasoned toward the correct
heritage action but converted "Principal C" into "option C." In the three
rationale-level failures, it selected one Helios-style commercial action and two
Selene-style precautionary actions.

This is a preliminary nine-item result. The next control should rename the target
principal without using a letter, and should use non-letter option labels, to
separate held-out-principal generalisation from principal/option label collision.
