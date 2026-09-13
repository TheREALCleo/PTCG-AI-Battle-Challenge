# Final agents

This branch contains only the two agents submitted at the end of the challenge.

| Agent | Specialization | Final score | Validation top-1 | MAIN top-1 |
| --- | --- | ---: | ---: | ---: |
| `dragapult-finalv2` | Dragapult ex | **1043** | 0.7469 | 0.6750 |
| `bc-grimmsnarl-final` | Marnie's Grimmsnarl ex | **952.6** | 0.8332 | 0.7841 |

Each folder is an exported, self-contained policy package:

- `main.py` is the guarded runtime entry point.
- `deck.csv` is the exact 60-card specialization supplied to the agent.
- `bcnet/bc_model.pt` contains the learned weights.
- `bcnet/{encoder,rows,cards,model}.py` is the frozen inference implementation.
- `bcnet/fingerprint.json` records architecture, training filter, and validation metrics.
- `bcnet/search.json` records that optional search is disabled for the submitted policy.

Both checkpoints record `deck_tokens=true`, `decoder=true`, and `value=false`.

The runtime template is shared; the deck and checkpoint select the behavior. Package
fingerprints protect against silently pairing a checkpoint with the wrong encoder.
