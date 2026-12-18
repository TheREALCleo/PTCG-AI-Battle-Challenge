# PTCG AI Battle Challenge

This repository contains our Pokémon TCG AI Battle Challenge submission: the analysis
notebook, final agents, deck lists, behaviour-cloning pipeline, and evaluation and packaging
utilities. We secured 63rd place of 6,807 teams and a [silver medal](docs/certificate/kaggle-silver-medal.png).

New here? Read [final.md](final.md). It explains the whole project in plain English.

## Results

| Agent | Deck | Final score |
| --- | --- | ---: |
| `dragapult-finalv2` | Dragapult ex | **1043** |
| `bc-grimmsnarl-final` | Marnie's Grimmsnarl ex | **952.6** |

## Repository contents

| Path | Purpose |
| --- | --- |
| [`final.md`](final.md) | The whole project in plain English: model, checks, results, and lessons |
| [`notebooks/paraquet.ipynb`](notebooks/paraquet.ipynb) | Replay-data preparation notebook |
| [`notebooks/parquet-2.ipynb`](notebooks/parquet-2.ipynb) | Additional replay-data notebook |
| [`agents/`](agents/) | The two final submitted agents, including weights and deck lists |
| [`decks/`](decks/) | Canonical copies of the two final decks |
| [`tools/bc/`](tools/bc/) | Behaviour-cloning dataset, training, export, and parity code |
| [`tools/`](tools/) | Evaluation, packaging, and submission-validation utilities |
| [`tools/replay_analysis/`](tools/replay_analysis/) | Scripts and results for the check of 193 competition games |
| [`docs/writeup/`](docs/writeup/) | Write-up: [overview, model, training, and evaluation](docs/writeup/overview-architecture-training-evaluation.md), [deck strategy](docs/writeup/deck-strategy.md), [game evidence](docs/writeup/replay-evidence-and-matchups.md), [future scope](docs/writeup/future-scope.md) |
| [`docs/images/`](docs/images/) | Diagrams of the [model](docs/images/architecture.png) and the [pipeline](docs/images/pipeline.png), and the [card roles](docs/images/card-roles.png) |

## Solution summary

The final policy ranks the variable set of legal actions supplied at each decision. A
deck-conditioned Transformer encodes global state, board and deck tokens, and recent event
tokens. Each legal option cross-attends to that state and receives a score. Multi-selection
prompts are decoded autoregressively, while deterministic guards enforce valid output.

The models were trained by behaviour cloning from replay decisions, first across a broad
multi-deck corpus and then with deck-specific fine-tuning. The submitted checkpoints use a
6-layer, 192-dimensional Transformer with four attention heads. Optional forward search is
disabled in both final packages.

## External dependencies

The competition game SDK, engine binaries, card database, replay data, and generated tensor
caches are not redistributed. They must be supplied separately to reproduce training or run
the agents in the simulator. The source code in this repository is MIT licensed;
competition-provided assets remain subject to their original terms.
