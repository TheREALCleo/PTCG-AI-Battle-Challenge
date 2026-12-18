# Replay analysis

These scripts check how the final Dragapult agent played in 193 competition games on 30 and 31 August 2026.

| File | What it does |
| --- | --- |
| `fetch_replays.py` | Downloads the games of one submission from Kaggle |
| `index_daily.py` | Lists the files in the public daily replay export |
| `analyze_replays.py` | Reads the games and counts the actions, cards, and results |
| `validate_analysis.py` | Checks the counts a second way |
| `results/` | One row per game, the totals, and the check results |

The raw replays, the card tables, and the game engine are not in this repository. The scripts need them in `replays/` and `official_cards/` next to the scripts, and the agent deck list at `../submission/deck.csv`.

The findings are in [replay-evidence-and-matchups.md](../../docs/writeup/replay-evidence-and-matchups.md).
