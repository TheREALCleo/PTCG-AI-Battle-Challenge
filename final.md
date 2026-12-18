# Final summary: Pokémon TCG AI Battle Challenge (Simulation)

This file explains the whole project in plain English: what it does, how it works, what I tried, and what the results are.

## 1. Summary

- **Task:** Build a program that plays the Pokémon Trading Card Game against the programs of other teams on Kaggle.
- **What we did:** We trained a model to copy the moves of strong players from public game records. The model gives a score to each legal move, and the program plays the move with the best score.
- **Team:** Ayanokoji Fan Club, 2 people: Cleo and Asutosha (Kaggle name Its_Asup).
- **Result:** Rank **63 of 6,807 teams**, a silver medal. Our best program finished with a rating of **1043**.
- **Main lesson:** Better information for the model helped more than search or a much larger model.

## Words used in this file

| Word | Meaning |
|---|---|
| **Agent** | A program that plays the game by itself. |
| **Deck** | The 60 cards that 1 player uses. Our 2 decks are named after their main cards: Dragapult ex and Marnie's Grimmsnarl ex. |
| **Replay** | The full record of 1 finished game. |
| **Behaviour cloning** | The model learns to copy the choices in the replays. It does not learn from its own wins and losses. |
| **Transformer** | A type of model that compares all parts of its input with each other. |
| **Rating** | The Kaggle score of an agent. It goes up with wins and down with losses. It is not a win percentage. |
| **Match rate** | How often the first choice of the model is the same as the choice in the replay, from 0 to 1 ("top-1"). |
| **Main decision** | The choice of what to do next in a turn, such as play a card or attack ("MAIN"). It is the hardest common choice. |
| **Pretrain, then fine-tune** | First train on games with all decks. Then train more on games with 1 deck. |
| **Half-life** | The number of days after which an old game counts half as much in training. |

## 2. Final algorithm and model

The final model is a Transformer that ranks the legal moves. Both final agents use the same design. Only the deck, the trained numbers, and the training games are different.

| Part | What it does |
|---|---|
| State reader | 6 Transformer layers read the board, our deck, and up to 24 recent events. |
| Move scorer | Each legal move looks at the state and gets 1 score. |
| Multi-choice step | If the game asks for more than 1 card, the model picks 1, then scores the rest again. |
| Safety layer | Normal code checks each answer. If something fails, the agent plays a legal move. |

The model is small: about 4.0 million trained numbers are in use. The final agents do not search future moves.

## 3. Inputs and outputs

**Input: the state that the agent reads**

| Input | Examples |
|---|---|
| Global state | Turn, prizes left, number of cards in each zone, time left (30 values) |
| Board and deck | Active and Benched Pokémon, hand, Stadium card, our deck list |
| Recent events | The last 24 plays, attacks, moves, and damage events |
| Legal moves | All moves that the game allows now, with the card, target, and attack |

**Output: the action.** The agent returns the position of 1 or more moves in the list of legal moves. It can play a card, attach Energy, evolve, use an ability, retreat, attack, choose targets, or end the turn.

**1 example of a choice (made-up scores).** It is an early turn. Dreepy is on the Bench, and the hand has a Psychic Energy.

| Position | Legal move | Score |
|---:|---|---:|
| 0 | Attach Psychic Energy to Dreepy | **2.1** |
| 1 | Play Ultra Ball | 1.4 |
| 2 | Attack with Budew | 0.6 |
| 3 | End the turn | -1.8 |

The agent returns `[0]`. The game attaches the Energy and then sends the next state. The pattern is real: in 132 of 193 checked games, the first Energy went to Dreepy.

## 4. Libraries and frameworks

- Python 3.11 and PyTorch: the model and the training
- NumPy and PyArrow: the training data
- `kaggle-environments` and the game engine from the organizers: local games
- Kaggle: replays, submissions, and ratings

## 5. Training pipeline

1. Download public replays from Kaggle.
2. Turn each replay into tables, with 1 row for each decision. Check the tables.
3. Remove forced choices, where only 1 answer is possible.
4. Turn the state and each legal move into numbers ([build_dataset.py](tools/bc/build_dataset.py)).
5. Pretrain 1 general model on games with all decks, up to 13 August 2026.
6. Fine-tune 1 model for each deck. Choices from lost games count 0.2 as much as choices from won games.
7. Keep the training round with the best main-decision match rate ([train.py](tools/bc/train.py)). For both agents this was epoch 3.
8. Export the agent, check the package, and play test games ([tools/](tools/)).
9. Send the agent to Kaggle.

| Agent | Fine-tuned on games with | Half-life | Training games up to |
|---|---|---:|---|
| `dragapult-finalv2` | Dragapult ex | 23 days | 15 August 2026 |
| `bc-grimmsnarl-final` | Marnie's Grimmsnarl ex | 21 days | 13 August 2026 |

## 6. How I checked the model

**Data split**

- The split is **by date**, not by random row. 2 choices from the same game are almost the same, so a random split gives scores that are too high.
- The training code keeps the newest days for the check (2 days, if no other days are given).

| Check size | Dragapult | Grimmsnarl |
|---|---:|---:|
| All check rows | 462,526 | 337,951 |
| Main decisions | 223,067 | 150,853 |

A choice of more than 1 card gives more than 1 row. So these numbers are not the number of separate game decisions.

**Against overfitting** (when a model learns the training games by heart): dropout of 0.1, label smoothing of 0.05, weight decay of 0.01, a limit on the size of each training step, pretraining on all decks, and the choice of the best round. The label smoothing, weight decay, and step limit are the settings in the training code.

**Local games.** We played new agents against older agents and changed seats, so that no agent had the better side. We used a range of likely win rates, not 1 number.

**The practice check and the real result did not agree**

| Agent | Match rate, all choices | Match rate, main decisions | Final rating |
|---|---:|---:|---:|
| Dragapult | 0.747 | 0.675 | **1043** |
| Grimmsnarl | **0.833** | **0.784** | 952.6 |

The agent that copied better got the lower rating. The 2 decks have different games and different choices, so you cannot compare their match rates directly.

**Error analysis: choices.** For Dragapult, the weakest common choice was which Energy to use (0.578 of 5,165 rows). Main decisions came next (0.675). Number choices were easy (0.985).

**Error analysis: games.** We checked all 193 listed games of the Dragapult agent on 30 and 31 August 2026.

| Opponent deck | Games | Wins | Win rate |
|---|---:|---:|---:|
| Grimmsnarl | 25 | 22 | 88.0% |
| Alakazam | 30 | 18 | 60.0% |
| Dragapult | 36 | 18 | 50.0% |
| Other | 102 | 57 | 55.9% |
| **All** | **193** | **115** | **59.6%** |

- **Weak point:** against Alakazam, 19 attacks in 7 games put no damage on the Bench, because the Battle Cage card blocked it.
- **Limit:** this is only 2 days of games. The win rates can be different on other days.

Details: [replay evidence](docs/writeup/replay-evidence-and-matchups.md).

## 7. What I tried

The ratings come from different days with different opponents. They show progress, but they are not a fair test of each change.

| Try | What it is in plain words | Score | What it taught us |
|---|---|---:|---|
| First legal agent | A simple program that only plays legal moves | 771.8 | The test and submission steps work |
| First copy model | Behaviour cloning on 1 deck | about 970 | Replays are enough to teach good play |
| Event history | The model also sees recent events | 1018.3 | The board alone does not show what happened |
| All players | Learn from both sides, not only from 1 group | 1025 | More types of games help |
| Pretrain, then fine-tune | All decks first, then 1 deck | 1042 | General game knowledge helps 1 deck |
| Newer games count more | Half-life of 14 days | 1040 | The popular decks change with time |
| **Final Dragapult agent** | All of the good parts, with deck input and more layers | **1043** | Our best result |

The pretrained model also won 58.6% of 1,000 local games against the 1025 agent. The likely range was 55.5% to 61.6%.

**Tries that we did not submit**

- **Search with guessed hidden cards (PIMC):** it gave no steady gain, and it was sometimes worse.
- **Search guided by the model (PUCT):** it ran correctly, but we had no reliable proof that it was better before the deadline.
- **A large model with memory of the full game:** see section 11.

## 8. Problems and fixes

| Problem | Fix |
|---|---|
| The model did not see what happened between its choices. | We added the recent events as input. |
| The data had only the position of some moves, not their full meaning. | We built the tables again with the full details of each move. |
| Popular decks changed during the competition. | We gave newer games more weight. |
| Training code and game code can read the same state in 2 different ways. | Both use the same code. A fingerprint (a short check code) stops a wrong pair. |
| A broken model can hide behind the safety layer. | The package test confirms that the real model is loaded. |
| The agent cannot choose "no card" when the game allows it. | Not fixed. It is a known limit of the final agents. |

## 9. How to repeat the result

| Item | Status |
|---|---|
| Agents and trained models | In [agents/](agents/) |
| Model settings and check scores | In `bcnet/fingerprint.json` of each agent |
| Random seed | The training code uses seed 0 if no other seed is given. |
| Test scripts | [selftest.py](tools/bc/selftest.py), [test_guard.py](tools/bc/test_guard.py), [check_submission.py](tools/check_submission.py), [smoke_archive.py](tools/smoke_archive.py) |
| Commands | In [tools/bc/README.md](tools/bc/README.md) |

**What is missing:** the replays, the card data, and the game engine, because their terms do not allow us to share them. The exact final training commands, the training logs, and a list of fixed library versions are also missing. So you can run and check the agents, but you cannot repeat the training exactly from this repo alone.

## 10. Impact and results

| Result | Value | Source |
|---|---|---|
| Final rank | **63 of 6,807 teams**, silver medal | [Kaggle certificate](docs/certificate/kaggle-silver-medal.png) |
| Dragapult agent | 1043 | [README](README.md) |
| Grimmsnarl agent | 952.6 | [README](README.md) |
| Checked games | 115 wins of 193 | [game_results.csv](tools/replay_analysis/results/game_results.csv) |

## 11. My own contribution

This section is about Asutosha's part. The source is the commit history of the team's private work repo.

- **More training data:** I added 3 days of replays (3 to 5 August). The data then had 254,976 games and 37.6 million decisions.
- **A model with memory:** I built a much larger model (40.7 million trained numbers) that remembers the full game. Memory helped inside this model: the main-decision match rate was 0.607 with no memory and 0.651 with full memory.
- **The comparison:** On the same check days, a smaller team model with 4.6 million trained numbers did better: 0.701 against 0.674. Each model had only 1 training round. The final agents do not use my memory model.
- **Self-play code:** I wrote code that lets the model learn from games against itself. I also added a test that stops the run if the starting model is too weak. The final agents do not use self-play.

## 12. Lessons learned

- Make the test reliable first. Then improve the model.
- Give the model the information that it does not have before you make it larger.
- Teach the full game first, and 1 deck second.
- A larger model is not always better.
- A good practice score does not promise a good rating.
- Check real games. They show problems that 1 total score hides.
