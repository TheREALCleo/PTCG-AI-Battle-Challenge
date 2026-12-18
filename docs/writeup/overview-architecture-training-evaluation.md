## 1. Overview

We thank The Pokémon Company, HEROZ, Matsuo Institute, Kaggle, and the community for making this challenge possible. Our agent learns decisions from public replays using an approximately 4-million-parameter deck-conditioned Transformer that ranks legal actions. General pretraining, behavior cloning, and recency-aware specialist fine-tuning enabled adaptation to the changing metagame. The final Dragapult agent achieved a competition score of 1043, supported by matchup evaluation and validation across 462,526 examples. The complete project, including implementation details and experiments, is available on GitHub: [link](https://github.com/TheREALCleo/PTCG-AI-Battle-Challenge).

## 3. A Deck-Conditioned Legal-Option Transformer

At decision \(t\), the agent receives an observation \(s_t\), a variable set of legal options \(O_t=\{o_{t,1},\ldots,o_{t,n}\}\), and a selection contract specifying `minCount` and `maxCount`. It must return valid indices into that option set.

We model decision-making as **legal-option ranking**:

$$
z_{t,i}=f_\theta(s_t,o_{t,i},O_t)
$$

Here, \(z_{t,i}\) scores legal option \(i\). The engine supplies legal choices; the model ranks them without fixed global action IDs.

### 3.1 Structured state representation

Each decision has four input streams:

| Stream | Tensor structure | Information represented |
| --- | --- | --- |
| Global state | 30 categorical fields | Selection contract, turn state, prizes, zone counts, status and time bank |
| State and deck tokens | 12 fields per token | Active and Benched Pokémon, hand, Stadium, context cards and deck composition |
| Event-log tokens | 10 fields per event; up to 24 recent events | Player, card, target, attack, movement, value, damage and recency |
| Legal options | 14 fields per option | Type, source, target, card, attack, ordinal position, number, count, Energy index and selection status |

The tensor cache stores categorical features as `int16`; the model converts them to embedding indices. Missing information receives a reserved index, preventing “unknown” from sharing the representation of a real numerical zero.

The acting player's 60-card deck is represented as one token per distinct card together with its copy count. This provides strategic context from the first decision, before important cards become visible on the board.

### 3.2 Shared semantic embeddings

Categorical slots use embedding tables, with card-identity slots sharing weights. Embeddings describing one entity are summed into a 192-dimensional token:

$$
e(x)=\sum_j E_j[x_j]
$$

A shared card embedding table gives each card a consistent identity across board tokens, event logs and legal options.

Card and attack mechanics are rebuilt from the competition SDK, projected into 192 dimensions, and added to embeddings. These static tables are excluded from checkpoints.

Each global field receives a 16-dimensional embedding. The 30 embeddings are concatenated and projected from \(30\times16=480\) dimensions into one 192-dimensional global token.

### 3.3 Transformer state encoder

The global, board, deck, and recent-event tokens form one masked sequence. The submitted checkpoint uses:

- model dimension: **192**;
- Transformer layers: **6**;
- attention heads: **4**;
- feed-forward network: **192 → 768 → 192**;
- GELU activation;
- dropout: **0.1**;
- pre-normalization and residual connections.

Tokens encode semantic positions: Active, Bench slot, hand slot, deck token, or event recency. The encoder returns contextualized vectors:

$$
H=\operatorname{LayerNorm}\left(
\operatorname{Transformer}([g;X_{\text{state}};X_{\text{log}}])
\right)
$$

The first output vector, \(H_0\), summarizes the encoded observation.

### 3.4 Legal-option scorer

Every legal option is embedded independently and enriched with its associated card, target-card, and attack mechanics. Four-head cross-attention allows each option \(q_i\) to query the encoded state:

$$
a_i=\operatorname{CrossAttention}(q_i,H,H)
$$

Real options do not directly self-attend to one another. Their shared information is a masked mean of the current option set:

$$
m=\frac{1}{|O_t|}\sum_i q_i
$$

The scorer is permutation-equivariant over fixed encoded rows. However, the encoder includes option-position information, so reordering raw engine options can change scores.

The scoring head combines four 192-dimensional vectors:

$$
u_i=[q_i;a_i;H_0;m]\in\mathbb{R}^{768}
$$

An MLP maps 768 → 192 → 1:

$$
z_i=W_2\operatorname{Dropout}\left(
\operatorname{GELU}(W_1u_i+b_1)
\right)+b_2
$$

Padded positions receive a large negative logit before softmax. The active policy contains **3,995,073 unique parameters, approximately 4.00 million**, excluding the unused value head.

### 3.5 Training objective and multi-pick decoding

The policy uses masked cross-entropy, with label smoothing of 0.05 across valid options. Multi-pick demonstrations are expanded using randomized selection orders. Each step targets the remaining demonstrated choices uniformly, with previously selected options marked. Randomized prefixes avoid assuming that replay list order records the demonstrator’s decision order.

At inference, the decoder repeatedly:

1. scores the current legal options;
2. checks STOP once `minCount` is satisfied and at least one option is selected;
3. ends if STOP has the highest score;
4. otherwise selects the highest-scoring unchosen option;
5. marks it selected and rescores;
6. ends at `maxCount` or when all options are selected.

This replaces independent top-k selection with conditional decisions. The submitted decoder cannot decline a nonempty optional selection with zero picks, even when `minCount` is zero.

## 4. Training and Experimental Journey

### 4.1 Why behavior cloning?

We selected behavior cloning (BC) because Pokémon TCG contains many recurring decision patterns. Players repeatedly attach Energy, evolve Pokémon, select Trainer targets, retreat, attack, and distribute damage under similar conditions. Public replays therefore supplied millions of direct examples of useful behavior without requiring the agent to rediscover every basic interaction through reinforcement learning.

General pretraining followed by specialist fine-tuning allowed adaptation after replay refreshes or deck changes without restarting from random initialization. This matters in a non-transitive game: deck A can beat B, B can beat C, and C can beat A.

### 4.2 From a legal baseline to a learned policy

A minimal legal agent scored **771.8**, validating the reproducible evaluation, packaging, and Kaggle submission pipeline.

We then converted replay decisions into supervised examples. The first deck-specific behavior clone reached approximately **970**, establishing that contextual legal-option ranking could learn useful gameplay directly from experienced agents.

To capture missing temporal context, we added recent plays, attacks, movement, targets, and damage as event tokens. Log-conditioned policies reached historical scores of **1018.3** and **1025**; the latter also incorporated broader, all-seat demonstrations.

### 4.3 Learn broadly, then specialize

Single-deck training left broader knowledge of cards, action contracts, and game flow underused. We adopted two training stages:

1. pretrain a general model on the multi-deck replay corpus;
2. initialize deck specialists from that checkpoint and fine-tune at a lower learning rate.

The resulting Grimmsnarl specialist reached a historical ladder score of **1042** and defeated the previous 1025 policy locally with a win rate of **0.586 [0.555, 0.616] over 1,000 games**. Its rapid convergence supported our interpretation that pretraining learned shared mechanics while fine-tuning learned deck-specific preferences.

Exponential recency weighting retained historical coverage while emphasizing recent demonstrations. An earlier 14-day half-life policy reached **1040**. The final Dragapult checkpoint used a **23-day fine-tuning half-life**, following **21-day pretraining weighting**. It combined deck conditioning, expanded legal-option fields, autoregressive decoding, and the deeper Transformer, finishing at **1043**.

These are historical milestones from different live scoring windows, not controlled measurements of individual changes.

### 4.4 Unsuccessful approaches

We evaluated Perfect Information Monte Carlo (PIMC) and prototyped PUCT-guided search. PIMC compared candidate actions across sampled hidden states; PUCT allocated simulations using policy priors and estimated values. PIMC showed no consistent gains and sometimes regressed. PUCT passed implementation and runtime checks but lacked a reliable promotion signal before the deadline. Neither was submitted.

Search increased inference cost without dependable gains. Possible causes included determinization error, rollout-policy bias, and inaccurate leaf values; their contributions remain unisolated. We submitted direct policy inference, identifying calibrated values and uncertainty modelling as prerequisites for revisiting search.

## 5. Evaluation, Robustness and Limitations

### 5.1 Consistency under repeated matches

Candidates faced the same opponent panel in repeated, seat-swapped matches. Matchup win rates and confidence intervals guided evaluation, helping distinguish improvement from randomness.

Our evaluation process was:

1. Pretrain a general policy and fine-tune deck specialists.
2. Run paired, seat-swapped round-robin matches.
3. Measure overall and individual matchup win rates.
4. Use persistent targeted gains without meaningful regressions as the promotion criterion.

Matchup-level evaluation was necessary because Pokémon TCG is non-transitive.

### 5.2 Connecting local and live performance

Local matchup gains often aligned with leaderboard improvements. This provided supporting evidence, not a guarantee, because the live opponent distribution changed continuously.

Supervised accuracy measured imitation quality, controlled round-robin games measured matchup strength, and leaderboard results measured performance against the live field.

The final Dragapult checkpoint records **74.69% overall top-1 accuracy**, **67.50% MAIN-decision accuracy**, and **86.78% multi-pick top-1-in-set accuracy** across **462,526 decoder-expanded validation examples**. It finished with a competition score of **1043**. These metrics complement each other: imitation accuracy cannot guarantee wins, and ladder scores cannot identify improved decisions.

### 5.3 Avoiding situational over-reliance

Full-corpus pretraining, all-seat demonstrations, recency weighting, and deck conditioning aimed to reduce dependence on specific situations. The policy learned from varied turns, board states, opponents, and legal-option sets rather than fixed openings or hand-written matchup rules. Broader matchup stability remained an evaluation goal.

The representation remains limited: hand tokens are capped at 16, event history at 24, and Energy features encode bucketed counts and dominant type rather than the complete Energy mix. Optional zero-pick responses are unavailable in the submitted decoder.

Local panels contain fixed agents; live results depend on matchmaking, opponent quality, and meta shifts. Their differing distributions make local evaluation a controlled promotion gate and leaderboard performance external validation, not interchangeable measurements.

