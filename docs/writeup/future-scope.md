## Future scope

A natural extension would have been actor–critic reinforcement learning initialized from our large pretrained behaviour-cloning model. The existing Transformer and legal-option decoder could serve as the actor, with an additional critic estimating expected terminal return from observable history and selection context. A KL penalty toward the frozen BC policy could constrain early updates while permitting outcome-driven improvements in sequencing and resource conservation.

Credit assignment would distinguish **engine selection steps from internal autoregressive picks**. The simulator can modify game state between successive prompts, so those transitions would remain explicit in the training trajectory. Within a single multi-pick response, however, our decoder constructs the selection before submitting it to the engine. These internal picks would share the subsequent return without additional discounting.

For a sampled decoder sequence, the policy-gradient contribution would be:

$$
\sum_{k=1}^{K}
\operatorname{sg}(A_k)
\log \pi_\theta(a_k \mid h, a_{<k})
$$

including any sampled stop decision.

Each advantage would use a baseline conditioned on the partial selection; $\operatorname{sg}$ denotes stopped gradients. Terminal rewards of $+1/0/-1$ for win/draw/loss, with $\gamma = 1$, would optimize undiscounted match outcomes while preserving legal-action masks.

Our $n$ fine-tuned agents derived from the shared pretrained model could form an initial opponent population. Because deck advantages can produce non-transitive results, evaluation would retain the complete matchup matrix:

$$
M_{ij}
=
\Pr(\pi_i,d_i \text{ beats } \pi_j,d_j)
+
\frac{1}{2}\Pr(\text{draw})
$$

Repeated matches with seats swapped would estimate each entry.

RL checkpoints would be compared against their BC baselines using identical decks and frozen opponents, reporting matchup-specific changes alongside aggregate performance under a fixed, archetype-weighted opponent distribution. Historical specialists would remain available during training, preserving counterstrategies that selecting only the strongest aggregate performer could eliminate.

We could additionally estimate a leaderboard deck-versus-deck matrix from available replays and compare our performance against each corresponding field matchup. Comparisons would align replay windows, deck variants, seat balance, and draw treatment, with sample counts and confidence intervals reported. Differences from the field reference would identify potential policy weaknesses, while remaining diagnostic rather than causal because opponent quality can differ.

Finally, a validated critic could support renewed shallow search and policy distillation. Each extension would require improvement against the frozen baseline across matchup matrices, held-out opponents, and alternative metagame mixtures, within the inference budget.