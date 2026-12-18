# Pokémon TCG AI Battle Challenge: verified write-up sections

**Team:** Ayanokoji Fan Club · **Members:** Its_Asup and Cleo  
**Agent studied:** submission **55562381**, “Save the Pokémon Society Dragapult”  
**Replay window:** **30–31 August 2026, UTC** · **Verified games:** **193**  
**Prepared:** 13 September 2026

This document contains the requested additions and revised sections, rather than a replacement for the full competition report. Game theory and reinforcement learning have separate future-scope sections. All proposed changes are distinguished from the submitted implementation.

## 1. Verification notes and evidence scope

### What was verified

- Kaggle identifies submission 55562381 with Ayanokoji Fan Club. Its recorded submission rating is **1043.0**. This is a skill rating, not a win percentage.
- All **101 listed games on August 30** and **92 listed games on August 31** were downloaded. Each replay's episode ID, team seat, reward, and complete 60-card deck were checked against the submission metadata and supplied deck. All 193 games ended with both agents marked `DONE`.
- Card names, effects, evolution relationships, and important Energy requirements were checked against the official competition **EN_Card_Data.csv**, then compared with the supplied simulator's card and attack tables. The CSV contains all 22 distinct IDs in the submitted deck.
- The supplied checkpoint records **general behavioural-cloning pretraining followed by specialization on decks containing Dragapult ex, ID 121**. This is archetype specialization; it does not establish training exclusively on the exact submitted list or separate training for these two matchups.
- The deployed model has six Transformer layers, dimension 192, four attention heads, and feedforward width 768. Deck conditioning, recent-event inputs, and sequential multi-pick decoding are enabled. **Value training is disabled and deployed search is disabled.** The shipped encoder fingerprint matches the checkpoint.
- The old “Grimmsnarl winners-only” description at the top of `main.py` does not describe the final checkpoint. Its metadata records losing demonstrations with weight 0.2 and `winners_only=false`.

### Why the linked latest export was not enough on its own

The supplied [official replay index](https://www.kaggle.com/datasets/kaggle/pokemon-tcg-ai-battle-episodes-index) ends on **August 30**, with 4,650 exported episodes. Only **two** belong to our final submission: **103097877** and **102950267**. Neither is against Grimmsnarl or Alakazam: they are classified as Other and Dragapult respectively.

Consequently, matchup results were obtained from the official submission episode API, including the complete August 30 sample and the newer August 31 sample. This avoids treating the score-selected daily export as a representative sample of our agent's games. “Complete” here means all games returned for those two dates in the retrieved episode list. The API returned 1,000 recent episodes overall, not the agent's entire lifetime history.

The original training corpus and complete trainer remain unavailable. The newly downloaded games are **evaluation replays after the checkpoint's recorded training dates**. They establish what the final agent did, but do not establish the frequency of those sequences in its training data or the cause of its learned behaviour.

**Evidence convention:** implementation and checkpoint findings are recorded facts; replay counts are measurements; explanations of strategic value are interpretations; proposed extensions are future work. No causal claim that a particular card improved the win rate is made without a controlled comparison.

## 2. Extra: why Dragapult from a game-theory perspective

The additional justification for Dragapult is the combination of a clear development objective and decisions whose value extends across turns. Our list contains four Dreepy, four Drakloak, and three Dragapult ex, with no Rare Candy. The development path is therefore explicit, but it is supported by choices about draw, Energy, protection of developing Pokémon, and when to begin attacking.

The evaluation replays now show that this structure was actually expressed by the policy. Across 193 games, the agent used Recon Directive in **192 games** and Phantom Dive in **186**. Among games reaching Phantom Dive, **152 of 186** first used it on the agent's third or fourth turn. This supports a recurring setup-to-pressure pattern, rather than merely a proposed way to play the cards.

Drakloak links the setup and attack phases. Recon Directive selects one of the top two cards, so an intermediate evolution can help find resources before becoming Dragapult. Keeping another Drakloak creates the possibility of continued card selection after the main attacker evolves. Our agent selected Drakloak's ability **1,583 times** in the sample, establishing that this was a recurring part of its play.

The attack objective is also clear: Phantom Dive normally requires Fire and Psychic Energy. The agent's first recorded attachment went to Dreepy or Drakloak in **150 of 193 games**. Nevertheless, it did not follow an unconditional “all Energy to the attacker” rule. Darkness attachments to Munkidori and investment in replacement attackers created competing uses for resources.

Budew supplied a low-cost way to act during development. Itchy Pollen was used in **137 games**, restricting opposing Item plays without requiring Energy. This can buy time while attachments develop other Pokémon. The decision to continue that restriction or move to Phantom Dive involves a tradeoff between disruption and immediate damage.

Once established, Dragapult creates pressure on two parts of the board: 200 damage to the Active Pokémon and six counters distributed over the Bench. Boss's Orders and Munkidori add control over targets and knockout thresholds. The resulting plan can change with the opposing board without abandoning the main evolution line.

This is a plausible fit for imitation learning because recurring states can support reusable decisions. The evidence shows repeated policy behaviour, not proof that Dragapult is intrinsically easier to learn or that its choices are optimal. The Alakazam losses also show that a coherent plan can be delayed or weakened by resource problems and Stadium restrictions. Robustness must therefore be evaluated against particular opposing strategies.

## 3. Development: recurring patterns observed in the agent's games

### 3.1 Energy investment toward the attacking line

**Developing Pokémon → acquire and attach Energy → complete the evolution and attack requirements → attack or prepare a replacement.**

The first attachment went to Dreepy in **132 games**, Drakloak in **18**, Munkidori in **33**, Meowth ex in **6**, and Fezandipiti ex in **4**. Across all recorded attachments, **1,003 of 1,321** went to Dreepy, Drakloak, or Dragapult. These totals include effect-based attachments such as Crispin, not just the ordinary attachment for the turn.

Against Grimmsnarl, the first attachment went to Munkidori in **7/25 games**; against Alakazam it did so in **1/30**. Dreepy received the first attachment in **26/30 Alakazam games**. The policy therefore exhibited different allocation patterns across the observed matchup states. This does not prove that it used an explicit matchup classifier.

### 3.2 Evolution, card selection, then repeated pressure

**Dreepy → Drakloak and Recon Directive → Dragapult ex → Phantom Dive, often over several turns.**

The agent used **689 Phantom Dives**, compared with 53 Jet Headbutts and 61 Drakloak Dragon Headbutts across the 193 games. Phantom Dive was the dominant attack by frequency. The median first Phantom Dive was the agent's **fourth turn**, conditional on reaching that attack.

Budew attacked before the first Phantom Dive in **18/25 Grimmsnarl games** and **24/30 Alakazam games**. Those are observed transitions from disruption to the main attack. They should be described as a recurring policy pattern, not a fixed opening that happened in every game.

### 3.3 Matchup-dependent resource and disruption behaviour

**Observe the board → use relevant resources or disruption → choose an attack and targets.**

Munkidori's ability was selected in **23/25 Grimmsnarl games**, compared with **5/30 Alakazam games**. Judge was played in **4/25 Grimmsnarl games**, compared with **19/30 Alakazam games**. Jamming Tower replaced Spikemuth Gym **20 times** against Grimmsnarl; against Alakazam it replaced Battle Cage **12 times** and Nighttime Mine **10 times**.

These are demonstrated differences in the final agent's behaviour. They are compatible with the differing demands of those boards, but do not prove a separately trained matchup policy, deliberate opponent-intent modelling, or optimal decisions.

## 4. Important card roles in the actual submitted deck

The exact list has **17 Pokémon, 33 Trainers, and 10 Basic Energy**. Grouped rows below preserve every card and its copy count. Roles are interpretations grounded in verified mechanics; measured uses are reported in Sections 3 and 5.

| Card | Copies | Actual role and reason for inclusion | Energy or other synergy | Relevance against Grimmsnarl | Relevance against Alakazam |
|---|---:|---|---|---|---|
| Dreepy; Drakloak | 4; 4 | Natural evolution foundation; Drakloak supplies repeatable top-two card selection | Builds toward Dragapult while searching for missing resources | Maintains the attacking line under pressure | Develops attackers and replenishes access to cards |
| Dragapult ex | 3 | Main attacker: Phantom Dive deals 200 Active damage and places six bench counters | Normally Fire + Psychic; Jet Headbutt is a one-Colorless fallback | Repeated attacks plus counters can cover several opposing targets | 200 exceeds an unmodified Alakazam's 140 HP; counters threaten developing Pokémon unless blocked |
| Budew | 2 | Zero-Energy Itchy Pollen restricts opposing Item plays | Allows attachments to develop other Pokémon; retreat cost is already zero | Early disruption was observed before the main attack | Early Item denial was common, but does not stop Psychic Draw |
| Munkidori | 2 | Adrena-Brain moves up to three counters from one of our Pokémon to an opposing Pokémon | Requires Darkness attached; ability use does not require attacking | Frequently used to transfer damage during the spread exchange | Much less frequently used; Battle Cage blocks opposing bench destinations |
| Fezandipiti ex; Meowth ex | 1; 1 | Post-KO draw and Supporter search on being played to the Bench | Their support abilities require no Energy, but they occupy Bench space and give up two Prizes if knocked out | Recovery and access to a timely Supporter | Access to Judge or Boss's Orders and recovery after knockouts |
| Basic Fire; Psychic; Darkness Energy | 4; 4; 2 | Fire/Psychic support Phantom Dive; Darkness enables Munkidori | Crispin searches different types; Night Stretcher recovers Basic Energy | Balance the attacker and damage-transfer engine | Account for Nighttime Mine's extra Colorless requirement |
| Buddy-Buddy Poffin; Poké Pad | 4; 4 | Poffin benches up to two Basics with at most 70 HP; Pad finds a Pokémon without a Rule Box | Poffin can find Dreepy/Budew; Pad can find Drakloak/Munkidori as well | Develops the attacking and support board | Rebuilds evolution pieces |
| Ultra Ball | 4 | Finds any Pokémon at the cost of discarding two other cards | Can find Dragapult ex and support ex Pokémon that Pad cannot | Secures attackers and support when required | Same role; discarded resources may matter later |
| Crispin | 3 | Searches up to two different Basic Energy types, attaches one, and puts another in hand | Can combine with an available ordinary attachment | Used in 24/25 games | Used in 23/30 games |
| Dawn; Lillie's Determination | 1; 4 | Evolution-stage search; hand refresh for six or eight cards depending on Prizes remaining | Supports setup but competes with other Supporters that turn | Sustains development | Sustains development; neither directly disrupts the opposing hand |
| Crushing Hammer | 4 | Heads discards one opposing attached Energy | Value depends on whether removal affects attack readiness | 68 plays, with 30 heads and 38 tails in this matchup sample | 80 plays, with 38 heads and 42 tails |
| Boss's Orders | 3 | Switches an opposing Benched Pokémon into the Active Spot | Converts target choice into main-attack pressure | Played in 16/25 games | Played in 18/30 games; Active targets are outside Battle Cage's bench protection |
| Judge; Unfair Stamp | 1; 1 | Hand disruption; Stamp requires a Pokémon to have been knocked out during the opponent's last turn | Stamp is the deck's single ACE SPEC | Judge used in four games; Stamp in fourteen | Each used in nineteen games; reduces the resource supporting Powerful Hand |
| Night Stretcher | 2 | Returns a Pokémon or Basic Energy from discard to hand | Recovery does not itself grant an extra Energy attachment | Supports replacement development | Supports recovery in longer games |
| Jamming Tower | 2 | Suppresses Tools and replaces another Stadium | Our deck has no Tools whose effects would be lost | Replaced Spikemuth Gym twenty times | Replaced Battle Cage twelve times and Nighttime Mine ten times |

There is **no Dusknoir line, Shaymin, Rare Candy, or dedicated switching card** in this submitted list. The agent nevertheless retreated during play: absence of a switching card does not mean absence of switching or retreat decisions.

## 5. Grimmsnarl and Alakazam: what actually happened in competition games

### 5.1 Results for our final submission

| Opponent family | August 30 W–L | August 31 W–L | Combined W–L | Combined win rate |
|---|---:|---:|---:|---:|
| Grimmsnarl | 6–1 | 16–2 | **22–3** | **88.0%** |
| Alakazam | 9–5 | 9–7 | **18–12** | **60.0%** |
| Dragapult | 8–12 | 10–6 | 18–18 | 50.0% |
| Other decks | 29–31 | 28–14 | 57–45 | 55.9% |
| **All opponents** | **52–49** | **63–29** | **115–78** | **59.6%** |

There were no draws in this sample. Grimmsnarl was identified by card 648; Alakazam by card 245 or 743. All thirty observed Alakazam decks actually contained **ID 743**, and none contained ID 245. No deck combined the three headline family signatures.

These are our agent's results for the stated two-day window. They are not the community heatmap values or lifetime win rates. The 25 Grimmsnarl games involved 22 distinct opposing submissions; the 30 Alakazam games involved 27. Small samples, repeated opponents, and ladder matchmaking limit generalization. Descriptive 95% Wilson intervals are approximately **70.0–95.8%** and **42.3–75.4%**, respectively; these are simple binomial summaries, not estimates adjusted for repeated opponents or matchmaking.

The retrieved 1,000 recent episode records show **585 wins and 415 losses** overall. Only the 193 games above received full deck and action analysis, so the larger figure must not be presented as a fully classified matchup study or lifetime record.

### 5.2 Dragapult against Grimmsnarl

**Observed result: 22 wins from 25 games.**

Every opposing Grimmsnarl list contained Marnie's Grimmsnarl ex, Munkidori, and Spikemuth Gym. Their shared structure matters: these results concern the encountered Grimmsnarl variants, not every possible deck containing that card.

Our agent used Phantom Dive in **all 25 games**, for **87 uses**. Its first use came on our third or fourth turn in **23 games**. Every first Phantom Dive in this matchup had exactly one Fire and one Psychic Energy attached. Budew's Itchy Pollen preceded Phantom Dive in eighteen games.

The resource plan was not entirely concentrated on Dragapult. There were **39 Darkness attachments to Munkidori**, and the agent selected Adrena-Brain **89 times across 23 games**. Combined with repeated Phantom Dives, this demonstrates that the damage-transfer component was actively used rather than merely included in the deck.

Target selection also had a visible structure. Phantom Dive attacked an Active Grimmsnarl **48 times**, an Active Munkidori **15 times**, and an Active Impidimp **10 times**. Of **522 individual Phantom Dive bench-counter placements**, **261 targeted Munkidori** and **174 targeted Impidimp**. These counts show frequent pressure on opposing support and development Pokémon. They do not, by themselves, prove each target was the best available one.

Jamming Tower replaced Spikemuth Gym twenty times. Boss's Orders was played in sixteen games. Those actions show the policy doing more than repeatedly choosing the largest attack: it also changed the opposing Active Pokémon and removed a Stadium that searches for Marnie's Pokémon.

**Observed winning sequence.** In [episode 104297600](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/leaderboard?submissionId=55562381&episodeId=104297600), against Nikita Romanenko, our agent attached Psychic Energy to Dreepy during early development, used Budew on its second and third turns, and replaced Spikemuth Gym with Jamming Tower. On its fourth turn it attached Darkness to Munkidori, used Unfair Stamp to reduce the opposing hand from eight cards to two, and began Phantom Dive. It used four Phantom Dives in total. The last attack knocked out an Active Impidimp and a damaged Benched Grimmsnarl in the same attack resolution, and the agent finished with no Prizes remaining.

**Observed limitation.** The sequence did not guarantee victory. In [episode 104306373](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/leaderboard?submissionId=55562381&episodeId=104306373), against Maciej Sypetkowski, our agent used Budew, Crispin, Munkidori, Jamming Tower, and Boss's Orders, but lost. The final Shadow Bullet knocked out our Active Dreepy and a Benched Munkidori with 20 HP remaining. The opponent finished taking Prizes while we still had three. This is direct evidence that protection of the remaining board and the opposing reply matter even when the familiar setup has occurred.

### 5.3 Dragapult against Alakazam

**Observed result: 18 wins from 30 games.**

All observed lists used the **140-HP Alakazam ID 743**, whose Powerful Hand places two damage counters on the opposing Active for every card in its controller's hand. Thirteen lists included Battle Cage, sixteen included Nighttime Mine, and twenty-five included Shaymin ID 343. **None included Psyduck ID 858.** Therefore, Psyduck was not an observed cause of difficulty in these games, and the alternate Alakazam ID 245 should not be used to explain this sample.

Our agent used Phantom Dive in **29/30 games**, for **85 uses**. It attacked Active Alakazam 51 times and Active Fezandipiti ex 15 times. Its first Energy attachment went to Dreepy in 26 games. Budew attacked in 26 games and preceded the first Phantom Dive in 24. This was again a development-and-disruption sequence, but Munkidori's role was much smaller: Adrena-Brain was selected only **eleven times across five games**.

Hand disruption was much more prominent. Judge was played in **19 games**, and every recorded Judge play reduced the opponent's hand to four from a larger hand. Unfair Stamp was also used in **19 games**, reducing the opposing hand to two. These are actual uses of cards that can constrain Powerful Hand, although the opponent could draw again before its next attack.

The Stadium interaction was visible in both success and failure. Jamming Tower replaced Battle Cage twelve times and Nighttime Mine ten times. Nevertheless, **nineteen Phantom Dives across seven games** produced **114 zero-effect bench-counter placements** while Battle Cage was active. Phantom Dive's Active damage remained useful in some of those situations, so this observation is not proof that all nineteen attacks were mistakes. It does show why nominal attack output cannot be treated as realized output.

The policy also used Jet Headbutt eighteen times. An independent check found that **none of those choices had Phantom Dive listed as a legal attack at that decision**. The evidence therefore does not support saying the model simply ignored an available stronger attack. Earlier resource decisions, current costs, and board restrictions need to be examined before assigning a cause.

**Observed winning sequence.** In [episode 104277531](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/leaderboard?submissionId=55562381&episodeId=104277531), against Kusanagi, our agent used Judge on its first turn and Budew over its first three turns while developing Energy. On its fourth turn, Unfair Stamp reduced the opposing hand from nine to two before Phantom Dive. On the fifth, it replaced Nighttime Mine with Jamming Tower, used Boss's Orders, and attacked Fezandipiti ex. The sixth-turn Phantom Dive knocked out Active Alakazam and the damaged Benched Fezandipiti ex, completing the Prize race.

**Observed losing sequence.** In [episode 104462995](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/leaderboard?submissionId=55562381&episodeId=104462995), against Jonathan Coletti, the first Phantom Dive arrived only on our ninth turn. The agent had already used several Jet Headbutts and distributed Energy across different Pokémon. Battle Cage blocked the bench counters from both Phantom Dives. Although the agent eventually replaced the Stadium and used Unfair Stamp, it lost when its next turn began with an empty deck, with two Prizes still remaining. The sequence motivates investigation of resource allocation, Stadium timing, and long-game resource preservation. It does not establish which single alternative would have changed the result.

## 6. Future scope: game theory

### 6.1 Why the VGC mechanics were not implemented

The competition's simulator defines the game rules and legal actions. Our agent chooses among those actions; it does not decide which Pokémon battle system the environment uses. Speed-based simultaneous moves, Tailwind/Trick Room move-order control, general critical-hit rates, accuracy/evasion statistics, 85–100% damage rolls, and a player-selected Terastallization action are not features of this TCG environment. Adding those assumptions to the policy would model a different game.

The useful ideas behind the notes still transfer where the competition supplies an equivalent decision:

| Handwritten concept | Correct competition treatment |
|---|---|
| Attack order and acting first | Evaluate the simulator's first/second-player choice, development timing, and legal first-turn actions. Do not use Speed statistics or simultaneous-choice formulas. |
| Critical hits and accuracy risk | Use actual card randomness. Crushing Hammer is one example. Sandygast ID 111's Sand Attack can make the opponent's next attack fail on tails, so attack failure can exist through card text even though a general accuracy stat does not. |
| Status conditions | Poisoned, Burned, Asleep, Paralyzed, and Confused are represented. The model already receives status flags. Munkidori's Mind Bend was used twenty times in ten of the 193 games. Do not import VGC status probabilities or a Freeze condition. |
| Terastallization | Tera is a property of specific cards, including Dragapult ex. Use its verified bench attack-damage protection and effects such as Nighttime Mine's extra attack cost. It is not a selectable transformation. |
| Weather and terrain | Study Stadium control through the actual cards. Jamming Tower, Battle Cage, Nighttime Mine, and Spikemuth Gym have direct strategic effects. |
| Type relationships and synergy | Use printed Weakness, Resistance, attack costs, evolution links, and card effects. Do not import a video-game type-conversion or move-priority system. |
| Opponent mindset and surprises | Treat these as hypotheses about hidden cards and likely responses, updated from public actions. The current policy has no demonstrated explicit belief model. |

These boundaries preserve the notes' strategic intent while keeping the analysis specific to the competition.

### 6.2 Planning across turns

The replay evidence supports a long-horizon view of Dragapult. The agent repeatedly developed its evolution line and usually began Phantom Dive on its third or fourth turn, but reaching that attack was only one part of winning. A future system should evaluate whether the current investment leaves another attacker available, whether support Pokémon become easy targets, and whether enough cards remain to sustain the game.

The resource decisions are concrete. Fire and Psychic Energy establish Phantom Dive; Darkness can enable Munkidori; Crispin uses the Supporter opportunity that could otherwise provide Judge or Boss's Orders. Evolving a Drakloak changes its role from card selection to attack preparation. Playing a Stadium now may leave no replacement when the opponent establishes a more restrictive Stadium later.

The difference between the two matchups illustrates this. Munkidori was used repeatedly against Grimmsnarl, while hand disruption was much more common against Alakazam. Future planning should compare the value of these investments in the observed state, rather than assign a universal priority to a card or Pokémon.

### 6.3 Evaluate the opponent's reply

An action should be assessed together with the strong response it permits. The Grimmsnarl loss described above ended with a simultaneous Active and Bench knockout from Shadow Bullet. A useful future evaluator would check that reply before exposing a low-HP Munkidori or leaving an easily defeated Active Pokémon.

Against Alakazam, reducing a large hand can lower the threat from Powerful Hand, but the opponent can rebuild it. Replacing Battle Cage can restore bench pressure, but the opponent may hold another copy. The future system should compare immediate damage, disruption, and development under several plausible replies. This would turn “hold the useful card for later” into a testable decision about future opportunities.

### 6.4 Imperfect information and randomness

The observation provides the opponent's hand count, public board and discard information, and selected revealed cards, but does not expose ordinary hidden hand contents or shuffled deck order. Face-down Prize identities are also hidden unless revealed. Full-information replay visualization is useful for retrospective explanation, but those hidden values must not leak into policy inputs or evaluations of what the agent could know at the time.

A future opponent model could maintain several plausible holdings consistent with public play. It could then compare whether a plan remains useful when the opponent has another Stadium, an Energy source, or a target-switching Supporter. A possibility should remain a belief, not be silently promoted into a known card.

Random outcomes require a different treatment. Our recorded Crushing Hammers produced both heads and tails. The value of a Hammer should depend on both outcomes and on whether discarding the selected Energy prevents an attack. A tails result does not prove the choice was bad; a heads result does not prove it was best.

### 6.5 Deck and policy should be evaluated together

The current deck has a recurring development structure that the policy demonstrably follows. Future deck changes could alter that structure and require further training. A mechanically attractive card is not automatically an improvement for the learned policy.

| Legal future candidate | Decision it introduces | Important restriction or tradeoff |
|---|---|---|
| Rare Candy, **1079** | Faster Dreepy-to-Dragapult evolution | Requires the Stage 2 in hand and an eligible Basic already in play; cannot be used during the first turn or on a Basic played that turn. Skipping Drakloak also changes access to Recon Directive. |
| Duskull/Dusclops/Dusknoir, **131/132/133** | Additional damage-counter placement to complete later knockouts | Requires deck and Bench space. Cursed Blast knocks out its user. Psyduck's Damp blocks that ability, and Battle Cage blocks its opposing bench-counter destinations. These were not components of our submitted deck. |
| Shaymin with Flower Curtain, **343** | Protect developing non-Rule-Box Bench Pokémon from attack damage | Relevant to Shadow Bullet. It does not protect Dragapult ex and does not stop attack-effect damage counters such as Phantom Dive. |
| Switch, **1123** | Promote a prepared attacker or preserve retreat Energy in relevant states | Costs a deck slot. Budew already retreats for free, so adding Switch solely to save Budew retreat Energy has no benefit in an ordinary unrestricted state. |
| Prime Catcher or Scramble Switch, **1088/1107** | Combine repositioning with opposing target control or Energy movement | Both are ACE SPEC. Either would replace Unfair Stamp, whose hand disruption was used in nineteen of our thirty Alakazam games. |

The exact Rare Candy ID is **1079**; the earlier chat reference to 10495 was incorrect.

Future comparisons should keep the current policy/deck as a fixed baseline, test each proposed variant against multiple fixed opponents, and report per-matchup changes. The aim is a strategy that survives different responses, rather than a claim that Dragapult is permanently strong or “future-proof.”

## 7. Reinforcement learning: separate future-scope proposal for the current architecture

**Everything in this section is a proposed extension. No reinforcement-learning experiment or resulting improvement is claimed for the submitted agent.**

### 7.1 Starting point: what can be reused

Our current method is behavioural cloning: a recorded state and legal option set are paired with a demonstrated action, and the model learns to reproduce that action. RL would add a different feedback loop: the policy acts in the simulator, receives the consequences and eventual battle outcome, and is updated to improve future returns.

The existing model already provides much of the inference structure needed for a limited RL experiment. It encodes board and deck tokens, incorporates recent event tokens, and scores each current legal option through cross-attention. Its sequential decoder handles multi-pick selections. A scalar value head also exists in the model, but the checkpoint marks it untrained. Search code exists in the package, but its configuration is disabled.

Those components should be treated as starting infrastructure. Their presence does not mean RL or value-guided search was deployed.

### 7.2 Improve what the policy can see and choose

Before changing the learning objective, improve specific information losses in the current encoder. Attached Energy is summarized by a bucketed count and dominant type rather than exact per-type counts. HP, opponent hand size, and several other quantities are also bucketed. The hand token stream is capped at sixteen cards, and recent events are capped at twenty-four. There is no persistent full-game memory.

For this deck, useful candidate features include exact Fire/Psychic/Darkness counts, effective attack costs, relevant knockout thresholds, whether opposing bench-counter placement is blocked, the exact hand-size threat from Powerful Hand, and remaining recoverable resources. Public history can help track revealed cards, but must not expose private replay information to the policy.

The Alakazam evidence makes this concrete: nineteen Phantom Dives dealt zero bench-counter damage under Battle Cage. A future model should distinguish the nominal six-counter effect from what the current board permits. Likewise, the loss involving an empty deck motivates evaluating card-selection benefits together with remaining deck resources.

The action wrapper also needs review. Currently, its decoder permits stopping only after at least one pick, and its validator fills a nonempty optional selection with a choice. Where the engine allows a legal empty selection, the future policy should be able to learn that option. This does not mean the main-turn END action is absent; it concerns optional selections that allow choosing no cards.

### 7.3 Train and validate the existing value head

The existing value head could estimate how favourable a state is for eventually winning. It reuses the Transformer state representation and therefore does not require a completely separate board encoder.

An initial experiment could use replay outcome labels to train that head while retaining the current action-imitation loss. This would be supervised value learning, not yet RL. Entire games and repeated opponent identities should be handled carefully in validation to reduce leakage. Outcome probabilities should be checked separately against Grimmsnarl, Alakazam, and other decks, including losing and unusual positions.

A useful value estimate would distinguish a large immediate attack from a board that is likely to survive the reply. The observed Shadow Bullet double knockout and the delayed Alakazam attack sequence are concrete examples to include in the test set. The 193 games analyzed here are an audit sample; they should not be assumed sufficient to train a reliable value model.

### 7.4 Initialize self-play from behavioural cloning

The practical RL experiment would begin with the current trained policy. It already demonstrates evolution, Energy development, Item denial, and repeated attacking. Starting from these behaviours may reduce the exploration required compared with beginning from random decisions, but the size of that benefit needs measurement.

The loop would be:

**Current policy checkpoint → legal simulator episodes → recorded states, selected actions and outcomes → policy/value updates → evaluation against unchanged reference agents.**

Initially, battle outcomes can provide the main reward. Any additional reward should be justified and tested: maximizing damage or encouraging every possible attachment could reward actions that harm the later game. A small continuing imitation term is a possible way to limit loss of existing behaviour while outcome-based learning begins; its strength would be an experimental choice.

Self-play opponents should include fixed reference agents and previous checkpoints, then expand to multiple deck families. Playing only against the latest copy of itself risks learning strategies that work against its own habits. The current measured gap between Grimmsnarl and Alakazam performance is a reason to retain separate matchup checks throughout training.

### 7.5 Map DeNA's action-decomposition lessons carefully

The supplied DeNA/CEDEC material concerns Pokémon TCG Pocket. Its AtomicAction approach splits complex actions into component selections. Our competition engine already presents staged legal choices, and our model also builds multi-pick selections sequentially. This is a relevant engineering connection, not an assertion that the two action systems are identical.

An RL extension must avoid treating every intermediate selection as a full strategic turn. For example, choosing a card, selecting its target, and completing its effect may form one meaningful game action. DeNA's slides 56–58 describe passing completion-related feedback across the component selections and avoiding inappropriate discounting where the board has not advanced. Our implementation would first need to identify those boundaries in the actual simulator and handle changes of acting player correctly.

The current agent already bypasses inference for forced selections, matching one efficiency idea in slides 60–61. The model separates state encoding from option processing, which makes caching an unchanged board representation a candidate optimization. That cache would need careful invalidation when the board, legal-selection context, or relevant history changes; it is not presently demonstrated as active caching in our agent.

### 7.6 Increase exposure to decision-changing states

DeNA's practical lessons include increasing exposure to poorly learned card situations and adding missing features. For our architecture, that suggests targeted replay sampling or simulator scenarios involving Battle Cage, Nighttime Mine, late attacker preparation, Energy recovery, and damage-counter allocation around knockout thresholds.

The audit also found counter placements after a selected target's visible HP had already reached zero or below during an unresolved Phantom Dive. These are useful states for investigation, but each needs a legal-alternative check before being labelled a mistake. The future test should compare whether a different placement changes later knockouts, rather than penalize every such event automatically.

Training can increase exposure through resampling or varied legal decks and states. It must respect competition deck limits and be evaluated on an untouched distribution. DeNA's suggestion to increase card exposure does not authorize illegal extra copies or prove that oversampling will improve our result.

### 7.7 Regret-aware comparisons and search as later options

Regret-aware evaluation asks whether a plausible alternative would have produced a better later result. Holding Jamming Tower, choosing another Energy recipient, or distributing counters differently are examples relevant to this submission. Estimating those alternatives requires simulator branches and plausible hidden-state assumptions; observing one losing game is not enough to establish what would have happened after another action.

An AlphaZero-inspired policy/value/search loop is a later option. The SDK supports branching, and the submission contains inactive search paths, but hidden information prevents treating one sampled hidden world as the actual game state. Search quality, value calibration, episode throughput, and the deployment time bank must be measured before enabling it. Training-time search followed by a cheaper deployed policy is another hypothesis to test, not an implemented component.

### 7.8 Practical progression and acceptance criteria

Replay imitation was a practical foundation because the competition supplied demonstrations, while full RL would require an episode-generation and optimization pipeline. The files do not establish our historical training budget or prove that RL was unaffordable. DeNA's reported 50 million episodes, seven days, and six t2d-standard-32 machines illustrate its Pocket project only; they are not a compute estimate for this competition. Kaggle's deployment CPU limit also should not be confused with a limit on external training resources.

| Stage | Concrete change | Evidence required before proceeding |
|---|---|---|
| 1. Preserve the baseline | Keep the submitted deck, policy, and evaluator unchanged as references | Reproducible legal episodes and recorded outcomes |
| 2. Improve representation and action coverage | Add exact decision-critical resources, effect flags, public history, and permitted decline choices | Held-out and simulator comparisons showing which additions help |
| 3. Learn value | Train the existing value head with outcome labels | Calibration and useful discrimination on independent games, including losses |
| 4. Limited BC-initialized RL | Generate episodes and update policy/value from consequences | Gains against fixed opponents without severe matchup regressions |
| 5. Broaden opponents | Mix previous checkpoints, fixed agents, and deck families | Per-matchup and worst-case results, not only an aggregate score |
| 6. Evaluate regret-aware or search methods | Compare alternatives under realistic hidden-state uncertainty | Measured benefit sufficient to justify training and inference cost |

No stage guarantees a higher leaderboard rating. Promotion should depend on controlled evidence, including negative results, and should preserve the current baseline whenever an extension fails to improve it reliably.

## 8. Sources

### Evidence and reproducibility

1. [Final submitted agent](../../agents/dragapult-finalv2/main.py), [checkpoint](../../agents/dragapult-finalv2/bcnet/bc_model.pt), [encoder](../../agents/dragapult-finalv2/bcnet/encoder.py), [model](../../agents/dragapult-finalv2/bcnet/model.py), and [deck](../../agents/dragapult-finalv2/deck.csv).
2. [Official competition data page](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/data) and downloaded English card CSV (not in this repo). Simulator behaviour remains authoritative where it differs from generic TCG rules.
3. [Official replay index](https://www.kaggle.com/datasets/kaggle/pokemon-tcg-ai-battle-episodes-index) and [latest listed daily export](https://www.kaggle.com/datasets/kaggle/pokemon-tcg-ai-battle-episodes-2026-08-30), with downloaded index manifest (not in this repo) and daily manifest (not in this repo).
4. Retrieved submission episode metadata (not in this repo), [per-game results](../../tools/replay_analysis/results/game_results.csv), [aggregated measurements](../../tools/replay_analysis/results/summary.json), and [validation results](../../tools/replay_analysis/results/validation.json). Validation independently compared attack choices in the ordinary replay steps with the visualization-derived analysis across all 193 games.
5. [Replay analysis script](../../tools/replay_analysis/analyze_replays.py) and [validation script](../../tools/replay_analysis/validate_analysis.py). Counts use each visualization frame's executed-event log once; repeated observation-history logs are not summed as new events.
6. CEDEC_RL.md (not in this repo), supplied translated DeNA PDF (not in this repo), and [official CEDiL session](https://cedil.cesa.or.jp/cedil_sessions/view/3296). Relevant slides: 35, 56–63, 65–78, and 81. Pocket methods are used as inspiration, not as evidence of our implementation or performance.

The six handwritten pages informed the treatment of long-term planning, resources, uncertainty, opponent responses, synergy, and iterative deck-policy evaluation. Their game-specific examples were retained only where the official competition data supported the mapping.
