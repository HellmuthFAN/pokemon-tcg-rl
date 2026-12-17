#### [← Back to README](../README.md) &nbsp;·&nbsp; [Glossary →](glossary.md)

<br>

# Lessons

What moved the needle and what didn't, by measured effect.

## Moved it

| | Effect |
|---|---|
| Cloning top pilots, **one BC-trained bot per deck cluster** | the base of everything: 99.8% vs random, and the 88-deck opponent pool |
| **Crossplay instead of self-play** | self-play bots overfit to their own deck; crossplay Garchomp beat 4 meta decks 61-90% |
| **Deck-tracking token** | +8.6 points head-to-head over the previous best |
| **Measured lookahead** (effective damage, simulated abilities) | +12 points for the same weights |
| **KL anchor + lower rollout temperature** in PPO | stopped the policy from diffusing (78% → 56% without it) |
| **A league with drift-free yardsticks** (eval vs start, frozen gauntlet) | leagues that measurably improved: Grimmsnarl 59% vs its start, Thwackey 77% vs its start |

## Didn't

| | Result |
|---|---|
| Bigger models (wider FFN, 6+6 layers, dropout) | 7 forks, 7 ties |
| Higher rating floor for imitation data | each step up made the BC-trained bot worse (less data, fewer pilots) |
| History as a separate word | leaked the label (v79) or lost outright (v75); flags on the Pokémon were safe but no stronger |
| MCTS on top of the policy (tree search, rollouts and more) | failed badly, because the value function wasn't good enough to guide a search. An MCTS match between the round-5 and round-1385 Garchomp checkpoints came out 49-51 after 28.7 hours; in the final search submission the policy prior was effectively one-hot, so the tree mostly re-confirmed the argmax |
| A separate BC-trained model per deck | it worked, but tied us to the decks we had models for. Other teams trained one transformer from random weights for all decks, and could pick any deck at the end |
| Hand-tuned heuristic bot (Nidoking) | 82-97% vs 11 decks, 1.6% vs Grimmsnarl: the deck was too slow, and no weight tuning fixed it |

## Habits worth keeping

1. **Judge by games won**, with a confidence interval: 500 games is ±4.4 points, 1,500 is ±2.5.
2. **Suspect a big jump.** The 91.7%, 96.8% and 98.2% "wins" in this project were all bugs (scrambled opponents).
3. **Ablate before you trust a feature.** Zero its rows and play a match: lookahead looked useless by
   accuracy and was worth 12 points of win rate.
4. **Check the data side of a feature.** If it's dense in replays and empty in live play, it's a leak.
5. **Write the parity test first.** Two code paths that "should" agree, don't.
