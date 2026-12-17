#### [← Back to README](../README.md) &nbsp;·&nbsp; [Glossary →](glossary.md)

<br>

# Input evolution: v5 → v89

Every version changed **what the network can see**, in order to fix a specific blind spot. Each one was
kept or dropped on a head-to-head result (argmax both sides, seats alternating), never on imitation
accuracy alone. Raw numbers: [`results/data/headtohead.csv`](../results/data/headtohead.csv).

![Head-to-head per change](../results/figures/headtohead.png)

| Version | What changed | Blind spot it fixed | Measured effect |
|---|---|---|---|
| v5 (Jul 23) | decoder rework: bench targets merge only when truly identical | 12% of decisions split identical targets | accuracy 0.888 → 0.926 but lost to the old bot (44-48%) until retuned; parity at 50.6% |
| v9 (Jul 27) | learned `[VALUE]` token + decoder self-attention (ReZero-gated) | critic was a linear probe on the mean of all words; moves couldn't compare | 84.2% vs 4 BC-trained bots after 650 rounds (old pipeline 82.6% after 1,385) |
| v10 | opponents train in crossplay | a static pool is learnable by heart | 79.4% vs Grimmsnarl v3 BC-trained bot |
| v11 / v12 (Aug 1) | v11: supporter/trainer features, distinguishable targets; v12: board features + loss reweighting | "Boss's Orders" was just a card ID; three targets looked identical | v11 **plays** better (90.4% vs Garchomp BC-trained bot); v12 **sees** better (calibrated critic) but plays worse (77.2%) |
| v70 / v75 (Aug 2-4) | deck clusters, 173 static card features per Pokémon, history word | each card learned from scratch; no memory of the turn | static features change 14-25% of moves when removed; the full history word **lost** (5% vs v70) |
| v79 (Aug 7) | history word rebuilt | (intended) what happened earlier this turn | **1.3%** vs v75: label leak, since the extractor wrote the answer into the input. Without the word: **57.5%** |
| v80 | capability flags on the Active (can attack now, energy vs cost, retreat affordable) | the critic ignored our Active (deleting it cost 0.007 AUC) | 55.6% vs v75 |
| v81 | **deck-tracking token** (what is left in our deck, which cards must be prized) | no idea what can still be drawn | **58.6%** vs v75, 58.2% vs v80 |
| v81-layernorm | LayerNorm on every move word | a move with more facts was louder and blurred its board read | 51.8% vs v81 (no play change; kept for stability) |
| v82-v84 | wider FFN, bigger model, dropout, attack energy types | "maybe it's capacity" | 7 forks, 7 ties (47.8-52.3%) |
| v85 (Aug 10) | history as per-Pokémon flags (evolved / attacked / ability used) | the v79 leak, done safely | 47.4% vs v82; became the league base anyway (cleanest train/play parity) |
| v86x (Aug 12) | **engine lookahead**: simulate ability / play / target moves; effective-damage slots | the bot learned an attack does 0 only after using it | BC-trained bot accuracy 0.8139 vs 0.8110; gauntlet 96.3% vs 83.7% at league round 10 |
| v86y (Aug 14) | per-attack damage formulas, KO-able target flags, retreat prompt fix | flat damage table ignored energy / hand scaling | 51.4% vs v85 BC-trained bot (parity) |
| v88 (Aug 15) | 88-deck pool, inbound ability and bench-snipe channels (`P_IN_*`) | Munkidori / Dusknoir damage reaching our bench was invisible | BC-trained bot 50.4% vs v86y; league **+9 points** vs its start; lookahead worth **+12 points** |
| v89 (Aug 16) | static features on search/discard candidates | Ultra Ball fetches picked from card ID alone | 49.8% (tie); not shipped |

## Patterns

- **Higher accuracy, lower win rate** happened at least five times (v5, v75 history, v79, logit scale 3,
  v86y logit 1). Accuracy measures how well the bot copies; a head-to-head measures whether it wins.
- **Capacity was never the bottleneck.** Every "make it bigger" fork tied. Every real gain came from a new,
  *correct* piece of information: deck tracking, measured damage.
- **Train/play parity is the most expensive bug class.** A feature that is rich in replays and empty in live
  play (v79), or present in the learner and scrambled in the opponents (v86y league), fails silently. Hence
  `tools/parity_check.py`, `check_v86x_equality.py` and the layout guards in the trainer.
