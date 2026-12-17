#### [← Back to README](../README.md) &nbsp;·&nbsp; [Glossary →](glossary.md)

<br>

# Training: BC-trained bots → crossplay PPO → league

```
ladder replays ──► per-deck BC-trained bots ──► crossplay PPO ──► league PPO (learner + 87 training opponents)
   (Kaggle dumps)        88 decks                  one learner,         Elo-weighted matchmaking,
                                                    frozen opponents     opponents train too
```

## 0. June: AlphaZero-style self-play with search

The project started from Kaggle's sample notebook: a small policy + value transformer improved by self-play,
with MCTS choosing the moves. We extended it to a pool of real decks, a GRU that guesses the opponent's hidden
cards for the search (see [hand-belief.md](hand-belief.md)), and resumable 24-hour runs on Kaggle notebooks.
The project then moved to BC first and PPO after. Code: [`history/00_kaggle_start`](../history/00_kaggle_start/),
[`history/02_hops_selfplay`](../history/02_hops_selfplay/).

## 1. Imitation start: BC-trained bots (behaviour cloning)

Code: [`src/ptcg_rl/bc/extract.py`](../src/ptcg_rl/bc/extract.py), [`src/ptcg_rl/bc/train.py`](../src/ptcg_rl/bc/train.py).

- **Data:** Kaggle's daily episode dumps (32 days, 306k episode-sides). Every game is classified by deck
  and filtered to strong pilots (ladder rating ≥1100) where the deck has enough games.
- **Pairs:** for every decision of the filtered side: `(board words, legal move words, the move the pilot made, game outcome)`.
  v88 extracted **4.34M** pairs across 88 deck clusters; the learner's own deck (Marnie's Grimmsnarl ex) alone
  has ~1M pairs from 12,045 games.
- **Training:** cross-entropy over the legal moves + (from v79 on) an MSE value loss on the discounted outcome.
  Adam, lr 3e-4, batch 256, 5-10 epochs, split **by game** (no board state leaks between train and validation).
  Two checkpoints are kept: `_policy.pth` (best validation accuracy) and `_critic.pth` (best value EV), because
  they peak epochs apart.
- **The trap:** validation accuracy is not playing strength. The v79 BC-trained bot with a history word scored
  85.8% accuracy and won **1.3%** of games against the 77%-accuracy v75 bot: the extractor recorded the
  human's move before reading history, so the model learned to read the answer. Every change since is judged
  by a head-to-head match (argmax both sides, seats alternating, 500-1,500 games).

## 2. Crossplay PPO (July)

One learner deck trains against a fixed pool of BC-trained bots, with a slice of self-play.

- Pure self-play overfit: Garchomp self-play RL climbed 63% → 80% against its own start but averaged 72.4%
  against 19 other decks, below the plain BC-trained bot's 78.1%, because it had only ever met itself.
- Crossplay fixed that: `gxp_1705` (Garchomp, 1,705 rounds) beat Kangaskhan 90%, Mewtwo 81%, Grimmsnarl 73%,
  Shaymin 70%, Alakazam 61%.
- Plain PPO on the Grimmsnarl v75 BC-trained bot made it **worse** (78% → 56% against the frozen pool): the policy
  diffused. Rollout temperature 0.5 plus a KL anchor to the BC-trained bot fixed it (55.8% against its own start,
  60-66% against a teammate's independently trained bot).

## 3. League PPO (August)

Code: [`src/ptcg_rl/rl/train_league.py`](../src/ptcg_rl/rl/train_league.py) (the full trainer; readable
excerpts in [`rl/ppo.py`](../src/ptcg_rl/rl/ppo.py) and [`rl/league.py`](../src/ptcg_rl/rl/league.py)).

| Setting | Value |
|---|---|
| Learner | Marnie's Grimmsnarl ex, warm-started from its v88 BC-trained bot |
| Opponents | 87 BC-trained bots, each training too (a later run pruned the pool to the 68 that actually contest games) |
| Games per round | 2,250 (incl. 300 self-play) |
| Optimizer | Adam, LR 5e-5 → 1e-5, PPO 4 epochs, clip 0.2, minibatch 2048, grad clip 1.0 |
| KL | 0.2 × KL(π_old ‖ π_new) alongside the clip |
| Entropy | 0.01 → 0.001 |
| Temperatures | learner 1.0, opponents 0.5 (opponents a bit sharper than the learner) |
| Discount | γ 0.995, GAE λ 0.95 (some runs 0.98), value coef 0.8, value bound 3·tanh(x/3) |
| Matchmaking | Elo-weighted: decks beating the learner get more games (floor 0.3×, cap 2.75× the uniform share) |
| Opponent cadence | opponents update every 25 rounds; the learner is snapshotted into a moving-average archive at the same boundary |

**Reward:** +1 win / −1 loss, plus zero-sum prize shaping (each prize taken is a small positive milestone,
each prize given up the mirror negative), credited to the decision that caused it.

**How progress is measured:** the per-round win rate against the training pool is *not* a progress curve,
because the opponents are learning too. Two drift-free yardsticks run every 10 rounds:
**eval vs start** (1,000 games against the frozen BC-trained bot the run began from) and a **gauntlet** against six
frozen BC-trained bots.

![League curves](../results/figures/league_v88_curves.png)

| Run | Result |
|---|---|
| v88 Grimmsnarl league | 57.7% → 59.3% → 58.8% against its own start (ckpt5, ckpt11, round 150; 1,500 games each), then flat |
| v88 Thwackey/Dipplin league | 57% → 77% against its own start over 110 rounds (first session) |
| v88 Mega Lucario league | 58% → 68% against its own start over 90 rounds |
| v86y league (Aug 14) | **25.2%** against its own start: the 70 opponents had been loaded with the wrong feature layout, so it trained against scrambled bots and got worse. Fixed with an encoder remap on every load path, plus a 16-check test |

## 4. What it cost

The leagues ran on a laptop (RTX 4060, 32 GB) and on rented vast.ai boxes (RTX 3090 / 24 GB, up to 64 cores).
Game generation is CPU-bound (the engine is a C library called once per decision), so the speed-ups that
mattered were batching the network calls across games on the GPU and keeping memory under the OS commit
limit. See [engineering.md](engineering.md).
