<div align="center">

# ptcg-rl

**A transformer that plays the Pokémon Trading Card Game,
trained by imitation, then by PPO in a league of 88 decks.**

Kaggle *Pokémon TCG AI Battle* (2026) · team **Phil_Hellmuth**: rank **#3,045 → #155** of 6,568

![Inside the bot's head](assets/gifs/bot_brain_v88_vs_teal_ogerpon.gif)

*The final bot beating Teal Mask Ogerpon ex, one of its hardest matchups, 6 prizes to 5.
Left: the game in the PTCG visualizer. Right: what the network computed at every decision.
Every number is re-run from the real checkpoint.*

</div>

---

## Contents

- [Watch it play](#watch-it-play)
- [Inside the bot's head](#inside-the-bots-head)
- [How it works](#how-it-works)
- [How an opponent's attack reaches the hidden vector](#how-an-opponents-attack-reaches-the-hidden-vector)
- [Training](#training)
- [Results](#results)
- [The decks on the leaderboard](#the-decks-on-the-leaderboard)
- [Repository layout](#repository-layout)
- [Run it](#run-it)

## Watch it play

Full games of the final submission (v88 transformer + rule masks, Marnie's Grimmsnarl ex) against copy-bots
of two meta decks, recorded in the hosted PTCG visualizer.

| vs Dragapult ex: win on turn 11, 6-3 | vs Cynthia's Garchomp ex: win on turn 13, 6-2 |
|---|---|
| ![vs Dragapult](assets/gifs/visualizer_highlight_vs_dragapult.gif) | ![vs Garchomp](assets/gifs/visualizer_highlight_vs_garchomp.gif) |
| ▶ [full video (2:24)](assets/videos/final_bot_vs_dragapult_ex.mp4) | ▶ [full video (2:20)](assets/videos/final_bot_vs_cynthias_garchomp_ex.mp4) |

The raw replays are in [`assets/replays/`](assets/replays/). Open any of them in the PTCG visualizer to step through the game.

## Inside the bot's head

The second brain GIF is a **real Kaggle ladder game** (episode 92287008) played by our v85 agent, re-run move
by move from the shipped checkpoint. The recomputed top move equals the logged move on **90 / 90**
decisions.

![Ladder game brain](assets/gifs/bot_brain_v85_ladder_92287008.gif)

- **Value head:** the critic's estimate at every decision; the gold dot is "now".
- **Policy head:** the top 4 legal moves by probability. `PLAYED` marks the move made; `PLAYED (rule)` marks a
  move forced by a rule mask (e.g. the lethal search found a win).
- **Where the value head looks:** the `[VALUE]` token's attention over board regions. Green regions push the
  value up, red push it down (grad × input).

Per-decision data: [`results/data/brain/`](results/data/brain/).

## How it works

![How the model thinks](assets/gifs/how_the_model_thinks.gif)

![Architecture](assets/architecture.svg)

1. **The board becomes 25 words.** Every true fact about a region (card, HP, energy, what its attacks mean,
   what it would deal and take) switches on a row of a learned table; a word is the sum of its rows.
2. **Encoder:** two self-attention layers let every word read every other.
3. **`[VALUE]` token:** a learned extra word reads the board through a one-way mask, giving the value
   without touching the move path.
4. **Every legal move becomes a word**, LayerNorm'd so no move shouts louder than another.
5. **Decoder:** each move asks the board (cross-attention), then compares with the other moves (self-attention).
6. **Scores → softmax → rule masks → argmax.**

Details: [docs/architecture.md](docs/architecture.md).

## How an opponent's attack reaches the hidden vector

![Opponent attacks to hidden vector](assets/gifs/opponent_attacks_to_hidden_vector.gif)

- **A "mini LLM" layer of meaning tables:** card and attack texts were turned once, offline, into named
  features (134 slots for each of 1,021 attacks, 103 for each of 420 cards). The model never reads text; it
  sees rows like `scales_per_energy`.
- **Engine lookahead:** the game engine plays attacks and abilities in a throwaway copy of the game. 13,136
  measured (attacker, attack, defender) readings plus fitted formulas say what an attack does **on this
  board**.
- Both are written into each Pokémon's word: `P_EFF_KOABLE` ("their Active would KO me"), `P_EFF_LETHAL`,
  `P_IN_SNIPE`, `P_IN_ABL_KO`… The same weights with these rows zeroed lose **62.3% - 37.7%**
  (1,500 games).

Details: [docs/semantics-and-lookahead.md](docs/semantics-and-lookahead.md).

## Training

```
ladder replays ─► 88 copy-bots (BC) ─► crossplay PPO ─► league PPO
                                                     (learner + 87 training opponents)
```

- **Imitation:** 4.34M (board, legal moves, pilot's move) pairs from ladder pilots rated ≥1100, one copy-bot
  per deck cluster.
- **Crossplay → league:** PPO-clip + exact-KL, GAE, Elo-weighted matchmaking, opponents that train too,
  zero-sum prize shaping.
- **Measured honestly:** every change is a head-to-head match against the previous best, and league progress
  is "eval vs its own starting weights", never the drifting pool win rate.

Details: [docs/training.md](docs/training.md) · [docs/input-evolution.md](docs/input-evolution.md) ·
[docs/hand-belief.md](docs/hand-belief.md) · [docs/engineering.md](docs/engineering.md)

## Results

![Leaderboard](results/figures/leaderboard_climb.png)

![League curves](results/figures/league_v88_curves.png)

![Head-to-head](results/figures/headtohead.png)

| Highlight | |
|---|---|
| Deck-tracking token (v81) | **58.6%** vs the previous copy-bot (1,500 games) |
| Engine lookahead (v86-v88) | worth **+12 points** for the same weights |
| v88 Grimmsnarl league | **59.3%** vs its own start (1,500 games) |
| v88 Thwackey league | **57% → 77%** vs its own start over 110 rounds |
| A bug we're proud of catching | a 98% "win rate" that was really opponents loaded with the wrong feature layout |

What moved the needle and what didn't: [docs/lessons.md](docs/lessons.md). Every figure regenerates from
[`results/data/`](results/data/) with `python results/make_figures.py`.

## The decks on the leaderboard

![Most-played decks](results/figures/meta_top_decks.png)

306k ladder sides over 32 days, classified by deck. Marnie's Grimmsnarl ex, our deck, was the most-played
deck on the ladder. Full tables for both windows, and how the scans shaped the training pool:
[docs/meta.md](docs/meta.md).

## Repository layout

```
├── docs/                      architecture · semantics & lookahead · training · input evolution
│                              engineering · hand belief · meta (decks) · lessons
├── src/ptcg_rl/
│   ├── model.py               the transformer, [VALUE] token, ReZero decoder (v88)
│   ├── encoding/              layout.py (board + move words, TurnMemory, DeckTracker), eff_damage.py, assets/
│   ├── rl/                    train_league.py (full trainer) · ppo.py · league.py (readable excerpts) · config/
│   ├── bc/                    extract.py · train.py
│   ├── belief/                deck_completer.py (June GRU deck estimator)
│   ├── agent.py               inference: argmax + rule masks (the final submission)
│   ├── heuristics.py          the rule masks
│   └── tools/                 parity_check · arena · instrument_game · recompute_ladder
│                              build_brain_gif · explainer_gifs · record_viewer · eff_damage_harvest
├── results/                   data/*.csv · data/brain/*.json · make_figures.py · figures/*.png
└── assets/                    gifs/ · videos/ · replays/ · architecture.svg
```

## Run it

Not included: the competition's game engine (`cg/`, from the Kaggle starter kit), model weights, and ladder
data. Weights and the exact Kaggle bundles are kept outside the repo.

```bash
pip install -r requirements.txt
export PYTHONPATH=src:/path/to/kaggle_bundle      # the folder holding cg/

# prove src/ plays exactly like the shipped submission (encoder, decoder, logits, moves)
PTCG_AGENT_DIR=/path/to/kaggle_bundle PTCG_DATA_DIR=/path/to/data python -m ptcg_rl.tools.parity_check

# play the final bot against any v88 copy-bot and save a replay for the visualizer
python src/ptcg_rl/tools/arena.py dragapult_ex_main

# record a replay playing in the hosted visualizer to MP4
python src/ptcg_rl/tools/record_viewer.py replay.json out.mp4 speed1
```

## Team and credits

Team Phil_Hellmuth: HellmuthFAN, Krishna18Vk, Ajain2036, kags1511.

Pokémon card names, art and game data © Pokémon / Nintendo / Creatures / GAME FREAK, used under the
competition's rules. The GIFs and videos show card art from the competition visualizer and must be
regenerated without art if this repository is ever made public. The MIT license covers our code only.
