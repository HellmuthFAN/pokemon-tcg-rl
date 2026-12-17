<div align="center">

# ptcg-rl

### A transformer that plays the Pokémon Trading Card Game
### trained by imitation, then by PPO in a league of 88 decks

<br>

Kaggle *Pokémon TCG AI Battle* (2026) · team **Phil_Hellmuth**

<br>

<img src="assets/gifs/bot_brain_v88_vs_teal_ogerpon.gif" width="100%" alt="Inside the bot's head">

<sub><i>The final bot beating Teal Mask Ogerpon ex, one of its hardest matchups, 6 prizes to 5.<br>
Left: the game in the PTCG visualizer. Right: what the network computed at every decision, re-run from the real checkpoint.</i></sub>

</div>

<br>
<br>

<h2 align="center">Contents</h2>

<table align="center">
<tr>
<td width="50%" valign="top">
<h3><a href="#watch-it-play">▶ Watch it play</a></h3>
<sub>Two full games in the PTCG visualizer</sub>
</td>
<td width="50%" valign="top">
<h3><a href="#inside-the-bots-head">◉ Inside the bot's head</a></h3>
<sub>Value, policy and attention, move by move</sub>
</td>
</tr>
<tr>
<td valign="top">
<h3><a href="#how-it-works">⚙ How it works</a></h3>
<sub>Board → words → encoder → decoder → move</sub>
</td>
<td valign="top">
<h3><a href="#how-an-opponents-attack-reaches-the-hidden-vector">⚡ Opponent attacks → hidden vector</a></h3>
<sub>The "mini LLM" meaning tables and engine lookahead</sub>
</td>
</tr>
<tr>
<td valign="top">
<h3><a href="#training">↻ Training</a></h3>
<sub>Copy-bots → crossplay → league PPO</sub>
</td>
<td valign="top">
<h3><a href="#training-curves">〜 Training curves</a></h3>
<sub>Losses, gradients, critic quality, per model</sub>
</td>
</tr>
<tr>
<td valign="top">
<h3><a href="#results">✓ Results</a></h3>
<sub>What each change was worth, in games won</sub>
</td>
<td valign="top">
<h3><a href="#the-decks-on-the-ladder">♠ The decks on the ladder</a></h3>
<sub>What everyone else was playing</sub>
</td>
</tr>
<tr>
<td valign="top">
<h3><a href="#glossary">✎ Glossary</a></h3>
<sub>Every term used in this repo</sub>
</td>
<td valign="top">
<h3><a href="#repository-layout">▤ Repository layout</a> · <a href="#run-it">Run it</a></h3>
<sub>Where things live, and how to run them</sub>
</td>
</tr>
</table>

<br>
<br>

---

<br>

## Watch it play

The final submission (v88 transformer + rule masks, piloting **Marnie's Grimmsnarl ex**) against copy-bots
of two meta decks, recorded in the hosted PTCG visualizer.

<br>

<table>
<tr>
<th width="50%">vs Dragapult ex · win on turn 11, 6-3</th>
<th width="50%">vs Cynthia's Garchomp ex · win on turn 13, 6-2</th>
</tr>
<tr>
<td><img src="assets/gifs/visualizer_highlight_vs_dragapult.gif" alt="vs Dragapult"></td>
<td><img src="assets/gifs/visualizer_highlight_vs_garchomp.gif" alt="vs Garchomp"></td>
</tr>
<tr>
<td align="center"><h3><a href="assets/videos/final_bot_vs_dragapult_ex.mp4">▶ Full video (2:24)</a></h3></td>
<td align="center"><h3><a href="assets/videos/final_bot_vs_cynthias_garchomp_ex.mp4">▶ Full video (2:20)</a></h3></td>
</tr>
</table>

<br>

Every game is also saved as a replay you can open in the visualizer yourself:

#### [→ assets/replays/](assets/replays/)

<br>

---

<br>

## Inside the bot's head

A **real Kaggle ladder game** (episode 92287008) played by our v85 agent, re-run move by move from the
shipped checkpoint. The recomputed top move equals the logged move on **90 of 90** decisions.

<br>

<img src="assets/gifs/bot_brain_v85_ladder_92287008.gif" width="100%" alt="Ladder game brain">

<br>
<br>

| Panel | What it shows |
|---|---|
| **Value head** | The critic's estimate at every decision. The gold dot is "now". |
| **Policy head** | The top 4 legal moves by probability. `PLAYED` marks the move made; `PLAYED (rule)` marks a move forced by a rule mask, e.g. the lethal search found a win. |
| **Where the value head looks** | The `[VALUE]` token's attention over board regions. Green regions push the value up, red ones push it down. |

<br>

#### [→ Per-decision data behind both GIFs](results/data/brain/)

<br>

---

<br>

## How it works

<img src="assets/gifs/how_the_model_thinks.gif" width="100%" alt="How the model thinks">

<br>
<br>

<img src="assets/architecture.svg" width="100%" alt="Architecture">

<br>
<br>

1. **The board becomes 25 words.** Every true fact about a region (card, HP, energy, what its attacks mean,
   what it would deal and take) switches on a row of a learned table. A word is the sum of its rows.

2. **Encoder.** Two self-attention layers let every word read every other word.

3. **`[VALUE]` token.** A learned extra word reads the board through a one-way mask and gives the value,
   without touching the move path.

4. **Every legal move becomes a word**, LayerNorm'd so no move shouts louder than another.

5. **Decoder.** Each move asks the board (cross-attention), then compares itself with the other moves (self-attention).

6. **Scores → softmax → rule masks → argmax.**

<br>

#### [→ Full architecture write-up](docs/architecture.md)

<br>

---

<br>

## How an opponent's attack reaches the hidden vector

<img src="assets/gifs/opponent_attacks_to_hidden_vector.gif" width="100%" alt="Opponent attacks to hidden vector">

<br>
<br>

**A "mini LLM" layer of meaning tables.** Card and attack texts were turned once, offline, into named
features: 134 slots for each of 1,021 attacks, 103 for each of 420 cards. The model never reads text; it sees
rows like `scales_per_energy`.

**Engine lookahead.** The game engine plays attacks and abilities in a throwaway copy of the game.
13,136 measured (attacker, attack, defender) readings plus fitted formulas say what an attack does **on this board**.

**Written into each Pokémon's word:** `P_EFF_KOABLE` ("their Active would KO me"), `P_EFF_LETHAL`,
`P_IN_SNIPE`, `P_IN_ABL_KO`… The same weights with these rows zeroed lose **62.3% – 37.7%** over 1,500 games.

<br>

#### [→ Meaning tables and lookahead, in detail](docs/semantics-and-lookahead.md)

<br>

---

<br>

## Training

```
ladder replays ─► 88 copy-bots (BC) ─► crossplay PPO ─► league PPO
                                                     (learner + 87 training opponents)
```

<br>

**Imitation.** 4.34M (board, legal moves, pilot's move) pairs from strong ladder pilots, one copy-bot per deck cluster.

**Crossplay → league.** PPO-clip + exact KL, GAE, Elo-weighted matchmaking, opponents that train too,
zero-sum prize shaping.

**Measured honestly.** Every change is a head-to-head match against the previous best, and league progress
is measured against the run's own starting weights, never the drifting pool win rate.

<br>

#### [→ Training](docs/training.md) &nbsp;·&nbsp; [→ Input evolution v5 → v89](docs/input-evolution.md) &nbsp;·&nbsp; [→ Hand belief](docs/hand-belief.md) &nbsp;·&nbsp; [→ Engineering](docs/engineering.md)

<br>

---

<br>

## Training curves

Policy loss, value loss, gradient norm and explained variance, **one sheet per named model**. Only runs whose
logs can be tied to a specific model are shown. Here is the v88 Thwackey/Dipplin league:

<br>

<img src="results/figures/curves_thwackey_v88_league.png" width="100%" alt="Thwackey v88 league training curves">

<br>
<br>

Also on the curves page: the **v88 Mega Lucario league**, **Grimmsnarl v11** and **v12 crossplay**, and
**Garchomp v9** and **v10 crossplay**, each with its date, round count and measured result.

<br>

#### [→ All training curves, model by model](docs/training-curves.md)

<br>

---

<br>

## Results

<img src="results/figures/league_v88_curves.png" width="100%" alt="League curves">

<br>
<br>

<img src="results/figures/headtohead.png" width="100%" alt="Head-to-head">

<br>
<br>

| Highlight | Measured |
|---|---|
| Deck-tracking token (v81) | **58.6%** vs the previous copy-bot (1,500 games) |
| Engine lookahead (v86 – v88) | worth **+12 points** for the same weights |
| v88 Grimmsnarl league | **59.3%** vs its own start (1,500 games) |
| v88 Thwackey league | **57% → 77%** vs its own start over 110 rounds |
| A bug worth catching | a 98% "win rate" that was really opponents loaded with the wrong feature layout |

<br>

#### [→ What moved the needle, and what didn't](docs/lessons.md)

<sub>Every figure regenerates from <a href="results/data/">results/data/</a> with <code>python results/make_figures.py</code>.</sub>

<br>

---

<br>

## The decks on the ladder

<img src="results/figures/meta_top_decks.png" width="100%" alt="Most-played decks">

<br>
<br>

306k ladder sides over 32 days, classified by deck. **Marnie's Grimmsnarl ex, our deck, was the most-played
deck on the ladder.**

<br>

#### [→ Full deck tables, and how they shaped the training pool](docs/meta.md)

<br>

---

<br>

## Glossary

The terms you'll meet most often:

<br>

| Term | Meaning |
|---|---|
| **Copy-bot (BC)** | A model trained to copy the moves strong ladder pilots made with one deck. |
| **Word / token** | One vector the transformer reads: 25 for the board, one per legal move. |
| **`[VALUE]` token** | A learned extra word that reads the board and feeds the value head. |
| **Value head / critic** | Predicts how good the position is for us (positive = winning). |
| **Policy head** | One score per legal move; softmax turns scores into probabilities. |
| **Lookahead** | Playing a move in a throwaway copy of the game and recording what changed. |
| **Crossplay / league** | PPO against other decks' copy-bots; in a league those opponents train too. |
| **Head-to-head** | Two models play 500 – 1,500 games, top move only, seats alternating. |
| **Eval vs start** | The learner against a frozen copy of its own starting weights. |
| **Explained variance** | How much of the game's outcome the critic explains (1 = perfect). |

<br>

#### [→ Full glossary](docs/glossary.md)

<br>

---

<br>

## Repository layout

```
├── docs/                      architecture · semantics & lookahead · training · training curves
│                              input evolution · engineering · hand belief · meta · lessons · glossary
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
├── results/                   data/ · data/brain/ · data/training_curves/ · make_figures.py · figures/
└── assets/                    gifs/ · videos/ · replays/ · architecture.svg
```

<br>

---

<br>

## Run it

Not included: the competition's game engine (`cg/`, from the Kaggle starter kit), model weights, and ladder
data. Weights and the exact Kaggle bundles are kept outside the repo.

<br>

```bash
pip install -r requirements.txt
export PYTHONPATH=src:/path/to/kaggle_bundle      # the folder holding cg/
```

**Prove `src/` plays exactly like the shipped submission** (encoder, decoder, logits, moves):

```bash
PTCG_AGENT_DIR=/path/to/kaggle_bundle PTCG_DATA_DIR=/path/to/data python -m ptcg_rl.tools.parity_check
```

**Play the final bot against any v88 copy-bot** and save a replay for the visualizer:

```bash
python src/ptcg_rl/tools/arena.py dragapult_ex_main
```

**Record a replay playing in the hosted visualizer** to MP4:

```bash
python src/ptcg_rl/tools/record_viewer.py replay.json out.mp4 speed1
```

<br>

---

<br>

## Team and credits

Team Phil_Hellmuth: HellmuthFAN, Krishna18Vk, Ajain2036, kags1511.

<sub>Pokémon card names, art and game data © Pokémon / Nintendo / Creatures / GAME FREAK, used under the
competition's rules. The GIFs and videos show card art from the competition visualizer and must be
regenerated without art if this repository is ever made public. The MIT license covers our code only.</sub>
