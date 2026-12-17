<div align="center">

# ptcg-rl

### A transformer that plays the Pokémon Trading Card Game
### trained by imitation, then by PPO in a league of 88 decks

<br>

Kaggle *Pokémon TCG AI Battle* (2026) · team **Phil_Hellmuth**

<br>

<img src="assets/gifs/bot_brain_v88_vs_mewtwo.gif" width="100%" alt="Inside the bot's head">

<sub><i>The final bot beating Team Rocket's Mewtwo ex, one of the most-played decks on the ladder, on turn 9, taking all 6 prizes to 4.<br>
Left: the game in the PTCG visualizer. Right: what the network computed at every decision, re-run from the real checkpoint.</i></sub>

</div>

<br>
<br>

<h2 align="center">Contents</h2>

<table align="center">
<tr>
<td colspan="2" align="center" valign="top">
<h3><a href="#how-we-built-it">★ How we built it</a></h3>
<sub>From a basic Abra deck and self-play to a league-trained bot, in eight chapters</sub>
</td>
</tr>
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
<sub>BC-trained bots → crossplay → league PPO</sub>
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
<tr>
<td colspan="2" align="center" valign="top">
<h3><a href="#the-team-and-how-it-ended">♥ The team, and how it ended</a></h3>
<sub>Who did what, what it cost, and the disqualification</sub>
</td>
</tr>
</table>

<br>
<br>

---

<br>

## How we built it

<img src="results/figures/story_timeline.png" width="100%" alt="The eight chapters of the project">

<br>
<br>

**1 · The Abra deck.** We started with the most basic deck that had plenty of strong players' games, trained a
BC-trained bot on the replays we shortlisted from Kaggle, and let it play itself.

**2 · Hop's deck.** Same recipe with Hop's Snorlax. Very aggressive, but it threw away leads and ran out of cards.

**3 · Crossplay.** Self-play was overfitting: the bot only ever met itself. We switched to training against
BC-trained bots of the top decks of the best ladder players, and it got much better and far less overfitted.

**4 · Features.** Our encoder and decoder were nearly blind, so we added everything relevant: card meanings,
a deck tracker, engine lookahead (**[the encoder / decoder architecture](docs/architecture.md)**).
Riyan came up with the card semantics and the encoder / decoder tokens.

**5 · Tweaks.** Attention layers, d_model, and a long list of coefficients. Some helped, some hurt; we kept the winners.

**6 · History.** We tried giving the bot a memory of what the opponent had played. It didn't work.

**7 · League crossplay.** The biggest step, and Arihan's idea, when we were hard stuck: round after round
against the meta, with Elo ratings for every opponent, opponents that train too, and more games against
whoever beats us. It kept the value function in good shape.

**8 · The final bot.** Heuristics where the bot still failed, and a search that finds the move that ends the
game, both thought up by Krishna: **Marnie's Grimmsnarl ex, v88, with fixed heuristics**.

**Where we failed: MCTS.** Tree search, rollouts and more never beat the plain policy, because our value
function wasn't good enough to guide a search.

<br>

<table>
<tr>
<td width="50%" valign="top">

**Trained on**

- a laptop with an **RTX 4060**
- a GPU Arnav borrowed from his college
- rented **vast.ai** GPUs (RTX 3090, up to 64 cores) for the long league runs
- Kaggle notebooks, at the very start

**It cost** about $30 of vast.ai, our Claude Pro limits (gone within 2–3 days at the start T_T), and one
week of Claude Max borrowed from a friend.

</td>
<td width="50%" valign="top">

**Inspired by**

- DeepMind's **AlphaZero**: policy + value network, self-play
- OpenAI Five (**Dota 2**): TD(λ) / GAE, learning-rate and entropy annealing, KL-controlled PPO
- DeepMind's **AlphaStar**: a league of opponents that keep learning

</td>
</tr>
</table>

<br>

#### [→ Read the full story, chapter by chapter](docs/story.md) &nbsp;·&nbsp; [⌨ The code behind each chapter](history/)

<br>

---

<br>

## Watch it play

The final submission (v88 transformer + rule masks, piloting **Marnie's Grimmsnarl ex**) against BC-trained bots
of two meta decks, recorded in the hosted PTCG visualizer.

<br>

### vs Dragapult ex · win on turn 11, 6-3

https://github.com/user-attachments/assets/e6edbc42-9405-4ac1-aa0d-b0228150dcd2

<br>

### vs Cynthia's Garchomp ex · win on turn 13, 6-2

https://github.com/user-attachments/assets/fa468f66-ead5-42cb-a17e-cc00c3040219

<br>

<sub>Can't play them here? Download the MP4s from <a href="assets/videos/">assets/videos/</a>.</sub>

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
ladder replays ─► 88 BC-trained bots ─► crossplay PPO ─► league PPO
                                                     (learner + 87 training opponents)
```

<br>

**Imitation.** 4.34M (board, legal moves, pilot's move) pairs from strong ladder pilots, one BC-trained bot per deck cluster.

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
| Deck-tracking token (v81) | **58.6%** vs the previous BC-trained bot (1,500 games) |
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
| **BC-trained bot** | A model trained to copy the moves strong ladder pilots made with one deck. |
| **Word / token** | One vector the transformer reads: 25 for the board, one per legal move. |
| **`[VALUE]` token** | A learned extra word that reads the board and feeds the value head. |
| **Value head / critic** | Predicts how good the position is for us (positive = winning). |
| **Policy head** | One score per legal move; softmax turns scores into probabilities. |
| **Lookahead** | Playing a move in a throwaway copy of the game and recording what changed. |
| **Crossplay / league** | PPO against other decks' BC-trained bots; in a league those opponents train too. |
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
├── docs/                      story · architecture · semantics & lookahead · training · training curves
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
├── history/                   the training scripts behind each chapter of the story (Jun 16 – Aug 20, verbatim)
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

**Play the final bot against any v88 BC-trained bot** and save a replay for the visualizer:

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

## The team, and how it ended

We were four: **Riyan, Krishna, Arnav and Arihan**, team Phil_Hellmuth
(GitHub / Kaggle: HellmuthFAN, Krishna18Vk, Ajain2036, kags1511).

<br>

<table>
<tr>
<td width="25%" valign="top" align="center"><h3>Riyan</h3><sub>The card semantics and the encoder / decoder tokens (and a lot more than that, btw)</sub></td>
<td width="25%" valign="top" align="center"><h3>Krishna</h3><sub>The heuristics and the search, thought up entirely on his own</sub></td>
<td width="25%" valign="top" align="center"><h3>Arnav</h3><sub>All the training and the parameters. We depended on him; he even borrowed a GPU from his college</sub></td>
<td width="25%" valign="top" align="center"><h3>Arihan</h3><sub>The league, when we were hard stuck. (His only contribution, some of us would say ;))</sub></td>
</tr>
</table>

<br>

**Everybody did everything.** The boxes above are just for fun (I (Riyan) have to ragebait the team at
this point). We all worked very hard till the end to get our submission in, missing classes and all, and sleeping like
2–3 hours a night for the last 15 days or so. Sad it had to end this way T_T

None of us knew deep RL, and none of us knew deep learning to this depth
either, but we still pulled it off in the end, so don't judge too hard.

<sub>PS from Riyan: managing the team was very hard ;)</sub>

<br>

**How it ended.** We got disqualified. We had another account we used for testing, and Kaggle allows one
account per person; we honestly didn't know that was a rule. For reference, Kaggle let our bot run on the
ladder for 2 days, and it was in the top 30. But it's fine.

So many sleepless nights, and in the end we had to face the consequences. Still, we had so much fun, and we
don't regret taking part (we obviously regret getting DQ'd). We learnt a lot, and maybe next time there's a
good competition we'll do well, and not get disqualified, obviously.

#### [→ The full story, with what we'd do differently](docs/story.md#what-wed-do-differently)

<br>

<sub>Pokémon card names, art and game data © Pokémon / Nintendo / Creatures / GAME FREAK, used under the
competition's rules. The GIFs and videos show card art from the competition visualizer and must be
regenerated without art if this repository is ever made public. The MIT license covers our code only.</sub>
