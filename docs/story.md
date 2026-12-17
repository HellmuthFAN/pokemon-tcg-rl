#### [← Back to README](../README.md) &nbsp;·&nbsp; [Glossary →](glossary.md)

<br>

# How we built it

This is the story of the bot, in the order it happened: what we tried, what broke, and what we kept.

<br>

<img src="../results/figures/story_timeline.png" width="100%" alt="The eight chapters of the project">

<br>
<br>

---

<br>

## Where it trained, and what inspired it

We trained on **a laptop with an RTX 4060**, on **rented GPUs from vast.ai** (RTX 3090 boxes with up to 64 CPU
cores, for the long league runs), and on Kaggle notebooks at the very start.

We didn't invent the training recipe from scratch. We borrowed from the big game-playing systems and tuned
the numbers for a card game:

| Idea | Inspired by | What we used |
|---|---|---|
| One network with a **policy head** and a **value head**, improved by playing itself | DeepMind's **AlphaZero** | the same two-headed transformer from day one |
| **PPO with GAE / TD(λ)** over long games | OpenAI Five (**Dota 2**) | discount γ 0.995, λ 0.95 – 0.98 |
| **Annealing** the learning rate and exploration over a run | OpenAI Five (**Dota 2**) | learning rate 5e-5 → 1e-5, entropy bonus 0.01 → 0.001 |
| Keeping each update small with a **KL penalty**, and watching the **approximate KL** every update | PPO / OpenAI Five | KL coefficient 0.2; a healthy run sits at approx-KL ≈ 0.01 – 0.02 |
| A **league** of opponents that also learn, with past versions kept around | DeepMind's **AlphaStar** | Elo-weighted matchmaking, opponents retrained every 25 rounds, snapshots of our own bot added to the pool |

<br>

---

<br>

## Before chapter 1 · the Kaggle starter notebook

Kaggle shipped a sample notebook: an AlphaZero-style bot (a small transformer with a policy and a value head,
plus MCTS) that plays one deck against itself. Our very first runs were that notebook, stretched:

- self-play over a **pool of real decks** weighted by how often they were played, instead of one mirror;
- an estimator that **fills in the opponent's hidden cards** from real decklists, so the search had something realistic to search;
- **warm-start and resume**, so a 24-hour run could survive Kaggle's 12-hour notebook limit.

It taught us how the engine and Kaggle's notebooks work, and gave us our first trained models.

<br>

**[⌨ Code from this chapter →](../history/00_kaggle_start/)**

<br>

---

<br>

## 1 · The Abra deck, and our first self-play

We started with the most basic thing that could work. We pulled the **Abra / Alakazam deck**, because it had
plenty of games from strong players, shortlisted its replays from Kaggle, and built a **BC-trained bot** (behaviour
cloning: learn to pick the move the human picked).

Then we let it **play against itself** to improve.

What we learned: the BC-trained bot was a real starting point, but self-play only polished what it already did.
After three PPO runs the move-scoring head had changed a lot, yet only **140 of 22,000** card-feature rows had
moved. Playing only its own deck, it never had a reason to learn about anyone else's cards.

One thing from this chapter lasted: the Abra PPO trainer (with static card features on every Pokémon) became the
template that the later Garchomp self-play and crossplay trainers were generated from.

<br>

**[⌨ Code from this chapter →](../history/01_abra_selfplay/)**

<br>

---

<br>

## 2 · Hop's deck, same recipe

We repeated it with **Hop's Snorlax / Trevenant**: BC-trained bot from the replays, then self-play (with tree search
on top at this stage).

The bot developed a personality: very aggressive. It started attacking on turn 2 and never skipped an attack
it could make. But when we compared its games with a teammate's bot, a third of its losses came from
**throwing away a lead of 2+ prizes**, and a fifth from **running out of cards**. It could hit, but it couldn't
plan.

<br>

**[⌨ Code from this chapter →](../history/02_hops_selfplay/)**

<br>

---

<br>

## 3 · Self-play was overfitting, so we switched to crossplay

The numbers made it obvious. A Garchomp bot trained by self-play went from 63% to 80% **against its own
starting point**, and then did *worse* against the real meta than the plain BC-trained bot it started from:

<br>

<img src="../results/figures/story_selfplay_vs_crossplay.png" width="100%" alt="Self-play overfit vs crossplay">

<br>
<br>

It had only ever met itself. So we switched to **crossplay**: we BC-trained bots for **the top decks of the
best ladder players**, then trained our bot against all of them. The crossplay Garchomp beat five meta decks
between 61% and 90%, and it was far less overfitted.

<br>

**[⌨ Code from this chapter →](../history/03_crossplay/)**

<br>

---

<br>

## 4 · Our encoder and decoder were blind, so we gave them features

The next wall was what the network could **see**. Our encoder only knew card IDs and HP; our decoder only knew
a move's card. It couldn't tell that an attack scales with energy, what was left in our deck, or that the
opponent's Active was about to knock us out.

So we started adding every relevant feature, on both sides of the model:
**[the encoder / decoder architecture](architecture.md)**.

- **Static card facts** on every Pokémon: stage, ex, weakness, retreat, attack costs.
- **Card meanings**: every attack and ability turned into named features once, offline, by an LLM
  (**[how](semantics-and-lookahead.md)**).
- **A deck tracker**: what's left in our deck and which cards must be prized. It won **58.6%** against the previous best.
- **Lookahead**: the game engine plays a move in a copy of the game, and the result is written into the input.
  It's worth **+12 points** of win rate on its own.

<br>

<img src="../assets/gifs/how_the_model_thinks.gif" width="100%" alt="How the model thinks">

<br>
<br>

<img src="../assets/gifs/opponent_attacks_to_hidden_vector.gif" width="100%" alt="Opponent attacks to hidden vector">

<br>
<br>

The bot improved again.

<br>

**[⌨ Code from this chapter →](../history/04_features/)**

<br>

---

<br>

## 5 · Tweaks: attention layers, d_model, coefficients

Then came a long stretch of experiments, each one tested by playing hundreds of games against the previous best:

- **Attention layers.** A learned `[VALUE]` token that reads the board, and self-attention between candidate
  moves so they can compare themselves. That one mattered: switching it off later cost 36 points of win rate.
- **Model size.** We swept d_model 32 / 64 / 128 on the Abra BC-trained bot (64 and 128 within half a point of each
  other; the final model uses 128). Wider feed-forward layers, more layers and dropout went **7 for 7 ties**:
  size was never the bottleneck.
- **Coefficients.** Logit scale, value-loss weight, label smoothing, learning rate, entropy, KL anchor,
  rollout temperature. Some helped (a KL anchor plus a lower rollout temperature stopped PPO from wrecking
  the BC-trained bot: without them it dropped from 78% to 56%), and some hurt (a sharper logit scale imitated better
  and *lost* 2 to 1).

The bot got better with some changes and worse with others, so we kept the winners and moved on.

<br>

<img src="../results/figures/headtohead.png" width="100%" alt="Head-to-head results of each change">

<br>
<br>

**[→ Every version, v5 to v89, and what it was worth](input-evolution.md)**

<br>

**[⌨ Code from this chapter →](../history/05_tweaks/)**

<br>

---

<br>

## 6 · History: giving the bot a memory (it didn't work)

We tried to give the bot **memory of the game**: what the opponent had played, what attacked last turn, so it
could remember instead of only seeing the current board.

It never paid off:

- The first version was simply **weaker** (5% against the version without it).
- The second scored **86% imitation accuracy and won 1% of its games**: the training data accidentally
  contained the answer, so the bot learned to read the answer instead of the board.
- The safe version, history as small flags on each Pokémon, was **no stronger** (47.4%).

We kept the lesson rather than the feature: imitation accuracy is not playing strength.

<br>

**[⌨ Code from this chapter →](../history/06_history_memory/)**

<br>

---

<br>

## 7 · The league: the biggest step

The best addition to the bot was **league crossplay**:

1. Our bot plays round after round of games against the BC-trained bots of the meta decks, plus copies of itself.
2. Every opponent gets an **Elo rating** from those results.
3. The opponents **train too**, every 25 rounds, and snapshots of our own bot join the pool.
4. **Elo decides the schedule**: the higher an opponent's Elo (the more it beats us), the more games we play
   against it, with a floor so easy decks never disappear.

<br>

<img src="../results/figures/league_v88_curves.png" width="100%" alt="League curves">

<br>
<br>

The final Grimmsnarl league reached **59.3%** against its own starting point; the Thwackey league went from
**57% to 77%**. The per-round win rate against the pool (blue) doesn't climb, because the opponents keep getting
better too. The orange dots, games against the bot's own starting weights, are the real progress.

**[→ Training curves for each model](training-curves.md)**

The long league runs needed more than a laptop. We moved game collection onto the GPU: worker processes play
the games and a single GPU thread answers all their move requests in batches. That made 2,000 games run about
2.2× faster, and it let the league run on rented vast.ai boxes.

<br>

**[⌨ Code from this chapter →](../history/07_league/)**

<br>

---

<br>

## 8 · The final bot: heuristics and a search that finishes games

Last, we watched where the bot still failed and patched exactly those spots with **heuristics**: no
over-attaching energy, put damage counters where they matter, no Froslass damage that knocks out our own
Pokémon, and so on. On top of that, a **search** plays candidate lines in a copy of the game, and when one wins
*this turn*, the bot plays it.

That's the final bot: **Marnie's Grimmsnarl ex, v88, with the fixed heuristics**.

<br>

<img src="../assets/gifs/bot_brain_v88_vs_teal_ogerpon.gif" width="100%" alt="The final bot">

<br>
<br>

<table>
<tr>
<td><img src="../assets/gifs/visualizer_highlight_vs_dragapult.gif" alt="vs Dragapult"></td>
<td><img src="../assets/gifs/visualizer_highlight_vs_garchomp.gif" alt="vs Garchomp"></td>
</tr>
<tr>
<td align="center"><h3><a href="../assets/videos/final_bot_vs_dragapult_ex.mp4">▶ vs Dragapult ex</a></h3></td>
<td align="center"><h3><a href="../assets/videos/final_bot_vs_cynthias_garchomp_ex.mp4">▶ vs Cynthia's Garchomp ex</a></h3></td>
</tr>
</table>

<br>

<br>

---

<br>

## Side quests

Not everything we built ended up in the final bot:

- **A search version of the final bot.** The same v88 network used as the guide inside a Monte-Carlo tree
  search over several guesses of the hidden cards, with a time bank for Kaggle's 600-second limit. With the
  network this confident, the tree mostly re-confirmed its first choice, so the heuristic version stayed our main bot.
- **A hand-written Nidoking bot.** No neural network at all, only scored rules. It beat 11 of 14 meta decks
  82–97% of the time and lost to Grimmsnarl 98% of the time: the deck was simply too slow.
- **A better critic from Monte-Carlo rollouts.** The idea: replay positions many times to the end and train the
  value head on the outcomes. We fixed 16 bugs in the labelling code; the run was set up for a rented box, and
  that code isn't part of this repo.

<br>

**[⌨ Code from this chapter →](../history/08_final/)**

<br>

**[→ What moved the needle, and what didn't](lessons.md)**
