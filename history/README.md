#### [← Back to README](../README.md) &nbsp;·&nbsp; [The story →](../docs/story.md)

<br>

# Training history: the code behind each chapter

The scripts we actually trained with between **June 16 and August 20, 2026**, grouped by the chapter of [the story](../docs/story.md) they belong to. They are copied **verbatim**, with their own comments, so you can read exactly what each step did. Many were written for a specific machine (Kaggle notebook, the RTX 4060 laptop, a vast.ai box) and expect the competition engine and data next to them.

The final, cleaned-up versions of the model, features and league trainer live in [`src/ptcg_rl/`](../src/ptcg_rl/).

<br>

---

<br>

## Before chapter 1 · the Kaggle starter notebook

| File | Date | What it is |
|---|---|---|
| [`deck_pool_training.py`](00_kaggle_start/deck_pool_training.py) | Jun 19 | Our first change to Kaggle's AlphaZero sample: self-play across a pool of real decks instead of one mirror. |
| [`kaggle_train_v3_10h.py`](00_kaggle_start/kaggle_train_v3_10h.py) | Jun 23 | The first long runs on Kaggle notebooks: real decks weighted by play-rate, an opponent deck estimator for MCTS, warm-start/resume across the 12-hour commit cap. |

<br>

---

<br>

## 1 · The Abra deck, and our first self-play

**[→ This chapter in the story](../docs/story.md#1--the-abra-deck-and-our-first-self-play)**

| File | Date | What it is |
|---|---|---|
| [`bc_train_alakazam.py`](01_abra_selfplay/bc_train_alakazam.py) | Jul 06 | BC training on the Abra / Alakazam side of shortlisted ladder games, with a d_model sweep of 32 / 64 / 128. |
| [`train_pimc.py`](01_abra_selfplay/train_pimc.py) | Jul 09 | AlphaZero-style self-play on the Abra deck: a policy + value network, MCTS over determinized worlds of the hidden cards. |
| [`alakazam_ppo_v3.py`](01_abra_selfplay/alakazam_ppo_v3.py) | Jul 16 | PPO self-play on the Abra deck with static card features on every Pokémon. This trainer became the template the later Garchomp trainers were generated from. |

<br>

---

<br>

## 2 · Hop's deck, same recipe

**[→ This chapter in the story](../docs/story.md#2--hops-deck-same-recipe)**

| File | Date | What it is |
|---|---|---|
| [`hops_bc_extract.py`](02_hops_selfplay/hops_bc_extract.py) | Jun 26 | Extract the Hop's Snorlax side of every replay into BC training pairs. |
| [`hops_bc_train.py`](02_hops_selfplay/hops_bc_train.py) | Jun 26 | BC head start for Hop's Snorlax (policy only). |
| [`hops_selfplay.py`](02_hops_selfplay/hops_selfplay.py) | Jun 27 | Hop's Snorlax mirror self-play with MCTS, exploration and anti-overtraining fixes; trained on Kaggle notebooks. |
| [`alphazero.py`](02_hops_selfplay/alphazero.py) | Jun 30 | The AlphaZero-style trainer with the GRU deck estimator feeding determinized MCTS worlds. |

<br>

---

<br>

## 3 · Self-play was overfitting, so we switched to crossplay

**[→ This chapter in the story](../docs/story.md#3--self-play-was-overfitting-so-we-switched-to-crossplay)**

| File | Date | What it is |
|---|---|---|
| [`bc_july_extract.py`](03_crossplay/bc_july_extract.py) | Jul 21 | Pull BC pairs for each top deck from the July ladder dumps, keeping only strong pilots' games. |
| [`bc_train_deck.py`](03_crossplay/bc_train_deck.py) | Jul 24 | Per-deck BC trainer: one BC-trained bot per meta deck (policy cross-entropy + value head). |
| [`garchomp_selfplay.py`](03_crossplay/garchomp_selfplay.py) | Jul 21 | Garchomp self-play PPO (3,679 rounds): improved against itself, got worse against the meta. |
| [`garchomp_crossplay.py`](03_crossplay/garchomp_crossplay.py) | Jul 21 | Garchomp crossplay PPO against the BC-trained meta pool: the run behind gxp_1705 (61-90% vs five meta decks). |
| [`shaymin_v1_crossplay.py`](03_crossplay/shaymin_v1_crossplay.py) | Jul 22 | The same crossplay recipe on Shaymin; it never beat its own BC start, so it was dropped. |

<br>

---

<br>

## 4 · Our encoder and decoder were blind, so we gave them features

**[→ This chapter in the story](../docs/story.md#4--our-encoder-and-decoder-were-blind-so-we-gave-them-features)**

| File | Date | What it is |
|---|---|---|
| [`grimmsnarl_v11_crossplay.py`](04_features/grimmsnarl_v11_crossplay.py) | Aug 01 | Move (action) features: what Supporters and Trainers do, distinguishable targets. 90.4% vs the Garchomp BC-trained bot. |
| [`bc_common_v75.py`](04_features/bc_common_v75.py) | Aug 05 | The v75 feature layout: 173 static card features per Pokémon, card and attack meaning slots. |
| [`bc_extract_clusters_v75.py`](04_features/bc_extract_clusters_v75.py) | Aug 04 | BC extraction per deck cluster (70 clusters). |
| [`bc_train_deck_v75.py`](04_features/bc_train_deck_v75.py) | Aug 04 | BC trainer for the v75 layout. |
| [`bc_train_v81.py`](04_features/bc_train_v81.py) | Aug 09 | BC trainer for v81: the deck-tracking token (58.6% vs the previous best). |
| [`grimmsnarl_v81_crossplay.py`](04_features/grimmsnarl_v81_crossplay.py) | Aug 09 | Crossplay trainer with the v81 deck token. |
| [`grimmsnarl_v86x_crossplay.py`](04_features/grimmsnarl_v86x_crossplay.py) | Aug 16 | The v86x/v88 layout module: engine lookahead and effective-damage slots (+12 points). |

<br>

---

<br>

## 5 · Tweaks: attention layers, d_model, coefficients

**[→ This chapter in the story](../docs/story.md#5--tweaks-attention-layers-d_model-coefficients)**

| File | Date | What it is |
|---|---|---|
| [`garchomp_v5_crossplay.py`](05_tweaks/garchomp_v5_crossplay.py) | Jul 25 | Decoder rework plus logit-scale / value-coefficient / label-smoothing sweeps. |
| [`garchomp_v9_crossplay.py`](05_tweaks/garchomp_v9_crossplay.py) | Jul 27 | Added the [VALUE] token and gated decoder self-attention. 84.2% vs 4 meta BC-trained bots. |
| [`garchomp_v10_crossplay.py`](05_tweaks/garchomp_v10_crossplay.py) | Jul 29 | Opponents that train too, and a growing pool of frozen snapshots of our own bot. |
| [`grimmsnarl_v75_crossplay.py`](05_tweaks/grimmsnarl_v75_crossplay.py) | Aug 07 | Grimmsnarl crossplay where we added the KL anchor and rollout temperature that stopped PPO from wrecking the BC start. |
| [`grimmsnarl_v75_crossplay_par.py`](05_tweaks/grimmsnarl_v75_crossplay_par.py) | Aug 07 | The parallel game generator for it (254 s -> 31 s per round). |
| [`grimmsnarl_v82forkFFN512_crossplay.py`](05_tweaks/grimmsnarl_v82forkFFN512_crossplay.py) | Aug 10 | Wider feed-forward layers (512): tied. |
| [`grimmsnarl_v82forkBIGGER_crossplay.py`](05_tweaks/grimmsnarl_v82forkBIGGER_crossplay.py) | Aug 10 | Bigger model, 6 encoder + 6 decoder layers: tied. |
| [`grimmsnarl_v83forkdropout_crossplay.py`](05_tweaks/grimmsnarl_v83forkdropout_crossplay.py) | Aug 10 | Dropout everywhere: best critic, no change in win rate. |

<br>

---

<br>

## 6 · History: giving the bot a memory (it didn't work)

**[→ This chapter in the story](../docs/story.md#6--history-giving-the-bot-a-memory-it-didnt-work)**

| File | Date | What it is |
|---|---|---|
| [`bc_train_deck_v75_histfix.py`](06_history_memory/bc_train_deck_v75_histfix.py) | Aug 05 | The first history word (what happened earlier in the game), with a repaired slot mask. |
| [`bc_extract_clusters_v79.py`](06_history_memory/bc_extract_clusters_v79.py) | Aug 08 | The extractor with the label leak: it recorded the played move before reading the history. |
| [`bc_train_v79.py`](06_history_memory/bc_train_v79.py) | Aug 08 | BC trainer for v79 (86% accuracy, 1% wins with history; 57.5% with it switched off). |
| [`grimmsnarl_v79_crossplay.py`](06_history_memory/grimmsnarl_v79_crossplay.py) | Aug 08 | Crossplay trainer for the v79 history layout. |
| [`grimmsnarl_v85_crossplay.py`](06_history_memory/grimmsnarl_v85_crossplay.py) | Aug 10 | History as small flags on each Pokémon: safe, but no stronger. |

<br>

---

<br>

## 7 · The league: the biggest step

**[→ This chapter in the story](../docs/story.md#7--the-league-the-biggest-step)**

| File | Date | What it is |
|---|---|---|
| [`league_v85_first.py`](07_league/league_v85_first.py) | Aug 11 | The first league trainer (Aug 11): Elo-weighted matchmaking, opponents that train, snapshot archive. |
| [`gpu_collection/train_gpu.py`](07_league/gpu_collection/train_gpu.py) | Aug 16 | Entry point of the GPU-served game collection used on vast.ai. |
| [`gpu_collection/gpu_collect.py`](07_league/gpu_collection/gpu_collect.py) | Aug 16 | Worker side: runs games, asks the GPU server for every move. |
| [`gpu_collection/gpu_infer.py`](07_league/gpu_collection/gpu_infer.py) | Aug 16 | Server side: batches every worker's forward passes on one GPU. |
| [`gpu_collection/gpu_shm.py`](07_league/gpu_collection/gpu_shm.py) | Aug 16 | Shared-memory transport between workers and the GPU server. |
| [`src/ptcg_rl/rl/train_league.py`](../src/ptcg_rl/rl/train_league.py) | Aug 16 | The final v88 league trainer (in `src/`). |

<br>

---

<br>

## 8 · The final bot: heuristics and a search that finishes games

**[→ This chapter in the story](../docs/story.md#8--the-final-bot-heuristics-and-a-search-that-finishes-games)**

| File | Date | What it is |
|---|---|---|
| [`mcts_search_submission_main.py`](08_final/mcts_search_submission_main.py) | Aug 17 | The search version of the final bot: v88 network as the prior inside K-world PIMC MCTS, with a time bank. |
| [`side_quest_nidoking/main.py`](08_final/side_quest_nidoking/main.py) | Aug 17 | Side quest: a hand-written rule-based Nidoking bot (82-97% vs 11 decks, 1.6% vs Grimmsnarl). |
| [`src/ptcg_rl/heuristics.py`](../src/ptcg_rl/heuristics.py) | Aug 17 | The rule masks of the final bot (in `src/`). |

<br>
