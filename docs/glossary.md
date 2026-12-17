#### [← Back to README](../README.md) &nbsp;·&nbsp; [Training curves →](training-curves.md)

<br>

# Glossary

Terms used across this repository, grouped by topic.

<br>

## The game

| Term | Meaning |
|---|---|
| **Active** | The Pokémon currently in front. Only the Active attacks and is attacked directly. |
| **Archetype** | A family of decks built around the same main Pokémon (e.g. "Marnie's Grimmsnarl ex"). One archetype can hide several quite different lists. |
| **Bench** | Pokémon waiting behind the Active: normally up to 5 (the encoder has 8 slots, for effects that raise the limit). |
| **Deck cluster** | Decklists within 3 card swaps of each other, grouped so one BC-trained bot can learn from all of them. |
| **Episode-side** | One player's side of one ladder game. A game between two decks counts once for each deck. |
| **ex / Mega ex** | Stronger Pokémon that give up 2 (ex) or 3 (Mega ex) prize cards when knocked out. |
| **KO (knock out)** | Reducing a Pokémon's HP to 0. The attacker's player takes prize cards. |
| **Ladder** | Kaggle's always-on matchmaking: submitted bots play each other continuously. |
| **Pilot** | The team (bot) playing a particular deck on the ladder. |
| **Prize cards** | 6 face-down cards per player. Taking all of yours wins the game. |

<br>

## The model

| Term | Meaning |
|---|---|
| **Word / token** | One vector the transformer reads. The board is 25 words; each legal move is one word. |
| **EmbeddingBag** | A learned table where each "fact" is a row; a word is the **sum** of the rows of its true facts. |
| **Hidden vector** | A word's current 128-number representation inside the network, updated by every layer. |
| **Encoder** | The two self-attention layers that read the 25 board words. |
| **Decoder** | The two layers that turn each legal-move word into a score, using cross- and self-attention. |
| **Self-attention** | Words looking at words of the same kind: board ↔ board, or move ↔ move. |
| **Cross-attention** | Move words looking up board words. |
| **`[VALUE]` token** | An extra learned word that reads the board through a one-way mask and feeds the value head. |
| **Value head / critic** | Predicts "how good is this position for us" (positive = winning). |
| **Policy head** | Gives one score per legal move; softmax turns scores into probabilities. |
| **Logit scale** | The bound in `s · tanh(x / s)` applied to move scores (2.5 in v88). It must match between training and play. |
| **ReZero** | A residual branch scaled by a learned number that starts at 0, so new layers begin as an exact no-op. |
| **LayerNorm** | Rescales a vector to a fixed size. Used so moves with many facts don't dominate. |
| **Rule mask / heuristics** | Hand-written rules that can remove a legal move before the argmax (e.g. force a found lethal line). |

<br>

## Features

| Term | Meaning |
|---|---|
| **Meaning tables ("mini LLM")** | Card and attack texts turned once, offline, into named slots (`scales_per_energy`, `bench_damage`…). |
| **Lookahead** | Playing a move in a throwaway copy of the game (engine search API) and recording what changed. |
| **Effective damage** | Measured damage of an (attacker, attack, defender) triple, from 13,136 harvested readings + fitted formulas. |
| **`P_EFF_*`** | Slots on a Pokémon's word about the damage it would deal: `DMG`, `LETHAL`, `MARGIN`, `KNOWN`… |
| **`P_EFF_KOABLE`** | "The opposing Active would knock this Pokémon out." |
| **`P_IN_*`** | Incoming threats to this Pokémon: bench damage (`SNIPE`) and ability damage (`ABL`). |
| **`TGT_*`** | Slots on a switch/promote move describing the candidate: can attack now, one energy away, KO-able… |
| **Deck tracker** | Encoder word 21: what is left in our deck and which cards must be in our prizes. |
| **Layout (v75, v85, v88…)** | One fixed assignment of facts to table rows. A checkpoint only works with its own layout. |

<br>

## Training

| Term | Meaning |
|---|---|
| **BC (behaviour cloning) / BC-trained bot** | A model trained to copy the moves strong ladder pilots made with one deck. |
| **Imitation accuracy / val acc** | How often the BC-trained bot picks the pilot's actual move on held-out games. Not the same as playing strength. |
| **PPO** | Proximal Policy Optimisation: the RL algorithm. Small, clipped policy updates from the bot's own games. |
| **GAE** | Generalised Advantage Estimation: turns rewards and critic values into "how much better than expected" per move. |
| **KL anchor / KL penalty** | A term that keeps the new policy close to a reference (the BC-trained bot or the previous policy). |
| **Rollout temperature** | Divides scores before sampling moves in training games. Lower = closer to argmax. |
| **Self-play** | The learner plays copies of itself. |
| **Crossplay** | The learner plays a fixed pool of other decks' BC-trained bots. |
| **League** | Crossplay where the opponents train too, matched by Elo, plus a share of self-play and archived past learners. |
| **Elo-weighted matchmaking** | Opponents that beat the learner more get more games (with a floor and a cap). |
| **Round** | One cycle of: play ~2,250 games → one PPO update. |
| **Checkpoint (`shxp_*.pth`)** | Saved weights at some round. `ckpt5`, `ckpt11`… are the periodic snapshots. |

<br>

## Measuring

| Term | Meaning |
|---|---|
| **Head-to-head (h2h)** | Two models play 500-1,500 games, both taking their top move, seats alternating. ±4.4 points at 500 games, ±2.5 at 1,500. |
| **Eval vs start** | The learner against a frozen copy of its own starting weights: the drift-free progress signal of a league. |
| **Gauntlet** | The learner against six frozen BC-trained bots of meta decks. |
| **Win rate vs pool** | Win rate against the training opponents. It drifts because the opponents are learning too, so it isn't a progress curve. |
| **Explained variance** | 1 − Var(return − prediction) / Var(return). How much of the outcome the critic explains (1 = perfect). |
| **AUC** | How well the critic ranks won positions above lost ones (1 = perfect, 0.5 = random). |
| **Ablation / lesion** | Zero out one feature group and replay the same decisions or games, to measure what it was worth. |
| **Parity check** | Running two code paths on the same inputs and requiring identical outputs (`tools/parity_check.py`). |
