#### [← Back to README](../README.md) &nbsp;·&nbsp; [Glossary →](glossary.md)

<br>

# Architecture

![How the model thinks](../assets/gifs/how_the_model_thinks.gif)

One forward pass turns **the board** and **the list of legal moves** into **a value** ("how good is
this for us?") and **a probability for every legal move**. Code: [`src/ptcg_rl/model.py`](../src/ptcg_rl/model.py)
and [`src/ptcg_rl/encoding/layout.py`](../src/ptcg_rl/encoding/layout.py).

| | |
|---|---|
| Parameters | **13.8M** total: 3.46M board-feature table, 9.68M move-feature table, 0.68M transformer + heads |
| Width | d_model 128, 4 attention heads, FFN 256 |
| Encoder | 25 board words + 1 learned `[VALUE]` word, 2 transformer layers |
| Decoder | one word per legal move, 2 layers of cross-attention → self-attention → FFN |
| Policy head | `2.5 · tanh(x / 2.5)` per move, softmax over the legal moves |
| Value head | 2-layer MLP on the `[VALUE]` word, `3 · tanh(x / 3)` |

## 1. The board becomes 25 words

The engine's observation is turned into **sparse facts**: "this slot holds card #648", "HP is 140/320",
"two Darkness energy attached", "this Pokémon's best attack would KO their Active", and so on. Each fact
is one row in a learned table (`EmbeddingBag(27000, 128, mode="sum")`), and a **word is the sum of the rows
of the facts that are true about it**.

| Words | What they describe |
|---|---|
| 0-7 | our 8 bench slots (empty slots are a word too) |
| 8-15 | their 8 bench slots |
| 16, 17 | our Active, their Active |
| 18, 19 | each side's summary: deck / discard / hand counts, prizes left, status conditions, discard contents |
| 20 | our hand |
| 21 | **deck tracker**: what is left in our deck and which cards must be prized ([hand-belief.md](hand-belief.md)) |
| 22 | stadium |
| 23 | turn info: turn number, who went first, what was already done this turn (supporter, energy, retreat…) |
| 24 | energy on board, by type |

A Pokémon word carries far more than its card ID: HP and damage, attached energy and tools, static card
facts (stage, ex, weakness, retreat cost), the **meaning** of its attacks and abilities from the LLM-filled
tables, per-entity history flags (evolved this turn, attacked last turn…), and the **lookahead slots**:
what it would actually do to the opposing Active and what the opponent can do to it. That last group is
how opponent attacks reach the hidden vector: see [semantics-and-lookahead.md](semantics-and-lookahead.md).

## 2. Encoder: words read each other

Two standard transformer layers (`nn.TransformerEncoderLayer`, 4 heads). Every word attends to every other
word, so "our Active" ends up encoding itself *in context*: next to their Active, our hand, the deck tracker.

## 3. The `[VALUE]` word (the critic)

A learned extra word is appended to the 25. An attention mask makes it **one-way**: it reads the board, but
no board word can read it, so the move-picking path is bit-identical with or without the critic. A 2-layer
MLP on its output gives the value. This replaced an older critic that was a single linear layer on the *mean*
of the words ("one prize from losing" counted the same as an empty bench slot); the value token raised explained
variance from about 0.5 to 0.55-0.75 in league training ([critic chart](../results/figures/critic_explained_variance.png)).

The brain GIFs show, at every decision, how much of the value word's last-layer attention lands on each board
region, coloured by whether that region's grad×input attribution pushes the value up or down.

## 4. Every legal move becomes a word

The engine lists the legal moves. Each move is encoded from its own facts: move type, the card involved and
its target, attack ID **and** attack meaning, attached-card static facts, and the lookahead deltas (what
playing it would change: cards drawn, damage dealt, KO). A second table (`EmbeddingBag(75659, 128)`) sums
them. Before they query the board, all move words are **LayerNorm'd**: without it, a move that writes 12
facts (an ability) was measured to be ~7x louder than "End turn", which blurred its attention.

## 5. Decoder: each move asks the board, then compares with the other moves

Each decoder layer runs **cross-attention** (a move looks up the board words it needs) → **self-attention**
(moves look at each other: "is there something better than this?") → FFN. The self-attention branch is
ReZero-gated (`res = res + res_scale * attn(res)`, `res_scale` starts at 0) so a BC-trained bot checkpoint trained
without it loads as an exact identity and learns how much to use it. In v79, zeroing those two gates
dropped head-to-head win rate from 57.5% to 21.8%.

## 6. Scores → probabilities → rules → move

Each move word goes through a linear layer to a score, bounded by `2.5 · tanh(x / 2.5)`, then a softmax over
the legal moves. The deployed bot plays the **argmax**. The final submission adds a thin rule layer
([`src/ptcg_rl/heuristics.py`](../src/ptcg_rl/heuristics.py)). Rules can only **remove** candidates, never
pick one; the network still takes the argmax over what survives:

| Rule | What it stops |
|---|---|
| `win_now` | runs first: a short lethal search plays candidate lines in a copy of the game and, if one wins now, keeps only that line |
| `grimmsnarl_energy_cap` | over-attaching energy to Grimmsnarl / Morgrem / Impidimp / Munkidori |
| `munkidori_target_effective`, `munkidori_not_on_dead_target` | moving damage counters onto a target where they don't matter |
| `shadow_bullet_target_effective` | wasting Shadow Bullet's 30 bench damage |
| `froslass_not_suicidal` | Froslass checkup damage that would KO our own Pokémon |
| `tool_scrapper_hits`, `tool_scrapper_max_targets` | Tool Scrapper with nothing (or too little) to remove |
| `lt_surges_bargain_always_no` | accepting Lt. Surge's Bargain |

Measured on 137 ladder games (12,124 decisions) of the v85 agent: the rules masked something on 4.63% of
decisions and changed the move on 1.83%. Four Boss's Orders rules were written, measured, and shipped
disabled. In the brain GIFs a rule-changed move is tagged `PLAYED (rule)`.

## Why "words"?

Treating the board as a set of tokens gives one network for every deck: a slot is a slot whether it holds
Grimmsnarl or Gardevoir, and a move is a move whether it is an attack or a supporter. The same architecture
and layout trained 88 per-deck BC-trained bots (the opponent pool) and the league learner.
