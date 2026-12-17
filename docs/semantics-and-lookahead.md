#### [← Back to README](../README.md) &nbsp;·&nbsp; [Glossary →](glossary.md)

<br>

# Card meanings and lookahead: how an opponent's attack reaches our hidden vector

![How an opponent's attack reaches our hidden vector](../assets/gifs/opponent_attacks_to_hidden_vector.gif)

A network that only sees card IDs has to *memorise* what every card does from games alone, and most cards
appear too rarely for that. Two mechanisms put what cards **do** into the input instead:

1. **The "mini LLM" layer: meaning tables.** An offline pass reads card and attack texts once and writes
   fixed, named features, which become sparse slots in the words.
2. **Engine lookahead.** The game engine plays a move in a throwaway copy of the game and we write down what
   actually happened, so damage is **measured**, not guessed.

Both end up as rows in the same embedding sum that makes a word, so attention, the critic and every move score
can use them. Code: [`encoding/layout.py`](../src/ptcg_rl/encoding/layout.py),
[`encoding/eff_damage.py`](../src/ptcg_rl/encoding/eff_damage.py),
[`tools/eff_damage_harvest.py`](../src/ptcg_rl/tools/eff_damage_harvest.py),
[`tools/eff_formula_fit.py`](../src/ptcg_rl/tools/eff_formula_fit.py).

## 1. Meaning tables (the "mini LLM")

| Table | Covers | Slots |
|---|---|---|
| [`attack_semantics_v3.json`](../src/ptcg_rl/encoding/assets/attack_semantics_v3.json) | 1,021 attacks | 134 named slots: bench damage, scales per energy / damage counter / hand / bench / discard / coin, ignores effects, ignores weakness, status, blocks retreat or items, self-damage, discards own energy, conditions (target is ex, KO'd last turn…), scope (self / opponent / both)… |
| [`card_semantics_v3.json`](../src/ptcg_rl/encoding/assets/card_semantics_v3.json) | 420 cards with abilities or trainer effects | 103 named slots: searches deck, draws N, attaches energy, heals, prevents damage, switches, moves damage counters, once-per-turn, passive… |

How they were built, once and offline:

- **Hand-written slots** for the highest-value cases (the damage-counter family: Munkidori, Froslass, Dusknoir…).
- **Rule-matched slots**: regular expressions over the card text for the common phrasings.
- **An LLM card-by-card sweep** over all 1,444 card texts filled the remaining schema fields as JSON,
  cross-checked against the rule-matched slots, reviewed, and committed. Slot numbers are never renumbered,
  so a checkpoint always knows what row means what.

The model never reads text. It sees, for example, Teal Mask Ogerpon ex's **Myriad Leaf Shower**
("30 more damage for each Energy attached to both Active Pokémon") as three switched-on rows:

```json
"120": { "3": 1.0,  "9": 0.3,  "52": 1.0, "name": "Teal Mask Ogerpon ex :: Myriad Leaf Shower" }
         scales_per_energy   scale_amount (30/100)   scope_both
```

These slots are written on the Pokémon's word in the encoder and on every `ATTACK` move word in the decoder.

## 2. Engine lookahead: measured damage

Meaning tables say *how* damage scales; they don't say what an attack does **on this board**.
The engine has a search API (`search_begin` → `search_step` → `search_end`) that runs on a private copy of
the game, which we use in two ways.

**Offline harvest: effective damage.** [`eff_damage_harvest.py`](../src/ptcg_rl/tools/eff_damage_harvest.py)
plays thousands of real positions across the 88-deck pool, steps each attack in a copy, and records the HP change
for every (attacker, attack, defender) triple, together with 16 context numbers (energy on each Active, hand
sizes, bench sizes, damage counters, prizes…). Result: [`effective_damage.json`](../src/ptcg_rl/encoding/assets/effective_damage.json),
**13,136 keys**. For example key `96:120:648` (Ogerpon ex : Myriad Leaf Shower : our Grimmsnarl ex) has
1,190 readings between 0 and 320. [`eff_formula_fit.py`](../src/ptcg_rl/tools/eff_formula_fit.py) fits a
per-attack formula over the context (here 30 + 30 × energy on both Actives), so the encoder can say what it
would do **on the current board**. With 3 + 2 energy that's 180.

**Live lookahead in the decoder.** For ability, play and target moves, the move is simulated in a copy of the
game before the network scores it, and the deltas are written into the move word: cards drawn, deck thinned,
damage dealt, whether a target would be KO'd. (Attack lookahead stays **off**: the engine's attack step was
measured disagreeing with itself on 3 of 849 repeated calls, and a feature that disagrees with itself teaches noise.)

## 3. What gets written into OUR Pokémon's word

Every Pokémon word, ours and theirs, active and bench, is scored against the Active it faces:

| Slot | Meaning |
|---|---|
| `P_EFF_KNOWN` | a measured reading exists for this pairing (1.0), or only a text estimate (0.5) |
| `P_EFF_DMG`, `P_EFF_MAX` | conservative / maximum effective damage this Pokémon would deal, ÷300 |
| `P_EFF_LETHAL` | measured, unambiguous, ≥ the target's remaining HP |
| `P_EFF_BLANKED` | measured 0 while base damage > 0 (a wall: e.g. ex attacking Crustle) |
| `P_EFF_KOABLE` | **the opposing Active would KO this Pokémon** |
| `P_EFF_MARGIN` | signed (damage − target HP) ÷ 300 |
| `P_IN_SNIPE`, `P_IN_SNIPE_LETHAL` | their Active's bench damage reaching this Pokémon, and whether it KOs |
| `P_IN_ABL_DMG`, `P_IN_ABL_KO` | enemy **ability** damage (Munkidori, Dusknoir…) reaching this Pokémon |

Move words get the same view for switching and promoting: `TGT_CAN_ATK`, `TGT_ONLINE` (one attachment from
attacking), `TGT_EFF_DMG`, `TGT_KOABLE`, `TGT_IN_ABL_KO`.

**Honesty rules** (in `eff_damage.py`): an unmeasured pairing never reads as "deals 0"; LETHAL uses the
**minimum** observed reading and never fires on a multi-valued key or a text estimate; BLANKED is claimed only
if the zero is attributable to the defender (the same attack does real damage to someone else). Without
these, base damage plus weakness produced 67 false lethals out of 227 against a Crustle wall.

## 4. Does the bot use it? Measured, not assumed

- Same weights, lookahead rows zeroed, head-to-head over 1,500 games: the bot **with** lookahead wins
  **62.3% ±2.5**, so the lookahead is worth about **12 points** of win rate.
- Imitation accuracy barely moved when the rows were removed, which is exactly why every feature in this
  project is judged by games won, not accuracy.
- Cost: about 1.6 ms of the ~2.3 ms per decision.
- Pitfall we hit: the lookahead blocks are gated on the deck being passed to the decoder builder. Two
  callers (the first v86x league's collection path, and the first MCTS submission) silently omitted it,
  and the features were dead on every decision until a tripwire caught it. `tools/parity_check.py`
  exists because of bugs like this one.
