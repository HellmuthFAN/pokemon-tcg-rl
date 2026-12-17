"""
═══════════════════════════════════════════════════════════════════════════════
 DECK-POOL SELF-PLAY TRAINING HARNESS  (drop-in modifications to the AlphaZero sample)
═══════════════════════════════════════════════════════════════════════════════
 GOAL: train ONE shared brain that pilots YOUR deck against a DIVERSE field, so it
 generalizes to opponents it will actually meet — instead of overfitting the mirror.

 This file shows the *changes* to the sample. Paste these into the sample notebook,
 replacing the marked sections. Runs on Kaggle (needs the cg / cabt library).

 The 3 things that matter, in order:
   1) ALWAYS put YOUR deck on your side; VARY the opponent's deck every game.
   2) self-play keeps the SAME brain on both sides — but each side must pass ITS OWN
      deck into mcts_agent (for determinization + the "your deck" encoder token).
   3) opponent decks = mostly real meta + some coherent-random + a little mirror.
═══════════════════════════════════════════════════════════════════════════════
"""
import random

# ─────────────────────────────────────────────────────────────────────────────
# 0.  Card metadata — built once from the API's card list (all_card_data()).
#     Adjust the attribute names (.stage, .type, .isAceSpec, .name, .prevStage)
#     to whatever the real Card class exposes — print one card to check.
# ─────────────────────────────────────────────────────────────────────────────
def build_card_meta(all_card):
    meta = {}
    basic_energy_ids = set()
    basic_pokemon_ids = []
    pokemon_lines = {}          # type -> list of (basic_id, [evolution ids])  (for random decks)
    trainer_ids = []
    for c in all_card:
        cid = c.cardId
        cat = getattr(c, "category", None)         # e.g. "Pokemon" / "Energy" / "Trainer"
        is_basic_energy = (cat == "Energy" and getattr(c, "isBasicEnergy", True))
        stage = getattr(c, "stage", None)          # "Basic" / "Stage1" / "Stage2"
        meta[cid] = dict(
            name=getattr(c, "name", str(cid)),
            category=cat,
            stage=stage,
            typ=getattr(c, "type", None),
            ace=getattr(c, "isAceSpec", False),
            prev=getattr(c, "prevStage", None),
            basic_energy=is_basic_energy,
        )
        if is_basic_energy:
            basic_energy_ids.add(cid)
        elif cat == "Pokemon" and stage == "Basic":
            basic_pokemon_ids.append(cid)
        elif cat == "Trainer":
            trainer_ids.append(cid)
    return dict(meta=meta, basic_energy=basic_energy_ids,
                basic_pokemon=basic_pokemon_ids, trainers=trainer_ids)

# Call once after the sample loads cards:
#   CARD_META = build_card_meta(all_card)


# ─────────────────────────────────────────────────────────────────────────────
# 1.  YOUR deck — the one you submit. Always on your side during training.
# ─────────────────────────────────────────────────────────────────────────────
YOUR_DECK = [
    # <-- PASTE YOUR 60-CARD LIST HERE (the Iono deck, etc.)
]

# ─────────────────────────────────────────────────────────────────────────────
# 2.  META_DECKS — real archetype lists you pull from Limitless / known meta.
#     The MORE of these you add, the better your bot generalizes. Aim for 8-15.
#     (Example below is illustrative — replace IDs with verified 60-card lists.)
# ─────────────────────────────────────────────────────────────────────────────
META_DECKS = {
    "Mega Lucario ex": [           # 15 Pokemon + trainers + Fighting energy(=6)
        677,677,677, 678,678,678,678, 673,673, 674,674, 676,676, 675,675,
        1182,1182, 1123,1123, 1102,1102,1102, 1152,1152,
        # fill the rest to 60 with Fighting Energy:
        *([6] * 23),
    ],
    # "Mega Venusaur ex": [ ... 60 ids ... ],
    # "Gardevoir ex":     [ ... 60 ids ... ],
    # "Charizard ex":     [ ... 60 ids ... ],
}


# ─────────────────────────────────────────────────────────────────────────────
# 3.  Deck legality validator — so generated/provided decks are always legal.
#     Rules: exactly 60 cards; max 4 of same NAME (basic energy unlimited);
#            >=1 Basic Pokemon; <=1 ACE SPEC.
# ─────────────────────────────────────────────────────────────────────────────
def is_legal_deck(deck, CM):
    meta = CM["meta"]
    if len(deck) != 60:
        return False
    from collections import Counter
    name_counts = Counter()
    ace = 0
    has_basic = False
    for cid in deck:
        m = meta.get(cid)
        if m is None:
            return False
        if not m["basic_energy"]:
            name_counts[m["name"]] += 1
        if m["ace"]:
            ace += 1
        if m["category"] == "Pokemon" and m["stage"] == "Basic":
            has_basic = True
    if not has_basic:
        return False
    if ace > 1:
        return False
    if any(n > 4 for n in name_counts.values()):
        return False
    return True


# ─────────────────────────────────────────────────────────────────────────────
# 4.  Coherent random deck generator — builds a *plausible* legal deck:
#     pick 1-2 evolution lines of one type, add matching energy + staple trainers.
#     (This is what lets the bot generalize to decks no human put in the pool.)
# ─────────────────────────────────────────────────────────────────────────────
def _evolution_lines(CM):
    """Group basics with their evolutions by walking prevStage links. Cache once."""
    meta = CM["meta"]
    # children[prev_name] = [evolution cids]
    by_prev = {}
    for cid, m in meta.items():
        if m["category"] == "Pokemon" and m["prev"]:
            by_prev.setdefault(m["prev"], []).append(cid)
    lines = []  # each: dict(typ, basic, stage1=[], stage2=[])
    for cid in CM["basic_pokemon"]:
        m = meta[cid]
        s1 = by_prev.get(m["name"], [])
        s2 = []
        for s1c in s1:
            s2 += by_prev.get(meta[s1c]["name"], [])
        lines.append(dict(typ=m["typ"], basic=cid, stage1=s1, stage2=s2))
    return lines

def random_deck(CM, lines=None):
    if lines is None:
        lines = _evolution_lines(CM)
    meta = CM["meta"]
    for _ in range(50):                      # retry until a legal deck pops out
        deck = []
        # pick a primary type, then 1-2 lines of that type
        typ = random.choice([l["typ"] for l in lines if l["typ"]])
        same = [l for l in lines if l["typ"] == typ] or lines
        chosen = random.sample(same, k=min(2, len(same)))
        for line in chosen:
            deck += [line["basic"]] * random.choice([2, 3, 4])
            if line["stage1"]:
                deck += [random.choice(line["stage1"])] * random.choice([1, 2, 3])
            if line["stage2"]:
                deck += [random.choice(line["stage2"])] * random.choice([1, 2])
        # staple trainers (draw/search) — a handful, capped at 4 each
        for t in random.sample(CM["trainers"], k=min(8, len(CM["trainers"]))):
            deck += [t] * random.choice([1, 2])
        # matching basic energy for the chosen type, then fill to 60
        type_energy = [e for e in CM["basic_energy"] if meta[e]["typ"] == typ]
        energy_id = random.choice(type_energy or list(CM["basic_energy"]))
        deck = deck[:60]
        deck += [energy_id] * (60 - len(deck))
        if is_legal_deck(deck, CM):
            return deck
    return list(YOUR_DECK)                    # fallback: never crash training


# ─────────────────────────────────────────────────────────────────────────────
# 5.  Opponent-deck sampler — the 3-tier mix.
# ─────────────────────────────────────────────────────────────────────────────
def sample_opponent_deck(CM):
    r = random.random()
    if r < 0.60 and META_DECKS:               # 60% real meta
        return random.choice(list(META_DECKS.values()))
    elif r < 0.90:                            # 30% coherent random (generalization)
        return random_deck(CM)
    else:                                     # 10% mirror (keep fundamentals)
        return list(YOUR_DECK)


# ─────────────────────────────────────────────────────────────────────────────
# 6.  THE CORE CHANGE — self-play loop with per-side decks.
#     Replace the sample's self-play block with this. Note the two key lines:
#       * battle_start(YOUR_DECK, opp_deck)   -> your deck always on your side
#       * decks[yourIndex]                    -> each side passes ITS OWN deck
# ─────────────────────────────────────────────────────────────────────────────
def self_play_one_game(model, CM, sample_list, mcts_agent, battle_start, battle_select, battle_finish):
    opp_deck = sample_opponent_deck(CM)
    # player 0 gets YOUR_DECK, player 1 gets the sampled opponent deck:
    decks = [YOUR_DECK, opp_deck]
    obs, start = battle_start(decks[0], decks[1])
    if start.errorPlayer >= 0:                # opponent deck was illegal -> skip, don't crash
        return

    samples = [[], []]
    while obs["current"]["result"] < 0:
        side = obs["current"]["yourIndex"]    # whose turn -> use THAT side's deck
        selected, sample = mcts_agent(obs, decks[side], model)
        samples[side].append(sample)
        obs = battle_select(selected)
    battle_finish()

    # same backward credit-assignment as the sample, for BOTH sides:
    for i in range(2):
        LAMBDA = 0.9
        value = 1.0 if i == obs["current"]["result"] else -1.0
        for s in reversed(samples[i]):
            s.value = (value + s.value) * 0.5
            value = value * LAMBDA + s.value * (1.0 - LAMBDA)
            sample_list.append(s)


# ─────────────────────────────────────────────────────────────────────────────
# 7.  Evaluation against the FIELD (not just the mirror) — measure generalization.
#     Rotate the opponent deck so your win-rate number reflects the real meta.
# ─────────────────────────────────────────────────────────────────────────────
def evaluate_vs_field(model, CM, n, mcts_agent, random_agent,
                      battle_start, battle_select, battle_finish):
    wins = total = 0
    pool = list(META_DECKS.values()) or [YOUR_DECK]
    for i in range(n):
        opp_deck = pool[i % len(pool)]        # cycle through every meta deck evenly
        decks = [YOUR_DECK, opp_deck]
        your_index = 0                        # you're always player 0 here
        obs, _ = battle_start(decks[0], decks[1])
        while obs["current"]["result"] < 0:
            if obs["current"]["yourIndex"] == your_index:
                selected, _ = mcts_agent(obs, decks[your_index], model)
            else:
                selected = random_agent(obs)  # or a heuristic opponent for a tougher bar
            obs = battle_select(selected)
        battle_finish()
        if obs["current"]["result"] != 2:     # not a draw
            total += 1
            if obs["current"]["result"] == your_index:
                wins += 1
    return 100 * wins // max(1, total)


# ═══════════════════════════════════════════════════════════════════════════════
# HOW TO WIRE IT INTO THE SAMPLE'S MAIN LOOP
# ═══════════════════════════════════════════════════════════════════════════════
#
#   all_card  = all_card_data()
#   CARD_META = build_card_meta(all_card)        # <- add this once
#
#   for counter in range(N_ITERS):
#       torch.save(model.state_dict(), ...)
#       model.eval()
#       with torch.inference_mode():
#           # --- evaluate against the whole field, not the mirror ---
#           win = evaluate_vs_field(model, CARD_META, 50, mcts_agent, random_agent,
#                                   battle_start, battle_select, battle_finish)
#           print("Field win rate", win, "%")
#           # --- collect self-play data against varied opponents ---
#           sample_list = []
#           for _ in range(GAMES_PER_ITER):
#               self_play_one_game(model, CARD_META, sample_list, mcts_agent,
#                                  battle_start, battle_select, battle_finish)
#       # --- train exactly as the sample does (batched Huber loss) ---
#       ...
#
# ── CURRICULUM (recommended) ────────────────────────────────────────────────
#   It learns fastest if you widen the pool over time. Easiest knob: tilt the
#   sample_opponent_deck() weights by `counter`:
#       iters 0-1 : 100% mirror            (learn the basic mechanics)
#       iters 2-3 : add META_DECKS         (learn real matchups)
#       iters 4+  : add random_deck()      (generalize to anything)
#
# ── WHAT YOU SUBMIT ─────────────────────────────────────────────────────────
#   The trained `model` + mcts_agent, with your_deck pinned to YOUR_DECK.
#   The brain has piloted YOUR deck against the entire field thousands of times.
# ═══════════════════════════════════════════════════════════════════════════════
