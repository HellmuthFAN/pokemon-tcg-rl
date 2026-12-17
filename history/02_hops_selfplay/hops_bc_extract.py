"""
═══════════════════════════════════════════════════════════════════════════════
 HOP'S SNORLAX-ONLY BC DATASET EXTRACTOR
═══════════════════════════════════════════════════════════════════════════════
 Same pipeline as bc_extract.py (strict top-40, own-side-only, policy-only),
 but additionally filters to hero sides PILOTING a Hop's Snorlax/Trevenant deck
 (the 3 signature variants found in hero_deck_breakdown.py: #1, #5, #11).

 Also reports the single most common EXACT 60-card list among those games —
 that becomes the canonical PILOT_DECK / MY_DECK for self-play + submission.

 Run:  python hops_bc_extract.py [LIMIT_GAMES]
═══════════════════════════════════════════════════════════════════════════════
"""
import sys, os, csv, glob, zipfile, json, re, pickle, gzip, collections

sys.path.insert(0, "_cgtest")
from cg.api import all_card_data, all_attack, to_observation_class, OptionType, SelectContext, AreaType

DUMP_DAY = "2026-06-24"
ARCHIVE  = "archive.zip"
OUT      = "bc_hops.pkl.gz"
LIMIT    = int(sys.argv[1]) if len(sys.argv) > 1 else None

all_card = all_card_data()
card_table = {c.cardId: c for c in all_card}
card_count = max(all_card, key=lambda c: c.cardId).cardId + 1
attack_count = max(all_attack(), key=lambda a: a.attackId).attackId + 1
num_words_encoder = 24
encoder_size = 22000
decoder_main_feature = 8
decoder_attack_offset = 14
decoder_card_offset = decoder_attack_offset + attack_count
decoder_size = decoder_card_offset + (1 + decoder_main_feature + SelectContext.RECOVER_SPECIAL_CONDITION) * card_count

class SparseVector:
    def __init__(self):
        self.index = []; self.value = []; self.offset = []; self.pos = 0
    def add(self, index, value):
        value = float(value)
        if value != 0.0:
            self.index.append(self.pos + index); self.value.append(value)
    def add_pos(self, pos): self.pos += pos
    def add_single(self, value):
        value = float(value)
        if value != 0.0:
            self.index.append(self.pos); self.value.append(value)
        self.pos += 1
    def word_start(self): self.offset.append(len(self.index))

def add_card(sv, card):
    if card is not None: sv.add(card.id, 1)
    sv.add_pos(card_count)

def add_cards(sv, cards, value):
    if cards is not None:
        for card in cards: sv.add(card.id, value)
    sv.add_pos(card_count)

def add_pokemon(sv, poke):
    if poke is None:
        sv.add_single(1); sv.add_pos(1 + 3 * card_count)
    else:
        sv.add_single(0); sv.add_single(poke.hp / 400)
        add_card(sv, poke); add_cards(sv, poke.tools, 1.0); add_cards(sv, poke.energyCards, 0.5)

def add_player(sv, ps):
    sv.add_single(ps.deckCount / 60); sv.add_single(len(ps.discard) / 60)
    sv.add_single(ps.handCount / 8); sv.add_single(len(ps.bench) / 5)
    sv.add(len(ps.prize), 1); sv.add_pos(7)
    sv.add_single(ps.poisoned); sv.add_single(ps.burned); sv.add_single(ps.asleep)
    sv.add_single(ps.paralyzed); sv.add_single(ps.confused)
    add_cards(sv, ps.discard, 0.25)

def get_encoder_input(obs, your_deck):
    your_index = obs.current.yourIndex
    state = obs.current
    sv = SparseVector()
    for i in range(2):
        ps = state.players[i ^ your_index]
        for j in range(8):
            sv.word_start(); pos = sv.pos
            if j < len(ps.bench): add_pokemon(sv, ps.bench[j])
            else: add_pokemon(sv, None)
            if j != 7: sv.pos = pos
    for i in range(2):
        ps = state.players[i ^ your_index]
        sv.word_start()
        if 0 < len(ps.active): add_pokemon(sv, ps.active[0])
        else: add_pokemon(sv, None)
    for i in range(2):
        ps = state.players[i ^ your_index]
        sv.word_start(); add_player(sv, ps)
    sv.word_start(); add_cards(sv, state.players[your_index].hand, 0.25)
    sv.word_start()
    for id in your_deck: sv.add(id, 0.25)
    sv.add_pos(card_count)
    sv.word_start(); add_cards(sv, state.stadium, 1.0)
    sv.word_start(); sv.add_single(1); sv.add_single(state.turn / 10); sv.add_single(state.firstPlayer == your_index)
    return sv

def get_card(obs, area, index, player_index):
    ps = obs.current.players[player_index]
    match area:
        case AreaType.DECK: return obs.select.deck[index]
        case AreaType.HAND: return ps.hand[index]
        case AreaType.DISCARD: return ps.discard[index]
        case AreaType.ACTIVE: return ps.active[index]
        case AreaType.BENCH: return ps.bench[index]
        case AreaType.PRIZE: return ps.prize[index]
        case AreaType.STADIUM: return obs.current.stadium[index]
        case AreaType.LOOKING: return obs.current.looking[index]
        case _: return None

def decoder_main(sv, feature_index, card):
    if card is not None:
        sv.add(decoder_card_offset + feature_index * card_count + card.id, 1)

def decoder_card_id(sv, context, card_id):
    sv.add(decoder_card_offset + (decoder_main_feature + context) * card_count + card_id, 1)

def decoder_card(sv, context, card):
    if card is not None: decoder_card_id(sv, context, card.id)

def get_decoder_input(obs, actions):
    sv = SparseVector()
    your_index = obs.current.yourIndex
    ps = obs.current.players[your_index]
    context = obs.select.context
    for action in actions:
        sv.word_start()
        if len(action) == 0:
            sv.add(0, 1); continue
        for i in action:
            o = obs.select.option[i]
            match o.type:
                case OptionType.END: sv.add(1, 1)
                case OptionType.YES: sv.add(2, 1)
                case OptionType.NO: sv.add(3, 1)
                case OptionType.SPECIAL_CONDITION: sv.add(4 + o.specialConditionType, 1)
                case OptionType.NUMBER: sv.add(9 + min(o.number, 4), 1)
                case OptionType.ATTACK: sv.add(decoder_attack_offset + o.attackId, 1)
                case OptionType.PLAY: decoder_main(sv, 0, ps.hand[o.index])
                case OptionType.ATTACH:
                    decoder_main(sv, 1, get_card(obs, o.area, o.index, your_index))
                    decoder_main(sv, 2, get_card(obs, o.inPlayArea, o.inPlayIndex, your_index))
                case OptionType.EVOLVE:
                    decoder_main(sv, 3, get_card(obs, o.area, o.index, your_index))
                    decoder_main(sv, 4, get_card(obs, o.inPlayArea, o.inPlayIndex, your_index))
                case OptionType.ABILITY: decoder_main(sv, 5, get_card(obs, o.area, o.index, your_index))
                case OptionType.DISCARD: decoder_main(sv, 6, get_card(obs, o.area, o.index, your_index))
                case OptionType.RETREAT: decoder_main(sv, 7, ps.active[0])
                case OptionType.CARD: decoder_card(sv, context, get_card(obs, o.area, o.index, o.playerIndex))
                case OptionType.TOOL_CARD:
                    card = get_card(obs, o.area, o.index, o.playerIndex)
                    decoder_card(sv, context, card.tools[o.toolIndex])
                case OptionType.ENERGY_CARD | OptionType.ENERGY:
                    card = get_card(obs, o.area, o.index, o.playerIndex)
                    decoder_card(sv, context, card.energyCards[o.energyIndex])
                case OptionType.SKILL: decoder_card_id(sv, context, o.cardId)
    return sv

def enumerate_actions(max_count, n_option):
    actions = []
    indices = list(range(max_count))
    for _ in range(64):
        actions.append(indices.copy())
        for i in range(len(indices)):
            index = len(indices) - i - 1
            if indices[index] < n_option - i - 1:
                indices[index] += 1
                for j in range(index + 1, len(indices)):
                    indices[j] = indices[j - 1] + 1
                break
        else:
            break
    return actions

# ── deck-archetype classifier (same top-3-HP signature method as hero_deck_breakdown.py) ──
HOPS_SIGNATURES = {
    "Hop’s Snorlax, Dudunsparce, Hop's Trevenant",
    "Hop’s Snorlax, Hop's Trevenant, Hop’s Cramorant",
    "Lillie’s Clefairy ex, Hop’s Snorlax, Crustle",
}

def deck_signature(ids):
    seen_names = {}
    for cid in ids:
        c = card_table.get(cid)
        if c is None or not c.name: continue
        if c.name not in seen_names or (c.hp or 0) > (seen_names[c.name].hp or 0):
            seen_names[c.name] = c
    top3 = sorted(seen_names.values(), key=lambda c: -(c.hp or 0))[:3]
    return ", ".join(c.name for c in top3)

# ── strict top-40 set ────────────────────────────────────────────────────────
rows = list(csv.DictReader(open(sorted(glob.glob("*publicleaderboard*.csv"))[0], encoding="utf-8-sig")))
STRICT = {r["TeamName"] for r in rows[:40] if r["LastSubmissionDate"][:10] < DUMP_DAY}
print(f"strict top-40 teams (submitted before {DUMP_DAY}): {len(STRICT)}")

z = zipfile.ZipFile(ARCHIVE)
names = [n for n in z.namelist() if n.endswith(".json")]
tn_pat = re.compile(rb'"TeamNames":\s*(\[.*?\])', re.S)

samples = []
exact_decklist_counter = collections.Counter()
stat = collections.Counter()
games_done = 0
hops_sides_done = 0

for ni, name in enumerate(names):
    head = z.open(name).read(16384)
    m = tn_pat.search(head)
    if not m: stat["no_teamnames"] += 1; continue
    try: tnames = json.loads(m.group(1).decode())
    except Exception:
        try: tnames = json.load(z.open(name))["info"]["TeamNames"]
        except Exception: stat["bad_json"] += 1; continue
    sides = [i for i in (0, 1) if i < len(tnames) and tnames[i] in STRICT]
    if not sides: continue

    try: game = json.load(z.open(name))
    except Exception: stat["bad_full_json"] += 1; continue
    rewards = game.get("rewards", [None, None])
    steps = game["steps"]

    deck = {}
    for s in steps:
        for pi in (0, 1):
            if pi in deck: continue
            a = s[pi].get("action") or []
            if len(a) >= 60: deck[pi] = list(a)
        if len(deck) == 2: break

    games_done += 1
    # keep only hero sides whose deck matches a Hop's Snorlax signature
    hops_sides = [pi for pi in sides if pi in deck and deck_signature(deck[pi]) in HOPS_SIGNATURES]
    if not hops_sides:
        if games_done % 200 == 0:
            print(f"  ...scanned {games_done} games, {hops_sides_done} Hop's hero-sides, {stat['samples']} samples", flush=True)
        if LIMIT and games_done >= LIMIT: break
        continue

    for pi in hops_sides:
        hops_sides_done += 1
        exact_decklist_counter[tuple(sorted(deck[pi]))] += 1

    for s in range(len(steps) - 1):
        for pi in hops_sides:
            rec = steps[s][pi]
            if rec.get("status") != "ACTIVE": continue
            obs_d = rec.get("observation") or {}
            sel = obs_d.get("select")
            if sel is None: continue
            opt = sel.get("option") or []
            if len(opt) < 2: stat["forced_skip"] += 1; continue
            act = steps[s + 1][pi].get("action") or []
            if len(act) == 0: stat["empty_next"] += 1; continue
            if len(act) >= 60: continue

            try:
                obs = to_observation_class(obs_d)
                max_count = obs.select.maxCount
                cands = enumerate_actions(max_count, len(opt))
                want = sorted(act)
                k = next((idx for idx, c in enumerate(cands) if sorted(c) == want), None)
                if k is None: stat["unmatched"] += 1; continue
                sv_enc = get_encoder_input(obs, deck[pi])
                sv_dec = get_decoder_input(obs, cands)
            except Exception:
                stat["encode_err"] += 1
                continue

            samples.append({
                "enc": (sv_enc.index, sv_enc.value, sv_enc.offset),
                "dec": (sv_dec.index, sv_dec.value, sv_dec.offset),
                "k": k, "n": len(cands),
                "team": tnames[pi], "won": (rewards[pi] == 1),
            })
            stat["samples"] += 1

    if LIMIT and games_done >= LIMIT: break
    if games_done % 200 == 0:
        print(f"  ...scanned {games_done} games, {hops_sides_done} Hop's hero-sides, {stat['samples']} samples", flush=True)

print()
print("==== HOP'S EXTRACTION DONE ====")
print("games scanned:", games_done)
print("Hop's Snorlax hero-side occurrences:", hops_sides_done)
print("BC training pairs (samples):", stat["samples"])
print("forced single-option turns skipped:", stat["forced_skip"])
print("unmatched actions skipped:", stat["unmatched"])
print("encode errors:", stat["encode_err"])

print("\ntop exact 60-card decklists among Hop's hero-sides:")
for ids, cnt in exact_decklist_counter.most_common(5):
    print(f"  {cnt:>4} games  sig={deck_signature(list(ids))}")
    print(f"           ids={sorted(collections.Counter(ids).items())}")

if not LIMIT:
    with gzip.open(OUT, "wb") as f:
        pickle.dump(samples, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"\nwrote {len(samples)} samples -> {OUT}  ({os.path.getsize(OUT)/1e6:.1f} MB)")

    if exact_decklist_counter:
        best_ids, best_cnt = exact_decklist_counter.most_common(1)[0]
        with open("hops_pilot_deck.json", "w") as f:
            json.dump(sorted(best_ids), f)
        print(f"wrote canonical PILOT_DECK ({best_cnt} games used it) -> hops_pilot_deck.json")
else:
    print(f"\n(LIMIT={LIMIT} test run — not writing output files)")
