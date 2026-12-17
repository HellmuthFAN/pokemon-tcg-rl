# alakazam_ppo_v3.py -- PPO-Clip + critic head on the cabt self-play env.
# Forked from alakazam_ppo_v2.py. Same PPO training loop (Fix A-D, opponent pool,
# anti-collapse guard, LR/entropy anneal, three-way playoff) -- the ONLY change is
# the encoder: every Pokemon token (bench + active, both players) now also carries
# a STATIC per-card feature block pulled straight from CardData/Attack:
#   cardType, retreatCost, weakness, resistance, energyType (FULL one-hots,
#   all 12 EnergyType values, none left out), basic, stage1, stage2, ex, megaEx,
#   tera, has_skill (num skills), and its first 2 attacks' (damage, number of
#   energy required). Deliberately narrower than the alakazam_ppo_cardfeat.py
#   block in some ways (no maxHP, no aceSpec, no per-attack energy-type
#   histogram, just a raw energy count) and wider in others (full EnergyType
#   coverage instead of a truncated range, has_skill added). cardType is
#   included even though it's constant across every entry here (bench/active
#   slots only ever hold Pokemon cards) -- kept per request, harmless.
# Also: the HAND word (previously just a bag of card ids) now separately tells
# the model each hand card's cardType and energyType too, as their own
# histograms alongside the id histogram -- see add_hand_cards.
#
# encoder_size is UNCHANGED at 22000. With STATIC_W=55 and this card DB's
# card_count=1268, the encoder's total fixed sparse-vector span is
# 17*1268 + 4*55 + 19 + 43 = 21838 slots (the +19 is the hand's new cardType(7)+
# energyType(12) histograms) -- 162 slots of headroom under the 22000 ceiling.
# This span is STRUCTURAL (fixed add_pos() calls), not data-dependent, so it is
# guaranteed to fit on every game, not just empirically likely to.
#
# NO WARM WEIGHTS FROM v2/cardfeat: BC_WEIGHTS below looks for
# "rr_model_bc_v3.pth" (a name that cannot exist yet) rather than reusing
# "rr_model_bc_alakazam.pth" or any cardfeat BC file. Those are NOT safe to load
# here: encoder_size/decoder_size/num_words_encoder are unchanged in shape, so an
# old checkpoint WOULD load without a shape error, but every index past the first
# Pokemon-token feature means something different now -> the weights would be
# silently scrambled, not fail loudly. This run always starts from random init
# unless RESUME_WEIGHTS is explicitly set to a checkpoint THIS file produced.
#
# Output filenames are prefixed rr_model_v3_* (distinct from out/rr_model_ppo_*,
# out/rr_model_cardfeat_*, out/ppo3_alakazam_*, out/rr_model_az_* from prior runs)
# so this run cannot collide with or overwrite them. The final playoff winner is
# saved as out/rr_model_v3.pth.

import os, sys, json, time, math, random, collections, glob, gzip, csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
if os.environ.get("HOPS_FORCE_CPU") == "1":
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")
import torch
import numpy as np
import multiprocessing, queue, concurrent.futures

for _p in (glob.glob('/kaggle/input/**/cg-lib', recursive=True)
           + glob.glob('/kaggle_simulations/**/cg-lib', recursive=True)
           + ["_cgtest"]
           + glob.glob('**/cg-lib', recursive=True)
           + ["archive"]):   # local dev layout: archive/cg (not wrapped in a cg-lib dir)
    if _p and _p not in sys.path and os.path.isdir(os.path.join(_p, "cg")):
        sys.path.insert(0, _p)
from cg.api import (
    AreaType, OptionType, SelectContext, all_attack, all_card_data,
    search_begin, search_end, search_step, to_observation_class,
)
from cg.game import battle_start, battle_select, battle_finish, visualize_data

OUT_DIR = os.environ.get("OUT_DIR", "selfplay_garchomp")


def _find(filename, required=True):
    cands = ([filename]
             + glob.glob(f'/kaggle/input/**/{filename}', recursive=True)
             + glob.glob(f'/kaggle/working/**/{filename}', recursive=True)
             + glob.glob(f'**/{filename}', recursive=True))
    for c in cands:
        if os.path.exists(c): return c
    if required:
        raise FileNotFoundError(f"{filename} not found; searched {cands[:6]}")
    return None


def _find_weights(name):
    """GENERATED from arihan_ppo_v3.py by build_garchomp_selfplay.py -- do not edit
by hand; regenerate instead. Garchomp deck, summed multi-prize rewards,
outputs isolated to selfplay_garchomp/.

Find a .pth file OR an extracted .pth directory (Kaggle unzips .pth uploads)."""
    p = _find(name, required=False)
    if p:
        return p
    dir_name = name[:-4] if name.endswith(".pth") else name
    for pattern in (f'/kaggle/input/**/{dir_name}', f'/kaggle/working/**/{dir_name}', f'**/{dir_name}'):
        for cand in glob.glob(pattern, recursive=True):
            if os.path.isdir(cand):
                return cand
    return None


def _load_weights(path, map_location="cpu"):
    """Load a state dict from a .pth file or an extracted .pth directory."""
    if os.path.isfile(path):
        return torch.load(path, map_location=map_location)
    import io, zipfile
    arch_root = path
    for _root, _, _files in os.walk(path):
        if "data.pkl" in _files:
            arch_root = _root
            break
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as zf:
        for root, _, files in os.walk(arch_root):
            for fname in sorted(files):
                fp = os.path.join(root, fname)
                arcname = "archive/" + os.path.relpath(fp, arch_root).replace(os.sep, "/")
                zf.write(fp, arcname)
    buf.seek(0)
    return torch.load(buf, map_location=map_location)

try:
    if torch.cuda.is_available():
        _t = torch.zeros(1, device="cuda") + 1
        del _t
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
except Exception as _e:
    print(f"CUDA unavailable ({_e}), falling back to cpu")
    device = torch.device("cpu")
print("device:", device)
import contextlib
USE_BF16 = (device.type == "cuda") and os.environ.get("BF16", "1") == "1"
def _AUTOCAST():
    return torch.autocast("cuda", dtype=torch.bfloat16) if USE_BF16 else contextlib.nullcontext()
print("bf16 autocast:", USE_BF16)


# Rebuilt list -- drops the off-line support Pokemon (Genesect/Shaymin/
# Psyduck/Fezandipiti ex) and Wondrous Patch/Handheld Fan, up to 4x on the
# core Abra/Kadabra/Alakazam/Dunsparce engine + supporting trainers, adds
# Night Stretcher. Card IDs verified individually against the live card
# database (name + id cross-checked, not just copied).
PILOT_DECK = [6, 6, 6, 6, 6, 20, 20, 20, 20, 341, 341, 341, 341, 342, 342, 342, 379, 379, 379, 379, 380, 380, 380, 380, 381, 381, 381, 387, 387, 1080, 1086, 1086, 1086, 1086, 1097, 1097, 1142, 1142, 1142, 1142, 1152, 1152, 1152, 1152, 1173, 1173, 1173, 1182, 1182, 1197, 1203, 1225, 1225, 1225, 1227, 1227, 1227, 1227, 1261, 1261]
assert len(PILOT_DECK) == 60
POOL_DECKS = [PILOT_DECK]

all_card     = all_card_data()
card_table   = {c.cardId: c for c in all_card}
attack_table = {a.attackId: a for a in all_attack()}
card_count   = max(all_card, key=lambda c: c.cardId).cardId + 1
attack_count = max(all_attack(), key=lambda a: a.attackId).attackId + 1
num_words_encoder    = 24
encoder_size         = 22000
decoder_main_feature = 8
decoder_attack_offset = 14
decoder_card_offset   = decoder_attack_offset + attack_count
decoder_size = decoder_card_offset + (1 + decoder_main_feature + SelectContext.RECOVER_SPECIAL_CONDITION) * card_count
# ── target board-location tag (fixes active/bench-blind action merging) ────────
# ATTACH/EVOLVE/ABILITY targets were encoded by card.id ONLY, so "attach to
# ACTIVE Abra" and "attach to BENCH Abra" collapsed into one decoder word. We
# append a small location one-hot (active=0, bench slot 0..4 -> 1..5) so those
# become distinct words with distinct softmax probabilities. APPENDED after the
# old decoder_size => every pre-existing decoder index keeps its meaning, so old
# checkpoints warm-start (these new rows zero-init) with identical play at init.
N_LOC = 6
decoder_loc_offset = decoder_size
decoder_size = decoder_size + N_LOC

# ── STATIC per-card features injected into every Pokemon token ─────────────────
# Field list: cardType, retreatCost, weakness, resistance, energyType, basic,
# stage1, stage2, ex, megaEx, tera, has_skill (num skills), and the first 2
# attacks' (damage, number of energy required). weakness/resistance/energyType
# are FULL one-hots over all 12 EnergyType values (0-11: COLORLESS..TEAM_ROCKET)
# -- no types left out. Layout (offsets within the block):
#   0-6   cardType one-hot (CardType 0-6; always POKEMON=0 here, kept for
#         completeness even though it's constant across every entry in this table)
#   7     retreatCost/4
#   8-19  weakness one-hot (EnergyType 0-11, all 12 types)
#   20-31 resistance one-hot (EnergyType 0-11, all 12 types)
#   32-43 energyType one-hot (EnergyType 0-11, all 12 types)
#   44 basic | 45 stage1 | 46 stage2 | 47 ex | 48 megaEx | 49 tera
#   50 has_skill (num skills / 2.0)
#   51 atk1 dmg/300 | 52 atk1 numEnergy/5
#   53 atk2 dmg/300 | 54 atk2 numEnergy/5
STATIC_W = 55
def _build_static_feats():
    feats = {}
    for c in all_card:
        if c.cardType != 0:            # Pokemon only (others never sit on the board)
            continue
        ent = []
        def put(off, val):
            if val: ent.append((off, float(val)))
        if c.cardType is not None and 0 <= c.cardType <= 6: put(0 + c.cardType, 1)
        put(7, (c.retreatCost or 0) / 4.0)
        if c.weakness is not None and 0 <= c.weakness <= 11:     put(8 + c.weakness, 1)
        if c.resistance is not None and 0 <= c.resistance <= 11: put(20 + c.resistance, 1)
        if c.energyType is not None and 0 <= c.energyType <= 11: put(32 + c.energyType, 1)
        if c.basic:  put(44, 1)
        if c.stage1: put(45, 1)
        if c.stage2: put(46, 1)
        if c.ex:     put(47, 1)
        if c.megaEx: put(48, 1)
        if c.tera:   put(49, 1)
        n_skills = len(c.skills or [])
        put(50, n_skills / 2.0)
        for ai, aid in enumerate((c.attacks or [])[:2]):
            a = attack_table.get(aid)
            if a is None: continue
            base = 51 + ai * 2
            dmg = a.damage if isinstance(a.damage, (int, float)) else 0
            put(base + 0, (dmg or 0) / 300.0)
            n_energy = len(a.energies or [])
            put(base + 1, n_energy / 5.0)
        feats[c.cardId] = ent
    return feats
STATIC_FEATS = _build_static_feats()

def _add_static(sv, cid):
    for off, val in STATIC_FEATS.get(cid, ()):
        sv.add(off, val)
    sv.add_pos(STATIC_W)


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

def add_hand_cards(sv, cards, value):
    """Like add_cards, but also tells the model the cardType and energyType of
    every card in hand (aggregated across the hand as its own histograms),
    not just each card's bare id. Only used for the hand word -- tools/energy/
    discard/stadium/decklist keep using plain add_cards."""
    if cards is not None:
        for card in cards: sv.add(card.id, value)
    sv.add_pos(card_count)
    if cards is not None:
        for card in cards:
            cd = card_table.get(card.id)
            if cd is not None and cd.cardType is not None and 0 <= cd.cardType <= 6:
                sv.add(cd.cardType, value)
    sv.add_pos(7)
    if cards is not None:
        for card in cards:
            cd = card_table.get(card.id)
            if cd is not None and cd.energyType is not None and 0 <= cd.energyType <= 11:
                sv.add(cd.energyType, value)
    sv.add_pos(12)

def add_pokemon(sv, poke):
    if poke is None:
        sv.add_single(1); sv.add_pos(1 + 3 * card_count + STATIC_W)
    else:
        sv.add_single(0); sv.add_single(poke.hp / 400)
        add_card(sv, poke); add_cards(sv, poke.tools, 1.0); add_cards(sv, poke.energyCards, 0.5)
        _add_static(sv, poke.id)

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
    sv.word_start(); add_hand_cards(sv, state.players[your_index].hand, 0.25)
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

def _loc_index(area, index):
    """Board-position tag for a target Pokemon: active=0, bench slot k -> 1+k.
    Off-board areas (hand/deck/discard) return None -> no location tag added,
    so only on-board targets get distinguished (deck/hand selections unchanged)."""
    if area == AreaType.ACTIVE: return 0
    if area == AreaType.BENCH:  return 1 + min(max(int(index), 0), N_LOC - 2)
    return None

def _emit_loc(target, area, index):
    li = _loc_index(area, index)
    if li is not None:
        target.add(decoder_loc_offset + li, 1)

class _WordRecorder:
    """Drop-in for SparseVector.add() that just records what would have been
    written, so two actions that write identical (index, value) pairs (e.g.
    evolving via 2 physically-different but same-card-id Alakazam copies in
    hand) can be detected and merged into one decoder word before the model
    ever sees them -- instead of splitting one softmax probability across
    duplicate, functionally-identical actions."""
    __slots__ = ("writes",)
    def __init__(self):
        self.writes = []
    def add(self, index, value):
        value = float(value)
        if value != 0.0:
            self.writes.append((index, value))

def _emit_action(target, obs, action, your_index, ps, context):
    if len(action) == 0:
        target.add(0, 1); return
    for i in action:
        o = obs.select.option[i]
        match o.type:
            case OptionType.END: target.add(1, 1)
            case OptionType.YES: target.add(2, 1)
            case OptionType.NO: target.add(3, 1)
            case OptionType.SPECIAL_CONDITION: target.add(4 + o.specialConditionType, 1)
            case OptionType.NUMBER: target.add(9 + min(o.number, 4), 1)
            case OptionType.ATTACK: target.add(decoder_attack_offset + o.attackId, 1)
            case OptionType.PLAY: decoder_main(target, 0, ps.hand[o.index])
            case OptionType.ATTACH:
                decoder_main(target, 1, get_card(obs, o.area, o.index, your_index))
                decoder_main(target, 2, get_card(obs, o.inPlayArea, o.inPlayIndex, your_index))
                _emit_loc(target, o.inPlayArea, o.inPlayIndex)   # distinguish active vs bench target
            case OptionType.EVOLVE:
                decoder_main(target, 3, get_card(obs, o.area, o.index, your_index))
                decoder_main(target, 4, get_card(obs, o.inPlayArea, o.inPlayIndex, your_index))
                _emit_loc(target, o.inPlayArea, o.inPlayIndex)   # distinguish which board target evolves
            case OptionType.ABILITY:
                decoder_main(target, 5, get_card(obs, o.area, o.index, your_index))
                _emit_loc(target, o.area, o.index)               # distinguish which board pokemon's ability
            case OptionType.DISCARD: decoder_main(target, 6, get_card(obs, o.area, o.index, your_index))
            case OptionType.RETREAT: decoder_main(target, 7, ps.active[0])
            case OptionType.CARD: decoder_card(target, context, get_card(obs, o.area, o.index, o.playerIndex))
            case OptionType.TOOL_CARD:
                card = get_card(obs, o.area, o.index, o.playerIndex)
                decoder_card(target, context, card.tools[o.toolIndex])
            case OptionType.ENERGY_CARD | OptionType.ENERGY:
                card = get_card(obs, o.area, o.index, o.playerIndex)
                decoder_card(target, context, card.energyCards[o.energyIndex])
            case OptionType.SKILL: decoder_card_id(target, context, o.cardId)

def get_decoder_input(obs, actions):
    """Builds one decoder word per functionally-distinct action. Actions that
    would write identical (index, value) pairs (same card ids / targets, just
    a different physical copy) are merged into a single word; group_actions
    maps each word back to every raw action that shares it, so the caller can
    pick any one of them (they're state-equivalent) once a word is chosen."""
    sv = SparseVector()
    your_index = obs.current.yourIndex
    ps = obs.current.players[your_index]
    context = obs.select.context
    seen = {}
    group_actions = []
    for action in actions:
        rec = _WordRecorder()
        _emit_action(rec, obs, action, your_index, ps, context)
        sig = tuple(sorted(rec.writes))
        gi = seen.get(sig)
        if gi is None:
            gi = len(group_actions)
            seen[sig] = gi
            group_actions.append([])
            sv.word_start()
            for idx, val in rec.writes:
                sv.add(idx, val)
        group_actions[gi].append(action)
    return sv, group_actions


class DecoderLayer(torch.nn.Module):
    def __init__(self, d_model, num_heads, d_feedforward):
        super().__init__()
        self.attention = torch.nn.MultiheadAttention(d_model, num_heads)
        self.fc1 = torch.nn.Linear(d_model, d_feedforward)
        self.fc2 = torch.nn.Linear(d_feedforward, d_model)
        self.norm1 = torch.nn.LayerNorm(d_model)
        self.norm2 = torch.nn.LayerNorm(d_model)
    def forward(self, x, encoder_out):
        y, _ = self.attention(x, encoder_out, encoder_out, need_weights=False)
        res = self.norm1(x + y)
        y = torch.nn.functional.relu(self.fc1(res))
        y = self.fc2(y)
        return self.norm2(res + y)

POLICY_LOGIT_SCALE = float(os.environ.get("POLICY_LOGIT_SCALE", 5.0))
# value head is bare tanh -> hard-capped at +-1, so it can never represent a
# +-5 win/loss return no matter how much it trains (permanent bias, not noise).
# Scaled the same way POLICY_LOGIT_SCALE already scales the policy head below;
# a little above |WIN_REWARD| to leave headroom for the other shaping terms
# that accumulate on top of it over a game.
VALUE_SCALE = float(os.environ.get("VALUE_SCALE", 6.0))

# Model architecture -- single source of truth. Every MyModel(...) call site
# below (main model, start-model snapshot, BC eval model, opponent-pool loader,
# and the three-way playoff's best3/peak3/winner models -- 8 places total) uses
# these instead of hardcoded numbers, so changing the architecture only means
# editing these 5 values once. d_model must be evenly divisible by num_heads.
D_MODEL            = int(os.environ.get("D_MODEL", 128))
NUM_HEADS          = int(os.environ.get("NUM_HEADS", 4))
D_FEEDFORWARD      = int(os.environ.get("D_FEEDFORWARD", 256))
NUM_LAYERS_ENCODER = int(os.environ.get("NUM_LAYERS_ENCODER", 2))
NUM_LAYERS_DECODER = int(os.environ.get("NUM_LAYERS_DECODER", 1))
assert D_MODEL % NUM_HEADS == 0, f"D_MODEL={D_MODEL} must be divisible by NUM_HEADS={NUM_HEADS}"

class MyModel(torch.nn.Module):
    def __init__(self, d_model, num_heads, d_feedforward, num_layers_encoder, num_layers_decoder):
        super().__init__()
        self.d_model = d_model
        self.encoder_bag = torch.nn.EmbeddingBag(encoder_size, d_model, mode="sum")
        enc = torch.nn.TransformerEncoderLayer(d_model, num_heads, d_feedforward, 0)
        self.encoder = torch.nn.TransformerEncoder(enc, num_layers_encoder, enable_nested_tensor=False)
        self.encoder_fc = torch.nn.Linear(d_model, 1)
        self.decoder_bag = torch.nn.EmbeddingBag(decoder_size, d_model, mode="sum")
        self.decoder = torch.nn.ModuleList(DecoderLayer(d_model, num_heads, d_feedforward) for _ in range(num_layers_decoder))
        self.decoder_fc = torch.nn.Linear(d_model, 1)
    def forward(self, ie, ve, oe, idc, vdc, odc):
        v = self.encoder_bag(ie, oe, ve).reshape(-1, num_words_encoder, self.d_model).transpose(0, 1)
        batch = v.size(1)
        enc = self.encoder(v)
        value = VALUE_SCALE * torch.tanh(self.encoder_fc(enc).mean(0) / VALUE_SCALE)
        p = self.decoder_bag(idc, odc, vdc).reshape(batch, -1, self.d_model).transpose(0, 1)
        for layer in self.decoder:
            p = layer(p, enc)
        p = POLICY_LOGIT_SCALE * torch.tanh(self.decoder_fc(p).transpose(0, 1).view(batch, -1) / POLICY_LOGIT_SCALE)
        return value, p

def eval_nn(sv_enc, sv_dec, model):
    dev = next(model.parameters()).device
    value, policy = model(
        torch.tensor(sv_enc.index, dtype=torch.int32, device=dev),
        torch.tensor(sv_enc.value, dtype=torch.float32, device=dev),
        torch.tensor(sv_enc.offset, dtype=torch.int32, device=dev),
        torch.tensor(sv_dec.index, dtype=torch.int32, device=dev),
        torch.tensor(sv_dec.value, dtype=torch.float32, device=dev),
        torch.tensor(sv_dec.offset, dtype=torch.int32, device=dev))
    return value.tolist()[0][0], policy.tolist()[0]



# ============================================================================
# PPO config
# ============================================================================
os.makedirs(OUT_DIR, exist_ok=True)

LOG_GAMES  = bool(int(os.environ.get("LOG_GAMES", "1")))
LOG_DIR    = os.environ.get("LOG_DIR", "logs_out_v3")
DETAIL_DIR = os.environ.get("DETAIL_DIR", "detail_logs_v3")
VIS_DIR    = os.environ.get("VIS_DIR", "vis_logs_v3")
VIS_GAMES  = int(os.environ.get("VIS_GAMES", "10"))
if LOG_GAMES:
    os.makedirs(LOG_DIR, exist_ok=True)
_game_counter = 0

_END_REASON = {1: "prizes", 2: "deckout", 3: "no_active", 4: "card_effect"}

WIN_REWARD  = float(os.environ.get("WIN_REWARD", 5.0))
LOSS_REWARD = float(os.environ.get("LOSS_REWARD", -5.0))
GAMMA      = float(os.environ.get("GAMMA", 0.995))
TD_LAMBDA  = float(os.environ.get("TD_LAMBDA", 0.95))  # GAE(lambda) blend for the value-loss target
N_PRIZES   = 6

# ── Reward system: 6 locked terms, no training-time decay ──────────────────
# 1. Win/loss: WIN_REWARD/LOSS_REWARD above, terminal.
# 2. Prize differential (potential-based, telescopes to 0): game-phase scaled
#    instead of decayed -- weight grows from PRIZE_SCALE_MIN to PRIZE_SCALE_MAX
#    as the leading side's remaining prizes fall toward 0.
PRIZE_WEIGHT    = float(os.environ.get("PRIZE_WEIGHT", 0.60))
PRIZE_SCALE_MIN = float(os.environ.get("PRIZE_SCALE_MIN", 0.5))
PRIZE_SCALE_MAX = float(os.environ.get("PRIZE_SCALE_MAX", 2.0))

# 3. Hand size (direct delta, zero-sum, capped): pays HAND_WEIGHT x the
#    change in clamp(my_hand - min(opp_hand,15), +-HAND_CLAMP) between this
#    side's consecutive decisions, but ONLY while MY OWN hand is below the
#    15-card cap on both readings. Once my hand reaches 15 the term goes
#    fully silent -- entering the cap, sitting at it, and dropping back below
#    it all pay exactly 0 (the stored baseline is cleared at the cap and
#    re-baselined on the first below-cap reading). An earlier potential-based
#    version zeroed phi at the cap, but a potential's boundary crossing fires
#    the entire accumulated differential as a one-shot penalty for drawing
#    the 15th card -- structurally unfixable while it stays a potential, so
#    it's a direct term now, same conversion the opp-HP term went through.
#    Credited to the previous decision (the draw/play that caused it).
HAND_CAP    = 15
HAND_WEIGHT = float(os.environ.get("HAND_WEIGHT", 0.001))
HAND_CLAMP  = float(os.environ.get("HAND_CLAMP", 10.0))

# 4. Board development (direct, non-decaying): milestone bonuses for the
#    deck's key evolution lines, tapered by turn number -- full value if hit
#    on/before MILESTONE_TURN_EARLY, floor value if hit at/after
#    MILESTONE_TURN_LATE, linear between. Card IDs are from PILOT_DECK.
#    Alakazam gets an extra "2nd simultaneously on board" bonus on top of its
#    unconditional per-evolution reward; Dunsparce (the BASIC form, not
#    Dudunsparce) gets the same concept. BOTH "2nd X" bonuses are detected by
#    polling board state with a rising-edge-from-below check (fires only when
#    the count reaches exactly 2 from below 2) -- never on a 3->2 drop such as
#    one of three copies getting KO'd, and re-triggerable only after a genuine
#    dip below 2. Not tied to EVOLVE log events: scan-time board counts lag
#    the actual evolve moment by a window, which mis-fires when a KO lands in
#    the same window.
#    ALAKAZAM_ONLINE is flat (early==late): evolving into Alakazam at ANY
#    point must always outrank the 2nd-Alakazam extra bonus (0.003) --
#    tapering it down to 0.002 late-game would let the 2nd-simultaneous bonus
#    exceed the base "online" reward, an inverted ordering.
ABRA_ID, KADABRA_ID, ALAKAZAM_ID = 741, 742, 743
DUNSPARCE_ID, DUDUNSPARCE_ID     = 305, 66
ALAKAZAM_ONLINE_EARLY = float(os.environ.get("ALAKAZAM_ONLINE_EARLY", 0.005))
ALAKAZAM_ONLINE_LATE  = float(os.environ.get("ALAKAZAM_ONLINE_LATE",  0.005))
SECOND_ALAKAZAM_EARLY = float(os.environ.get("SECOND_ALAKAZAM_EARLY", 0.003))
SECOND_ALAKAZAM_LATE  = float(os.environ.get("SECOND_ALAKAZAM_LATE",  0.003))
DUDUNSPARCE_EVO_EARLY = float(os.environ.get("DUDUNSPARCE_EVO_EARLY", 0.003))
DUDUNSPARCE_EVO_LATE  = float(os.environ.get("DUDUNSPARCE_EVO_LATE",  0.0015))
SECOND_DUNSPARCE_EARLY = float(os.environ.get("SECOND_DUNSPARCE_EARLY", 0.0015))
SECOND_DUNSPARCE_LATE  = float(os.environ.get("SECOND_DUNSPARCE_LATE",  0.0015))
MILESTONE_TURN_EARLY  = float(os.environ.get("MILESTONE_TURN_EARLY", 4.0))
MILESTONE_TURN_LATE   = float(os.environ.get("MILESTONE_TURN_LATE",  10.0))

# 5. Energy placement (direct, non-decaying): overstacking non-Enriching
#    energy onto the Abra/Kadabra/Alakazam attacker line fires on every 2nd+
#    attach PER POKEMON (per physical mon on board, not once per game --
#    each fresh copy gets its own 1st-bonus/overstack treatment); non-
#    Enriching energy on the Dunsparce/Dudunsparce line fires every time;
#    recycling Enriching Energy: the only way this deck recycles it is via
#    Dudunsparce's ability, which shuffles itself + attached cards back into
#    the deck -- and since evolving preserves attached energy, attaching it
#    to the BASIC Dunsparce before it evolves counts too (it just rides along
#    into the loop once Dudunsparce is reached). A 2nd+ Enriching attach onto
#    either Dunsparce or Dudunsparce this game implies the loop already fired
#    once. Rewarded from the 2nd attach onward, capped at RECYCLE_FIRE_CAP
#    fires per side per game (the loop is self-sustaining -- attach, ability
#    shuffles it + itself back into deck, redraw, reattach -- so leaving it
#    uncapped lets it out-earn a late-game prize card repeatedly for stalling).
#    The n_line lookup below (first-line/overstack) counts only NON-Enriching
#    energy on the attacker line -- Enriching provides {C}, not the {P} these
#    attacks actually need, so it shouldn't count toward "this mon is
#    stacked" the way a real {P} energy does. The whole energy-placement term
#    is gated on the attached card's CardType actually being energy (5 or 6):
#    ATTACH also covers Pokemon Tools (e.g. Handheld Fan), which reach the
#    same log type -- without this gate, attaching a Tool to an
#    already-energized mon was silently reading that mon's EXISTING energy
#    count and firing first-line/overstack for a decision that wasn't about
#    energy at all (found and fixed via live ground-truth reconciliation).
ENRICHING_ENERGY_ID = 13
TELEPATH_ENERGY_ID  = 19    # Telepath Psychic Energy (verified by name lookup)
WONDROUS_PATCH_ID   = 1146  # Trainer: reattaches a Basic {P} Energy from discard to a benched {P} mon

# ── Dota-2-style escalating prize rewards (event-based, replaces phi_prize) ──
# PRIZE_VALUES[n-1] = reward for taking your Nth prize; the 6th (game-winning)
# prize is worth a full +1.0 on top of the +1.0 terminal win. Taking m prizes
# at once pays m * value(median prize index), interpolating at half-indices.
# Opponent prize-takes pay the exact mirror (negative), so the term is zero-sum.
PRIZE_VALUES = [0.17, 0.27, 0.40, 0.53, 0.73, 1.00]


def _prize_median_value(first_n, last_n):
    """Value at the median of prize indices first_n..last_n (1-based, inclusive).
    Half-index medians average the two adjacent values."""
    med2 = first_n + last_n            # 2 * median
    if med2 % 2 == 0:
        return PRIZE_VALUES[min(med2 // 2, len(PRIZE_VALUES)) - 1]
    lo = min(med2 // 2, len(PRIZE_VALUES)) - 1
    hi = min(med2 // 2 + 1, len(PRIZE_VALUES)) - 1
    return 0.5 * (PRIZE_VALUES[lo] + PRIZE_VALUES[hi])


# ── Heuristic action masks (stateless subset; HEURISTICS=0 disables) ─────────
# Enforced at action-selection time in reinforce_agent -- self-play training,
# eval, and any caller alike. FORBID rules mask actions before the softmax;
# if masking would leave nothing legal, the mask is dropped entirely (never
# forfeit). Covered here: Enriching->attacker (H7), Telepath->Dunsparce line
# (H1), non-Enriching->Dunsparce line (H14, ex-wrong_line), overstack 2nd+
# energy on an attacker (H13, ex-overstack), Abra/Dunsparce retreat (H5/H6),
# Kadabra-evolve masked while Dudunsparce evolve available (H8), and forced
# ATTACK over END with a loaded attacker when only those two remain (H3).
HEURISTICS_ON = os.environ.get("HEURISTICS", "1") == "1"
OVERSTACK_COST     = float(os.environ.get("OVERSTACK_COST",     -0.02))
FIRST_LINE_ENERGY_BONUS = float(os.environ.get("FIRST_LINE_ENERGY_BONUS", 0.005))
WRONG_LINE_PENALTY = float(os.environ.get("WRONG_LINE_PENALTY", -0.005))
RECYCLE_BONUS      = float(os.environ.get("RECYCLE_BONUS",       0.02))
RECYCLE_FIRE_CAP   = int(os.environ.get("RECYCLE_FIRE_CAP", 3))

# 6. KO value (direct, non-decaying, BONUS-ONLY): monotonic in the KO'd
#    Pokemon's development (basic=least, stage2=most; blends evolution stage
#    with energy attached). Fires ONLY for the side that lands the KO --
#    losing your own Pokemon carries NO penalty from this term. Deliberate:
#    a self-penalty makes "attack now and let it die" trades look worse than
#    retreat-hiding a damaged attacker (the same failure mode the HP and
#    hand terms were reworked to avoid), and the real cost of losing a mon
#    is already priced in via phi_prize (opponent takes a prize).
KO_BONUS_MAX = float(os.environ.get("KO_BONUS_MAX", 0.015))

# 7. Opponent-active damage delta (direct, one-sided): pays HP_WEIGHT x the
#    hp%% drop observed on the opponent's active BETWEEN this side's
#    consecutive decisions, but ONLY when it's the SAME physical Pokemon
#    (matched by serial). KO transitions structurally cannot move this term:
#    a KO'd mon's serial vanishes from the board (nothing to compare), and
#    the replacement's first sighting just sets a baseline -- the KO itself
#    is already priced by ko_bonus + phi_prize. Same for retreat swaps
#    (serial persists with its damage; re-baselines seamlessly). Deliberately
#    never reads MY OWN side's HP: any term that does rewards retreating a
#    damaged attacker to hide it, which is exactly wrong when the correct
#    play is "attack now and let it die". Signed: opponent healing the same
#    standing active claws the credit back. Bounded: one full HP bar of one
#    mon = HP_WEIGHT total; credited to the previous decision (the attack).
HP_WEIGHT = float(os.environ.get("HP_WEIGHT", 0.001))

DIAG_KEYS = ("hand_delta_sum", "prize_phi_sum", "hp_dmg_sum", "alakazam_fires", "second_alakazam_fires",
             "dudunsparce_fires", "second_dunsparce_fires", "first_line_energy_fires", "overstack_fires",
             "wrong_line_fires", "recycle_fires", "ko_bonus_sum")

def _empty_diag():
    return {k: 0.0 for k in DIAG_KEYS}

def _milestone_scale(turn, early_val, late_val):
    if turn <= MILESTONE_TURN_EARLY:
        return early_val
    if turn >= MILESTONE_TURN_LATE:
        return late_val
    frac = (turn - MILESTONE_TURN_EARLY) / (MILESTONE_TURN_LATE - MILESTONE_TURN_EARLY)
    return early_val + (late_val - early_val) * frac

def _dev_score(card_id, energy_count):
    """0 (bare basic, no energy) .. 1 (stage2, 3+ energy attached), monotonic in stage and energy."""
    c = card_table.get(card_id)
    if c is None:
        return 0.0
    stage_val = 1.0 if c.stage2 else (0.5 if c.stage1 else 0.0)
    energy_val = min(energy_count / 3.0, 1.0)
    return max(0.0, min(1.0, 0.5 * stage_val + 0.5 * energy_val))

def _board_energy_by_serial(obs):
    out = {0: {}, 1: {}}
    for pi, ps in enumerate(obs["current"].get("players") or []):
        for mon in list(ps.get("active") or []) + list(ps.get("bench") or []):
            if mon and mon.get("serial") is not None:
                out[pi][mon["serial"]] = len(mon.get("energyCards") or [])
    return out

def _active_serial_pct(ps):
    """(serial, hp/maxHp) of the active Pokemon, or None if slot empty/facedown."""
    act = ps.get("active") or []
    mon = act[0] if act else None
    if not mon or not mon.get("maxHp") or mon.get("serial") is None:
        return None
    return mon["serial"], mon["hp"] / mon["maxHp"]

def _count_card_on_board(obs, side, card_id):
    ps = obs["current"]["players"][side]
    return sum(1 for mon in list(ps.get("active") or []) + list(ps.get("bench") or [])
               if mon and mon.get("id") == card_id)

# cardfeat-style protection: BC_WEIGHTS looks for a v3-specific filename that
# cannot exist yet, so a v2/cardfeat BC checkpoint (same tensor shapes, different
# index meaning) can never get silently loaded here.
#
# Resolved here (moved up from below) BEFORE IS_RESUME/LR/ENTROPY_COEF_FINAL are
# read, because IS_RESUME must reflect whether a checkpoint was ACTUALLY found --
# not just whether the RESUME_WEIGHTS env var happened to be set. Previously these
# could disagree: RESUME_WEIGHTS defaults its search name to "arihan_ppo_v3.pth"
# even with no env var set, so an auto-found checkpoint would silently resume
# training while IS_RESUME stayed False and handed it the fresh-run LR/entropy
# defaults instead of the resume-tuned ones.
BC_WEIGHTS      = _find_weights("rr_model_bc_v3.pth")
_resume_name    = os.environ.get("RESUME_WEIGHTS", "arihan_ppo_v3.pth")
RESUME_WEIGHTS  = _find_weights(_resume_name) if _resume_name else None

IS_RESUME = RESUME_WEIGHTS is not None
LR                   = float(os.environ.get("LR", 3e-5 if IS_RESUME else 1e-4))
LR_FINAL             = float(os.environ.get("LR_FINAL", 1e-5))
LR_DECAY_START_FRAC  = float(os.environ.get("LR_DECAY_START_FRAC", 0.55))
GRAD_CLIP        = 1.0
GAMES_PER_ROUND  = int(os.environ.get("GAMES_PER_ROUND", 80))
MAX_HOURS        = float(os.environ.get("MAX_HOURS", 11.0))
CHECKPOINT_EVERY = int(os.environ.get("CHECKPOINT_EVERY", 5))
BC_EVAL_EVERY    = int(os.environ.get("BC_EVAL_EVERY",   50))
CKPT_EVAL_EVERY  = int(os.environ.get("CKPT_EVAL_EVERY", 50))
EVAL_GAMES       = int(os.environ.get("EVAL_GAMES", 500))
CKPT_EVAL_GAMES  = int(os.environ.get("CKPT_EVAL_GAMES", 500))
EVAL_MAX_TURNS     = int(os.environ.get("EVAL_MAX_TURNS", 250))
EVAL_MAX_DECISIONS = int(os.environ.get("EVAL_MAX_DECISIONS", 2000))
TRAIN_MAX_TURNS    = int(os.environ.get("TRAIN_MAX_TURNS", 250))
PLAYOFF_GAMES    = int(os.environ.get("PLAYOFF_GAMES", 500))
FINAL_EVAL       = bool(int(os.environ.get("FINAL_EVAL", "1")))
PPO_EPOCHS       = int(os.environ.get("PPO_EPOCHS",   2))
CLIP_EPS         = float(os.environ.get("CLIP_EPS",   0.2))
VALUE_COEF       = float(os.environ.get("VALUE_COEF", 0.5))
ENTROPY_COEF     = float(os.environ.get("ENTROPY_COEF", 0.02))
ENTROPY_COEF_FINAL = float(os.environ.get("ENTROPY_COEF_FINAL", 0.0005 if IS_RESUME else 0.002))
MINIBATCH_SIZE   = int(os.environ.get("MINIBATCH_SIZE", 2048))
N_WORKERS           = int(os.environ.get("N_WORKERS", os.cpu_count() or 2))
LOG_GAMES_PER_ROUND = int(os.environ.get("LOG_GAMES_PER_ROUND", 0))
DETAIL_GAMES        = int(os.environ.get("DETAIL_GAMES", 10))
# Fixed round-level self-play/start-model split: 1 round in every
# START_OPP_ROUND_MOD is played ENTIRELY vs the frozen starting weights
# (ckpt1.pth), the rest are entirely self-play. At the default of 5 this is an
# 80% self / 20% vs-start split held constant for the whole run (no rolling
# checkpoint pool, no per-game randomness -- the split is per-round and exact).
START_OPP_ROUND_MOD = int(os.environ.get("START_OPP_ROUND_MOD", 5))
START_ANCHOR_FRAC = float(os.environ.get("START_ANCHOR_FRAC", 0.5))

# ── TrueSkill-weighted vs-start gradient scaling ────────────────────────────
# As the current model pulls ahead of the frozen start model, beating it stops
# being informative -- a bidirectional Bayesian TrueSkill rating (Herbrich et
# al. 2006) is kept for "current model" vs "start model", refreshed from the
# periodic CKPT_EVAL_EVERY eval-vs-start win/loss counts (clean greedy-play
# signal, not noisy exploration-driven training games). The resulting win
# probability P is turned into a loss-scale via 4*P*(1-P): 1.0 at true parity,
# decaying to 0 as the skill gap grows either direction. This scale multiplies
# ONLY the policy+value loss of vs-start rounds (self-play rounds are always
# full-weight -- both sides are the same current-skill model by construction).
TS_MU0    = 25.0
TS_SIGMA0 = 25.0 / 3.0
TS_BETA   = TS_SIGMA0 / 2.0
TS_TAU    = TS_SIGMA0 / 100.0


def _ts_v_win(t):
    denom = 0.5 * (1.0 + math.erf(t / math.sqrt(2.0)))
    if denom < 1e-10:
        return -t
    return (1.0 / math.sqrt(2.0 * math.pi)) * math.exp(-0.5 * t * t) / denom


def _ts_w_win(t):
    v = _ts_v_win(t)
    return v * (v + t)


def _trueskill_update_1v1(mu_w, sigma_w, mu_l, sigma_l, beta=TS_BETA, tau=TS_TAU):
    """One game's Bayesian update: mu_w/sigma_w is the WINNER, mu_l/sigma_l the LOSER."""
    sigma_w = math.sqrt(sigma_w ** 2 + tau ** 2)
    sigma_l = math.sqrt(sigma_l ** 2 + tau ** 2)
    c = math.sqrt(sigma_w ** 2 + sigma_l ** 2 + 2.0 * beta ** 2)
    t = (mu_w - mu_l) / c
    v = _ts_v_win(t)
    w = _ts_w_win(t)
    mu_w_new = mu_w + (sigma_w ** 2 / c) * v
    mu_l_new = mu_l - (sigma_l ** 2 / c) * v
    sigma_w_new = math.sqrt(max(sigma_w ** 2 * (1.0 - (sigma_w ** 2 / c ** 2) * w), 1e-6))
    sigma_l_new = math.sqrt(max(sigma_l ** 2 * (1.0 - (sigma_l ** 2 / c ** 2) * w), 1e-6))
    return mu_w_new, sigma_w_new, mu_l_new, sigma_l_new


def _trueskill_win_prob(mu_a, sigma_a, mu_b, sigma_b, beta=TS_BETA):
    c = math.sqrt(2.0 * beta ** 2 + sigma_a ** 2 + sigma_b ** 2)
    return 0.5 * (1.0 + math.erf((mu_a - mu_b) / (c * math.sqrt(2.0))))


# Persisted across Kaggle sessions the same way RESUME_WEIGHTS is: searched via
# _find() across /kaggle/input, /kaggle/working, and cwd, so attaching a prior
# session's out/ directory as the next session's input dataset picks it up.
TRUESKILL_STATE_NAME = "garchomp_trueskill.json"


def _load_trueskill_state():
    p = _find(TRUESKILL_STATE_NAME, required=False)
    if not p and TRUESKILL_STATE_NAME.endswith(".json"):
        # tolerate a .txt-renamed re-upload (Kaggle dataset uploads sometimes
        # get their extension changed) -- content is the same JSON either way
        p = _find(TRUESKILL_STATE_NAME[:-len(".json")] + ".txt", required=False)
    if not p:
        return TS_MU0, TS_SIGMA0, TS_MU0, TS_SIGMA0, False
    with open(p, "r", encoding="utf-8") as f:
        d = json.load(f)
    return d["mu"], d["sigma"], d["mu_start"], d["sigma_start"], True


def _save_trueskill_state(mu, sigma, mu_start, sigma_start):
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, TRUESKILL_STATE_NAME), "w", encoding="utf-8") as f:
        json.dump({"mu": mu, "sigma": sigma, "mu_start": mu_start, "sigma_start": sigma_start}, f)


# LR/entropy decay is a single 0..1 progress fraction (_decay_frac below) that
# both curves are derived from. Persisted the same way as TrueSkill state so a
# NEW session's clock (elapsed=0 again) doesn't silently re-inflate entropy/lr
# back to their session-start values -- it resumes the anneal from wherever
# the last session actually left off, then keeps climbing from there.
ANNEAL_STATE_NAME = "garchomp_anneal.json"


def _load_anneal_state():
    p = _find(ANNEAL_STATE_NAME, required=False)
    if not p and ANNEAL_STATE_NAME.endswith(".json"):
        p = _find(ANNEAL_STATE_NAME[:-len(".json")] + ".txt", required=False)
    if not p:
        return 0.0, False
    with open(p, "r", encoding="utf-8") as f:
        d = json.load(f)
    return float(d["decay_frac"]), True


def _save_anneal_state(decay_frac):
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, ANNEAL_STATE_NAME), "w", encoding="utf-8") as f:
        json.dump({"decay_frac": decay_frac}, f)


# ============================================================================
# Training-curve logging + live PNG plots (policy/value/entropy loss).
# Same persist-and-resume pattern as TrueSkill/anneal state above: the CSV is
# searched for via _find() so a re-attached out/ dataset picks up where the
# last session's curve left off instead of restarting the x-axis at 0 -- round
# and game counts here are CUMULATIVE across every session, not per-session.
# Three separate PNGs (never one combined plot) so each metric gets its own
# y-axis scale instead of being squashed by the other two. Written every round
# (not just at clean shutdown) so a taskkill mid-run still leaves current PNGs.
# ============================================================================
METRICS_LOG_NAME = "garchomp_metrics.csv"
PLOT_EVERY = int(os.environ.get("PLOT_EVERY", 1))


def _load_metrics_history():
    p = _find(METRICS_LOG_NAME, required=False)
    if not p:
        return []
    rows = []
    with open(p, "r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows.append({
                "round":        int(row["round"]),
                "games":        int(row["games"]),
                "policy_loss":  float(row["policy_loss"]),
                "value_loss":   float(row["value_loss"]),
                "entropy_loss": float(row["entropy_loss"]),
            })
    return rows


def _save_plot(xs, ys, xlabel, ylabel, title, path, color):
    plt.figure(figsize=(9, 4.5))
    plt.plot(xs, ys, linewidth=0.8, color=color)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=100)
    plt.close()


# ============================================================================
# Action enumeration + the PPO agent
# ============================================================================
def enumerate_actions(obs):
    actions = []
    indices = list(range(obs.select.maxCount))
    for _ in range(64):
        actions.append(indices.copy())
        for i in range(len(indices)):
            idx = len(indices) - i - 1
            if indices[idx] < len(obs.select.option) - i - 1:
                indices[idx] += 1
                for j in range(idx + 1, len(indices)):
                    indices[j] = indices[j - 1] + 1
                break
        else:
            break
    return actions


def policy_scores(sv_enc, sv_dec, model):
    dev = next(model.parameters()).device
    value, p = model(
        torch.tensor(sv_enc.index, dtype=torch.int32, device=dev),
        torch.tensor(sv_enc.value, dtype=torch.float32, device=dev),
        torch.tensor(sv_enc.offset, dtype=torch.int32, device=dev),
        torch.tensor(sv_dec.index, dtype=torch.int32, device=dev),
        torch.tensor(sv_dec.value, dtype=torch.float32, device=dev),
        torch.tensor(sv_dec.offset, dtype=torch.int32, device=dev))
    return p[0], value[0][0]


class RSample:
    __slots__ = ("sv_enc", "sv_dec", "action", "phi", "cost", "ret", "val", "log_prob_old")
    def __init__(self, sv_enc, sv_dec, action, log_prob_old=0.0, val=0.0):
        self.sv_enc = sv_enc; self.sv_dec = sv_dec; self.action = action
        self.phi = 0.0; self.cost = 0.0; self.ret = 0.0; self.val = val; self.log_prob_old = log_prob_old


def _heuristic_allowed(obs, group_actions):
    """Stateless heuristic FORBID/restrict rules (H1,H3,H5,H6,H7,H8,H13,H14).
    Returns the list of allowed group indices. Never returns empty: if masking
    would remove every option, the mask is dropped (play unmasked, never forfeit)."""
    n = len(group_actions)
    if n <= 1:
        return list(range(n))
    yi = obs.current.yourIndex
    ps = obs.current.players[yi]
    active = ps.active[0] if (len(ps.active) > 0 and ps.active[0] is not None) else None
    kinds = []
    has_dudun_evolve = False
    for grp in group_actions:
        act = grp[0]
        kind, extra = "other", None
        if len(act) == 1:
            o = obs.select.option[act[0]]
            t = o.type
            if t == OptionType.RETREAT:  kind = "retreat"
            elif t == OptionType.ATTACK: kind = "attack"
            elif t == OptionType.END:    kind = "end"
            elif t == OptionType.EVOLVE:
                card = get_card(obs, o.area, o.index, yi)
                kind, extra = "evolve", (card.id if card is not None else None)
                if extra == DUDUNSPARCE_ID:
                    has_dudun_evolve = True
            elif t == OptionType.ATTACH:
                e = get_card(obs, o.area, o.index, yi)
                tgtm = get_card(obs, o.inPlayArea, o.inPlayIndex, yi)
                kind, extra = "attach", (e.id if e is not None else None, tgtm)
        kinds.append((kind, extra))
    allowed = []
    for gi, (kind, extra) in enumerate(kinds):
        drop = False
        if kind == "retreat" and active is not None and active.id in (ABRA_ID, DUNSPARCE_ID):
            drop = True                                    # H5/H6: never retreat Abra/Dunsparce
        elif kind == "evolve" and extra == KADABRA_ID and has_dudun_evolve:
            drop = True                                    # H8: Dudunsparce evolve dominates
        elif kind == "attach" and extra is not None:
            eid, tgtm = extra
            tid = tgtm.id if tgtm is not None else None
            ec = card_table.get(eid)
            is_energy = ec is not None and ec.cardType in (5, 6)
            if eid == ENRICHING_ENERGY_ID and tid in (ABRA_ID, KADABRA_ID, ALAKAZAM_ID):
                drop = True                                # H7: Enriching never on attackers
            elif eid == TELEPATH_ENERGY_ID and tid in (DUNSPARCE_ID, DUDUNSPARCE_ID):
                drop = True                                # H1: Telepath never on Dunsparce line
            elif is_energy and eid != ENRICHING_ENERGY_ID and tid in (DUNSPARCE_ID, DUDUNSPARCE_ID):
                drop = True                                # H14: wrong-line (ex reward penalty)
            elif is_energy and eid != ENRICHING_ENERGY_ID and tid in (ABRA_ID, KADABRA_ID, ALAKAZAM_ID):
                n_line = sum(1 for x in (tgtm.energyCards or []) if x.id != ENRICHING_ENERGY_ID)
                if n_line >= 1:
                    drop = True                            # H13: overstack (ex reward penalty)
        if not drop:
            allowed.append(gi)
    if not allowed:
        return list(range(n))
    # H3: loaded attacker active and only {ATTACK, END} remain -> restrict to attacks.
    # Alakazam/Kadabra ONLY -- Abra excluded (never had it) and Dunsparce now
    # excluded too (user correction: Dunsparce is a support piece, not meant
    # to be forced into attacking just because it happens to hold energy).
    if active is not None and active.id in (ALAKAZAM_ID, KADABRA_ID) \
            and len(active.energyCards or []) >= 1:
        atk = [gi for gi in allowed if kinds[gi][0] == "attack"]
        if atk and all(kinds[gi][0] in ("attack", "end") for gi in allowed):
            return atk
    return allowed


def reinforce_agent(obs_dict, your_deck, model, greedy=False, obs_obj=None):
    obs = obs_obj if obs_obj is not None else to_observation_class(obs_dict)
    actions = enumerate_actions(obs)
    sv_enc = get_encoder_input(obs, your_deck)
    sv_dec, group_actions = get_decoder_input(obs, actions)
    with torch.no_grad():
        scores, value = policy_scores(sv_enc, sv_dec, model)
        probs = torch.softmax(scores, dim=0)
    if HEURISTICS_ON:
        allowed = _heuristic_allowed(obs, group_actions)
        if len(allowed) < len(group_actions):
            # guided sampling: choose only among heuristic-allowed actions, but
            # store the UNMASKED log-prob of the chosen action so ppo_update's
            # ratio (which log_softmaxes over ALL actions) is exactly 1 at the
            # first epoch. The masking then acts as an off-policy data filter
            # steering collection away from known-bad moves rather than a
            # distribution change the update must correct for.
            sub = torch.tensor(allowed)
            subp = probs[sub]
            if float(subp.sum()) <= 0:
                a = allowed[0]
            elif greedy:
                a = allowed[int(torch.argmax(subp))]
            else:
                a = allowed[int(torch.multinomial(subp / subp.sum(), 1))]
            lp = float(torch.log(probs[a].clamp_min(1e-9)))
            return group_actions[a][0], RSample(sv_enc, sv_dec, a, lp, val=float(value))
    a = int(torch.argmax(probs)) if greedy else int(torch.multinomial(probs, 1))
    lp = float(torch.log(probs[a].clamp_min(1e-9)))
    return group_actions[a][0], RSample(sv_enc, sv_dec, a, lp, val=float(value))


def random_agent(obs_dict):
    obs = to_observation_class(obs_dict)
    n, k = len(obs.select.option), obs.select.maxCount
    return random.sample(range(n), min(k, n)) if n > 0 else []


def _lite_mons(lst):
    return [{"hp": m.get("hp"), "energies": list(m.get("energies") or [])}
            for m in (lst or []) if m]


def _lite_player(p):
    return {
        "active": _lite_mons(p.get("active")),
        "bench": _lite_mons(p.get("bench")),
        "handCount": p.get("handCount", len(p.get("hand") or [])),
        "deckCount": p.get("deckCount", 0),
        "prize": [None] * len(p.get("prize") or []),
    }


def _lite_step(obs, action, side):
    cur = obs["current"]
    players = cur.get("players") or []
    sel = obs.get("select") or {}
    step = [None, None]
    step[side] = {
        "observation": {
            "current": {
                "turn": cur.get("turn"),
                "yourIndex": cur.get("yourIndex"),
                "result": cur.get("result"),
                "energyAttached": cur.get("energyAttached"),
                "players": [_lite_player(p) for p in players],
            },
            "select": {
                "type": sel.get("type"),
                "context": sel.get("context"),
                "option": [{"type": o.get("type")} for o in (sel.get("option") or [])],
            },
        },
        "action": action,
    }
    return step


def _full_step(obs, action, side, known_hand, revealed_prizes):
    cur = obs["current"]
    players = cur.get("players") or []
    stored = []
    for pi in range(len(players)):
        p = dict(players[pi])
        if known_hand.get(pi) is not None:
            p["hand"] = known_hand[pi]
        p["revealedPrizes"] = list(revealed_prizes.get(pi, []))
        stored.append(p)
    stored_cur = dict(cur)
    stored_cur["players"] = stored
    step = [None, None]
    step[side] = {
        "observation": {"current": stored_cur,
                        "select": obs.get("select"),
                        "logs": obs.get("logs")},
        "action": action,
    }
    return step


# ============================================================================
# Self-play game -> PPO returns (win/loss + the 6 locked reward terms, gamma=0.995)
# ============================================================================
def play_one_game(model, sample_list, log=False, game_id=None,
                  detail="lite", log_dir=None, opp_model=None, learner_side=None):
    global _game_counter
    obs, start = battle_start(PILOT_DECK, PILOT_DECK)
    if start.errorPlayer >= 0:
        return None, 0.0, _empty_diag()
    samples = [[], []]
    steps = [] if log else None
    known_hand = {0: None, 1: None}
    revealed_prizes = {0: [], 1: []}
    diag = _empty_diag()
    _dudunsparce_enriching_count = [0, 0]  # Enriching-Energy-on-Dunsparce/Dudunsparce-line attaches this game, per side
    _recycle_fire_count = [0, 0]  # recycle bonus fires this game, per side -- capped at RECYCLE_FIRE_CAP
    # PLAY(Wondrous Patch) seen but not yet matched to its effect-ATTACH.
    # MUST persist across the whole game (not reset per window/call): traced
    # a real game and confirmed the resulting ATTACH(cardId=5,...) log lands
    # in a LATER, separate observer window than the PLAY log -- e.g. PLAY at
    # decision 114, ATTACH at decision 116 for that same side -- never in the
    # same window. A per-call-local counter can never catch this pairing.
    _wondrous_patch_pending = [0, 0]
    _dunsparce_count_prev = [0, 0]  # basic-Dunsparce on-board count, last decision -- for the "2nd Dunsparce" rising-edge check
    _alakazam_count_prev  = [0, 0]  # Alakazam on-board count, last decision -- same rising-edge mechanism for the "2nd Alakazam" bonus
    # observer side -> {opp-active serial: hp% last seen while active}. For the
    # damage-delta reward: only a SAME-serial hp% drop pays out, so a KO
    # (serial vanishes) or a fresh replacement (first sight = baseline) can
    # never move this term. Serials are match-unique and survive retreat.
    _opp_hp_seen = [{}, {}]
    # observer side -> last below-cap hand-differential value (None while the
    # side's own hand is at/over the 15-card cap, forcing a silent re-baseline
    # on the first below-cap reading).
    _hand_d_prev = [None, None]
    # per-side remaining-prize trackers for the event-based escalating prize
    # rewards: [my remaining as last seen by side, opp remaining as last seen
    # by side]. A drop in my count = I took prizes (positive, escalating); a
    # drop in the opp count = they took prizes (negative mirror).
    _prize_rem_prev     = [N_PRIZES, N_PRIZES]
    _opp_prize_rem_prev = [N_PRIZES, N_PRIZES]

    def _settle_prizes(side, cur_obs, tgt_sample):
        """Event-based escalating prize rewards (Dota-tower-style). Fires on any
        drop in either side's remaining-prize count since this side last looked:
        my drop -> +m * value(median prize index taken), opp drop -> exact
        negative mirror. Called at BOTH observation points (top-of-decision for
        opponent-turn takes, post-select for own-action takes) -- the shared
        trackers guarantee each take pays exactly once. Post-select also runs on
        the terminal observation, so the game-winning 6th prize (+1.0) fires."""
        my_rem  = len(cur_obs["current"]["players"][side]["prize"])
        opp_rem = len(cur_obs["current"]["players"][1 - side]["prize"])
        if my_rem < _prize_rem_prev[side]:
            taken_before = N_PRIZES - _prize_rem_prev[side]
            m = _prize_rem_prev[side] - my_rem
            val = sum(PRIZE_VALUES[i] for i in range(taken_before, min(taken_before + m, len(PRIZE_VALUES))))
            if tgt_sample is not None:
                tgt_sample.cost += val
            diag["prize_phi_sum"] += val   # diag key reused: now logs prize-EVENT sum
            _prize_rem_prev[side] = my_rem
        if opp_rem < _opp_prize_rem_prev[side]:
            taken_before = N_PRIZES - _opp_prize_rem_prev[side]
            m = _opp_prize_rem_prev[side] - opp_rem
            val = sum(PRIZE_VALUES[i] for i in range(taken_before, min(taken_before + m, len(PRIZE_VALUES))))
            if tgt_sample is not None:
                tgt_sample.cost -= val
            diag["prize_phi_sum"] -= val
            _opp_prize_rem_prev[side] = opp_rem
    # serial -> last-seen attached-energy count, rolling across the whole game
    # (never deleted; serials are match-unique). Needed because a KO'd
    # Pokemon's energy must be read from BEFORE it left the board.
    _energy_seen = {0: {}, 1: {}}

    def _scan_observer_window(cur_obs):
        """Process reward-relevant log events from cur_obs, exactly once each.

        The engine's obs["logs"] is a PER-OBSERVER window: each observation
        contains every event since THAT player's previous observation, so
        every game event appears exactly twice across the two players'
        observation streams (once per stream) -- verified empirically. The
        old approach scanned every post-action observation with the ACTOR's
        p==side filter, which re-processed the actor's whole turn whenever
        the next observation was the opponent's backlog handoff, silently
        double-paying every attach/evolve/KO reward (~1.99x measured).

        This scans each observation once as its OBSERVER's window: own-caused
        events (p == observer) are attributed to samples[observer][-1] --
        exact, because precisely one observer decision occurs between two
        consecutive observations of the same player. KO events are handled
        per-role: my mon died (p == observer) -> penalty here; their mon died
        (p != observer) -> bonus here; the other player's stream delivers
        their own role, so no mirror write into the other side's samples is
        needed (the old mirror is gone)."""
        obs_side = cur_obs["current"]["yourIndex"]
        if not samples[obs_side]:
            return
        tgt = samples[obs_side][-1]
        turn_now = cur_obs["current"]["turn"]
        for l in (cur_obs.get("logs") or []):
            ltype = l.get("type")
            p = l.get("playerIndex")
            if p not in (0, 1):
                continue
            if ltype == 10 and p == obs_side and l.get("cardId") == WONDROUS_PATCH_ID:
                # Wondrous Patch's own effect reattaches a Basic {P} Energy
                # from discard as its own SEPARATE ATTACH log entry, arriving
                # in a LATER observer window (not this one) -- track it in the
                # persistent per-side counter so that later attach can be
                # exempted (it's the card's effect, not a manual placement
                # decision, so it shouldn't earn/cost first-line/overstack).
                _wondrous_patch_pending[obs_side] += 1
            elif ltype == 11 and p == obs_side:  # ATTACH by the observer's own last action
                energy_id = l.get("cardId")
                target_id = l.get("cardIdTarget")
                _attached_card = card_table.get(energy_id)
                # ATTACH covers ANY card attaching to a Pokemon -- energy AND
                # Pokemon Tools both use this same log type (confirmed live:
                # Handheld Fan, a Tool, was reaching the energy-placement
                # accounting below and firing FIRST_LINE/OVERSTACK based on
                # whatever real energy the target already happened to have,
                # even though attaching a Tool is not an energy decision at
                # all). Gate the whole energy-placement term on the attached
                # card actually being an energy card (CardType 5=BASIC_ENERGY,
                # 6=SPECIAL_ENERGY) -- anything else (Tools, etc.) is entirely
                # out of scope for this reward term, same as it already is for
                # Genesect/Shaymin/Psyduck/Fezandipiti ex.
                if _attached_card is None or _attached_card.cardType not in (5, 6):
                    pass
                elif energy_id == ENRICHING_ENERGY_ID:
                    if target_id in (DUNSPARCE_ID, DUDUNSPARCE_ID):
                        # evolving preserves attached energy, so a Dunsparce
                        # attach is just as much a step toward the recycle
                        # loop as attaching directly onto an already-evolved
                        # Dudunsparce -- treat the whole line the same.
                        if (_dudunsparce_enriching_count[obs_side] >= 1
                                and _recycle_fire_count[obs_side] < RECYCLE_FIRE_CAP):
                            tgt.cost += RECYCLE_BONUS
                            diag["recycle_fires"] += 1
                            _recycle_fire_count[obs_side] += 1
                        _dudunsparce_enriching_count[obs_side] += 1
                elif target_id in (DUNSPARCE_ID, DUDUNSPARCE_ID):
                    # wrong-line penalty MOVED TO HEURISTIC H14 (action is now
                    # masked at selection time) -- diag kept as telemetry; a
                    # nonzero count here means the mask has a hole.
                    diag["wrong_line_fires"] += 1
                elif target_id in (ABRA_ID, KADABRA_ID, ALAKAZAM_ID):
                    if energy_id == 5 and _wondrous_patch_pending[obs_side] > 0:
                        # This specific attach is Wondrous Patch's own effect,
                        # not a manual investment decision -- exempt entirely.
                        _wondrous_patch_pending[obs_side] -= 1
                    else:
                        # Read the Pokemon's ACTUAL current energy count from
                        # game state rather than keeping our own running
                        # counter -- a Pokemon's serial changes every time it
                        # evolves, so a serial-keyed counter loses continuity
                        # across evolution. Count only NON-Enriching energy:
                        # Enriching provides {C}, not the {P} these attacks
                        # actually need, so it shouldn't count as "stacked".
                        target_serial = l.get("serialTarget")
                        n_line = 0
                        for mon in (list(cur_obs["current"]["players"][obs_side].get("active") or [])
                                    + list(cur_obs["current"]["players"][obs_side].get("bench") or [])):
                            if mon and mon.get("serial") == target_serial:
                                n_line = sum(1 for ec in (mon.get("energyCards") or [])
                                             if ec.get("id") != ENRICHING_ENERGY_ID)
                                break
                        # first-line bonus REMOVED (was uncapped -- retreat-cycle
                        # farmable); overstack MOVED TO HEURISTIC H13. Both diag
                        # counters kept as telemetry only -- nonzero overstack
                        # fires now indicate a mask hole.
                        if n_line == 1:
                            diag["first_line_energy_fires"] += 1
                        elif n_line >= 2:
                            diag["overstack_fires"] += 1
            elif ltype == 12 and p == obs_side:  # EVOLVE by the observer's own last action
                evolved_id = l.get("cardId")
                if evolved_id == ALAKAZAM_ID:
                    # "online" always fires, unconditionally, per evolve. The
                    # "2nd alakazam" extra bonus is NOT handled here -- counting
                    # the board at log-SCAN time (a later observation window)
                    # is wrong: a KO landing in the same window could make a
                    # 2->3 evolve read as "count is 2 now" and wrongly fire.
                    # It lives in the board-polled rising-edge check in the
                    # main loop, same mechanism as 2nd Dunsparce.
                    tgt.cost += _milestone_scale(turn_now, ALAKAZAM_ONLINE_EARLY, ALAKAZAM_ONLINE_LATE)
                    diag["alakazam_fires"] += 1
                elif evolved_id == DUDUNSPARCE_ID:
                    tgt.cost += _milestone_scale(turn_now, DUDUNSPARCE_EVO_EARLY, DUDUNSPARCE_EVO_LATE)
                    diag["dudunsparce_fires"] += 1
            elif ltype == 6 and l.get("fromArea") in (4, 5) and l.get("toArea") == 3:  # KO/removed from board
                if p == obs_side:
                    continue  # own mon lost: NO penalty -- the KO term is bonus-only
                              # (a self-penalty makes "attack and let it die" trades
                              # look worse than retreat-hiding, the exact behavior
                              # the HP/hand reworks were done to avoid; the real
                              # cost of losing a mon is already priced by phi_prize)
                ko_card = l.get("cardId")
                _c = card_table.get(ko_card)
                if _c is None or _c.cardType != 0:
                    continue  # attached cards riding to discard with the KO'd mon, not a Pokemon
                energy_n = _energy_seen[p].get(l.get("serial"), 0)
                bonus = KO_BONUS_MAX * _dev_score(ko_card, energy_n)
                # KO bonus REMOVED as a reward (user decision, prize events price
                # KOs now) -- diag kept as telemetry only, no cost applied.
                diag["ko_bonus_sum"] += bonus

    n_dec = 0
    while (obs["current"]["result"] < 0
           and obs["current"]["turn"] <= TRAIN_MAX_TURNS
           and n_dec < EVAL_MAX_DECISIONS):
        side = obs["current"]["yourIndex"]
        is_opp = opp_model is not None and side != learner_side
        # scan this observation as its observer's window (internally skipped
        # when the observer has no samples yet -- e.g. the opponent's stream
        # in vs-start rounds, or before the game's first decision), THEN
        # refresh the rolling energy snapshot so later KO scans still see
        # pre-KO values.
        _scan_observer_window(obs)
        _snap = _board_energy_by_serial(obs)
        _energy_seen[0].update(_snap[0]); _energy_seen[1].update(_snap[1])
        actor = opp_model if is_opp else model
        obs_cls = to_observation_class(obs)
        selected, s = reinforce_agent(obs, PILOT_DECK, actor, obs_obj=obs_cls)
        if log:
            if detail == "full":
                pls = obs["current"].get("players") or []
                if side < len(pls):
                    known_hand[side] = pls[side].get("hand")
                for l in (obs.get("logs") or []):
                    if l.get("type") == 6 and l.get("fromArea") == 6:
                        owner = l.get("playerIndex")
                        if owner in (0, 1):
                            revealed_prizes[owner].append(l.get("cardId"))
                steps.append(_full_step(obs, selected, side, known_hand, revealed_prizes))
            else:
                steps.append(_lite_step(obs, selected, side))
        if not is_opp:
            # prize takes that happened since this side's LAST decision (i.e.
            # during the opponent's turn) -> credited to the previous decision
            _settle_prizes(side, obs, samples[side][-1] if samples[side] else None)
            # hand-size delta (direct): silent whenever my own hand is at the
            # cap -- entering, sitting at, and leaving 15+ all pay 0; only
            # genuine below-cap differential movement counts.
            my_hand  = obs["current"]["players"][side].get("handCount", 0)
            opp_hand = min(obs["current"]["players"][1 - side].get("handCount", 0), HAND_CAP)
            if my_hand >= HAND_CAP:
                _hand_d_prev[side] = None
            else:
                hand_d = HAND_WEIGHT * max(-HAND_CLAMP, min(HAND_CLAMP, my_hand - opp_hand))
                if _hand_d_prev[side] is not None and samples[side]:
                    hand_delta = hand_d - _hand_d_prev[side]
                    if hand_delta != 0.0:
                        samples[side][-1].cost += hand_delta
                        diag["hand_delta_sum"] += hand_delta
                _hand_d_prev[side] = hand_d
            # opp-active damage delta (direct): pays only for a SAME-serial hp%
            # change on the opponent's active between this side's consecutive
            # decisions -- a KO'd mon's serial vanishes (never compared, no
            # payout: the KO is already priced by ko_bonus/phi_prize) and a
            # fresh replacement's first sighting is just a baseline. Damage
            # credited to the PREVIOUS decision (the attack that caused it).
            cur_active = _active_serial_pct(obs["current"]["players"][1 - side])
            if cur_active is not None:
                _ser, _pct = cur_active
                _prev_pct = _opp_hp_seen[side].get(_ser)
                if _prev_pct is not None and _prev_pct != _pct and samples[side]:
                    # opp-active damage delta REMOVED as a reward (user decision)
                    # -- diag kept as telemetry only, no cost applied.
                    hp_dmg = HP_WEIGHT * (_prev_pct - _pct)
                    diag["hp_dmg_sum"] += hp_dmg
                _opp_hp_seen[side][_ser] = _pct
            # phi_prize potential REPLACED by event-based escalating prize
            # rewards (s.phi stays 0.0 -> the GAE potential term telescopes out)
            samples[side].append(s)
        obs = battle_select(selected)
        n_dec += 1

        if not is_opp:
            # prize takes caused by THIS decision (own attack KO, prize select,
            # or self-KO giving the opponent prizes) -> credited to s. Runs on
            # the terminal observation too, so the winning take always pays.
            _settle_prizes(side, obs, s)
            # "2nd Dunsparce simultaneously" -- unlike Alakazam/Dudunsparce this
            # is about the BASIC form, which enters play by being played (from
            # hand or search-to-bench effects like Buddy-Buddy Poffin), not by
            # evolving -- so it can't be tied to an EVOLVE log event the way
            # the other "2nd X" bonuses are. Polled directly off board state
            # every decision instead (board polls don't have the log-window
            # duplication problem the event scans had); fires only on a genuine
            # rise from BELOW 2 (prev < 2), not e.g. a drop from 3 down to 2 --
            # re-triggerable if it later drops below 2 again and climbs back up.
            n_dunsparce = _count_card_on_board(obs, side, DUNSPARCE_ID)
            if n_dunsparce == 2 and _dunsparce_count_prev[side] < 2:
                s.cost += _milestone_scale(obs["current"]["turn"], SECOND_DUNSPARCE_EARLY, SECOND_DUNSPARCE_LATE)
                diag["second_dunsparce_fires"] += 1
            _dunsparce_count_prev[side] = n_dunsparce
            # "2nd Alakazam simultaneously" -- same rising-edge poll. This used
            # to live inside the EVOLVE log scan gated on a board count taken
            # at SCAN time (a later observation window), which both missed the
            # true at-evolve count and could re-fire when a KO dropped 3
            # Alakazams back to 2. Rising-edge-from-below (prev < 2) fires
            # exactly once per genuine climb to 2 and never on a 3->2 drop.
            n_alakazam = _count_card_on_board(obs, side, ALAKAZAM_ID)
            if n_alakazam == 2 and _alakazam_count_prev[side] < 2:
                s.cost += _milestone_scale(obs["current"]["turn"], SECOND_ALAKAZAM_EARLY, SECOND_ALAKAZAM_LATE)
                diag["second_alakazam_fires"] += 1
            _alakazam_count_prev[side] = n_alakazam
    # the loop scans each observation at the TOP of its iteration, so the
    # final observation (game over or cap hit) was never scanned -- flush it
    # so end-of-window events (typically the game-winning KO, as seen by the
    # final observer) aren't dropped. The other player's stream is dead (no
    # further observations), so their role in any final-window event is
    # forfeited -- bounded by KO_BONUS_MAX and dwarfed by the terminal +-1.
    _scan_observer_window(obs)
    battle_finish()

    res = obs["current"]["result"]
    final_rem = [len(obs["current"]["players"][k]["prize"]) for k in range(2)]
    capped = res < 0
    if capped:
        res = 2 if final_rem[0] == final_rem[1] else (0 if final_rem[0] < final_rem[1] else 1)

    if log and steps:
        game_rewards = [0.0, 0.0]
        if res != 2:
            game_rewards[res] = WIN_REWARD
            game_rewards[1 - res] = LOSS_REWARD
        end_reason = "turn_cap" if capped else "unknown"
        for l in (obs.get("logs") or []):
            if l.get("type") == 23:
                end_reason = _END_REASON.get(l.get("reason"), "unknown")
                break
        if detail == "full":
            for l in (obs.get("logs") or []):
                if l.get("type") == 6 and l.get("fromArea") == 6:
                    owner = l.get("playerIndex")
                    if owner in (0, 1):
                        revealed_prizes[owner].append(l.get("cardId"))
            steps.append(_full_step(obs, [], obs["current"].get("yourIndex", 0),
                                    known_hand, revealed_prizes))
        record = {
            "info": {"TeamNames": ["agent", "agent"]},
            "rewards": game_rewards,
            "statuses": ["DONE", "DONE"],
            "end_result": res,
            "end_reason": end_reason,
            "steps": steps,
        }
        out_dir = log_dir or LOG_DIR
        os.makedirs(out_dir, exist_ok=True)
        if game_id is not None:
            name = f"game_{game_id}.json.gz"
        else:
            _game_counter += 1
            name = f"game_{_game_counter}.json.gz"
        with gzip.open(os.path.join(out_dir, name), "wt", encoding="utf-8") as f:
            json.dump(record, f)

    for i in range(2):
        seq = samples[i]
        T = len(seq)
        if T == 0:
            continue
        terminal = 0.0 if res == 2 else (WIN_REWARD if i == res else LOSS_REWARD)
        # TD(lambda) / GAE value target: backward-recursive blend of the 1-step
        # bootstrap (delta_t = r_t + GAMMA*V(s_{t+1}) - V(s_t)) with TD_LAMBDA=0.95,
        # replacing the previous pure Monte-Carlo return (equivalent to lambda=1,
        # i.e. a straight regression target with no value bootstrapping).
        gae = 0.0
        for t in reversed(range(T)):
            phi_next = 0.0 if t == T - 1 else seq[t + 1].phi
            r_t = (phi_next - seq[t].phi) + seq[t].cost
            if t == T - 1:
                r_t += terminal
                v_next = 0.0
            else:
                v_next = seq[t + 1].val
            delta = r_t + GAMMA * v_next - seq[t].val
            gae = delta + GAMMA * TD_LAMBDA * gae
            seq[t].ret = gae + seq[t].val
        for t in range(T):
            sample_list.append(seq[t])
    if res == 2:
        prize_diff = 0.0
    else:
        prize_diff = float(final_rem[1 - res] - final_rem[res]) / N_PRIZES
    return res, prize_diff, diag


# ============================================================================
# Shared forward-pass helper
# ============================================================================
UPDATE_CHUNK = int(os.environ.get("UPDATE_CHUNK", 1024))

def _forward_batch(model, samples, sub):
    ei = []; ev = []; eo = []; eb = 0
    di = []; dv = []; do = []; db = 0
    for i in sub:
        se = samples[i].sv_enc
        for off in se.offset: eo.append(eb + off)
        ei.extend(se.index); ev.extend(se.value); eb += len(se.index)
        sd = samples[i].sv_dec
        for off in sd.offset: do.append(db + off)
        di.extend(sd.index); dv.extend(sd.value); db += len(sd.index)
    return model(
        torch.tensor(ei, dtype=torch.int32, device=device),
        torch.tensor(ev, dtype=torch.float32, device=device),
        torch.tensor(eo, dtype=torch.int32, device=device),
        torch.tensor(di, dtype=torch.int32, device=device),
        torch.tensor(dv, dtype=torch.float32, device=device),
        torch.tensor(do, dtype=torch.int32, device=device))


# ============================================================================
# PPO update: clip-ratio actor loss + MSE critic loss + entropy bonus.
# ============================================================================
def ppo_update(model, optimizer, samples, entropy_coef=None, loss_weight=1.0):
    if entropy_coef is None:
        entropy_coef = ENTROPY_COEF
    if not samples:
        return {}
    n = len(samples)
    returns      = torch.tensor([s.ret         for s in samples], dtype=torch.float32, device=device)
    lp_old       = torch.tensor([s.log_prob_old for s in samples], dtype=torch.float32, device=device)

    groups = collections.defaultdict(list)
    for i, s in enumerate(samples):
        groups[len(s.sv_dec.offset)].append(i)

    all_values = torch.zeros(n, device=device)
    with torch.no_grad():
        for _na, idxs in groups.items():
            for c in range(0, len(idxs), UPDATE_CHUNK):
                sub = idxs[c:c + UPDATE_CHUNK]
                val, _p = _forward_batch(model, samples, sub)
                all_values[torch.tensor(sub, device=device)] = val.squeeze(1)

    adv = returns - all_values
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)

    minibatches = []
    for _na, idxs in groups.items():
        for c in range(0, len(idxs), MINIBATCH_SIZE):
            minibatches.append(idxs[c:c + MINIBATCH_SIZE])

    total_pl = total_vl = ent_sum = el_sum = 0.0
    n_steps = 0
    for _epoch in range(PPO_EPOCHS):
        random.shuffle(minibatches)
        for sub in minibatches:
            sub_t = torch.tensor(sub, device=device)

            with _AUTOCAST():
                val, p = _forward_batch(model, samples, sub)
                logp  = torch.log_softmax(p, dim=1)
                acts  = torch.tensor([samples[i].action for i in sub], device=device)
                chosen_logp = logp.gather(1, acts.view(-1, 1)).squeeze(1)

                ratio   = torch.exp(chosen_logp - lp_old[sub_t])
                adv_sub = adv[sub_t]
                surr1   = ratio * adv_sub
                surr2   = torch.clamp(ratio, 1.0 - CLIP_EPS, 1.0 + CLIP_EPS) * adv_sub
                pl      = -torch.min(surr1, surr2).mean()

                vl = VALUE_COEF * ((val.squeeze(1) - returns[sub_t]) ** 2).mean()

                pp  = torch.softmax(p, dim=1)
                ent = -(pp * torch.log(pp.clamp_min(1e-9))).sum(dim=1).mean()
                el  = -entropy_coef * ent
                _loss = loss_weight * (pl + vl) + el

            optimizer.zero_grad()
            _loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step()

            total_pl += float(pl.item())
            total_vl += float(vl.item())
            ent_sum  += float(ent.item())
            el_sum   += float(el.item())
            n_steps  += 1

    denom = max(n_steps, 1)
    ret_std = float(returns.std()) if n > 1 else 0.0
    return {
        "policy_loss":  total_pl / denom,
        "value_loss":   total_vl / denom,
        "entropy":      ent_sum  / denom,
        "entropy_loss": el_sum   / denom,
        "mean_return":  float(returns.mean()),
        "ret_std":     ret_std,
        "n_steps":     n_steps,
    }


# ============================================================================
# Eval: greedy current model vs a frozen opponent model.
# ============================================================================
def eval_vs_model(model, opp_model, n_games=EVAL_GAMES):
    wins = losses = draws = played = 0
    model.eval()
    opp_model.eval()
    with torch.inference_mode():
        attempts = 0
        while played < n_games and attempts < n_games * 4:
            obs, start = battle_start(PILOT_DECK, PILOT_DECK)
            if start.errorPlayer >= 0:
                battle_finish()
                attempts += 1
                continue
            model_side = attempts % 2
            attempts += 1
            n_dec = 0
            while obs["current"]["result"] < 0 and obs["current"]["turn"] <= EVAL_MAX_TURNS and n_dec < EVAL_MAX_DECISIONS:
                cur = obs["current"]["yourIndex"]
                m = model if cur == model_side else opp_model
                selected, _ = reinforce_agent(obs, PILOT_DECK, m, greedy=True)
                obs = battle_select(selected)
                n_dec += 1
            res = obs["current"]["result"]
            if res < 0:
                rem = [len(obs["current"]["players"][k]["prize"]) for k in range(2)]
                res = 2 if rem[0] == rem[1] else (0 if rem[0] < rem[1] else 1)
            battle_finish()
            played += 1
            if res == 2:       draws += 1
            elif res == model_side: wins += 1
            else:              losses += 1
    total = max(played, 1)
    return wins / total, wins, losses, draws


def _eval_games_worker(args):
    """Same greedy-play loop as eval_vs_model, but runs inside a worker process
    and returns only (wins, losses, draws, played) counts -- no training samples,
    no gradient bookkeeping, so it's cheap to fan out across the whole pool."""
    torch.set_num_threads(1)
    state_dict, opp_state_dict, n_games = args
    m = MyModel(D_MODEL, NUM_HEADS, D_FEEDFORWARD, NUM_LAYERS_ENCODER, NUM_LAYERS_DECODER)
    m.load_state_dict(state_dict)
    m.eval()
    opp = MyModel(D_MODEL, NUM_HEADS, D_FEEDFORWARD, NUM_LAYERS_ENCODER, NUM_LAYERS_DECODER)
    opp.load_state_dict(opp_state_dict)
    opp.eval()
    wins = losses = draws = played = 0
    with torch.inference_mode():
        attempts = 0
        while played < n_games and attempts < n_games * 4:
            obs, start = battle_start(PILOT_DECK, PILOT_DECK)
            if start.errorPlayer >= 0:
                battle_finish(); attempts += 1; continue
            model_side = attempts % 2
            attempts += 1
            n_dec = 0
            while obs["current"]["result"] < 0 and obs["current"]["turn"] <= EVAL_MAX_TURNS and n_dec < EVAL_MAX_DECISIONS:
                cur = obs["current"]["yourIndex"]
                mm = m if cur == model_side else opp
                selected, _ = reinforce_agent(obs, PILOT_DECK, mm, greedy=True)
                obs = battle_select(selected)
                n_dec += 1
            res = obs["current"]["result"]
            if res < 0:
                rem = [len(obs["current"]["players"][k]["prize"]) for k in range(2)]
                res = 2 if rem[0] == rem[1] else (0 if rem[0] < rem[1] else 1)
            battle_finish()
            played += 1
            if res == 2:       draws += 1
            elif res == model_side: wins += 1
            else:              losses += 1
    return wins, losses, draws, played


def eval_vs_model_parallel(model, opp_model, n_games, pool):
    """Same result as eval_vs_model(model, opp_model, n_games), but fans the
    games out across the collection worker pool instead of playing them one
    at a time in the main process -- ~N_WORKERS-x wall-clock speedup."""
    if pool is None:
        return eval_vs_model(model, opp_model, n_games)
    state_dict     = {k: v.cpu() for k, v in model.state_dict().items()}
    opp_state_dict = {k: v.cpu() for k, v in opp_model.state_dict().items()}
    base, rem = divmod(n_games, N_WORKERS)
    counts = [base + (1 if i < rem else 0) for i in range(N_WORKERS)]
    args = [(state_dict, opp_state_dict, c) for c in counts if c > 0]
    results = pool.map(_eval_games_worker, args)
    wins   = sum(r[0] for r in results)
    losses = sum(r[1] for r in results)
    draws  = sum(r[2] for r in results)
    played = sum(r[3] for r in results)
    total = max(played, 1)
    return wins / total, wins, losses, draws


# ============================================================================
# Final eval: play n_games vs BC (or self if no BC), print win rate,
# reservoir-sample save_games vis logs from those games.
# ============================================================================
def generate_final_eval(model, opp_model=None, n_games=100, save_games=5):
    opp = opp_model if opp_model is not None else model
    opp_label = "BC" if opp_model is not None else "self"
    os.makedirs(VIS_DIR, exist_ok=True)
    model.eval()
    opp.eval()
    wins = losses = draws = played = 0
    kept = []
    with torch.inference_mode():
        attempts = 0
        while played < n_games and attempts < n_games * 4:
            attempts += 1
            obs, start = battle_start(PILOT_DECK, PILOT_DECK)
            if start.errorPlayer >= 0:
                battle_finish()
                continue
            model_side = attempts % 2
            obs_log    = [""]
            action_log = [None]
            n_dec = 0
            while obs["current"]["result"] < 0 and obs["current"]["turn"] <= EVAL_MAX_TURNS and n_dec < EVAL_MAX_DECISIONS:
                cur = obs["current"]["yourIndex"]
                m = model if cur == model_side else opp
                selected, _ = reinforce_agent(obs, PILOT_DECK, m, greedy=True)
                obs.pop("search_begin_input", None)
                obs_log.append(obs)
                action_log.append(selected)
                obs = battle_select(selected)
                n_dec += 1
            vis = json.loads(visualize_data())
            for i in range(len(vis)):
                vis[i]["obs"]    = obs_log[i]    if i < len(obs_log)    else None
                vis[i]["action"] = [action_log[i], action_log[i]] if i < len(action_log) else [None, None]
            res = obs["current"]["result"]
            if res < 0:
                rem = [len(obs["current"]["players"][k]["prize"]) for k in range(2)]
                res = 2 if rem[0] == rem[1] else (0 if rem[0] < rem[1] else 1)
            battle_finish()
            if res == 2:            draws   += 1
            elif res == model_side: wins    += 1
            else:                   losses  += 1
            if len(kept) < save_games:
                kept.append(vis)
            else:
                j = random.randint(0, played)
                if j < save_games:
                    kept[j] = vis
            played += 1
    total = max(played, 1)
    print(f"final eval vs {opp_label}: {wins/total:.1%}  ({wins}W-{losses}L-{draws}D) / {played} games", flush=True)
    for i, vis_data in enumerate(kept):
        out_path = os.path.join(VIS_DIR, f"vis_{i}.json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(vis_data, f)
    print(f"saved {len(kept)} vis log(s) to {VIS_DIR}/", flush=True)


def zip_logs(src_dir, zip_path):
    import zipfile
    logs = sorted(glob.glob(os.path.join(src_dir, "*.json.gz")))
    if not logs:
        print(f"no logs in {src_dir} to zip", flush=True)
        return 0
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in logs:
            zf.write(f, os.path.basename(f))
    size_mb = os.path.getsize(zip_path) / 1e6
    print(f"zipped {len(logs)} logs -> {zip_path} ({size_mb:.0f} MB)", flush=True)
    return len(logs)


# ============================================================================
# Parallel game collection
# ============================================================================
_OPP_CACHE = {}

def _get_opp_models(opp_paths):
    for k in list(_OPP_CACHE.keys()):
        if k not in opp_paths:
            del _OPP_CACHE[k]
    models = []
    for p in opp_paths:
        if p not in _OPP_CACHE:
            try:
                sd = _load_weights(p, map_location="cpu")
                om = MyModel(D_MODEL, NUM_HEADS, D_FEEDFORWARD, NUM_LAYERS_ENCODER, NUM_LAYERS_DECODER); om.load_state_dict(sd); om.eval()
                _OPP_CACHE[p] = om
            except Exception:
                continue
        if p in _OPP_CACHE:
            models.append(_OPP_CACHE[p])
    return models


def _pick_opp(opp_models):
    if len(opp_models) == 1 or random.random() < START_ANCHOR_FRAC:
        return opp_models[0]
    return random.choice(opp_models[1:])


def _play_games_worker(args):
    torch.set_num_threads(1)
    state_dict, n_games, log_count, tag, opp_paths, opp_frac = args
    if log_count > 0:
        os.makedirs(LOG_DIR, exist_ok=True)
    m = MyModel(D_MODEL, NUM_HEADS, D_FEEDFORWARD, NUM_LAYERS_ENCODER, NUM_LAYERS_DECODER)
    m.load_state_dict(state_dict)
    m.eval()
    opp_models = _get_opp_models(opp_paths) if opp_paths else []
    samples = []
    game_stats = []
    diag_totals = _empty_diag()
    for gi in range(n_games):
        do_log = gi < log_count
        gid = f"{tag}_{gi}" if do_log else None
        if opp_models and random.random() < opp_frac:
            opp = _pick_opp(opp_models)
            res, prize_diff, diag = play_one_game(m, samples, log=do_log, game_id=gid,
                                                  opp_model=opp, learner_side=gi % 2)
        else:
            res, prize_diff, diag = play_one_game(m, samples, log=do_log, game_id=gid)
        if res is not None:
            game_stats.append((res, prize_diff))
            for k in DIAG_KEYS:
                diag_totals[k] += diag.get(k, 0.0)
    return samples, game_stats, diag_totals


def collect_games(model, total_games, pool=None, round_id=0, opp_paths=None, opp_frac=0.0):
    opp_paths = opp_paths or []
    if not LOG_GAMES:
        log_total = 0
    elif LOG_GAMES_PER_ROUND <= 0:
        log_total = total_games
    else:
        log_total = min(LOG_GAMES_PER_ROUND, total_games)
    if pool is None:
        samples = []
        game_stats = []
        diag_totals = _empty_diag()
        opp_models = _get_opp_models(opp_paths) if opp_paths else []
        for gi in range(total_games):
            do_log = gi < log_total
            gid = f"r{round_id}_{gi}" if do_log else None
            if opp_models and random.random() < opp_frac:
                res, prize_diff, diag = play_one_game(model, samples, log=do_log, game_id=gid,
                                                       opp_model=_pick_opp(opp_models),
                                                       learner_side=gi % 2)
            else:
                res, prize_diff, diag = play_one_game(model, samples, log=do_log, game_id=gid)
            if res is not None:
                game_stats.append((res, prize_diff))
                for k in DIAG_KEYS:
                    diag_totals[k] += diag.get(k, 0.0)
        return samples, game_stats, diag_totals
    state_dict = {k: v.cpu() for k, v in model.state_dict().items()}
    base, rem = divmod(total_games, N_WORKERS)
    counts = [base + (1 if i < rem else 0) for i in range(N_WORKERS)]
    lbase, lrem = divmod(log_total, N_WORKERS)
    log_counts = [lbase + (1 if i < lrem else 0) for i in range(N_WORKERS)]
    args = [(state_dict, counts[w], log_counts[w], f"r{round_id}w{w}",
             opp_paths, opp_frac)
            for w in range(N_WORKERS)]
    results = pool.map(_play_games_worker, args)
    samples, game_stats = [], []
    diag_totals = _empty_diag()
    for s, g, d in results:
        samples.extend(s)
        game_stats.extend(g)
        for k in DIAG_KEYS:
            diag_totals[k] += d.get(k, 0.0)
    return samples, game_stats, diag_totals


# --- async pipeline helpers (overlap collection with GPU update) -----------
def _build_collect_args(model, round_id=0, opp_paths=None, opp_frac=0.0, total_games=None):
    opp_paths = opp_paths or []
    total_games = total_games or GAMES_PER_ROUND
    if not LOG_GAMES:
        log_total = 0
    elif LOG_GAMES_PER_ROUND <= 0:
        log_total = total_games
    else:
        log_total = min(LOG_GAMES_PER_ROUND, total_games)
    state_dict = {k: v.cpu() for k, v in model.state_dict().items()}
    base, rem = divmod(total_games, N_WORKERS)
    counts = [base + (1 if i < rem else 0) for i in range(N_WORKERS)]
    lbase, lrem = divmod(log_total, N_WORKERS)
    log_counts = [lbase + (1 if i < lrem else 0) for i in range(N_WORKERS)]
    return [(state_dict, counts[w], log_counts[w], f"r{round_id}w{w}", opp_paths, opp_frac)
            for w in range(N_WORKERS)]


def _aggregate_results(results):
    samples, game_stats = [], []
    diag_totals = _empty_diag()
    for s, g, d in results:
        samples.extend(s); game_stats.extend(g)
        for k in DIAG_KEYS:
            diag_totals[k] += d.get(k, 0.0)
    return samples, game_stats, diag_totals


# ============================================================================
# Main loop
# ============================================================================
def main():
    try:
        usable = len(os.sched_getaffinity(0))
    except AttributeError:
        usable = os.cpu_count()
    phys = None
    try:
        import psutil
        phys = psutil.cpu_count(logical=False)
    except Exception:
        pass
    print(f"CPU: logical={os.cpu_count()} usable(affinity)={usable} "
          f"physical={phys} -> N_WORKERS={N_WORKERS}", flush=True)
    torch.set_num_threads(max(usable, 1))

    model = MyModel(D_MODEL, NUM_HEADS, D_FEEDFORWARD, NUM_LAYERS_ENCODER, NUM_LAYERS_DECODER).to(device)
    if RESUME_WEIGHTS:
        model.load_state_dict(_load_weights(RESUME_WEIGHTS, map_location=device))
        print("resumed from checkpoint:", RESUME_WEIGHTS)
    elif BC_WEIGHTS:
        model.load_state_dict(_load_weights(BC_WEIGHTS, map_location=device))
        print("warm-started from BC:", BC_WEIGHTS)
    else:
        print("WARNING: no weights found -- training from random init (expected: no v3 BC pass exists yet)")
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    print(f"IS_RESUME={IS_RESUME} | LR={LR:.1e} ENT={ENTROPY_COEF}->{ENTROPY_COEF_FINAL} "
          f"LOGIT_SCALE={POLICY_LOGIT_SCALE} "
          f"1-in-{START_OPP_ROUND_MOD} rounds vs start ({100.0/START_OPP_ROUND_MOD:.0f}%)", flush=True)

    _bc_eval_model = None
    if BC_WEIGHTS:
        try:
            _bc_eval_model = MyModel(D_MODEL, NUM_HEADS, D_FEEDFORWARD, NUM_LAYERS_ENCODER, NUM_LAYERS_DECODER).to(device)
            _bc_eval_model.load_state_dict(_load_weights(BC_WEIGHTS, map_location=device))
            _bc_eval_model.eval()
            print("BC model loaded for eval", flush=True)
        except Exception as _e:
            print(f"BC eval model unavailable ({_e}); skipping BC eval", flush=True)
            _bc_eval_model = None

    _start_model = MyModel(D_MODEL, NUM_HEADS, D_FEEDFORWARD, NUM_LAYERS_ENCODER, NUM_LAYERS_DECODER).to(device)
    _start_model.load_state_dict(model.state_dict())
    _start_model.eval()
    _ckpt_count = 1
    torch.save(model.state_dict(), os.path.join(OUT_DIR, "garchomp_ckpt1.pth"))
    print(f"  saved {OUT_DIR}/garchomp_ckpt1.pth", flush=True)
    _best1_wr = _best2_wr = _best3_wr = 0.0
    _peak1_wr = _peak2_wr = _peak3_wr = 0.0
    _ts_mu, _ts_sigma, _ts_mu_start, _ts_sigma_start, _ts_loaded = _load_trueskill_state()
    _ts_p0 = _trueskill_win_prob(_ts_mu, _ts_sigma, _ts_mu_start, _ts_sigma_start)
    _vs_start_weight = 4.0 * _ts_p0 * (1.0 - _ts_p0)   # loss scale applied to vs-start rounds
    print(f"TrueSkill state {'loaded from prior session' if _ts_loaded else 'fresh (defaults)'}: "
          f"model mu={_ts_mu:.2f} sigma={_ts_sigma:.2f} | start mu={_ts_mu_start:.2f} sigma={_ts_sigma_start:.2f} "
          f"| P(model>start)={_ts_p0:.1%} -> vs_start_loss_weight={_vs_start_weight:.3f}", flush=True)

    _decay_frac_floor, _anneal_loaded = _load_anneal_state()
    print(f"LR/entropy anneal state {'loaded from prior session' if _anneal_loaded else 'fresh (0.0)'}: "
          f"decay_frac_floor={_decay_frac_floor:.4f} "
          f"(this session's lr/ecoef will not go back below wherever the last session left off)", flush=True)

    _metrics_history = _load_metrics_history()
    _metrics_round0 = _metrics_history[-1]["round"] + 1 if _metrics_history else 0
    _metrics_games0 = _metrics_history[-1]["games"] if _metrics_history else 0
    _plot_rounds = [r["round"] for r in _metrics_history]
    _plot_games  = [r["games"] for r in _metrics_history]
    _plot_pl     = [r["policy_loss"]  for r in _metrics_history]
    _plot_vl     = [r["value_loss"]   for r in _metrics_history]
    _plot_el     = [r["entropy_loss"] for r in _metrics_history]
    os.makedirs(OUT_DIR, exist_ok=True)
    _metrics_path = os.path.join(OUT_DIR, METRICS_LOG_NAME)
    _metrics_is_new = not os.path.exists(_metrics_path)
    _metrics_file = open(_metrics_path, "a", newline="", encoding="utf-8")
    _metrics_writer = csv.writer(_metrics_file)
    if _metrics_is_new:
        _metrics_writer.writerow(["round", "games", "policy_loss", "value_loss", "entropy_loss"])
    print(f"training-curve log {'resumed' if _metrics_history else 'fresh'}: "
          f"{len(_metrics_history)} prior rounds -> {OUT_DIR}/{METRICS_LOG_NAME} "
          f"(plots refresh every {PLOT_EVERY} round(s) -> {OUT_DIR}/plot_{{policy,value,entropy}}_loss.png)", flush=True)

    pool = None
    if N_WORKERS > 1:
        try:
            ctx = multiprocessing.get_context("spawn")
            pool = ctx.Pool(N_WORKERS)
            print(f"parallel game collection: {N_WORKERS} spawn workers", flush=True)
        except Exception as e:
            print(f"pool init failed ({e!r}); falling back to sequential", flush=True)
            pool = None
    else:
        print("sequential game collection (N_WORKERS=1)", flush=True)

    def _settings(r):
        _isr = (r % START_OPP_ROUND_MOD) == (START_OPP_ROUND_MOD - 1)
        _opp = [os.path.join(OUT_DIR, "garchomp_ckpt1.pth")] if os.path.exists(os.path.join(OUT_DIR, "garchomp_ckpt1.pth")) else []
        return _isr, _opp, (1.0 if _isr else 0.0)

    start_time = time.time()
    deadline = start_time + MAX_HOURS * 3600 - 600
    rnd = 0
    # ASYNC PIPELINE: prime round-0 collection (workers use pre-update weights)
    # so the NEXT round's games are already being played by CPU workers while
    # the GPU is busy running ppo_update on THIS round -- collection time gets
    # hidden behind update time instead of adding to it.
    _pf = None
    if pool is not None:
        _i0, _o0, _f0 = _settings(0)
        _pf = pool.map_async(_play_games_worker, _build_collect_args(model, 0, _o0, _f0))
    _round_t0 = time.time()
    try:
      while time.time() < deadline:
        elapsed = time.time() - start_time
        _decay_start  = LR_DECAY_START_FRAC * MAX_HOURS * 3600
        _decay_window = MAX_HOURS * 3600 - _decay_start
        _decay_frac_this_session = max(0.0, elapsed - _decay_start) / _decay_window
        # resume from wherever the last session's anneal actually got to, then
        # keep climbing from there this session (never re-drops below the floor)
        _decay_frac   = min(1.0, _decay_frac_floor + _decay_frac_this_session)
        lr_now = LR + (LR_FINAL - LR) * _decay_frac
        ent_coef_now = ENTROPY_COEF + (ENTROPY_COEF_FINAL - ENTROPY_COEF) * _decay_frac
        for _pg in optimizer.param_groups:
            _pg["lr"] = lr_now
        # Fixed round-level split: 1 round in every START_OPP_ROUND_MOD is played
        # ENTIRELY vs the frozen starting weights (all games that round), the
        # rest are entirely self-play -- an exact 80/20 split at the default of 5,
        # held constant for the whole run (no rolling checkpoint pool).
        _is_start_round, _opp_pool_paths, _opp_frac = _settings(rnd)
        _round_loss_weight = _vs_start_weight if _is_start_round else 1.0
        if pool is not None:
            _t_c = time.time()
            samples, game_stats, diag_totals = _aggregate_results(_pf.get())   # THIS round (overlapped)
            _t_collect = time.time() - _t_c
            _in, _on, _fn = _settings(rnd + 1)                                  # prefetch next round
            _pf = pool.map_async(_play_games_worker, _build_collect_args(model, rnd + 1, _on, _fn))
            _t_u = time.time()
            m = ppo_update(model, optimizer, samples, entropy_coef=ent_coef_now, loss_weight=_round_loss_weight)
            _t_update = time.time() - _t_u
        else:
            _t_c = time.time()
            samples, game_stats, diag_totals = collect_games(model, GAMES_PER_ROUND, pool=None,
                                                              round_id=rnd, opp_paths=_opp_pool_paths,
                                                              opp_frac=_opp_frac)
            _t_collect = time.time() - _t_c
            _t_u = time.time()
            m = ppo_update(model, optimizer, samples, entropy_coef=ent_coef_now, loss_weight=_round_loss_weight)
            _t_update = time.time() - _t_u
        _round_wall = time.time() - _round_t0; _round_t0 = time.time()
        elapsed_h = elapsed / 3600
        n_games = max(len(game_stats), 1)
        draws = sum(1 for r, _ in game_stats if r == 2)
        print(f"round {rnd:4d} | {elapsed_h:.2f}h | lr {lr_now:.2e} | samples {len(samples):5d} | "
              f"pi {m.get('policy_loss',0):+.4f} | vl {m.get('value_loss',0):.4f} | "
              f"ent {m.get('entropy',0):.3f} | meanG {m.get('mean_return',0):+.3f} | "
              f"ret_std {m.get('ret_std',0):.3f} | draws {draws} | "
              f"steps {m.get('n_steps',0)} | "
              f"ecoef {ent_coef_now:.4f} | vs_start {'Y' if _is_start_round else 'N'} "
              f"(loss_w {_round_loss_weight:.3f})", flush=True)
        print(f"         timing | collect(wait) {_t_collect:6.1f}s | update {_t_update:6.1f}s | "
              f"round_wall {_round_wall:6.1f}s | {GAMES_PER_ROUND/max(_round_wall,1e-6):5.2f} games/s | "
              f"{1000.0*_round_wall/GAMES_PER_ROUND:6.1f} ms/game", flush=True)
        print(f"         reward diag | hand_delta {diag_totals['hand_delta_sum']:+.4f} | "
              f"prize_phi {diag_totals['prize_phi_sum']:+.4f} | "
              f"hp_dmg {diag_totals['hp_dmg_sum']:+.4f} | "
              f"alakazam {int(diag_totals['alakazam_fires'])} | "
              f"2nd_alakazam {int(diag_totals['second_alakazam_fires'])} | "
              f"dudunsparce {int(diag_totals['dudunsparce_fires'])} | "
              f"2nd_dunsparce {int(diag_totals['second_dunsparce_fires'])} | "
              f"first_line_energy {int(diag_totals['first_line_energy_fires'])} | "
              f"overstack {int(diag_totals['overstack_fires'])} | "
              f"wrong_line {int(diag_totals['wrong_line_fires'])} | "
              f"recycle {int(diag_totals['recycle_fires'])} | "
              f"ko_bonus {diag_totals['ko_bonus_sum']:+.4f}", flush=True)

        # training-curve CSV + PNGs: cumulative x-axis across sessions (offset
        # from _metrics_round0/_metrics_games0) so a resumed session's plots
        # keep extending the same x-axis instead of restarting at 0.
        _cum_round = _metrics_round0 + rnd
        _cum_games = _metrics_games0 + n_games
        _metrics_writer.writerow([_cum_round, _cum_games,
                                   m.get("policy_loss", 0.0), m.get("value_loss", 0.0),
                                   m.get("entropy_loss", 0.0)])
        _metrics_file.flush()
        _plot_rounds.append(_cum_round)
        _plot_games.append(_cum_games)
        _plot_pl.append(m.get("policy_loss", 0.0))
        _plot_vl.append(m.get("value_loss", 0.0))
        _plot_el.append(m.get("entropy_loss", 0.0))
        _metrics_games0 = _cum_games
        if (rnd % PLOT_EVERY) == 0:
            _save_plot(_plot_rounds, _plot_pl, "round", "policy loss",
                       "PPO policy loss", f"{OUT_DIR}/plot_policy_loss.png", "tab:blue")
            _save_plot(_plot_rounds, _plot_vl, "round", "value loss",
                       "PPO value loss", f"{OUT_DIR}/plot_value_loss.png", "tab:orange")
            _save_plot(_plot_rounds, _plot_el, "round", "entropy loss",
                       "PPO entropy loss (-ecoef * entropy)", f"{OUT_DIR}/plot_entropy_loss.png", "tab:green")

        if (rnd + 1) % CHECKPOINT_EVERY == 0:
            path = os.path.join(OUT_DIR, f"garchomp_{rnd+1}.pth")
            torch.save(model.state_dict(), path)
            print("  saved", path, flush=True)
            _ckpts = sorted(glob.glob(os.path.join(OUT_DIR, "garchomp_[0-9]*.pth")))
            for _old in _ckpts[:-5]:
                os.remove(_old)
            _save_anneal_state(_decay_frac)
            # timestamped "last known good" -- overwritten each checkpoint so if the
            # process is killed (ctrl-C / taskkill) rather than reaching MAX_HOURS
            # naturally, this file's name still tells you exactly when/where it stopped.
            import datetime as _dt
            _tag = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
            for _old in glob.glob(os.path.join(OUT_DIR, "garchomp_lastknown_*.pth")):
                os.remove(_old)
            torch.save(model.state_dict(), os.path.join(OUT_DIR, f"garchomp_lastknown_{_tag}_r{rnd+1}.pth"))
        if _bc_eval_model is not None and (rnd + 1) % BC_EVAL_EVERY == 0:
            wr, w, l, d = eval_vs_model_parallel(model, _bc_eval_model, EVAL_GAMES, pool)
            print(f"  eval vs BC:   {wr:.1%}  ({w}W-{l}L-{d}D)", flush=True)
            if wr > _best3_wr:
                if os.path.exists("garchomp_best2.pth"):
                    os.replace("garchomp_best2.pth", "garchomp_best1.pth")
                if os.path.exists("garchomp_best3.pth"):
                    os.replace("garchomp_best3.pth", "garchomp_best2.pth")
                torch.save(model.state_dict(), os.path.join(OUT_DIR, "garchomp_best3.pth"))
                _best1_wr, _best2_wr, _best3_wr = _best2_wr, _best3_wr, wr
                print(f"  ** new peak BC {wr:.1%} -> best3.pth | best2={_best2_wr:.1%} best1={_best1_wr:.1%}", flush=True)
            elif wr > _best2_wr:
                if os.path.exists("garchomp_best2.pth"):
                    os.replace("garchomp_best2.pth", "garchomp_best1.pth")
                torch.save(model.state_dict(), os.path.join(OUT_DIR, "garchomp_best2.pth"))
                _best1_wr, _best2_wr = _best2_wr, wr
                print(f"  ** new 2nd best BC {wr:.1%} -> best2.pth | best3={_best3_wr:.1%} best1={_best1_wr:.1%}", flush=True)
            elif wr > _best1_wr:
                torch.save(model.state_dict(), os.path.join(OUT_DIR, "garchomp_best1.pth"))
                _best1_wr = wr
                print(f"  ** new 3rd best BC {wr:.1%} -> best1.pth | best3={_best3_wr:.1%} best2={_best2_wr:.1%}", flush=True)
        if (rnd + 1) % CKPT_EVAL_EVERY == 0:
            wr, w, l, d = eval_vs_model_parallel(model, _start_model, CKPT_EVAL_GAMES, pool)
            print(f"  eval vs start: {wr:.1%}  ({w}W-{l}L-{d}D) [{CKPT_EVAL_GAMES} games]", flush=True)
            # TrueSkill update from this eval's win/loss counts (draws skipped --
            # rare turn-cap ties, no clean win/loss direction to update on).
            # Outcomes are SHUFFLED before applying: feeding all wins then all
            # losses in a block causes sigma to collapse in one direction and
            # then wildly overshoot on the reversal (verified numerically --
            # a true 50/50 split applied in blocks miscalibrates to ~p=0.01
            # instead of the correct ~p=0.5). Interleaving approximates the
            # actual (unknown) per-game order and avoids that artifact.
            _ts_outcomes = ["W"] * w + ["L"] * l
            random.shuffle(_ts_outcomes)
            for _outcome in _ts_outcomes:
                if _outcome == "W":
                    _ts_mu, _ts_sigma, _ts_mu_start, _ts_sigma_start = _trueskill_update_1v1(
                        _ts_mu, _ts_sigma, _ts_mu_start, _ts_sigma_start)
                else:
                    _ts_mu_start, _ts_sigma_start, _ts_mu, _ts_sigma = _trueskill_update_1v1(
                        _ts_mu_start, _ts_sigma_start, _ts_mu, _ts_sigma)
            _ts_p = _trueskill_win_prob(_ts_mu, _ts_sigma, _ts_mu_start, _ts_sigma_start)
            _vs_start_weight = 4.0 * _ts_p * (1.0 - _ts_p)
            _save_trueskill_state(_ts_mu, _ts_sigma, _ts_mu_start, _ts_sigma_start)
            print(f"  TrueSkill: model mu={_ts_mu:.2f} sigma={_ts_sigma:.2f} | "
                  f"start mu={_ts_mu_start:.2f} sigma={_ts_sigma_start:.2f} | "
                  f"P(model>start)={_ts_p:.1%} -> vs_start_loss_weight={_vs_start_weight:.3f} "
                  f"(saved -> {OUT_DIR}/{TRUESKILL_STATE_NAME})", flush=True)
            if wr > _peak3_wr:
                if os.path.exists("garchomp_peak2.pth"):
                    os.replace("garchomp_peak2.pth", "garchomp_peak1.pth")
                if os.path.exists("garchomp_peak3.pth"):
                    os.replace("garchomp_peak3.pth", "garchomp_peak2.pth")
                torch.save(model.state_dict(), os.path.join(OUT_DIR, "garchomp_peak3.pth"))
                _peak1_wr, _peak2_wr, _peak3_wr = _peak2_wr, _peak3_wr, wr
                print(f"  ** new peak vs-start {wr:.1%} -> peak3.pth | peak2={_peak2_wr:.1%} peak1={_peak1_wr:.1%}", flush=True)
            elif wr > _peak2_wr:
                if os.path.exists("garchomp_peak2.pth"):
                    os.replace("garchomp_peak2.pth", "garchomp_peak1.pth")
                torch.save(model.state_dict(), os.path.join(OUT_DIR, "garchomp_peak2.pth"))
                _peak1_wr, _peak2_wr = _peak2_wr, wr
                print(f"  ** new 2nd best vs-start {wr:.1%} -> peak2.pth | peak3={_peak3_wr:.1%} peak1={_peak1_wr:.1%}", flush=True)
            elif wr > _peak1_wr:
                torch.save(model.state_dict(), os.path.join(OUT_DIR, "garchomp_peak1.pth"))
                _peak1_wr = wr
                print(f"  ** new 3rd best vs-start {wr:.1%} -> peak1.pth | peak3={_peak3_wr:.1%} peak2={_peak2_wr:.1%}", flush=True)
            _ckpt_count += 1
            torch.save(model.state_dict(), os.path.join(OUT_DIR, f"garchomp_ckpt{_ckpt_count}.pth"))
            print(f"  saved {OUT_DIR}/garchomp_ckpt{_ckpt_count}.pth", flush=True)
        rnd += 1

    finally:
        if pool is not None:
            pool.terminate()
            pool.join()
        _metrics_file.close()
        if _plot_rounds:
            _save_plot(_plot_rounds, _plot_pl, "round", "policy loss",
                       "PPO policy loss", f"{OUT_DIR}/plot_policy_loss.png", "tab:blue")
            _save_plot(_plot_rounds, _plot_vl, "round", "value loss",
                       "PPO value loss", f"{OUT_DIR}/plot_value_loss.png", "tab:orange")
            _save_plot(_plot_rounds, _plot_el, "round", "entropy loss",
                       "PPO entropy loss (-ecoef * entropy)", f"{OUT_DIR}/plot_entropy_loss.png", "tab:green")

    import datetime
    _finish_tag = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    _final_path = os.path.join(OUT_DIR, f"garchomp_final_{_finish_tag}_r{rnd}.pth")
    torch.save(model.state_dict(), _final_path)
    torch.save(model.state_dict(), os.path.join(OUT_DIR, "garchomp_final.pth"))  # stable name kept too, for RESUME_WEIGHTS auto-find
    print(f"done. final: {_final_path}  (also saved as {OUT_DIR}/garchomp_final.pth)")
    if rnd > 0:
        _save_anneal_state(_decay_frac)
        print(f"  saved final anneal state: decay_frac={_decay_frac:.4f} "
              f"(lr={lr_now:.2e}, ecoef={ent_coef_now:.4f}) -> {OUT_DIR}/{ANNEAL_STATE_NAME}", flush=True)

    if LOG_GAMES:
        zip_logs(LOG_DIR, OUT_DIR + "/replay_logs.zip")
    zip_logs(DETAIL_DIR, OUT_DIR + "/detail_logs.zip")

    if not FINAL_EVAL:
        print("FINAL_EVAL=0: no end-of-run playoff/BC eval.", flush=True)
        return

    print("=== THREE-WAY PLAYOFF vs starting weights ===", flush=True)
    candidates = {}

    wr, w, l, d = eval_vs_model(model, _start_model, PLAYOFF_GAMES)
    print(f"  final vs start:  {wr:.1%}  ({w}W-{l}L-{d}D) [{PLAYOFF_GAMES} games]", flush=True)
    candidates["final"] = (wr, model.state_dict())

    if os.path.exists("garchomp_best3.pth"):
        _best3_model = MyModel(D_MODEL, NUM_HEADS, D_FEEDFORWARD, NUM_LAYERS_ENCODER, NUM_LAYERS_DECODER).to(device)
        _best3_sd = _load_weights("garchomp_best3.pth", map_location=device)
        _best3_model.load_state_dict(_best3_sd); _best3_model.eval()
        wr, w, l, d = eval_vs_model(_best3_model, _start_model, PLAYOFF_GAMES)
        print(f"  best3 vs start:  {wr:.1%}  ({w}W-{l}L-{d}D) [{PLAYOFF_GAMES} games]", flush=True)
        candidates["best3"] = (wr, _best3_sd)
    else:
        print("  no best3.pth found -- skipping", flush=True)

    if os.path.exists("garchomp_peak3.pth"):
        _peak3_model = MyModel(D_MODEL, NUM_HEADS, D_FEEDFORWARD, NUM_LAYERS_ENCODER, NUM_LAYERS_DECODER).to(device)
        _peak3_sd = _load_weights("garchomp_peak3.pth", map_location=device)
        _peak3_model.load_state_dict(_peak3_sd); _peak3_model.eval()
        wr, w, l, d = eval_vs_model(_peak3_model, _start_model, PLAYOFF_GAMES)
        print(f"  peak3 vs start:  {wr:.1%}  ({w}W-{l}L-{d}D) [{PLAYOFF_GAMES} games]", flush=True)
        candidates["peak3"] = (wr, _peak3_sd)
    else:
        print("  no peak3.pth found -- skipping", flush=True)

    _winner_name = max(candidates, key=lambda k: candidates[k][0])
    _winner_wr, _winner_sd = candidates[_winner_name]
    torch.save(_winner_sd, OUT_DIR + "/garchomp_best.pth")
    print(f"  ** WINNER: {_winner_name} ({_winner_wr:.1%} vs start) -> saved as {OUT_DIR}/garchomp_best.pth", flush=True)

    if _winner_name == "final":
        _winner_model = model
    else:
        _winner_model = MyModel(D_MODEL, NUM_HEADS, D_FEEDFORWARD, NUM_LAYERS_ENCODER, NUM_LAYERS_DECODER).to(device)
        _winner_model.load_state_dict(_winner_sd); _winner_model.eval()

    generate_final_eval(_winner_model, _bc_eval_model, n_games=PLAYOFF_GAMES, save_games=5)
    _vis_logs = sorted(glob.glob(os.path.join(VIS_DIR, "*.json")))
    if _vis_logs:
        import zipfile as _zf
        with _zf.ZipFile(OUT_DIR + "/vis_logs.zip", "w", _zf.ZIP_DEFLATED) as _z:
            for _f in _vis_logs:
                _z.write(_f, os.path.basename(_f))
        print(f"zipped {len(_vis_logs)} vis log(s) -> out/vis_logs_v3.zip", flush=True)


if __name__ == "__main__":
    main()
