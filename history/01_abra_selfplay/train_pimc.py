# alphazero.py -- AlphaZero-style self-play trainer on the cabt env.
#
# Pipeline (locked across the design discussion):
#   belief(deck estimator) -> K=4 determinized worlds -> PIMC MCTS (K sequential
#   searches, N_sim/K sims each, root stats aggregated) -> per-action advantage
#   policy target + value return -> per-decision Sample -> ret backfilled at game
#   end -> pooled across the round -> advantage-regression policy loss + value MSE
#   -> backprop/Adam -> next round's improved net feeds better priors into search.
#
# ENGINE API (confirmed from the friend's decoded_selfplay.py, which is proven to
# run on this engine):
#   search_begin(obs, your_deck=, your_prize=, opponent_deck=, opponent_prize=,
#                opponent_hand=, opponent_active=) -> sandboxed search_state.
#   search_step(searchId, select) -> next search_state.  search_end() (no args).
#   Only ONE search context is live at a time, and states are bound to it -- so a
#   single shared tree cycling 4 worlds is NOT possible here; we do PIMC instead
#   (K sequential searches aggregated at the root). The root decision is always
#   the ACTING player's, whose legal options don't depend on opponent hidden info,
#   so the K worlds' root actions align 1:1 and aggregation is exact.
#
# POLICY GRADING = ADVANTAGE REGRESSION (chosen over softmax/visit-count CE):
#   policy target[i] = clamp(Q(child_i) - Q(root), -1, 1), aggregated across the K
#   worlds' root stats; trained with masked Huber regression on the decoder's tanh
#   per-option outputs. NO softmax, NO cross-entropy in the loss. This matches the
#   friend's proven approach and fits MyModel's tanh policy head (built for
#   regression, not softmax logits). The exp(.)-normalised softmax that forms PUCT
#   priors DURING search is unrelated to grading -- it's internal to MCTS.
#
# REWARD / VALUE TARGET (locked, distinct from the friend's TD(lambda) blend):
#   terminal win +1 / loss -1 / draw 0; potential-based prize shaping
#   phi_t = alpha(elapsed) * (opp_prizes_left - my_prizes_left) / 6 with
#   alpha(elapsed) = 0.3 * max(0, 1 - (elapsed/budget)/0.7)  (linear 0.3->0 over
#   the first 70% of training, then pure win/loss); GAMMA = 0.8. With gamma!=1 the
#   potential-shaped return telescopes to:
#       ret_t = GAMMA**(steps_remaining_for_that_player) * terminal - phi_t
#   value loss = VALUE_COEF * MSE(V(s), ret). Search NEVER sees this reward -- every
#   backup uses the network's own value head; ret only trains that head afterward.

import os, sys, json, time, math, random, collections, glob, gzip
from collections import Counter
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
           + glob.glob('**/cg-lib', recursive=True)):
    if _p and _p not in sys.path:
        sys.path.insert(0, _p)
from cg.api import (
    AreaType, OptionType, SelectContext, all_attack, all_card_data,
    search_begin, search_end, search_step, to_observation_class,
)
from cg.game import battle_start, battle_select, battle_finish, visualize_data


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
    if os.path.isfile(path):
        return torch.load(path, map_location=map_location)
    import io, zipfile
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as zf:
        for root, _, files in os.walk(path):
            for fname in sorted(files):
                fp = os.path.join(root, fname)
                arcname = "archive/" + os.path.relpath(fp, path).replace(os.sep, "/")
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


# ============================================================================
# Deck + card tables  (verbatim from hops_ppo.py)
# ============================================================================
# Alakazam ex / Dudunsparce (matches BC warm-start rr_model_bc_alakazam_d{D}.pth)
PILOT_DECK = [5, 5, 5, 13, 19, 19, 19, 19, 66, 66, 66, 65, 65, 65, 65, 741, 741, 741, 741, 742, 742, 742, 742, 743, 743, 743, 743, 1079, 1079, 1079, 1079, 1081, 1081, 1081, 1081, 1086, 1086, 1086, 1086, 1097, 1097, 1097, 1129, 1152, 1152, 1152, 1152, 1182, 1182, 1182, 1184, 1225, 1225, 1225, 1225, 1231, 1231, 1231, 1231, 1264]
assert len(PILOT_DECK) == 60
POOL_DECKS = [PILOT_DECK]

all_card   = all_card_data()
card_table = {c.cardId: c for c in all_card}
card_count = max(all_card, key=lambda c: c.cardId).cardId + 1
attack_count = max(all_attack(), key=lambda a: a.attackId).attackId + 1
num_words_encoder    = 24
encoder_size         = 22000
decoder_main_feature = 8
decoder_attack_offset = 14
decoder_card_offset   = decoder_attack_offset + attack_count
decoder_size = decoder_card_offset + (1 + decoder_main_feature + SelectContext.RECOVER_SPECIAL_CONDITION) * card_count


# ============================================================================
# Sparse encoder / decoder + MyModel  (verbatim -- the friend's encoder/net)
# ============================================================================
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
        value = torch.tanh(self.encoder_fc(enc).mean(0))
        p = self.decoder_bag(idc, odc, vdc).reshape(batch, -1, self.d_model).transpose(0, 1)
        for layer in self.decoder:
            p = layer(p, enc)
        p = torch.tanh(self.decoder_fc(p).transpose(0, 1).view(batch, -1))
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
# DECK ESTIMATOR (inference only -- model logic untouched per the README).
# Loads the trained Completer + meta + card features; belief() returns the
# per-card presence probs (Head A) and composition (Head B); sample_opponent_decks
# materialises K full 60-card decklists consistent with that belief. If any of the
# artifacts are missing, DECK_EST stays None and MCTS falls back to known_deck_fill
# (uniform draw from the known mirror deck) so the pipeline still runs.
# ============================================================================
class Completer(torch.nn.Module):
    def __init__(s, fdim, dcard, hid, nA, nB):
        super().__init__()
        s.card  = torch.nn.Sequential(torch.nn.Linear(fdim, dcard), torch.nn.ReLU(), torch.nn.Linear(dcard, dcard))
        s.gru   = torch.nn.GRU(dcard, hid, batch_first=True)
        s.headA = torch.nn.Linear(hid, nA)
        s.headB = torch.nn.Linear(hid, nB)
    def forward(s, rows, feat_t):
        cv = s.card(feat_t[rows]); h, _ = s.gru(cv); return s.headA(h), s.headB(h)


class DeckEstimator:
    def __init__(self, model, feat_t, meta):
        self.model = model; self.feat_t = feat_t
        self.id2row = {int(k): v for k, v in meta['id2row'].items()}
        self.vocabA = meta['vocabA']
        self.bucket_cols = meta['bucket_cols']
        self.cfg = meta['config']

    def belief(self, revealed_ids):
        rows = torch.tensor([[self.id2row.get(int(c), 0) for c in revealed_ids[:self.cfg['MAX_LEN']]]],
                            dtype=torch.long)
        if rows.numel() == 0:
            rows = torch.zeros((1, 1), dtype=torch.long)
        with torch.no_grad():
            logA, predB = self.model(rows, self.feat_t)
        pA   = torch.sigmoid(logA)[0, -1].numpy()
        comp = predB[0, -1].numpy()
        return pA, comp


def _load_deck_estimator():
    try:
        import pandas as pd
        meta_p = _find("deck_completer_meta.json", required=False)
        pth_p  = _find_weights("deck_completer.pth")
        cf_p   = _find("card_features.parquet", required=False)
        if not (meta_p and pth_p and cf_p):
            print("deck estimator artifacts not all found -> MCTS will use known_deck_fill fallback", flush=True)
            return None
        meta = json.load(open(meta_p))
        cf = pd.read_parquet(cf_p)
        feat_cols = meta['feat_cols']
        FEAT = np.zeros((len(cf) + 1, len(feat_cols)), np.float32)
        FEAT[1:] = cf[feat_cols].values.astype(np.float32)   # row 0 = pad/unknown
        feat_t = torch.tensor(FEAT)
        cfg = meta['config']
        m = Completer(len(feat_cols), cfg['D_CARD'], cfg['HIDDEN'], len(meta['vocabA']), len(meta['bucket_cols']))
        m.load_state_dict(_load_weights(pth_p, map_location="cpu"))
        m.eval()
        print("deck estimator loaded", flush=True)
        return DeckEstimator(m, feat_t, meta)
    except Exception as e:
        print(f"deck estimator load failed ({e!r}) -> known_deck_fill fallback", flush=True)
        return None


DECK_EST = _load_deck_estimator()
if os.environ.get("PERFECT_INFO", "1") == "1":
    DECK_EST = None   # perfect-info training: known-deck fill from revealed cards, no neural estimator


def opponent_seen_list(obs, your_index):
    """Ordered list of opponent card ids visible in public zones (active/bench +
    their attached energies/tools, then discard). Mirrors how reveal sequences
    were built for the estimator's training data."""
    opp = obs.current.players[1 - your_index]
    seen = []
    for grp in ((opp.active or []), (opp.bench or [])):
        for p in grp:
            if p is None: continue
            seen.append(p.id)
            seen += [e.id for e in (p.energyCards or [])]
            seen += [t.id for t in (p.tools or [])]
    seen += [c.id for c in (opp.discard or [])]
    return seen


def sample_opponent_decks(revealed_ids, K):
    """K full 60-card opponent decklists consistent with the belief. Revealed cards
    are certain; the rest are filled by Head-A presence probability (stochastic),
    respecting the 4-copy limit, padded to exactly 60 with a basic-energy filler.
    NOTE: Head-B composition targets are NOT yet enforced (the README's open TODO);
    this is presence-only + exact-60 padding. Refinement tracked separately."""
    pA, _comp = DECK_EST.belief(revealed_ids)
    vocabA = DECK_EST.vocabA
    decks = []
    for _ in range(K):
        deck = list(revealed_ids)
        cnt = Counter(deck)
        order = np.argsort(-(pA * np.random.uniform(0.85, 1.15, len(pA))))
        for idx in order:
            if len(deck) >= 60: break
            cid = int(vocabA[idx])
            if cnt[cid] >= 4: continue
            if np.random.rand() < pA[idx]:
                deck.append(cid); cnt[cid] += 1
        while len(deck) < 60:
            deck.append(1)          # basic-energy filler (matches friend's pad id)
        decks.append(deck[:60])
    return decks


def known_deck_fill(obs, your_index):
    """Fallback determinization (friend's): uniform draw from the known mirror deck.
    Returns (opp_deck, opp_hand, opp_prize) by the opponent's actual zone counts."""
    opp = obs.current.players[1 - your_index]
    dC, hC, pC = opp.deckCount, opp.handCount, len(opp.prize)
    seen = opponent_seen_list(obs, your_index)
    hidden = list(PILOT_DECK)
    for c in seen:
        if c in hidden: hidden.remove(c)
    random.shuffle(hidden)
    while len(hidden) < dC + hC + pC:
        hidden.append(1)
    return hidden[:dC], hidden[dC:dC + hC], hidden[dC + hC:dC + hC + pC]


def split_hidden(full_deck, obs, your_index):
    """Turn a belief-sampled 60-card decklist into (opp_deck, opp_hand, opp_prize):
    subtract the cards already public, shuffle the hidden remainder, split by the
    opponent's real zone counts."""
    opp = obs.current.players[1 - your_index]
    dC, hC, pC = opp.deckCount, opp.handCount, len(opp.prize)
    hidden = list(full_deck)
    for c in opponent_seen_list(obs, your_index):
        if c in hidden: hidden.remove(c)
    random.shuffle(hidden)
    while len(hidden) < dC + hC + pC:
        hidden.append(1)
    return hidden[:dC], hidden[dC:dC + hC], hidden[dC + hC:dC + hC + pC]


# ============================================================================
# Config
# ============================================================================
os.makedirs("out", exist_ok=True)

LOG_GAMES  = bool(int(os.environ.get("LOG_GAMES", "1")))
LOG_DIR    = os.environ.get("LOG_DIR", "logs_out")
LOG_GAMES_PER_ROUND = int(os.environ.get("LOG_GAMES_PER_ROUND", 0))
_game_counter = 0
_END_REASON = {1: "prizes", 2: "deckout", 3: "no_active", 4: "card_effect"}

# ---- REWARD (locked) ----
WIN_REWARD, LOSS_REWARD = 1.0, -1.0
GAMMA      = float(os.environ.get("GAMMA", 0.99))           # PER-TURN discount (fixes 0.8**decision bug)
N_PRIZES   = 6
PRIZE_ALPHA0      = float(os.environ.get("PRIZE_ALPHA0", 0.3))       # full 6-prize swing weight
PRIZE_HOURS       = float(os.environ.get("PRIZE_HOURS", 6.0))        # prize potential ON for first 6h, then 0

# ---- MCTS ----
K_WORLDS         = int(os.environ.get("K_WORLDS", 1))         # perfect-info revealed-cards fill -> 1 world
N_SIM_START      = int(os.environ.get("N_SIM_START", 24))
N_SIM_END        = int(os.environ.get("N_SIM_END", 128))
POLICY_TEMP      = float(os.environ.get("POLICY_TEMP", 5.0))   # prior sharpening exp(policy*T) (search-internal, not grading)
DIRICHLET_EPS    = float(os.environ.get("DIRICHLET_EPS", 0.25))
TEMP_CUTOFF_TURN = int(os.environ.get("TEMP_CUTOFF_TURN", 16))
MOVE_TEMPERATURE = float(os.environ.get("MOVE_TEMPERATURE", 1.0))
EXPLORE_FLOOR    = float(os.environ.get("EXPLORE_FLOOR", 0.4))  # within-run exploration decay floor
EVAL_NSIM        = int(os.environ.get("EVAL_NSIM", 24))

# ---- training ----
LR               = float(os.environ.get("LR", 3e-4))
LR_FINAL         = float(os.environ.get("LR_FINAL", 1e-5))
WEIGHT_DECAY     = float(os.environ.get("WEIGHT_DECAY", 1e-4))
GRAD_CLIP        = 1.0
VALUE_COEF       = float(os.environ.get("VALUE_COEF", 0.5))   # weight on value MSE (policy regression weight = 1)
BATCH_SIZE       = int(os.environ.get("BATCH_SIZE", 128))
GAMES_PER_ROUND  = int(os.environ.get("GAMES_PER_ROUND", 4))  # small: few games/round; replay buffer reuses them
MAX_HOURS        = float(os.environ.get("MAX_HOURS", 11.0))
CHECKPOINT_EVERY = int(os.environ.get("CHECKPOINT_EVERY", 5))
BC_EVAL_EVERY    = int(os.environ.get("BC_EVAL_EVERY",   100))
CKPT_EVAL_EVERY  = int(os.environ.get("CKPT_EVAL_EVERY", 100))
EVAL_GAMES       = int(os.environ.get("EVAL_GAMES", 20))
N_WORKERS        = int(os.environ.get("N_WORKERS", os.cpu_count() or 2))
D_MODEL          = int(os.environ.get("D_MODEL", 64))         # model width: 64 (BC sweet spot) or 32
CONF_GATE        = float(os.environ.get("CONF_GATE", 0.90))   # deploy: skip search if top prior > this (0=off)

BC_WEIGHTS      = _find_weights(os.environ.get("BC_NAME", f"rr_model_bc_alakazam_d{D_MODEL}.pth"))
_resume_name    = os.environ.get("RESUME_WEIGHTS", "")
RESUME_WEIGHTS  = _find_weights(_resume_name) if _resume_name else None


def prize_alpha_for(elapsed_secs):
    """Prize potential decays linearly PRIZE_ALPHA0 -> 0 over the FIRST PRIZE_HOURS,
    then stays 0 for the rest of the run (pure win reward + value from there on)."""
    return PRIZE_ALPHA0 * max(0.0, 1.0 - elapsed_secs / (PRIZE_HOURS * 3600.0))


def n_sim_for(elapsed_secs):
    """Locked schedule: linear N_SIM_START -> N_SIM_END over the whole run."""
    frac = min(1.0, elapsed_secs / (MAX_HOURS * 3600))
    return int(round(N_SIM_START + (N_SIM_END - N_SIM_START) * frac))


def explore_for(elapsed_secs):
    frac = min(1.0, elapsed_secs / (MAX_HOURS * 3600))
    return max(EXPLORE_FLOOR, 1.0 - frac)


# ============================================================================
# MCTS  (PUCT loop + node/prior formation adapted from the friend's proven code;
# determinization swapped to K belief-sampled worlds, aggregated PIMC-style)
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
                for j in range(idx + 1, len(indices)): indices[j] = indices[j - 1] + 1
                break
        else: break
    return actions


class Child:
    __slots__ = ("node", "select", "prob")
    def __init__(self, select, prob): self.node = None; self.select = select; self.prob = prob

class Node:
    __slots__ = ("value", "total", "visit", "parent", "children", "state")
    def __init__(self, parent, state):
        self.value = -2.0; self.total = 0.0; self.visit = 0
        self.parent = parent; self.children = []; self.state = state
    def backprop(self, value):
        self.total += value; self.visit += 1
        if self.parent is not None: self.parent.backprop(value)


def create_node(parent, search_state, your_index, your_deck, model, is_root=False, dirichlet_eps=0.0):
    node = Node(parent, search_state)
    obs = search_state.observation; state = obs.current
    if state.result >= 0:
        node.value = 0 if state.result == 2 else (1 if state.result == your_index else -1)
        node.backprop(node.value); return node, None, None
    actions = enumerate_actions(obs)
    sv_enc = get_encoder_input(obs, your_deck); sv_dec = get_decoder_input(obs, actions)
    value, policy = eval_nn(sv_enc, sv_dec, model)
    v = value if state.yourIndex == your_index else -value
    node.value = v; node.backprop(v)
    s = 0.0
    for i in range(len(policy)):
        p = math.exp(policy[i] * POLICY_TEMP); node.children.append(Child(actions[i], p)); s += p
    for c in node.children: c.prob /= s

    root_entropy = None
    if is_root and len(node.children) > 1 and dirichlet_eps > 0:
        alpha = 10.0 / len(node.children)          # LOCKED: dynamic Dirichlet alpha = 10 / A_legal
        noise = np.random.dirichlet([alpha] * len(node.children))
        for c, n in zip(node.children, noise):
            c.prob = (1 - dirichlet_eps) * c.prob + dirichlet_eps * float(n)
        probs = np.array([c.prob for c in node.children])
        ent = -(probs * np.log(np.clip(probs, 1e-9, None))).sum()
        root_entropy = float(ent / math.log(len(node.children)))
    return node, (sv_enc, sv_dec), root_entropy


def _run_search(root, your_index, your_deck, model, n_sim):
    for _si in range(n_sim):
        if _si >= 8 and len(root.children) >= 2:              # early stop: top child's lead is unbeatable
            vis = sorted((c.node.visit if c.node is not None else 0) for c in root.children)
            if vis[-1] > vis[-2] + (n_sim - _si):
                break
        current = root
        while True:
            best = -1e9; nxt = current.children[0]
            c = 0.4 * math.sqrt(current.visit)
            for child in current.children:
                visit = 0
                if child.node is None:
                    v = current.total / current.visit
                else:
                    v = child.node.total / child.node.visit; visit = child.node.visit
                if current.state.observation.current.yourIndex != your_index: v = -v
                v += c * child.prob / (1 + visit)
                if best < v: best = v; nxt = child
            if nxt.node is None:
                ss = search_step(current.state.searchId, nxt.select)
                nxt.node, _, _ = create_node(current, ss, your_index, your_deck, model)
                break
            else:
                current = nxt.node
                if current.state.observation.current.result >= 0:
                    current.backprop(current.value); break


def _build_worlds(obs, your_index, revealed_ids, K):
    state = obs.current
    yps = state.players[your_index]
    active = state.players[1 - your_index].active
    opp_active = [1072] if (len(active) > 0 and active[0] is None) else []
    yd_n, yp_n = yps.deckCount, len(yps.prize)
    decks = sample_opponent_decks(revealed_ids, K) if DECK_EST is not None else None
    worlds = []
    for k in range(K):
        if decks is not None:
            opp_deck, opp_hand, opp_prize = split_hidden(decks[k], obs, your_index)
        else:
            opp_deck, opp_hand, opp_prize = known_deck_fill(obs, your_index)
        worlds.append(dict(
            your_deck=random.sample(PILOT_DECK, yd_n),
            your_prize=random.sample(PILOT_DECK, yp_n),
            opp_deck=opp_deck, opp_hand=opp_hand, opp_prize=opp_prize, opp_active=opp_active))
    return worlds


def _true_world(obs, your_index, true_opp_hand):
    """Single PERFECT-INFO world: opponent's ACTUAL tracked hand (NO determinization).
    Unseen cards fill deck/prize arbitrarily -- the opponent's next DRAW is never estimated."""
    state = obs.current
    yps = state.players[your_index]
    opp = state.players[1 - your_index]
    active = opp.active
    opp_active = [1072] if (len(active) > 0 and active[0] is None) else []
    dC, pC = opp.deckCount, len(opp.prize)
    hand = list(true_opp_hand or [])[:opp.handCount]
    known = Counter(hand)                                   # tracked hand + visible board + discard
    for grp in ((opp.active or []), (opp.bench or [])):
        for pk in grp:
            if pk is None: continue
            known[pk.id] += 1
            for e in (pk.energyCards or []): known[e.id] += 1
            for t in (pk.tools or []): known[t.id] += 1
    for c in (opp.discard or []): known[c.id] += 1
    remaining = list((Counter(PILOT_DECK) - known).elements()); random.shuffle(remaining)
    while len(hand) < opp.handCount and remaining: hand.append(remaining.pop())   # pad if tracker stale
    opp_deck = remaining[:dC]; opp_prize = remaining[dC:dC + pC]
    return dict(your_deck=random.sample(PILOT_DECK, yps.deckCount),
                your_prize=random.sample(PILOT_DECK, len(yps.prize)),
                opp_deck=opp_deck, opp_hand=hand, opp_prize=opp_prize, opp_active=opp_active)


def mcts_agent(obs_dict, your_deck, model, revealed_ids, n_sim, explore_f=1.0, noisy=True, true_opp_hand=None):
    """PIMC over K belief-sampled worlds. Runs K sequential searches (n_sim//K sims
    each), aggregates root child visit/value across worlds (root actions align since
    the root is the acting player's own decision), then:
      - policy target[i] = clamp(Q(child_i) - Q(root), -1, 1)   [advantage regression]
      - move = temperature-sampled (early) / argmax (late) by aggregated visits."""
    obs = to_observation_class(obs_dict)
    your_index = obs.current.yourIndex
    state = obs.current
    # --- throughput gates: skip search where it cannot matter ---
    actions0 = enumerate_actions(obs)
    if len(actions0) <= 1:                                    # forced move -> no decision, no search
        sv_e = get_encoder_input(obs, your_deck); sv_d = get_decoder_input(obs, actions0)
        s0 = Sample(sv_e, sv_d, [0.0]); s0.turn = state.turn
        return (actions0[0] if actions0 else []), s0
    if (not noisy) and CONF_GATE > 0:                         # DEPLOY only: trust a dominant policy prior
        sv_e = get_encoder_input(obs, your_deck); sv_d = get_decoder_input(obs, actions0)
        _, pol0 = eval_nn(sv_e, sv_d, model)
        ex = np.exp(np.array(pol0) * POLICY_TEMP); pr = ex / ex.sum()
        if pr.max() > CONF_GATE:
            s0 = Sample(sv_e, sv_d, [0.0] * len(actions0)); s0.turn = state.turn
            return actions0[int(pr.argmax())], s0
    if true_opp_hand is not None:
        worlds = [_true_world(obs, your_index, true_opp_hand)]        # PERFECT INFO: real hand, 1 world
    else:
        worlds = _build_worlds(obs, your_index, revealed_ids, K_WORLDS)
    sims_per = max(1, n_sim // K_WORLDS)

    agg_visit = None; agg_total = None
    root_total = 0.0; root_visit = 0
    selects = None; root_sv = None; root_entropy = None

    for w in worlds:
        search_state = search_begin(
            obs, your_deck=w["your_deck"], your_prize=w["your_prize"],
            opponent_deck=w["opp_deck"], opponent_prize=w["opp_prize"],
            opponent_hand=w["opp_hand"], opponent_active=w["opp_active"])
        root, sv, ent = create_node(None, search_state, your_index, your_deck, model,
                                    is_root=True, dirichlet_eps=(DIRICHLET_EPS * explore_f if noisy else 0.0))
        _run_search(root, your_index, your_deck, model, sims_per)

        if agg_visit is None:
            n = len(root.children)
            agg_visit = [0] * n; agg_total = [0.0] * n
            selects = [c.select for c in root.children]; root_sv = sv; root_entropy = ent
        for i, child in enumerate(root.children):
            if i >= len(agg_visit): break        # defensive: root sets align across worlds
            if child.node is not None:
                agg_visit[i] += child.node.visit; agg_total[i] += child.node.total
        root_total += root.total; root_visit += root.visit
        search_end()

    # aggregated Q-values -> per-action advantage policy target
    q_root = root_total / max(root_visit, 1)
    q_child = [(agg_total[i] / agg_visit[i]) if agg_visit[i] > 0 else None for i in range(len(agg_visit))]
    min_value = min([q for q in q_child if q is not None], default=q_root)
    policy = []
    for i in range(len(agg_visit)):
        if q_child[i] is None:
            adv = min_value - q_root - 0.03
        else:
            adv = q_child[i] - q_root
        policy.append(max(-1.0, min(1.0, adv)))

    # move selection from aggregated visit counts
    visits = np.array(agg_visit, dtype=np.float64)
    turn = state.turn
    temperature = (MOVE_TEMPERATURE * explore_f) if (noisy and turn <= TEMP_CUTOFF_TURN) else 0.0
    if temperature > 0.01 and visits.sum() > 0:
        probs = visits ** (1.0 / temperature); probs = probs / probs.sum()
        idx = int(np.random.choice(len(visits), p=probs))
    elif visits.sum() > 0:
        idx = int(np.argmax(visits))
    else:
        idx = 0

    sample = Sample(root_sv[0], root_sv[1], policy, root_entropy=root_entropy)
    sample.turn = state.turn
    return selects[idx], sample


def random_agent(obs_dict):
    obs = to_observation_class(obs_dict)
    n, k = len(obs.select.option), obs.select.maxCount
    return random.sample(range(n), min(k, n)) if n > 0 else []


# ============================================================================
# Training sample: policy = per-action advantage target; ret = locked value target.
# ============================================================================
class Sample:
    __slots__ = ("sv_enc", "sv_dec", "policy", "phi", "ret", "root_entropy", "turn")
    def __init__(self, sv_enc, sv_dec, policy, root_entropy=None):
        self.sv_enc = sv_enc; self.sv_dec = sv_dec; self.policy = policy
        self.phi = 0.0; self.ret = 0.0; self.root_entropy = root_entropy; self.turn = 0


# ============================================================================
# Lite log step (for the plot generator)
# ============================================================================
def _lite_mons(lst):
    return [{"hp": m.get("hp"), "energies": list(m.get("energies") or [])}
            for m in (lst or []) if m]

def _lite_player(p):
    return {"active": _lite_mons(p.get("active")), "bench": _lite_mons(p.get("bench")),
            "handCount": p.get("handCount", len(p.get("hand") or [])),
            "deckCount": p.get("deckCount", 0), "prize": [None] * len(p.get("prize") or [])}

def _lite_step(obs, action, side):
    cur = obs["current"]; players = cur.get("players") or []; sel = obs.get("select") or {}
    step = [None, None]
    step[side] = {"observation": {"current": {
                        "turn": cur.get("turn"), "yourIndex": cur.get("yourIndex"),
                        "result": cur.get("result"), "energyAttached": cur.get("energyAttached"),
                        "players": [_lite_player(p) for p in players]},
                  "select": {"type": sel.get("type"), "context": sel.get("context"),
                             "option": [{"type": o.get("type")} for o in (sel.get("option") or [])]}},
                  "action": action}
    return step


# ============================================================================
# Self-play game -> samples (advantage policy targets + locked gamma=0.8 returns)
# ============================================================================
def play_one_game(model, sample_list, prize_alpha=0.0, n_sim=24, explore_f=1.0,
                  log=False, game_id=None, log_dir=None, entropy_list=None):
    global _game_counter
    obs, start = battle_start(PILOT_DECK, PILOT_DECK)
    if start.errorPlayer >= 0:
        return None, 0.0
    samples = [[], []]
    steps = [] if log else None
    revealed = {0: [], 1: []}; prev_seen = {0: Counter(), 1: Counter()}
    true_hand = {0: [], 1: []}                                    # perfect-info cross-turn hand tracker
    while obs["current"]["result"] < 0:
        side = obs["current"]["yourIndex"]
        obs_obj = to_observation_class(obs)
        true_hand[side] = [c.id for c in (obs_obj.current.players[side].hand or [])]  # cache MY real hand
        cur_seen = opponent_seen_list(obs_obj, side)
        cur_counter = Counter(cur_seen)
        for cid, c in (cur_counter - prev_seen[side]).items():
            revealed[side] += [cid] * c
        prev_seen[side] = cur_counter

        selected, s = mcts_agent(obs, PILOT_DECK, model, revealed[side], n_sim,
                                 explore_f=explore_f, noisy=True,
                                 true_opp_hand=true_hand[1 - side])   # feed opponent's REAL hand
        if log:
            steps.append(_lite_step(obs, selected, side))
        if entropy_list is not None and s.root_entropy is not None:
            entropy_list.append(s.root_entropy)
        my_rem  = len(obs["current"]["players"][side]["prize"])
        opp_rem = len(obs["current"]["players"][1 - side]["prize"])
        s.phi = prize_alpha * (opp_rem - my_rem) / N_PRIZES
        samples[side].append(s)
        obs = battle_select(selected)
    battle_finish()

    res = obs["current"]["result"]
    final_rem = [len(obs["current"]["players"][k]["prize"]) for k in range(2)]

    if log and steps:
        game_rewards = [0.0, 0.0]
        if res != 2:
            game_rewards[res] = WIN_REWARD; game_rewards[1 - res] = LOSS_REWARD
        end_reason = "unknown"
        for l in (obs.get("logs") or []):
            if l.get("type") == 23:
                end_reason = _END_REASON.get(l.get("reason"), "unknown"); break
        record = {"info": {"TeamNames": ["agent", "agent"]}, "rewards": game_rewards,
                  "statuses": ["DONE", "DONE"], "end_result": res, "end_reason": end_reason, "steps": steps}
        out_dir = log_dir or LOG_DIR; os.makedirs(out_dir, exist_ok=True)
        if game_id is not None:
            name = f"game_{game_id}.json.gz"
        else:
            _game_counter += 1
            name = f"game_{_game_counter}.json.gz"
        with gzip.open(os.path.join(out_dir, name), "wt", encoding="utf-8") as f:
            json.dump(record, f)

    # PER-TURN discounted return: ret_t = GAMMA**turns_remaining * terminal - phi_t, clamped [-1,1]
    # (fixes the old GAMMA**decision bug where 0.8**~150 decisions annihilated the terminal signal)
    final_turn = obs["current"]["turn"]
    for i in range(2):
        seq = samples[i]; T = len(seq)
        if T == 0: continue
        terminal = 0.0 if res == 2 else (WIN_REWARD if i == res else LOSS_REWARD)
        for t in range(T):
            turns_remaining = max(0, final_turn - seq[t].turn)
            r = (GAMMA ** turns_remaining) * terminal - seq[t].phi
            seq[t].ret = max(-1.0, min(1.0, r))
            sample_list.append(seq[t])

    prize_diff = 0.0 if res == 2 else float(final_rem[1 - res] - final_rem[res]) / N_PRIZES
    return res, prize_diff


# ============================================================================
# Training: advantage-regression policy loss (masked Huber on tanh outputs) +
# value MSE on the locked return. 64-padding + mask handles variable action counts.
# ============================================================================
class LearnInput:
    def __init__(self): self.index = []; self.value = []; self.offset = []
    def add(self, sv):
        base = len(self.index)
        self.index.extend(sv.index); self.value.extend(sv.value)
        self.offset.extend(o + base for o in sv.offset)

loss_fn_dec = torch.nn.HuberLoss(reduction="none", delta=0.1)   # policy advantage regression


def train_on(model, optimizer, sample_list):
    if len(sample_list) < BATCH_SIZE:
        return {}
    random.shuffle(sample_list)
    tot_pl = tot_vl = ent_sum = 0.0; nb = 0
    for i in range(len(sample_list) // BATCH_SIZE):
        input_enc = LearnInput(); input_dec = LearnInput()
        mask = []; label_enc = []; label_dec = []
        start = BATCH_SIZE * i
        for j in range(start, start + BATCH_SIZE):
            s = sample_list[j]
            input_enc.add(s.sv_enc); input_dec.add(s.sv_dec)
            label_enc.append(s.ret); label_dec.extend(s.policy)
            for _ in range(len(s.policy)): mask.append(1.0)
            for _ in range(64 - len(s.policy)):
                mask.append(0.0); label_dec.append(0.0); input_dec.offset.append(len(input_dec.index))
        mask_t  = torch.tensor(mask, dtype=torch.float32, device=device).view(BATCH_SIZE, -1)
        lab_enc = torch.tensor(label_enc, dtype=torch.float32, device=device).view(BATCH_SIZE, -1)
        lab_dec = torch.tensor(label_dec, dtype=torch.float32, device=device).view(BATCH_SIZE, -1)
        optimizer.zero_grad()
        out_enc, out_dec = model(
            torch.tensor(input_enc.index, dtype=torch.int32, device=device),
            torch.tensor(input_enc.value, dtype=torch.float32, device=device),
            torch.tensor(input_enc.offset, dtype=torch.int32, device=device),
            torch.tensor(input_dec.index, dtype=torch.int32, device=device),
            torch.tensor(input_dec.value, dtype=torch.float32, device=device),
            torch.tensor(input_dec.offset, dtype=torch.int32, device=device))
        loss_enc = VALUE_COEF * ((out_enc - lab_enc) ** 2).mean()                 # value MSE (locked)
        loss_dec = (loss_fn_dec(out_dec, lab_dec) * mask_t).sum() / float(BATCH_SIZE)  # policy advantage regression
        (loss_enc + loss_dec).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        optimizer.step()
        tot_pl += float(loss_dec.item()); tot_vl += float(loss_enc.item())
        ent_sum += float(((lab_dec.abs() * mask_t).sum() / mask_t.sum()).item())
        nb += 1
    nb = max(nb, 1)
    return {"policy_loss": tot_pl / nb, "value_loss": tot_vl / nb, "adv_mag": ent_sum / nb}


# ============================================================================
# Eval: greedy MCTS current model vs a frozen opponent model (slow -- MCTS/move).
# ============================================================================
def eval_vs_model(model, opp_model, n_games=EVAL_GAMES, n_sim=EVAL_NSIM):
    wins = losses = draws = played = 0
    model.eval(); opp_model.eval()
    with torch.inference_mode():
        attempts = 0
        while played < n_games and attempts < n_games * 4:
            obs, start = battle_start(PILOT_DECK, PILOT_DECK)
            if start.errorPlayer >= 0:
                battle_finish(); attempts += 1; continue
            model_side = attempts % 2; attempts += 1
            revealed = {0: [], 1: []}; prev_seen = {0: Counter(), 1: Counter()}
            while obs["current"]["result"] < 0:
                cur = obs["current"]["yourIndex"]
                obs_obj = to_observation_class(obs)
                cc = Counter(opponent_seen_list(obs_obj, cur))
                for cid, c in (cc - prev_seen[cur]).items(): revealed[cur] += [cid] * c
                prev_seen[cur] = cc
                m = model if cur == model_side else opp_model
                selected, _ = mcts_agent(obs, PILOT_DECK, m, revealed[cur], n_sim,
                                         explore_f=0.0, noisy=False)
                obs = battle_select(selected)
            res = obs["current"]["result"]; battle_finish(); played += 1
            if res == 2: draws += 1
            elif res == model_side: wins += 1
            else: losses += 1
    total = max(played, 1)
    return wins / total, wins, losses, draws


def zip_logs(src_dir, zip_path):
    import zipfile
    logs = sorted(glob.glob(os.path.join(src_dir, "*.json.gz")))
    if not logs:
        print(f"no logs in {src_dir} to zip", flush=True); return 0
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in logs: zf.write(f, os.path.basename(f))
    print(f"zipped {len(logs)} logs -> {zip_path} ({os.path.getsize(zip_path)/1e6:.0f} MB)", flush=True)
    return len(logs)


# ============================================================================
# Parallel collection (pool.map per round; n_sim + prize_alpha threaded in)
# ============================================================================
def _play_games_worker(args):
    torch.set_num_threads(1)
    state_dict, n_games, prize_alpha, n_sim, explore_f, log_count, tag = args
    if log_count > 0: os.makedirs(LOG_DIR, exist_ok=True)
    m = MyModel(D_MODEL, 2, 256, 1, 1); m.load_state_dict(state_dict); m.eval()
    samples = []; game_stats = []; entropy_list = []
    for gi in range(n_games):
        do_log = gi < log_count
        gid = f"{tag}_{gi}" if do_log else None
        res, pdiff = play_one_game(m, samples, prize_alpha=prize_alpha, n_sim=n_sim,
                                   explore_f=explore_f, log=do_log, game_id=gid, entropy_list=entropy_list)
        if res is not None: game_stats.append((res, pdiff))
    return samples, game_stats, entropy_list


def collect_games(model, total_games, prize_alpha, n_sim, explore_f, pool=None, round_id=0):
    log_total = 0 if not LOG_GAMES else (total_games if LOG_GAMES_PER_ROUND <= 0 else min(LOG_GAMES_PER_ROUND, total_games))
    if pool is None:
        samples = []; game_stats = []; entropy_list = []
        for gi in range(total_games):
            do_log = gi < log_total
            gid = f"r{round_id}_{gi}" if do_log else None
            res, pdiff = play_one_game(model, samples, prize_alpha=prize_alpha, n_sim=n_sim,
                                       explore_f=explore_f, log=do_log, game_id=gid, entropy_list=entropy_list)
            if res is not None: game_stats.append((res, pdiff))
        return samples, game_stats, entropy_list
    state_dict = {k: v.cpu() for k, v in model.state_dict().items()}
    base, rem = divmod(total_games, N_WORKERS)
    counts = [base + (1 if i < rem else 0) for i in range(N_WORKERS)]
    lbase, lrem = divmod(log_total, N_WORKERS)
    log_counts = [lbase + (1 if i < lrem else 0) for i in range(N_WORKERS)]
    args = [(state_dict, counts[w], prize_alpha, n_sim, explore_f, log_counts[w], f"r{round_id}w{w}")
            for w in range(N_WORKERS)]
    samples, game_stats, entropy_list = [], [], []
    for s, g, e in pool.map(_play_games_worker, args):
        samples.extend(s); game_stats.extend(g); entropy_list.extend(e)
    return samples, game_stats, entropy_list


# ============================================================================
# Main loop
# ============================================================================
def main():
    try:
        usable = len(os.sched_getaffinity(0))
    except AttributeError:
        usable = os.cpu_count()
    print(f"CPU: logical={os.cpu_count()} usable={usable} -> N_WORKERS={N_WORKERS}", flush=True)
    torch.set_num_threads(max(usable, 1))

    model = MyModel(D_MODEL, 2, 256, 1, 1).to(device)
    if RESUME_WEIGHTS:
        model.load_state_dict(_load_weights(RESUME_WEIGHTS, map_location=device)); print("resumed:", RESUME_WEIGHTS)
    elif BC_WEIGHTS:
        model.load_state_dict(_load_weights(BC_WEIGHTS, map_location=device)); print("warm-started from BC:", BC_WEIGHTS)
    else:
        print("WARNING: no weights found -- training from random init")
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    _bc_eval_model = None
    if BC_WEIGHTS:
        try:
            _bc_eval_model = MyModel(D_MODEL, 2, 256, 1, 1).to(device)
            _bc_eval_model.load_state_dict(_load_weights(BC_WEIGHTS, map_location=device)); _bc_eval_model.eval()
            print("BC model loaded for eval", flush=True)
        except Exception as _e:
            print(f"BC eval model unavailable ({_e})", flush=True); _bc_eval_model = None

    _frozen_model = MyModel(D_MODEL, 2, 256, 1, 1).to(device)
    _frozen_model.load_state_dict(model.state_dict()); _frozen_model.eval()
    _frozen_rnd = 0; _ckpt_count = 1
    torch.save(model.state_dict(), "out/rr_model_az_ckpt1.pth")
    _best1 = _best2 = _best3 = 0.0

    pool = None
    if N_WORKERS > 1:
        try:
            pool = multiprocessing.get_context("spawn").Pool(N_WORKERS)
            print(f"parallel collection: {N_WORKERS} spawn workers", flush=True)
        except Exception as e:
            print(f"pool init failed ({e!r}); sequential", flush=True); pool = None
    else:
        print("sequential collection (N_WORKERS=1)", flush=True)

    replay = []
    BUFFER_SIZE   = int(os.environ.get("BUFFER_SIZE", 40000))   # replay buffer of recent samples
    TRAIN_SAMPLES = int(os.environ.get("TRAIN_SAMPLES", 4096))  # samples drawn from buffer per round
    start_time = time.time()
    deadline = start_time + MAX_HOURS * 3600 - 600
    rnd = 0
    try:
      while time.time() < deadline:
        elapsed = time.time() - start_time
        lr_now = LR + (LR_FINAL - LR) * min(elapsed / (MAX_HOURS * 3600), 1.0)
        for _pg in optimizer.param_groups: _pg["lr"] = lr_now
        alpha = prize_alpha_for(elapsed); n_sim = n_sim_for(elapsed); ef = explore_for(elapsed)

        _tc = time.time()
        samples, game_stats, ent_list = collect_games(model, GAMES_PER_ROUND, alpha, n_sim, ef, pool=pool, round_id=rnd)
        replay.extend(samples)
        if len(replay) > BUFFER_SIZE: replay[:] = replay[-BUFFER_SIZE:]     # keep only recent samples
        _t_collect = time.time() - _tc
        _tu = time.time()
        train_batch = random.sample(replay, min(len(replay), TRAIN_SAMPLES))  # train on buffer sample
        m = train_on(model, optimizer, train_batch)
        _t_update = time.time() - _tu

        draws = sum(1 for r, _ in game_stats if r == 2)
        avg_ent = (sum(ent_list) / len(ent_list)) if ent_list else float("nan")
        print(f"round {rnd:4d} | {elapsed/3600:.2f}h | lr {lr_now:.2e} | nsim {n_sim} | a {alpha:.3f} | "
              f"ef {ef:.2f} | samples {len(samples):5d} | pl {m.get('policy_loss',0):.4f} | "
              f"vl {m.get('value_loss',0):.4f} | advmag {m.get('adv_mag',0):.3f} | "
              f"rootH {avg_ent:.3f} | draws {draws}", flush=True)
        print(f"         timing | collect {_t_collect:6.1f}s | update {_t_update:6.1f}s", flush=True)

        if (rnd + 1) % CHECKPOINT_EVERY == 0:
            path = f"out/rr_model_az_{rnd+1}.pth"; torch.save(model.state_dict(), path)
            for _old in sorted(glob.glob("out/rr_model_az_[0-9]*.pth"))[:-5]: os.remove(_old)
            print("  saved", path, flush=True)
        if _bc_eval_model is not None and (rnd + 1) % BC_EVAL_EVERY == 0:
            wr, w, l, d = eval_vs_model(model, _bc_eval_model, EVAL_GAMES)
            print(f"  eval vs BC: {wr:.1%} ({w}W-{l}L-{d}D)", flush=True)
            if wr > _best3:
                for a, b in (("best2","best1"),("best3","best2")):
                    if os.path.exists(f"out/rr_model_az_{a}.pth"): os.replace(f"out/rr_model_az_{a}.pth", f"out/rr_model_az_{b}.pth")
                torch.save(model.state_dict(), "out/rr_model_az_best3.pth")
                _best1, _best2, _best3 = _best2, _best3, wr
                print(f"  ** new peak BC {wr:.1%}", flush=True)
        if (rnd + 1) % CKPT_EVAL_EVERY == 0:
            wr, w, l, d = eval_vs_model(model, _frozen_model, EVAL_GAMES)
            print(f"  eval vs ckpt-{_frozen_rnd}: {wr:.1%} ({w}W-{l}L-{d}D)", flush=True)
            _frozen_model.load_state_dict(model.state_dict()); _frozen_rnd = rnd + 1; _ckpt_count += 1
            torch.save(model.state_dict(), f"out/rr_model_az_ckpt{_ckpt_count}.pth")
        rnd += 1
    finally:
        if pool is not None: pool.terminate(); pool.join()

    torch.save(model.state_dict(), "out/rr_model_az_final.pth")
    print("done. final: out/rr_model_az_final.pth")
    if LOG_GAMES: zip_logs(LOG_DIR, "out/replay_logs.zip")


if __name__ == "__main__":
    main()
