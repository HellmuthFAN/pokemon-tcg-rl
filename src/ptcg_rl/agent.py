"""
PTCG AI Battle -- PURE-POLICY (ARGMAX) submission agent.
v88 encoder/decoder/model architecture, marnies_grimmsnarl_ex_main deck.

NO SEARCH. Every decision is the network's raw policy argmax -- greedy, no
MCTS, no lookahead rollouts, no value-guided anything. The critic is computed
(the forward pass returns it) but never read.

This is the exact pattern of `_greedy_move` + `reinforce_agent(greedy=True)`
from v88_league.py, the trainer that produced this checkpoint, in the same
order those two enforce:

    TurnMemory.observe(obs)          BEFORE encoding
    DeckTracker.features(obs, deck)  threaded into the encoder as deck_state
    deck                             threaded into the DECODER as well
    argmax over the policy
    TurnMemory.record_action(...)    AFTER choosing

Every one of those four is load-bearing and silently degrades rather than
raising if omitted:
  * `hist=None`       -> a zeroed history word. The v75 lineage measured 5%
                         instead of 53% from exactly this train/play mismatch.
  * `deck_state=None` -> a zeroed v81 deck token (depletion + prize deduction).
  * decoder `deck=None` -> drops the lookahead block.
None of the three errors. They just make the model see a different feature
space than it was trained on.

ARCHITECTURE: bc_common_v88.py is SLICED from the trainer's own layout module
(grimmsnarl_v86x_crossplay.py @ LAYOUT_ID 'v88'), not retyped. A hand-copied
encoder is the specific failure this project has already paid for -- a private
copy drifts from the shared feature layout without ever raising. See the header
of bc_common_v88.py for exactly what was kept and what was dropped.

CHECKPOINT: grimmsnarl_v88.pth (renamed from shxp_ckpt6.pth). All 71 state_dict
keys are verified against this exact CrossplayModel below before loading --
encoder_bag 27000x128, decoder_bag 75659x128 (the v88 width; v86y's 75657 and
v85's 75631 are REFUSED, there is no migration path), value_token/value_head,
2 encoder layers, 2 decoder layers with self-attention INSIDE each layer (no
trailing `sa.*` block), decoder_norm. A checkpoint from any other architecture
fails loudly at the shape check, not silently.

Bundle in the archive root: main.py, bc_common_v88.py, grimmsnarl_v88.pth,
eff_damage.py, card_semantics_v3.json, attack_semantics_v3.json,
effective_damage.json, eff_formulas.json, ability_damage.json, cg/

The engine returns the 60-card deck on the first call (select is None), then an
action (list of option indices) every call after. agent(obs_dict) MUST be the
last def in this file.
"""
import os, sys, collections, json

# Weights: PTCG_WEIGHTS, else grimmsnarl_v88.pth in the working directory.
# (The Kaggle bundle resolved its own directory without __file__; see the
#  shipped main.py in the release for that version.)

# POLICY_LOGIT_SCALE must be set BEFORE bc_common_v88 is imported -- it is read
# at module level there. 2.5 is what v88_league.py sets via os.environ.
# setdefault, i.e. the value this checkpoint was trained under. For a pure
# argmax agent the logit scale is provably irrelevant (s*tanh(x/s) is monotonic
# increasing in x, so it cannot reorder the candidates), but it is pinned
# anyway so this file never disagrees with the trainer about a trained constant.
os.environ.setdefault("POLICY_LOGIT_SCALE", "2.5")
os.environ.setdefault("VALUE_SCALE", "3.0")       # RL_VALUE_SCALE, critic bound

import torch
from cg.api import to_observation_class
from ptcg_rl.encoding import layout as C
from ptcg_rl import model as M
from ptcg_rl import heuristics

torch.set_num_threads(1)          # the harness gives one core per agent

# ── deck: marnies_grimmsnarl_ex_main (source: deployment_decks_v88.json) ─────
# v88_league.py's LEARNER_SLUG. Verified byte-identical to v75's
# grimmsnarl_v1_grp 60 cards -- the v88 rename is a rename only, which is why
# build_pool_v87.py aborts unless the two resolve to the same list.
_GRIMMSNARL_DECK = [
    7, 7, 7, 7, 7, 7, 7, 7, 7, 7,
    104, 104,
    112, 112, 112, 112,
    646, 646, 646, 646,
    647, 647, 647,
    648, 648, 648,
    860, 860,
    1079, 1079, 1079,
    1080,
    1086, 1086, 1086, 1086,
    1097, 1097, 1097,
    1122,
    1137,
    1152, 1152, 1152, 1152,
    1182, 1182,
    1219, 1219, 1219, 1219,
    1227, 1227, 1227, 1227,
    1231,
    1259, 1259, 1259, 1259,
]
# V88_DECK_JSON lets a caller swap in the decklist a DIFFERENT BC model was
# actually trained to pilot (see deployment_decks_v88.json) -- running any
# archetype's model against a Grimmsnarl decklist it never saw in training
# would be meaningless, not a fair test of that checkpoint.
_deck_override = os.environ.get('V88_DECK_JSON')
MY_DECK = json.loads(_deck_override) if _deck_override else _GRIMMSNARL_DECK
assert len(MY_DECK) == 60
_DECK_COUNTER = collections.Counter(MY_DECK)      # DeckTracker wants a multiset

# ── layout, imported not copied ─────────────────────────────────────────────
decoder_size      = C.NEW_DECODER_SIZE            # 75659
enumerate_actions = C.enumerate_actions
card_table        = C.card_table

# The layout must be the one this checkpoint was trained under. Asserted rather
# than trusted: every one of these is silent when wrong.
assert C.LAYOUT_ID == "v88", f"layout {C.LAYOUT_ID}, expected v88"
assert C.num_words_encoder == 25 and C.encoder_size == 27000
# FIX 3. Assert on CONTENT, not just presence. `_EFF is not None and V86_EFF`
# was measured to pass with effective_damage.json REMOVED: eff_damage.py starts
# TABLE/FORMULAS/GENERAL/ABILITY as empty dicts and its loaders swallow a missing
# file, so the module imports fine, V86_EFF stays True, and every P_EFF_* /
# TGT_* / P_IN_ABL_* row silently goes quiet -- a different feature space than
# the checkpoint was trained on, with nothing raised. Verified by hiding each
# file in turn: effective_damage / eff_formulas / ability_damage ALL degraded
# silently; only the two semantics JSONs failed loudly on their own.
# Counts are the ones this bundle actually ships; the bars are deliberately far
# below them so a legitimately updated table does not trip the guard.
assert C._EFF is not None and C.V86_EFF, (
    "effective_damage.json did not load -- the attack/target damage blocks would "
    "silently go quiet, which is a different feature space than training")
assert len(C._EFF.TABLE) > 5000, (
    f"effective_damage.json loaded {len(C._EFF.TABLE)} keys (bundle ships 13136). "
    f"An empty/short table means P_EFF_*/TGT_* go quiet -- refusing to play a "
    f"feature space the checkpoint was not trained on")
assert len(C._EFF.FORMULAS) > 0 and len(C._EFF.GENERAL) > 0, (
    f"eff_formulas.json did not load (FORMULAS={len(C._EFF.FORMULAS)}, "
    f"GENERAL={len(C._EFF.GENERAL)}) -- context-exact damage silently falls back "
    f"to the flat table floor")
assert len(C._EFF.ABILITY) > 0, (
    f"ability_damage.json did not load (ABILITY={len(C._EFF.ABILITY)}) -- the "
    f"v88 inbound-ability channels (P_IN_ABL_DMG/KO, TGT_IN_ABL_KO) go quiet")
assert len(C.card_table) > 1000 and len(C._ATTACK_FEATS) > 500, (
    f"semantics tables look short: card_table={len(C.card_table)}, "
    f"_ATTACK_FEATS={len(C._ATTACK_FEATS)}")
assert not C.V86_LA_ATTACK, (
    "V86_LA_ATTACK is ON; it was OFF for this checkpoint's extraction and play. "
    "Half-on is worse than off")


def _sv(sv):
    """bc_common's SparseVector accumulates into python lists; torch.tensor on a
    list is markedly slower than on a numpy array. Same freeze the trainer's
    enc_input/dec_input apply, and purely a speed change -- the values are
    identical either way."""
    import numpy as np
    if not getattr(sv, "_frozen", False):
        sv.index  = np.asarray(sv.index,  dtype=np.int32)
        sv.value  = np.asarray(sv.value,  dtype=np.float32)
        sv.offset = np.asarray(sv.offset, dtype=np.int32)
        sv._frozen = True
    return sv


# ── load weights ────────────────────────────────────────────────────────────
_device = torch.device("cpu")
_model = M.CrossplayModel(decoder_size).to(_device)
_weights = os.environ.get('PTCG_WEIGHTS') or os.environ.get('V88_CKPT_PATH') or 'grimmsnarl_v88.pth'
_sd = torch.load(_weights, map_location=_device)

# Refuse a foreign checkpoint loudly. load_state_dict(strict=True) already
# catches missing/unexpected keys; this adds the shape check so the error names
# the offending tensor and its width instead of dumping 71 keys.
_own = _model.state_dict()
for _k, _v in _sd.items():
    if _k in _own and _own[_k].shape != _v.shape:
        raise RuntimeError(
            f"{_k}: checkpoint {tuple(_v.shape)} vs model {tuple(_own[_k].shape)} "
            f"-- grimmsnarl_v88.pth is not a v88 CrossplayModel, refusing to load")
_model.load_state_dict(_sd)
_model.eval()
print(f"[agent] v88 argmax | decoder_size={decoder_size} | {_weights}", flush=True)

# Per-seat cross-turn state, exactly as the trainer holds it. BOTH must live for
# a whole game and BOTH are per-SEAT, never shared:
#   TurnMemory  -- the v85 per-entity history word
#   DeckTracker -- the v81 deck token (depletion + deduced prizes)
# Keyed by yourIndex to mirror the trainer's {0: ..., 1: ...} shape. This agent
# only ever sees its OWN decision points, which is the same thing the trainer's
# per-seat trackers see: it calls observe() for the ACTING seat only, so a
# seat's tracker never observes during the other side's turn either.
_TR  = {0: C.TurnMemory(),  1: C.TurnMemory()}
_DTR = {0: C.DeckTracker(), 1: C.DeckTracker()}

# ── heuristics seam ─────────────────────────────────────────────────────────
# The rules need four v88 helpers plus the decklist. bc_common_v88 is IMPORTED
# here rather than exec'd into this module's globals (the v85 lineage did the
# latter), so unlike the v85 bundle the names are reachable and are handed over
# explicitly instead of via globals(). PILOT_DECK is the rules' name for the
# 60-card list; this deck is MY_DECK and is byte-identical to v75's
# grimmsnarl_v1_grp, so the card ids the rules key on are unchanged.
heuristics.bind({'get_card': C.get_card, 'card_table': C.card_table,
                 'attack_table': C.attack_table,
                 'enumerate_actions': C.enumerate_actions,
                 'PILOT_DECK': MY_DECK,
                 # The encoder's own "which of my cards are visible" accounting.
                 # Handed over so Probe._split_unknown determinizes from the
                 # SAME set the deck token does, instead of a second, thinner
                 # copy that silently disagreed on 13.9% of decisions.
                 'seen_elsewhere': C._seen_elsewhere})
# Same finite sentinel the decoder uses for padding: masking to -1e9 rather than
# dropping entries keeps argmax total and keeps the score tensor aligned with
# group_actions. A rule that somehow masked everything still returns a legal
# move, and apply() discards such a rule anyway.
MASK_FILL = -1e9


def _reset_game_state():
    """Fresh trackers per game. The deduced prize multiset belongs to ONE game
    and must never survive into the next -- carrying it over would feed the deck
    token a confidently wrong prize deduction from the previous game's shuffle.
    Called on the deck request, which is the one signal that marks a game start.
    Harmless if the harness also gives each game its own process."""
    for _d in (0, 1):
        _TR[_d]  = C.TurnMemory()
        _DTR[_d] = C.DeckTracker()


# ── agent (MUST be the last def in this file) ───────────────────────────────
def agent(obs_dict):
    # First call of a game: the engine asks for the deck, not for a move.
    if obs_dict.get("select") is None:
        _reset_game_state()
        return MY_DECK

    obs = to_observation_class(obs_dict)
    cur = obs.current.yourIndex

    # observe() BEFORE encoding -- the tracker's turn-boundary bookkeeping has to
    # see this observation to answer "what happened since my last decision".
    _TR[cur].observe(obs)
    hist = _TR[cur].features(obs, card_table)
    deck_state = _DTR[cur].features(obs, _DECK_COUNTER)

    actions = enumerate_actions(obs)
    if not actions:
        return []                       # nothing legal; argmax of empty would raise

    sv_enc = _sv(C.get_encoder_input(obs, MY_DECK, hist=hist, deck_state=deck_state))
    sv_dec, group_actions = C.get_decoder_input_new(obs, actions, MY_DECK)
    sv_dec = _sv(sv_dec)
    if not group_actions:
        return []

    with torch.inference_mode():
        # No pad_mask: this is a single sample, so nothing is padded. Matches
        # the trainer's own policy_scores(), which also omits it at play time.
        _value, policy = _model(
            torch.tensor(sv_enc.index,  dtype=torch.int32,   device=_device),
            torch.tensor(sv_enc.value,  dtype=torch.float32, device=_device),
            torch.tensor(sv_enc.offset, dtype=torch.int32,   device=_device),
            torch.tensor(sv_dec.index,  dtype=torch.int32,   device=_device),
            torch.tensor(sv_dec.value,  dtype=torch.float32, device=_device),
            torch.tensor(sv_dec.offset, dtype=torch.int32,   device=_device),
        )
        # Hard mask applied to the logits, between the forward pass and the
        # argmax -- the same seam the v85 heuristics bundle uses. With every
        # rule disabled this is an exact no-op.
        scores = policy[0][:len(group_actions)]
        # dtr threaded through so Probe._split_unknown (win_now's forward
        # search) can use DeckTracker's real deduced deck/prize split instead
        # of a random guess whenever one is already known this game -- see
        # the v85 heuristics.py's own apply()/DeckTracker-exact wiring.
        keep = heuristics.apply(obs, group_actions, scores, dtr=_DTR[cur])
        if not all(keep):
            scores = scores.masked_fill(
                torch.tensor([not k for k in keep], dtype=torch.bool,
                             device=_device), MASK_FILL)
        best = int(torch.argmax(scores))

    selected = group_actions[best][0]
    # record_action AFTER choosing: which attack was used and which card was
    # played are facts no later observation diff can recover. Guarded so one
    # malformed option index costs a history slot, not the game -- the trainer
    # guards this same call the same way.
    if selected:
        try:
            _TR[cur].record_action(obs, selected, C._ATTACK_FEATS)
        except Exception:
            pass
    return selected
