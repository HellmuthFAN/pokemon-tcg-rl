"""
PTCG AI Battle -- v88 submission, marnies_grimmsnarl_ex_main deck, K-world PIMC MCTS.

ARCHITECTURE re-grafted from the v88 asset generation: verbatim lines 1730-4734
of league_v88_handover_grimmsnarl.zip's test_grimmsnarl_v85_league_seed.py
(LAYOUT_ID='v88'), so it cannot drift from what grimmsnarl.pth (a rename of that
same zip's bc_models_v88_final/marnies_grimmsnarl_ex_main.pth -- the native BC
pilot, the same kind of checkpoint the v88 argmax submissions use) was trained
against. marnies_grimmsnarl_ex_main resolves to the SAME 60 cards as v85's
grimmsnarl_v1_grp (confirmed by direct card-ID comparison, not assumed) -- the
learner rename documented in that zip's own README is a rename only.

MCTS LOGIC is UNCHANGED from the shipped v85 build
(submission_grimmsnarl_v85_mcts.zip's main.py, itself grafted from the tuned
v81 build) -- not one line of search/heuristic/budget code was touched. It
grafts cleanly onto v88 with ZERO further mechanical adaptation because v88's
core already exposes the identical API surface v85->v88 needed for the argmax
submissions built earlier: get_decoder_input_new, get_encoder_input(...,
deck_state=), enumerate_actions, card_table, attack_table, TurnMemory,
DeckTracker, CrossplayModel, NEW_DECODER_SIZE, get_card, RL_VALUE_SCALE. The
four v81->v85 mechanical adaptations documented in the MCTS section's own
header comment (get_decoder_input rename, deck_state addition, VALUE_SCALE
rename, _seen_elsewhere/deck_remaining renaming) are already how v85 works, and
v88 did not change any of those names again.

THREE v88-SPECIFIC FIXES carried over from this project's v88 argmax
submissions (dippy.pth, lucy.pth), none of which existed in the v85 core and so
are new here relative to the shipped v85 MCTS build -- found by static
free-variable analysis of the extracted core, not by a game that happened to
reach them:
  * search_begin/search_step/search_end must be imported from cg.api before the
    verbatim exec (V86_LOOKAHEAD defaults on inside the core).
  * _TRUNC (a diagnostic Counter) must be pre-defined -- the source file
    defines it far below this extraction's line range but the extraction
    itself increments it starting well within its own range.
  * HIST_MASK / BC_DROPOUT / V89 must all stay unset (asserted, not just left
    alone, so a stray env var from the calling shell can't silently degrade
    inference).
None of the above touches the MCTS module (CardType, search_release,
search_begin, search_step, search_end at line ~167 below) -- that import is
untouched from the shipped file; the pre-import above is additional insurance
for the ARCHITECTURE section's own internal use of the same names before that
line runs.

Bundle in the archive root: main.py, _v88_core.py, grimmsnarl.pth,
card_semantics_v3.json, attack_semantics_v3.json, ability_damage.json,
eff_formulas.json, effective_damage.json, eff_damage.py, cg/
"""

# -*- coding: utf-8 -*-
# ==========================================================================
# Kaggle submission -- v88 marnies_grimmsnarl_ex_main, K-world PIMC MCTS.
#
# GENERATED for a single Kaggle checkpoint (marnies_grimmsnarl_ex_main.pth,
# bundled here as grimmsnarl.pth -- the native v88 BC pilot for this deck, the
# same checkpoint kind used by this project's v88 argmax submissions). The
# encoder/decoder/model block below (marked BEGIN/END) is a VERBATIM copy of
# lines 1730-4734 of league_v88_handover_grimmsnarl.zip's
# "test_grimmsnarl_v85_league_seed.py" (LAYOUT_ID='v88') -- extracted by line
# range, not retyped, specifically so 3000+ lines of sparse-index arithmetic
# cannot pick up a transcription bug. Only the imports above it and the
# inference driver below it (the MCTS section, agent(), checkpoint loading)
# are new relative to that source file.
# ==========================================================================
import os, sys, json, itertools, collections

# Kaggle does NOT `import` this file -- kaggle_environments/agent.py's
# get_last_callable() reads the source and does exec(code_object, env) into a
# FRESH namespace that never gets `__file__` populated. Measured on the real
# platform: NameError: name '__file__' is not defined, at line "AGENT_DIR =
# os.path.dirname(os.path.abspath(__file__))" -- before a single line of game
# logic ever runs. Fall back to Kaggle's own known extraction path, and set
# `__file__` as a global explicitly: the BEGIN VERBATIM block below is loaded
# via a bare exec() (no separate globals dict), so it runs in THIS SAME
# namespace, and _v88_core.py's _load_semantics()/_load_attack_semantics()
# each read __file__ directly too -- without this, they raise the identical
# NameError one line later, just with a longer traceback.
try:
    __file__ = os.path.abspath(__file__)
except NameError:
    __file__ = "/kaggle_simulations/agent/main.py"
AGENT_DIR = os.path.dirname(__file__)
sys.path.insert(0, AGENT_DIR)

import torch
# search_begin/search_step/search_end: the LOOKAHEAD determinized-search calls
# inside the verbatim block below (V86_LOOKAHEAD defaults on) -- distinct from
# the MCTS module's OWN use of search_begin/step/end for the PIMC tree search
# (re-imported, harmless, at its own header below). Both need these names; the
# core's internal use needs them bound before ANY real decision is played, not
# necessarily before the exec itself, but importing here keeps the ordering
# obviously correct rather than relying on it.
from cg.api import (AreaType, OptionType, SelectContext, all_attack, all_card_data,
                    to_observation_class, search_begin, search_step, search_end)
from cg.game import battle_start, battle_select, battle_finish

# _TRUNC: a diagnostic truncation-event Counter the source file defines at
# module scope far below the verbatim slice, but the slice itself increments
# starting well within its own range -- legal in the source file because
# Python resolves a global name at CALL time, not at def time, so by the time
# those functions actually run the whole module has finished executing top to
# bottom. This extraction only carries lines 1730-4734, so without this line
# the same call raises NameError the first time an attack option is scored,
# reachable on turn 1 of any real game -- not a rare path. Purely a counter;
# nothing reads it back for a policy decision.
_TRUNC = collections.Counter()

# Read BEFORE the inlined block below: POLICY_LOGIT_SCALE is captured into a
# module-level float there (`float(os.environ.get('POLICY_LOGIT_SCALE', 5.0))`)
# the moment that line executes, so setting it after has no effect. 2.5 is the
# v88 default -- every v88 BC and the league itself run at 2.5.
os.environ.setdefault('POLICY_LOGIT_SCALE', '2.5')

# HIST_MASK is deliberately left UNSET (defaults to '1' inside the verbatim
# block). The '0' branch references HISTORY_W, a name that block never defines
# on its own -- it only exists via an inlined module this extraction does not
# carry.
assert os.environ.get('HIST_MASK') is None, \
    'HIST_MASK must stay unset -- the "0" branch is a NameError trap, see above'

# BC_DROPOUT must NOT be set. The v88 BCs were trained with BC_DROPOUT=0.1,
# safe during training because that loop calls model.train(); this script
# calls model.eval() below regardless, but the env var is left unset so
# nothing depends on that ordering.
assert os.environ.get('BC_DROPOUT') is None, 'BC_DROPOUT must stay unset for play'

# V89 must NOT be set. The standalone grimmsnarl_v86x_crossplay.py this
# extraction's league file is kept in sync with supports V89=1, switching
# LAYOUT_ID to 'v89' with a 75,832-wide decoder -- this checkpoint is
# v88-shaped (75,659) and would be refused. The league file this core was
# extracted from hardcodes LAYOUT_ID='v88' with no V89 branch of its own, so
# this has no effect on the verbatim block below either way; asserted purely
# so a stray env var can't cause a confusing mismatch.
assert os.environ.get('V89') != '1', 'V89 must stay unset -- this checkpoint is v88-shaped'

# ==========================================================================
# BEGIN VERBATIM -- league_v88_handover_grimmsnarl/test_grimmsnarl_v85_league_seed.py
# lines 1730-4734 (CT/AT/card tables, encoder, TurnMemory, DeckTracker,
# decoder, DecoderLayer, MyModel, LAYOUT_ID='v88', CrossplayModel -- do not
# hand-edit, re-extract instead)
# ==========================================================================
exec(compile(open(os.path.join(AGENT_DIR, '_v88_core.py'), encoding='utf-8').read(),
             os.path.join(AGENT_DIR, '_v88_core.py'), 'exec'))
# ==========================================================================
# END VERBATIM
# ==========================================================================


# v88's own prelude (grafted verbatim above) only imports os, sys, json,
# itertools, collections, torch -- the MCTS tail below needs three more
# stdlib modules v81's PRELUDE had (time.time() for the search budget,
# math.exp/sqrt/log for the UCB/softmax, random.shuffle/sample for PIMC world
# building) that v88's argmax-only prelude never needed. UNCHANGED from the
# shipped v85 MCTS build.
import math, random, time

# RL critic's tanh bound; distinct from MyModel's own dead VALUE_SCALE=6.0
# BC-critic constant inside _v88_core.py -- see that file's own comment on why
# two names exist. Read at module scope inside CrossplayModel.forward, so this
# must be set before any real forward call -- harmless here since forward only
# ever runs after this line. UNCHANGED from the shipped v85 MCTS build.
RL_VALUE_SCALE = float(os.environ.get('VALUE_SCALE', 3.0))

# ============================================================================
# deck + checkpoint
# ============================================================================
# marnies_grimmsnarl_ex_main -- deployment_decks_v88.json, engine-verified 60
# cards. Confirmed (by direct card-ID multiset comparison, not assumed) to be
# the SAME 60 cards as v85's grimmsnarl_v1_grp, just listed in a different
# order in the v88 deployment file.
MY_DECK = [7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 112, 112, 112, 112, 646, 646, 646, 646,
           1086, 1086, 1086, 1086, 1152, 1152, 1152, 1152, 1219, 1219, 1219, 1219,
           1227, 1227, 1227, 1227, 1259, 1259, 1259, 1259, 647, 647, 647, 648,
           648, 648, 1079, 1079, 1079, 1097, 1097, 1097, 104, 104, 860, 860,
           1182, 1182, 1080, 1122, 1137, 1231]
assert len(MY_DECK) == 60
_BUILT = collections.Counter(MY_DECK)

_dev = torch.device("cpu")
try:
    if torch.cuda.is_available():
        _t = torch.zeros(1, device="cuda") + 1; del _t
        _dev = torch.device("cuda")
except Exception:
    pass

model = CrossplayModel(NEW_DECODER_SIZE).to(_dev)
_sd = torch.load(os.path.join(AGENT_DIR, "grimmsnarl.pth"), map_location=_dev)
model.load_state_dict(_sd)
model.eval()
print("[agent] v88 | decoder=%d | logit_scale=%.1f | value_scale=%.1f | dev=%s"
      % (NEW_DECODER_SIZE, POLICY_LOGIT_SCALE, RL_VALUE_SCALE, _dev), flush=True)


def _fwd(enc, dec):
    return model(
        torch.tensor(enc.index, dtype=torch.int32, device=_dev),
        torch.tensor(enc.value, dtype=torch.float32, device=_dev),
        torch.tensor(enc.offset, dtype=torch.int32, device=_dev),
        torch.tensor(dec.index, dtype=torch.int32, device=_dev),
        torch.tensor(dec.value, dtype=torch.float32, device=_dev),
        torch.tensor(dec.offset, dtype=torch.int32, device=_dev))



# ============================================================================
# K-world PIMC MCTS -- UNCHANGED from submission_grimmsnarl_v85_mcts.zip's
# main.py (itself grafted VERBATIM from submission_grimmsnarl_v75_mcts_crossplay.zip,
# the shipped, tuned build: POLICY_TEMP=5.0, BLOWOUT_V=0.30, STOP_MIN_FRAC=0.5,
# SPIN_BREAK off). NOT ONE LINE OF SEARCH/HEURISTIC/BUDGET LOGIC WAS TOUCHED for
# this v88 port -- only the architecture above it and the deck/checkpoint changed.
#
# Four mechanical adaptations to the v81 body, no logic changes (already true
# of the v85 build this is copied from, restated here since it explains why
# this section needed zero further changes for v88):
#   * get_decoder_input -> get_decoder_input_new (renamed upstream)
#   * get_encoder_input gained deck_state=. `hist` was already threaded through
#     every engine function by the shipped code; deck_state joins it as a
#     module global frozen once per REAL decision. MCTS explores hypothetical
#     lines, so a stateful tracker must never be advanced inside the tree.
#   * VALUE_SCALE -> RL_VALUE_SCALE (the crossplay body's name for the critic
#     bound; bc_common's own VALUE_SCALE=6.0 belongs to the unused MyModel head)
#   * the MCTS copies of _seen_elsewhere/deck_remaining are RENAMED, not
#     dropped: v81 already defines _seen_elsewhere and its DECK TOKEN depends
#     on it, so letting the search's copy win would silently repoint the token
#     at a different reconstruction.
# ============================================================================
# Per-move budget DOUBLED from the v75 defaults (2.5/5.0 -> 5.0/10.0).
# Set as env defaults because the grafted config block reads them via
# os.environ.get at module scope; assigning the constants afterwards would be
# overwritten by the graft.
os.environ.setdefault("ACT_TIMEOUT", "5.0")
os.environ.setdefault("CRITICAL_CAP", "10.0")

from cg.api import CardType, search_release, search_begin, search_step, search_end
import collections as _collections

_DSTATE = None      # deck-token state, frozen per real decision


@torch.no_grad()
def eval_nn(sv_enc, sv_dec, _model):
    value, policy = _fwd(sv_enc, sv_dec)
    return value.tolist()[0][0], policy.tolist()[0]

# ── MCTS / time config ─────────────────────────────────────────────────────────
K_WORLDS        = 1          # see _grim_work/main.py's header for the full rationale
WORLD_TIME_FLOOR = 0.02
POLICY_TEMP     = 5.0        # prior sharpening exp(policy*T) -- see this file's header
                             # re: v75's narrower raw logit range vs v10
ACT_TIMEOUT     = float(os.environ.get("ACT_TIMEOUT", 2.5))
CRITICAL_CAP    = float(os.environ.get("CRITICAL_CAP", 5.0))
SAFETY          = 0.15
NORMAL_BUDGET   = ACT_TIMEOUT - SAFETY
CRITICAL_BUDGET = CRITICAL_CAP - SAFETY

# ── FIX 3: budget off the REAL bank, not a fictional per-move allowance ───────
# Kaggle's actTimeout is 0 -- confirmed from a real episode, where startup
# alone burned 9.1s straight off the 600s remainingOverageTime bank with
# nothing "free". The old scheme assumed ACT_TIMEOUT seconds replenished the
# bank every move (_time_bank += ACT_TIMEOUT - used); at the doubled 5.0/10.0
# budgets that fiction is the binding constraint on a long game with several
# critical moves, and can genuinely exceed the bank -> TIMEOUT disqualify.
# Read the actual remaining balance each move and clamp to it instead.
OVERAGE_RESERVE = 1.0   # never plan to spend the last second of the bank --
                         # absorbs per-move overhead beyond the search deadline
                         # (python/loop teardown, the eventual network hop)
MIN_MOVE_BUDGET = 0.05  # floor so a near-empty bank still returns a move
                         # fast rather than the deadline going negative
ENDGAME_PRIZES  = 2
DECKOUT_CARDS   = 3

ENTROPY_HI      = 0.80
PRIOR_GAP_LO    = 0.15
# 0.85 -> 0.30, set from the measured |value| distribution on THIS checkpoint
# rather than inherited from the v10 lineage. `high_stakes = abs(val) <= BLOWOUT_V`
# is meant to mean "this game is still live, extra thinking could matter".
# MEASURED over 6013 real decisions: |value| p50 0.53, p75 0.97, p90 1.26. At
# 0.85 the test passed on 69.2% of decisions -- nearly always true, so it gated
# almost nothing. At 0.30 it passes on 31.8%, which is an actual filter.
# (0.30 is also what the v10 tuning meant in win-units: its 0.85 was set when
# WIN_REWARD was 3.0, i.e. 0.28 of a win. WIN_REWARD is 1.0 here.)
BLOWOUT_V       = 0.30
MIN_UNCERT_CAND = 3

CHANCE_SAMPLING = os.environ.get("CHANCE_SAMPLING", "1") == "1"
M_MAX = int(os.environ.get("M_MAX", 16))
SAMPLE_RESERVE = 0.02

MIN_SIMS_STOP    = 32
STABLE_CHECKS    = 3
STOP_CHECK_EVERY = 16

# ── FIX 1: the early stop could never fire on a NORMAL move ───────────────────
# The gate used to read `(now - t_start) >= NORMAL_BUDGET`. But the loop itself
# already ends at `now >= deadline`, and for a normal move deadline - t_start IS
# NORMAL_BUDGET, so the two coincide and _root_decided was unreachable.
# MEASURED: 0 early stops in 45 searches, at every budget tested.
# The original intent was "a CRITICAL move must still spend at least a normal
# move's worth of thinking before it may quit" -- 2.35 of 4.85 is 48% of the
# budget. Expressing it as a FRACTION of the actual budget keeps that behaviour
# for critical moves (0.5 x 4.85 = 2.42s, vs 2.35s before) and makes it live for
# normal moves (0.5 x 2.35 = 1.18s).
STOP_MIN_FRAC = float(os.environ.get("STOP_MIN_FRAC", 0.5))

# ── FIX 2: stop spinning once the tree is saturated ───────────────────────────
# MEASURED: a node expansion costs 3.45ms (~290/sec possible), yet a 2.35s
# search expands only ~94 nodes and logs ~239k root visits. ~86% of the budget
# goes into descents that reach a childless leaf (turn-boundary cutoff or
# terminal), re-backpropagate its CACHED value, and expand nothing.
#
# DEFAULT OFF -- MEASURED HARMFUL, kept only as an experiment hook.
#
# The mechanism works, but the premise was wrong. "N consecutive descents that
# expanded nothing" does NOT mean the tree is saturated: with ~78 expansions
# spread over 2.35s there are already ~6600 dead descents BETWEEN ordinary
# expansions, so any threshold near that trips inside a still-growing tree.
# Measured at SPIN_BREAK=20000, paired against the unfixed search over 40 real
# decisions:
#     early stop only          evals 78 -> 72   1.209s   95.0% same move
#     early stop + spin break  evals 78 -> 62   0.811s   92.5% same move
# The extra 15% of time came out of REAL search, not waste -- the opposite of
# the intent. FIX 1 already reclaims 49% of the budget without that cost.
#
# The deeper reason there is less waste here than the raw visit count suggests:
# re-backpropagating a cached leaf value still drags ancestor Q-averages toward
# it, which is a soft minimax backup. Those descents are cheap, not useless.
# A correct version would have to detect saturation adaptively (no expansion for
# K x the running mean gap between expansions), not with a fixed count.
SPIN_BREAK = int(os.environ.get("SPIN_BREAK", 10**9))
DOMINANCE_SHARE  = 0.85
DOMINANCE_RATIO  = 4.0
MIN_WORLDS_STOP  = 2

# ── OUR hidden-card reconstruction (mcts_tuning_and_build_worlds.md SS2.4a) ──────
_prize_cache = {}


def _mcts_seen_elsewhere(obs, yi):
    """Multiset of OUR card ids visible ANYWHERE other than the deck."""
    ps, out = obs.current.players[yi], {}

    def take(c, check=True):
        if c is None:
            return
        if check and getattr(c, "playerIndex", None) != yi:
            return
        out[c.serial] = c.id

    for c in (ps.hand or []):    take(c, False)
    for c in (ps.discard or []): take(c, False)
    for pk in list(ps.active or []) + list(ps.bench or []):
        if pk is None:
            continue
        take(pk, False)
        for c in (getattr(pk, "preEvolution", None) or []): take(c, False)
        for c in (getattr(pk, "energyCards",  None) or []): take(c, False)
        for c in (getattr(pk, "tools",        None) or []): take(c, False)
    for c in (obs.current.stadium or []): take(c)
    for c in (obs.current.looking or []): take(c)
    for c in (ps.prize or []):
        if c is not None: take(c, False)
    if obs.select is not None:
        take(getattr(obs.select, "effect", None))
        take(getattr(obs.select, "contextCard", None))
    return _collections.Counter(out.values())


def deck_remaining(obs, your_deck, yi, cache):
    """(remaining_deck, facedown_prizes, is_exact) for OUR side. See
    _grim_work/main.py's deck_remaining docstring for the full A/B/C case
    writeup; unchanged here."""
    ps = obs.current.players[yi]
    built = _collections.Counter(your_deck)
    sel = obs.select

    sdeck = getattr(sel, "deck", None) if sel is not None else None
    if sdeck:
        remaining = _collections.Counter(c.id for c in sdeck)
        seen = _mcts_seen_elsewhere(obs, yi)
        prizes, neg = _collections.Counter(), False
        for cid in built:
            v = built[cid] - seen[cid] - remaining[cid]
            if v < 0:   neg = True
            elif v:     prizes[cid] = v
        facedown = sum(1 for c in (ps.prize or []) if c is None)
        if not neg and sum(prizes.values()) == facedown:
            cache[yi] = (len(ps.prize or []), prizes)
            return remaining, prizes, True

    seen = _mcts_seen_elsewhere(obs, yi)
    entry = cache.get(yi)

    if entry is not None and entry[0] == len(ps.prize or []):
        prizes = entry[1]
        rem, neg = _collections.Counter(), False
        for cid in built:
            v = built[cid] - seen[cid] - prizes[cid]
            if v < 0:   neg = True
            elif v:     rem[cid] = v
        if not neg and sum(rem.values()) == ps.deckCount:
            return rem, prizes, True
        cache.pop(yi, None)

    upper = _collections.Counter()
    for cid in built:
        v = built[cid] - seen[cid]
        if v > 0:
            upper[cid] = v
    return upper, None, False


def _build_worlds(obs, your_index, K):
    """K PIMC determinizations of OUR hidden cards. See _grim_work/main.py's
    _build_worlds docstring; unchanged here except MY_DECK is this deck."""
    state = obs.current
    yps = state.players[your_index]
    active = state.players[1 - your_index].active
    opp_active = [1072] if (len(active) > 0 and active[0] is None) else []
    opp = state.players[1 - your_index]
    dC, hC, pC = opp.deckCount, opp.handCount, len(opp.prize)
    yd_n, yp_n = yps.deckCount, len(yps.prize)

    revealed = [c.id for c in (yps.prize or []) if c is not None]
    n_facedown = yp_n - len(revealed)

    try:
        remaining, prizes, exact = deck_remaining(obs, MY_DECK, your_index, _prize_cache)
    except Exception:
        remaining, prizes, exact = None, None, False

    worlds = []
    for k in range(K):
        yd = yp = None
        try:
            if exact and prizes is not None:
                yd = list(remaining.elements())
                fd = list(prizes.elements())
                if len(yd) >= yd_n and len(fd) >= n_facedown:
                    yp = fd[:n_facedown] + revealed
                else:
                    yd = None
            if yd is None and remaining is not None:
                pool = list(remaining.elements())
                if len(pool) >= yd_n + n_facedown:
                    random.shuffle(pool)
                    yd = pool[:yd_n]
                    yp = pool[yd_n:yd_n + n_facedown] + revealed
                else:
                    yd = None
        except Exception:
            yd = None
        if yd is None or yp is None:
            yd = random.sample(MY_DECK, yd_n)
            yp = random.sample(MY_DECK, yp_n)
        worlds.append(dict(
            your_deck=yd, your_prize=yp,
            opp_deck=[1072] * dC, opp_hand=[1] * hC, opp_prize=[1] * pC, opp_active=opp_active))
    return worlds


class Child:
    __slots__ = ("node", "select", "prob")
    def __init__(self, select, prob): self.node = None; self.select = select; self.prob = prob


class Node:
    __slots__ = ("value", "total", "visit", "parent", "children", "state",
                 "is_chance", "samples", "action", "resample_ok",
                 "chance_card", "synth")
    def __init__(self, parent, state):
        self.value = -2.0; self.total = 0.0; self.visit = 0
        self.parent = parent; self.children = []; self.state = state
        self.is_chance = False; self.samples = 0; self.action = None
        self.resample_ok = True
        self.chance_card = None
        self.synth = None
    def backprop(self, value):
        self.total += value; self.visit += 1
        if self.parent is not None: self.parent.backprop(value)


class _SynthCard:
    """Minimal stand-in for a Card in a synthesized hand -- get_encoder_input
    only ever reads `.id` off hand entries."""
    __slots__ = ("id",)
    def __init__(self, cid):
        self.id = cid


_RESAMPLE_MODE = {}


def _visible_ids(obs, yi):
    """Multiset of our card ids visible anywhere OTHER than the deck."""
    ps = obs.current.players[yi]
    seen = {}
    def take(c):
        if c is None:
            return
        cid = getattr(c, "id", None)
        if cid is not None:
            seen[cid] = seen.get(cid, 0) + 1
    for c in (ps.hand or []):    take(c)
    for c in (ps.discard or []): take(c)
    for pk in list(ps.active or []) + list(ps.bench or []):
        if pk is None:
            continue
        take(pk)
        for c in (getattr(pk, "preEvolution", None) or []): take(c)
        for c in (getattr(pk, "energyCards",  None) or []): take(c)
        for c in (getattr(pk, "tools",        None) or []): take(c)
    for c in (obs.current.stadium or []):
        if getattr(c, "playerIndex", yi) == yi: take(c)
    for c in (ps.prize or []):
        if c is not None: take(c)
    return seen


def _synth_context(node, your_deck):
    """Work out what to re-roll and what to re-roll it FROM, once per node."""
    post_obs = node.state.observation
    pre_obs = node.parent.state.observation
    yi = post_obs.current.yourIndex
    post_hand = list(post_obs.current.players[yi].hand or [])
    pre_hand = list(pre_obs.current.players[pre_obs.current.yourIndex].hand or [])

    pre_counts = {}
    for c in pre_hand:
        pre_counts[c.id] = pre_counts.get(c.id, 0) + 1
    drawn, kept = [], []
    for c in post_hand:
        if pre_counts.get(c.id, 0) > 0:
            pre_counts[c.id] -= 1
            kept.append(c)
        else:
            drawn.append(c)
    if not drawn:
        return None

    seen = _visible_ids(post_obs, yi)
    for c in drawn:
        seen[c.id] = seen.get(c.id, 0) - 1
    pool = []
    built = {}
    for cid in your_deck:
        built[cid] = built.get(cid, 0) + 1
    for cid, total in built.items():
        avail = total - max(0, seen.get(cid, 0))
        pool.extend([cid] * max(0, avail))
    if len(pool) < len(drawn):
        return None

    try:
        acts = enumerate_actions(post_obs)
        sv_dec, _ = get_decoder_input_new(post_obs, acts[:1] if acts else [[]])
    except Exception:
        return None
    return dict(kept=kept, n_draw=len(drawn), pool=pool, sv_dec=sv_dec, yi=yi)


def _synthetic_value(node, your_index, your_deck, model, hist):
    """One counterfactual draw: same board/deck/turn state, different cards in
    hand. Temporarily swaps the hand, encodes with the FROZEN hist snapshot,
    evaluates, and always restores."""
    ctx = node.synth
    if ctx is None:
        return None
    obs = node.state.observation
    st = obs.current
    ps = st.players[ctx["yi"]]
    orig_hand = ps.hand
    try:
        alt = random.sample(ctx["pool"], ctx["n_draw"])
        ps.hand = list(ctx["kept"]) + [_SynthCard(cid) for cid in alt]
        sv_enc = get_encoder_input(obs, your_deck, hist=hist, deck_state=_DSTATE)
        value, _ = eval_nn(sv_enc, ctx["sv_dec"], model)
        return value if st.yourIndex == your_index else -value
    except Exception:
        return None
    finally:
        ps.hand = orig_hand


def _leaf_value(search_state, your_index, your_deck, model, hist):
    """Value-only evaluation of a search state, normalized to your_index's
    frame. Terminal branch uses RL_VALUE_SCALE (was hardcoded +-1.0 in v10 --
    see this file's header)."""
    obs = search_state.observation
    st = obs.current
    if st.result >= 0:
        return 0.0 if st.result == 2 else (RL_VALUE_SCALE if st.result == your_index else -RL_VALUE_SCALE)
    acts = enumerate_actions(obs)
    sv_enc = get_encoder_input(obs, your_deck, hist=hist, deck_state=_DSTATE)
    sv_dec, _ = get_decoder_input_new(obs, acts[:1] if acts else [[]])
    value, _ = eval_nn(sv_enc, sv_dec, model)
    return value if st.yourIndex == your_index else -value


def create_node(parent, search_state, your_index, your_deck, model, root_turn, hist,
                is_chance=False):
    node = Node(parent, search_state)
    obs = search_state.observation; state = obs.current
    if state.result >= 0:
        node.value = 0 if state.result == 2 else (RL_VALUE_SCALE if state.result == your_index else -RL_VALUE_SCALE)
        node.backprop(node.value); return node
    # ── chance leaf (option B) ─────────────────────────────────────────────
    if is_chance and CHANCE_SAMPLING:
        v = _leaf_value(search_state, your_index, your_deck, model, hist)
        node.is_chance = True; node.samples = 1; node.value = v
        node.backprop(v)
        return node
    # ── turn-boundary cutoff ────────────────────────────────────────────────
    if root_turn is not None and state.turn != root_turn:
        sv_enc = get_encoder_input(obs, your_deck, hist=hist, deck_state=_DSTATE)
        acts = enumerate_actions(obs)
        sv_dec, _ = get_decoder_input_new(obs, acts[:1] if acts else [[]])
        value, _ = eval_nn(sv_enc, sv_dec, model)
        v = value if state.yourIndex == your_index else -value
        node.value = v; node.backprop(v)
        return node
    actions = enumerate_actions(obs)
    sv_enc = get_encoder_input(obs, your_deck, hist=hist, deck_state=_DSTATE)
    sv_dec, group_actions = get_decoder_input_new(obs, actions)
    value, policy = eval_nn(sv_enc, sv_dec, model)
    v = value if state.yourIndex == your_index else -value
    node.value = v; node.backprop(v)
    if state.yourIndex == your_index:
        keep = heuristic_keep(obs, group_actions, policy)
    else:
        keep = [True] * len(group_actions)
    s = 0.0
    for i in range(len(policy)):
        if i < len(keep) and not keep[i]:
            continue
        p = math.exp(policy[i] * POLICY_TEMP); node.children.append(Child(group_actions[i][0], p)); s += p
    for c in node.children: c.prob /= s
    return node


def _root_decided(root, t_start, deadline, stab, critical):
    counts = [(c.node.visit if c.node is not None else 0) for c in root.children]
    if len(counts) < 2:
        return True
    ordered = sorted(counts, reverse=True)
    v1, v2 = ordered[0], ordered[1]
    total = sum(counts) or 1
    top_i = max(range(len(counts)), key=lambda i: counts[i])
    now = time.time()
    tps = (now - t_start) / max(root.visit, 1)
    remaining_sims = (max(0.0, deadline - now) / tps) if tps > 0 else 0.0
    if (v1 - v2) > remaining_sims:
        return True
    if top_i == stab["top"]:
        stab["streak"] += 1
    else:
        stab["top"] = top_i; stab["streak"] = 1
    share_thr = 0.90 if critical else DOMINANCE_SHARE
    ratio_thr = 6.0 if critical else DOMINANCE_RATIO
    need_streak = STABLE_CHECKS + (2 if critical else 0)
    dominant = (v1 >= share_thr * total) or (v1 >= ratio_thr * max(v2, 1))
    return dominant and stab["streak"] >= need_streak


def _run_search(root, your_index, your_deck, model, deadline, root_turn, hist,
                t_start=None, critical=False):
    stab = {"top": -1, "streak": 0}
    dead = 0                      # consecutive descents that expanded nothing
    while time.time() < deadline:
        current = root
        while True:
            if not current.children:
                v = current.value
                progressed = False
                if current.is_chance and current.action is not None \
                        and current.parent is not None \
                        and current.samples < M_MAX \
                        and time.time() < deadline - SAMPLE_RESERVE:
                    try:
                        mode = _RESAMPLE_MODE.get(current.chance_card)
                        nv = None
                        if mode is None:
                            ss = search_step(current.parent.state.searchId, current.action)
                            same = (_hand_sig(ss.observation) ==
                                    _hand_sig(current.state.observation))
                            mode = "synthetic" if same else "engine"
                            _RESAMPLE_MODE[current.chance_card] = mode
                            if mode == "engine":
                                nv = _leaf_value(ss, your_index, your_deck, model, hist)
                        elif mode == "engine":
                            ss = search_step(current.parent.state.searchId, current.action)
                            nv = _leaf_value(ss, your_index, your_deck, model, hist)
                        if nv is None and mode == "synthetic":
                            if current.synth is None:
                                current.synth = _synth_context(current, your_deck)
                            nv = _synthetic_value(current, your_index, your_deck, model, hist)
                        if nv is not None:
                            v = nv
                            current.samples += 1
                            current.value += (v - current.value) / current.samples
                            progressed = True          # a real new sample: not a dead descent
                        else:
                            v = current.value
                    except Exception:
                        v = current.value
                current.backprop(v)
                dead = 0 if progressed else dead + 1
                break
            c = 0.4 * math.sqrt(current.visit)
            best = -1e9; nxt = current.children[0]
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
                is_ch = False
                if CHANCE_SAMPLING:
                    try:
                        is_ch = _chance_kind(current.state.observation, nxt.select) is not None
                    except Exception:
                        is_ch = False
                ss = search_step(current.state.searchId, nxt.select)
                # CONFIRM: only really a chance node if the step actually drew
                # cards (see _drawn_ids docstring / this file's header re: the
                # STOCH_ANY/confirm gap grim's v10 file was missing).
                if is_ch and not _drawn_ids(current.state.observation, ss.observation):
                    is_ch = False
                nxt.node = create_node(current, ss, your_index, your_deck, model, root_turn, hist,
                                       is_chance=is_ch)
                if is_ch:
                    nxt.node.action = nxt.select
                    nxt.node.chance_card = _chance_card_id(current.state.observation, nxt.select)
                    nxt.node.resample_ok = True
                dead = 0                               # the tree grew
                break
            current = nxt.node
        if dead >= SPIN_BREAK:                         # FIX 2: tree saturated
            break
        if t_start is not None and root.visit >= MIN_SIMS_STOP \
                and root.visit % STOP_CHECK_EVERY == 0 \
                and (time.time() - t_start) >= STOP_MIN_FRAC * max(deadline - t_start, 1e-9) \
                and _root_decided(root, t_start, deadline, stab, critical):
            break


# ── EVERY stochastic draw in the deck, derived from card text ────────────────────
# Ported from _gar_work/main.py's version, which is more complete than v10 grim's
# (adds the STOCH_ANY general fallback -- see this file's header).
_DRAW_TEXT = __import__("re").compile(r"draw|shuffle your hand", __import__("re").I)


def _build_stochastic_sets():
    play_ids, ability_ids, effect_ids = set(), set(), set()
    for cid in set(MY_DECK):
        cd = card_table.get(cid)
        if cd is None:
            continue
        skill_draw = any(_DRAW_TEXT.search(sk.text or "") for sk in (cd.skills or []))
        attack_draw = any(_DRAW_TEXT.search((attack_table[a].text or ""))
                          for a in (cd.attacks or []) if a in attack_table)
        if skill_draw:
            if cd.cardType == CardType.POKEMON:
                ability_ids.add(cid)
            else:
                play_ids.add(cid)
        if attack_draw:
            effect_ids.add(cid)
    return play_ids, ability_ids, effect_ids


STOCH_PLAY, STOCH_ABILITY, STOCH_EFFECT = _build_stochastic_sets()
STOCH_ANY = STOCH_PLAY | STOCH_ABILITY | STOCH_EFFECT
print("[agent] stochastic sources: PLAY=%s  ABILITY=%s  YES-effect=%s"
      % (sorted(STOCH_PLAY), sorted(STOCH_ABILITY), sorted(STOCH_EFFECT)), flush=True)


def _hand_sig(obs):
    try:
        st = obs.current
        return tuple(sorted(c.id for c in (st.players[st.yourIndex].hand or [])))
    except Exception:
        return None


def _drawn_ids(parent_obs, child_obs):
    """Card ids present in the CHILD hand that the PARENT hand cannot account
    for -- ground truth for "did a draw happen here"."""
    try:
        pst = parent_obs.current
        cst = child_obs.current
        phand = pst.players[pst.yourIndex].hand or []
        chand = cst.players[cst.yourIndex].hand or []
    except Exception:
        return []
    have = {}
    for c in phand:
        have[c.id] = have.get(c.id, 0) + 1
    drawn = []
    for c in chand:
        if have.get(c.id, 0) > 0:
            have[c.id] -= 1
        else:
            drawn.append(c.id)
    return drawn


def _chance_card_id(obs, action):
    """Which card id is responsible for this chance action."""
    try:
        st = obs.current
        ps = st.players[st.yourIndex]
        eff = getattr(getattr(obs.select, "effect", None), "id", None)
        for i in action:
            o = obs.select.option[i]
            if o.type == OptionType.PLAY:
                card = ps.hand[o.index] if o.index < len(ps.hand) else None
                cid = getattr(card, "id", None)
                if cid in STOCH_PLAY:
                    return cid
            elif o.type == OptionType.ABILITY:
                card = get_card(obs, o.area, o.index, st.yourIndex)
                cid = getattr(card, "id", None)
                if cid in STOCH_ABILITY:
                    return cid
            elif o.type == OptionType.YES and eff in STOCH_EFFECT:
                return eff
        if eff in STOCH_ANY:
            return eff
    except Exception:
        pass
    return None


def _chance_kind(obs, action):
    """Which delivery shape (if any) `action` resolves a random draw through:
    'play' / 'ability' / 'yes' / 'effect' (general fallback -- a follow-up node
    the type-based cases miss, e.g. Surfer's SWITCH) / None."""
    try:
        st = obs.current
        ps = st.players[st.yourIndex]
        sel = obs.select
        eff = getattr(getattr(sel, "effect", None), "id", None)
        for i in action:
            o = sel.option[i]
            if o.type == OptionType.PLAY:
                card = ps.hand[o.index] if o.index < len(ps.hand) else None
                if getattr(card, "id", None) in STOCH_PLAY:
                    return "play"
            elif o.type == OptionType.ABILITY:
                card = get_card(obs, o.area, o.index, st.yourIndex)
                if getattr(card, "id", None) in STOCH_ABILITY:
                    return "ability"
            elif o.type == OptionType.YES and eff in STOCH_EFFECT:
                return "yes"
        if eff in STOCH_ANY:
            return "effect"
    except Exception:
        pass
    return None


def _attack_before_end_mask(obs, group_actions, keep):
    """Deck-agnostic: if an ATTACK is available this decision, never END the
    turn without attacking."""
    n = len(group_actions)
    try:
        opts = obs.select.option
        has_attack = False
        end_groups = []
        for gi in range(n):
            if not (gi >= len(keep) or keep[gi]):
                continue
            for i in group_actions[gi][0]:
                t = opts[i].type
                if t == OptionType.ATTACK:
                    has_attack = True
                elif t == OptionType.END:
                    end_groups.append(gi)
        if not has_attack or not end_groups:
            return keep
        out = list(keep) + [True] * (n - len(keep))
        for gi in end_groups:
            out[gi] = False
        return out if any(out) else keep
    except Exception:
        return keep


def heuristic_keep(obs, group_actions, policy=None):
    """Deck-heuristic veto chain: attack-before-end only (deck-agnostic)."""
    return _attack_before_end_mask(obs, group_actions, [True] * len(group_actions))


def is_critical(obs):
    state = obs.current; yi = state.yourIndex
    if len(state.players[yi].prize) <= ENDGAME_PRIZES: return True
    if len(state.players[1 - yi].prize) <= ENDGAME_PRIZES: return True
    if getattr(state.players[yi], "deckCount", 99) <= DECKOUT_CARDS: return True
    for o in obs.select.option:
        if o.type == OptionType.ATTACK: return True
    return False


def _root_policy_signals(obs, model, hist):
    """One cheap value+policy eval on the REAL state, used only to SIZE the
    budget. Uses the same frozen `hist` as the search that would follow."""
    actions = enumerate_actions(obs)
    if not actions:
        return 0.0, 0.0, 1.0, 0
    sv_enc = get_encoder_input(obs, MY_DECK, hist=hist, deck_state=_DSTATE)
    sv_dec, groups = get_decoder_input_new(obs, actions)
    value, policy = eval_nn(sv_enc, sv_dec, model)
    keep = heuristic_keep(obs, groups, policy)
    ps = []
    for i in range(len(policy)):
        if i < len(keep) and not keep[i]:
            continue
        ps.append(math.exp(policy[i] * POLICY_TEMP))
    s = sum(ps)
    if s <= 0.0 or len(ps) == 0:
        return value, 0.0, 1.0, len(ps)
    ps = sorted((p / s for p in ps), reverse=True)
    n = len(ps)
    ent = -sum(p * math.log(p + 1e-12) for p in ps)
    ent_norm = ent / math.log(n) if n > 1 else 0.0
    gap = ps[0] - (ps[1] if n > 1 else 0.0)
    return value, ent_norm, gap, n


def policy_only_action(obs, model, hist):
    """No-search fallback: pure policy argmax on the REAL state, no search_begin
    at all."""
    actions = enumerate_actions(obs)
    if not actions:
        return []
    sv_enc = get_encoder_input(obs, MY_DECK, hist=hist, deck_state=_DSTATE)
    sv_dec, group_actions = get_decoder_input_new(obs, actions)
    _, policy = eval_nn(sv_enc, sv_dec, model)
    keep = heuristic_keep(obs, group_actions, policy)
    cand = [i for i in range(len(policy)) if i < len(keep) and keep[i]] or list(range(len(policy)))
    best = max(cand, key=lambda i: policy[i])
    return group_actions[best][0]


def _agg_decided(agg_visit, worlds_done, critical):
    if worlds_done < MIN_WORLDS_STOP:
        return False
    counts = agg_visit
    if len(counts) < 2:
        return True
    ordered = sorted(counts, reverse=True)
    v1, v2 = ordered[0], ordered[1]
    total = sum(counts) or 1
    share_thr = 0.92 if critical else DOMINANCE_SHARE
    ratio_thr = 6.0 if critical else DOMINANCE_RATIO
    return (v1 >= share_thr * total) or (v1 >= ratio_thr * max(v2, 1))


def mcts_agent(obs, your_index, model, move_deadline, hist, critical=False):
    """K-world PIMC, time-budgeted, forward search CAPPED at the end of our
    turn. See _grim_work/main.py's mcts_agent docstring for the full model;
    unchanged here except `hist` is threaded through every search call."""
    import numpy as np

    try:
        g_actions = enumerate_actions(obs)
        g_sv_dec, g_groups = get_decoder_input_new(obs, g_actions)
        g_keep = heuristic_keep(obs, g_groups)
        g_cand = [i for i in range(len(g_groups)) if i >= len(g_keep) or g_keep[i]] \
            or list(range(len(g_groups)))
        if len(g_cand) == 1:
            return g_groups[g_cand[0]][0]
    except Exception:
        pass

    try:
        worlds = _build_worlds(obs, your_index, K_WORLDS)
    except Exception as e:
        print(f"[agent] _build_worlds failed ({e!r}); policy-only fallback", flush=True)
        return policy_only_action(obs, model, hist)

    wts = np.full(len(worlds), 1.0 / len(worlds))

    agg_visit = None; agg_total = None; root_total = 0.0; root_visit = 0; selects = None
    n_worlds = len(worlds)
    for idx, w in enumerate(worlds):
        now = time.time()
        remaining_total = max(0.0, move_deadline - now)
        remaining_wt = float(wts[idx:].sum())
        frac = (float(wts[idx]) / remaining_wt) if remaining_wt > 0 else (1.0 / (n_worlds - idx))
        share = max(WORLD_TIME_FLOOR, remaining_total * frac)
        world_deadline = min(now + share, move_deadline + WORLD_TIME_FLOOR)

        try:
            t_ws = time.time()
            ss = search_begin(obs, your_deck=w["your_deck"], your_prize=w["your_prize"],
                              opponent_deck=w["opp_deck"], opponent_prize=w["opp_prize"],
                              opponent_hand=w["opp_hand"], opponent_active=w["opp_active"])
            root = create_node(None, ss, your_index, MY_DECK, model, None, hist)
            root_turn = ss.observation.current.turn
            _run_search(root, your_index, MY_DECK, model, world_deadline, root_turn, hist,
                        t_start=t_ws, critical=critical)
            if agg_visit is None:
                n = len(root.children)
                agg_visit = [0] * n; agg_total = [0.0] * n; selects = [c.select for c in root.children]
            for i, child in enumerate(root.children):
                if i >= len(agg_visit): break
                if child.node is not None:
                    agg_visit[i] += child.node.visit; agg_total[i] += child.node.total
            root_total += root.total; root_visit += root.visit
        except Exception as e:
            print(f"[agent] world {idx} search failed ({e!r}); skipping this world", flush=True)
        finally:
            try:
                search_end()
            except Exception:
                pass

        if idx + 1 < n_worlds and agg_visit is not None and any(agg_visit) \
                and _agg_decided(agg_visit, idx + 1, critical):
            break

    if not selects or agg_visit is None or not any(agg_visit):
        print("[agent] no usable search result from any world; policy-only fallback", flush=True)
        return policy_only_action(obs, model, hist)
    best_i = max(range(len(agg_visit)), key=lambda i: agg_visit[i])
    return selects[best_i]



_TR = TurnMemory()
_DTR = DeckTracker()


def _dumb_fallback(obs_dict):
    try:
        obs = to_observation_class(obs_dict)
        n, k = len(obs.select.option), obs.select.maxCount
        return list(range(min(k, n))) if n > 0 else []
    except Exception:
        return []


def _dynamic_budget(base_budget, remaining):
    # `remaining` is obs_dict["remainingOverageTime"] -- the real, monotonically
    # draining Kaggle bank (not our own bookkeeping). None means the key was
    # absent (e.g. local testing harness), in which case fall back to the
    # static config rather than pretend the bank is unlimited.
    if remaining is None:
        return base_budget
    return max(MIN_MOVE_BUDGET, min(base_budget, remaining - OVERAGE_RESERVE))


# ── entry point the engine calls every turn (MUST be the last def) ─────────────


def agent(obs_dict):
    global _TR, _DTR, _DSTATE
    if obs_dict.get("select") is None:
        _prize_cache.clear()
        # Fresh tracker per game -- otherwise turn 1 would diff against the
        # LAST game's final board and report phantom knock-outs (see
        # HistoryTracker.reset()'s docstring / the v75 pure-policy agent).
        _TR = TurnMemory(); _DTR = DeckTracker()
        return MY_DECK

    t0 = time.time()
    try:
        obs = to_observation_class(obs_dict)
        your_index = obs.current.yourIndex

        # Cross-turn history: observe the REAL board exactly once, then freeze
        # a snapshot for the whole decision (search never re-observes/records).
        _TR.observe(obs)
        hist = _TR.features(obs, card_table)   # v81 applies HIST_KEEP internally
        _DSTATE = _DTR.features(obs, _BUILT)

        try:
            deck_remaining(obs, MY_DECK, your_index, _prize_cache)
        except Exception:
            pass

        critical = is_critical(obs)
        if not critical:
            try:
                val, ent, gap, ncand = _root_policy_signals(obs, model, hist)
                uncertain = ncand >= MIN_UNCERT_CAND and (ent >= ENTROPY_HI or gap <= PRIOR_GAP_LO)
                high_stakes = abs(val) <= BLOWOUT_V
                if uncertain and high_stakes:
                    critical = True
            except Exception:
                pass

        remaining = obs_dict.get("remainingOverageTime")
        budget = _dynamic_budget(NORMAL_BUDGET, remaining)
        if critical:
            critical_budget = _dynamic_budget(CRITICAL_BUDGET, remaining)
            # Escalate only if the bank actually affords more than NORMAL
            # already gets us -- once remaining - OVERAGE_RESERVE drops below
            # CRITICAL_BUDGET, both clamp to the same value and this is a
            # no-op, which is exactly the desired degrade-gracefully behavior.
            if critical_budget > budget:
                budget = critical_budget
        move_deadline = t0 + budget

        with torch.inference_mode():
            selected = mcts_agent(obs, your_index, model, move_deadline, hist, critical)

        # Record the REAL committed action -- never a simulated one.
        try:
            _TR.record_action(obs, selected, _ATTACK_FEATS)
        except Exception:
            pass
    except Exception as e:
        print(f"[agent] top-level failure ({e!r}); dumb fallback", flush=True)
        selected = _dumb_fallback(obs_dict)

    return selected
