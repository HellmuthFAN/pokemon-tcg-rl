# -*- coding: utf-8 -*-
"""PPO crossplay for grimmsnarl_v1_grp on the v75 layout.

WHY THIS IMPORTS bc_common_v75 INSTEAD OF COPYING IT
  grimmsnarl_v69_selfplay.py carries its OWN copy of the encoder. That copy
  drifted -- it still says STATIC_W = 55 while bc_common_v75 says 173 -- and a
  drifted encoder does not error, it silently feeds the model a different
  feature space than the one it trained on. This file has exactly one encoder
  definition and imports it.

ARCHITECTURE
  bc_common_v75.MyModel, plus ONE trailing self-attention block on the decoder:

      action words -> DecoderLayer 1  cross-attn(actions -> board)
                   -> DecoderLayer 2  cross-attn(actions -> board)
                   -> SelfAttnLayer   self-attn(actions <-> actions)   <- NEW
                   -> decoder_fc -> logits

  Cross twice FIRST, then self: the action words compare BOARD-AWARE
  representations of each other rather than raw card-id embeddings. Today
  "attack for 90" and "attack for 30" are scored independently; afterwards the
  90 can see the 30 exists and that neither is lethal.

  ReZero: res_scale is zero-init, so at step 0 the layer is EXACT identity and
  the run starts byte-identical to the BC checkpoint. Without it, a randomly
  initialised attention block scrambles a policy that took 20 epochs to train,
  before PPO has learned anything.

  key_padding_mask is MANDATORY on that self-attention. Minibatches are padded
  with zero-length decoder bags to make a rectangular tensor. Unmasked, a real
  action blends those zeros in -- and WHICH zeros depends on which other samples
  happened to share the batch, so the same action gets a different logit
  depending on its neighbours.

DECKS
  Every model pilots ITS OWN deployment deck, read from
  bc_clusters/<cluster>.json. The learner plays grimmsnarl_v1. A checkpoint
  piloting someone else's list is silently wrong, not an error.

HISTORY MASK
  Every checkpoint here was trained with slots 0-53 and 72-89 only. Feeding the
  full 137-slot word recreates the train/play mismatch that scored 5% against
  v70 instead of 53%.

Run:  python grimmsnarl_v75_crossplay.py
"""
import os, sys, json, math, time, random, collections, contextlib
# Each rollout worker runs one game on one core; letting OpenMP/MKL spawn a
# thread pool inside each of 12 workers oversubscribes the box and they
# fight for cores. Must be set BEFORE torch is imported to take effect.
for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
           'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ.setdefault(_v, '1')
import numpy as np
import torch

HERE = r'C:\Users\Riyan\Downloads'
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '_sub32'))
# ---- RUN CONFIGURATION -------------------------------------------------
# Every default below is the configuration validated on 2026-08-07. Running
#     python grimmsnarl_v75_crossplay_par.py
# with NO environment variables reproduces it exactly. Env vars still work
# for one-off experiments, but nothing has to be typed to get the real run.
os.environ.setdefault('POLICY_LOGIT_SCALE', '2.5')   # ceiling 0.65 -> 0.97

# MUST come before the bc_common_v75 import: that module computes HIST_KEEP at
# import time, so setting HIST_MASK afterwards has no effect and HIST_EXTRA
# becomes a silent no-op -- rows zeroed, then filtered out anyway.
HIST_EXTRA = bool(int(os.environ.get('HIST_EXTRA', 1)))
if HIST_EXTRA:
    os.environ['HIST_MASK'] = '0'

import bc_common_v75 as C
from history_tracker import HistoryTracker
from cg.api import OptionType
from cg.game import battle_start, battle_select, battle_finish

# ---------------------------------------------------------------- config ----
LEARNER   = 'grimmsnarl_v1_grp'
RESUME    = os.environ.get('RESUME', 'bc_models_v75_g1grp20/grimmsnarl_v1_grp.pth')
OPP_DIR   = os.environ.get('OPP_DIR', 'bc_models_v75_final')
OUT_DIR   = os.environ.get('OUT_DIR', os.path.join(HERE, 'runs', 'g1_v2'))
POOL_DIR  = os.path.join(OUT_DIR, 'pool')
OPP_TRAIN_DIR = os.path.join(OUT_DIR, 'opp_models')

# HIST_EXTRA=1 enables the 65 slots BC masked out (evolved, ko/prize, used_atk,
# played_type). They are legitimate board facts that failed in BC only because
# the HUMAN firing rate did not match the BOT rate -- a mismatch that cannot
# exist here, since PPO trains on its own games.
#
# Their encoder rows are at random init (BC never fired them, so they never got
# gradient). They are ZEROED at startup so they contribute nothing at step 0 --
# same reasoning as res_scale on the new self-attention layer -- and PPO grows
# them from zero.
HIST_KEEP = set(range(0, 54)) | set(range(72, 90))

ROUNDS    = int(os.environ.get('ROUNDS', 750))     # ~10h at ~48s/round
# Wall-clock cap. 0 = none (the default). The loop stops at whichever comes
# first, ROUNDS or MAX_HOURS, and always after saving latest.pth -- so a capped
# run ends on a usable checkpoint rather than mid-update.
MAX_HOURS = float(os.environ.get('MAX_HOURS', 10))
GAMMA     = float(os.environ.get('GAMMA', 0.995))
TD_LAMBDA = float(os.environ.get('TD_LAMBDA', 0.99))
CLIP_EPS  = float(os.environ.get('CLIP_EPS', 0.2))
PPO_EPOCHS = int(os.environ.get('PPO_EPOCHS', 4))
VALUE_COEF = float(os.environ.get('VALUE_COEF', 1.0))
ENTROPY_COEF       = float(os.environ.get('ENTROPY_COEF', 0.01))
ENTROPY_COEF_FINAL = float(os.environ.get('ENTROPY_COEF_FINAL', 0.001))
MINIBATCH_SIZE = int(os.environ.get('MINIBATCH_SIZE', 2048))
GRAD_CLIP = 1.0
LR        = float(os.environ.get('LR', 1e-4))
LR_FINAL  = float(os.environ.get('LR_FINAL', 5e-5))
# bf16 autocast for the PPO update, as in grimmsnarl_v69_selfplay.py:1653.
# It covers the GPU update only (~16s of a ~42s round); rollout generation runs
# on CPU workers and is untouched, so expect ~12-15% off the round, not more.
# bf16 keeps fp32's exponent range, so no GradScaler is needed.
USE_BF16 = torch.cuda.is_available() and os.environ.get('BF16', '1') == '1'


def _AUTOCAST():
    return (torch.autocast('cuda', dtype=torch.bfloat16) if USE_BF16
            else contextlib.nullcontext())


if torch.cuda.is_available():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

VALUE_SCALE = float(os.environ.get('VALUE_SCALE', 2.0))

# VALUE_SCALE 2.0 is the exact reward range, not a guess:
#   WIN_REWARD 1.0 + PRIZE_MILESTONES summing to 1.0 = max |return| 2.0
# At 3.0 the critic carries a unit of range no outcome can reach, wasting
# tanh's steep region on impossible values.
WIN_REWARD, LOSS_REWARD = 1.0, -1.0
PRIZE_MILESTONES = [0.06, 0.09, 0.13, 0.17, 0.23, 0.32]
assert abs(sum(PRIZE_MILESTONES) - 1.0) < 1e-9, 'shaping must not outrank the game result'

SNAP_EVERY = int(os.environ.get('SNAP_EVERY', 100))
SNAP_GAMES = int(os.environ.get('SNAP_GAMES', 20))
OPP_TRAIN_EVERY = int(os.environ.get('OPP_TRAIN_EVERY', 10))
OPP_LR = float(os.environ.get('OPP_LR', 5e-5))
# 1500 was v69's threshold when 27 opponents shared 338 games. Here 69
# opponents share 456, and the tail gets 5 games per round -- at ~40 kept
# decisions per WON game that is ~100 samples per 5-round window, so 1500 would
# mean the tail NEVER trains. 300 lets everything in the pool move.
OPP_MIN_SAMPLES = int(os.environ.get('OPP_MIN_SAMPLES', 300))
# Opponents SAMPLE from their policy, like the learner. With argmax opponents,
# opponent training was cloning a deterministic policy's own argmax choices --
# self-distillation that can only sharpen a distribution it then argmaxes over,
# so behaviour could not change. Measured: drift 0.0006, pool 78.1% -> 78.7%
# (unchanged), and CE pinned at its tanh floor (~0.58 observed vs ~0.43-0.67
# minimum achievable at POLICY_LOGIT_SCALE=1.0) -- i.e. no gradient left.
# Sampling also makes every matchup symmetric: both sides now play the same way.
OPP_SAMPLE = os.environ.get('OPP_SAMPLE', '1') == '1'

# ROLLOUT_TEMP sharpens the sampling distribution: softmax(logits / T). At T=1
# the rollout policy agreed with its own argmax on only 60% of decisions, so a
# 95-decision game matched the deployed (greedy) line with probability ~1e-22 --
# PPO was optimising games the shipped bot never plays. T=0.5 lifts per-decision
# agreement to ~77%. The SAME T must be used when storing lp at rollout time and
# when recomputing it in ppo_update, or every importance ratio is wrong.
# argmax is invariant to T, so deployed play is unaffected.
ROLLOUT_TEMP = float(os.environ.get('ROLLOUT_TEMP', 1.25))  # 77% greedy at scale 2.5
# Opponents get their OWN temperature. Lower = more deterministic = stronger
# opposition and less environment noise, which also pushes the learner's win
# rate toward 50% -- and a balanced win/loss mix is what the critic needs (it
# has been predicting the base rate and missing the rare outcome). The cost is
# that the opponents' own PPO gets a weaker signal, since ratios sit near 1.
OPP_TEMP = float(os.environ.get('OPP_TEMP', 0.5))           # stronger opponents -> wr ~52%

# KL anchor to the BC policy. Measured today: greedy strength fell 78.1% -> 71.2%
# -> 56.0% as `kept d` grew 0.005 -> 0.027 -> 0.047. Damage scales with distance
# travelled, which is diffusion away from a good supervised solution, not
# learning. This is the standard RLHF remedy for exactly that failure mode.
KL_COEF = float(os.environ.get('KL_COEF', 0.2))
KL_REF  = os.environ.get('KL_REF', 'bc_models_v75_g1grp20/grimmsnarl_v1_grp.pth')
_REF = None                      # set in main / by the parallel driver
OPP_BUFFER_MAX = int(os.environ.get('OPP_BUFFER_MAX', 12000))
TRAIN_OPPONENTS = bool(int(os.environ.get('TRAIN_OPPONENTS', 1)))

dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
for d in (OUT_DIR, POOL_DIR, OPP_TRAIN_DIR):
    os.makedirs(d, exist_ok=True)

QUOTA = json.load(open(os.path.join(HERE, 'opp_quota_v75.json'), encoding='utf-8'))


def deck_of(cluster):
    d = json.load(open(os.path.join(HERE, 'bc_clusters', f'{cluster}.json'), encoding='utf-8'))
    return [int(x) for x in d['deployment_deck']]


LEARNER_DECK = deck_of(LEARNER)


# ----------------------------------------------------------------- model ----
class SelfAttnLayer(torch.nn.Module):
    """Trailing self-attention over the ACTION words, after both cross layers.

    res_scale is zero-init (ReZero) so this is the identity at step 0 -- a BC
    checkpoint loads and plays exactly as it did before PPO touches anything.
    """
    def __init__(self, d_model, num_heads):
        super().__init__()
        self.attn = torch.nn.MultiheadAttention(d_model, num_heads)
        self.norm = torch.nn.LayerNorm(d_model)
        self.res_scale = torch.nn.Parameter(torch.zeros(1))

    def forward(self, x, key_padding_mask=None):
        # key_padding_mask (batch, n_words), True = padded slot. Padded slots are
        # zero-length EmbeddingBag bags. Masking them as KEYS is what stops a
        # real action word blending them in -- otherwise its logit depends on
        # which other samples share the minibatch.
        y, _ = self.attn(x, x, x, need_weights=False,
                         key_padding_mask=key_padding_mask)
        return self.norm(x + self.res_scale * y)


MASK_FILL = -1e9   # finite, so exp() underflows to 0 without NaN


class CrossplayModel(torch.nn.Module):
    def __init__(self, dec_size):
        super().__init__()
        self.base = C.MyModel(128, 4, 256, 2, 2, dec_size)
        self.sa = SelfAttnLayer(128, 4)
        # Learned value token, as garchomp_v10 / grimmsnarl_v69 had and the
        # BC-derived bc_common_v70/v75 line dropped. v75's critic was a single
        # Linear on the MEAN of the 26 encoder words -- the weakest possible
        # read-out, and it showed: explained variance stuck ~0.5 with 22-39% of
        # the rare outcome never predicted. This token ATTENDS to the board and
        # is read by a 2-layer head instead.
        self.value_token = torch.nn.Parameter(torch.randn(1, 1, 128) * 0.02)
        self.value_head = torch.nn.Sequential(
            torch.nn.Linear(128, 128), torch.nn.ReLU(), torch.nn.Linear(128, 1))
        # Zero the LAST layer so V(s) == 0 everywhere at step 0, as v11 did.
        # A randomly-initialised critic emits confident nonsense (measured: mean
        # -0.161, std 0.076 on real positions), and GAE turns that straight into
        # random advantages for the first rounds -- the warm-started BC trunk gets
        # shocked by noise before the critic has learned anything.
        torch.nn.init.zeros_(self.value_head[-1].weight)
        torch.nn.init.zeros_(self.value_head[-1].bias)
        self.use_vtoken = os.environ.get('VALUE_TOKEN', '1') == '1'

    def forward(self, ie, ve, oe, idc, vdc, odc, pad_mask=None):
        b = self.base
        v = b.encoder_bag(ie, oe, ve).reshape(-1, C.num_words_encoder, 128).transpose(0, 1)
        batch = v.size(1)
        W = C.num_words_encoder
        if self.use_vtoken:
            v = torch.cat([v, self.value_token.expand(1, batch, 128)], dim=0)
            # Board tokens must NOT attend to the value token, so the policy path
            # is bit-identical to the no-token model. True = blocked.
            amask = torch.zeros(W + 1, W + 1, dtype=torch.bool, device=v.device)
            amask[:W, W] = True
            enc = b.encoder(v, mask=amask)
            value = VALUE_SCALE * torch.tanh(self.value_head(enc[W]) / VALUE_SCALE)
            enc = enc[:W]
        else:
            enc = b.encoder(v)
            value = VALUE_SCALE * torch.tanh(b.encoder_fc(enc).mean(0) / VALUE_SCALE)
        p = b.decoder_bag(idc, odc, vdc).reshape(batch, -1, 128).transpose(0, 1)
        for layer in b.decoder:                       # 2 x cross-attention
            p = layer(p, enc)
        p = self.sa(p, key_padding_mask=pad_mask)     # then self-attention
        s = C.POLICY_LOGIT_SCALE
        p = s * torch.tanh(b.decoder_fc(p).transpose(0, 1).view(batch, -1) / s)
        if pad_mask is not None:
            p = p.masked_fill(pad_mask, MASK_FILL)
        return value, p


def load_ckpt(path, model):
    """BC checkpoints have no `sa.*` keys -- load the base, leave sa at init."""
    sd = torch.load(os.path.join(HERE, path) if not os.path.isabs(path) else path,
                    map_location='cpu')
    # latest.pth / snapshots are saved as the FULL CrossplayModel ('base.*',
    # plus the sa.* layer); BC and opponent files are BARE ('encoder_bag.*').
    # Resuming a run must accept both, and must load sa.* when it is present
    # rather than silently discarding the trained self-attention layer.
    tgt = model if next(iter(sd)).startswith('base.') else model.base
    r = tgt.load_state_dict(sd, strict=False)
    # strict=False silently accepts a checkpoint whose keys match NOTHING,
    # leaving the model at random init. That bug shipped twice already (random
    # opponents -> wr 14%->86%; a random learner in eval_pool -> 8.3% instead
    # of 75.7%). Never trust the call to have done anything -- assert it did.
    loaded = len(sd) - len(r.unexpected_keys)
    assert loaded > len(sd) * 0.9, (
        f'{path}: only {loaded}/{len(sd)} tensors matched -- wrong key prefix? '
        f'first ckpt key={next(iter(sd))!r}, first unexpected={r.unexpected_keys[:1]}')
    return r


# ------------------------------------------------------------- game play ----
def encode(obs_oc, deck, tr):
    # NO filtering here. bc_common_v75.get_encoder_input applies HIST_KEEP
    # itself. Filtering a second time here meant HIST_MASK=0 was overridden by
    # this line, so HIST_EXTRA zeroed 65 rows that then never fired -- the
    # experiment silently measured nothing (extra d=0.0000 for 8 rounds).
    return C.get_encoder_input(obs_oc, deck, hist=tr.features(obs_oc, C.card_table))


def t32(a): return torch.tensor(a, dtype=torch.int32, device=dev)
def tf(a):  return torch.tensor(a, dtype=torch.float32, device=dev)


def act(model, oc, acts, deck, tr, sample, temp=None):
    dec, groups = C.get_decoder_input_new(oc, acts)
    enc = encode(oc, deck, tr)
    with torch.inference_mode():
        val, pol = model(t32(enc.index), tf(enc.value), t32(enc.offset),
                         t32(dec.index), tf(dec.value), t32(dec.offset))
    lg = pol[0][:len(groups)]
    if sample:
        pr = torch.softmax(lg / (ROLLOUT_TEMP if temp is None else temp), 0)
        k = int(torch.multinomial(pr, 1))
        lp = float(torch.log(pr[k] + 1e-9))
    else:
        k = int(lg.argmax()); lp = 0.0
    return groups[k][0], k, len(groups), lp, float(val[0][0]), enc, dec


LAST_PRIZE = {'bonus': 0.0, 'penalty': 0.0, 'events': 0}


def play_game(learner, opp, opp_deck, gidx):
    """One game. Returns (learner trajectory, result, opponent samples)."""
    lseat = gidx % 2                                   # alternate seats
    decks = {lseat: LEARNER_DECK, 1 - lseat: opp_deck}
    obs, st = battle_start(decks[0], decks[1])
    if st.errorPlayer >= 0:
        return [], None, []
    tr = {0: HistoryTracker(), 1: HistoryTracker()}
    traj, opp_s = [], []
    # None until prizes are actually dealt. They are EMPTY (len 0) for the first
    # ~3 steps of setup, so initialising to 6 made `while now < prz` drain all
    # six milestones on step 1 for BOTH sides -- they cancelled to zero and the
    # counter sat at 0 for the rest of the game, so no prize was ever credited
    # again. Reward has been terminal-only (+-1) for every run so far.
    prz = {0: None, 1: None}
    # Per-game prize accounting, read by the driver right after play_game().
    # garchomp_v10 logged prize_bonus_sum / opp_prize_penalty_sum and that is
    # exactly what would have exposed the counter bug on round 1 instead of
    # after a full day of runs. Never ship shaping without a counter proving it fired.
    LAST_PRIZE['bonus'] = 0.0; LAST_PRIZE['penalty'] = 0.0; LAST_PRIZE['events'] = 0
    # opp_s is now a REAL trajectory (lp/val/r), not a move list. The opponent
    # gets exactly what the learner gets so it can be trained by the same PPO:
    # every game counts, not just its wins, and losses carry negative advantage.
    for _ in range(600):
        if obs['current']['result'] >= 0:
            break
        oc = C.to_observation_class(obs)
        yi = oc.current.yourIndex
        acts = C.enumerate_actions(oc)
        tr[yi].observe(oc)
        if len(acts) <= 1:
            mv = acts[0] if acts else []
        elif yi == lseat:
            mv, k, ng, lp, val, enc, dec = act(learner, oc, acts, LEARNER_DECK, tr[yi], True)
            traj.append(dict(enc=enc, dec=dec, k=k, ng=ng, lp=lp, val=val, r=0.0))
        else:
            mv, k, ng, olp, oval, enc, dec = act(opp, oc, acts, opp_deck, tr[yi],
                                                 OPP_SAMPLE, temp=OPP_TEMP)
            opp_s.append(dict(enc=enc, dec=dec, k=k, ng=ng, lp=olp, val=oval, r=0.0))
        if mv:
            try: tr[yi].record_action(oc, mv, C._ATTACK_FEATS)
            except Exception: pass
        obs = battle_select(mv)
        # prize milestones, credited to the decision that caused the drop.
        # Zero-sum: the opponent taking one costs the learner the same.
        st_ = obs['current']
        for side in (0, 1):
            now = len(st_['players'][side]['prize'])
            if prz[side] is None:
                if now > 0:
                    prz[side] = now          # start tracking once they are dealt
                continue
            while now < prz[side]:
                n = 6 - prz[side]
                if 0 <= n < len(PRIZE_MILESTONES):
                    m = PRIZE_MILESTONES[n]
                    if side == lseat:
                        LAST_PRIZE['bonus'] += m
                    else:
                        LAST_PRIZE['penalty'] -= m
                    LAST_PRIZE['events'] += 1
                    if traj:
                        traj[-1]['r'] += m * (1 if side == lseat else -1)
                    if opp_s:
                        opp_s[-1]['r'] += m * (-1 if side == lseat else 1)
                prz[side] -= 1
    res = obs['current']['result']
    battle_finish()
    if traj:
        traj[-1]['r'] += WIN_REWARD if res == lseat else (LOSS_REWARD if res in (0, 1) else 0.0)
    if opp_s:
        opp_s[-1]['r'] += (WIN_REWARD if res == 1 - lseat
                           else (LOSS_REWARD if res in (0, 1) else 0.0))
    return traj, (1 if res == lseat else 0 if res in (0, 1) else None), opp_s


def gae(traj):
    adv, last = [0.0] * len(traj), 0.0
    for i in reversed(range(len(traj))):
        nxt = traj[i + 1]['val'] if i + 1 < len(traj) else 0.0
        delta = traj[i]['r'] + GAMMA * nxt - traj[i]['val']
        last = delta + GAMMA * TD_LAMBDA * last
        adv[i] = last
    return adv, [a + t['val'] for a, t in zip(adv, traj)]


# ------------------------------------------------------------ ppo update ----
def collate(batch):
    EI, EV, EO, DI, DV, DO, NG = [], [], [], [], [], [], []
    eb = db = 0
    for s in batch:
        e, d = s['enc'], s['dec']
        EI.append(np.asarray(e.index)); EV.append(np.asarray(e.value))
        EO.append(np.asarray(e.offset, np.int64) + eb); eb += len(e.index)
        DI.append(np.asarray(d.index)); DV.append(np.asarray(d.value))
        DO.append(np.asarray(d.offset, np.int64) + db); db += len(d.index)
        NG.append(len(d.offset))
    mx = max(NG)
    DOf = []
    for arr, n, s in zip(DO, NG, batch):
        # A padded bag starts at the END of this sample's index block, so it is
        # zero-length and EmbeddingBag(mode="sum") returns an exact zero vector.
        # The slots exist only to make a ragged minibatch rectangular.
        DOf.append(np.concatenate([arr, np.full(mx - n, arr[0] + len(np.asarray(s['dec'].index)),
                                                dtype=np.int64)]) if n < mx else arr)
    pm = None
    if min(NG) != mx:
        pm = (torch.arange(mx, device=dev).unsqueeze(0)
              >= torch.tensor(NG, device=dev).unsqueeze(1))
    return (t32(np.concatenate(EI)), tf(np.concatenate(EV)), t32(np.concatenate(EO)),
            t32(np.concatenate(DI)), tf(np.concatenate(DV)), t32(np.concatenate(DOf)),
            pm, mx)


def ppo_update(model, opt, samples, ent_coef, ref=None, temp=None):
    # PPO_EPOCHS passes over the SAME collected batch. This is what makes it
    # PPO rather than vanilla policy gradient: the clip term only does work
    # once the policy has moved away from the one that collected the data, so
    # a single pass leaves the ratio at ~1 and the clipping inert.
    stats = collections.Counter()
    for _ep in range(PPO_EPOCHS):
        random.shuffle(samples)
        for i in range(0, len(samples), MINIBATCH_SIZE):
            mb = samples[i:i + MINIBATCH_SIZE]
            # A minibatch of ONE makes adv.std() undefined -> NaN -> every
            # weight becomes NaN on the next step. This corrupted 41 of 70
            # opponents and killed two runs. It fires whenever
            # len(samples) % MINIBATCH_SIZE == 1, so it is rare per draw and
            # certain over a long run.
            if len(mb) < 8:
                continue
            e_i, e_v, e_o, d_i, d_v, d_o, pm, mx = collate(mb)
            with _AUTOCAST():
                val, pol = model(e_i, e_v, e_o, d_i, d_v, d_o, pad_mask=pm)
                _T = ROLLOUT_TEMP if temp is None else temp
                logp = torch.log_softmax(pol / _T, 1)   # must match act()
                idx = torch.tensor([s['k'] for s in mb], device=dev)
                lp = logp.gather(1, idx.unsqueeze(1)).squeeze(1)
                old = tf([s['lp'] for s in mb])
                adv = tf([s['adv'] for s in mb])
                adv = (adv - adv.mean()) / (adv.std() + 1e-8)
                ret = tf([s['ret'] for s in mb])
                ratio = torch.exp(lp - old)
                pl = -torch.min(ratio * adv,
                                torch.clamp(ratio, 1 - CLIP_EPS, 1 + CLIP_EPS) * adv).mean()
                vl = torch.nn.functional.mse_loss(val.view(-1), ret)
                ent = -(logp.exp() * logp).sum(1).mean()
                _rf = ref if ref is not None else _REF
                if _rf is not None and KL_COEF > 0:
                    with torch.no_grad():
                        _rv, rpol = _rf(e_i, e_v, e_o, d_i, d_v, d_o, pad_mask=pm)
                        rlogp = torch.log_softmax(rpol / _T, 1)
                    # KL(pi_theta || pi_BC); pad columns are -inf in BOTH, so
                    # exp() zeroes them and they contribute nothing.
                    kl = (logp.exp() * (logp - rlogp)).sum(1).mean()
                else:
                    kl = torch.zeros((), device=pol.device)
                loss = pl + VALUE_COEF * vl - ent_coef * ent + KL_COEF * kl
            # Belt and braces: never let a non-finite loss reach the weights.
            # Skipping a step costs nothing; taking a NaN step is unrecoverable.
            if not torch.isfinite(loss):
                stats['skipped'] += 1
                continue
            # backward OUTSIDE autocast: gradients accumulate in fp32.
            opt.zero_grad(); loss.backward()
            # clip_grad_norm_ returns the norm BEFORE clipping -- log it, so
            # "is the clip binding?" is answerable from the round line instead
            # of guessed at. gn > GRAD_CLIP on most steps means the clip is the
            # thing setting the step size, not LR.
            gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP))
            opt.step()
            stats['pl'] += pl.item(); stats['vl'] += vl.item()
            stats['ent'] += ent.item(); stats['n'] += 1
            stats['gn'] += gn; stats['clipped'] += (gn > GRAD_CLIP)
            stats['kl'] += float(kl)
    return stats


# ----------------------------------------------------------------- main -----
if __name__ == '__main__':
    print(f'device={dev}  learner={LEARNER}  deck=grimmsnarl_v1', flush=True)
    learner = CrossplayModel(C.NEW_DECODER_SIZE).to(dev)
    load_ckpt(RESUME, learner)

    # --- history-slot instrumentation -------------------------------------
    HIST_BASE = 23166                      # measured; see bc_train_deck_v75_histfix
    EXTRA = sorted(set(range(C.HISTORY_W)) - HIST_KEEP)
    if HIST_EXTRA:
        with torch.no_grad():
            for _sl in EXTRA:
                learner.base.encoder_bag.weight[HIST_BASE + _sl].zero_()
        print(f'HIST_EXTRA: {len(EXTRA)} masked slots enabled and ZEROED '
              f'(identity at step 0)', flush=True)
    _W0 = learner.base.encoder_bag.weight[HIST_BASE:HIST_BASE + C.HISTORY_W].detach().clone()

    def hist_report():
        """check 1: how far each group's rows have moved from their start.

        Compared against the ACTUAL starting weights, not against sqrt(d_model).
        EmbeddingBag inits from N(0,1), so row norms naturally scatter 9-13
        around 11.31 -- comparing to the theoretical init cannot distinguish
        'trained a little' from init variance. Diffing the real start can.
        """
        w = learner.base.encoder_bag.weight[HIST_BASE:HIST_BASE + C.HISTORY_W].detach()
        d = (w - _W0).norm(dim=1)
        k = torch.tensor(sorted(HIST_KEEP), device=d.device)
        e = torch.tensor(EXTRA, device=d.device) if EXTRA else None
        out = f'kept d={d[k].mean():.4f}'
        if e is not None and len(e):
            out += f'  extra d={d[e].mean():.4f} (max {d[e].max():.4f})'
        return out
    print(f'resumed {RESUME}  (sa.* zero-init -> identity at step 0)', flush=True)
    opt = torch.optim.Adam(learner.parameters(), lr=LR)

    opp_names = [c for c in QUOTA if not c.endswith('_self')]
    opp_cache, opp_decks = {}, {c: deck_of(c) for c in opp_names}
    snaps = []

    _t_start = time.time()
    for rnd in range(1, ROUNDS + 1):
        t0 = time.time()
        frac = rnd / ROUNDS
        for g in opt.param_groups:
            g['lr'] = LR + (LR_FINAL - LR) * frac
        ent_coef = ENTROPY_COEF + (ENTROPY_COEF_FINAL - ENTROPY_COEF) * frac

        schedule = []
        for c, n in QUOTA.items():
            schedule += [c] * n
        schedule += [s for s in snaps for _ in range(SNAP_GAMES)]
        random.shuffle(schedule)

        samples, wins, played = [], 0, 0
        opp_buf = collections.defaultdict(list)
        for gi, name in enumerate(schedule):
            if name.endswith('_self'):
                opp, deck = learner, LEARNER_DECK
            elif name.startswith('snap_'):
                if name not in opp_cache:
                    m = CrossplayModel(C.NEW_DECODER_SIZE).to(dev)
                    m.load_state_dict(torch.load(os.path.join(POOL_DIR, name + '.pth'),
                                                 map_location=dev)); m.eval()
                    opp_cache[name] = m
                opp, deck = opp_cache[name], LEARNER_DECK
            else:
                if name not in opp_cache:
                    m = CrossplayModel(C.NEW_DECODER_SIZE).to(dev)
                    p = os.path.join(OPP_TRAIN_DIR, name + '.pth')
                    load_ckpt(p if os.path.exists(p) else os.path.join(OPP_DIR, name + '.pth'), m)
                    m.eval(); opp_cache[name] = m
                opp, deck = opp_cache[name], opp_decks[name]
            traj, res, osamp = play_game(learner, opp, deck, gi)
            if not traj or res is None:
                continue
            adv, ret = gae(traj)
            for s, a, r in zip(traj, adv, ret):
                s['adv'], s['ret'] = a, r
            samples += traj; played += 1; wins += res
            if TRAIN_OPPONENTS and res == 0 and not name.endswith('_self'):
                opp_buf[name] += osamp[-OPP_BUFFER_MAX:]

        st = ppo_update(learner, opt, samples, ent_coef)
        n = max(st['n'], 1)
        print(f'[r{rnd:>4}] {played:>4}g wr={100*wins/max(played,1):5.1f}%  '
              f'{len(samples):>6} samples  pl={st["pl"]/n:+.4f} vl={st["vl"]/n:.4f} '
              f'ent={st["ent"]/n:.3f}  lr={opt.param_groups[0]["lr"]:.2e}  '
              f'{int(time.time()-t0)}s', flush=True)

        if rnd % 10 == 0:
            print(f'  hist rows: {hist_report()}', flush=True)
        torch.save(learner.state_dict(), os.path.join(OUT_DIR, 'latest.pth'))
        if rnd % SNAP_EVERY == 0:
            nm = f'snap_r{rnd}'
            torch.save(learner.state_dict(), os.path.join(POOL_DIR, nm + '.pth'))
            snaps.append(nm)
            print(f'  snapshot {nm} -> pool ({len(snaps)} total, '
                  f'+{SNAP_GAMES * len(snaps)} games/round)', flush=True)
        if MAX_HOURS and (time.time() - _t_start) / 3600 >= MAX_HOURS:
            print(f'MAX_HOURS {MAX_HOURS} reached at round {rnd}; '
                  f'latest.pth is saved and usable.', flush=True)
            break
