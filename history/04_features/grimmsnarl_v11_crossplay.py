# garchomp_v10_crossplay.py -- PPO-Clip + critic on the cabt crossplay env.
#
# v10 = v9 + TRAINABLE OPPONENTS + a growing frozen self-snapshot pool.
# See README_v10.md. The network architecture is UNCHANGED from v9 (gated
# decoder self-attention, [VALUE] token critic, GAE truncation bootstrapping);
# everything new here is in the training loop, not the model.
#
# WHAT CHANGED FROM v9
#  1. OPPONENT TRAINING. The opponent side of every crossplay game now stores
#     its samples too (v9 threw them away). Each opponent is a real PPO learner
#     updated on a STAGGERED 5-round cycle -- slug i updates when rnd%5 == i%5 --
#     so 5 opponents update per round and each accumulates ~5 rounds of games
#     (~4k samples) before its turn, instead of ~800 samples every round.
#  2. WRITABLE OPPONENT COPIES. bc_models_v5_final/ is NEVER modified. On first
#     use each opponent is copied to OUT_DIR/opp_models/ and trained there, so
#     the pristine BC set stays intact for evaluation and for other scripts.
#  3. SELF-SNAPSHOT POOL. Every SNAP_EVERY rounds the learner is frozen to
#     OUT_DIR/pool/snap_rN.pth and added to the opponent pool at SNAP_GAMES
#     games/round, forever (unbounded stacking). Snapshots are never trained.
#  4. PPO_EPOCHS 4 -> 2 (both learner and opponents).
#  5. Quota: garchomp_self 8 -> 30, garchomp BC 3 -> 10 (base 338 games/round).
#
# EVALUATION WARNING. The per-round "WR x%" printout is measured against the
# LIVE pool, which now DRIFTS -- it is no longer a fixed yardstick and can fall
# while the bot genuinely improves. Do not read it as a progress curve.
# The CKPT_EVAL_EVERY evaluation is unaffected: it plays against _start_model,
# a frozen clone of the BC weights taken once at startup and passed by explicit
# state_dict, so it never touches the trainable opponent copies. That, and
# external h2h scripts pointed at bc_models_v5_final/, remain the real yardstick.
#
# ORIGINAL v8 HEADER FOLLOWS ------------------------------------------------
#
# Pilot deck: Cynthia's Garchomp ex. Every collection game is the learner vs one
# frozen BC opponent clone piloting its OWN real decklist (26 archetypes,
# meta-weighted quota), plus a dedicated live self-play slot. 309 games/round.
#
# REWARD (corrected -- the v8 text here claimed "win/loss ONLY", which was and is
# FALSE; _credit_prize_deltas below actively applies prize shaping):
#   1. Win/loss: +1 / -1 / 0 for a draw, terminal.
#   2. Prize milestones: taking your Nth prize pays PRIZE_MILESTONES[N-1]
#      (0.06/0.09/0.13/0.17/0.23/0.32, summing to exactly 1.00). Every prize the
#      OPPONENT takes costs you the same amount, so the shaping is zero-sum and
#      is the only defensive signal in the reward.
# Max |return| is therefore ~2.0, which is what VALUE_SCALE=3.0 leaves headroom for.
# No potential-based shaping and no prize-DIFFERENTIAL term -- those parts were true.
#
# ENCODER (unchanged, byte-identical to the v4/v5 lineage): 24 words --
# 16 bench + 2 active + 2 player-summary + hand + decklist + stadium + turn-info.
# Every Pokemon token carries a STATIC_W=55 per-card feature block (cardType,
# retreatCost, FULL 12-value weakness/resistance/energyType one-hots,
# basic/stage1/stage2/ex/megaEx/tera, has_skill, first 2 attacks' damage +
# energy count); the hand word additionally carries cardType/energyType
# histograms. encoder_size = 22000.
#
# DECODER: the v5 functional-STATE scheme. ATTACH/EVOLVE/ABILITY board targets
# are tagged by active/bench role + exact HP + exact damage + attached
# energy/tool multiset -- NOT by raw bench slot -- so two genuinely
# interchangeable Pokemon merge into one decoder word while any real state
# difference keeps them distinct. enumerate_actions covers every legal subset
# size minCount..maxCount (capped at ENUM_CAP raw combos); get_decoder_input
# dedups functionally-identical actions (capped at GROUP_CAP distinct groups).
#
# A checkpoint from a DIFFERENT decoder version will hard-fail to load here
# (decoder_bag.weight row count differs). encoder_size is unchanged across
# versions, so an encoder-only mismatch would NOT fail loudly -- only ever
# resume from a checkpoint produced by this decoder generation.
#
# Output filenames are prefixed shxp_*; the final playoff winner is saved as
# rr_model_v3.pth inside OUT_DIR.

import os, sys, json, time, math, random, collections, glob, gzip, csv
if os.environ.get("HOPS_FORCE_CPU") == "1":
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")
import torch
import numpy as np
import multiprocessing, queue, concurrent.futures

# ASSET_DIR holds the read-only inputs this trainer consumes: the cg/ engine and
# the bc_models_v5_final/ opponent checkpoints. It is NOT where output goes --
# every artifact this run produces lands under OUT_DIR (see below), which
# defaults to a folder next to this file. Override with the ASSET_DIR env var if
# the inputs ever move.
ASSET_DIR = os.environ.get("ASSET_DIR", r"C:\Users\Riyan\Downloads")

def _has_usable_cg(d):
    """A cg/ directory is only usable if it also ships the native library for THIS
    platform. Downloads/cg has libcg.so (Linux) but no cg.dll, so on Windows it
    imports and then dies inside ctypes -- checking the .py files alone is not
    enough, the shared library has to be there too."""
    cg = os.path.join(d, "cg")
    if not os.path.isdir(cg):
        return False
    want = "cg.dll" if sys.platform.startswith("win") else "libcg.so"
    return os.path.exists(os.path.join(cg, want))

for _p in ([os.path.join(ASSET_DIR, "_sub32"), ASSET_DIR]
           + glob.glob('/kaggle/input/**/cg-lib', recursive=True)
           + glob.glob('/kaggle_simulations/**/cg-lib', recursive=True)
           + ["_cgtest"]
           + glob.glob('**/cg-lib', recursive=True)
           + ["archive"]):   # local dev layout: archive/cg (not wrapped in a cg-lib dir)
    if _p and _p not in sys.path and _has_usable_cg(_p):
        sys.path.append(_p)
from cg.api import (
    AreaType, OptionType, SelectContext, all_attack, all_card_data,
    search_begin, search_end, search_step, to_observation_class,
)
from cg.game import battle_start, battle_select, battle_finish, visualize_data

_BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.environ.get("OUT_DIR", os.path.join(_BASE_DIR, "runs", "grimmsnarl_v11"))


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
    """Find a .pth file OR an extracted .pth directory (Kaggle unzips .pth uploads)."""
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



def _grow_rows(old, shape):
    """v11 C0: old bag weight -> a bigger bag. Existing rows byte-identical,
    appended rows ZERO. EmbeddingBag(mode="sum") adds exactly 0.0 for a zero row,
    so the model stays bit-for-bit identical to the checkpoint until those rows
    receive gradient -- the same append-and-zero-init trick as res_scale/ReZero.

    WITHOUT this, growing decoder_size makes the name+shape filter in
    _load_compatible silently DROP decoder_bag.weight -- 75119 x 128 = 9.6M
    params, i.e. the entire learned policy -- and fresh-init it. No exception,
    no warning; the run just trains from noise."""
    import torch as _t
    w = _t.zeros(shape, dtype=old.dtype)
    w[:old.shape[0]] = old
    return w


def _pad_bags(sd, own):
    """Grow-only. A SMALLER target still falls through to the shape check and
    errors, because that really would mean a checkpoint from another decoder."""
    for k in ("decoder_bag.weight", "encoder_bag.weight"):
        if (k in sd and k in own and tuple(sd[k].shape) != tuple(own[k].shape)
                and sd[k].shape[1] == own[k].shape[1]
                and sd[k].shape[0] < own[k].shape[0]):
            print(f"  v11: padding {k} {tuple(sd[k].shape)} -> {tuple(own[k].shape)} "
                  f"(+{own[k].shape[0] - sd[k].shape[0]} zero rows)", flush=True)
            sd[k] = _grow_rows(sd[k], own[k].shape)
    return sd


def _load_compatible(model, sd):
    """Load only params whose name+shape match, leaving the rest at fresh init.
    Needed because the value head changed shape: an OLD checkpoint (single Linear
    `encoder_fc`) loaded into the new [VALUE]-token + 2-layer-MLP model has keys
    that no longer exist and lacks keys that now do, so a strict load_state_dict
    would raise. The shared trunk and the whole policy path still warm-start
    exactly as before; only the new critic trains from scratch, which is the point
    of the upgrade. Old 'encoder_fc.*' keys are ignored; 'value_head.*' /
    'value_token' start fresh."""
    own = model.state_dict()
    sd = _pad_bags(sd, own)   # v11 C0
    keep = {k: v for k, v in sd.items() if k in own and own[k].shape == v.shape}
    fresh = [k for k in own if k not in keep]
    ignored = [k for k in sd if k not in keep]
    model.load_state_dict(keep, strict=False)
    if fresh or ignored:
        print(f"  warm-start: {len(keep)} params loaded | {len(fresh)} fresh-init "
              f"({sorted(fresh)[:3]}) | {len(ignored)} ckpt keys ignored ({sorted(ignored)[:3]})", flush=True)
    return model


def _load_model_weights(model, path, map_location="cpu"):
    """Load a checkpoint into `model`. Shape mismatches are still refused -- a
    decoder_bag.weight of a different size means the checkpoint came from a
    DIFFERENT decoder version and must not be loaded, since encoder_size is
    unchanged and it would otherwise scramble weights silently instead of failing.
    NAME mismatches, by contrast, are tolerated via _load_compatible: the value
    head was replaced (encoder_fc -> value_token + value_head), so BC checkpoints
    legitimately carry the old key and lack the new ones."""
    sd = _load_weights(path, map_location=map_location)
    own = model.state_dict()
    sd = _pad_bags(sd, own)   # v11 C0: growth legal; shrink still errors
    for k, v in sd.items():
        if k in own and own[k].shape != v.shape:
            raise RuntimeError(f"{k} shape mismatch {tuple(v.shape)} vs {tuple(own[k].shape)} "
                               f"-- checkpoint is from a different architecture, refusing to load")
    _load_compatible(model, sd)   # tolerant on NAMES: new value head starts fresh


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

# Agg = render straight to PNG, no display server needed -- works headless on
# Kaggle/servers the same as it does locally.
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# Rebuilt list -- drops the off-line support Pokemon (Genesect/Shaymin/
# Psyduck/Fezandipiti ex) and Wondrous Patch/Handheld Fan, up to 4x on the
# core Abra/Kadabra/Alakazam/Dunsparce engine + supporting trainers, adds
# Night Stretcher. Card IDs verified individually against the live card
# database (name + id cross-checked, not just copied).
# v11 D: the learner now pilots grimmsnarl_v3 (was garchomp).
PILOT_DECK = [7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 104, 104, 112, 112, 112, 112, 646, 646, 646, 646, 647, 647, 647, 648, 648, 648, 860, 860, 1079, 1079, 1079, 1080, 1086, 1086, 1086, 1086, 1097, 1097, 1097, 1152, 1152, 1152, 1152, 1161, 1161, 1182, 1182, 1219, 1219, 1219, 1219, 1227, 1227, 1227, 1227, 1231, 1259, 1259, 1259, 1259]
assert len(PILOT_DECK) == 60
POOL_DECKS = [PILOT_DECK]

# ===== CROSSPLAY CONFIG (generated) =========================================
# 100% crossplay: every collection game is Shaymin V1 (learner) vs one frozen
# opponent clone piloting its own real decklist. Quota per round is meta-weighted
# by actual ladder frequency with a floor of 10 games per opponent.
OPP_QUOTA = {
    "grimmsnarl_v1": 14,
    "grimmsnarl_v2": 14,
    "grimmsnarl_v3": 14,
    "alakazam_v1": 14,
    "alakazam_v2": 14,
    "kangaskhan_v1": 12,
    "kangaskhan_v2": 12,
    "kangaskhan_v3": 12,
    "shaymin_v1": 12,
    "shaymin_v2": 12,
    "ogerpon_v1": 11,
    "ogerpon_v2": 11,
    "ogerpon_v3": 11,
    "archaludon": 13,
    "starmie": 13,
    "garchomp": 10,
    "garchomp_self": 30,
    "dragapult_lumen": 10,
    "dragapult_bigbug": 10,
    "mewtwo_v1": 10,
    "mewtwo_v2": 10,
    "mewtwo_v3": 10,
    "lucario_v1": 12,
    "lucario_v2": 12,
    "crustle_v1": 12,
    "snorlax": 10,
    "ursaluna": 13
}
OPP_DECKS = {"grimmsnarl_v1": [7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 66, 66, 66, 112, 112, 112, 140, 235, 305, 305, 305, 646, 646, 646, 646, 647, 647, 648, 648, 648, 648, 689, 1079, 1079, 1079, 1079, 1086, 1086, 1086, 1086, 1137, 1152, 1152, 1152, 1152, 1159, 1182, 1182, 1197, 1227, 1227, 1227, 1227, 1231, 1231, 1231, 1259, 1259, 1259, 1260], "grimmsnarl_v2": [7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 104, 104, 112, 112, 112, 112, 646, 646, 646, 646, 647, 647, 647, 648, 648, 648, 860, 860, 1079, 1079, 1079, 1080, 1086, 1086, 1086, 1086, 1097, 1097, 1097, 1152, 1152, 1152, 1152, 1161, 1161, 1182, 1182, 1206, 1219, 1219, 1219, 1219, 1227, 1227, 1227, 1227, 1259, 1259, 1259, 1259], "grimmsnarl_v3": [7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 104, 104, 112, 112, 112, 112, 646, 646, 646, 646, 647, 647, 647, 648, 648, 648, 860, 860, 1079, 1079, 1079, 1080, 1086, 1086, 1086, 1086, 1097, 1097, 1097, 1152, 1152, 1152, 1152, 1161, 1161, 1182, 1182, 1219, 1219, 1219, 1219, 1227, 1227, 1227, 1227, 1231, 1259, 1259, 1259, 1259], "alakazam_v1": [5, 5, 5, 13, 19, 19, 19, 19, 66, 66, 66, 305, 305, 305, 305, 741, 741, 741, 741, 742, 742, 742, 742, 743, 743, 743, 743, 1079, 1079, 1079, 1079, 1081, 1081, 1081, 1081, 1086, 1086, 1086, 1086, 1097, 1097, 1097, 1129, 1152, 1152, 1152, 1152, 1182, 1182, 1182, 1184, 1225, 1225, 1225, 1225, 1231, 1231, 1231, 1231, 1264], "alakazam_v2": [5, 5, 13, 19, 19, 19, 19, 66, 66, 66, 140, 305, 305, 305, 741, 741, 741, 741, 742, 742, 742, 742, 743, 743, 743, 743, 1079, 1079, 1079, 1081, 1081, 1081, 1081, 1086, 1086, 1086, 1086, 1097, 1097, 1129, 1137, 1152, 1152, 1152, 1152, 1182, 1182, 1182, 1184, 1197, 1225, 1225, 1225, 1225, 1231, 1231, 1231, 1231, 1264, 1264], "kangaskhan_v1": [1, 1, 1, 1, 1, 1, 1, 1, 1, 3, 3, 4, 4, 5, 5, 6, 6, 63, 63, 96, 96, 96, 108, 140, 184, 184, 272, 756, 756, 756, 756, 1071, 1071, 1071, 1088, 1097, 1097, 1098, 1098, 1116, 1116, 1116, 1116, 1121, 1121, 1121, 1121, 1182, 1182, 1197, 1198, 1198, 1198, 1198, 1205, 1205, 1250, 1250, 1250, 1250], "kangaskhan_v2": [3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 108, 108, 117, 140, 140, 184, 184, 184, 272, 272, 272, 272, 756, 756, 756, 756, 957, 1071, 1071, 1071, 1071, 1088, 1102, 1102, 1102, 1102, 1121, 1121, 1121, 1121, 1146, 1146, 1146, 1172, 1172, 1182, 1182, 1182, 1198, 1198, 1198, 1198, 1205, 1205, 1250, 1250, 1250, 1250], "kangaskhan_v3": [1, 1, 1, 1, 1, 1, 1, 1, 1, 3, 4, 4, 5, 5, 6, 6, 63, 63, 96, 96, 96, 108, 140, 140, 184, 184, 272, 272, 756, 756, 756, 756, 1071, 1071, 1071, 1088, 1097, 1097, 1098, 1098, 1116, 1116, 1116, 1116, 1121, 1121, 1121, 1121, 1182, 1182, 1198, 1198, 1198, 1198, 1205, 1205, 1250, 1250, 1250, 1250], "shaymin_v1": [5, 5, 13, 19, 19, 19, 19, 66, 66, 140, 305, 305, 305, 343, 741, 741, 741, 741, 742, 742, 742, 742, 743, 743, 743, 743, 1079, 1079, 1079, 1081, 1081, 1081, 1086, 1086, 1086, 1086, 1097, 1129, 1152, 1152, 1152, 1152, 1182, 1182, 1182, 1184, 1197, 1197, 1197, 1225, 1225, 1225, 1225, 1231, 1231, 1231, 1231, 1266, 1266, 1266], "shaymin_v2": [5, 5, 13, 19, 19, 19, 19, 66, 66, 66, 140, 305, 305, 305, 343, 741, 741, 741, 741, 742, 742, 742, 742, 743, 743, 743, 1079, 1079, 1079, 1081, 1081, 1081, 1086, 1086, 1086, 1086, 1097, 1097, 1121, 1129, 1146, 1152, 1152, 1152, 1152, 1182, 1182, 1184, 1186, 1197, 1225, 1225, 1225, 1225, 1231, 1231, 1231, 1231, 1264, 1264], "ogerpon_v1": [6, 6, 6, 6, 6, 6, 6, 6, 6, 12, 16, 16, 16, 16, 112, 116, 116, 116, 117, 675, 675, 676, 676, 676, 1051, 1051, 1052, 1052, 1097, 1097, 1118, 1122, 1122, 1122, 1122, 1137, 1142, 1142, 1142, 1142, 1152, 1152, 1152, 1152, 1174, 1174, 1182, 1182, 1182, 1187, 1187, 1187, 1187, 1227, 1227, 1227, 1227, 1238, 1238, 1264], "ogerpon_v2": [1, 1, 1, 3, 6, 7, 7, 7, 16, 16, 16, 16, 18, 18, 112, 112, 112, 112, 117, 117, 344, 344, 344, 344, 345, 345, 345, 345, 414, 414, 1086, 1086, 1086, 1086, 1120, 1147, 1147, 1147, 1147, 1152, 1152, 1152, 1152, 1159, 1198, 1198, 1198, 1198, 1210, 1210, 1210, 1210, 1227, 1227, 1227, 1227, 1236, 1236, 1236, 1236], "ogerpon_v3": [6, 6, 6, 6, 6, 6, 6, 6, 6, 7, 12, 16, 16, 16, 16, 112, 116, 116, 116, 116, 117, 675, 675, 676, 676, 676, 1051, 1051, 1052, 1052, 1097, 1097, 1097, 1122, 1137, 1142, 1142, 1142, 1142, 1152, 1152, 1152, 1152, 1174, 1174, 1182, 1182, 1187, 1187, 1213, 1213, 1227, 1227, 1227, 1227, 1238, 1238, 1256, 1256, 1256], "archaludon": [8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 57, 169, 169, 169, 169, 190, 190, 190, 190, 666, 666, 666, 666, 1097, 1097, 1097, 1121, 1121, 1121, 1121, 1122, 1122, 1122, 1122, 1147, 1147, 1147, 1147, 1152, 1152, 1152, 1152, 1159, 1182, 1182, 1182, 1182, 1185, 1185, 1185, 1185, 1227, 1227, 1227, 1227, 1244, 1244, 1244, 1244], "starmie": [3, 3, 3, 3, 3, 3, 3, 3, 3, 17, 17, 17, 17, 666, 666, 666, 666, 1030, 1030, 1030, 1031, 1031, 1031, 1086, 1086, 1086, 1086, 1097, 1097, 1120, 1120, 1120, 1120, 1121, 1122, 1122, 1122, 1122, 1145, 1145, 1145, 1145, 1159, 1182, 1189, 1189, 1189, 1189, 1223, 1223, 1225, 1225, 1227, 1227, 1227, 1227, 1229, 1229, 1229, 1229], "garchomp": [6, 6, 6, 6, 6, 20, 20, 20, 20, 341, 341, 341, 341, 342, 342, 342, 379, 379, 379, 379, 380, 380, 380, 380, 381, 381, 381, 387, 387, 1080, 1086, 1086, 1086, 1086, 1097, 1097, 1142, 1142, 1142, 1142, 1152, 1152, 1152, 1152, 1173, 1173, 1173, 1182, 1182, 1197, 1203, 1225, 1225, 1225, 1227, 1227, 1227, 1227, 1261, 1261], "dragapult_lumen": [2, 2, 2, 2, 5, 5, 5, 7, 112, 119, 119, 119, 119, 120, 120, 120, 120, 121, 121, 121, 131, 131, 132, 132, 133, 140, 235, 791, 1071, 1080, 1086, 1086, 1086, 1086, 1097, 1097, 1120, 1120, 1120, 1121, 1121, 1121, 1121, 1152, 1152, 1152, 1152, 1182, 1182, 1182, 1198, 1198, 1198, 1227, 1227, 1227, 1227, 1231, 1256, 1256], "dragapult_bigbug": [2, 2, 2, 2, 5, 5, 5, 5, 7, 7, 112, 112, 119, 119, 119, 119, 120, 120, 120, 120, 121, 121, 121, 140, 235, 235, 1071, 1080, 1086, 1086, 1086, 1086, 1097, 1097, 1097, 1120, 1120, 1121, 1121, 1121, 1121, 1152, 1152, 1152, 1152, 1182, 1182, 1182, 1197, 1198, 1198, 1198, 1213, 1227, 1227, 1227, 1227, 1231, 1256, 1256], "mewtwo_v1": [1, 1, 1, 1, 1, 1, 1, 1, 1, 15, 15, 15, 15, 400, 400, 400, 400, 401, 401, 401, 401, 414, 414, 431, 431, 434, 434, 1094, 1094, 1094, 1116, 1121, 1134, 1134, 1134, 1134, 1152, 1152, 1152, 1152, 1159, 1175, 1216, 1216, 1216, 1216, 1217, 1218, 1218, 1218, 1220, 1220, 1220, 1220, 1227, 1227, 1227, 1257, 1257, 1257], "mewtwo_v2": [1, 1, 1, 1, 1, 1, 1, 1, 1, 15, 15, 15, 15, 400, 400, 400, 400, 401, 401, 401, 401, 414, 414, 431, 431, 434, 434, 1094, 1094, 1094, 1121, 1134, 1134, 1134, 1134, 1152, 1152, 1152, 1152, 1159, 1175, 1216, 1216, 1216, 1216, 1217, 1217, 1218, 1218, 1218, 1220, 1220, 1220, 1220, 1227, 1227, 1227, 1257, 1257, 1257], "mewtwo_v3": [1, 1, 1, 1, 1, 1, 1, 1, 1, 15, 15, 15, 15, 400, 400, 400, 400, 401, 401, 401, 401, 414, 414, 431, 431, 434, 434, 1094, 1094, 1094, 1121, 1134, 1134, 1134, 1134, 1152, 1152, 1152, 1152, 1159, 1175, 1175, 1216, 1216, 1216, 1216, 1217, 1218, 1218, 1218, 1220, 1220, 1220, 1220, 1227, 1227, 1227, 1257, 1257, 1257], "lucario_v1": [6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 20, 20, 20, 675, 675, 675, 676, 676, 676, 677, 677, 677, 677, 678, 678, 678, 678, 1102, 1102, 1102, 1102, 1123, 1123, 1123, 1141, 1141, 1141, 1141, 1142, 1142, 1142, 1142, 1152, 1152, 1152, 1152, 1159, 1182, 1182, 1192, 1192, 1192, 1197, 1197, 1227, 1227, 1227, 1227, 1229, 1229], "lucario_v2": [6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 117, 673, 674, 675, 675, 676, 676, 676, 677, 677, 677, 677, 678, 678, 678, 678, 1102, 1102, 1102, 1102, 1137, 1141, 1141, 1141, 1141, 1142, 1142, 1142, 1142, 1152, 1152, 1152, 1152, 1159, 1182, 1197, 1213, 1213, 1213, 1227, 1227, 1227, 1227, 1229, 1252], "crustle_v1": [11, 11, 11, 11, 20, 20, 20, 20, 58, 58, 58, 58, 344, 344, 344, 344, 345, 345, 345, 345, 607, 1086, 1086, 1086, 1086, 1121, 1122, 1122, 1122, 1122, 1123, 1123, 1123, 1123, 1142, 1142, 1142, 1142, 1147, 1152, 1152, 1152, 1152, 1182, 1182, 1182, 1182, 1185, 1185, 1185, 1185, 1194, 1194, 1197, 1197, 1197, 1197, 1204, 1204, 1247], "snorlax": [11, 11, 11, 11, 19, 19, 19, 19, 304, 304, 311, 311, 311, 878, 878, 878, 878, 879, 879, 879, 879, 1092, 1097, 1115, 1115, 1115, 1115, 1122, 1122, 1122, 1122, 1134, 1134, 1134, 1134, 1152, 1152, 1171, 1171, 1171, 1171, 1182, 1182, 1197, 1197, 1219, 1219, 1219, 1219, 1225, 1225, 1225, 1227, 1227, 1227, 1227, 1255, 1255, 1255, 1255], "ursaluna": [6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 16, 16, 16, 16, 116, 116, 116, 135, 675, 675, 676, 676, 676, 676, 1051, 1051, 1052, 1052, 1097, 1097, 1097, 1142, 1142, 1142, 1142, 1152, 1152, 1152, 1152, 1174, 1174, 1182, 1182, 1182, 1194, 1194, 1197, 1213, 1213, 1227, 1227, 1227, 1227, 1238, 1238, 1238, 1247, 1264, 1264, 1264]}
OPP_CKPT = {s: os.path.join(ASSET_DIR, "bc_models_v5_final", s + ".pth")
            for s in OPP_QUOTA if s != "garchomp_self"}
# overrides: two opponent slots use their STRONGER crossplay-trained checkpoints
# instead of their plain BC clones. The learner (shaymin_v1) still resumes from
# ITS OWN BC weights via RESUME_WEIGHTS, unaffected by these -- they only change
# what the OPPONENT side plays. Every other slot keeps its normal BC path.
# (crossplay-hardened overrides dropped -- they were old-decoder checkpoints,
# incompatible with the v5 decoder; every opponent slot now uses its fresh
# bc_models_v5_final/ BC checkpoint uniformly)
CROSSPLAY_GAMES = sum(OPP_QUOTA.values())

# ── v10: trainable opponents + self-snapshot pool ───────────────────────────
# OPP_TRAIN_DIR holds the WRITABLE opponent copies. bc_models_v5_final/ is
# read-only source material and is never modified -- eval scripts and the
# frozen-yardstick evaluation both depend on it staying pristine.
OPP_TRAIN_DIR = os.path.join(OUT_DIR, "opp_models")
SNAP_DIR      = os.path.join(OUT_DIR, "pool")

TRAIN_OPPONENTS = bool(int(os.environ.get("TRAIN_OPPONENTS", "1")))
OPP_TRAIN_EVERY = int(os.environ.get("OPP_TRAIN_EVERY", 5))
OPP_LR          = float(os.environ.get("OPP_LR", 5e-5))
# Skip an opponent's update if its buffer is thinner than this. The garchomp BC
# slot (quota 10) yields ~10*5*66 ~ 3300 samples per window, so this only fires
# on genuinely starved slots rather than silently skipping normal ones.
OPP_MIN_SAMPLES = int(os.environ.get("OPP_MIN_SAMPLES", 1500))
# Hard cap on buffered samples per opponent, so a stall in the update schedule
# cannot grow the main process without bound on a 16 GB laptop.
OPP_BUFFER_MAX  = int(os.environ.get("OPP_BUFFER_MAX", 12000))

SNAP_EVERY = int(os.environ.get("SNAP_EVERY", 100))
SNAP_GAMES = int(os.environ.get("SNAP_GAMES", 30))

# v11: SELF_PLAY_ONLY=1 collapses the inherited 27-deck CROSSPLAY pool down to
# pure mirror self-play -- the learner against a frozen copy of ITSELF, both
# sides piloting PILOT_DECK (grimmsnarl_v3). v10 was built as a crossplay
# trainer, so without this flag the 338-slot plan is 308 games vs 26 BC decks
# and only 30 vs self.
#
# Opponent training is forced OFF here: there are no opponent models left to
# train, and leaving TRAIN_OPPONENTS on would spend time buffering samples for
# slugs that never get played.
#
# Set SNAP_EVERY=0 as well for a STRICT mirror. Left non-zero, the snapshot
# pool still adds frozen past selves at SNAP_GAMES each -- which is still
# self-play, just against older versions rather than the current one.
SELF_PLAY_ONLY = bool(int(os.environ.get("SELF_PLAY_ONLY", "0")))
if SELF_PLAY_ONLY:
    OPP_QUOTA = {"garchomp_self": CROSSPLAY_GAMES}
    TRAIN_OPPONENTS = False
    print(f"v11: SELF_PLAY_ONLY -- pure mirror self-play on PILOT_DECK, "
          f"{CROSSPLAY_GAMES} plan slots, opponent training DISABLED", flush=True)

def is_snap(slug):
    return slug.startswith("snap_")

def snap_path(slug):
    return os.path.join(SNAP_DIR, slug + ".pth")

def opp_ckpt_path(slug, version=0):
    """Where a worker reads this opponent's weights for a GIVEN version.

    RACE FIX. Opponent updates run in the main process while workers are already
    collecting the next round, so an in-place overwrite of <slug>.pth can be read
    half-written by a worker -- torch.load then dies with
    "PytorchStreamReader failed reading zip archive: failed finding central
    directory". Each update therefore writes a NEW file, <slug>.v{N}.pth, and the
    version handed to the worker selects it. A file being read is never the file
    being written. _opp_train_due prunes v{N-2} once nothing can still want it."""
    if is_snap(slug):
        return snap_path(slug)
    if version > 0:
        p = os.path.join(OPP_TRAIN_DIR, f"{slug}.v{version}.pth")
        if os.path.exists(p):
            return p
    p0 = os.path.join(OPP_TRAIN_DIR, slug + ".pth")
    return p0 if os.path.exists(p0) else OPP_CKPT[slug]


def _atomic_save(obj, path):
    """torch.save to a temp file then rename. os.replace is atomic, so a reader
    sees either the whole old file or the whole new one -- never a partial. Also
    means a crash mid-save cannot leave a corrupt checkpoint behind."""
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)

def opp_deck_for(slug):
    """Snapshots are frozen copies of the learner, so they pilot PILOT_DECK."""
    return PILOT_DECK if is_snap(slug) else OPP_DECKS[slug]

def list_snapshots():
    if not os.path.isdir(SNAP_DIR):
        return []
    out = []
    for f in os.listdir(SNAP_DIR):
        if f.startswith("snap_") and f.endswith(".pth"):
            out.append(f[:-4])
    # numeric order by round, so the plan is stable across restarts
    return sorted(out, key=lambda s: int(s.split("_r")[-1]))


def build_round_plan(seed=None, snaps=()):
    """One entry per game: which opponent slug that game is played against.
    Games for the same opponent are CONTIGUOUS (only the order of opponents is
    shuffled) so each worker touches only 2-3 distinct clones per round and the
    bounded cache below never thrashes.
    v10: `snaps` appends the frozen self-snapshot pool at SNAP_GAMES each."""
    rng = random.Random(seed)
    quota = dict(OPP_QUOTA)
    for s in snaps:
        quota[s] = SNAP_GAMES
    slugs = list(quota.keys())
    rng.shuffle(slugs)
    plan = []
    for slug in slugs:
        plan.extend([slug] * quota[slug])
    return plan

XP_CACHE_MAX = int(os.environ.get("XP_CACHE_MAX", 3))
_XP_CACHE = {}
_XP_ORDER = []
_XP_VER   = {}
def get_opp(slug, version=0):
    """Load one opponent clone, with a small LRU so worker RAM stays bounded.
    v10: `version` invalidates the cache. Opponents are TRAINED now, so a worker
    that cached a clone on round N would otherwise keep playing stale weights
    forever. main() bumps an opponent's version whenever it writes new weights;
    a mismatch here forces a reload from disk. Snapshots never change version."""
    if slug in _XP_CACHE and _XP_VER.get(slug) == version:
        return _XP_CACHE[slug]
    while len(_XP_ORDER) >= XP_CACHE_MAX:
        _ev = _XP_ORDER.pop(0)
        _XP_CACHE.pop(_ev, None); _XP_VER.pop(_ev, None)
    sd = _load_weights(opp_ckpt_path(slug, version), map_location="cpu")
    om = MyModel(D_MODEL, NUM_HEADS, D_FEEDFORWARD, NUM_LAYERS_ENCODER, NUM_LAYERS_DECODER,
                 policy_logit_scale=5.0)  # every opponent stays scale=5
    # tolerant: BC checkpoints still carry the v7-era encoder_fc keys and lack
    # value_token/value_head/self_attn. A snapshot or an already-trained opponent
    # copy is a full v10 state dict and loads every key.
    _load_compatible(om, sd)
    om.eval()
    if slug in _XP_ORDER:
        _XP_ORDER.remove(slug)
    _XP_CACHE[slug] = om; _XP_VER[slug] = version; _XP_ORDER.append(slug)
    return _XP_CACHE[slug]
# ===========================================================================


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
# ── target-STATE region (matches bc_common.py exactly) ────────────────────────
# ATTACH/EVOLVE/ABILITY board targets are tagged by the target Pokemon's
# FUNCTIONAL STATE (active/bench role + remaining HP + damage + attached
# energy/tool multiset), NOT its arbitrary bench slot. Two targets merge into
# one decoder word iff genuinely interchangeable; any state difference keeps
# them distinct. Layout relative to STATE_OFFSET:
#   +0 active | +1 bench | +2 hp/400 | +3 damage/400
#   +4 .. +4+card_count-1 : attachment fingerprint (each attached energy/tool
#        card id -> +1 at (+4 + card_id), summed => exact multiset)
STATE_OFFSET = decoder_size
STATE_ACTIVE = 0
STATE_BENCH  = 1
STATE_HP     = 2
STATE_DMG    = 3
STATE_ATTACH = 4
decoder_size = STATE_OFFSET + STATE_ATTACH + card_count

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
# v11 F1: a STATIC_W-wide block carrying the PLAYED card's static features.
# Appended at the END of the decoder vocabulary so every pre-v11 index keeps
# its exact meaning and an old checkpoint stays bit-exact once _pad_bags
# zero-fills the new rows. Declared here because STATIC_W is defined after
# decoder_size upstream.
PLAY_STATIC_OFFSET = decoder_size
decoder_size = PLAY_STATIC_OFFSET + STATIC_W
def _build_static_feats():
    feats = {}
    for c in all_card:
        # v11 F1: the `if c.cardType != 0: continue` guard is GONE. It left all
        # 211 Item/Supporter/Tool/Energy cards with an EMPTY entry, so playing
        # Boss's Orders was the single number decoder_card_offset+1182 -- no
        # cardType, no class, nothing shared with any other Supporter. Measured:
        # corr(in-deck count, policy score) = +0.407, and unseen Supporters
        # spread 4.99 logits apart on identical boards (Explorer's Guidance,
        # never in any deck, outscored every card actually played).
        # For a trainer nearly every field below is None so put() skips it; what
        # survives is offsets 0-6, the cardType one-hot -- ONE row shared by every
        # Supporter, which is exactly the transfer that was missing.
        # This does NOT change the encoder: _add_static is only ever called from
        # add_pokemon, always with a Pokemon id.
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

def _emit_target_state(target, obs, area, index, player_index):
    """Emit the functional-state signature of a board target Pokemon (active/
    bench role + remaining HP + damage + attached energy/tool multiset), so two
    interchangeable targets merge and any state difference keeps them distinct.
    Matches bc_common._emit_target_state exactly. Off-board areas emit nothing."""
    if area == AreaType.ACTIVE:
        target.add(STATE_OFFSET + STATE_ACTIVE, 1)
    elif area == AreaType.BENCH:
        target.add(STATE_OFFSET + STATE_BENCH, 1)
    else:
        return
    pk = get_card(obs, area, index, player_index)
    if pk is None:
        return
    hp = getattr(pk, "hp", None) or 0
    # v11 F3: getattr(pk, "damage", ...) was ALWAYS None -- the Pokemon dataclass
    # has no `damage` field (id/serial/hp/maxHp/appearThisTurn/energies/
    # energyCards/tools/preEvolution), so to_dataclass never created one and the
    # default silently swallowed it. Measured: 0 writes to STATE_DMG in 20,000
    # real decoder words. Real damage is maxHp - hp.
    _mhp = getattr(pk, "maxHp", None) or 0
    dmg = max(0, _mhp - hp) if _mhp else 0
    if hp:  target.add(STATE_OFFSET + STATE_HP, hp / 400.0)
    if dmg: target.add(STATE_OFFSET + STATE_DMG, dmg / 400.0)
    for e in (getattr(pk, "energyCards", None) or []):
        eid = getattr(e, "id", None)
        if eid is not None: target.add(STATE_OFFSET + STATE_ATTACH + eid, 1)
    for t in (getattr(pk, "tools", None) or []):
        tid = getattr(t, "id", None)
        if tid is not None: target.add(STATE_OFFSET + STATE_ATTACH + tid, 1)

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
            case OptionType.PLAY:
                _c = ps.hand[o.index]
                decoder_main(target, 0, _c)
                for _off, _val in STATIC_FEATS.get(_c.id, ()):   # v11 F1
                    target.add(PLAY_STATIC_OFFSET + _off, _val)
            case OptionType.ATTACH:
                decoder_main(target, 1, get_card(obs, o.area, o.index, your_index))
                decoder_main(target, 2, get_card(obs, o.inPlayArea, o.inPlayIndex, your_index))
                _emit_target_state(target, obs, o.inPlayArea, o.inPlayIndex, your_index)
            case OptionType.EVOLVE:
                decoder_main(target, 3, get_card(obs, o.area, o.index, your_index))
                decoder_main(target, 4, get_card(obs, o.inPlayArea, o.inPlayIndex, your_index))
                _emit_target_state(target, obs, o.inPlayArea, o.inPlayIndex, your_index)
            case OptionType.ABILITY:
                decoder_main(target, 5, get_card(obs, o.area, o.index, your_index))
                _emit_target_state(target, obs, o.area, o.index, your_index)
            case OptionType.DISCARD: decoder_main(target, 6, get_card(obs, o.area, o.index, your_index))
            case OptionType.RETREAT: decoder_main(target, 7, ps.active[0])
            case OptionType.CARD:
                decoder_card(target, context, get_card(obs, o.area, o.index, o.playerIndex))
                # v11 F2: ATTACH/EVOLVE/ABILITY already describe their target; CARD
                # did not, so two copies of the same card at DIFFERENT hp produced
                # identical words, got deduped into ONE softmax entry, and the model
                # had no probability to move between them. Measured: 20.8% of
                # board-target groups (SWITCH 18.2%, TO_ACTIVE 25.9%) -- e.g. three
                # Pokemon at hp [130, 100, 10] collapsing to a single choice.
                if o.playerIndex is not None:
                    _emit_target_state(target, obs, o.area, o.index, o.playerIndex)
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
            if len(group_actions) >= GROUP_CAP:   # distinct-group cap (matches bc_common)
                continue
            gi = len(group_actions)
            seen[sig] = gi
            group_actions.append([])
            sv.word_start()
            for idx, val in rec.writes:
                sv.add(idx, val)
        group_actions[gi].append(action)
    return sv, group_actions


class DecoderLayer(torch.nn.Module):
    """v9: SELF-attention over the action words, then cross-attention to the board.

    v8 had cross-attention only, so every action was scored in isolation and the
    only place actions ever interacted was the final softmax. Choosing an action
    is inherently relative ("attach energy" is good only if no lethal attack is
    also on the menu), and with GROUP_CAP=128 the menu size varies by ~2 orders of
    magnitude, so near-duplicate actions silently split probability mass. Neither
    is expressible without a routing path between action words. self_attn is that
    path; the FFN below is what turns the routed information into a decision.

    res_scale is a ZERO-INITIALISED gate (ReZero). At init `x + 0*y == x` exactly,
    so the whole layer is bit-for-bit identity to v8 -- which is what lets every
    bc_models_v5_final/ checkpoint warm-start unchanged and keeps the 26 frozen
    crossplay opponents byte-identical to their v8 behaviour. Deliberately NO
    LayerNorm on this residual: LayerNorm(x) != x even with default affine params,
    so a norm here would perturb the warm-started policy at step 0. The gate gets
    a nonzero gradient immediately (dL/ds = dL/dx_out . y) so it lifts off zero
    within a few updates; self_attn's own weights are frozen only until it does.
    Watch it in the round log -- if res_scale stays near 0 the model is telling you
    self-attention is not earning its keep."""
    def __init__(self, d_model, num_heads, d_feedforward):
        super().__init__()
        self.self_attn = torch.nn.MultiheadAttention(d_model, num_heads)
        self.res_scale = torch.nn.Parameter(torch.zeros(1))
        self.attention = torch.nn.MultiheadAttention(d_model, num_heads)
        self.fc1 = torch.nn.Linear(d_model, d_feedforward)
        self.fc2 = torch.nn.Linear(d_feedforward, d_model)
        self.norm1 = torch.nn.LayerNorm(d_model)
        self.norm2 = torch.nn.LayerNorm(d_model)
    def forward(self, x, encoder_out, key_padding_mask=None):
        # key_padding_mask (batch, n_words), True = padded slot. Padded slots are
        # zero-length EmbeddingBag bags (exact zero vectors); masking them as KEYS
        # is what stops a real action word from blending them in. No query row is
        # ever fully masked (every sample has >=1 real action word), so there is no
        # all--inf softmax row and no NaN. Padded QUERY rows do produce garbage,
        # but their logits are MASK_FILL-ed in MyModel.forward and masked_fill
        # passes zero gradient, so they never reach the update.
        # v11 R: CROSS attention now runs FIRST. In v9/v10 the action words
        # self-attended to each other BEFORE ever reading the board, so they
        # compared raw card-id embeddings rather than board-aware ones -- "is this
        # attack good" was answered without looking at the opponent. Now each word
        # reads the board first, THEN the words compare notes. res_scale is still
        # zero-init so the layer is exact identity at step 0, and the BC v5
        # opponents (no self_attn keys at all) are unaffected in either ordering.
        y, _ = self.attention(x, encoder_out, encoder_out, need_weights=False)
        res = self.norm1(x + y)
        y, _ = self.self_attn(res, res, res, need_weights=False,
                              key_padding_mask=key_padding_mask)
        res = res + self.res_scale * y
        y = torch.nn.functional.relu(self.fc1(res))
        y = self.fc2(y)
        return self.norm2(res + y)

POLICY_LOGIT_SCALE = float(os.environ.get("POLICY_LOGIT_SCALE", 5.0))
# Logit written into padded decoder-word slots (see _forward_batch / forward's
# pad_mask). Real logits are tanh-bounded to +-POLICY_LOGIT_SCALE, so this is
# ~1e8 times further down than any real action can reach: exp() of it underflows
# to exactly 0 in the softmax, giving padded slots zero probability. Kept FINITE
# rather than -inf on purpose -- log_softmax subtracts a finite logsumexp, so a
# finite fill stays finite (-inf would propagate and can produce NaN gradients).
MASK_FILL = -1e9
# Value-head output bound, RE-INTRODUCED (ported from garchomp_crossplay3.py).
# This deliberately reverses the earlier "plain linear critic" decision: with the
# milestone schedule summing to 1.0 the max return is about +-2.0, and +-3 keeps
# headroom without wasting tanh resolution. At |return| ~ 2 the transform is in
# its mildly-compressive region (3*tanh(2/3) ~ 1.75), not saturated -- so it is a
# soft squash, not a hard clamp.
# NOTE: main.py must deploy the SAME 3*tanh(x/3) transform or the deployed critic
# will not agree with the trained one.
VALUE_SCALE = float(os.environ.get("VALUE_SCALE", 3.0))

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
    # policy_logit_scale is PER-INSTANCE (not the module-level POLICY_LOGIT_SCALE
    # global) so the learner and its opponents can run different scales in the
    # SAME process -- the mixed-scale crossplay setup (learner=2.5, opponents=5.0)
    # needs this; a single shared global can't represent two different clamps
    # at once. Defaults to POLICY_LOGIT_SCALE so any call site that doesn't pass
    # it explicitly keeps the old single-scale behavior.
    def __init__(self, d_model, num_heads, d_feedforward, num_layers_encoder, num_layers_decoder,
                 policy_logit_scale=None):
        super().__init__()
        self.d_model = d_model
        self._pls = POLICY_LOGIT_SCALE if policy_logit_scale is None else policy_logit_scale
        self.encoder_bag = torch.nn.EmbeddingBag(encoder_size, d_model, mode="sum")
        enc = torch.nn.TransformerEncoderLayer(d_model, num_heads, d_feedforward, 0)
        self.encoder = torch.nn.TransformerEncoder(enc, num_layers_encoder, enable_nested_tensor=False)
        # 2-layer MLP value head (replaces the single Linear + uniform token-average).
        # The head can now form NONLINEAR combinations ("winning AND unanswerable")
        # instead of a plain weighted sum of per-token scores. ~16k params.
        self.value_head = torch.nn.Sequential(
            torch.nn.Linear(d_model, d_model),
            torch.nn.ReLU(),
            torch.nn.Linear(d_model, 1),
        )
        torch.nn.init.zeros_(self.value_head[-1].weight)   # start value == 0 everywhere so a
        torch.nn.init.zeros_(self.value_head[-1].bias)     # warm-started trunk isn't shocked by a random critic
        # Learned [VALUE] token: a 25th encoder token that ATTENDS over the 24 board
        # tokens (learned focus, not a uniform mean) and feeds the value head. An
        # attention mask in forward() makes it a pure SINK -- board tokens cannot
        # attend to it and the policy decoder never sees it -- so the policy's
        # forward pass is byte-identical to the no-token model. Only the inherent,
        # VALUE_COEF-managed gradient coupling through the shared trunk remains.
        self.value_token = torch.nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.decoder_bag = torch.nn.EmbeddingBag(decoder_size, d_model, mode="sum")
        self.decoder = torch.nn.ModuleList(DecoderLayer(d_model, num_heads, d_feedforward) for _ in range(num_layers_decoder))
        self.decoder_fc = torch.nn.Linear(d_model, 1)
    def forward(self, ie, ve, oe, idc, vdc, odc, pad_mask=None):
        v = self.encoder_bag(ie, oe, ve).reshape(-1, num_words_encoder, self.d_model).transpose(0, 1)
        batch = v.size(1)
        # append the learned [VALUE] token -> 25 tokens (board 0..23, VALUE at 24)
        v = torch.cat([v, self.value_token.expand(1, batch, self.d_model)], dim=0)
        # attention mask (True = blocked): board tokens 0..23 may NOT attend to the
        # VALUE token (column 24); the VALUE token attends to everything. This makes
        # VALUE a pure sink, so the 24 board tokens come out exactly as they would
        # without it and the policy is unaffected in the forward pass.
        S = num_words_encoder + 1
        amask = torch.zeros(S, S, dtype=torch.bool, device=v.device)
        amask[:num_words_encoder, num_words_encoder] = True
        enc = self.encoder(v, mask=amask)                  # (25, batch, d_model)
        # value reads the FOCUSED [VALUE] token; policy reads ONLY the 24 board tokens
        value = VALUE_SCALE * torch.tanh(self.value_head(enc[num_words_encoder]) / VALUE_SCALE)
        enc_board = enc[:num_words_encoder]
        p = self.decoder_bag(idc, odc, vdc).reshape(batch, -1, self.d_model).transpose(0, 1)
        for layer in self.decoder:
            p = layer(p, enc_board, key_padding_mask=pad_mask)
        p = self._pls * torch.tanh(self.decoder_fc(p).transpose(0, 1).view(batch, -1) / self._pls)
        # pad_mask (batch, n_words) marks decoder-word slots that exist only so a
        # MIXED-LENGTH minibatch could be stacked into one rectangular tensor --
        # see _forward_batch. CHANGED IN v9 -- do not restore the old wording.
        # v8 justified this by "the decoder never attends word-to-word", which is
        # NO LONGER TRUE: DecoderLayer now has self-attention. Safety now rests on
        # (1) pad_mask being passed into that self-attention as key_padding_mask
        # below, which zeroes padded slots as attention KEYS; (2) `value` being
        # read off the encoder's [VALUE] token alone, never the decoder, so the
        # critic is untouched by padding; (3) MASK_FILL removing padded slots from
        # the softmax here. Dropping (1) would silently make a real action's logit
        # depend on which other samples happened to share its minibatch.
        if pad_mask is not None:
            p = p.masked_fill(pad_mask, MASK_FILL)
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
LOG_DIR    = os.environ.get("LOG_DIR", os.path.join(_BASE_DIR, "logs", "replay"))
DETAIL_DIR = os.environ.get("DETAIL_DIR", os.path.join(_BASE_DIR, "logs", "detail"))
VIS_DIR    = os.environ.get("VIS_DIR", os.path.join(_BASE_DIR, "logs", "vis"))
VIS_GAMES  = int(os.environ.get("VIS_GAMES", "10"))
if LOG_GAMES:
    os.makedirs(LOG_DIR, exist_ok=True)
_game_counter = 0

_END_REASON = {1: "prizes", 2: "deckout", 3: "no_active", 4: "card_effect"}

WIN_REWARD  = float(os.environ.get("WIN_REWARD", 1.0))
LOSS_REWARD = float(os.environ.get("LOSS_REWARD", -1.0))
GAMMA      = float(os.environ.get("GAMMA", 0.995))
TD_LAMBDA  = float(os.environ.get("TD_LAMBDA", 0.95))  # GAE(lambda) blend for the value-loss target
N_PRIZES   = 6

# ── Reward system: 2 terms ──────────────────────────────────────────────────
# 1. Win/loss: WIN_REWARD/LOSS_REWARD above, terminal.
# 2. Prize milestones (direct, one-time): taking your Nth prize this game pays
#    PRIZE_MILESTONES[N-1], credited to the decision that caused the drop. The
#    opponent taking a prize costs the same amount (mirror penalty), so the
#    shaping is exactly zero-sum.
#
# The schedule SUMS TO 1.00, deliberately matching |WIN_REWARD|. Prizes taken
# are the win condition sampled more finely -- not a proxy for it -- so this is
# the one dense signal that doesn't distort optimal play. Keeping the total at
# parity with the terminal reward means shaping can never outrank the game
# result: no sequence of prize bonuses can make a loss score above a win.
PRIZE_MILESTONES = [float(x) for x in os.environ.get(
    "PRIZE_MILESTONES", "0.06,0.09,0.13,0.17,0.23,0.32").split(",")]
assert len(PRIZE_MILESTONES) == N_PRIZES, f"PRIZE_MILESTONES needs {N_PRIZES} comma-separated values"

DIAG_KEYS = ("prize_bonus_sum", "opp_prize_penalty_sum")

def _empty_diag():
    return {k: 0.0 for k in DIAG_KEYS}

# Resolved BEFORE IS_RESUME/LR/ENTROPY_COEF are read, because IS_RESUME must
# reflect whether a checkpoint was ACTUALLY found -- not just whether the
# RESUME_WEIGHTS env var happened to be set. If those two disagree, a run can
# silently resume from a checkpoint while using the fresh-run LR/entropy
# schedule meant for training from scratch.
_resume_name    = os.environ.get(
    "RESUME_WEIGHTS", os.path.join(_BASE_DIR, "bc_models_v11", "grimmsnarl_v3.pth"))
RESUME_WEIGHTS  = _find_weights(_resume_name) if _resume_name else None

IS_RESUME = RESUME_WEIGHTS is not None
LR                   = float(os.environ.get("LR", 1e-4))
LR_FINAL             = float(os.environ.get("LR_FINAL", 5e-5))
# 0 = decay starts immediately and ramps linearly across the WHOLE session,
# reaching LR_FINAL exactly at MAX_HOURS. NOTE: a value of exactly 1 here makes
# _decay_window (below) exactly 0, which trips its "<=0" fallback and pins
# lr_now to LR_FINAL from round 0 onward -- i.e. "decay never starts" reads as
# "already fully decayed", the opposite of what the name suggests. Keep this
# below 1 unless that fallback behavior is specifically what's wanted.
LR_DECAY_START_FRAC  = float(os.environ.get("LR_DECAY_START_FRAC", 0.1))
GRAD_CLIP        = 1.0
# v10: the round's game count normally comes from the PLAN length, which grows as
# self-snapshots join the pool. GAMES_PER_ROUND is therefore only honoured when
# it is set EXPLICITLY -- otherwise a stale default would silently pin the round
# size and the snapshot pool would never actually be played.
_GPR_ENV         = os.environ.get("GAMES_PER_ROUND")
GAMES_PER_ROUND  = int(_GPR_ENV) if _GPR_ENV else CROSSPLAY_GAMES
GAMES_PER_ROUND_EXPLICIT = _GPR_ENV is not None
MAX_HOURS        = float(os.environ.get("MAX_HOURS", 10.0))
# v11: hard round cap so "100 rounds" is exact. 0 = unlimited (v10 behaviour:
# time-based stop only). NOTE the LR and entropy schedules still anneal against
# MAX_HOURS, not against MAX_ROUNDS -- if the run finishes well before MAX_HOURS
# the anneal is only partly complete, which for a short probe run is fine but
# means entropy stays near ENTROPY_COEF rather than reaching ENTROPY_COEF_FINAL.
MAX_ROUNDS       = int(os.environ.get("MAX_ROUNDS", 0))
CHECKPOINT_EVERY = int(os.environ.get("CHECKPOINT_EVERY", 5))
CKPT_EVAL_EVERY  = int(os.environ.get("CKPT_EVAL_EVERY", 50))
EVAL_GAMES       = int(os.environ.get("EVAL_GAMES", 500))
CKPT_EVAL_GAMES  = int(os.environ.get("CKPT_EVAL_GAMES", 500))
EVAL_MAX_TURNS     = int(os.environ.get("EVAL_MAX_TURNS", 250))
EVAL_MAX_DECISIONS = int(os.environ.get("EVAL_MAX_DECISIONS", 2000))
TRAIN_MAX_TURNS    = int(os.environ.get("TRAIN_MAX_TURNS", 250))
PLAYOFF_GAMES    = int(os.environ.get("PLAYOFF_GAMES", 500))
FINAL_EVAL       = bool(int(os.environ.get("FINAL_EVAL", "1")))
PPO_EPOCHS       = int(os.environ.get("PPO_EPOCHS",   2))   # v10: was 4
CLIP_EPS         = float(os.environ.get("CLIP_EPS",   0.2))
VALUE_COEF       = float(os.environ.get("VALUE_COEF", 1.0))
ENTROPY_COEF     = float(os.environ.get("ENTROPY_COEF", 0.01))
ENTROPY_COEF_FINAL = float(os.environ.get("ENTROPY_COEF_FINAL", 0.001))
MINIBATCH_SIZE   = int(os.environ.get("MINIBATCH_SIZE", 2048))
N_WORKERS           = int(os.environ.get("N_WORKERS", 10))
LOG_GAMES_PER_ROUND = int(os.environ.get("LOG_GAMES_PER_ROUND", 0))
DETAIL_GAMES        = int(os.environ.get("DETAIL_GAMES", 10))

# LR/entropy decay is a single 0..1 progress fraction (_decay_frac below) that
# both curves are derived from. Persisted the same way as TrueSkill state so a
# NEW session's clock (elapsed=0 again) doesn't silently re-inflate entropy/lr
# back to their session-start values -- it resumes the anneal from wherever
# the last session actually left off, then keeps climbing from there.
ANNEAL_STATE_NAME = "shxp_anneal.json"
OPT_STATE_NAME    = "shxp_optimizer.pt"   # Adam moment state, persisted across resumes


def _load_anneal_state():
    # SCOPED to OUT_DIR on purpose. The old code used the unscoped _find(), which
    # globs the whole cwd tree for this filename -- so a DIFFERENT run's leftover
    # anneal file could silently be picked up and clobber this run's LR/entropy
    # schedule. Only this run's own OUT_DIR is consulted now.
    p = os.path.join(OUT_DIR, ANNEAL_STATE_NAME)
    if not os.path.exists(p):
        p = None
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
# y-axis scale instead of being squashed by the other two.
# ============================================================================
METRICS_LOG_NAME = "shxp_metrics.csv"
PLOT_EVERY = int(os.environ.get("PLOT_EVERY", 1))


def _load_metrics_history():
    # SCOPED to OUT_DIR (see _load_anneal_state) -- never adopt another run's curve.
    p = os.path.join(OUT_DIR, METRICS_LOG_NAME)
    if not os.path.exists(p):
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
                # .get() with a 0.0 fallback: a CSV from before grad_norm/update_step
                # were added won't have these columns -- resume shouldn't crash on it.
                "grad_norm":    float(row.get("grad_norm") or 0.0),
                "update_step":  float(row.get("update_step") or 0.0),
                # same .get() fallback: a CSV written before explained_var existed
                # has no such column, and resuming onto it must not crash.
                "explained_var": float(row.get("explained_var") or 0.0),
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
import itertools as _itertools
ENUM_CAP = int(os.environ.get("ENUM_CAP", 1024))
GROUP_CAP = int(os.environ.get("GROUP_CAP", 128))   # distinct decoder groups cap (matches bc_common)
def enumerate_actions(obs):
    # Matches bc_common.enumerate_actions: every size from minCount..maxCount
    # (fixes variable-size selections + the empty/"pass" action), up to ENUM_CAP
    # raw combos (fixes the old silent 64-combo truncation).
    n = len(obs.select.option)
    maxc = min(int(obs.select.maxCount), n)
    minc = getattr(obs.select, "minCount", None)
    minc = maxc if minc is None else max(0, min(int(minc), maxc))
    actions = []
    for size in range(minc, maxc + 1):
        if size == 0:
            actions.append([])
        else:
            for combo in _itertools.combinations(range(n), size):
                actions.append(list(combo))
                if len(actions) >= ENUM_CAP:
                    return actions
        if len(actions) >= ENUM_CAP:
            return actions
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
    # NOTE: the old `phi` potential-shaping slot is deliberately NOT restored. It
    # was initialised to 0.0 and never written anywhere, so the term it fed
    # (phi_next - phi) was identically zero -- and as written it was also missing
    # the GAMMA factor that potential-based shaping requires to stay
    # policy-invariant. Dead and wrong; `cost` alone carries the shaping.
    __slots__ = ("sv_enc", "sv_dec", "action", "cost", "ret", "val", "log_prob_old")
    def __init__(self, sv_enc, sv_dec, action, log_prob_old=0.0, val=0.0):
        self.sv_enc = sv_enc; self.sv_dec = sv_dec; self.action = action
        self.cost = 0.0; self.ret = 0.0; self.val = val; self.log_prob_old = log_prob_old


def reinforce_agent(obs_dict, your_deck, model, greedy=False, obs_obj=None):
    obs = obs_obj if obs_obj is not None else to_observation_class(obs_dict)
    actions = enumerate_actions(obs)
    sv_enc = get_encoder_input(obs, your_deck)
    sv_dec, group_actions = get_decoder_input(obs, actions)
    with torch.no_grad():
        scores, value = policy_scores(sv_enc, sv_dec, model)
        probs = torch.softmax(scores, dim=0)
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


def _credit_prize_deltas(side, my_rem, opp_rem, samples, my_rem_prev, opp_rem_prev, diag):
    """Diff this side's prize counts against its last checkpoint and credit the
    most recent recorded decision for every milestone crossed since. Shared by
    the per-decision path and the end-of-game reconciliation so both apply the
    identical rule."""
    prev = my_rem_prev[side]
    if prev is not None and my_rem < prev and samples[side]:
        # one call can cross several milestones (a multi-prize KO drops the
        # count by >1); each prize crossed pays its own milestone.
        for taken in range(N_PRIZES - prev + 1, N_PRIZES - my_rem + 1):
            bonus = PRIZE_MILESTONES[taken - 1]
            samples[side][-1].cost += bonus
            diag["prize_bonus_sum"] += bonus
    my_rem_prev[side] = my_rem
    # mirror penalty: every prize THEY take costs us the same milestone value,
    # which is the only defensive signal in the reward (in crossplay just one
    # side collects samples, so without this there is no cost to being KO'd).
    oprev = opp_rem_prev[side]
    if oprev is not None and opp_rem < oprev and samples[side]:
        for taken in range(N_PRIZES - oprev + 1, N_PRIZES - opp_rem + 1):
            pen = PRIZE_MILESTONES[taken - 1]
            samples[side][-1].cost -= pen
            diag["opp_prize_penalty_sum"] -= pen
    opp_rem_prev[side] = opp_rem


# ============================================================================
# Self-play game -> PPO returns (win/loss + zero-sum prize shaping, gamma=0.995)
# ============================================================================
def play_one_game(model, sample_list, log=False, game_id=None,
                  detail="lite", log_dir=None, opp_model=None, learner_side=None,
                  opp_deck=None, opp_sample_list=None):
    global _game_counter
    # per-side decks: learner always pilots PILOT_DECK, opponent its own list
    _ls = 0 if learner_side is None else learner_side
    _deck_for = {_ls: PILOT_DECK, 1 - _ls: (opp_deck if opp_deck is not None else PILOT_DECK)}
    obs, start = battle_start(_deck_for[0], _deck_for[1])
    if start.errorPlayer >= 0:
        # M7 FIX: the cg battle is a process-global singleton. Returning without
        # finishing left the failed battle un-finalised for this worker, which
        # every other call site correctly avoids.
        battle_finish()
        return None, _empty_diag()
    samples = [[], []]
    steps = [] if log else None
    known_hand = {0: None, 1: None}
    revealed_prizes = {0: [], 1: []}
    diag = _empty_diag()
    # v10: the opponent side's prize shaping is credited into a THROWAWAY diag so
    # the logged prize_bonus_sum / opp_prize_penalty_sum keep their v9 meaning
    # ("shaping applied to the learner"). The shaping is zero-sum, so pooling both
    # sides into one diag would make it read ~0 and hide a real imbalance.
    _diag_scratch = _empty_diag()
    def _diag_for(sd):
        if learner_side is None or sd == learner_side:
            return diag
        return _diag_scratch
    # own/opp remaining-prize counts as of this side's last checkpoint;
    # None = not yet baselined (first look sets it and pays nothing).
    _my_rem_prev = [None, None]
    _opp_rem_prev = [None, None]

    n_dec = 0
    while (obs["current"]["result"] < 0
           and obs["current"]["turn"] <= TRAIN_MAX_TURNS
           and n_dec < EVAL_MAX_DECISIONS):
        side = obs["current"]["yourIndex"]
        is_opp = opp_model is not None and side != learner_side
        actor = opp_model if is_opp else model
        obs_cls = to_observation_class(obs)
        selected, s = reinforce_agent(obs, _deck_for[side], actor, obs_obj=obs_cls)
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
        # v10: when opp_sample_list is given, the OPPONENT side stores samples too.
        # reinforce_agent already computed that side's log_prob_old and val using
        # the OPPONENT's own model (`actor`), so those samples are PPO-correct as
        # they stand -- v9 simply discarded them.
        if (not is_opp) or (opp_sample_list is not None):
            my_rem = len(obs["current"]["players"][side]["prize"])
            opp_rem = len(obs["current"]["players"][1 - side]["prize"])
            _credit_prize_deltas(side, my_rem, opp_rem, samples,
                                  _my_rem_prev, _opp_rem_prev, _diag_for(side))
            samples[side].append(s)
        obs = battle_select(selected)
        n_dec += 1
    battle_finish()

    # END-OF-GAME RECONCILIATION. The in-loop credit above only ever lands on
    # samples[side][-1] the NEXT time that side acts. Taking your 6th prize ENDS
    # the game, so without this pass the decisive prize -- PRIZE_MILESTONES[5],
    # the largest of the six -- never pays, in either direction. Re-run the same
    # diff once against the final counts; it is a no-op for any side that
    # already got another decision after its last prize swing.
    for _side in range(2):
        if not samples[_side]:
            continue
        _fin_my = len(obs["current"]["players"][_side]["prize"])
        _fin_opp = len(obs["current"]["players"][1 - _side]["prize"])
        _credit_prize_deltas(_side, _fin_my, _fin_opp, samples,
                              _my_rem_prev, _opp_rem_prev, _diag_for(_side))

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
        # v9 TRUNCATION FIX. v8 always used v_next=0 on the last step, which
        # asserts "nothing follows this state". True for a real terminal; FALSE
        # when the loop exited on TRAIN_MAX_TURNS / EVAL_MAX_DECISIONS, where the
        # game genuinely continues and `res` above was FABRICATED from the prize
        # count. v8 therefore injected both a fake reward and a fake terminal
        # value. On truncation we now bootstrap off the critic instead and skip
        # the fabricated win/loss entirely -- standard time-limit handling.
        gae = 0.0
        for t in reversed(range(T)):
            r_t = seq[t].cost                    # prize shaping (zero-sum)
            if t == T - 1:
                if capped:
                    v_next = seq[t].val          # bootstrap; no fabricated terminal
                else:
                    r_t += terminal              # win/loss lands on the last step
                    v_next = 0.0
            else:
                v_next = seq[t + 1].val
            delta = r_t + GAMMA * v_next - seq[t].val
            gae = delta + GAMMA * TD_LAMBDA * gae
            seq[t].ret = gae + seq[t].val
        # v10 routing: the learner's decisions go to sample_list, the opponent's
        # to opp_sample_list (caller keys it by slug). In self-play learner_side
        # is None and BOTH sides are the learner, so everything goes to
        # sample_list exactly as in v9.
        _dst = sample_list
        if (opp_sample_list is not None and learner_side is not None
                and i != learner_side):
            _dst = opp_sample_list
        for t in range(T):
            _dst.append(seq[t])
    return res, diag


# ============================================================================
# Shared forward-pass helper
# ============================================================================
def _forward_batch(model, samples, sub):
    """Stack `sub` into one forward pass. Samples may have DIFFERENT action counts:
    each is padded out to the batch's max with empty decoder bags, and the padded
    slots are masked out of the softmax inside MyModel.forward. This is what frees
    ppo_update from having to bucket samples by exact action count."""
    ei = []; ev = []; eo = []; eb = 0
    di = []; dv = []; do = []; db = 0
    n_words = [len(samples[i].sv_dec.offset) for i in sub]
    max_w = max(n_words) if n_words else 0
    for i in sub:
        se = samples[i].sv_enc
        for off in se.offset: eo.append(eb + off)
        ei.extend(se.index); ev.extend(se.value); eb += len(se.index)
        sd = samples[i].sv_dec
        for off in sd.offset: do.append(db + off)
        di.extend(sd.index); dv.extend(sd.value); db += len(sd.index)
        # Pad to max_w. An offset equal to the END of this sample's index block is
        # a zero-length bag, which EmbeddingBag(mode="sum") returns as a zero
        # vector -- so a padded slot performs no embedding lookup at all; it only
        # costs the (cheap) per-position decoder work that the rectangular shape
        # requires anyway.
        for _ in range(max_w - len(sd.offset)):
            do.append(db)
    pad_mask = None
    if max_w and min(n_words) != max_w:      # skip the tensor entirely when uniform
        _nw = torch.tensor(n_words, dtype=torch.int32, device=device)
        pad_mask = torch.arange(max_w, dtype=torch.int32, device=device).unsqueeze(0) >= _nw.unsqueeze(1)
    return model(
        torch.tensor(ei, dtype=torch.int32, device=device),
        torch.tensor(ev, dtype=torch.float32, device=device),
        torch.tensor(eo, dtype=torch.int32, device=device),
        torch.tensor(di, dtype=torch.int32, device=device),
        torch.tensor(dv, dtype=torch.float32, device=device),
        torch.tensor(do, dtype=torch.int32, device=device),
        pad_mask=pad_mask)


# ============================================================================
# PPO update: clip-ratio actor loss + MSE critic loss + entropy bonus.
# ============================================================================
def ppo_update(model, optimizer, samples, entropy_coef=None):
    if entropy_coef is None:
        entropy_coef = ENTROPY_COEF
    if not samples:
        return {}
    n = len(samples)
    returns      = torch.tensor([s.ret         for s in samples], dtype=torch.float32, device=device)
    lp_old       = torch.tensor([s.log_prob_old for s in samples], dtype=torch.float32, device=device)

    # FIX (value-drift contamination): use the STORED collection-time value as the
    # advantage baseline -- the exact baseline GAE already used to build `returns`
    # (ret = A_gae + s.val), so this recovers A_gae cleanly. The previous code
    # recomputed the baseline from the CURRENT weights, which injected
    # (s.val - current_value) drift noise into every advantage and made the policy
    # partly chase critic wobble. This also removes a full no-grad forward pass
    # over the entire round's samples, so the update is meaningfully faster.
    vals_old = torch.tensor([s.val for s in samples], dtype=torch.float32, device=device)
    adv = returns - vals_old
    # DIAGNOSTIC ONLY (untouched training path below). Mean magnitude of the
    # UNNORMALIZED advantage. Because the next line normalizes adv to
    # zero-mean/unit-std every batch, policy_loss oscillates around ~0 by
    # construction and is NOT a convergence signal. This raw magnitude DOES
    # trend down as the critic predicts returns better -- watch rawA + value_loss
    # for convergence, never policy_loss. Removing the normalization to "see
    # convergence" would destabilize PPO (variable step size per batch); keeping
    # it and logging the raw value gives the visibility with zero training risk.
    raw_adv_mag = float(adv.abs().mean())
    # EXPLAINED VARIANCE of the critic: 1 - Var(returns - V) / Var(returns).
    #   ~1.0 -> critic predicts game outcomes well
    #   ~0.0 -> no better than always guessing the mean return
    #   <0   -> WORSE than guessing the mean; the critic is actively broken
    # This is the health check for everything else: the advantage IS
    # (returns - V), so if the critic is bad then every policy gradient is noise
    # and a small policy_loss means "no signal", not "converged" -- two states
    # that look identical on the loss plots. value_loss cannot tell them apart
    # because it is in raw units; it is only interpretable next to how much the
    # returns actually vary, which is exactly the division performed here.
    # Computed against vals_old (the same baseline GAE used), so it measures the
    # critic as it was when it actually chose the moves.
    if n > 1:
        _ret_var = float(returns.var())
        explained_var = (float(1.0 - (returns - vals_old).var() / _ret_var)
                         if _ret_var > 1e-12 else 0.0)
    else:
        explained_var = 0.0
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)

    # ── Minibatching ─────────────────────────────────────────────────────────
    # Previously samples were bucketed by EXACT action count (a hard requirement
    # of the old unpadded forward), then partitioned ONCE. Two costs: the long
    # tail of rare action counts produced many tiny minibatches -- measured 37
    # steps/epoch with a median of 458 samples and 20 batches under 512, some as
    # small as 9 -- and Adam normalizes its step size, so a 9-sample gradient
    # moved the weights about as far as a 2048-sample one, just in a far noisier
    # direction. And because the partition was built once, `shuffle` only
    # reordered the batches; every sample kept the same batch-mates in all
    # PPO_EPOCHS passes, so extra epochs re-used the same gradients.
    #
    # _forward_batch now pads mixed-length batches, so both are fixed at once:
    # batches are full-size, and re-dealt every epoch. Samples are ordered by
    # action count with a RANDOM tie-break rather than fully at random -- fully
    # random membership would force every batch to pad up to the global maximum
    # action count, measured at 14.8x the necessary decoder work, whereas
    # length-ordered batches hold similar-length samples and measured 1.4x.
    # The random tie-break is what still varies membership across epochs.
    n_words_all = [len(s.sv_dec.offset) for s in samples]

    def _make_minibatches():
        order = sorted(range(n), key=lambda i: (n_words_all[i], random.random()))
        mbs = [order[c:c + MINIBATCH_SIZE] for c in range(0, n, MINIBATCH_SIZE)]
        random.shuffle(mbs)      # decorrelate the ORDER too, not just membership
        return mbs

    total_pl = total_vl = ent_sum = el_sum = gn_sum = 0.0
    n_steps = 0
    for _epoch in range(PPO_EPOCHS):
        for sub in _make_minibatches():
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
                _loss = pl + vl + el

            optimizer.zero_grad()
            _loss.backward()
            # clip_grad_norm_ returns the PRE-clip total norm across all params
            # (a single scalar summarizing "how big was this step's gradient",
            # even though GRAD_CLIP may have rescaled what actually gets applied).
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step()

            total_pl += float(pl.item())
            total_vl += float(vl.item())
            ent_sum  += float(ent.item())
            el_sum   += float(el.item())
            gn_sum   += float(grad_norm.item())
            n_steps  += 1

    denom = max(n_steps, 1)
    ret_std = float(returns.std()) if n > 1 else 0.0
    # v9 diagnostic: distribution of decoder-word counts. Decoder self-attention is
    # O(A^2), so these percentiles are what say whether that cost is ~15% (A~20) or
    # ~60% (A~128). Also the input to any future GROUP_CAP decision.
    _nw = sorted(n_words_all)
    def _q(f):
        return _nw[min(len(_nw) - 1, int(f * len(_nw)))] if _nw else 0
    # v9 diagnostic: the ReZero gate, per decoder layer. Starts at exactly 0
    # (identity to v8). If it stays there, self-attention is not being used.
    _gates = [float(l.res_scale.detach().mean()) for l in model.decoder]
    return {
        "acount_mean": (sum(_nw) / len(_nw)) if _nw else 0.0,
        "acount_p50":  _q(0.50),
        "acount_p90":  _q(0.90),
        "acount_p99":  _q(0.99),
        "acount_max":  _nw[-1] if _nw else 0,
        "res_scale":   _gates[0] if _gates else 0.0,
        "policy_loss":  total_pl / denom,
        "grad_norm":    gn_sum   / denom,
        "value_loss":   total_vl / denom,
        "entropy":      ent_sum  / denom,
        "entropy_loss": el_sum   / denom,
        "mean_return":  float(returns.mean()),
        "ret_std":      ret_std,
        "raw_adv_mag":  raw_adv_mag,
        "explained_var": explained_var,
        "n_steps":      n_steps,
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
    # only live caller is eval-vs-start (model, _start_model) -- both are the
    # learner's own scale, so both instances here use scale=1.0
    m = MyModel(D_MODEL, NUM_HEADS, D_FEEDFORWARD, NUM_LAYERS_ENCODER, NUM_LAYERS_DECODER,
                policy_logit_scale=5.0)
    m.load_state_dict(state_dict)
    m.eval()
    opp = MyModel(D_MODEL, NUM_HEADS, D_FEEDFORWARD, NUM_LAYERS_ENCODER, NUM_LAYERS_DECODER,
                  policy_logit_scale=5.0)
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
def _play_games_worker(args):
    torch.set_num_threads(1)
    state_dict, n_games, log_count, tag, xp_plan, opp_versions = args
    if log_count > 0:
        os.makedirs(LOG_DIR, exist_ok=True)
    m = MyModel(D_MODEL, NUM_HEADS, D_FEEDFORWARD, NUM_LAYERS_ENCODER, NUM_LAYERS_DECODER,
                policy_logit_scale=5.0)  # learner and every opponent run at scale=5.0
    m.load_state_dict(state_dict)
    m.eval()
    samples = []
    game_stats = []
    diag_totals = _empty_diag()
    # v10: per-opponent training samples, keyed by slug. Snapshots are frozen and
    # never appear here; self-play produces no opponent side by definition.
    opp_samples = collections.defaultdict(list)
    for gi in range(n_games):
        do_log = gi < log_count
        gid = f"{tag}_{gi}" if do_log else None
        slug = xp_plan[gi % len(xp_plan)] if xp_plan else "garchomp_self"
        if slug == "garchomp_self":
            # TRUE self-play: learner vs ITSELF (this round's live weights).
            # opp_model=None -> both sides pilot PILOT_DECK and BOTH sides
            # collect samples.
            res, diag = play_one_game(m, samples, log=do_log, game_id=gid)
            learner_side = None          # both sides ARE the learner -> no w/l
        else:
            learner_side = gi % 2
            _collect_opp = TRAIN_OPPONENTS and not is_snap(slug)
            _obuf = [] if _collect_opp else None
            res, diag = play_one_game(m, samples, log=do_log, game_id=gid,
                                      opp_model=get_opp(slug, opp_versions.get(slug, 0)),
                                      opp_deck=opp_deck_for(slug),
                                      learner_side=learner_side,
                                      opp_sample_list=_obuf)
            if _obuf:
                opp_samples[slug].extend(_obuf)
        if res is not None:
            # LEARNER-RELATIVE outcome. `res` is a raw PLAYER INDEX and
            # learner_side alternates every game, so `res` alone cannot tell you
            # whether the learner won -- recording it raw made the run's own win
            # rate uncomputable after the fact. 1=win, 0=loss, None=draw or
            # self-play (no meaningful learner-relative result).
            if learner_side is None or res == 2:
                won = None
            else:
                won = 1 if res == learner_side else 0
            game_stats.append((won, slug))
            for k in DIAG_KEYS:
                diag_totals[k] += diag.get(k, 0.0)
    return samples, game_stats, diag_totals, dict(opp_samples)


def collect_games(model, total_games, pool=None, round_id=0, snaps=(), opp_versions=None):
    """Sequential fallback used only when the worker pool failed to start."""
    opp_versions = opp_versions or {}
    _plan = build_round_plan(seed=round_id, snaps=snaps)
    total_games = total_games or (GAMES_PER_ROUND if GAMES_PER_ROUND_EXPLICIT
                                  else len(_plan))
    if not LOG_GAMES:
        log_total = 0
    elif LOG_GAMES_PER_ROUND <= 0:
        log_total = total_games
    else:
        log_total = min(LOG_GAMES_PER_ROUND, total_games)
    if pool is not None:
        return _aggregate_results(
            pool.map(_play_games_worker,
                     _build_collect_args(model, round_id, total_games, snaps, opp_versions)))
    samples = []
    game_stats = []
    diag_totals = _empty_diag()
    opp_samples = collections.defaultdict(list)
    for gi in range(total_games):
        do_log = gi < log_total
        gid = f"r{round_id}_{gi}" if do_log else None
        slug = _plan[gi % len(_plan)]
        if slug == "garchomp_self":
            res, diag = play_one_game(model, samples, log=do_log, game_id=gid)
            learner_side = None
        else:
            learner_side = gi % 2
            _collect_opp = TRAIN_OPPONENTS and not is_snap(slug)
            _obuf = [] if _collect_opp else None
            res, diag = play_one_game(model, samples, log=do_log, game_id=gid,
                                      opp_model=get_opp(slug, opp_versions.get(slug, 0)),
                                      opp_deck=opp_deck_for(slug),
                                      learner_side=learner_side,
                                      opp_sample_list=_obuf)
            if _obuf:
                opp_samples[slug].extend(_obuf)
        if res is not None:
            won = None if (learner_side is None or res == 2) else (1 if res == learner_side else 0)
            game_stats.append((won, slug))
            for k in DIAG_KEYS:
                diag_totals[k] += diag.get(k, 0.0)
    return samples, game_stats, diag_totals, dict(opp_samples)


# --- async pipeline helpers (overlap collection with GPU update) -----------
def _build_collect_args(model, round_id=0, total_games=None, snaps=(), opp_versions=None):
    # v10: build the plan FIRST -- its length is the round's game count, which
    # grows every time a self-snapshot joins the pool (unbounded stacking).
    _plan_v10 = build_round_plan(seed=round_id, snaps=snaps)
    total_games = total_games or (GAMES_PER_ROUND if GAMES_PER_ROUND_EXPLICIT
                                  else len(_plan_v10))
    opp_versions = opp_versions or {}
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
    _plan = _plan_v10
    # H11 FIX: build_round_plan() always returns exactly CROSSPLAY_GAMES entries.
    # If GAMES_PER_ROUND is set higher, the later workers used to receive EMPTY
    # slices and silently fell through to pure self-play -- a "100% crossplay"
    # run quietly becoming part mirror-match with no warning. Tile/trim so the
    # plan always covers exactly the games actually being played.
    if len(_plan) < total_games:
        _plan = (_plan * (total_games // len(_plan) + 1))[:total_games]
    elif len(_plan) > total_games:
        _plan = _plan[:total_games]
    assert len(_plan) == total_games, (len(_plan), total_games)
    _off = 0; _slices = []
    for w in range(N_WORKERS):
        _slices.append(_plan[_off:_off + counts[w]]); _off += counts[w]
    return [(state_dict, counts[w], log_counts[w], f"r{round_id}w{w}", _slices[w], opp_versions)
            for w in range(N_WORKERS)]


def _aggregate_results(results):
    samples, game_stats = [], []
    diag_totals = _empty_diag()
    opp_samples = collections.defaultdict(list)
    for sm, g, d, osm in results:
        samples.extend(sm); game_stats.extend(g)
        for k in DIAG_KEYS:
            diag_totals[k] += d.get(k, 0.0)
        for slug, lst in osm.items():
            opp_samples[slug].extend(lst)
    return samples, game_stats, diag_totals, dict(opp_samples)


# ============================================================================
# v10: trainable opponents + self-snapshot pool
# ============================================================================
_OPP_SLUGS = sorted(s for s in OPP_QUOTA if s != "garchomp_self")


def _init_opp_training():
    """Materialise a WRITABLE copy of every opponent under OUT_DIR/opp_models/.

    bc_models_v5_final/ is read-only source material and is never modified --
    checkpoint evaluation and every external h2h script depend on it staying
    pristine.

    The copy is saved as a FULL v10 state dict on purpose. A BC checkpoint lacks
    value_token / value_head / self_attn, so _load_compatible fresh-inits those
    on every load -- with different random values each time. That was harmless in
    v9 (res_scale=0 made self_attn a no-op and the value head was unused), but an
    opponent that TRAINS must have one stable set of weights, not a fresh random
    draw per worker per round. Materialising once pins them."""
    os.makedirs(OPP_TRAIN_DIR, exist_ok=True)
    os.makedirs(SNAP_DIR, exist_ok=True)
    made = repaired = 0
    for slug in _OPP_SLUGS:
        dst = os.path.join(OPP_TRAIN_DIR, slug + ".pth")
        if os.path.exists(dst):
            # VALIDATE, don't just trust existence. A crash (or the pre-fix write
            # race) can leave a truncated .pth behind, and silently skipping it
            # would make every later round die on the same unreadable file.
            try:
                _load_weights(dst, map_location="cpu")
                continue
            except Exception as e:
                print(f"  [opp {slug}] base copy unreadable ({e.__class__.__name__}); "
                      f"re-materialising from bc_models_v5_final/", flush=True)
                repaired += 1
        om = MyModel(D_MODEL, NUM_HEADS, D_FEEDFORWARD, NUM_LAYERS_ENCODER,
                     NUM_LAYERS_DECODER, policy_logit_scale=5.0)
        _load_compatible(om, _load_weights(OPP_CKPT[slug], map_location="cpu"))
        _atomic_save(om.state_dict(), dst)
        del om
        made += 1
    if made:
        print(f"v10: materialised {made} writable opponent copies "
              f"({repaired} repaired) -> {OPP_TRAIN_DIR}", flush=True)


def _scan_opp_versions():
    """Rebuild the slug -> version map from disk after a restart.

    Versions live only in memory during a run, so without this a resume would
    hand workers version 0, they would read the untrained <slug>.pth base copy,
    and every round of opponent training done so far would be silently thrown
    away. Any version file that fails to load is ignored, so a half-written one
    from a crash degrades to the previous good version rather than killing the run."""
    ver = {}
    if not os.path.isdir(OPP_TRAIN_DIR):
        return ver
    for fn in os.listdir(OPP_TRAIN_DIR):
        if not fn.endswith(".pth") or ".v" not in fn:
            continue
        try:
            slug, vs = fn[:-4].rsplit(".v", 1)
            v = int(vs)
        except ValueError:
            continue
        if slug not in _OPP_SLUGS or v <= ver.get(slug, 0):
            continue
        try:
            _load_weights(os.path.join(OPP_TRAIN_DIR, fn), map_location="cpu")
        except Exception:
            print(f"  [opp {slug}] v{v} unreadable; falling back to an earlier version", flush=True)
            continue
        ver[slug] = v
    return ver


def _opp_absorb(buf, incoming):
    """Fold this round's opponent samples into the per-slug buffers, with a hard
    cap so a stalled schedule can never grow main-process RAM without bound."""
    for slug, lst in incoming.items():
        b = buf.setdefault(slug, [])
        b.extend(lst)
        if len(b) > OPP_BUFFER_MAX:
            del b[:len(b) - OPP_BUFFER_MAX]      # drop oldest


def _opp_due(rnd, slug):
    """Staggered schedule: slug i updates on rounds where rnd % K == i % K, so
    exactly len(_OPP_SLUGS)/K opponents update per round and each accumulates K
    rounds of games first. Updating every round instead would hand each opponent
    ~800 samples -- under half a minibatch -- which is noise, not a gradient."""
    try:
        i = _OPP_SLUGS.index(slug)
    except ValueError:
        return False
    return (rnd % OPP_TRAIN_EVERY) == (i % OPP_TRAIN_EVERY)


def _opp_train_due(rnd, buf, ver, ent_coef):
    """Run PPO on every opponent whose turn it is this round.

    Models and optimizer state live on DISK and are loaded one at a time: 25 Adam
    states resident would be ~2.6 GB of RAM, which a 16 GB laptop cannot spare.
    One at a time costs ~515 MB peak and a few seconds of I/O per round."""
    if not TRAIN_OPPONENTS:
        return []
    done = []
    for slug in _OPP_SLUGS:
        if not _opp_due(rnd, slug):
            continue
        b = buf.get(slug) or []
        if len(b) < OPP_MIN_SAMPLES:
            continue
        path = os.path.join(OPP_TRAIN_DIR, slug + ".pth")
        optp = os.path.join(OPP_TRAIN_DIR, slug + ".opt.pt")
        om = MyModel(D_MODEL, NUM_HEADS, D_FEEDFORWARD, NUM_LAYERS_ENCODER,
                     NUM_LAYERS_DECODER, policy_logit_scale=5.0)
        om.load_state_dict(torch.load(path, map_location="cpu"))
        om.to(device); om.train()
        opt = torch.optim.Adam(om.parameters(), lr=OPP_LR)
        if os.path.exists(optp):
            try:
                opt.load_state_dict(torch.load(optp, map_location=device))
            except Exception as e:
                print(f"  [opp {slug}] optimizer state unusable ({e!r}); starting fresh", flush=True)
        for _pg in opt.param_groups:
            _pg["lr"] = OPP_LR
        try:
            mm = ppo_update(om, opt, b, entropy_coef=ent_coef)
        except Exception as e:
            print(f"  [opp {slug}] update FAILED ({e!r}); weights left unchanged", flush=True)
            mm = None
        if mm:
            om.to("cpu")
            _nv = ver.get(slug, 0) + 1
            # NEW file per version -- never overwrite one a worker may be reading.
            _atomic_save(om.state_dict(), os.path.join(OPP_TRAIN_DIR, f"{slug}.v{_nv}.pth"))
            _atomic_save(opt.state_dict(), optp)   # optimizer: main process only, no readers
            ver[slug] = _nv                        # workers pick this up next round
            # Prune v(N-2): workers still in flight were handed at most v(N-1),
            # so anything older than that can no longer be requested.
            _old = os.path.join(OPP_TRAIN_DIR, f"{slug}.v{_nv - 2}.pth")
            if _nv - 2 > 0 and os.path.exists(_old):
                try:
                    os.remove(_old)
                except OSError:
                    pass
            done.append((slug, len(b), mm.get("explained_var", 0.0)))
        buf[slug] = []
        del om, opt
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return done


def _maybe_snapshot(model, rnd, snaps):
    """Every SNAP_EVERY rounds, freeze the learner into the opponent pool.

    Snapshots are never trained and never removed (unbounded stacking), so the
    round's game count grows by SNAP_GAMES each time one is added."""
    if SNAP_EVERY <= 0 or rnd <= 0 or (rnd % SNAP_EVERY) != 0:
        return snaps
    slug = f"snap_r{rnd}"
    if slug in snaps:
        return snaps
    os.makedirs(SNAP_DIR, exist_ok=True)
    _atomic_save({k: v.cpu() for k, v in model.state_dict().items()}, snap_path(slug))
    snaps = list(snaps) + [slug]
    total = sum(OPP_QUOTA.values()) + SNAP_GAMES * len(snaps)
    print(f"v10: snapshot {slug} added to pool ({len(snaps)} total, "
          f"{SNAP_GAMES} games each) -> {total} games/round", flush=True)
    return snaps


def _rss_gb():
    try:
        import psutil
        return psutil.Process().memory_info().rss / 1e9
    except Exception:
        return float("nan")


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

    model = MyModel(D_MODEL, NUM_HEADS, D_FEEDFORWARD, NUM_LAYERS_ENCODER, NUM_LAYERS_DECODER,
                    policy_logit_scale=5.0).to(device)  # learner: scale=5.0
    if RESUME_WEIGHTS:
        _load_model_weights(model, RESUME_WEIGHTS, map_location=device)
        print("resumed from checkpoint:", RESUME_WEIGHTS)
    else:
        print("WARNING: no weights found -- training from random init")
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    # FIX: Adam's moment estimates are part of the training state. Rebuilding the
    # optimizer fresh on every resume zeroes them, and Adam's first steps after a
    # reset are abnormally large until the second-moment estimate re-warms -- which
    # showed up as a quality dip right after every session boundary. Restore them
    # if this OUT_DIR has them.
    _opt_path = os.path.join(OUT_DIR, OPT_STATE_NAME)
    if os.path.exists(_opt_path):
        try:
            optimizer.load_state_dict(torch.load(_opt_path, map_location=device))
            print("restored optimizer (Adam moment) state:", _opt_path, flush=True)
        except Exception as _e:
            print(f"optimizer state present but unloadable ({_e!r}); starting Adam fresh", flush=True)
    else:
        print("no optimizer state found; starting Adam fresh", flush=True)
    print(f"IS_RESUME={IS_RESUME} | LR={LR:.1e} ENT={ENTROPY_COEF}->{ENTROPY_COEF_FINAL} "
          f"LOGIT_SCALE=learner:5.0/opponents:5.0 | reward=win/loss only", flush=True)

    _start_model = MyModel(D_MODEL, NUM_HEADS, D_FEEDFORWARD, NUM_LAYERS_ENCODER, NUM_LAYERS_DECODER,
                           policy_logit_scale=5.0).to(device)  # clone of the learner: scale=5.0
    _start_model.load_state_dict(model.state_dict())
    _start_model.eval()
    _ckpt_count = 1
    torch.save(model.state_dict(), OUT_DIR + "/shxp_ckpt1.pth")
    print(f"  saved {OUT_DIR}/shxp_ckpt1.pth", flush=True)
    _peak1_wr = _peak2_wr = _peak3_wr = 0.0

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
    _plot_gn     = [r["grad_norm"]    for r in _metrics_history]
    _plot_upd    = [r["update_step"]  for r in _metrics_history]
    _plot_ev     = [r["explained_var"] for r in _metrics_history]
    os.makedirs(OUT_DIR, exist_ok=True)
    _metrics_path = os.path.join(OUT_DIR, METRICS_LOG_NAME)
    _metrics_is_new = not os.path.exists(_metrics_path)
    _metrics_file = open(_metrics_path, "a", newline="", encoding="utf-8")
    _metrics_writer = csv.writer(_metrics_file)
    if _metrics_is_new:
        _metrics_writer.writerow(["round", "games", "policy_loss", "value_loss", "entropy_loss",
                                   "grad_norm", "update_step", "explained_var"])
    print(f"training-curve log {'resumed' if _metrics_history else 'fresh'}: "
          f"{len(_metrics_history)} prior rounds -> {OUT_DIR}/{METRICS_LOG_NAME} "
          f"(plots refresh every {PLOT_EVERY} round(s) -> {OUT_DIR}/plot_{{policy,value,entropy}}_loss.png, "
          f"{OUT_DIR}/plot_grad_norm.png, {OUT_DIR}/plot_update_step.png, "
          f"{OUT_DIR}/plot_explained_var.png)", flush=True)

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

    start_time = time.time()
    deadline = start_time + MAX_HOURS * 3600 - 600
    rnd = 0
    # ── v10 opponent-training + snapshot-pool state ────────────────────────
    _init_opp_training()
    _opp_buf = {}                  # slug -> buffered samples awaiting its turn
    _opp_ver = _scan_opp_versions()   # recovered from disk, so a resume keeps
                                      # the opponent training done so far
    if _opp_ver:
        print(f"v10: resumed {len(_opp_ver)} trained opponents "
              f"(max version {max(_opp_ver.values())})", flush=True)
    _snaps   = list_snapshots()    # resumes an existing pool on restart
    if _snaps:
        print(f"v10: resumed snapshot pool {_snaps}", flush=True)
    print(f"v10: opponents {'TRAINABLE' if TRAIN_OPPONENTS else 'FROZEN'} | "
          f"every {OPP_TRAIN_EVERY} rounds | lr {OPP_LR:.1e} | "
          f"min {OPP_MIN_SAMPLES} samples | snapshots every {SNAP_EVERY} "
          f"@ {SNAP_GAMES} games", flush=True)
    _t_opp = 0.0
    _opp_done = []
    # ASYNC PIPELINE: prime round-0 collection (workers use pre-update weights)
    # so the NEXT round's games are already being played by CPU workers while
    # the GPU is busy running ppo_update on THIS round -- collection time gets
    # hidden behind update time instead of adding to it.
    _pf = None
    if pool is not None:
        _pf = pool.map_async(_play_games_worker,
                             _build_collect_args(model, 0, None, _snaps, dict(_opp_ver)))
    _round_t0 = time.time()
    try:
      while time.time() < deadline and (MAX_ROUNDS <= 0 or rnd < MAX_ROUNDS):
        elapsed = time.time() - start_time
        _decay_start  = LR_DECAY_START_FRAC * MAX_HOURS * 3600
        _decay_window = MAX_HOURS * 3600 - _decay_start
        _decay_frac_this_session = (1.0 if _decay_window <= 0
                                     else max(0.0, elapsed - _decay_start) / _decay_window)
        # resume from wherever the last session's anneal actually got to, then
        # keep climbing from there this session (never re-drops below the floor)
        _decay_frac   = min(1.0, _decay_frac_floor + _decay_frac_this_session)
        lr_now = LR + (LR_FINAL - LR) * _decay_frac
        # entropy anneals linearly over the WHOLE session from round 0 (elapsed=0)
        # straight to MAX_HOURS -- no LR_DECAY_START_FRAC delay, and NOT tied to
        # the persisted anneal floor the way LR still is above: the point of a
        # high fresh ENTROPY_COEF on resume is for it to actually start high
        # again, so this schedule restarts clean every session instead of
        # continuing from a previous session's anneal.
        _fast_decay_frac = 1.0 if MAX_HOURS <= 0 else min(1.0, elapsed / (MAX_HOURS * 3600))
        ent_coef_now = ENTROPY_COEF + (ENTROPY_COEF_FINAL - ENTROPY_COEF) * _fast_decay_frac
        for _pg in optimizer.param_groups:
            _pg["lr"] = lr_now
        if pool is not None:
            _t_c = time.time()
            samples, game_stats, diag_totals, _opp_new = _aggregate_results(_pf.get())   # THIS round (overlapped)
            _t_collect = time.time() - _t_c
            _opp_absorb(_opp_buf, _opp_new)
            # CUMULATIVE round, not the session-local one: `rnd` restarts at 0 on
            # every resume, so naming snapshots by it would try to re-create
            # snap_r100 in session 2 (skipped as already-present) and no further
            # snapshot would EVER be taken after the first restart.
            _snaps = _maybe_snapshot(model, _metrics_round0 + rnd, _snaps)
            # Prime the NEXT round BEFORE the GPU work, exactly as v9 did, so both
            # the learner update AND the opponent updates below run while the CPU
            # workers are already collecting. Version bumps from this round's
            # opponent updates therefore land one round later -- harmless, and it
            # keeps the opponent training off the critical path.
            _pf = pool.map_async(_play_games_worker,
                                 _build_collect_args(model, rnd + 1, None, _snaps, dict(_opp_ver)))
            _t_u = time.time()
            m = ppo_update(model, optimizer, samples, entropy_coef=ent_coef_now)
            _t_update = time.time() - _t_u
            _t_o = time.time()
            _opp_done = _opp_train_due(rnd, _opp_buf, _opp_ver, ent_coef_now)
            _t_opp = time.time() - _t_o
        else:
            _t_c = time.time()
            samples, game_stats, diag_totals, _opp_new = collect_games(
                model, None, pool=None, round_id=rnd, snaps=_snaps, opp_versions=_opp_ver)
            _t_collect = time.time() - _t_c
            _opp_absorb(_opp_buf, _opp_new)
            _snaps = _maybe_snapshot(model, _metrics_round0 + rnd, _snaps)
            _t_u = time.time()
            m = ppo_update(model, optimizer, samples, entropy_coef=ent_coef_now)
            _t_update = time.time() - _t_u
            _t_o = time.time()
            _opp_done = _opp_train_due(rnd, _opp_buf, _opp_ver, ent_coef_now)
            _t_opp = time.time() - _t_o
        _round_wall = time.time() - _round_t0; _round_t0 = time.time()
        elapsed_h = elapsed / 3600
        n_games = max(len(game_stats), 1)
        draws = sum(1 for w, _ in game_stats if w is None)
        # C3: the objective itself. Overall crossplay win rate excluding draws
        # and self-play games, plus the per-opponent breakdown that is the whole
        # point of meta-weighted crossplay -- without it a collapse against one
        # archetype is invisible inside a healthy-looking aggregate.
        _dec = [(w, sl) for w, sl in game_stats if w is not None]
        _wr = (100.0 * sum(w for w, _ in _dec) / len(_dec)) if _dec else float("nan")
        _per_slug = {}
        for w, sl in _dec:
            a = _per_slug.setdefault(sl, [0, 0]); a[0] += w; a[1] += 1
        print(f"round {rnd:4d} | {elapsed_h:.2f}h | lr {lr_now:.2e} | samples {len(samples):5d} | "
              f"pi {m.get('policy_loss',0):+.4f} | vl {m.get('value_loss',0):.4f} | "
              f"ent {m.get('entropy',0):.3f} | meanG {m.get('mean_return',0):+.3f} | "
              f"ret_std {m.get('ret_std',0):.3f} | rawA {m.get('raw_adv_mag',0):.4f} | "
              f"EV {m.get('explained_var',0):+.3f} | draws {draws} | "
              f"steps {m.get('n_steps',0)} | "
              f"ecoef {ent_coef_now:.4f} | WR {_wr:.1f}% ({len(_dec)}g)", flush=True)
        print(f"         actions | mean {m.get('acount_mean',0):5.1f} | p50 {m.get('acount_p50',0):3d} | p90 {m.get('acount_p90',0):3d} | p99 {m.get('acount_p99',0):3d} | max {m.get('acount_max',0):3d} | res_scale {m.get('res_scale',0):+.4f}", flush=True)
        print(f"         timing | collect(wait) {_t_collect:6.1f}s | update {_t_update:6.1f}s | "
              f"opp {_t_opp:5.1f}s | round_wall {_round_wall:6.1f}s | "
              f"{n_games/max(_round_wall,1e-6):5.2f} games/s | "
              f"{1000.0*_round_wall/max(n_games,1):6.1f} ms/game", flush=True)
        # v10 opponent/pool line: which opponents trained, how much RAM we hold,
        # and how big the pool has grown. _opp_buf totals are the main-process
        # memory risk on a 16 GB laptop, so they are printed every round.
        _buf_tot = sum(len(v) for v in _opp_buf.values())
        _opp_txt = (", ".join(f"{s}({n}s EV{ev:+.2f})" for s, n, ev in _opp_done)
                    if _opp_done else "none")   # n is SAMPLES, not games
        print(f"         v10    | trained: {_opp_txt} | buffered {_buf_tot} samples "
              f"across {len(_opp_buf)} slugs | snaps {len(_snaps)} | rss {_rss_gb():.2f} GB",
              flush=True)

        # training-curve logging: cumulative round/game counters (carried over
        # from _metrics_round0/_metrics_games0) so a resumed session's plots
        # keep extending the same x-axis instead of restarting at 0.
        _cum_round = _metrics_round0 + rnd
        _cum_games = _metrics_games0 + n_games
        # update_step = -lr * grad_norm: the vanilla-SGD-equivalent step size
        # (Adam's actual per-parameter step differs -- adaptive moment scaling,
        # not a flat lr*grad -- but this is still the standard cheap proxy for
        # "how big was this round's parameter update", tracking both LR annealing
        # and gradient-magnitude changes in one number). Always <= 0 since both
        # lr and grad_norm are non-negative -- that sign is intentional, matching
        # the literal gradient-descent update-rule term theta += -lr*grad.
        _grad_norm_now = m.get("grad_norm", 0.0)
        _update_step_now = -lr_now * _grad_norm_now
        _explained_var_now = m.get("explained_var", 0.0)
        _metrics_writer.writerow([_cum_round, _cum_games,
                                   m.get("policy_loss", 0.0), m.get("value_loss", 0.0),
                                   m.get("entropy_loss", 0.0), _grad_norm_now, _update_step_now,
                                   _explained_var_now])
        _metrics_file.flush()
        _plot_rounds.append(_cum_round)
        _plot_games.append(_cum_games)
        _plot_pl.append(m.get("policy_loss", 0.0))
        _plot_vl.append(m.get("value_loss", 0.0))
        _plot_el.append(m.get("entropy_loss", 0.0))
        _plot_gn.append(_grad_norm_now)
        _plot_upd.append(_update_step_now)
        _plot_ev.append(_explained_var_now)
        _metrics_games0 = _cum_games
        if (rnd % PLOT_EVERY) == 0:
            _save_plot(_plot_rounds, _plot_pl, "round", "policy loss",
                       "PPO policy loss", OUT_DIR + "/plot_policy_loss.png", "tab:blue")
            _save_plot(_plot_rounds, _plot_vl, "round", "value loss",
                       "PPO value loss", OUT_DIR + "/plot_value_loss.png", "tab:orange")
            _save_plot(_plot_rounds, _plot_el, "round", "entropy loss",
                       "PPO entropy loss (-ecoef * entropy)", OUT_DIR + "/plot_entropy_loss.png", "tab:green")
            _save_plot(_plot_rounds, _plot_gn, "round", "gradient norm",
                       "PPO gradient norm (pre-clip, avg per update step)", OUT_DIR + "/plot_grad_norm.png", "tab:red")
            _save_plot(_plot_rounds, _plot_upd, "round", "-lr * gradient norm",
                       "PPO update step size (-lr * grad_norm)", OUT_DIR + "/plot_update_step.png", "tab:purple")
            _save_plot(_plot_rounds, _plot_ev, "round", "explained variance",
                       "Critic explained variance (1=perfect, 0=predicts the mean, <0=broken)",
                       OUT_DIR + "/plot_explained_var.png", "tab:brown")
        if (rnd + 1) % CHECKPOINT_EVERY == 0:
            path = f"{OUT_DIR}/shxp_{rnd+1}.pth"
            torch.save(model.state_dict(), path)
            print("  saved", path, flush=True)
            # numeric key, not the default string sort -- "100" sorts before
            # "95" as a string, which was pruning newer round snapshots while
            # keeping older ones once the round count passed 100.
            _ckpts = sorted(glob.glob(OUT_DIR + "/shxp_[0-9]*.pth"),
                             key=lambda p: int(os.path.basename(p).rsplit("_", 1)[1][:-4]))
            for _old in _ckpts[:-5]:
                os.remove(_old)
            _save_anneal_state(_decay_frac)
            torch.save(optimizer.state_dict(), os.path.join(OUT_DIR, OPT_STATE_NAME))
        if (rnd + 1) % CKPT_EVAL_EVERY == 0:
            wr, w, l, d = eval_vs_model_parallel(model, _start_model, CKPT_EVAL_GAMES, pool)
            print(f"  eval vs start: {wr:.1%}  ({w}W-{l}L-{d}D) [{CKPT_EVAL_GAMES} games]", flush=True)
            if wr > _peak3_wr:
                if os.path.exists(OUT_DIR + "/shxp_peak2.pth"):
                    os.replace(OUT_DIR + "/shxp_peak2.pth", OUT_DIR + "/shxp_peak1.pth")
                if os.path.exists(OUT_DIR + "/shxp_peak3.pth"):
                    os.replace(OUT_DIR + "/shxp_peak3.pth", OUT_DIR + "/shxp_peak2.pth")
                torch.save(model.state_dict(), OUT_DIR + "/shxp_peak3.pth")
                _peak1_wr, _peak2_wr, _peak3_wr = _peak2_wr, _peak3_wr, wr
                print(f"  ** new peak vs-start {wr:.1%} -> peak3.pth | peak2={_peak2_wr:.1%} peak1={_peak1_wr:.1%}", flush=True)
            elif wr > _peak2_wr:
                if os.path.exists(OUT_DIR + "/shxp_peak2.pth"):
                    os.replace(OUT_DIR + "/shxp_peak2.pth", OUT_DIR + "/shxp_peak1.pth")
                torch.save(model.state_dict(), OUT_DIR + "/shxp_peak2.pth")
                _peak1_wr, _peak2_wr = _peak2_wr, wr
                print(f"  ** new 2nd best vs-start {wr:.1%} -> peak2.pth | peak3={_peak3_wr:.1%} peak1={_peak1_wr:.1%}", flush=True)
            elif wr > _peak1_wr:
                torch.save(model.state_dict(), OUT_DIR + "/shxp_peak1.pth")
                _peak1_wr = wr
                print(f"  ** new 3rd best vs-start {wr:.1%} -> peak1.pth | peak3={_peak3_wr:.1%} peak2={_peak2_wr:.1%}", flush=True)
            _ckpt_count += 1
            torch.save(model.state_dict(), f"{OUT_DIR}/shxp_ckpt{_ckpt_count}.pth")
            print(f"  saved out/shxp_ckpt{_ckpt_count}.pth", flush=True)
        rnd += 1

    finally:
        if pool is not None:
            pool.terminate()
            pool.join()
        _metrics_file.close()
        if _plot_rounds:
            _save_plot(_plot_rounds, _plot_pl, "round", "policy loss",
                       "PPO policy loss", OUT_DIR + "/plot_policy_loss.png", "tab:blue")
            _save_plot(_plot_rounds, _plot_vl, "round", "value loss",
                       "PPO value loss", OUT_DIR + "/plot_value_loss.png", "tab:orange")
            _save_plot(_plot_rounds, _plot_el, "round", "entropy loss",
                       "PPO entropy loss (-ecoef * entropy)", OUT_DIR + "/plot_entropy_loss.png", "tab:green")
            _save_plot(_plot_rounds, _plot_gn, "round", "gradient norm",
                       "PPO gradient norm (pre-clip, avg per update step)", OUT_DIR + "/plot_grad_norm.png", "tab:red")
            _save_plot(_plot_rounds, _plot_upd, "round", "-lr * gradient norm",
                       "PPO update step size (-lr * grad_norm)", OUT_DIR + "/plot_update_step.png", "tab:purple")
            _save_plot(_plot_rounds, _plot_ev, "round", "explained variance",
                       "Critic explained variance (1=perfect, 0=predicts the mean, <0=broken)",
                       OUT_DIR + "/plot_explained_var.png", "tab:brown")

    torch.save(model.state_dict(), OUT_DIR + "/shxp_final.pth")
    print(f"done. final: {OUT_DIR}/shxp_final.pth")
    if rnd > 0:
        _save_anneal_state(_decay_frac)
        torch.save(optimizer.state_dict(), os.path.join(OUT_DIR, OPT_STATE_NAME))
        print(f"  saved final anneal state: decay_frac={_decay_frac:.4f} "
              f"(lr={lr_now:.2e}, ecoef={ent_coef_now:.4f}) -> {OUT_DIR}/{ANNEAL_STATE_NAME}", flush=True)

    if LOG_GAMES:
        zip_logs(LOG_DIR, OUT_DIR + "/replay_logs_v3.zip")
    zip_logs(DETAIL_DIR, OUT_DIR + "/detail_logs_v3.zip")

    if not FINAL_EVAL:
        print("FINAL_EVAL=0: no end-of-run playoff/BC eval.", flush=True)
        return

    print("=== THREE-WAY PLAYOFF vs starting weights ===", flush=True)
    candidates = {}

    wr, w, l, d = eval_vs_model(model, _start_model, PLAYOFF_GAMES)
    print(f"  final vs start:  {wr:.1%}  ({w}W-{l}L-{d}D) [{PLAYOFF_GAMES} games]", flush=True)
    candidates["final"] = (wr, model.state_dict())

    if os.path.exists(OUT_DIR + "/shxp_peak3.pth"):
        _peak3_model = MyModel(D_MODEL, NUM_HEADS, D_FEEDFORWARD, NUM_LAYERS_ENCODER, NUM_LAYERS_DECODER,
                              policy_logit_scale=5.0).to(device)  # learner snapshot: scale=5.0
        _peak3_sd = _load_weights(OUT_DIR + "/shxp_peak3.pth", map_location=device)
        # v9: tolerant -- a 10-hour run must not die at the finish line on an
        # old-architecture peak file left in OUT_DIR.
        _load_compatible(_peak3_model, _peak3_sd); _peak3_model.eval()
        wr, w, l, d = eval_vs_model(_peak3_model, _start_model, PLAYOFF_GAMES)
        print(f"  peak3 vs start:  {wr:.1%}  ({w}W-{l}L-{d}D) [{PLAYOFF_GAMES} games]", flush=True)
        candidates["peak3"] = (wr, _peak3_sd)
    else:
        print("  no peak3.pth found -- skipping", flush=True)

    _winner_name = max(candidates, key=lambda k: candidates[k][0])
    _winner_wr, _winner_sd = candidates[_winner_name]
    torch.save(_winner_sd, OUT_DIR + "/rr_model_v3.pth")
    print(f"  ** WINNER: {_winner_name} ({_winner_wr:.1%} vs start) -> saved as {OUT_DIR}/rr_model_v3.pth", flush=True)

    if _winner_name == "final":
        _winner_model = model
    else:
        _winner_model = MyModel(D_MODEL, NUM_HEADS, D_FEEDFORWARD, NUM_LAYERS_ENCODER, NUM_LAYERS_DECODER,
                               policy_logit_scale=5.0).to(device)  # learner snapshot: scale=5.0
        _load_compatible(_winner_model, _winner_sd); _winner_model.eval()   # v9: tolerant

    generate_final_eval(_winner_model, None, n_games=PLAYOFF_GAMES, save_games=5)
    _vis_logs = sorted(glob.glob(os.path.join(VIS_DIR, "*.json")))
    if _vis_logs:
        import zipfile as _zf
        with _zf.ZipFile(OUT_DIR + "/vis_logs_v3.zip", "w", _zf.ZIP_DEFLATED) as _z:
            for _f in _vis_logs:
                _z.write(_f, os.path.basename(_f))
        print(f"zipped {len(_vis_logs)} vis log(s) -> {OUT_DIR}/vis_logs_v3.zip", flush=True)


if __name__ == "__main__":
    main()
