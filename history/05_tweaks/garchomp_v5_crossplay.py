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
# Output filenames are prefixed shxp_* (distinct from out/rr_model_ppo_*,
# out/rr_model_cardfeat_*, out/ppo3_alakazam_*, out/rr_model_az_* from prior runs)
# so this run cannot collide with or overwrite them. The final playoff winner is
# saved as out/rr_model_v3.pth.

import os, sys, json, time, math, random, collections, glob, gzip, csv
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

OUT_DIR = os.environ.get("OUT_DIR", "selfplay_garchomp_v5_crossplay")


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


def _load_model_weights(model, path, map_location="cpu"):
    """Load a checkpoint into `model`, with a warm-start fallback for a pre-v4
    (no board-location decoder rows) checkpoint: decoder_bag.weight grew by
    exactly N_LOC rows, APPENDED after the old decoder_size (see decoder_loc_offset
    below) -- so a smaller old table is copied into its original rows and the
    new location rows are left at whatever init MyModel gave them, preserving
    every old decoder index's meaning exactly as intended, instead of
    load_state_dict's default strict shape check just raising RuntimeError.
    """
    sd = _load_weights(path, map_location=map_location)
    own_sd = model.state_dict()
    key = "decoder_bag.weight"
    if key in sd and key in own_sd and sd[key].shape != own_sd[key].shape:
        old_w, new_w = sd[key], own_sd[key]
        if (old_w.dim() == 2 and new_w.dim() == 2 and old_w.shape[1] == new_w.shape[1]
                and new_w.shape[0] - old_w.shape[0] == N_LOC
                and old_w.shape[0] == decoder_loc_offset):
            print(f"  warm-start: {key} grew by {N_LOC} rows ({old_w.shape[0]}->{new_w.shape[0]}); "
                  f"old rows copied, new location rows left at init", flush=True)
            padded = new_w.clone()
            padded[:old_w.shape[0]] = old_w.to(padded.dtype)
            sd[key] = padded
        else:
            raise RuntimeError(f"{key} shape mismatch {tuple(old_w.shape)} vs {tuple(new_w.shape)} "
                                f"doesn't match the expected +{N_LOC}-row v3->v4 warm-start pattern")
    model.load_state_dict(sd)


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
PILOT_DECK = [6, 6, 6, 6, 6, 20, 20, 20, 20, 341, 341, 341, 341, 342, 342, 342, 379, 379, 379, 379, 380, 380, 380, 380, 381, 381, 381, 387, 387, 1080, 1086, 1086, 1086, 1086, 1097, 1097, 1142, 1142, 1142, 1142, 1152, 1152, 1152, 1152, 1173, 1173, 1173, 1182, 1182, 1197, 1203, 1225, 1225, 1225, 1227, 1227, 1227, 1227, 1261, 1261]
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
    "garchomp": 3,
    "garchomp_self": 8,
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
OPP_CKPT = {s: os.path.join("bc_models_v5_final", s + ".pth") for s in OPP_QUOTA if s != "garchomp_self"}
# overrides: two opponent slots use their STRONGER crossplay-trained checkpoints
# instead of their plain BC clones. The learner (shaymin_v1) still resumes from
# ITS OWN BC weights via RESUME_WEIGHTS, unaffected by these -- they only change
# what the OPPONENT side plays. Every other slot keeps its normal BC path.
# (crossplay-hardened overrides dropped -- they were old-decoder checkpoints,
# incompatible with the v5 decoder; every opponent slot now uses its fresh
# bc_models_v5_final/ BC checkpoint uniformly)
CROSSPLAY_GAMES = sum(OPP_QUOTA.values())

def build_round_plan(seed=None):
    """One entry per game: which opponent slug that game is played against.
    Games for the same opponent are CONTIGUOUS (only the order of opponents is
    shuffled) so each worker touches only 2-3 distinct clones per round and the
    bounded cache below never thrashes."""
    rng = random.Random(seed)
    slugs = list(OPP_QUOTA.keys())
    rng.shuffle(slugs)
    plan = []
    for slug in slugs:
        plan.extend([slug] * OPP_QUOTA[slug])
    return plan

XP_CACHE_MAX = int(os.environ.get("XP_CACHE_MAX", 3))
_XP_CACHE = {}
_XP_ORDER = []
def get_opp(slug):
    """Load one opponent clone, with a small LRU so worker RAM stays bounded."""
    if slug not in _XP_CACHE:
        while len(_XP_ORDER) >= XP_CACHE_MAX:
            _XP_CACHE.pop(_XP_ORDER.pop(0), None)
        sd = _load_weights(OPP_CKPT[slug], map_location="cpu")
        om = MyModel(D_MODEL, NUM_HEADS, D_FEEDFORWARD, NUM_LAYERS_ENCODER, NUM_LAYERS_DECODER,
                     policy_logit_scale=5.0)  # every opponent stays scale=5
        om.load_state_dict(sd); om.eval()
        _XP_CACHE[slug] = om; _XP_ORDER.append(slug)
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
N_LOC = 6                              # legacy constant (old 6-slot scheme); kept only so the
decoder_loc_offset = decoder_size     # pre-v5 warm-start guard below still references valid names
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
    dmg = getattr(pk, "damage", None) or 0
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
            case OptionType.PLAY: decoder_main(target, 0, ps.hand[o.index])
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
        p = self._pls * torch.tanh(self.decoder_fc(p).transpose(0, 1).view(batch, -1) / self._pls)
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

WIN_REWARD  = float(os.environ.get("WIN_REWARD", 1.0))
LOSS_REWARD = float(os.environ.get("LOSS_REWARD", -1.0))
GAMMA      = float(os.environ.get("GAMMA", 0.995))
TD_LAMBDA  = float(os.environ.get("TD_LAMBDA", 0.95))  # GAE(lambda) blend for the value-loss target
N_PRIZES   = 6

# ── Reward system: 2 terms ──────────────────────────────────────────────────
# 1. Win/loss: WIN_REWARD/LOSS_REWARD above, terminal.
# 2. Prize milestones (direct, one-time): taking your Nth prize card this
#    game pays PRIZE_MILESTONES[N-1] -- fires once per prize, the moment your
#    own remaining-prize count first drops from N to N-1, credited to the
#    decision whose resulting observation shows that drop (the attack/KO that
#    caused it). Taking your 6th also ends the game, so that decision gets
#    PRIZE_MILESTONES[5] AND the terminal WIN_REWARD on top of it.
PRIZE_MILESTONES = [float(x) for x in os.environ.get(
    "PRIZE_MILESTONES", "0.06,0.09,0.13,0.17,0.23,0.32").split(",")]
assert len(PRIZE_MILESTONES) == N_PRIZES, f"PRIZE_MILESTONES needs {N_PRIZES} comma-separated values"

DIAG_KEYS = ("prize_bonus_sum", "opp_prize_penalty_sum")

def _empty_diag():
    return {k: 0.0 for k in DIAG_KEYS}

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
_resume_name    = os.environ.get("RESUME_WEIGHTS", "bc_models_v5_final/garchomp.pth")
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
GAMES_PER_ROUND  = int(os.environ.get("GAMES_PER_ROUND", CROSSPLAY_GAMES))
MAX_HOURS        = float(os.environ.get("MAX_HOURS", 10.0))
CHECKPOINT_EVERY = int(os.environ.get("CHECKPOINT_EVERY", 5))
BC_EVAL_EVERY    = int(os.environ.get("BC_EVAL_EVERY",   300))
CKPT_EVAL_EVERY  = int(os.environ.get("CKPT_EVAL_EVERY", 50))
EVAL_GAMES       = int(os.environ.get("EVAL_GAMES", 500))
CKPT_EVAL_GAMES  = int(os.environ.get("CKPT_EVAL_GAMES", 500))
EVAL_MAX_TURNS     = int(os.environ.get("EVAL_MAX_TURNS", 250))
EVAL_MAX_DECISIONS = int(os.environ.get("EVAL_MAX_DECISIONS", 2000))
TRAIN_MAX_TURNS    = int(os.environ.get("TRAIN_MAX_TURNS", 250))
PLAYOFF_GAMES    = int(os.environ.get("PLAYOFF_GAMES", 500))
FINAL_EVAL       = bool(int(os.environ.get("FINAL_EVAL", "1")))
PPO_EPOCHS       = int(os.environ.get("PPO_EPOCHS",   4))
CLIP_EPS         = float(os.environ.get("CLIP_EPS",   0.2))
VALUE_COEF       = float(os.environ.get("VALUE_COEF", 1.0))
ENTROPY_COEF     = float(os.environ.get("ENTROPY_COEF", 0.01))
ENTROPY_COEF_FINAL = float(os.environ.get("ENTROPY_COEF_FINAL", 0.001))
MINIBATCH_SIZE   = int(os.environ.get("MINIBATCH_SIZE", 2048))
N_WORKERS           = int(os.environ.get("N_WORKERS", 10))
LOG_GAMES_PER_ROUND = int(os.environ.get("LOG_GAMES_PER_ROUND", 0))
DETAIL_GAMES        = int(os.environ.get("DETAIL_GAMES", 10))
# Fixed round-level self-play/start-model split: 1 round in every
# START_OPP_ROUND_MOD is played ENTIRELY vs the frozen starting weights
# (ckpt1.pth), the rest are entirely self-play. At the default of 5 this is an
# 80% self / 20% vs-start split held constant for the whole run (no rolling
# checkpoint pool, no per-game randomness -- the split is per-round and exact).
START_OPP_ROUND_MOD = int(os.environ.get("START_OPP_ROUND_MOD", 999999999))  # anchor disabled per user: 100% vs opponent pool, no vs-start rounds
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
TRUESKILL_STATE_NAME = "shxp_trueskill.json"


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
ANNEAL_STATE_NAME = "shxp_anneal.json"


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
# y-axis scale instead of being squashed by the other two.
# ============================================================================
METRICS_LOG_NAME = "shxp_metrics.csv"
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
                # .get() with a 0.0 fallback: a CSV from before grad_norm/update_step
                # were added won't have these columns -- resume shouldn't crash on it.
                "grad_norm":    float(row.get("grad_norm") or 0.0),
                "update_step":  float(row.get("update_step") or 0.0),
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
    __slots__ = ("sv_enc", "sv_dec", "action", "phi", "cost", "ret", "val", "log_prob_old")
    def __init__(self, sv_enc, sv_dec, action, log_prob_old=0.0, val=0.0):
        self.sv_enc = sv_enc; self.sv_dec = sv_dec; self.action = action
        self.phi = 0.0; self.cost = 0.0; self.ret = 0.0; self.val = val; self.log_prob_old = log_prob_old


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
    """Diff my_rem/opp_rem against the snapshot taken at `side`'s last checkpoint
    (either its previous decision, or -- when called from the end-of-game
    reconciliation -- whatever the loop last recorded) and credit/penalize
    samples[side][-1] for every milestone crossed since. Shared by the
    per-decision path (inside the game loop) and the end-of-game reconciliation
    (after battle_finish()) so both apply the exact same rule."""
    prev = my_rem_prev[side]
    # prize milestones (direct, one-time): pay every milestone crossed since our
    # last checkpoint -- normally exactly one, but a single multi-prize KO can
    # drop my_rem by more than 1, and each prize crossed in that drop still
    # gets its own milestone value.
    if prev is not None and my_rem < prev and samples[side]:
        for taken in range(N_PRIZES - prev + 1, N_PRIZES - my_rem + 1):
            bonus = PRIZE_MILESTONES[taken - 1]
            samples[side][-1].cost += bonus
            diag["prize_bonus_sum"] += bonus
    my_rem_prev[side] = my_rem
    # opponent-prize MIRROR PENALTY (zero-sum): every prize THEY take costs us
    # the same milestone value. Without this, crossplay gives no defensive
    # signal -- only the learner side collects samples.
    oprev = opp_rem_prev[side]
    if oprev is not None and opp_rem < oprev and samples[side]:
        for taken in range(N_PRIZES - oprev + 1, N_PRIZES - opp_rem + 1):
            pen = PRIZE_MILESTONES[taken - 1]
            samples[side][-1].cost -= pen
            diag["opp_prize_penalty_sum"] -= pen
    opp_rem_prev[side] = opp_rem


# ============================================================================
# Self-play game -> PPO returns (win/loss + the 6 locked reward terms, gamma=0.995)
# ============================================================================
def play_one_game(model, sample_list, log=False, game_id=None,
                  detail="lite", log_dir=None, opp_model=None, learner_side=None,
                  opp_deck=None):
    global _game_counter
    # per-side decks: learner always pilots PILOT_DECK, opponent its own list
    _ls = 0 if learner_side is None else learner_side
    _deck_for = {_ls: PILOT_DECK, 1 - _ls: (opp_deck if opp_deck is not None else PILOT_DECK)}
    obs, start = battle_start(_deck_for[0], _deck_for[1])
    if start.errorPlayer >= 0:
        return None, 0.0, _empty_diag()
    samples = [[], []]
    steps = [] if log else None
    known_hand = {0: None, 1: None}
    revealed_prizes = {0: [], 1: []}
    diag = _empty_diag()
    # own remaining-prize count last seen, per side; None = not yet baselined
    # (the first observation of the game sets it with no reward, same
    # baseline-then-diff pattern the old hand/HP terms used).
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
        if not is_opp:
            my_rem = len(obs["current"]["players"][side]["prize"])
            opp_rem = len(obs["current"]["players"][1 - side]["prize"])
            _credit_prize_deltas(side, my_rem, opp_rem, samples, _my_rem_prev,
                                  _opp_rem_prev, diag)
            samples[side].append(s)
        obs = battle_select(selected)
        n_dec += 1
    battle_finish()

    # END-OF-GAME PRIZE RECONCILIATION. The loop above only credits a side's
    # LAST recorded sample the *next time that side acts* (it diffs the current
    # prize counts against the snapshot taken at that side's previous decision).
    # If the game ends on the exact move that takes the last prize -- which,
    # structurally, most games do, since taking the final prize IS how you win --
    # that side never gets another turn to trigger the check, so the highest
    # milestone (PRIZE_MILESTONES[5], 32% of the Sigma=1.00 shaping budget) is
    # silently dropped on precisely the game-deciding play, in both directions
    # (the learner's own winning KO, and the opponent's game-ending KO against
    # the learner). Re-run the same diff once more here against the FINAL prize
    # counts so the last sample of every side that has one gets its due credit
    # or penalty before the GAE pass below consumes samples[side][-1].cost.
    for side in range(2):
        if not samples[side]:
            continue
        final_my_rem = len(obs["current"]["players"][side]["prize"])
        final_opp_rem = len(obs["current"]["players"][1 - side]["prize"])
        _credit_prize_deltas(side, final_my_rem, final_opp_rem, samples,
                              _my_rem_prev, _opp_rem_prev, diag)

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
    # DIAGNOSTIC ONLY (untouched training path below). Mean magnitude of the
    # UNNORMALIZED advantage. Because the next line normalizes adv to
    # zero-mean/unit-std every batch, policy_loss oscillates around ~0 by
    # construction and is NOT a convergence signal. This raw magnitude DOES
    # trend down as the critic predicts returns better -- watch rawA + value_loss
    # for convergence, never policy_loss. Removing the normalization to "see
    # convergence" would destabilize PPO (variable step size per batch); keeping
    # it and logging the raw value gives the visibility with zero training risk.
    raw_adv_mag = float(adv.abs().mean())
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)

    minibatches = []
    for _na, idxs in groups.items():
        for c in range(0, len(idxs), MINIBATCH_SIZE):
            minibatches.append(idxs[c:c + MINIBATCH_SIZE])

    total_pl = total_vl = ent_sum = el_sum = gn_sum = 0.0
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
    return {
        "policy_loss":  total_pl / denom,
        "grad_norm":    gn_sum   / denom,
        "value_loss":   total_vl / denom,
        "entropy":      ent_sum  / denom,
        "entropy_loss": el_sum   / denom,
        "mean_return":  float(returns.mean()),
        "ret_std":      ret_std,
        "raw_adv_mag":  raw_adv_mag,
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
                # dead path with START_OPP_ROUND_MOD disabled, but this only ever
                # loads shxp_ckpt1.pth (the learner's own start) -- scale=5.0
                om = MyModel(D_MODEL, NUM_HEADS, D_FEEDFORWARD, NUM_LAYERS_ENCODER, NUM_LAYERS_DECODER,
                            policy_logit_scale=5.0); om.load_state_dict(sd); om.eval()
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
    state_dict, n_games, log_count, tag, opp_paths, opp_frac, xp_plan = args
    if log_count > 0:
        os.makedirs(LOG_DIR, exist_ok=True)
    m = MyModel(D_MODEL, NUM_HEADS, D_FEEDFORWARD, NUM_LAYERS_ENCODER, NUM_LAYERS_DECODER,
                policy_logit_scale=5.0)  # learner is scale=5.0; opponents (get_opp) are scale=5.0
    m.load_state_dict(state_dict)
    m.eval()
    opp_models = _get_opp_models(opp_paths) if opp_paths else []
    samples = []
    game_stats = []
    diag_totals = _empty_diag()
    for gi in range(n_games):
        do_log = gi < log_count
        gid = f"{tag}_{gi}" if do_log else None
        if xp_plan:
            slug = xp_plan[gi % len(xp_plan)]
            if slug == "garchomp_self":
                # TRUE self-play: learner vs ITSELF (this round's live weights).
                # opp_model=None -> both sides pilot PILOT_DECK and BOTH sides
                # collect samples, always full loss weight.
                res, prize_diff, diag = play_one_game(m, samples, log=do_log, game_id=gid)
            else:
                res, prize_diff, diag = play_one_game(m, samples, log=do_log, game_id=gid,
                                                      opp_model=get_opp(slug),
                                                      opp_deck=OPP_DECKS[slug],
                                                      learner_side=gi % 2)
        elif opp_models and random.random() < opp_frac:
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
    _plan = build_round_plan(seed=round_id)
    _off = 0; _slices = []
    for w in range(N_WORKERS):
        _slices.append(_plan[_off:_off + counts[w]]); _off += counts[w]
    args = [(state_dict, counts[w], log_counts[w], f"r{round_id}w{w}",
             opp_paths, opp_frac, _slices[w])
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
    _plan = build_round_plan(seed=round_id)
    _off = 0; _slices = []
    for w in range(N_WORKERS):
        _slices.append(_plan[_off:_off + counts[w]]); _off += counts[w]
    return [(state_dict, counts[w], log_counts[w], f"r{round_id}w{w}", opp_paths, opp_frac, _slices[w])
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

    model = MyModel(D_MODEL, NUM_HEADS, D_FEEDFORWARD, NUM_LAYERS_ENCODER, NUM_LAYERS_DECODER,
                    policy_logit_scale=5.0).to(device)  # learner: scale=5.0
    if RESUME_WEIGHTS:
        _load_model_weights(model, RESUME_WEIGHTS, map_location=device)
        print("resumed from checkpoint:", RESUME_WEIGHTS)
    elif BC_WEIGHTS:
        _load_model_weights(model, BC_WEIGHTS, map_location=device)
        print("warm-started from BC:", BC_WEIGHTS)
    else:
        print("WARNING: no weights found -- training from random init (expected: no v3 BC pass exists yet)")
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    print(f"IS_RESUME={IS_RESUME} | LR={LR:.1e} ENT={ENTROPY_COEF}->{ENTROPY_COEF_FINAL} "
          f"LOGIT_SCALE=learner:5.0/opponents:5.0 "
          f"1-in-{START_OPP_ROUND_MOD} rounds vs start ({100.0/START_OPP_ROUND_MOD:.0f}%)", flush=True)

    _bc_eval_model = None
    if BC_WEIGHTS:
        try:
            _bc_eval_model = MyModel(D_MODEL, NUM_HEADS, D_FEEDFORWARD, NUM_LAYERS_ENCODER, NUM_LAYERS_DECODER,
                                     policy_logit_scale=5.0).to(device)  # dead path (BC_WEIGHTS never resolves); plain-BC scale if ever live
            _load_model_weights(_bc_eval_model, BC_WEIGHTS, map_location=device)
            _bc_eval_model.eval()
            print("BC model loaded for eval", flush=True)
        except Exception as _e:
            print(f"BC eval model unavailable ({_e}); skipping BC eval", flush=True)
            _bc_eval_model = None

    _start_model = MyModel(D_MODEL, NUM_HEADS, D_FEEDFORWARD, NUM_LAYERS_ENCODER, NUM_LAYERS_DECODER,
                           policy_logit_scale=5.0).to(device)  # clone of the learner: scale=5.0
    _start_model.load_state_dict(model.state_dict())
    _start_model.eval()
    _ckpt_count = 1
    torch.save(model.state_dict(), OUT_DIR + "/shxp_ckpt1.pth")
    print("  saved out/shxp_ckpt1.pth", flush=True)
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
    _plot_gn     = [r["grad_norm"]    for r in _metrics_history]
    _plot_upd    = [r["update_step"]  for r in _metrics_history]
    os.makedirs(OUT_DIR, exist_ok=True)
    _metrics_path = os.path.join(OUT_DIR, METRICS_LOG_NAME)
    _metrics_is_new = not os.path.exists(_metrics_path)
    _metrics_file = open(_metrics_path, "a", newline="", encoding="utf-8")
    _metrics_writer = csv.writer(_metrics_file)
    if _metrics_is_new:
        _metrics_writer.writerow(["round", "games", "policy_loss", "value_loss", "entropy_loss",
                                   "grad_norm", "update_step"])
    print(f"training-curve log {'resumed' if _metrics_history else 'fresh'}: "
          f"{len(_metrics_history)} prior rounds -> out/{METRICS_LOG_NAME} "
          f"(plots refresh every {PLOT_EVERY} round(s) -> out/plot_{{policy,value,entropy}}_loss.png, "
          f"{OUT_DIR}/plot_grad_norm.png, out/plot_update_step.png)", flush=True)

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
        _opp = [OUT_DIR + "/shxp_ckpt1.pth"] if os.path.exists(OUT_DIR + "/shxp_ckpt1.pth") else []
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
              f"ret_std {m.get('ret_std',0):.3f} | rawA {m.get('raw_adv_mag',0):.4f} | draws {draws} | "
              f"steps {m.get('n_steps',0)} | "
              f"ecoef {ent_coef_now:.4f} | vs_start {'Y' if _is_start_round else 'N'} "
              f"(loss_w {_round_loss_weight:.3f})", flush=True)
        print(f"         timing | collect(wait) {_t_collect:6.1f}s | update {_t_update:6.1f}s | "
              f"round_wall {_round_wall:6.1f}s | {GAMES_PER_ROUND/max(_round_wall,1e-6):5.2f} games/s | "
              f"{1000.0*_round_wall/GAMES_PER_ROUND:6.1f} ms/game", flush=True)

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
        _metrics_writer.writerow([_cum_round, _cum_games,
                                   m.get("policy_loss", 0.0), m.get("value_loss", 0.0),
                                   m.get("entropy_loss", 0.0), _grad_norm_now, _update_step_now])
        _metrics_file.flush()
        _plot_rounds.append(_cum_round)
        _plot_games.append(_cum_games)
        _plot_pl.append(m.get("policy_loss", 0.0))
        _plot_vl.append(m.get("value_loss", 0.0))
        _plot_el.append(m.get("entropy_loss", 0.0))
        _plot_gn.append(_grad_norm_now)
        _plot_upd.append(_update_step_now)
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
        print(f"         reward diag | prize_bonus {diag_totals['prize_bonus_sum']:+.4f}"
                  f" | opp_prize_penalty {diag_totals['opp_prize_penalty_sum']:+.4f}", flush=True)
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
        if _bc_eval_model is not None and (rnd + 1) % BC_EVAL_EVERY == 0:
            wr, w, l, d = eval_vs_model_parallel(model, _bc_eval_model, EVAL_GAMES, pool)
            print(f"  eval vs BC:   {wr:.1%}  ({w}W-{l}L-{d}D)", flush=True)
            if wr > _best3_wr:
                if os.path.exists(OUT_DIR + "/shxp_best2.pth"):
                    os.replace(OUT_DIR + "/shxp_best2.pth", OUT_DIR + "/shxp_best1.pth")
                if os.path.exists(OUT_DIR + "/shxp_best3.pth"):
                    os.replace(OUT_DIR + "/shxp_best3.pth", OUT_DIR + "/shxp_best2.pth")
                torch.save(model.state_dict(), OUT_DIR + "/shxp_best3.pth")
                _best1_wr, _best2_wr, _best3_wr = _best2_wr, _best3_wr, wr
                print(f"  ** new peak BC {wr:.1%} -> best3.pth | best2={_best2_wr:.1%} best1={_best1_wr:.1%}", flush=True)
            elif wr > _best2_wr:
                if os.path.exists(OUT_DIR + "/shxp_best2.pth"):
                    os.replace(OUT_DIR + "/shxp_best2.pth", OUT_DIR + "/shxp_best1.pth")
                torch.save(model.state_dict(), OUT_DIR + "/shxp_best2.pth")
                _best1_wr, _best2_wr = _best2_wr, wr
                print(f"  ** new 2nd best BC {wr:.1%} -> best2.pth | best3={_best3_wr:.1%} best1={_best1_wr:.1%}", flush=True)
            elif wr > _best1_wr:
                torch.save(model.state_dict(), OUT_DIR + "/shxp_best1.pth")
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
                  f"(saved -> out/{TRUESKILL_STATE_NAME})", flush=True)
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

    torch.save(model.state_dict(), OUT_DIR + "/shxp_final.pth")
    print("done. final: out/shxp_final.pth")
    if rnd > 0:
        _save_anneal_state(_decay_frac)
        print(f"  saved final anneal state: decay_frac={_decay_frac:.4f} "
              f"(lr={lr_now:.2e}, ecoef={ent_coef_now:.4f}) -> out/{ANNEAL_STATE_NAME}", flush=True)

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

    if os.path.exists(OUT_DIR + "/shxp_best3.pth"):
        _best3_model = MyModel(D_MODEL, NUM_HEADS, D_FEEDFORWARD, NUM_LAYERS_ENCODER, NUM_LAYERS_DECODER,
                              policy_logit_scale=5.0).to(device)  # learner snapshot: scale=5.0
        _best3_sd = _load_weights(OUT_DIR + "/shxp_best3.pth", map_location=device)
        _best3_model.load_state_dict(_best3_sd); _best3_model.eval()
        wr, w, l, d = eval_vs_model(_best3_model, _start_model, PLAYOFF_GAMES)
        print(f"  best3 vs start:  {wr:.1%}  ({w}W-{l}L-{d}D) [{PLAYOFF_GAMES} games]", flush=True)
        candidates["best3"] = (wr, _best3_sd)
    else:
        print("  no best3.pth found -- skipping", flush=True)

    if os.path.exists(OUT_DIR + "/shxp_peak3.pth"):
        _peak3_model = MyModel(D_MODEL, NUM_HEADS, D_FEEDFORWARD, NUM_LAYERS_ENCODER, NUM_LAYERS_DECODER,
                              policy_logit_scale=5.0).to(device)  # learner snapshot: scale=5.0
        _peak3_sd = _load_weights(OUT_DIR + "/shxp_peak3.pth", map_location=device)
        _peak3_model.load_state_dict(_peak3_sd); _peak3_model.eval()
        wr, w, l, d = eval_vs_model(_peak3_model, _start_model, PLAYOFF_GAMES)
        print(f"  peak3 vs start:  {wr:.1%}  ({w}W-{l}L-{d}D) [{PLAYOFF_GAMES} games]", flush=True)
        candidates["peak3"] = (wr, _peak3_sd)
    else:
        print("  no peak3.pth found -- skipping", flush=True)

    _winner_name = max(candidates, key=lambda k: candidates[k][0])
    _winner_wr, _winner_sd = candidates[_winner_name]
    torch.save(_winner_sd, OUT_DIR + "/rr_model_v3.pth")
    print(f"  ** WINNER: {_winner_name} ({_winner_wr:.1%} vs start) -> saved as out/rr_model_v3.pth", flush=True)

    if _winner_name == "final":
        _winner_model = model
    else:
        _winner_model = MyModel(D_MODEL, NUM_HEADS, D_FEEDFORWARD, NUM_LAYERS_ENCODER, NUM_LAYERS_DECODER,
                               policy_logit_scale=5.0).to(device)  # learner snapshot: scale=5.0
        _winner_model.load_state_dict(_winner_sd); _winner_model.eval()

    generate_final_eval(_winner_model, _bc_eval_model, n_games=PLAYOFF_GAMES, save_games=5)
    _vis_logs = sorted(glob.glob(os.path.join(VIS_DIR, "*.json")))
    if _vis_logs:
        import zipfile as _zf
        with _zf.ZipFile(OUT_DIR + "/vis_logs_v3.zip", "w", _zf.ZIP_DEFLATED) as _z:
            for _f in _vis_logs:
                _z.write(_f, os.path.basename(_f))
        print(f"zipped {len(_vis_logs)} vis log(s) -> out/vis_logs_v3.zip", flush=True)


if __name__ == "__main__":
    main()
