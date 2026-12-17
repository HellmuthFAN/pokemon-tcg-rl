# -*- coding: utf-8 -*-
"""
Alakazam-HERO Behavioral Cloning, d_model sweep {32, 64, 128}.

Same pipeline as bc_train.py, but:
  * HERO_CARD = 743 (Alakazam)  -> clone ONLY the Abra/Alakazam side of each game,
    playing as the hero vs whatever the opponent brought (all ladder decks).
  * NO extra vector: standard 24-word encoder, nothing added.
  * Samples are built ONCE, then three independent BC models (d_model 32/64/128)
    are trained from scratch on the SAME train/val split -> apples-to-apples.
Outputs: out/rr_model_bc_alakazam_d{32,64,128}.pth
"""
import os, sys, json, gzip, glob, math, random, time
import numpy as np
import torch
import torch.nn.functional as F

import alphazero as az
from alphazero import (get_encoder_input, get_decoder_input, enumerate_actions,
                       MyModel, LearnInput, to_observation_class, PILOT_DECK, POLICY_TEMP)

device = az.device
print("device:", device)

# ── config ──────────────────────────────────────────────────────────────────
LOG_DIR      = os.environ.get("BC_LOG_DIR", "out/logs")
VAL_FRAC     = float(os.environ.get("VAL_FRAC", 0.15))
BATCH_SIZE   = int(os.environ.get("BC_BATCH", 256))
LR           = float(os.environ.get("BC_LR", 1e-3))
WEIGHT_DECAY = float(os.environ.get("BC_WD", 1e-4))
MAX_EPOCHS   = int(os.environ.get("BC_EPOCHS", 40))
PATIENCE     = int(os.environ.get("BC_PATIENCE", 4))
VALUE_COEF   = float(os.environ.get("BC_VALUE_COEF", 0.5))
ENT_BONUS    = float(os.environ.get("BC_ENT_BONUS", 0.02))
ENT_FLOOR    = float(os.environ.get("BC_ENT_FLOOR", 0.30))
HERO_CARD    = int(os.environ.get("BC_HERO_CARD", 743))          # 743 = Alakazam
D_MODELS     = [int(x) for x in os.environ.get("BC_D_MODELS", "128,64,32").split(",")]
os.makedirs("out", exist_ok=True)

def load_log(p):
    return json.loads(gzip.decompress(open(p, "rb").read()).decode("utf-8"))

files = sorted(glob.glob(os.path.join(LOG_DIR, "*.json.gz")))
assert files, f"no logs found in {LOG_DIR}"
print(f"found {len(files)} log files; HERO_CARD={HERO_CARD}; d_models={D_MODELS}")

# ── deck proxy / exact decks (identical to bc_train.py) ───────────────────────
def _card_ids(container):
    out = []
    for c in (container or []):
        if not c: continue
        cid = c.get("id")
        if cid is not None: out.append(cid)
        for k in ("energyCards", "tools"):
            for e in (c.get(k) or []):
                if e and e.get("id") is not None: out.append(e["id"])
    return out

def deck_proxy(replay, i):
    seen = set()
    for pair in replay.get("steps", []):
        rec = pair[i] if i < len(pair) else None
        if not rec or not rec.get("observation"): continue
        cur = rec["observation"].get("current")
        if cur is None: continue
        ps = cur["players"][cur["yourIndex"]]
        for z in ("hand", "discard"):
            for c in (ps.get(z) or []):
                if c and c.get("id") is not None: seen.add(c["id"])
        for c in _card_ids(ps.get("active")) + _card_ids(ps.get("bench")): seen.add(c)
    return list(seen) if seen else list(PILOT_DECK)

def side_decks(rep):
    d = {0: None, 1: None}
    for pair in rep.get("steps", [])[:8]:
        for i, rec in enumerate(pair):
            if rec and isinstance(rec.get("action"), list) and len(rec["action"]) == 60 and d.get(i) is None:
                d[i] = rec["action"]
    return d

class BCS:
    __slots__ = ("enc", "dec", "target", "n", "val", "grp")
    def __init__(s, enc, dec, target, n, val, grp):
        s.enc = enc; s.dec = dec; s.target = target; s.n = n; s.val = val; s.grp = grp

def build_samples(files):
    samples = []; t0 = time.time(); bad = 0; hero_games = 0
    for gi, p in enumerate(files):
        try:
            rep = load_log(p)
        except Exception:
            bad += 1; continue
        rewards = rep.get("rewards") or [0, 0]
        sdecks = side_decks(rep)
        hero_here = False
        for i in (0, 1):
            if HERO_CARD and (not sdecks[i] or HERO_CARD not in sdecks[i]):
                continue
            hero_here = True
            R = [pair[i] for pair in rep.get("steps", [])
                 if i < len(pair) and pair[i] and pair[i].get("observation")
                 and pair[i]["observation"].get("current") is not None]
            deck = sdecks[i]
            for k in range(len(R) - 1):
                obs_d = R[k]["observation"]; act = R[k + 1].get("action")
                if not act: continue
                opts = (obs_d.get("select") or {}).get("option") or []
                if len(opts) <= 1: continue
                obs = to_observation_class(obs_d)
                actions = enumerate_actions(obs)
                if len(actions) <= 1: continue
                cset = sorted(act)
                target = next((t for t, a in enumerate(actions) if sorted(a) == cset), None)
                if target is None or target >= 64: continue
                if deck is None: deck = deck_proxy(rep, i)
                enc = get_encoder_input(obs, deck)
                dec = get_decoder_input(obs, actions)
                val = max(-1.0, min(1.0, float(rewards[i]) if i < len(rewards) else 0.0))
                samples.append(BCS(enc, dec, target, min(len(actions), 64), val, gi))
        if hero_here: hero_games += 1
        if (gi + 1) % 200 == 0:
            print(f"  encoded {gi+1}/{len(files)} games, {len(samples)} samples, {bad} corrupt ({time.time()-t0:.0f}s)", flush=True)
    print(f"  hero (card {HERO_CARD}) appeared in {hero_games} games; skipped {bad} corrupt", flush=True)
    return samples

print("\nbuilding samples (once)...")
samples = build_samples(files)
print(f"total samples: {len(samples)}")
assert samples, "no hero samples built -- check HERO_CARD"

# ── grouped split by episode (shared across all d_models) ─────────────────────
groups = sorted({s.grp for s in samples})
random.Random(0).shuffle(groups)
n_val = max(1, int(len(groups) * VAL_FRAC))
val_groups = set(groups[:n_val])
train0 = [s for s in samples if s.grp not in val_groups]
val    = [s for s in samples if s.grp in val_groups]
print(f"split: {len(train0)} train / {len(val)} val  ({len(val_groups)} held-out games)")

def make_batch(bs):
    ie = LearnInput(); idc = LearnInput(); mask = []; tgt = []; vals = []
    for s in bs:
        ie.add(s.enc); idc.add(s.dec)
        for _ in range(s.n): mask.append(1.0)
        for _ in range(64 - s.n):
            mask.append(0.0); idc.offset.append(len(idc.index))
        tgt.append(s.target); vals.append(s.val)
    T = lambda x, d: torch.tensor(x, dtype=d, device=device)
    return (T(ie.index, torch.int32), T(ie.value, torch.float32), T(ie.offset, torch.int32),
            T(idc.index, torch.int32), T(idc.value, torch.float32), T(idc.offset, torch.int32),
            T(mask, torch.float32).view(len(bs), 64), T(tgt, torch.long), T(vals, torch.float32))

def losses(model, bs):
    ie, ve, oe, idi, idv, ido, mask, tgt, vals = make_batch(bs)
    value, pol = model(ie, ve, oe, idi, idv, ido)
    logits = (pol * POLICY_TEMP).masked_fill(mask == 0, -1e9)
    logp = F.log_softmax(logits, dim=1)
    ce = F.nll_loss(logp, tgt)
    vmse = ((value.view(-1) - vals) ** 2).mean()
    probs = logp.exp()
    ent = -(probs * logp.clamp(min=-30)).sum(1).mean()
    norm_ent = (ent / math.log(max(2, int(mask.sum(1).float().mean().item())))).item()
    acc = (logits.argmax(1) == tgt).float().mean().item()
    return ce, vmse, ent, norm_ent, acc

def train_one(d_model, out_path):
    print(f"\n{'='*60}\n=== training d_model={d_model} -> {out_path}\n{'='*60}", flush=True)
    torch.manual_seed(0)
    model = MyModel(d_model, 2, 256, 1, 1).to(device)
    nparam = sum(p.numel() for p in model.parameters())
    print(f"params: {nparam:,}")
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    def run_val():
        model.eval(); tot_ce = tot_acc = n = 0.0
        with torch.inference_mode():
            for i in range(0, len(val), BATCH_SIZE):
                bs = val[i:i+BATCH_SIZE]
                if not bs: continue
                ce, _, _, _, acc = losses(model, bs)
                tot_ce += ce.item() * len(bs); tot_acc += acc * len(bs); n += len(bs)
        return tot_ce / max(n, 1), tot_acc / max(n, 1)

    best_val = float("inf"); bad = 0; best_acc = 0.0
    train = list(train0)
    for epoch in range(MAX_EPOCHS):
        model.train(); random.shuffle(train)
        tce = tvm = tne = 0.0; nb = 0
        for i in range(0, len(train) - BATCH_SIZE + 1, BATCH_SIZE):
            bs = train[i:i+BATCH_SIZE]
            ce, vmse, ent, ne, _ = losses(model, bs)
            loss = ce + VALUE_COEF * vmse - ENT_BONUS * ent
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            tce += ce.item(); tvm += vmse.item(); tne += ne; nb += 1
        nb = max(nb, 1)
        vce, vacc = run_val()
        flag = "  <== entropy LOW" if (tne / nb) < ENT_FLOOR else ""
        print(f"epoch {epoch:2d} | train ce {tce/nb:.4f} v {tvm/nb:.4f} normH {tne/nb:.3f}{flag} "
              f"| val ce {vce:.4f} acc {vacc:.1%}", flush=True)
        if vce < best_val - 1e-4:
            best_val = vce; best_acc = vacc; bad = 0
            torch.save({k: v.cpu().clone() for k, v in model.state_dict().items()}, out_path)
            print(f"   ** new best val ce {vce:.4f} acc {vacc:.1%} -> saved", flush=True)
        else:
            bad += 1
            if bad >= PATIENCE:
                print(f"   early stop after {PATIENCE} stale epochs", flush=True); break
    print(f"done d_model={d_model}: best val ce {best_val:.4f}, acc {best_acc:.1%}, params {nparam:,}")
    return dict(d_model=d_model, val_ce=best_val, val_acc=best_acc, params=nparam, path=out_path)

results = []
for d in D_MODELS:
    results.append(train_one(d, f"out/rr_model_bc_alakazam_d{d}.pth"))

print("\n\n================ SUMMARY (Alakazam hero BC) ================")
print(f"{'d_model':>8} {'params':>12} {'val_ce':>9} {'val_acc':>9}   file")
for r in sorted(results, key=lambda x: x['d_model']):
    print(f"{r['d_model']:>8} {r['params']:>12,} {r['val_ce']:>9.4f} {r['val_acc']:>8.1%}   {r['path']}")
