# -*- coding: utf-8 -*-
"""Per-deck behavior-cloning trainer.

Loads a compact .npz dataset (bc_store) if present, else the legacy .pkl.
Trains a MyModel policy to imitate the expert's chosen decoder-group
(cross-entropy) plus a value head regressed to the game outcome. Saves
bc_models/<slug>.pth -- architecture matches arihan_ppo_v3.py exactly.

Batching: examples are bucketed by decoder group-count (the policy head width)
so a whole bucket forwards as one (batch, n_groups) tensor. Encoder = 24 words.

Usage:  python bc_train_deck.py <slug> [EPOCHS] [BATCH]
Env:    BC_DATA_DIR (default bc_data), BC_LR, BC_VALUE_COEF, POLICY_LOGIT_SCALE

Defaults changed 2026-07-23: POLICY_LOGIT_SCALE 5.0->1.0, BC_VALUE_COEF 0.5->0.8.
The old scale=5.0 let plain cross-entropy (no entropy term, no label smoothing)
saturate the policy tanh to ~1.0/0.0 softmax every time -- dead gradients at
the rails, which is also why entropy annealing in crossplay never revived
diversity in checkpoints resumed from these BC weights. scale=1.0 means a
10-nat raw logit gap only produces a 2-nat post-tanh gap (softmax ratio ~7.4:1
instead of ~22000:1), keeping the network off the dead zone. This default is
LOCAL to this script's own process (set before bc_common is imported) --
eval/round-robin scripts that import bc_common separately still get its own
default of 5.0, so nothing already trained under scale=5.0 is affected.
"""
import io, os, sys, pickle, random, collections

try: sys.stdout.reconfigure(encoding='utf-8', errors='replace')
except Exception: pass
HERE = r'C:\Users\Riyan\Downloads'
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '_sub32'))

os.environ.setdefault('POLICY_LOGIT_SCALE', '1.0')

import numpy as np
import torch
import bc_common as C
import bc_store

SLUG = sys.argv[1]
EPOCHS = int(sys.argv[2]) if len(sys.argv) > 2 else 6
MAXBATCH = int(sys.argv[3]) if len(sys.argv) > 3 else 256
LR = float(os.environ.get('BC_LR', '3e-4'))
VALUE_COEF = float(os.environ.get('BC_VALUE_COEF', '0.8'))
LABEL_SMOOTHING = float(os.environ.get('BC_LABEL_SMOOTHING', '0.0'))
DATA_DIR = os.environ.get('BC_DATA_DIR', 'bc_data')
OUT_DIR = os.environ.get('BC_OUT_DIR', 'bc_models')
random.seed(0); torch.manual_seed(0)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# BC_DATA_DIR may be a comma-separated list; sources are read in place (no copy),
# so combining windows costs no extra RAM beyond the data itself.
sources = []          # list of (kind, obj)
counts = []
for dd in DATA_DIR.split(','):
    dd = dd.strip()
    if not dd: continue
    npz = os.path.join(HERE, dd, f'{SLUG}.npz')
    pkl = os.path.join(HERE, dd, f'{SLUG}.pkl')
    if os.path.exists(npz):
        ds = bc_store.Dataset(npz); sources.append(('npz', ds)); counts.append((dd, len(ds)))
    elif os.path.exists(pkl):
        d = pickle.load(open(pkl, 'rb'))
        sources.append(('pkl', d['examples'])); counts.append((dd, len(d['examples'])))
if not sources:
    raise SystemExit(f'no data for {SLUG} in {DATA_DIR}')

index = []            # (source_i, local_k)
ng_list = []
dec_size = C.NEW_DECODER_SIZE
for si, (kind, obj) in enumerate(sources):
    if kind == 'npz':
        dec_size = obj.meta.get('dec_size', dec_size)
        for k in range(len(obj)): index.append((si, k))
        ng_list.append(np.asarray(obj.ng, np.int32))
    else:
        for k in range(len(obj)): index.append((si, k))
        ng_list.append(np.array([e[3] for e in obj], np.int32))
ngs = np.concatenate(ng_list) if ng_list else np.zeros(0, np.int32)
N = len(index)

def getter(g):
    si, k = index[g]
    kind, obj = sources[si]
    return obj.get(k) if kind == 'npz' else obj[k]

print(f'[{SLUG}] {N} pairs from {counts}, device={device}, dec_size={dec_size}, '
      f'policy_logit_scale={C.POLICY_LOGIT_SCALE}, value_coef={VALUE_COEF}, label_smoothing={LABEL_SMOOTHING}', flush=True)

# split 95/5
idx = list(range(N)); random.shuffle(idx)
nval = max(1, N // 20)
val_idx, train_idx = idx[:nval], idx[nval:]

def bucketize(ids):
    b = collections.defaultdict(list)
    for k in ids: b[int(ngs[k])].append(k)
    return b
train_b, val_b = bucketize(train_idx), bucketize(val_idx)

def make_batches(buckets, bs, shuffle):
    out = []
    for ng, ids in buckets.items():
        if ng < 1: continue
        ids = list(ids)
        if shuffle: random.shuffle(ids)
        for i in range(0, len(ids), bs):
            out.append(ids[i:i + bs])
    if shuffle: random.shuffle(out)
    return out

def collate(ids):
    ei = []; ev = []; eo = []; di = []; dv = []; do = []; lab = []; out = []
    eb = 0; db = 0
    for k in ids:
        (a_i, a_v, a_o), (b_i, b_v, b_o), lb, ng, oc = getter(k)
        ei.append(np.asarray(a_i)); ev.append(np.asarray(a_v))
        eo.append(np.asarray(a_o, np.int64) + eb); eb += len(a_i)
        di.append(np.asarray(b_i)); dv.append(np.asarray(b_v))
        do.append(np.asarray(b_o, np.int64) + db); db += len(b_i)
        lab.append(lb); out.append(oc)
    t = lambda a, dt: torch.as_tensor(a, dtype=dt, device=device)
    return (t(np.concatenate(ei), torch.int32), t(np.concatenate(ev), torch.float32),
            t(np.concatenate(eo), torch.int32),
            t(np.concatenate(di), torch.int32), t(np.concatenate(dv), torch.float32),
            t(np.concatenate(do), torch.int32),
            t(np.asarray(lab), torch.long), t(np.asarray(out, np.float32), torch.float32), len(ids))

model = C.MyModel(128, 4, 256, 2, 1, dec_size).to(device)
opt = torch.optim.Adam(model.parameters(), lr=LR)
use_amp = device.type == 'cuda'

def run_epoch(batches, train_mode):
    model.train(train_mode)
    tl = tc = tn = 0; tv = 0.0
    for ids in batches:
        e_i, e_v, e_o, d_i, d_v, d_o, lab, out, bs = collate(ids)
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=use_amp):
            value, policy = model(e_i, e_v, e_o, d_i, d_v, d_o)
            policy = policy.float(); value = value.float()
            ploss = torch.nn.functional.cross_entropy(policy, lab, label_smoothing=LABEL_SMOOTHING)
            vloss = torch.nn.functional.mse_loss(value.view(-1), out)
            loss = ploss + VALUE_COEF * vloss
        if train_mode:
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        tl += ploss.item() * bs; tv += vloss.item() * bs
        tc += (policy.argmax(1) == lab).sum().item(); tn += bs
    return tl / max(tn, 1), tc / max(tn, 1), tv / max(tn, 1)

os.makedirs(os.path.join(HERE, OUT_DIR), exist_ok=True)
best = 0.0
for epoch in range(1, EPOCHS + 1):
    trl, tra, trv = run_epoch(make_batches(train_b, MAXBATCH, True), True)
    with torch.no_grad():
        vl, va, vv = run_epoch(make_batches(val_b, MAXBATCH, False), False)
    print(f'  epoch {epoch}/{EPOCHS}  train: ce={trl:.3f} acc={tra:.3f}  val: ce={vl:.3f} acc={va:.3f} vmse={vv:.3f}', flush=True)
    if va >= best:
        best = va
        torch.save(model.state_dict(), os.path.join(HERE, OUT_DIR, f'{SLUG}.pth'))
print(f'[{SLUG}] done. best val_acc={best:.3f}  saved {OUT_DIR}/{SLUG}.pth', flush=True)
