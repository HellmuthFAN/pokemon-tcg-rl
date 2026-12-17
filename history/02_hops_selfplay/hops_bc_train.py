"""
═══════════════════════════════════════════════════════════════════════════════
 HOP'S SNORLAX — POLICY-ONLY BEHAVIOR-CLONING HEAD START
═══════════════════════════════════════════════════════════════════════════════
 Trains ONLY MyModel's policy (decoder) head on bc_hops.pkl.gz (15,431 samples,
 241 hero-side games of strong Hop's Snorlax/Trevenant play). The value head
 (encoder_fc) is deliberately left untouched here -- self-play (hops_selfplay.py)
 bootstraps the value head from scratch via TD(lambda); a BC value target from
 win/loss would be confounded (a move made while already losing isn't bad just
 because the game was eventually lost).

 Target construction (per earlier discussion): chosen candidate k -> +0.8,
 every other candidate -> -0.8 (softened off +-1.0 so the tanh output doesn't
 saturate). This drops directly into the SAME training step self-play already
 uses (Huber loss on the decoder, masked to each sample's real candidate count)
 -- so the resulting checkpoint warm-starts hops_selfplay.py with zero glue code.

 Guardrails against overtraining (tanh saturation / collapsed policy entropy):
   - validation split by TEAM (not by sample) so no board-state leaks between
     train/val -- different teams play different games entirely
   - early stop when val loss stops improving for PATIENCE epochs
   - low epoch cap as a blunt backstop
   - policy entropy tracked every epoch; stop if it collapses below ENTROPY_FLOOR

 Run locally (no Kaggle needed -- this is a small dataset / tiny model):
   pip install torch --index-url https://download.pytorch.org/whl/cu121
   python hops_bc_train.py
═══════════════════════════════════════════════════════════════════════════════
"""
import os, sys, gzip, pickle, random, math, collections
import torch

sys.path.insert(0, "_cgtest")
from cg.api import all_attack, all_card_data, SelectContext

DATA          = "bc_hops.pkl.gz"
OUT_CKPT      = "out/rr_model_bc_hops.pth"
BATCH_SIZE    = 128
MAX_EPOCHS    = 12
PATIENCE      = 2
SOFT_TARGET   = 0.8
VAL_FRACTION  = 0.15
ENTROPY_FLOOR = 0.15     # avg normalized entropy below this => policy collapsing, stop
LR            = 1e-4

os.makedirs("out", exist_ok=True)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device:", device)

# ═════════════════════════════════════════════════════════════════════════════
# MODEL (verbatim from ptcg_main.py / hops_selfplay.py)
# ═════════════════════════════════════════════════════════════════════════════
all_card   = all_card_data()
card_count = max(all_card, key=lambda c: c.cardId).cardId + 1
attack_count = max(all_attack(), key=lambda a: a.attackId).attackId + 1
num_words_encoder    = 24
encoder_size         = 22000
decoder_main_feature = 8
decoder_attack_offset = 14
decoder_card_offset   = decoder_attack_offset + attack_count
decoder_size = decoder_card_offset + (1 + decoder_main_feature + SelectContext.RECOVER_SPECIAL_CONDITION) * card_count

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
        p = self.decoder_bag(idc, odc, vdc).reshape(batch, -1, self.d_model).transpose(0, 1)
        for layer in self.decoder:
            p = layer(p, enc)
        p = torch.tanh(self.decoder_fc(p).transpose(0, 1).view(batch, -1))
        return p   # value head intentionally not returned/used during BC

model = MyModel(128, 2, 256, 1, 1).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
loss_fn = torch.nn.HuberLoss(reduction="none", delta=0.1)   # matches self-play's decoder loss shape

class LearnInput:
    def __init__(self): self.index = []; self.value = []; self.offset = []
    def add(self, idx_val_off):
        idx, val, off = idx_val_off
        base = len(self.index)
        self.index.extend(idx); self.value.extend(val)
        self.offset.extend(o + base for o in off)

# ═════════════════════════════════════════════════════════════════════════════
# LOAD DATA + SOFT TARGETS + TEAM-HELD-OUT VAL SPLIT
# ═════════════════════════════════════════════════════════════════════════════
with gzip.open(DATA, "rb") as f:
    samples = pickle.load(f)
print(f"loaded {len(samples)} samples from {DATA}")

n_before = len(samples)
samples = [s for s in samples if s["won"]]
print(f"filtered to won==True only: {len(samples)}/{n_before} samples kept "
      f"(this is the actual 'strong play' filter -- without it BC clones losing-side "
      f"moves as if they were correct)")

teams = sorted(set(s["team"] for s in samples))
random.Random(0).shuffle(teams)
n_val_teams = max(1, round(len(teams) * VAL_FRACTION))
val_teams = set(teams[:n_val_teams])
train_samples = [s for s in samples if s["team"] not in val_teams]
val_samples   = [s for s in samples if s["team"] in val_teams]
print(f"teams: {len(teams)} total, {len(val_teams)} held out for val -> {val_teams}")
print(f"train samples: {len(train_samples)}, val samples: {len(val_samples)}")

def run_epoch(data, train: bool):
    if train: random.shuffle(data)
    total_loss = 0.0; total_n = 0; total_entropy = 0.0; n_batches = 0
    for i in range(0, len(data) - BATCH_SIZE + 1, BATCH_SIZE):
        batch = data[i:i + BATCH_SIZE]
        # build encoder batch too (model needs SOME encoder input -- reuse the batch's own states)
        input_enc = LearnInput()
        for s in batch: input_enc.add(s["enc"])
        mask = []; label_dec = []
        input_dec = LearnInput()
        for s in batch:
            input_dec.add(s["dec"])
            n, k = s["n"], s["k"]
            policy = [-SOFT_TARGET] * n
            policy[k] = SOFT_TARGET
            label_dec.extend(policy)
            mask.extend([1.0] * n)
            for _ in range(64 - n):
                mask.append(0.0); label_dec.append(0.0); input_dec.offset.append(len(input_dec.index))
        bs = len(batch)
        mask_t  = torch.tensor(mask, dtype=torch.float32, device=device).view(bs, -1)
        lab_t   = torch.tensor(label_dec, dtype=torch.float32, device=device).view(bs, -1)

        if train: optimizer.zero_grad()
        out_dec = model(
            torch.tensor(input_enc.index, dtype=torch.int32, device=device),
            torch.tensor(input_enc.value, dtype=torch.float32, device=device),
            torch.tensor(input_enc.offset, dtype=torch.int32, device=device),
            torch.tensor(input_dec.index, dtype=torch.int32, device=device),
            torch.tensor(input_dec.value, dtype=torch.float32, device=device),
            torch.tensor(input_dec.offset, dtype=torch.int32, device=device))
        loss = (loss_fn(out_dec, lab_t) * mask_t).sum() / float(bs)
        if train:
            loss.backward(); optimizer.step()

        with torch.no_grad():
            probs = torch.softmax(out_dec * 10.0 * mask_t + (1 - mask_t) * -1e9, dim=1)
            ent = -(probs * torch.log(probs.clamp_min(1e-9))).sum(dim=1)
            max_ent = torch.log(mask_t.sum(dim=1).clamp_min(1.0))
            norm_ent = (ent / max_ent.clamp_min(1e-9)).mean().item()

        total_loss += loss.item() * bs; total_n += bs
        total_entropy += norm_ent; n_batches += 1
    return total_loss / max(total_n, 1), total_entropy / max(n_batches, 1)

# ═════════════════════════════════════════════════════════════════════════════
# TRAIN LOOP
# ═════════════════════════════════════════════════════════════════════════════
best_val = float("inf"); best_state = None; bad_epochs = 0
for epoch in range(1, MAX_EPOCHS + 1):
    train_loss, train_ent = run_epoch(train_samples, train=True)
    with torch.no_grad():
        val_loss, val_ent = run_epoch(val_samples, train=False)
    print(f"epoch {epoch}: train_loss={train_loss:.4f} ent={train_ent:.3f}  "
          f"val_loss={val_loss:.4f} ent={val_ent:.3f}", flush=True)

    if val_ent < ENTROPY_FLOOR:
        print(f"STOP: val policy entropy {val_ent:.3f} < floor {ENTROPY_FLOOR} (collapsing)")
        break
    if val_loss < best_val - 1e-4:
        best_val = val_loss; best_state = {k: v.clone() for k, v in model.state_dict().items()}
        bad_epochs = 0
    else:
        bad_epochs += 1
        if bad_epochs >= PATIENCE:
            print(f"STOP: val loss hasn't improved for {PATIENCE} epochs")
            break

if best_state is not None:
    model.load_state_dict(best_state)
torch.save(model.state_dict(), OUT_CKPT)
print(f"\nsaved BC head-start -> {OUT_CKPT}  (best val_loss={best_val:.4f})")
print("NOTE: value head (encoder_fc) was never trained here -- self-play will learn it from scratch.")
