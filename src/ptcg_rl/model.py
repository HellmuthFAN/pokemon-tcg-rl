# -*- coding: utf-8 -*-
"""The network: 25-word encoder + masked [VALUE] token + decoder over legal moves.

  MyModel        EmbeddingBag(27000,128) -> 2 x TransformerEncoderLayer(4 heads, FFN 256)
                 EmbeddingBag(decoder rows,128) -> 2 x DecoderLayer(cross-attn -> self-attn -> FFN)
  CrossplayModel adds the learned [VALUE] token (one-way attention mask) + 2-layer value head,
                 and LayerNorms every move word before it queries the board.

Lines are verbatim from the shipped bc_common_v88.py.
"""
import os
import torch
from .encoding.layout import encoder_size, num_words_encoder


# v83forkdropout: neither the encoder (hardcoded dropout=0 below) nor the
# decoder (DecoderLayer never had ANY nn.Dropout at all, stock or custom) had
# any dropout anywhere in this file before this fork. Added properly, not
# just flipped a flag: dropout on attention weights themselves (both encoder
# self-attn and decoder CA/SA, via MultiheadAttention's own dropout arg) AND
# on each sub-block's OUTPUT before it joins the residual (matching stock
# nn.TransformerEncoderLayer's own placement: after attention, inside the FFN
# between the two linears, and after the FFN). Safe under ReZero: at
# res_scale=0 (its init value), res + res_scale*dropout(y) == res regardless
# of what dropout does to y, so this cannot break the "decoder is an exact
# identity at step 0, a BC checkpoint plays unchanged" property.
# model.train()/model.eval() (already called correctly by bc_train_v83.py's
# run()) is what turns this on/off -- PyTorch's dropout layers check
# self.training automatically, no extra wiring needed for BC. NOTE: this WAS
# used further down in this file's PPO loop, and that script does NOT call
# model.eval() before every act()/rollout call -- the learner sits in default
# training=True for its entire self-play collection, so at any nonzero p this
# adds noise to REAL GAMEPLAY, not just the gradient step. Rather than bolt on
# the eval()/train() toggling discipline that would require, DROPOUT's default
# is zeroed here instead: this is a DELIBERATE deviation from the byte-for-byte
# v85 splice above (v85's own default is 0.1) -- requested for league training.
# BC_DROPOUT is still honoured, so a bc_train-style caller can still opt back
# in explicitly; nothing about the module STRUCTURE changes (every nn.Dropout /
# MultiheadAttention(dropout=...) stays in the graph, state_dict keys and a BC
# checkpoint's compatibility are unaffected), only its probability is 0 -- an
# exact no-op regardless of train()/eval() state, which also sidesteps the
# eval()-never-called hazard above rather than papering over it.
DROPOUT = float(os.environ.get('BC_DROPOUT', 0.0))


class DecoderLayer(torch.nn.Module):
    """cross-attention -> SELF-attention -> FFN, as grimmsnarl_v11 had.

    The self-attention is INSIDE the layer, so with 2 decoder layers the action
    words route between each other twice and an FFN processes the result each
    time. The earlier v75 shape (2x cross, then one trailing attention-only
    layer) gave one routing pass and no FFN after it.

    res_scale is zero-init, so the block is an exact identity at step 0 and a BC
    checkpoint -- which has no self_attn keys at all -- loads and plays unchanged.
    """
    def __init__(self, d_model, num_heads, d_feedforward, dropout=0.0):
        super().__init__()
        self.attention = torch.nn.MultiheadAttention(d_model, num_heads, dropout=dropout)
        self.self_attn = torch.nn.MultiheadAttention(d_model, num_heads, dropout=dropout)
        self.res_scale = torch.nn.Parameter(torch.zeros(1))
        self.fc1 = torch.nn.Linear(d_model, d_feedforward)
        self.fc2 = torch.nn.Linear(d_feedforward, d_model)
        self.norm1 = torch.nn.LayerNorm(d_model)
        self.norm2 = torch.nn.LayerNorm(d_model)
        self.drop_ca = torch.nn.Dropout(dropout)     # after cross-attention output
        self.drop_sa = torch.nn.Dropout(dropout)      # after self-attention output (inside the ReZero gate)
        self.drop_ffn = torch.nn.Dropout(dropout)     # inside FFN, after the ReLU
        self.drop_out = torch.nn.Dropout(dropout)     # after the FFN's second linear
    def forward(self, x, encoder_out, key_padding_mask=None):
        y, _ = self.attention(x, encoder_out, encoder_out, need_weights=False)
        res = self.norm1(x + self.drop_ca(y))
        y, _ = self.self_attn(res, res, res, need_weights=False,
                              key_padding_mask=key_padding_mask)
        res = res + self.res_scale * self.drop_sa(y)
        y = torch.nn.functional.relu(self.fc1(res))
        y = self.drop_ffn(y)
        y = self.fc2(y)
        y = self.drop_out(y)
        return self.norm2(res + y)

POLICY_LOGIT_SCALE = float(os.environ.get('POLICY_LOGIT_SCALE', 5.0))
VALUE_SCALE = 6.0

class MyModel(torch.nn.Module):
    def __init__(self, d_model, num_heads, d_feedforward, num_layers_encoder, num_layers_decoder, dec_size):
        super().__init__()
        self.d_model = d_model
        self.encoder_bag = torch.nn.EmbeddingBag(encoder_size, d_model, mode="sum")
        enc = torch.nn.TransformerEncoderLayer(d_model, num_heads, d_feedforward, DROPOUT)
        self.encoder = torch.nn.TransformerEncoder(enc, num_layers_encoder, enable_nested_tensor=False)
        self.encoder_fc = torch.nn.Linear(d_model, 1)
        self.decoder_bag = torch.nn.EmbeddingBag(dec_size, d_model, mode="sum")
        self.decoder = torch.nn.ModuleList(DecoderLayer(d_model, num_heads, d_feedforward, dropout=DROPOUT) for _ in range(num_layers_decoder))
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
# VALUE_SCALE (6.0, used by MyModel), and the regex renamed the STRING
# inside os.environ.get too -- so `set VALUE_SCALE=...` was silently
# ignored. The variable stays renamed; the env key does not.
# 3.0, matching garchomp_v8/v10 and grimmsnarl_v11 -- NOT 2.0.
# The head computes S*tanh(x/S). With prize shaping working, a decisive win
# returns EXACTLY +-2.0 (WIN_REWARD 1.0 + PRIZE_MILESTONES summing to 1.0), and
# S*tanh(x/S) reaches S only as x -> infinity, so at S=2.0 the most common
# extreme target sits on the asymptote where the gradient is zero:
#     S=2.0  target 1.85 -> grad 0.144 | target 2.00 -> grad 0.000
#     S=3.0  target 1.85 -> grad 0.620 | target 2.00 -> grad 0.556
# The old comment ("2.0 is the exact reward range") had it backwards: the scale
# must sit ABOVE the range. Harmless until the prize counter was fixed, because
# returns never exceeded +-1 while the shaping was dead.
RL_VALUE_SCALE = float(os.environ.get('VALUE_SCALE', 3.0))

MASK_FILL = -1e9   # finite, so exp() underflows to 0 without NaN


class CrossplayModel(torch.nn.Module):
    def __init__(self, dec_size):
        super().__init__()
        self.base = MyModel(128, 4, 256, 2, 2, dec_size)
        # NOTE: the old trailing SelfAttnLayer is gone. It wrapped its output in a
        # FRESH LayerNorm, so at res_scale=0 it returned norm(x), NOT x -- measured
        # max|sa(x)-x| = 3.70 on real activations. It was never the identity the
        # comment claimed, and it silently renormalised the BC policy at step 0.
        # Self-attention now lives inside DecoderLayer, on the existing residual
        # stream, exactly as grimmsnarl_v11 had it.
        # Learned value token, as garchomp_v10 / grimmsnarl_v69 had and the
        # BC-derived bc_common_v70/v75 line dropped. v75's critic was a single
        # Linear on the MEAN of the 26 encoder words -- the weakest possible
        # read-out, and it showed: explained variance stuck ~0.5 with 22-39% of
        # the rare outcome never predicted. This token ATTENDS to the board and
        # is read by a 2-layer head instead.
        # Board word vectors come out of EmbeddingBag with norm ~12 (measured:
        # mean 12.21). At the v8/v11 init of randn*0.02 the value token's norm is
        # 0.19 -- 64x quieter -- and attention compares magnitudes, so its
        # attention over the 27 board words is 97.5% of MAXIMUM entropy: an
        # almost perfectly flat average. That is the exact behaviour the token
        # was added to replace. randn alone gives norm ~sqrt(128) = 11.3, which
        # matches the board and reaches 88% entropy (max weight 0.14 vs 0.04).
        self.value_token = torch.nn.Parameter(torch.randn(1, 1, 128))
        self.value_head = torch.nn.Sequential(
            torch.nn.Linear(128, 128), torch.nn.ReLU(), torch.nn.Linear(128, 1))
        # Zero the LAST layer so V(s) == 0 everywhere at step 0, as v11 did.
        # A randomly-initialised critic emits confident nonsense (measured: mean
        # -0.161, std 0.076 on real positions), and GAE turns that straight into
        # random advantages for the first rounds -- the warm-started BC trunk gets
        # shocked by noise before the critic has learned anything.
        torch.nn.init.zeros_(self.value_head[-1].weight)
        torch.nn.init.zeros_(self.value_head[-1].bias)

        # v81layernormfix: decoder_bag(mode='sum') gives each candidate a
        # magnitude set by how many rows its OptionType happened to write --
        # measured on real v81 play: RETREAT/END/pass write 1 row (||p||~0.5-0.8),
        # ABILITY can write 12+ (||p||~3.2), a 6.78x spread. That raw, unequalised
        # vector is what QUERIES the board in decoder layer 0 -- DecoderLayer.
        # forward runs self.attention BEFORE norm1, so magnitude (not just
        # direction) sets the layer-0 cross-attention score, and softmax is
        # exponential in a score linear in ||query||. Measured consequence:
        # within one action type (rows/training held fixed, only fact-COUNT
        # varies), more facts correlates with a blurrier board read -- ABILITY
        # corr(facts, effective-words-attended) = -0.86, ATTACH -0.78. The sign
        # is NOT consistent across types (ATTACK goes +0.88, the opposite way),
        # which is the evidence this is an encoding artifact and not a feature.
        # This LayerNorm equalises every candidate's magnitude to the same scale
        # before it asks its question, same motivation as D_ANCHOR equalising the
        # deck token's magnitude across a shrinking deck -- direction is still
        # free to differ (RETREAT and ATTACK can and do learn to look different),
        # only the accidental "how many rows did this type happen to write"
        # component of loudness is removed.
        # NEW PARAMETER -- BC checkpoints trained without it have no
        # decoder_norm.* key, so this fork cannot warm-start from bc_models_v81;
        # it must be trained from zero, same as the standing default anyway.
        self.decoder_norm = torch.nn.LayerNorm(128)

    def forward(self, ie, ve, oe, idc, vdc, odc, pad_mask=None):
        b = self.base
        v = b.encoder_bag(ie, oe, ve).reshape(-1, num_words_encoder, 128).transpose(0, 1)
        batch = v.size(1)
        W = num_words_encoder
        # The value token is UNCONDITIONAL -- there is no switch back to the old
        # linear mean-pool readout. That fallback (encoder_fc on mean(enc)) is a
        # 129-parameter linear probe on an unweighted average of all 27 words, so
        # "one prize from losing" counted exactly as much as an empty bench slot.
        # Keeping it as an env flag only made it possible to silently run the
        # weaker critic. b.encoder_fc still exists in MyModel (BC training uses
        # it) but is dead here.
        v = torch.cat([v, self.value_token.expand(1, batch, 128)], dim=0)
        # Board tokens must NOT attend to the value token, so the policy path is
        # bit-identical to a model without it. True = blocked. Applied to BOTH
        # encoder layers (nn.TransformerEncoder passes one mask to every layer).
        amask = torch.zeros(W + 1, W + 1, dtype=torch.bool, device=v.device)
        amask[:W, W] = True
        enc = b.encoder(v, mask=amask)
        value = RL_VALUE_SCALE * torch.tanh(self.value_head(enc[W]) / RL_VALUE_SCALE)
        enc = enc[:W]
        p = b.decoder_bag(idc, odc, vdc).reshape(batch, -1, 128).transpose(0, 1)
        # v81layernormfix: equalise magnitude BEFORE the first cross-attention
        # query (see decoder_norm comment in __init__). Padded slots are exact
        # zero vectors going in; LayerNorm(0) = bias (mean/var of an all-zero
        # vector are both 0, so the normalised term is 0 and only bias survives)
        # -- harmless, since padded positions are masked out of both the
        # self-attention keys (key_padding_mask) and the final score
        # (masked_fill(MASK_FILL) below) regardless of what they carry here.
        p = self.decoder_norm(p)
        for layer in b.decoder:            # 2 x (cross-attn -> self-attn -> FFN)
            p = layer(p, enc, key_padding_mask=pad_mask)
        s = POLICY_LOGIT_SCALE
        p = s * torch.tanh(b.decoder_fc(p).transpose(0, 1).view(batch, -1) / s)
        if pad_mask is not None:
            p = p.masked_fill(pad_mask, MASK_FILL)
        return value, p


