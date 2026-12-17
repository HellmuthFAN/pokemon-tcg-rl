# -*- coding: utf-8 -*-
"""BC training for the v79 architecture -- POLICY and VALUE together.

    python bc_train_v79.py <slug> [EPOCHS] [BATCH]

Unlike bc_train_value_v79.py (which freezes the policy and trains only the value
head), this trains everything from the BC logs: cross-entropy on the expert's
move plus MSE on the value target, exactly as bc_train_deck_v75_histfix.py did,
but on the v79 model.

THE ARCHITECTURE IS IMPORTED, NOT COPIED
  bc_train_value_v79.py re-declares MyModel/CrossplayModel so it can run
  standalone. That is a second copy that has to be kept in sync by hand, and the
  whole point of v79 being self-contained is that there is one definition. This
  imports grimmsnarl_v81_crossplay directly, so the model trained here IS the
  model that plays -- it cannot drift.

WHAT v79 GIVES THE CRITIC THAT v75 DID NOT
  v75's BC training used BC_VALUE_COEF=0 by default, so the critic was never
  trained at all and crossplay started from a RANDOM value head (measured
  explained variance -0.065: worse than predicting the mean). v79 has:
    * a value TOKEN that attends over the board, instead of a linear probe on
      an unweighted mean of all 27 words
    * a 2-layer MLP head instead of Linear(128,1)
    * VALUE_SCALE 3.0, so a +-2.0 return sits in the responsive part of tanh
      rather than on the asymptote where the gradient is 0
  Training it here is what stops crossplay wasting its first few hundred rounds
  learning a critic from scratch while that same critic supplies the advantages.

INITIALISATION -- deliberately unchanged from crossplay
  value_head's LAST layer is zero-init, so V(s) == 0 everywhere at step 0. That
  is not a warm-start trick; it is the right start for regression too -- the head
  begins by saying "I don't know" instead of emitting confident noise, and the
  first epoch moves it toward the data rather than away from a random guess.
  value_token is at BOARD SCALE (norm ~11 vs the board's ~12). At the old
  randn*0.02 its attention over the board was 97.5% of maximum entropy -- a flat
  average, the exact behaviour the token exists to replace.

TRAINING v79 ON v75 DATA  (BC_V75_DATA=1)
  v79 is 27 encoder words with a 191-slot log-filled history; a v75 dataset is 26
  words with a 137-slot diff-filled history. Measured on grimmsnarl_v1_grp
  (200k pairs): the largest encoder index in the data is 23300, i.e. history slot
  134. Slots >=137, the whole energy word, and the attack-energy decoder rows are
  indexed ZERO times. The v75 index space is a strict SUBSET of v79's, so the
  data loads with the right meaning -- nothing shifted, because every v79 addition
  was APPENDED.

  The danger is not the indices, it is the rows behind them. An index the data
  never touches gets no gradient, so its embedding row keeps its RANDOM init --
  and then fires at play time, injecting a random vector into the encoder sum.
  Three groups do exactly that:
    * history slots 137..190          (H_DMG_CTR, H_STATUS, H_DMG_OTHER: v79-only)
    * history opponent-side slots     (v75's tracker had `if base_i == 0`, so 27
                                       slots describing the opponent could never
                                       fire; v79's tracker fires them)
    * the energy word + attack-energy decoder rows (v77-only)
  Only 51 of 137 history slots appear in the data at all.

  So BC_V75_DATA=1 ZEROES those rows before training. Rows the data touches learn
  from zero as usual; rows it never touches stay exactly zero, contribute nothing
  to an EmbeddingBag(mode="sum"), and crossplay then learns them from zero the
  way an appended feature is supposed to start. Verified after training.

  Residual, and worth knowing: v79 routes counter damage to H_DMG_CTR, where v75
  put it in H_DAMAGED. H_DAMAGED therefore fires slightly LESS at play than in
  training. That is a mild shift, not corruption -- the new slot is neutral-zero
  rather than random. A native v79 extraction still beats this.

USAGE
  set BC_DATA_DIR=bc_pairs_v75
  set BC_V75_DATA=1
  python bc_train_v79.py grimmsnarl_v1_grp 10 256

ENV
  BC_DATA_DIR      default bc_pairs_v79   (comma-separated list allowed)
  BC_OUT_DIR       default bc_models_v79
  BC_LR            default 1e-4
  BC_VALUE_COEF    default 1.0
  BC_LABEL_SMOOTH  default 0.1
  VALUE_SCALE      default 3.0   (read by grimmsnarl_v81_crossplay)
  POLICY_LOGIT_SCALE default 2.5 (read by grimmsnarl_v81_crossplay)
  EXPECT_LAYOUT    default v79
  BC_V75_DATA=1    accept 26-word v75 data, pad word 27 empty, zero the
                   never-indexed history/energy rows (see above)
"""
import collections
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '_sub32'))

# These must be set BEFORE the model module is imported -- it reads them at
# import time and they decide the tanh bounds on both heads.
os.environ.setdefault('VALUE_SCALE', '3.0')
os.environ.setdefault('POLICY_LOGIT_SCALE', '2.5')

import grimmsnarl_v81_crossplay as V          # THE model, not a copy
import bc_store


def get_sample(ds, k):
    """Encoder AND decoder slices for one stored pair."""
    ea, eb = int(ds.e_ptr[k]), int(ds.e_ptr[k + 1])
    ewa, ewb = int(ds.e_wptr[k]), int(ds.e_wptr[k + 1])
    da, db = int(ds.d_ptr[k]), int(ds.d_ptr[k + 1])
    dwa, dwb = int(ds.d_wptr[k]), int(ds.d_wptr[k + 1])
    return (np.asarray(ds.e_idx[ea:eb]), np.asarray(ds.e_val[ea:eb]),
            np.asarray(ds.e_woff[ewa:ewb], np.int64),
            np.asarray(ds.d_idx[da:db]), np.asarray(ds.d_val[da:db]),
            np.asarray(ds.d_woff[dwa:dwb], np.int64))


def optional_array(path, name):
    d = os.path.splitext(path)[0] + '.mmapdir'
    p = os.path.join(d, name + '.npy')
    if os.path.exists(p):
        return np.load(p, mmap_mode='r')
    try:
        z = np.load(path, allow_pickle=True)
        if name in z.files:
            return z[name]
    except Exception:
        pass
    return None


def masked_ce(logits, label, pad_mask, smooth):
    """Cross-entropy whose label smoothing covers ONLY the legal actions.

    torch's label_smoothing spreads eps over EVERY column. v79 fills illegal
    columns with MASK_FILL = -1e9, so those columns each contribute
    (eps/K) * 1e9 to the loss -- measured 7.1e7 on real batches, which is the
    entire loss. Accuracy looks fine because argmax ignores it, but the gradient
    is dominated by pushing illegal moves UP. Smoothing must be renormalised over
    the legal set, which is what this does.
    """
    logp = torch.log_softmax(logits, dim=1)
    if smooth <= 0.0:
        return torch.nn.functional.nll_loss(logp, label)
    valid = (~pad_mask).float() if pad_mask is not None \
        else torch.ones_like(logits)
    n_valid = valid.sum(1, keepdim=True).clamp(min=1.0)
    tgt = valid * (smooth / n_valid)                     # eps over legal only
    tgt.scatter_add_(1, label.view(-1, 1),
                     torch.full_like(label, 1.0 - smooth, dtype=tgt.dtype)
                     .view(-1, 1))
    # illegal columns carry target 0 exactly, so their -1e9 logp contributes 0
    return -(tgt * logp).sum(1).mean()


def main():
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    slug = sys.argv[1]
    epochs = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    batch_size = int(sys.argv[3]) if len(sys.argv) > 3 else 256

    lr = float(os.environ.get('BC_LR', 1e-4))
    value_coef = float(os.environ.get('BC_VALUE_COEF', 1.0))
    smooth = float(os.environ.get('BC_LABEL_SMOOTH', 0.1))
    out_dir = os.environ.get('BC_OUT_DIR', os.path.join(HERE, 'bc_models_v81'))
    expect_layout = os.environ.get('EXPECT_LAYOUT', 'v81')
    v75_data = os.environ.get('BC_V75_DATA') == '1'
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    cuda = dev.type == 'cuda'
    # Pinning is OPT-IN: .pin_memory() is a cudaHostAlloc per call, and at 7
    # tensors x ~1300 batches that cost swamps the async-copy benefit --
    # measured 234s pinned vs 69s unpinned on the same epoch. It only pays
    # off with reused buffers, which this loader does not have.
    pin = cuda and os.environ.get('BC_PIN', '0') == '1'
    # bf16 default OFF: MEASURED no gain (300k pairs: 20s bf16 vs 20s fp32).
    # This model is 13.8M params over ~57 tokens -- the GPU is never the
    # constraint, so bf16 would spend mantissa bits for nothing. BC_BF16=1
    # to enable (it is safe: same exponent range as fp32, no GradScaler).
    amp = cuda and torch.cuda.is_bf16_supported() and os.environ.get('BC_BF16', '0') == '1'
    # Prefetch measured neutral for the same reason; kept shallow because it
    # costs nothing and does help when data is spread over many shards.
    PREFETCH = int(os.environ.get('BC_PREFETCH', 2))
    LOADERS = int(os.environ.get('BC_LOADERS', 2))
    if cuda:
        # TF32 on the fp32 matmuls autocast leaves alone. Same exponent range,
        # 10-bit mantissa -- for BC this is free speed, not a precision trade.
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    pool = ThreadPoolExecutor(max_workers=LOADERS)

    print(f'[arch] {V.num_words_encoder} encoder words | HISTORY_W={V.HISTORY_W} | '
          f'dec_size={V.NEW_DECODER_SIZE:,}')
    print(f'[arch] POLICY_LOGIT_SCALE={V.POLICY_LOGIT_SCALE}  '
          f'VALUE_SCALE={V.RL_VALUE_SCALE}')
    print(f'[hyp ] epochs={epochs} batch={batch_size} lr={lr} '
          f'value_coef={value_coef} label_smoothing={smooth}')
    print(f'[perf] device={dev} bf16={amp} tf32={cuda} '
          f'loaders={LOADERS} prefetch={PREFETCH} pinned={pin}')

    # ---- data ---------------------------------------------------------------
    # A big cluster flushes at SHARD_PAIRS into <dir>, <dir>_p1, <dir>_p2, ...
    # Naming only <dir> silently trains on the FIRST shard and reports a healthy
    # number for a fraction of the data, so the shards are discovered here.
    dirs = []
    for dd in os.environ.get('BC_DATA_DIR', 'bc_pairs_v81').split(','):
        dd = dd.strip()
        if not dd:
            continue
        dirs.append(dd)
        i = 1
        while os.path.isdir(os.path.join(HERE, f'{dd}_p{i}')):
            dirs.append(f'{dd}_p{i}')
            i += 1

    sources, targets = [], []
    for dd in dirs:
        npz = os.path.join(HERE, dd, f'{slug}.npz')
        if not os.path.exists(npz):
            continue
        ds = bc_store.Dataset(npz)
        n = len(ds)
        w = np.diff(np.asarray(ds.e_wptr[:n + 1]))
        words = sorted(np.unique(w).tolist())
        lay = ds.meta.get('layout_id') if isinstance(ds.meta, dict) else None

        if lay != expect_layout or max(words) != V.num_words_encoder:
            msg = (f'{os.path.basename(npz)}: layout_id={lay!r} '
                   f'({max(words)} encoder words), model is {expect_layout!r} '
                   f'({V.num_words_encoder} words)')
            if not (v75_data and lay == 'v75'):
                raise SystemExit(
                    'LAYOUT MISMATCH -- re-extract, do not train:\n  ' + msg +
                    '\n  For v75 data specifically, BC_V75_DATA=1 handles it '
                    'safely (see the note at the top of this file).')
            print(f'[v75] {msg} -> padding word 27 empty, zeroing appended rows')

        ret = optional_array(npz, 'ret')
        t = np.asarray(ret if ret is not None else ds.out, np.float32)[:n]
        sources.append(ds)
        targets.append(t)
        print(f'[data] {npz}  {n:,} pairs  words={words}  layout={lay!r}  '
              f'target={"ret (shaped)" if ret is not None else "out (flat +-1)"}')
    if not sources:
        raise SystemExit(f'no {slug}.npz found under '
                         f'{os.environ.get("BC_DATA_DIR", "bc_pairs_v81")}')

    index = [(si, k) for si, ds in enumerate(sources) for k in range(len(ds))]
    limit = int(os.environ.get('BC_LIMIT', 0))          # benchmarking only
    target = np.concatenate(targets)
    if limit and limit < len(index):
        keep = np.linspace(0, len(index) - 1, limit).astype(np.int64)
        index = [index[i] for i in keep]
        target = target[keep]
        lab_sub = keep
        print(f'[LIMIT] subsampled to {limit:,} pairs -- BENCHMARK ONLY')
    else:
        lab_sub = None
    N = len(index)
    print(f'[data] {N:,} pairs total | target mean={target.mean():+.4f} '
          f'var={target.var():.4f}  (var is the MSE of always predicting the mean)')

    # Split by GAME where match_id is available. Consecutive states of one game
    # differ by a single card and share an outcome, so a per-PAIR split puts
    # near-duplicates on both sides and the val number comes out flattering --
    # it is partly measuring memorisation. Per-game keeps the split honest.
    rng = np.random.RandomState(0)
    mids = [ds.match_id for ds in sources]
    if all(m is not None for m in mids):
        gid = np.concatenate([np.asarray(m)[:len(ds)] + si * (1 << 40)
                              for si, (ds, m) in enumerate(zip(sources, mids))])
        uniq = np.unique(gid)
        rng.shuffle(uniq)
        hold = set(uniq[:max(1, len(uniq) // 20)].tolist())
        is_val = np.fromiter((g in hold for g in gid), bool, len(gid))
        va_idx = np.nonzero(is_val)[0]
        tr_idx = np.nonzero(~is_val)[0]
        rng.shuffle(tr_idx)
        print(f'[split] by GAME: {len(uniq):,} games -> {len(hold):,} held out')
    else:
        perm = rng.permutation(N)
        val_n = max(1, N // 20)
        va_idx, tr_idx = perm[:val_n], perm[val_n:]
        print('[split] by PAIR (no match_id) -- val accuracy will read high')

    model = V.CrossplayModel(V.NEW_DECODER_SIZE).to(dev)
    n_par = sum(p.numel() for p in model.parameters())
    print(f'[model] {n_par:,} params | value_head last layer zero-init: '
          f'{float(model.value_head[-1].weight.abs().sum()) == 0.0} | '
          f'value_token norm {float(model.value_token.norm()):.2f}')

    # BC_ZERO_INIT=1 zeros EVERY row of encoder_bag and decoder_bag (all 27,000 +
    # 75,611 rows) at init instead of PyTorch's default randn(128) EmbeddingBag
    # init. This is init-time only -- unlike BC_NO_HIST it does NOT re-zero after
    # opt.step(), so every row is free to move once gradient starts flowing.
    #
    # Expected to hurt, not help, and this is measured, not a guess. Two facts:
    #   1. We already ran this experiment at value_token's scale (128 params,
    #      concentrated gradient from a single loss term): zero-init crawled to
    #      norm 0.376 after 5 epochs / 1M pairs, vs randn's healthy ~11.3. It did
    #      not escape.
    #   2. 95%+ of encoder_bag/decoder_bag rows sit at random-init NORM even when
    #      they START random, because most rows fire only a handful of times in
    #      1M pairs (measured on bc_models_v79_nohist). Starting those same rows
    #      at zero removes their only source of a non-degenerate direction.
    # At TRUE init this also makes all 27 board words the literal same zero
    # vector (symmetric until gradient breaks the tie -- the exact failure mode
    # the module's own value_token comment warns against, here applied to the
    # whole table) and makes every decoder candidate identical, which starves
    # decoder self-attention of anything to compare -- the mechanism measured at
    # -35.7pp when disabled.
    if os.environ.get('BC_ZERO_INIT') == '1':
        with torch.no_grad():
            model.base.encoder_bag.weight.zero_()
            model.base.decoder_bag.weight.zero_()
        print('[zeroinit] encoder_bag (27,000 rows) and decoder_bag (75,611 rows) '
              'ZEROED at init, free to train (not pinned) -- value_token, '
              'value_head, LayerNorms and attention projections unaffected')

    # A row the data never indexes gets no gradient and keeps its RANDOM init,
    # then fires at play time as a random vector added into the encoder sum.
    # Zero means "contributes nothing", which is what an appended feature should
    # do until crossplay teaches it otherwise.
    # BC_VT_ZERO=1 starts value_token at exact zeros instead of randn(128).
    # A zero token produces an all-zero query, so every attention logit is 0 and
    # the softmax over the 28 positions is perfectly uniform -- the token becomes
    # a plain mean-pool of the board, which is what the module comment says it was
    # introduced to REPLACE (randn gives norm ~11.3, matching the board scale, and
    # 88% entropy with max weight 0.14 vs 0.04 = uniform). It can still learn its
    # way out, but only if it receives gradient -- i.e. only at BC_VALUE_COEF > 0.
    if os.environ.get('BC_VT_ZERO') == '1':
        with torch.no_grad():
            model.value_token.zero_()
        print('[vtzero] value_token zeroed -> uniform attention at step 0 '
              '(needs BC_VALUE_COEF>0 to receive any gradient)')

    # BC_NO_HIST=1 ablates the history word WITHOUT re-extracting. The npz stores
    # fully-encoded sparse vectors, so the history content is already baked in --
    # but it lives in one contiguous embedding range, [HIST_BASE, +HISTORY_W).
    # Hold those rows at exactly zero and EmbeddingBag(mode='sum') contributes the
    # zero vector for that word, which is mathematically identical to the empty
    # bag a BC_NO_HIST extraction produces. Zeroing at init is NOT enough: the
    # rows are indexed by the data, so they receive gradient and would drift away
    # from zero. They are re-zeroed after every opt.step().
    # NOTE: history ONLY. The energy word at [HIST_BASE+HISTORY_W, +ENERGY_TYPE_W)
    # is deliberately left alone -- ablating it too would confound the experiment.
    # v81: BC_NO_HIST is REFUSED, not ignored. It hardcoded _HB = 23166, which
    # addressed the history word under v79. The history word was deleted
    # structurally in v80, so under v81 that range lands inside the STADIUM word
    # -- passing the flag would silently zero and PIN 191 rows of real, live
    # features for the whole run, and the only symptom would be a mysteriously
    # worse model. There is nothing to ablate: history is already gone.
    no_hist = os.environ.get('BC_NO_HIST') == '1'
    hist_rows = None
    if no_hist:
        raise SystemExit('\n'.join((
            'BC_NO_HIST=1 is not valid under layout v81.',
            '  The history word was removed structurally in v80, so there is '
            'nothing to ablate.',
            '  The flag would zero rows [23166, 23357), which under v81 sit '
            'INSIDE the stadium word.',
            '  Unset BC_NO_HIST and re-run.')))

    # D_ANCHOR fires on EVERY state and has never received gradient in any
    # checkpoint (no card has id 0), so it is at random init unless zeroed --
    # a full-magnitude random vector added into the deck token from step 0.
    # BC_ZERO_INIT already covers it, but this must hold without that flag too.
    with torch.no_grad():
        model.base.encoder_bag.weight[V.D_ANCHOR_ROW].zero_()
    print(f'[v81] D_ANCHOR row {V.D_ANCHOR_ROW} zeroed at init '
          f'(fires every state; never trained in any prior checkpoint)')

    zeroed = None
    if v75_data:
        HIST_BASE = 23166                  # measured; see bc_train_deck_v75_histfix
        e_lo, e_hi = HIST_BASE, HIST_BASE + V.HISTORY_W + V.ENERGY_TYPE_W
        d_lo, d_hi = V.ATK_ENERGY_OFFSET, V.NEW_DECODER_SIZE
        with torch.no_grad():
            model.base.encoder_bag.weight[e_lo:e_hi].zero_()
            model.base.decoder_bag.weight[d_lo:d_hi].zero_()
        zeroed = (e_lo, e_hi, d_lo, d_hi)
        print(f'[v75] zeroed encoder rows [{e_lo}, {e_hi}) '
              f'(history {V.HISTORY_W} + energy {V.ENERGY_TYPE_W}) '
              f'and decoder rows [{d_lo}, {d_hi})')

    opt = torch.optim.Adam(model.parameters(), lr=lr)
    tgt_t = torch.as_tensor(target, dtype=torch.float32, device=dev)
    lab_all = np.concatenate([np.asarray(ds.label, np.int64)[:len(ds)]
                              for ds in sources])
    if lab_sub is not None:
        lab_all = lab_all[lab_sub]
    lab_t = torch.as_tensor(lab_all, dtype=torch.long, device=dev)

    def collate(ids):
        EI, EV, EO, DI, DV, DO, NG = [], [], [], [], [], [], []
        eb = db = 0
        for g in ids:
            si, k = index[g]
            ei, ev, eo, di, dv, do = get_sample(sources[si], k)
            eo = eo + eb
            eb += len(ei)
            if len(eo) < V.num_words_encoder:
                # v75 stores 26 words; v79 reads 27. The energy word was APPENDED
                # last, so an offset pointing at the end of this sample's data is
                # an EMPTY bag -> exact zero vector, no shifted meaning.
                eo = np.concatenate(
                    [eo, np.full(V.num_words_encoder - len(eo), eb, np.int64)])
            EI.append(ei); EV.append(ev); EO.append(eo)
            DI.append(di); DV.append(dv); DO.append(do + db); db += len(di)
            NG.append(len(do))
        mx = max(NG)
        DOf = []
        for arr, ng, g in zip(DO, NG, ids):
            si, k = index[g]
            end = arr[0] + int(sources[si].d_ptr[k + 1] - sources[si].d_ptr[k])
            DOf.append(np.concatenate([arr, np.full(mx - ng, end, np.int64)])
                       if ng < mx else arr)
        pm = None
        if min(NG) != mx:
            pm = (torch.arange(mx).unsqueeze(0)
                  >= torch.as_tensor(NG, dtype=torch.long).unsqueeze(1))
        # CPU tensors, PINNED. Pinned memory is what makes the later
        # .to(dev, non_blocking=True) an async DMA that overlaps with compute;
        # from pageable memory the copy is synchronous and the overlap is lost.
        def t(a, d):
            x = torch.as_tensor(a, dtype=d)
            return x.pin_memory() if pin else x
        return (t(np.concatenate(EI), torch.int32), t(np.concatenate(EV), torch.float32),
                t(np.concatenate(EO), torch.int32), t(np.concatenate(DI), torch.int32),
                t(np.concatenate(DV), torch.float32), t(np.concatenate(DOf), torch.int32),
                pm.pin_memory() if (pm is not None and pin) else pm,
                torch.as_tensor(ids, dtype=torch.long))

    def to_dev(batch):
        return tuple(x if x is None else x.to(dev, non_blocking=True) for x in batch)

    def run(idx_arr, train):
        order = idx_arr.copy()
        if train:
            np.random.shuffle(order)
        chunks = [order[i:i + batch_size] for i in range(0, len(order), batch_size)]
        chunks = [c for c in chunks if len(c) >= 8]

        # Collating is pure-Python slicing and was the bottleneck: the GPU sat
        # idle waiting for it. numpy/torch release the GIL inside concatenate
        # and pin_memory, so worker THREADS genuinely overlap with the GPU here
        # -- no processes, so the mmap'd dataset is not copied per worker (16.9 GB
        # of RAM does not allow that).
        # THREE separate tensors. `a = b = c = torch.zeros(())` binds one object
        # to all three names, and `+=` on a tensor is in-place, so every
        # accumulator would write into the same storage -- measured ce, acc and
        # vmse all printing an identical 2.1610.
        pl_s = torch.zeros((), device=dev)
        vl_s = torch.zeros((), device=dev)
        acc_s = torch.zeros((), device=dev)
        n_s = 0
        preds, tgts = [], []
        pending = collections.deque()
        it = iter(chunks)
        for _ in range(PREFETCH):
            nxt = next(it, None)
            if nxt is None:
                break
            pending.append(pool.submit(collate, nxt))

        while pending:
            fut = pending.popleft()
            nxt = next(it, None)
            if nxt is not None:
                pending.append(pool.submit(collate, nxt))
            e_i, e_v, e_o, d_i, d_v, d_o, pm, idt = to_dev(fut.result())
            y, lab = tgt_t[idt], lab_t[idt]
            ctx = torch.enable_grad() if train else torch.no_grad()
            with ctx:
                # bf16 has the SAME exponent range as fp32, so unlike fp16 it
                # cannot overflow on MASK_FILL=-1e9 and needs no GradScaler.
                # Losses are computed in fp32 (.float() below) because the value
                # MSE and the masked CE both need the precision.
                with torch.autocast('cuda', dtype=torch.bfloat16, enabled=amp):
                    val, pol = model(e_i, e_v, e_o, d_i, d_v, d_o, pad_mask=pm)
                pol = pol.float(); val = val.float()
                ploss = masked_ce(pol, lab, pm, smooth)
                vloss = torch.nn.functional.mse_loss(val.view(-1), y)
                loss = ploss + value_coef * vloss
            if train:
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                if hist_rows is not None:
                    # re-zero AFTER the step: Adam has momentum, so a single
                    # init-time zero would drift within a few batches
                    with torch.no_grad():
                        model.base.encoder_bag.weight[hist_rows[0]:hist_rows[1]].zero_()
            b = len(idt)
            # Accumulate ON GPU. float(ploss) every step forces a device sync and
            # serialises the pipeline -- the whole point of prefetching is lost.
            with torch.no_grad():
                pl_s += ploss.detach() * b
                vl_s += vloss.detach() * b
                acc_s += (pol.argmax(1) == lab).sum()
                preds.append(val.view(-1).detach())
                tgts.append(y.detach())
            n_s += b
        p = torch.cat(preds).float().cpu().numpy()
        t_ = torch.cat(tgts).float().cpu().numpy()
        var = float(t_.var())
        ev = 1.0 - float((t_ - p).var()) / var if var > 1e-12 else 0.0
        return (float(pl_s) / n_s, float(vl_s) / n_s, float(acc_s) / n_s, ev)

    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f'{slug}.pth')
    # Two checkpoints, keyed on two different things that do not peak together:
    # policy accuracy keeps climbing for several epochs past where the critic's
    # val EV peaks and then decays (memorisation) -- keying one file on accuracy
    # silently overwrites the best critic every time. _policy.pth is what you
    # want for play strength; _critic.pth is what you want for PPO/value use.
    policy_path = os.path.join(out_dir, f'{slug}_policy.pth')
    critic_path = os.path.join(out_dir, f'{slug}_critic.pth')
    best_acc = -1e9
    best_ev = -1e9
    print(f'[train] {len(tr_idx):,} train / {len(va_idx):,} val  device={dev}\n')
    for ep in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        trp, trv, tra, tre = run(tr_idx, True)
        model.eval()
        vap, vav, vaa, vae = run(va_idx, False)
        print(f'  epoch {ep}/{epochs}  '
              f'train ce={trp:.4f} acc={tra:.4f} vmse={trv:.4f} vev={tre:+.4f} | '
              f'val ce={vap:.4f} acc={vaa:.4f} vmse={vav:.4f} vev={vae:+.4f}  '
              f'{int(time.time()-t0)}s', flush=True)
        if vaa > best_acc:
            best_acc = vaa
            # base.* keys FIRST -- a v79 state_dict naturally starts with
            # value_token, which makes every next(iter(sd)) loader miss.
            V.save_base_first(model, policy_path)
            print(f'    [save] policy  (val acc {vaa:.4f}) -> {policy_path}')
        if vae > best_ev:
            best_ev = vae
            V.save_base_first(model, critic_path)
            print(f'    [save] critic  (val ev {vae:+.4f}) -> {critic_path}')
    # back-compat: the un-suffixed name always mirrors the accuracy-keyed file,
    # since every existing loader (eval_pool.py, h2h_bc.py, ...) points at it.
    import shutil
    shutil.copyfile(policy_path, out_path)

    if zeroed:
        e_lo, e_hi, d_lo, d_hi = zeroed
        ez = float(model.base.encoder_bag.weight[e_lo:e_hi].abs().sum())
        dz = float(model.base.decoder_bag.weight[d_lo:d_hi].abs().sum())
        touched = int((model.base.encoder_bag.weight[e_lo:e_hi]
                       .abs().sum(1) > 0).sum())
        print(f'\n[v75] appended rows after training: {touched} of {e_hi-e_lo} '
              f'encoder rows learned, decoder |w|={dz:.6f}')
        if dz != 0.0:
            print('      WARNING: decoder appended rows moved -- the data was '
                  'not the v75 subset this mode assumes.')
        assert ez > 0.0, 'no history row learned at all -- check HIST_BASE'
    print(f'\n[done] best val acc={best_acc:.4f} -> {policy_path}')
    print(f'       best val ev ={best_ev:+.4f} -> {critic_path}')
    print(f'       {out_path} mirrors the policy file (back-compat)')
    print('       Saved as a FULL CrossplayModel (base.* + value_token + '
          'value_head), so grimmsnarl_v81_crossplay loads it directly.')


if __name__ == '__main__':
    main()
