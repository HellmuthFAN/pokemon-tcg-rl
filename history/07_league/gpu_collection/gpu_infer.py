"""GPU inference server for collection.

WHAT THIS REPLACES. Every decision in collection used to be one batch-1 forward
on the CPU, inside the worker that owned the game. Measured on this model that is
~478 rows/s per worker and ~11,900 across a 6-worker pool once each worker
batches internally. The same forwards on the GPU run at 34,000-57,000 rows/s IF
the batch is big enough -- and that "if" is the whole problem the handoff ran
into: grouping games by opponent INSIDE one worker can only ever gather ~8.5
rows, where the GPU is 6x SLOWER than the CPU, not faster.

Three things make it work here, and all three are load-bearing.

 1. BATCH ACROSS ALL WORKERS, not within one. Every worker's pending decisions
    land in shared memory and this server groups them by model, so the learner --
    which acts in every single game -- pools into one batch of hundreds instead
    of a dozen per worker.

 2. CUDA GRAPHS. bench_cudagraph measured a forward at 5.7 ms eager vs 1.24 ms
    graphed at batch 8: ~95% of a small forward is launch overhead, not math.
    That matters because the ~70 OPPONENT models cannot pool with each other --
    different weights -- so their batches stay small however many games are in
    flight. Eager, that half of the work is a permanent loss on the GPU;
    graphed, a 32-row opponent forward runs at 21,000 rows/s.

    Capture needs one fix: nn.TransformerEncoder.forward runs
    _detect_is_causal_mask when is_causal is None, and that does
    bool((mask == causal).all()) -- a host sync, which invalidates the capture.
    Forcing is_causal=False skips the probe and is numerically a no-op (the mask
    was never causal). Verified bit-identical: maxdiff 0.00e+00 on both outputs.

 3. MODEL SHELLS, not model objects. This one was found the hard way. Keying the
    GPU cache by checkpoint meant every eviction destroyed that model's captured
    graphs, and the next opponent to come round paid a fresh new_model() plus
    fresh captures: measured 412 loads and 424 captures inside one 500-game
    round, 126 s of a 133 s round spent loading and capturing rather than
    inferring. A graph captures POINTERS to parameter tensors, and
    load_state_dict copies in place, so a fixed pool of shells can host any
    checkpoint and keep its graphs. Swapping an opponent becomes one 52 MB H2D
    copy instead of an allocation, a random init and several captures. (Safe
    because the checkpoints are complete -- all 71 keys, nothing left at init --
    verified by diag_ckpt_keys.py; a checkpoint that ever stops being complete
    resets the shell from a pristine template first.)

MEMORY. This is also why the pool gets smaller, not bigger. Before, each of the 6
workers held its own FIFO of up to XP_CACHE_MAX opponent models in CPU RAM --
12 x 52.7 MB x 6 = ~3.8 GB on a 16 GB machine. Now one copy of each resident
model sits on the GPU and the workers hold none at all. GPU_MODEL_SHELLS is the
knob that turns VRAM into throughput: more shells, fewer weight swaps per round.
"""
import os
import time

import numpy as np
import torch

import gpu_shm
import v85_trainer as T

# Kept deliberately COARSE. Every distinct (shell, batch, width) combination is a
# separate capture costing ~0.3 s, so a fine grid spends more time capturing than
# inferring. Padding a 20-row group up to 64 wastes GPU that was idle anyway;
# capturing a graph does not.
BATCH_BUCKETS = [int(x) for x in os.environ.get(
    "GPU_BATCH_BUCKETS", "4,16,64,256").split(",")]
# Action-word widths. Real play is mean 4.5 / p95 10, so almost everything lands
# in the first bucket; GROUP_CAP (128) is the trainer's hard ceiling.
WORD_BUCKETS = [int(x) for x in os.environ.get(
    "GPU_WORD_BUCKETS", "8,32,128").split(",")]
MAX_GRAPHS = int(os.environ.get("GPU_MAX_GRAPHS", 512))
USE_BF16 = os.environ.get("GPU_INFER_BF16", "1" if T.USE_BF16 else "0") == "1"
# ROOT-CAUSED AND FIXED. Previously default 0 as a workaround for: NaN in the
# returned logits -> torch.multinomial raises -> the inference SERVER THREAD dies
# -> every worker blocks on a request nobody will answer -> 300 s timeout ->
# 3-strike abort. It killed three consecutive instances at round 0/1.
#
# The cause was not the graphs. It was a missing cross-stream dependency, which
# graphs merely made likely enough to hit: shell weights are written on the
# DEFAULT stream (acquire -> load_state_dict) and read on a WORKER stream (graph
# replay), with nothing ordering the two. See ShellRegistry._record_barrier for
# the full mechanism and the measurement, and repro_graph_nan.py to reproduce it
# on demand. "Round 0/1" was the tell: that is when nearly every acquire is a
# swap, so nearly every read races a write.
#
# The same race existed on the EAGER path -- it was just narrow enough to look
# like it worked, which is worse, because a stale read there is silently wrong
# training data instead of a loud crash. Turning graphs off never fixed it.
USE_GRAPHS = os.environ.get("GPU_INFER_GRAPHS", "1") == "1"

# How many opponent models stay resident on the GPU at once. Measured ~55 MB of
# weights plus its captured graphs per shell. This must be at least as large as
# the number of DISTINCT models live at any instant, or the server has to defer
# work every tick; beyond that, more shells simply means fewer weight swaps.
# 32 measured at ~2.2 GB, which leaves room for ppo_update on an 8 GB card. Only
# ~7 models are live at once under the default opponent cap, so extra shells only
# save reloads ACROSS rounds -- raise it on a bigger card, lower it if the PPO
# update OOMs.
GPU_MODEL_SHELLS = int(os.environ.get("GPU_MODEL_SHELLS", "32"))

# Per-opponent forwards are tiny (~12 rows) and use a sliver of the GPU, so they
# are launched on separate streams and overlap. Measured on 16 models x 12 rows:
# 26.4 ms serialised on one stream vs 7.7 ms across 8 (7k -> 25k rows/s). Beyond
# 8 streams it flattens. Without this the opponent half alone caps total
# throughput below the CPU pool and the whole GPU path is pointless.
N_STREAMS = int(os.environ.get("GPU_STREAMS", "8"))

# Make worker streams wait for the weight writes that fill a shell. This is a
# CORRECTNESS fix, not a tuning knob -- it exists as a flag only so the bug can
# be demonstrated (GPU_STREAM_BARRIER=0 reproduces it). See
# ShellRegistry._record_barrier.
STREAM_BARRIER = os.environ.get("GPU_STREAM_BARRIER", "1") == "1"

# Minimum rows to gather before forwarding, as a fraction of the games in
# flight. DEFAULT 0 = never wait, which measurement says is correct HERE: the
# server is idle 60-80% of polls in every configuration tried, so it is never
# capacity-bound, and a game IS blocked while it waits -- adding latency to a
# tick costs worker duty cycle directly. Left in because the opposite regime is
# real: with many more workers, or a larger model, the server becomes the
# constraint and trading a little latency for batch is the right call again.
BATCH_FILL = float(os.environ.get("GPU_BATCH_FILL", "0"))
BATCH_WAIT_S = float(os.environ.get("GPU_BATCH_WAIT_S", "0.002"))


def _autocast():
    import contextlib
    return (torch.autocast("cuda", dtype=torch.bfloat16) if USE_BF16
            else contextlib.nullcontext())


def patch_encoder_no_causal_probe(model):
    """See point 2 in the module docstring. Idempotent."""
    enc = model.base.encoder
    if getattr(enc, "_no_causal_probe", False):
        return model
    orig = enc.forward

    def fwd(src, mask=None, src_key_padding_mask=None, is_causal=None):
        return orig(src, mask=mask, src_key_padding_mask=src_key_padding_mask,
                    is_causal=False if is_causal is None else is_causal)

    enc.forward = fwd
    enc._no_causal_probe = True
    return model


def _bucket(n, buckets):
    for b in buckets:
        if n <= b:
            return b
    return None


class GraphedForward:
    """One captured forward for a fixed (shell, batch, word-width) shape.

    Static input buffers are sized for the worst case (row capacity x batch) but
    only the used prefix is copied each call. Stale values past that prefix would
    otherwise be summed into the final EmbeddingBag bag, so the tail is zeroed
    down to the previous high-water mark -- one small kernel, versus re-uploading
    a quarter-megabyte of padding on every call.
    """

    def __init__(self, model, batch, w_cap, enc_cap, dec_cap, n_words_enc):
        self.batch, self.w_cap = batch, w_cap
        self.enc_cap, self.dec_cap = enc_cap, dec_cap
        d = "cuda"
        self.ei = torch.zeros(enc_cap, dtype=torch.int32, device=d)
        self.ev = torch.zeros(enc_cap, dtype=torch.float32, device=d)
        self.eo = torch.zeros(batch * n_words_enc, dtype=torch.int32, device=d)
        self.di = torch.zeros(dec_cap, dtype=torch.int32, device=d)
        self.dv = torch.zeros(dec_cap, dtype=torch.float32, device=d)
        self.do = torch.zeros(batch * w_cap, dtype=torch.int32, device=d)
        self.pad = torch.zeros(batch, w_cap, dtype=torch.bool, device=d)
        self._enc_hi = 0
        self._dec_hi = 0

        def _call():
            value, policy = model(self.ei, self.ev, self.eo,
                                  self.di, self.dv, self.do, pad_mask=self.pad)
            # Concatenated inside the capture so ONE D2H moves both results, in
            # exactly the [value, logits...] layout the response slot expects.
            return torch.cat([value.float(), policy.float()], dim=1)

        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s), torch.no_grad(), _autocast():
            for _ in range(2):
                _call()
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        # thread_local, not the default "global": the server runs in a background
        # thread while the main thread is inside ppo_update, and under global
        # capture mode any concurrent CUDA work in ANY thread invalidates the
        # capture. thread_local scopes that check to this thread, which is the
        # only one touching these buffers.
        with torch.no_grad(), _autocast(), torch.cuda.graph(
                self.graph, capture_error_mode="thread_local"):
            self.out = _call()

    def run(self, ei, ev, eo, di, dv, do, pad):
        n_e, n_d = len(ei), len(di)
        if n_e > self.enc_cap or n_d > self.dec_cap:
            return None
        if self._enc_hi > n_e:
            self.ev[n_e:self._enc_hi].zero_()
        if self._dec_hi > n_d:
            self.dv[n_d:self._dec_hi].zero_()
        self._enc_hi, self._dec_hi = n_e, n_d
        self.ei[:n_e].copy_(torch.from_numpy(ei), non_blocking=True)
        self.ev[:n_e].copy_(torch.from_numpy(ev), non_blocking=True)
        self.eo.copy_(torch.from_numpy(eo), non_blocking=True)
        self.di[:n_d].copy_(torch.from_numpy(di), non_blocking=True)
        self.dv[:n_d].copy_(torch.from_numpy(dv), non_blocking=True)
        self.do.copy_(torch.from_numpy(do), non_blocking=True)
        self.pad.copy_(torch.from_numpy(pad), non_blocking=True)
        self.graph.replay()
        return self.out


def eager_forward(model, ei, ev, eo, di, dv, do, pad):
    d = "cuda"
    with torch.no_grad(), _autocast():
        value, policy = model(torch.from_numpy(ei).to(d), torch.from_numpy(ev).to(d),
                              torch.from_numpy(eo).to(d), torch.from_numpy(di).to(d),
                              torch.from_numpy(dv).to(d), torch.from_numpy(do).to(d),
                              pad_mask=torch.from_numpy(pad).to(d))
        return torch.cat([value.float(), policy.float()], dim=1)


class ShellRegistry:
    """A fixed pool of GPU model shells that any checkpoint can be loaded into.

    Shell -1 is the learner and is never swapped -- the training loop updates it
    in place, and captured graphs follow those updates for free.
    """

    def __init__(self, learner=None, n_shells=None):
        # learner may be None here: train_gpu lets main() build its own model and
        # binds it on the first set_table, so nothing allocates a throwaway
        # 52 MB placeholder just to have something to hold.
        self.learner = None if learner is None else patch_encoder_no_causal_probe(learner)
        self.n_shells = n_shells or GPU_MODEL_SHELLS
        self.table = [("learner",)]
        self.shells = []          # index -> nn.Module on cuda
        self.spec_of = []         # index -> spec currently loaded, or None
        self.by_spec = {}         # spec -> shell index
        self.lru = []             # shell indices, oldest use first
        self._template = None     # pristine init, only used if a ckpt is partial
        self._graphs = {}         # (shell_key, batch, w_cap) -> GraphedForward|None
        self._in_tick = set()     # shells already used in the current tick
        self.swaps = 0
        self.swap_s = 0.0
        self.captures = 0
        self.capture_s = 0.0
        self.deferred = 0
        self.migrated = 0
        self.migrated_rows = 0
        # --- CUDA-graph correctness, see _record_barrier and _sync_learner ----
        self.swap_event = None
        self.learner_infer = None
        self.barriers = 0
        # get_opp / get_opp_from_path are no longer the residency mechanism, so
        # the trainer's own FIFO must not also hold copies alive.
        T.XP_CACHE_MAX = 1

    def _record_barrier(self):
        """Publish everything just written on THIS stream to the worker streams.

        THE CUDA-GRAPH BUG THIS FIXES (reproduced by repro_graph_nan.py).
        Weights are written into a shell by load_state_dict, which runs on the
        CURRENT stream -- the default one, because acquire() is called from the
        launch loop OUTSIDE `with torch.cuda.stream(...)`. The graph that reads
        those weights then replays on a WORKER stream. Nothing made the worker
        stream wait for the default stream, so the replay could execute before
        the 52 MB of weights had landed.

        Standalone that window is ~0.1 ms and it almost never fires, which is why
        it looked mysterious. In the real trainer it is wide open: main() runs
        ppo_update on the default stream on purpose while collection proceeds, so
        a shell's weight copy queues BEHIND every PPO kernel while the replay is
        free to start immediately. Measured under that condition: 1.2% of graph
        reads returned another model's output. A stale read gives wrong-but-
        finite logits; a torn read gives an arbitrary bit pattern, which is where
        the NaN came from.

        An event costs nothing to record and nothing to wait on once complete,
        and swaps happen ~70 times a round, so this is free.
        """
        ev = torch.cuda.Event()
        ev.record()                      # on the current (default) stream
        self.swap_event = ev
        self.barriers += 1

    def _sync_learner(self, model):
        """Keep a DEDICATED inference copy of the learner.

        Same race, worse: ppo_update mutates the learner's parameters in place on
        the default stream for the whole update, while the server replays learner
        graphs against those same tensors on worker streams. A barrier cannot fix
        that one, because the writes never stop.

        It is also a semantic bug I introduced. The stock path pickles a
        state_dict snapshot to the workers, and main()'s async pipeline is built
        on that -- its own comment says "workers use pre-update weights". Pointing
        the server at the LIVE learner object silently made collection track the
        optimizer mid-round instead.

        A separate copy, refreshed once per round at the moment main() dispatches
        that round, restores the intended snapshot AND removes the race. Copied
        in place, so graphs captured against this object stay valid.
        """
        if self.learner_infer is None:
            self.learner_infer = patch_encoder_no_causal_probe(
                T.new_model().to("cuda").eval())
        self.learner_infer.load_state_dict(model.state_dict())
        self._record_barrier()
        return self.learner_infer

    def set_table(self, specs, learner=None):
        self.table = specs
        if learner is not None:
            # Safe here specifically because main() only builds the next round's
            # args after _pf.get() has returned, so no request is outstanding and
            # the server thread is idle.
            self.learner = self._sync_learner(learner)
            return
        # No branch for "a different learner object" any more. It used to matter
        # because graphs captured against the old object would point at weights
        # nothing updated. _sync_learner made that unreachable: the server now
        # owns ONE inference model for the life of the run and copies into it, so
        # whatever object main() hands over, the graphs stay valid.

    def _grow(self):
        m = patch_encoder_no_causal_probe(T.new_model().to("cuda").eval())
        if self._template is None:
            self._template = {k: v.detach().clone()
                              for k, v in m.state_dict().items()}
        self.shells.append(m)
        self.spec_of.append(None)
        return len(self.shells) - 1


    def _compatible_for_shell(self, sd):
        """The trainer's _load_compatible, adapted for a REUSED shell.

        Returns a state dict whose every entry matches the shell's shapes, with
        append-only growth applied from the PRISTINE template (see the module
        docstring of patch_gpu_infer_v86x.py for why the template and not the
        live shell). Raises on non-append-only disagreement, exactly as
        _migrate_append_only does.
        """
        base = self._template
        if base is None:                       # first _grow() has not run yet
            return sd
        # ENCODER REMAP FIRST. The decoder grew by appending, but the encoder did
        # NOT: POKE_EXTRA_W 14->22 widened _POKE_W_TOTAL 4111->4119, so the four
        # Pokemon blocks shift by 8/16/24 and everything past them by 32.
        # encoder_size is 27000 in BOTH, so a v85 opponent loads clean and then
        # means something else -- measured as a bogus 91.7% head-to-head before
        # this was caught. Verified: after the remap a v85 checkpoint reproduces
        # its native argmax on 103/103 real decisions.
        import v86x_migrate as _MIG
        sd = _MIG.migrate(sd, self._template[
            next(k for k in self._template if k.endswith("encoder_bag.weight"))].shape[0],
            self._template[
            next(k for k in self._template if k.endswith("decoder_bag.weight"))].shape[0])
        sd = T._normalize_ckpt_keys(self.shells[0], sd)
        out = {}
        for k, v in sd.items():
            w = base.get(k)
            if w is None:
                continue                       # key the model does not have
            if w.shape == v.shape:
                out[k] = v
            elif (v.dim() == 2 and w.dim() == 2 and v.shape[1] == w.shape[1]
                  and v.shape[0] < w.shape[0]):
                # ZERO for the appended tail, not pristine init. These bags are
                # EmbeddingBag(mode="sum"), so a zero row contributes nothing --
                # the opponent therefore computes EXACTLY what it computed under
                # the narrower layout it was trained on. Random init instead
                # perturbs a model that has no information about those rows, and
                # apply_untrained_zeroing does not cover them: measured, it left
                # 6 of the 26 new rows nonzero, because its mask records what
                # OUR BC trained (true for the learner, false for a v85
                # opponent that never saw them).
                grown = torch.zeros_like(w)
                grown[:v.shape[0]] = v
                out[k] = grown
                self.migrated_rows += int(w.shape[0] - v.shape[0])
                self.migrated += 1
            else:
                raise RuntimeError(
                    f"{k}: checkpoint {tuple(v.shape)} vs shell {tuple(w.shape)}"
                    f" -- NOT an append-only growth. Rows were removed or "
                    f"inserted, so no decoder/encoder index can be trusted; "
                    f"refusing to load rather than silently scrambling every "
                    f"lookup.")
        return out

    def _state_dict_for(self, spec):
        """Exactly what get_opp / get_opp_from_path would have produced, minus
        the model construction. map_location='cuda' makes the read a direct H2D
        instead of a round trip through a CPU copy."""
        if spec[0] == "opp":
            path = T.opp_ckpt_path(spec[1], spec[2])
            sd = T._load_weights(path, map_location="cuda")
            return sd, (path == T.OPP_CKPT.get(spec[1]))
        if spec[0] == "arch":
            sd = T._load_weights(spec[2], map_location="cuda")
            return sd, False
        raise ValueError(f"bad model spec {spec!r}")

    def acquire(self, model_id):
        """Return the GPU module for `model_id` plus its graph key, or (None,
        None) if every shell is already committed to this tick.

        Deferring is what keeps a mid-tick weight swap impossible: a graph replay
        reads its parameters when the kernel RUNS, not when it is queued, so
        overwriting a shell that another stream is still using this tick would
        silently answer with the wrong model's policy.
        """
        spec = self.table[model_id]
        if spec[0] == "learner":
            if self.learner is None:
                raise RuntimeError("no learner model bound -- call "
                                   "set_table(specs, learner=model) first")
            return self.learner, -1
        idx = self.by_spec.get(spec)
        if idx is not None:
            self._touch(idx)
            return self.shells[idx], idx
        if len(self.shells) < self.n_shells:
            idx = self._grow()
        else:
            idx = next((i for i in self.lru if i not in self._in_tick), None)
            if idx is None:
                self.deferred += 1
                return None, None
        t0 = time.perf_counter()
        sd, pristine = self._state_dict_for(spec)
        m = self.shells[idx]
        # v86x: every opponent on disk is 26 decoder rows narrower than the
        # shell. Migrate before loading, or load_state_dict raises.
        sd = self._compatible_for_shell(sd)
        missing, _unexpected = m.load_state_dict(sd, strict=False)
        if missing:
            # Reset to a pristine init and redo the load, so a partial checkpoint
            # can never inherit the previous occupant's weights. Measured to
            # never fire on the current roster (all 71 keys present).
            m.load_state_dict(self._template, strict=False)
            m.load_state_dict(sd, strict=False)
        if pristine:
            # changes.md #7/#8/#9: a PRISTINE BC checkpoint gets the untrained
            # rows zeroed, exactly as get_opp does -- otherwise the same opponent
            # is warm-started two different ways depending on TRAIN_OPPONENTS.
            T.apply_untrained_zeroing(m)
        old = self.spec_of[idx]
        if old is not None:
            self.by_spec.pop(old, None)
        self.spec_of[idx] = spec
        self.by_spec[spec] = idx
        self.swaps += 1
        self.swap_s += time.perf_counter() - t0
        # Publish the weights before any worker stream can replay against them.
        self._record_barrier()
        self._touch(idx)
        return m, idx

    def _touch(self, idx):
        try:
            self.lru.remove(idx)
        except ValueError:
            pass
        self.lru.append(idx)
        self._in_tick.add(idx)

    def end_tick(self):
        self._in_tick.clear()

    def graph_for(self, shell_key, model, batch, w_cap, enc_cap, dec_cap, n_words_enc):
        key = (shell_key, batch, w_cap)
        if key in self._graphs:
            return self._graphs[key]
        if not USE_GRAPHS or len(self._graphs) >= MAX_GRAPHS:
            return None
        t0 = time.perf_counter()
        try:
            g = GraphedForward(model, batch, w_cap, enc_cap, dec_cap, n_words_enc)
        except Exception as exc:
            print(f"[gpu-infer] graph capture failed for {key}: "
                  f"{type(exc).__name__}: {exc}", flush=True)
            g = None
        self.capture_s += time.perf_counter() - t0
        self.captures += 1
        self._graphs[key] = g
        return g


class InferenceServer:
    """Polls the shared-memory slots, groups pending requests by model, forwards
    each group on its own stream, writes the answers back."""

    def __init__(self, slots, registry, enc_row_cap=None):
        self.slots, self.reg = slots, registry
        self.W = slots.n_words_enc
        self.enc_row_cap = enc_row_cap or gpu_shm.ENC_ROW_CAP
        self.streams = [torch.cuda.Stream() for _ in range(max(1, N_STREAMS))]
        self.in_flight = slots.n_workers * slots.n_slots
        self.min_batch = max(1, int(self.in_flight * BATCH_FILL))
        self._used_streams = []
        self._ar_cache = {}
        self.stats = {"forwards": 0, "rows": 0, "graph_hits": 0, "eager": 0,
                      "ticks": 0, "gpu_s": 0.0, "pack_s": 0.0, "pub_s": 0.0,
                      "wait_s": 0.0, "polls": 0, "idle_polls": 0,
                      "models_per_tick": 0}

    def _gather(self):
        """Wait briefly for a worthwhile batch to accumulate. Returns the pending
        (worker, slot) index arrays."""
        s = self.slots
        ws, ss = s.pending()
        if len(ws) == 0:
            return ws, ss
        if len(ws) >= self.min_batch:
            return ws, ss
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < BATCH_WAIT_S:
            ws2, ss2 = s.pending()
            if len(ws2) >= self.min_batch:
                self.stats["wait_s"] += time.perf_counter() - t0
                return ws2, ss2
            if len(ws2) == len(ws):
                # Nothing new arrived in this spin -- the workers are busy
                # encoding, so waiting longer just idles the GPU.
                break
            ws, ss = ws2, ss2
        self.stats["wait_s"] += time.perf_counter() - t0
        return s.pending()

    def step(self):
        """One pass over everything pending. Returns rows served.

        Two phases on purpose. Every group is packed and LAUNCHED first, each on
        its own stream, and only then is anything waited on -- so N tiny opponent
        forwards overlap instead of serialising. Publishing before launching the
        next group would put a host sync between every pair and throw the overlap
        away."""
        s = self.slots
        self.stats["polls"] += 1
        ws, ss = self._gather()
        if len(ws) == 0:
            self.stats["idle_polls"] += 1
            return 0
        mids = s.meta[ws, ss, 0]
        uniq = np.unique(mids)
        top = BATCH_BUCKETS[-1] if BATCH_BUCKETS else 256
        launched = []
        # Capture and weight-swap are amortised costs that happen to fall inside
        # the launch phase. Charging them to packing made the steady state look
        # ~1000x worse than it is and hid what was actually going on.
        one_time0 = self.reg.capture_s + self.reg.swap_s
        t0 = time.perf_counter()
        for mid in uniq:
            model, shell_key = self.reg.acquire(int(mid))
            if model is None:
                continue                       # no free shell this tick; retry next
            sel = np.nonzero(mids == mid)[0]
            for off in range(0, len(sel), top):
                part = sel[off:off + top]
                launched.append(self._launch_group(model, shell_key,
                                                   int(mid), ws[part], ss[part]))
        t1 = time.perf_counter()
        # Per-STREAM, not torch.cuda.synchronize(). The trainer overlaps
        # collection with ppo_update on purpose (main() dispatches the next
        # round before updating this one), so a device-wide sync here would make
        # every inference tick block on the PPO backward pass as well.
        for st in {id(s): s for s in self._used_streams}.values():
            st.synchronize()
        self._used_streams.clear()
        t2 = time.perf_counter()
        served = 0
        for gws, gss, out, R in launched:
            host = out[:R].to("cpu").numpy()
            s.publish(gws, gss, host[:, 0], host[:, 1:])
            served += R
        t3 = time.perf_counter()
        self.reg.end_tick()
        self.stats["pack_s"] += (t1 - t0) - (self.reg.capture_s + self.reg.swap_s
                                             - one_time0)
        self.stats["gpu_s"] += t2 - t1
        self.stats["pub_s"] += t3 - t2
        self.stats["rows"] += served
        self.stats["ticks"] += 1
        self.stats["models_per_tick"] += len(uniq)
        return served

    def _arange(self, n):
        a = self._ar_cache.get(n)
        if a is None:
            a = self._ar_cache[n] = np.arange(n, dtype=np.int64)
        return a

    def _pack(self, ws, ss, B_pad, w_cap):
        """Build the padded flat inputs for one model group.

        Padded ROWS get encoder bags that all point at the end of the real data,
        so they look up nothing and produce a zero vector; their outputs are
        discarded. Padded WORD slots inside a real row become zero-length bags
        and are masked out of the softmax -- exactly what _forward_batch does in
        the PPO update.

        Written to keep the numpy CALL COUNT low rather than the byte count. With
        a wave of ~6 models a tick, groups are small, and at small R this is all
        per-call overhead: the first version issued ~25 numpy calls per group and
        cost 0.8 ms to pack 3 rows -- several times the GPU work it was feeding.
        """
        s = self.slots
        R = len(ws)
        meta = s.meta[ws, ss]                 # ONE gather for all four fields
        n_enc = meta[:, 1].astype(np.int64)
        n_dec = meta[:, 2].astype(np.int64)
        n_wrd = meta[:, 3].astype(np.int64)
        # Each field is ONE fancy-index gather compacted by a boolean mask, so
        # the numpy call count no longer scales with R. The gather is trimmed to
        # this group's own max nnz, not the slot capacity, so it moves ~1.4x the
        # useful bytes instead of the 3.6x that gathering ENC_ROW_CAP would.
        # Verified identical to the per-row-concatenate form it replaces at every
        # batch size (bench_pack.py).
        emax = int(n_enc.max())
        emask = self._arange(emax)[None, :] < n_enc[:, None]
        ei = s.enc_idx[ws, ss, :emax][emask]
        ev = s.enc_val[ws, ss, :emax][emask]
        dmax = int(n_dec.max())
        if dmax:
            dmask = self._arange(dmax)[None, :] < n_dec[:, None]
            di = s.dec_idx[ws, ss, :dmax][dmask]
            dv = s.dec_val[ws, ss, :dmax][dmask]
        else:
            di = np.zeros(0, dtype=np.int32)
            dv = np.zeros(0, dtype=np.float32)
        enc_end = np.cumsum(n_enc)
        dec_end = np.cumsum(n_dec)

        eo = np.empty((B_pad, self.W), dtype=np.int32)
        eo[:R] = s.enc_off[ws, ss]
        eo[:R] += (enc_end - n_enc)[:, None].astype(np.int32)
        eo[R:] = len(ei)
        tail = self._arange(w_cap)[None, :] >= n_wrd[:, None]
        do = np.empty((B_pad, w_cap), dtype=np.int32)
        # np.where in one shot: real slots get their shifted offset, padded slots
        # get this row's end (a zero-length bag).
        do[:R] = np.where(tail, dec_end[:, None], s.dec_off[ws, ss, :w_cap]
                          + (dec_end - n_dec)[:, None])
        do[R:] = len(di)
        pad = np.empty((B_pad, w_cap), dtype=bool)
        pad[:R] = tail
        pad[R:] = True
        return (ei, ev, eo.reshape(-1), di, dv, do.reshape(-1), pad)

    def _launch_group(self, model, shell_key, mid, ws, ss):
        """Pack one model's rows and start its forward. Does NOT wait."""
        R = len(ws)
        n_wrd_max = int(self.slots.meta[ws, ss, 3].max())
        w_cap = _bucket(max(n_wrd_max, 1), WORD_BUCKETS) or gpu_shm.W_CAP
        B_pad = _bucket(R, BATCH_BUCKETS)
        packed = self._pack(ws, ss, B_pad or R, w_cap)
        g = None
        if B_pad is not None:
            g = self.reg.graph_for(shell_key, model, B_pad, w_cap,
                                   B_pad * self.enc_row_cap,
                                   B_pad * max(w_cap * 12, 64), self.W)
        # A graph always replays on the SAME stream as its shell, so its static
        # buffers are never touched by two streams at once.
        stream = self.streams[(shell_key + 1) % len(self.streams)]
        self._used_streams.append(stream)
        # Do not read a shell before the write that filled it has landed. See
        # ShellRegistry._record_barrier -- this is the CUDA-graph NaN fix.
        # Waiting on an already-completed event is free, so this is
        # unconditional rather than tracked per shell.
        if STREAM_BARRIER and self.reg.swap_event is not None:
            stream.wait_event(self.reg.swap_event)
        with torch.cuda.stream(stream):
            out = g.run(*packed) if g is not None else None
            if out is None:
                out = eager_forward(model, *packed)
                self.stats["eager"] += 1
            else:
                self.stats["graph_hits"] += 1
        self.stats["forwards"] += 1
        return ws, ss, out, R

    def serve_until(self, done, idle_sleep=0.0002, idle_after=64, progress_s=0.0):
        """Run the poll loop until `done()`. Backs off to a short sleep only
        after a run of empty polls, so a busy pool never pays the sleep and an
        idle one never spins a core."""
        idle = 0
        t_last = time.perf_counter()
        rows_last = self.stats["rows"]
        while not done():
            if self.step():
                idle = 0
            else:
                idle += 1
                if idle >= idle_after:
                    time.sleep(idle_sleep)
            if progress_s:
                now = time.perf_counter()
                if now - t_last >= progress_s:
                    d = self.stats["rows"] - rows_last
                    print(f"[gpu-infer] +{d} rows in {now-t_last:.1f}s "
                          f"({d/(now-t_last):.0f}/s) {self.report()}", flush=True)
                    t_last, rows_last = now, self.stats["rows"]

    def report(self):
        st = dict(self.stats)
        f = max(1, st["forwards"])
        t = max(1, st["ticks"])
        return {
            "rows": st["rows"], "forwards": st["forwards"], "ticks": st["ticks"],
            "mean_batch": round(st["rows"] / f, 1),
            "rows_per_tick": round(st["rows"] / t, 1),
            "models_per_tick": round(st["models_per_tick"] / t, 1),
            "graph_frac": round(st["graph_hits"] / f, 3),
            "pack_ms": round(st["pack_s"] / t * 1e3, 3),
            "gpu_ms": round(st["gpu_s"] / t * 1e3, 3),
            "pub_ms": round(st["pub_s"] / t * 1e3, 3),
            "wait_ms": round(st["wait_s"] / t * 1e3, 3),
            "idle_poll_frac": round(st["idle_polls"] / max(1, st["polls"]), 3),
            "rows_per_s_gpu": round(st["rows"] / max(1e-9, st["gpu_s"]), 0),
            # One-time / amortised, not steady state.
            "shells": len(self.reg.shells), "swaps": self.reg.swaps,
            "swap_s": round(self.reg.swap_s, 1),
            "captures": self.reg.captures,
            "capture_s": round(self.reg.capture_s, 1),
            "deferred": self.reg.deferred,
        }
