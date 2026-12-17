"""GPU-served collection: many games in flight per worker, one batched GPU
forward per model per tick.

THE SHAPE OF THE CHANGE. Before, a worker played one game at a time and did its
own batch-1 forward on the CPU at every decision. Now a worker holds
GPU_GAMES_IN_FLIGHT games suspended at their decision points, does only the CPU
half of the work (engine step, to_observation_class, encoder/decoder build) and
posts the encoded request to shared memory. The server pools every worker's
pending requests, runs one forward per model, and posts the answers back. Nothing
about the game logic moves: play_one_game_gen is play_one_game with its
reinforce_agent call turned into a yield, generated mechanically (see make_gen).

WHY THE PLAN IS RE-SLICED. The trainer hands each worker a CONTIGUOUS slice of an
opponent-major round plan, which is right for the sequential path -- each worker
then touches only a few checkpoints, and that is what its FIFO cache wants. It is
exactly wrong here. With ~24 games per opponent per round spread over 6 workers,
a 64-game window covers ~16 opponents, and six workers on six DIFFERENT stretches
of the plan means up to ~96 distinct models live at once: the model cache
thrashes and every opponent batch is a handful of rows. Dealing the same plan
round-robin instead puts every worker at the same point in the opponent sequence,
so the live model set is ~16 rather than ~96 and each of those gets six workers'
games instead of one worker's. Same games, same counts, same side alternation --
only which worker plays which game changes.

ONE-AT-A-TIME ENGINE. cg.sim.Battle holds a single class-level battle_ptr, which
is where "one game per process" came from -- the DLL's own C API is fully
instance-based (BattleStart returns a pointer, Select/GetBattleData/BattleFinish
each take one). Each suspended game keeps its own pointer and the scheduler
restores it immediately before resuming that game. Safe because exactly one
generator runs at a time in a worker; there is no concurrency inside the engine,
only interleaving between its calls.
"""
import collections
import os
import sys
import time

import numpy as np
import torch
from cg.sim import Battle

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gpu_infer
import gpu_shm
import make_gen
import v85_trainer as T

LEARNER_ID = 0

# Captured at IMPORT, before anything can rebind it. train_gpu installs the GPU
# path by pointing T._build_collect_args at a wrapper, and that wrapper calls
# Server._build_args, which needs the trainer's real plan builder -- reading the
# module attribute there would find the wrapper and recurse forever.
_ORIG_BUILD_COLLECT_ARGS = T._build_collect_args

ALIGN_PLAN = os.environ.get("GPU_ALIGN_PLAN", "1") == "1"
IN_FLIGHT = int(os.environ.get("GPU_GAMES_IN_FLIGHT", "64"))

# How many DISTINCT opponents a worker may have in flight at once.
#
# This is the throughput knob, and it is not the same as the game count. A
# server tick costs roughly (number of distinct models) / (number of streams)
# graph replays, so 25 live opponents make a ~11 ms tick while 6 make a ~2.6 ms
# one -- and the rows served per tick barely change, because they are split
# across those models either way. Capping opponents instead of games turns the
# round into overlapping waves: plenty of games in flight to keep six workers
# encoding, but few enough distinct models that a tick stays short.
#
# Self-play does not count against it: those games run the learner, which is one
# model no matter how many games use it.
MAX_OPP_IN_FLIGHT = int(os.environ.get("GPU_MAX_OPP_IN_FLIGHT", "6"))

# A worker blocked on a request the server never answers is indistinguishable
# from a slow round: alive, no traceback, ~0% CPU. This turns that into a
# failure map_async surfaces to the caller.
WORKER_TIMEOUT_S = float(os.environ.get("GPU_WORKER_TIMEOUT_S", "300"))

# BOTH OF THE FOLLOWING DEFAULT OFF BECAUSE THEY WERE MEASURED AND LOST.
#
# Each looked like an obvious improvement. Both are ~48% SLOWER at 2000 games,
# 6 workers, opp cap 6:  108.2 s off  vs  159.6 s on.
#
# GPU_PLAN_LOOKAHEAD: let a worker skip ahead to a game whose opponent is already
#   open, instead of stalling at the first game of a capped-out one. The reasoning
#   was that the opponent cap otherwise bounds GAMES in flight as well as models,
#   and empty slots make workers idle across a round-trip. It does fix that, and
#   it still loses, because it breaks the thing that actually matters: workers
#   only stay on the SAME few opponents because they all consume the same plan at
#   the same rate. Let them skip independently and they drift apart, so each
#   opponent's games are spread over fewer workers and every batch shrinks.
#   Measured: rows/tick 53 -> 45, pack 6.45 -> 10.73 ms, at identical
#   models/tick.
# GPU_SPREAD_SELF_PLAY: spread self-play evenly instead of leaving it in the six
#   clumps _build_collect_args produces, as free filler (self-play runs the
#   learner, so it adds games in flight without adding a model). Same failure:
#   workers consume the filler at slightly different rates and de-synchronise.
#
# Keep them as knobs, not as defaults -- and do not re-derive them from first
# principles a third time.
SPREAD_SELF_PLAY = os.environ.get("GPU_SPREAD_SELF_PLAY", "0") == "1"
LOOKAHEAD = int(os.environ.get("GPU_PLAN_LOOKAHEAD", "0"))


class _GameCtx:
    __slots__ = ("gen", "ptr", "slug", "learner_side", "samples", "opp_buf",
                 "slot", "sv_enc", "sv_dec", "group_actions", "temp", "turn",
                 "mid", "result")

    def __init__(self, gen, slug, learner_side, samples, opp_buf):
        self.gen, self.slug, self.learner_side = gen, slug, learner_side
        self.samples, self.opp_buf = samples, opp_buf
        self.ptr = None
        self.result = None


def _encode(req):
    """reinforce_agent's work UP TO the forward pass, verbatim.

    Everything here is per-decision CPU work that stays in the worker: the deck
    tracker read, action enumeration, both truncation counters, the encoder and
    decoder builds, and the two fields RSample carries that are read off the
    observation rather than the model (turn, and the mid-resolution flag whose
    detector is `select.effect is not None` -- NOT select.context, which the v80
    measurement showed is unreliable in both directions)."""
    obs_dict, your_deck, actor_id, obs_cls, hist, dtr, temp = req
    ds = dtr.features(obs_cls, collections.Counter(your_deck)) if dtr is not None else None
    actions = T.enumerate_actions(obs_cls)
    if len(actions) >= T.ENUM_CAP:
        T._TRUNC["enum"] += 1
    sv_enc = T.enc_input(obs_cls, your_deck, hist=hist, deck_state=ds)
    # v86x: `your_deck` MUST be passed. dec_input's third arg defaults to None,
    # and `deck is not None` is the gate on all three lookahead blocks -- so
    # omitting it is legal, silent, and drops the ability/play lookahead
    # entirely. reinforce_agent (the sequential path this function claims to
    # reproduce verbatim) passes it: `dec_input(obs, actions, your_deck)`.
    #
    # MEASURED consequence of the omission: the trainer's own tripwire printed
    # "[v86la] lookahead block is DEAD this round" on all 49 rounds, and after
    # EIGHT generations of opponent training the decoder rows for the
    # ability/play lookahead (75641-75652) were still exactly zero, while the
    # TARGET rows (75653-75656, not deck-gated) had picked up gradients. That is
    # the BC-vs-league train/play divergence this project's cardinal rule exists
    # to prevent: BC trained with those features live in 58.3% of decisions.
    sv_dec, group_actions = T.dec_input(obs_cls, actions, your_deck)
    if len(group_actions) >= T.GROUP_CAP:
        T._TRUNC["group"] += 1
    try:
        turn = int(obs_dict["current"]["turn"])
    except Exception:
        turn = 0
    try:
        mid = getattr(obs_cls.select, "effect", None) is not None
    except Exception:
        mid = False
    return actor_id, sv_enc, sv_dec, group_actions, temp, turn, mid


def _decide(ctx, value, logits):
    """reinforce_agent's work AFTER the forward pass, verbatim.

    Same softmax, same per-side temperature, same multinomial draw, same clamped
    log-prob. Sampling stays in the WORKER rather than on the server so each
    worker keeps drawing from its own seeded stream, exactly as before.

    greedy is not a parameter: every collection call site passed greedy=False.
    Evaluation, which is the only greedy caller, does not run through here."""
    with torch.no_grad():
        scores = torch.from_numpy(np.array(logits, dtype=np.float32, copy=True))
        probs = torch.softmax(scores / ctx.temp, dim=0)
    a = int(torch.multinomial(probs, 1))
    lp = float(torch.log(probs[a].clamp_min(1e-9)))
    s = T.RSample(ctx.sv_enc, ctx.sv_dec, a, lp, val=value, turn=ctx.turn, mid=ctx.mid)
    return ctx.group_actions[a][0], s


def _resume(ctx, send_val, slots, w_id):
    """Advance one game to its next decision and post the request.

    Returns False once the game has returned, with (res, diag) left in
    ctx.result. The battle pointer is restored FIRST -- everything the generator
    does before its next yield (battle_select, the final battle_finish) goes
    through cg.sim.Battle's single class-level pointer."""
    Battle.battle_ptr = ctx.ptr
    try:
        req = ctx.gen.send(send_val)
    except StopIteration as stop:
        ctx.result = stop.value
        return False
    # battle_start assigns the pointer on the FIRST resume, so read it back here
    # rather than assuming ctx.ptr already holds it.
    ctx.ptr = Battle.battle_ptr
    (actor_id, ctx.sv_enc, ctx.sv_dec, ctx.group_actions,
     ctx.temp, ctx.turn, ctx.mid) = _encode(req)
    slots.write_request(w_id, ctx.slot, actor_id, ctx.sv_enc, ctx.sv_dec)
    return True


def _release(live_opp, ctx):
    """Drop a finished game from the in-flight opponent tally. Removing the key
    at zero is what lets the next wave open -- a lingering zero entry would keep
    counting against MAX_OPP_IN_FLIGHT forever."""
    if ctx.slug == T.SELF_SLUG:
        return
    live_opp[ctx.slug] -= 1
    if live_opp[ctx.slug] <= 0:
        del live_opp[ctx.slug]


def _gpu_play_games_worker(args):
    """Pool task. Mirrors _play_games_worker's bookkeeping exactly; only the
    scheduling and the location of the forward pass differ."""
    (w_id, shm_name, n_workers, n_slots, n_games, log_count, tag,
     xp_plan, model_ids, archive_slugs, train_opponents) = args
    torch.set_num_threads(1)
    if T.DETERMINISTIC:
        T._seed_all(T.GLOBAL_SEED, tag)
    T._trunc_reset()
    if log_count > 0:
        os.makedirs(T.LOG_DIR, exist_ok=True)
    make_gen.install(T, regenerate=False)

    slots = gpu_shm.ShmSlots(n_workers, n_slots, T.num_words_encoder, name=shm_name)
    state = slots.state[w_id]
    state[:] = gpu_shm.IDLE

    samples = []
    game_stats = []
    diag_totals = T._empty_diag()
    sample_counts = {}
    opp_samples = collections.defaultdict(list)

    def _new_game(gi):
        do_log = gi < log_count
        gid = f"{tag}_{gi}" if do_log else None
        slug = xp_plan[gi % len(xp_plan)] if xp_plan else T.SELF_SLUG
        game_samples = []
        if slug == T.SELF_SLUG:
            # LIVE mirror self-play: both sides are the learner, both collect.
            gen = T.play_one_game_gen(LEARNER_ID, game_samples, log=do_log,
                                      game_id=gid)
            return _GameCtx(gen, slug, None, game_samples, None)
        learner_side = gi % 2
        if slug in archive_slugs:
            # archived-self: a frozen past snapshot piloting PILOT_DECK, never
            # trained -- so no opponent buffer, exactly as the stock worker does.
            opp_deck, obuf = T.PILOT_DECK, None
        else:
            opp_deck = T.OPP_DECKS[slug]
            obuf = [] if train_opponents else None
        gen = T.play_one_game_gen(LEARNER_ID, game_samples, log=do_log, game_id=gid,
                                  opp_model=model_ids[slug], opp_deck=opp_deck,
                                  learner_side=learner_side, opp_sample_list=obuf)
        return _GameCtx(gen, slug, learner_side, game_samples, obuf)

    def _finish(ctx):
        # Per-game sample lists, merged on completion. The stock worker measured
        # each game's contribution as a delta on one shared list, which only works
        # when games run one at a time -- with K in flight their appends would
        # interleave and every per-opponent count would be wrong. PPO re-deals
        # minibatch order every epoch, so the merge order does not matter.
        samples.extend(ctx.samples)
        sample_counts[ctx.slug] = sample_counts.get(ctx.slug, 0) + len(ctx.samples)
        if ctx.opp_buf:
            opp_samples[ctx.slug].extend(ctx.opp_buf)
        res, diag = ctx.result if ctx.result is not None else (None, None)
        if res is not None:
            # LEARNER-RELATIVE outcome. res is a raw player index and
            # learner_side alternates, so it must travel with the game -- games
            # complete out of creation order here, and assuming side 0 silently
            # corrupts the win rate while looking fine.
            if ctx.learner_side is None or res == 2:
                won = None
            else:
                won = 1 if res == ctx.learner_side else 0
            game_stats.append((won, ctx.slug))
            for k in T.DIAG_KEYS:
                diag_totals[k] += diag.get(k, 0.0)

    def _slug_of(gi):
        return xp_plan[gi % len(xp_plan)] if xp_plan else T.SELF_SLUG

    def _admissible(slug):
        # The `not live` case is the deadlock guard: with nothing in flight there
        # is nothing to wait for, so the next game always starts.
        return (slug == T.SELF_SLUG or not live or slug in live_opp
                or len(live_opp) < MAX_OPP_IN_FLIGHT)

    free = list(range(n_slots))
    live = {}
    live_opp = collections.Counter()      # distinct opponents currently in flight
    held = []                             # skipped: their opponent is capped out
    next_gi = 0
    idle = 0
    t_progress = time.perf_counter()

    def _take_next():
        """Next game to start, or None if every candidate is capped out.

        Games are taken slightly OUT of plan order. Consuming the plan strictly
        in order would make MAX_OPP_IN_FLIGHT bound the games in flight as well
        as the models -- a worker would stall at the first game of a capped-out
        opponent with most of its slots empty, and empty slots are what make
        workers idle across a server round-trip. Skipping ahead to games whose
        opponent is already open (or to self-play, which is always admissible)
        keeps the slots full while the model count stays capped.

        Each game is still played exactly once, and learner_side stays tied to
        the plan index, so an opponent's games still alternate sides.

        LOOKAHEAD <= 0 is the DEFAULT and means strict plan order: the next game
        starts if its opponent is admissible, otherwise the worker waits. That
        wait is what keeps all six workers on the same stretch of the plan, and
        measurement says the synchronisation is worth more than the empty slots
        cost (see the constant's comment)."""
        nonlocal next_gi
        if LOOKAHEAD <= 0:
            if next_gi < n_games and _admissible(_slug_of(next_gi)):
                gi = next_gi
                next_gi += 1
                return gi
            return None
        # Only the front of `held` is worth rescanning: entries were skipped in
        # plan order and opponents open in plan order, so the oldest are the
        # first to become admissible. Scanning all of it on every fill would cost
        # LOOKAHEAD iterations per started game.
        for k in range(min(len(held), 64)):
            if _admissible(_slug_of(held[k])):
                return held.pop(k)
        scanned = 0
        # LOOKAHEAD bounds `held` itself, not just this scan: without the second
        # condition each call could push another LOOKAHEAD entries onto it and
        # the deferred list would grow to the whole round.
        while next_gi < n_games and scanned < LOOKAHEAD and len(held) < LOOKAHEAD:
            gi = next_gi
            next_gi += 1
            if _admissible(_slug_of(gi)):
                return gi
            held.append(gi)
            scanned += 1
        return None

    while next_gi < n_games or held or live:
        progressed = False
        while free:
            gi = _take_next()
            if gi is None:
                break
            slug = _slug_of(gi)
            slot = free.pop()
            ctx = _new_game(gi)
            ctx.slot = slot
            live[slot] = ctx
            if slug != T.SELF_SLUG:
                live_opp[slug] += 1
            if not _resume(ctx, None, slots, w_id):
                _finish(ctx); del live[slot]; free.append(slot)
                _release(live_opp, ctx)
            progressed = True
        for slot in np.flatnonzero(state == gpu_shm.RESPONSE):
            slot = int(slot)
            ctx = live[slot]
            value, logits = slots.read_response(w_id, slot)
            sel = _decide(ctx, value, logits)
            state[slot] = gpu_shm.IDLE
            if not _resume(ctx, sel, slots, w_id):
                _finish(ctx); del live[slot]; free.append(slot)
                _release(live_opp, ctx)
            progressed = True
        if progressed:
            idle = 0
            t_progress = time.perf_counter()
        else:
            idle += 1
            if idle > 256:
                time.sleep(0.0002)
                # A dead or wedged server answers nothing, and a worker blocked
                # on a request that never returns looks exactly like a slow
                # round: no traceback, no output, ~0% CPU. Turn it into a
                # failure instead, which map_async surfaces to the caller.
                if time.perf_counter() - t_progress > WORKER_TIMEOUT_S:
                    raise RuntimeError(
                        f"worker {w_id}: no inference response for "
                        f"{WORKER_TIMEOUT_S:.0f}s with {len(live)} games in "
                        f"flight -- the GPU inference server is not running or "
                        f"has died.")
    del state          # drop the shm view before releasing the mapping
    slots.close()
    return (samples, game_stats, diag_totals, sample_counts, dict(opp_samples),
            T._trunc_snapshot())


class _NoWeights:
    """Stand-in learner for _build_collect_args.

    The round plan, the per-worker slicing and the archive/version maps are all
    built by the trainer's own _build_collect_args, so this path cannot drift
    from the sequential one. The only thing it does that is useless here is
    {k: v.cpu() for k, v in model.state_dict().items()} -- workers under the GPU
    path hold no models at all, so an empty dict is both correct and 52 MB per
    round cheaper."""

    def state_dict(self):
        return {}


class Server:
    """Owns the shared-memory slots, the GPU model registry and the poll loop."""

    def __init__(self, learner=None, n_workers=None, in_flight=None):
        self.n_workers = n_workers or T.N_WORKERS
        self.width = in_flight or IN_FLIGHT
        # Regenerate BEFORE any worker starts, so no two workers race to write it.
        make_gen.build(write=True)
        make_gen.install(T, regenerate=False)
        self.slots = gpu_shm.ShmSlots(self.n_workers, self.width,
                                      T.num_words_encoder, create=True)
        self.registry = gpu_infer.ShellRegistry(learner)
        self.srv = gpu_infer.InferenceServer(self.slots, self.registry)
        print(f"[gpu-collect] {self.n_workers} workers x {self.width} games in "
              f"flight = {self.n_workers * self.width} concurrent games | "
              f"shm {self.slots.nbytes/1e6:.0f} MB | streams "
              f"{gpu_infer.N_STREAMS} | shells {gpu_infer.GPU_MODEL_SHELLS} | "
              f"min_batch {self.srv.min_batch}", flush=True)

    def _build_args(self, elo, round_id, total_games, archive_paths, opp_versions):
        base = _ORIG_BUILD_COLLECT_ARGS(_NoWeights(), elo, round_id=round_id,
                                        total_games=total_games,
                                        archive_paths=archive_paths,
                                        opp_versions=opp_versions)
        plans = [list(a[4]) for a in base]
        if ALIGN_PLAN:
            plans = self._align(plans)
        specs = [("learner",)]
        ids = {}
        arch_all = {}
        for a in base:
            arch_all.update(a[5])
        oppv = base[0][6] if base else {}
        for plan in plans:
            for slug in plan:
                if slug == T.SELF_SLUG or slug in ids:
                    continue
                spec = (("arch", slug, arch_all[slug]) if slug in arch_all
                        else ("opp", slug, oppv.get(slug, 0)))
                ids[slug] = len(specs)
                specs.append(spec)
        args = []
        for w, a in enumerate(base):
            args.append((w, self.slots.name, self.n_workers, self.width,
                         len(plans[w]), a[2], a[3], plans[w], ids,
                         set(arch_all), T.TRAIN_OPPONENTS))
        return args, specs

    def _align(self, plans):
        """Re-deal the same games so all workers march through the opponent
        sequence together. See the module docstring for why. The concatenation
        order of the incoming contiguous slices reconstructs the original
        opponent-major plan, and dealing THAT round-robin is what puts every
        worker at the same point in it.

        Self-play is also spread evenly rather than left in the six clumps
        _build_collect_args produces (it appends SELF_SLUG to the end of each
        worker's slice). Self-play games run the LEARNER, so they are free
        filler: they add games in flight -- which is what keeps workers busy
        across a server round-trip -- without adding a model to the tick. Left
        clumped, that filler is all spent in one stretch of the round and the
        opponent stretches run thin.
        """
        flat = [s for p in plans for s in p]
        n = len(plans)
        if SPREAD_SELF_PLAY:
            opp = [s for s in flat if s != T.SELF_SLUG]
            selfp = len(flat) - len(opp)
            if selfp and opp:
                merged, taken = [], 0
                for i, s in enumerate(opp):
                    merged.append(s)
                    # Largest-remainder placement: keep the running share of
                    # self-play games equal to its share of the whole plan.
                    want = round((i + 1) * selfp / len(opp))
                    while taken < want:
                        merged.append(T.SELF_SLUG)
                        taken += 1
                merged.extend([T.SELF_SLUG] * (selfp - taken))
                assert len(merged) == len(flat), (len(merged), len(flat))
                flat = merged
        out = [flat[w::n] for w in range(n)]
        assert sum(len(p) for p in out) == len(flat)
        return out

    def collect(self, pool, model, elo, round_id=0, total_games=None,
                archive_paths=(), opp_versions=None):
        total_games = total_games or T.GAMES_PER_ROUND
        args, specs = self._build_args(elo, round_id, total_games,
                                       archive_paths, opp_versions or {})
        self.registry.set_table(specs, learner=model)
        r = pool.map_async(_gpu_play_games_worker, args)
        self.srv.serve_until(r.ready,
                             progress_s=float(os.environ.get("GPU_PROGRESS_S", "0")))
        out = T._aggregate_results(r.get())
        if os.environ.get("GPU_INFER_STATS", "1") == "1":
            print(f"[gpu-infer] {self.srv.report()}", flush=True)
        return out

    def close(self):
        try:
            self.slots.close(unlink=True)
        except Exception:
            pass
