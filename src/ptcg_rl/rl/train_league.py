# ============================================================================
# TEST FILE -- generated from grimmsnarl_v75_league.py.
#
# INSTRUMENTATION (no behaviour change):
#   TEST-A  ev_mc + per-turn EV buckets -- lambda-independent critic quality
#   TEST-B  grad_norm percentiles       -- is GRAD_CLIP catching spikes?
#
# BEHAVIOUR CHANGES (requested, both env-configurable):
#   TEST-C  LEARNER_TEMP=1.0 / OPP_TEMP=0.5 -- split per side (was one shared
#           SAMPLING_TEMPERATURE=0.5). Each side's own T is applied consistently
#           in collection AND that side's own PPO update so its ratio stays valid.
#   TEST-D  KL_COEF=0.2 -- KL(old||new) penalty added to the loss,
#           alongside the existing clip.
#   TEST-E  hard SystemExit when the learner checkpoint is missing,
#           instead of silently training from random init.
#   TEST-G  opponent buffer: RESERVOIR sampling instead of drop-oldest FIFO.
#           Same slot count, same RAM, zero disk -- only WHICH samples are kept.
#   TEST-F  FROZEN GAUNTLET -- greedy eval vs pristine BC checkpoints every
#           GAUNTLET_EVERY rounds. The only yardstick here that cannot drift.
#   KL is now the EXACT sum over actions, direction KL(pi_old || pi_new).
# ============================================================================
# ============================================================================
# changes.md BACKPORT (v79 audit -> v80) -- APPLIED TO THIS FILE.
#
# changes.md audits a DIFFERENT lineage: grimmsnarl_v79/v80_crossplay.py, which
# is on the v79 layout with a ~1400-line INLINED encoder. This file is the
# LEAGUE trainer on the v75 layout and IMPORTS its encoder from bc_common_v75.
# So the findings do not map one-to-one, and pretending they did would have
# meant "fixing" things that are not here. What was actually done:
#
# ALREADY CORRECT HERE -- verified against the code, not assumed (no change):
#   #1  KL anchor      -- KL_COEF is live, exact-sum, printed, and in the loss.
#   #2  opponent PPO   -- _opp_train_all exists; opp_sample_list buffers EVERY
#                         game, not only losses (see play_one_game).
#   #4  sparse Adam    -- sparse=True on both bags + Adam/SparseAdam split, in
#                         BOTH the learner (main) and every opponent.
#   #5  batching       -- _make_minibatches sorts by action count into
#                         MB_LEN_BUCKET bands with a random tie-break, re-dealt
#                         every epoch. v80's fix, already present.
#   #6  advantage norm -- normalized ONCE globally before minibatching.
#   #18 opp critics    -- _atomic_save(om.state_dict()) is the full model.
#   #19 broadcast      -- workers use strict load_state_dict (raises on
#                         mismatch); the unchecked strict=False path is absent.
#   #20 paths          -- ASSET_DIR/_BASE_DIR resolve relative to __file__.
#
# NOT IN THIS FILE -- these live in modules this patch is not permitted to
# touch, and are recorded here so they are not mistaken for "done":
#   #10 LAYOUT_ID stale, #11 history word moved the energy word
#                      -> bc_common_v75.py. Mitigated here by an EXPECT_LAYOUT
#                         startup guard (see _check_layout_id) rather than left
#                         silent, but the constant itself is not ours to bump.
#   #12 _last_pos, #13 tracker window, #14 _poison_sev
#                      -> history_tracker.py. #13 is still UNVERIFIED upstream.
#   #16 model.sa, #17 HIST_KEEP/XP_HIST_KEEP
#                      -> driver-only findings. This file's `sa` is REAL (see
#                         MyModel/SelfAttnLayer) and it has no XP_HIST_KEEP, so
#                         neither finding applies. Do not "fix" them.
#
# APPLIED (each is marked `changes.md #N` at its site):
#   #3  prize-shaping counters were accumulated into diag_totals and read by
#       NOTHING -- exactly the finding. Now on the round line and in the CSV.
#   #7/#8/#9 zero_untrained_rows(): the measured warm-start fix. This file
#       previously zeroed NOTHING -- not even v79's 119 slots -- so every row
#       BC never trained entered PPO at N(0,1) init. See that function.
#   #15 the two `except Exception: pass` around record_action now count into
#       TRUNC['record_action_err'], printed as RECERR=. Non-zero means the
#       history word's action-sourced slots are silently dead.
#   #21 ENUM_CAP/GROUP_CAP truncation is counted per worker and printed as
#       trunc=E/G instead of dropping legal actions in silence.
#   #22 doc drift: the startup banner printed a hardcoded "LOGIT_SCALE=5.0"
#       while POLICY_LOGIT_SCALE is 1.0, and claimed "reward=win/loss only"
#       while PRIZE_MILESTONES has been live for the whole lineage.
#   v80 instrumentation: trained_d/grown_d drift split, rawA/EV already
#       present, and the new columns go to a NEW CSV (see METRICS_LOG_NAME).
#
# DELIBERATELY NOT APPLIED -- v80 itself lists these as Pending, and doing them
# here would be inventing changes the audit explicitly declined to make:
#   #23 VALUE_COEF warmup, #24 fp32 for log_softmax/KL, LR-vs-MAX_HOURS
#   schedule keying, per-opponent optimizer retention.
# ============================================================================
# ============================================================================
# BEFORE RUNNING THIS ON A DIFFERENT MACHINE, READ THIS.
#
# Every memory-related number below (N_WORKERS, XP_CACHE_MAX, GAMES_PER_ROUND,
# OPP_BUFFER_MAX) was tuned against ONE specific machine's measured commit
# ceiling -- not derived from a formula that adapts to different hardware.
# That machine has repeatedly read 94-99% commit at these settings. If you're
# running this on a machine with less than ~40GB of commit headroom (Windows:
# physical RAM + pagefile), these defaults may not leave you the safety
# margin they were built for.
#
# DO NOT walk away from the first run unattended. Do this instead:
#
# 1. Read the startup budget line before anything else happens:
#       [budget] N workers x [...] = X GB projected worker commit | now Y GB
#       -> projected Z/W GB (P% of commit limit)  OK / WARNING
#    If this prints WARNING instead of OK, stop and lower N_WORKERS or
#    XP_CACHE_MAX before continuing -- don't let it run anyway "to see".
#
#    !! BUT "OK" IS NOT A CLEARANCE. MEASURED 2026-08-01: this line printed
#    "projected 28.5/39.6 GB (72% of commit limit)  OK" on a run that then
#    spent its entire life at 93-99% commit. The projection is optimistic by
#    ~6.5 GB because it assumes a main process of ~8.7 GB (see N_WORKERS)
#    when the real one reached 15.2 GB. Treat WARNING as disqualifying and
#    OK as merely "not obviously broken" -- step 2 is the real check, not
#    this line. See section 4 of the RUN CONFIGURATION block below.
#
# 2. Watch the "memory |" line for at least the first 2-3 rounds:
#       memory | samples ... | commit  XX.X/YY.Y GB (ZZ.Z%) | main-proc W GB
#    Below ~90% commit: fine, let it run.
#    90-97%: workable but tight -- keep an eye on it for a few more rounds,
#       don't leave it unattended overnight yet.
#    97%+, or the commit LIMIT itself growing round over round (Windows
#       auto-expanding the pagefile under pressure): STOP THE RUN. This is
#       the exact silent-wedge precursor MEMORY FIX 4 exists to catch --
#       alive process, no traceback, ~0% CPU, looks identical to "still
#       working" from the outside. Waiting for it to actually hang wastes
#       the whole session; the warning sign shows up rounds before the hang
#       does.
#
# 3. If it's tight, the knobs to turn down, in order of impact:
#       - N_WORKERS (biggest single lever -- each worker's cache + base
#         footprint is the dominant cost, not the main process)
#       - XP_CACHE_MAX (shrinks each worker's per-slot cache; more reloads,
#         less memory)
#       - GAMES_PER_ROUND (shrinks everything proportionally, but changes
#         training dynamics too -- last resort, not first)
#
# This isn't a one-time check. If you change hardware, change N_WORKERS,
# or move to a machine with a different RAM/pagefile setup, repeat steps
# 1-2 before trusting a long unattended run again.
# ============================================================================

# ============================================================================
# RUN CONFIGURATION -- VERIFY ALL FOUR SECTIONS BEFORE LAUNCHING.
#
# Last audited 2026-08-01 against BOTH the code and a real run's stdout
# (league_training_test_1_stdout.log). That audit found THREE separate places
# where this file's own comments, its README, and the code disagreed with
# each other -- so do not trust a prose description in this repo (including
# this block) that you have not checked against the constant it describes.
# If you change any value named here, update this block in the SAME edit.
# ============================================================================
#
# --- 1. GAME BUDGET PER ROUND: 2000 = 300 self-play + 1700 combined pool ---
#
#     GAMES_PER_ROUND           = 2000
#     SELF_PLAY_GAMES_PER_ROUND = 300
#     -> _round_split() returns sp_count=300, opp_total=1700.
#
# The 1700 is ONE COMBINED pool. The 26 meta decks and every MA archive
# snapshot compete for it through a SINGLE Elo-weighted allocation in
# _plan_excluding_self_play(). There is NO separate archive carve-out and no
# ARCHIVE_GAMES_PER_ROUND constant -- if you are reading README_v10.2.md,
# note that it documents a 1500/200/300 three-way split governed by an
# ARCHIVE_GAMES_PER_ROUND that DOES NOT EXIST anywhere in this file. The
# README is stale on this point; the code is authoritative.
#
# THESE ARE DEFAULTS, AND DEFAULTS HAVE HISTORICALLY NOT BEEN WHAT RAN.
# GAMES_PER_ROUND previously defaulted to CROSSPLAY_GAMES (== 309, the
# OPP_QUOTA sum) while every comment in the file described 1700 or 2000,
# because the real launches always set the env var and nobody reconciled the
# fallback. The 2026-08-01 run actually executed at 1700 total / 200
# self-play -- matching NEITHER the then-default nor the README. Before
# trusting the numbers above, confirm the launch environment is not
# overriding GAMES_PER_ROUND / SELF_PLAY_GAMES_PER_ROUND, and cross-check
# against the first round's own log line: the timing row's games/s x
# round_wall should reconstruct GAMES_PER_ROUND, and the "WR x% (Ng)" count
# should be ~opp_total (self-play games are excluded from WR, being
# learner-vs-learner with no meaningful win/loss).
#
# --- 2. OPPONENT-POOL CADENCE: 5 rounds internal, 25 rounds visible -------
#
# Two DIFFERENT intervals, routinely confused. Both matter:
#
#     OPP_TRAIN_UPDATE_EVERY = 5   -- each opponent takes a PPO step, chained
#                                     onto its own previous weights via
#                                     persisted optimizer state. NOT visible
#                                     to workers. The learner does not see
#                                     any of this.
#     OPP_TRAIN_EVERY        = 25  -- the PUBLISH boundary: the trained
#                                     weights become what workers actually
#                                     load. This is the only interval at
#                                     which the pool the learner FACES
#                                     changes.
#
# Between publishes, opponent weights evolve silently on disk while the
# learner keeps playing the last published snapshot, unchanged, for the full
# 25-round window -- that dwell time is the entire point (see the v10.2
# header below for why this is synchronized rather than staggered).
# OPP_TRAIN_EVERY must stay a whole multiple of OPP_TRAIN_UPDATE_EVERY;
# asserted at the constant.
#
# ONE INTERVAL, THREE EFFECTS. Every OPP_TRAIN_EVERY (25) rounds, at the
# same boundary and in this order (see the publish block in main()):
#     (a) the learner is snapshotted into the MA archive as
#         shxp_{rnd+1}.pth and seeded into `elo` at ELO_INITIAL (1500),
#         becoming a full Elo-rated opponent from the next round onward;
#     (b) all 26 opponents publish their latest trained weights;
#     (c) Elo is reset (section 3).
# So "MA archive updates every 25 rounds" and "the meta-deck pool updates
# every 25 rounds" are the same event, not two schedules that happen to
# coincide. Changing OPP_TRAIN_EVERY moves all three together.
#
# --- 3. ELO RESET: "full" -- EVERYTHING to 1500, INCLUDING THE LEARNER ----
#
#     ELO_RESET_MODE = "full"   (changed 2026-08-01 from "decay")
#
# On every publish boundary, all 26 opponents, every MA archive member, AND
# the learner snap to exactly ELO_INITIAL (1500). ELO_RESET_DECAY is now
# DEAD unless ELO_RESET_MODE is put back to "decay" via env var.
#
# KNOWN AND ACCEPTED COST -- do not report this as a bug: this file's own
# log shows rating separation takes 12+ rounds to rebuild from flat 1500.
# With a 25-round window that means roughly the FIRST HALF of every window
# runs on near-flat ratings, during which _plan_excluding_self_play's
# Elo-weighted 70% is close to an even split and the difficulty ladder is
# effectively off. Allocation only starts skewing meaningfully in the back
# half of each window. If you want the skew active sooner, that is an
# argument for "decay" (which preserves relative ORDERING through the
# reset), not a defect in this code. The rationale block at ELO_RESET_MODE
# still argues for "decay" and is left intact on purpose -- "full" is a
# deliberate override of that reasoning, not an oversight.
#
# --- 4. MEMORY: THE LAST RUN WAS ALREADY OVER THE STOP THRESHOLD ---------
#
# Read this together with the machine block at the top of this file. From
# league_training_test_1_stdout.log, at the SMALLER 1700-game config:
#
#     startup [budget] line:  projected 28.5/39.6 GB (72%)  OK
#     actual commit, r0-r9:   96.5%, 98.9%, 94.9%, 99.0%, 96.8%, ... 97.4%
#     commit LIMIT, r0-r9:    39.6 -> 40.6 -> 42.7 -> 43.7 -> 45.7 GB
#     main-proc commit:       13.38 -> 15.20 GB
#
# BOTH of the top-of-file "STOP THE RUN" conditions were met continuously:
# sustained 97%+ commit, AND the commit limit itself growing round over
# round (Windows auto-expanding the pagefile under pressure). The run did
# not visibly fail, which is exactly the trap -- the failure mode being
# guarded against is a SILENT wedge with alive PIDs and ~0% CPU, so "it
# finished last time" is not evidence of headroom.
#
# The startup projection is not trustworthy here (~6.5 GB optimistic): the
# N_WORKERS comment's budget assumes a main process of ~8.7 GB after its
# allocator ramp plateaus, and the measured value was 15.2 GB and still
# climbing at round 9. The projection also does not model main-process
# growth at all.
#
# The 1700 -> 2000 increase itself is NOT the main risk -- sample buffers
# measured ~414 MB at 1700 games, so ~490 MB at 2000, i.e. roughly +75 MB.
# The risk is that there was no headroom left to absorb even that. Opponent
# buffers stay bounded by OPP_BUFFER_MAX (40000/slug, ~2.6 GB pool-wide
# worst case) but will now reach that cap sooner, since opponent-side
# samples scale with the 1500 -> 1700 opponent-game increase.
#
# BEFORE AN UNATTENDED RUN AT 2000, do at least one of:
#     - N_WORKERS 4 -> 3            (biggest lever; ~2.5 GB per worker)
#     - XP_CACHE_MAX 12 -> 8        (~320 MB per worker; costs some reloads)
#     - correct WORKER_BASE_COMMIT_MB / the main-process assumption so the
#       [budget] line stops printing a falsely reassuring OK
# and watch the per-round "memory |" line for the first 2-3 rounds
# regardless. Do not leave the first 2000-game run unattended overnight.
# ============================================================================

# grimmsnarl_v75_league.py -- PPO-Clip + critic on the cabt crossplay env.
#
# = garchomp_v10.2_crossplay.py's LEAGUE (Elo allocation, trainable opponents,
#   MA archive, worker pool, memory budgeting -- all unchanged)
# + the v75 ENCODER/DECODER, imported from bc_common_v75.
#
# WHAT CHANGED FROM v10.2, and nothing else did:
#   * encoder/decoder are IMPORTED from _assets_v75/bc_common_v75.py, never
#     copied -- see the v75 encoder/decoder block further down for why a private
#     copy is the specific failure this lineage already had.
#   * 24 -> 26 encoder words, encoder_size 22000 -> 27000, STATIC_W 55 -> 173.
#     New: card semantics, attached semantics, hand semantics + aggregate,
#     stadium static block, 5 turn flags, board-scalar word, history word.
#   * decoder 75119 -> 75599: PLAY_STATIC (173) + ATK_SEM (134) +
#     ATTACH_STATIC (173) appended. The functional-state region is untouched.
#   * HistoryTracker threaded through EVERY game loop, training and eval alike
#     (play_one_game and _greedy_move). This is load-bearing: the v75 lineage
#     measured 5% instead of 53% when play-time history disagreed with
#     train-time history. 72 of 137 history slots are live via HIST_KEEP.
#   * decoder attention REORDERED to v75's: two CROSS layers, then one trailing
#     self-attention (SelfAttnLayer). v10.2 ran self-attention first, on raw
#     card-id embeddings, before any board context existed.
#     NUM_LAYERS_DECODER 1 -> 2 and now counts CROSS layers only.
#
# THREE THINGS FROM v75 WERE DELIBERATELY *NOT* ADOPTED -- these are judgment
# calls, not oversights, and each is argued at its definition:
#   1. The CRITIC. bc_common_v75 still uses the pre-v9 encoder_fc uniform mean
#      over tokens; v10.2's learned [VALUE] token + 2-layer MLP is kept. A BC
#      checkpoint carries encoder_fc and no value head, which is exactly the
#      fresh-init case _load_compatible exists for.
#   2. sparse=True EmbeddingBags (v10.2 FIX 12) are kept over v75's dense ones.
#      Shapes are identical, so v75-trained checkpoints still load; only the
#      gradient type differs, and main()'s SparseAdam split needs it.
#   3. Deck/quota SOURCE. v75 reads bc_clusters/*.json + opp_quota_v75.json,
#      neither of which exists in this repo. OPP_DECKS / OPP_QUOTA stay as the
#      hardcoded 26-archetype tables below. Forced by assets, not preference.
#
# !! CHECKPOINTS: nothing from the v5/v9/v10 lineage can load here. encoder_bag
# is 27000 rows (was 22000) and decoder_bag 75631 (was 75119), so every
# old *.pth and shxp_*.pth from those lineages is architecturally dead for this
# file. It needs BC checkpoints matching LAYOUT_ID "v85" (see the CrossplayModel
# splice further down), in ASSET_DIR/bc_models_v85_final/ -- e.g. extracted
# from bc_models_v85_zeroinit_policy.zip. Shape mismatches are refused loudly
# at startup rather than silently scrambling weights.
#
# ORIGINAL v10.2 / v8 HEADER FOLLOWS -- read the encoder/decoder paragraphs in
# it as HISTORICAL. They describe the 24-word / STATIC_W=55 / 75119 layout this
# file no longer uses.
#
# v10.2 = v9.2 (Elo league training) + TRAINABLE OPPONENTS on a SYNCHRONIZED
# schedule. Network architecture is UNCHANGED from v9.2 -- see that file's
# header; nothing here touches the encoder, decoder, or MyModel.
#
# WHAT'S NEW: the opponent side of every crossplay game now records its own
# samples too (v9.2 discarded them). Every OPP_TRAIN_EVERY rounds (default
# 25), ALL 26 opponents run one PPO update together from whatever they
# accumulated, then go back to being frozen for another full window.
#
# WHY SYNCHRONIZED, NOT STAGGERED (rejected v10's rnd%5==i%5 schedule):
# dwell time. The learner needs a STABLE, unchanging opponent to make real
# progress -- this file's own 54-round log shows crustle_v1 needed ~26 rounds
# to climb from 13.8% to a stable 50%+ win rate against a completely static
# target. A staggered schedule also assumes every opponent gets a similar
# game count per round, which is true under v10's static OPP_QUOTA but FALSE
# here -- this file's Elo allocator deliberately gives hard opponents several
# times more games than easy ones. A synchronized window gives every opponent
# a full, uninterrupted stretch of stability regardless of its Elo-driven
# game count, then swaps the whole pool at once.
#
# EXPLICITLY REJECTED, do not reintroduce: v10's staggered per-slug schedule;
# difficulty tiers with per-tier sample floors/buffer caps/dwell windows; a
# win-rate-crossing trigger; a MIN_WAIT/MAX_WAIT bracket; a minimum-sample
# floor gate before training. All considered and dropped for the single
# synchronized interval.
#
# EVALUATION WARNING: once opponents train, the per-round "WR x%" line is
# measured against a DRIFTING pool -- it is no longer a fixed yardstick and
# can fall while the bot genuinely improves. The CKPT_EVAL_EVERY eval against
# _start_model is UNCHANGED and is the real progress curve (frozen BC clone,
# passed by explicit state dict, never touches the trainable opponent copies).
#
# ORIGINAL v8 HEADER FOLLOWS ------------------------------------------------
#
# Pilot deck: GRIMMSNARL (grimmsnarl_v1's list -- see PILOT_DECK below; the
# "Cynthia's Garchomp ex" this line used to name has not been the pilot deck
# since v10.2). Every collection game is the learner vs one opponent clone
# piloting its OWN real decklist (26 archetypes, Elo-weighted allocation), plus
# a fixed live self-play slot. 2000 games/round = 300 self-play + 1700 pool.
#
# REWARD: win/loss (+1 / -1, terminal) PLUS zero-sum prize-milestone shaping,
# discounted by GAMMA/TD_LAMBDA.
#
# changes.md #22 (doc drift): this paragraph used to read "win/loss ONLY ...
# there is no prize-milestone shaping", which has been false since
# PRIZE_MILESTONES was adopted -- see that constant, _credit_prize_deltas, and
# the end-of-game reconciliation in play_one_game. The schedule sums to 1.00,
# which is load-bearing twice (it sets max |return| = 2.0 to match VALUE_SCALE,
# and keeps shaping from outranking the game result). There is still no
# potential-based shaping of any kind -- the dead `phi` slot was removed, see
# RSample. Believing the old sentence would make the +-2.0 return range and
# VALUE_SCALE=2.0 look unexplainable.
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

# ============================================================================
# SEEDING / REPRODUCIBILITY
#
# READ THIS BEFORE EXPECTING BIT-IDENTICAL RUNS -- YOU WILL NOT GET THEM, AND
# THE REASON IS NOT FIXABLE FROM PYTHON.
#
# The game engine is a native DLL. Its exported surface is exactly:
#     BattleStart, BattleFinish, GetBattleData, Select, VisualizeData,
#     AgentStart, AllAttack, AllCard, SearchBegin/Step/End/Release
# battle_start(deck0, deck1) forwards ONLY the 120 card ids -- there is no seed
# parameter and no seeding function anywhere in the binding. Deck shuffles,
# opening hands, prize layout and coin flips therefore come from an RNG inside
# the DLL that this process cannot address. Two runs WILL see different cards.
#
# WHAT THIS BLOCK DOES FIX -- all of it real, and all of it currently random
# run-to-run:
#   1. Fresh-init weights. The BC checkpoint has no `sa.attn.*`, so 7 tensors
#      are randomly initialised on every launch. Today two runs literally start
#      from different networks. This pins them.
#   2. torch.multinomial in reinforce_agent -- the action actually sampled.
#   3. _make_minibatches: the random.random() tie-break and the shuffle of
#      batch order, i.e. which samples share a gradient step.
#   4. build_field_plan / _plan_excluding_self_play shuffles.
#   5. The reservoir buffer draw.
#   6. Per-worker streams, derived from (GLOBAL_SEED, tag) so workers stay
#      DIFFERENT from each other -- seeding them identically would make all 6
#      play the same games -- but identical across runs.
#
# WHAT STAYS NON-DETERMINISTIC:
#   * the engine RNG above;
#   * CUDA atomics in the sparse EmbeddingBag backward (no deterministic
#     kernel exists), which is why use_deterministic_algorithms is warn_only.
#
# So: same seed => identical starting weights, identical data ordering,
# identical allocation; NOT identical card draws. Trajectories stay close early
# and diverge later. That is still worth having -- for an A/B it removes init
# and ordering as confounds, which is most of the run-to-run variance you can
# actually control.
#
# PYTHONHASHSEED must be set BEFORE the interpreter starts (str hashing is
# randomised per process, which perturbs set iteration order). The launcher
# exports it; this re-exec is the fallback if you run the .py directly.
# ============================================================================
GLOBAL_SEED = int(os.environ.get("GLOBAL_SEED", "1234"))
DETERMINISTIC = bool(int(os.environ.get("DETERMINISTIC", "1")))

if DETERMINISTIC and os.environ.get("PYTHONHASHSEED") != str(GLOBAL_SEED):
    os.environ["PYTHONHASHSEED"] = str(GLOBAL_SEED)
    if os.environ.get("_SEED_REEXEC") != "1":
        os.environ["_SEED_REEXEC"] = "1"
        os.execv(sys.executable, [sys.executable] + sys.argv)


def _seed_all(seed, tag=""):
    """Seed every RNG this process will draw from.

    `tag` makes each worker's stream distinct while keeping it reproducible:
    workers must NOT share a stream (they would play identical games) but must
    be the same from run to run. zlib.crc32 is used rather than hash() because
    hash() of a str is salted per process and would defeat the whole point."""
    import zlib
    s = (seed + zlib.crc32(tag.encode())) & 0x7FFFFFFF if tag else seed & 0x7FFFFFFF
    random.seed(s)
    try:
        import numpy as _np
        _np.random.seed(s % (2 ** 32))
    except Exception:
        pass
    import torch as _t
    _t.manual_seed(s)
    if _t.cuda.is_available():
        _t.cuda.manual_seed_all(s)
    return s
if os.environ.get("HOPS_FORCE_CPU") == "1":
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")
import torch
import numpy as np
import multiprocessing, queue, concurrent.futures

# ASSET_DIR holds the read-only inputs this trainer consumes: the cg/ engine,
# the inlined bc_common encoder/decoder's two semantics JSONs, opp_quota_v75.json
# / deployment_decks_v75.json (the roster/deck tables -- "v75" there just names
# the roster generation, not a model layout), and the bc_models_v85_final/
# opponent + learner checkpoints (v85-shaped -- see the CrossplayModel splice
# further down). It is NOT where output goes -- every artifact this run
# produces lands under OUT_DIR (see below).
#
# DIRECTORY FIX: was r"C:\Users\Riyan\Downloads", a hardcoded path on a
# different machine's user profile. Everything this file needs now lives under
# the repo at D:\TCG\training\_assets_v75\, resolved RELATIVE to this file so
# the tree can be moved without editing code. Nothing outside TCG is read.
# In THIS environment _assets_v75/ does not exist as a subfolder -- the roster
# JSONs and bc_models_v85_final/ sit directly under Downloads instead. That
# means ASSET_DIR must be set to that Downloads path (env var) when running
# here; left at this default, _QUOTA_PATH/_DECKS_PATH below fail to open and
# OPP_CKPT/RESUME_WEIGHTS point at a directory that doesn't exist.
ASSET_DIR = os.environ.get("ASSET_DIR", os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "_assets_v75"))

# v85 -> v86y ENCODER remap (see _migrate_v85_encoder). Searched next to this
# file first, then ASSET_DIR/ajspidy, because the trainer is imported both
# directly and from inside ajspidy's worker processes. Import failure is NOT
# fatal here -- it is raised at the point a v85 checkpoint actually arrives, so
# non-league uses of this module still import cleanly.
_V86_MIGRATE = None
for _mig_dir in (os.path.dirname(os.path.abspath(__file__)),
                 os.path.join(ASSET_DIR, "ajspidy"), ASSET_DIR):
    try:
        if _mig_dir not in sys.path:
            sys.path.insert(0, _mig_dir)
        import v86x_migrate as _V86_MIGRATE
        break
    except Exception:
        _V86_MIGRATE = None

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
OUT_DIR = os.environ.get("OUT_DIR", os.path.join(_BASE_DIR, "runs", "grimmsnarl_v75_league"))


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


def _normalize_ckpt_keys(model, sd):
    """Reconcile FLAT checkpoints with this file's NESTED (base.*) model.

    MyModel wraps bc_common_v75's model as `self.base` (a ditto of
    CrossplayModel), so every trunk/policy key is 'base.'-prefixed. This trainer
    now warm-starts from ASSET_DIR/bc_models_v85_final/*.pth, which is already
    NESTED (base.*, plus value_token/value_head/decoder_norm) and passes through
    untouched. This function stays in place as tolerance for two OLDER, FLAT
    shapes, in case one is ever fed in instead:
      * a pre-v85 bc_models_*_final/*.pth -- saved straight from bc_common's MyModel
      * this file's own pre-ditto checkpoints
    Left alone they would match NOTHING, and _load_compatible would silently
    fresh-init the entire network -- a warm start that quietly isn't one, which
    reads as "PPO is learning very slowly" rather than as an error. That is the
    single most expensive way this change could go wrong, so it is handled here
    rather than left to each call site.

    Crossplay solves the same problem by loading into `model.base` directly
    (its load_ckpt, line 168). Prefixing instead is equivalent for the base
    keys and additionally lets a NESTED checkpoint (crossplay's own output, or
    this file's post-ditto output, which carry sa.*) pass through untouched.

    Detection is by content, not by filename: if the checkpoint already has any
    'base.' key it is nested and returned as-is."""
    if not sd:
        return sd
    own = model.state_dict()
    if any(k.startswith("base.") for k in sd):
        return sd                                  # already nested
    if not any(k.startswith("base.") for k in own):
        return sd                                  # model is flat too; nothing to do
    # Prefix a key ONLY if that lands somewhere real. Blindly prefixing
    # everything would rewrite a flat checkpoint's TOP-LEVEL 'sa.*' (this
    # file's own pre-ditto output had sa at the top level, not under base) into
    # 'base.sa.*', which does not exist -- silently discarding the trailing
    # self-attention instead of warm-starting it.
    out = {}
    for k, v in sd.items():
        out["base." + k if ("base." + k) in own else k] = v
    return out


def _migrate_v85_encoder(model, sd, quiet=False):
    """Remap a v85-layout ENCODER into v86y row space. MEASURED-CRITICAL.

    WHY THIS EXISTS. _migrate_append_only below only handles growth at the END of
    a table. That is true of the decoder (75631 -> 75657) and false of the
    encoder: POKE_EXTRA_W 14 -> 22 widens each of the 4 Pokemon blocks, and the
    turn word grew 59 -> 1516, so the energy word that follows it moves by 1489.
    encoder_size is 27000 in BOTH layouts, so the shapes agree, the shape filter
    keeps the tensor, and every v85 weight lands at a v86y index meaning
    something else. Nothing errors.

    MEASURED COST OF NOT DOING THIS: every one of the 70 league opponents, every
    gauntlet model and every archive shell ran on a scrambled encoder for a whole
    5h run. The gauntlet read 96.8% and a 500-game mirror read 98.2% -- neither
    is a strength measurement, both are measurements of a v85 brain wired to the
    wrong senses -- while the learner, optimised against that broken field, ended
    up LOSING to its own BC start 25.2% / 500 games (argmax, both v86y-native).

    The remap is a no-op on anything that is not v85-shaped (looks_v85 keys off
    decoder rows == 75631), so the learner's own v86y resume passes through
    untouched.

    A MISSING MODULE IS A HARD ERROR, NOT A DEGRADATION. Silently continuing is
    precisely the failure this function exists to remove, so a v85 checkpoint
    arriving with no migrator available raises instead of loading scrambled.
    """
    # v88 CLEAN BREAK: no migration path exists or should. Every earlier layout
    # is refused outright rather than remapped.
    #
    # This inverts the v86y policy deliberately. Remapping was introduced to
    # keep 70 v85 opponents usable inside a v86y shell, and its ABSENCE is what
    # silently scrambled them (encoder_bag is 27000 rows in both, so the shape
    # filter kept the tensor and every weight landed on a different feature --
    # 32.8% of opponent decisions changed, nothing errored). Under v88 all 87
    # decks are trained fresh, so nothing needs bridging, and a loud refusal
    # removes the entire failure class instead of re-implementing the bridge.
    _dk = next((k for k in sd if k.endswith("decoder_bag.weight")), None)
    if _dk is not None:
        _rows = int(sd[_dk].shape[0])
        _own_dk = next((k for k in model.state_dict()
                        if k.endswith("decoder_bag.weight")), None)
        _want = int(model.state_dict()[_own_dk].shape[0]) if _own_dk else None
        if _want is not None and _rows != _want:
            raise RuntimeError(
                f"REFUSING a foreign-layout checkpoint: decoder has {_rows} rows, "
                f"{LAYOUT_ID} needs {_want}. v88 is a clean break -- there is no "
                f"migration path. Train BC on {LAYOUT_ID} instead of converting.")
    if _V86_MIGRATE is None:
        return sd
    own = model.state_dict()
    ek = next((k for k in own if k.endswith("encoder_bag.weight")), None)
    dk = next((k for k in own if k.endswith("decoder_bag.weight")), None)
    if ek is None or dk is None:
        return sd
    return _V86_MIGRATE.migrate(sd, int(own[ek].shape[0]),
                                int(own[dk].shape[0]), quiet=quiet)


def _load_compatible(model, sd, quiet=False):
    """Load only params whose name+shape match, leaving the rest at fresh init.
    Needed because the value head changed shape: an OLD checkpoint (single Linear
    `encoder_fc`) loaded into the new [VALUE]-token + 2-layer-MLP model has keys
    that no longer exist and lacks keys that now do, so a strict load_state_dict
    would raise. The shared trunk and the whole policy path still warm-start
    exactly as before; only the new critic trains from scratch, which is the point
    of the upgrade. Old 'encoder_fc.*' keys are ignored; 'value_head.*' /
    'value_token' start fresh.

    quiet=True (TEST-FILE ADDITION): suppresses the print below. Every one of
    the up to N_WORKERS x 26 opponent-cache warm-ups (get_opp's first load of
    each deck per worker process) hits this exact same fresh/ignored pattern --
    informative once at startup for the LEARNER's own resume, pure repetitive
    noise for opponents that all share the identical BC-checkpoint shape.

    !! v85 TRANSPLANT -- WHY THE MIGRATION BELOW IS NOT OPTIONAL. This function
    drops any param whose SHAPE disagrees, leaving it at fresh init. That was
    harmless while the only mismatch was the small value head. It is NOT
    harmless now: v85's decoder_bag is 75631 rows against a v75 BC checkpoint's
    75599, so without migrating first, `decoder_bag.weight` would be dropped and
    EVERY opponent, every gauntlet model and every archive snapshot would run on
    a RANDOM decoder table -- silently, with only a count in a log line nobody
    reads. That is the single most expensive way this transplant could go wrong,
    so it is handled at this choke point rather than at each call site."""
    sd = _normalize_ckpt_keys(model, sd)
    sd = _migrate_v85_encoder(model, dict(sd), quiet=quiet)
    sd = _migrate_append_only(model, dict(sd), quiet=quiet)
    own = model.state_dict()
    keep = {k: v for k, v in sd.items() if k in own and own[k].shape == v.shape}
    fresh = [k for k in own if k not in keep]
    ignored = [k for k in sd if k not in keep]
    model.load_state_dict(keep, strict=False)
    if not quiet and (fresh or ignored):
        print(f"  warm-start: {len(keep)} params loaded | {len(fresh)} fresh-init "
              f"({sorted(fresh)[:3]}) | {len(ignored)} ckpt keys ignored ({sorted(ignored)[:3]})", flush=True)
    return model


def _migrate_append_only(model, sd, label="", quiet=False):
    """v85's load_ckpt APPEND-ONLY EMBEDDING GROWTH, applied to this loader.

    WHY THIS IS NOW REQUIRED. The v85 transplant grew decoder_bag 75599 -> 75631
    (ATK_ENERGY 12 + NUMBER_EXT 20). Every v75-era BC checkpoint therefore has a
    SHORTER decoder table, and the flat refusal below used to reject it outright
    -- which would make this file unable to warm-start from any checkpoint that
    actually exists.

    The migration is sound ONLY because the new rows are APPENDED: every old
    index still means exactly what it meant, so copying the old rows into the
    prefix preserves meaning, and the new rows stay at init (and are then zeroed
    by zero_untrained_rows, which is what makes step 0 identical to the BC
    policy).

    THE REVERSE IS REFUSED, deliberately: a checkpoint LARGER than the model
    means rows were removed or INSERTED, and after an insert no index can be
    trusted -- that is changes.md #11's failure, where growing the history word
    silently relocated everything downstream. Loading it would not error, it
    would just mean the wrong thing everywhere."""
    own = model.state_dict()
    for k, v in list(sd.items()):
        w = own.get(k)
        if w is None or w.shape == v.shape:
            continue
        if (v.dim() == 2 and w.dim() == 2 and v.shape[1] == w.shape[1]
                and v.shape[0] < w.shape[0]):
            grown = w.clone()
            grown[:v.shape[0]] = v
            sd[k] = grown
            if not quiet:
                print(f"  migrated {label}{k}: {tuple(v.shape)} -> {tuple(w.shape)} "
                      f"({w.shape[0] - v.shape[0]} new rows at init)", flush=True)
        else:
            raise RuntimeError(
                f"{label}{k}: checkpoint {tuple(v.shape)} vs model {tuple(w.shape)} "
                f"-- NOT an append-only growth. Rows were removed or inserted, so "
                f"no decoder/encoder index can be trusted; refusing to load rather "
                f"than silently scrambling every lookup.")
    return sd


def _load_model_weights(model, path, map_location="cpu"):
    """Load a checkpoint into `model`.

    Two tolerances, for two different reasons:
      * SHAPE, append-only growth -> MIGRATED (see _migrate_append_only). The
        v85 decoder is 32 rows longer than the v75 BC checkpoints', and those
        rows are appended, so the old ones still mean what they meant.
      * NAME -> tolerated via _load_compatible. v85's critic is value_token +
        value_head where v75 had encoder_fc, so a BC checkpoint legitimately
        carries the old key and lacks the new ones.
    Anything that is neither still raises loudly."""
    sd = _load_weights(path, map_location=map_location)
    sd = _normalize_ckpt_keys(model, sd)
    sd = _migrate_append_only(model, sd)
    _load_compatible(model, sd)   # tolerant on NAMES: new value head starts fresh


# MEMORY FIX 1 -- spawned workers must NOT create a CUDA context.
# With multiprocessing "spawn", every worker re-imports this module top-to-
# bottom, so this block used to run in all N_WORKERS children too. Each CUDA
# context was MEASURED at ~257 MB of private commit (1613 MB with vs 1356 MB
# without, same process otherwise) -- ~2.6 GB wasted across 10 workers, on a
# box whose commit limit is ~47.8 GB. Workers never touch the GPU: they load
# every model with map_location="cpu", run torch.set_num_threads(1), and do
# inference only. `device` is read by _forward_batch/ppo_update, which run in
# the MAIN process exclusively; worker-side inference reads the device off
# `next(model.parameters()).device` instead, so CPU here is correct, not a
# downgrade. Detected via process name -- "MainProcess" in the parent,
# "SpawnPoolWorker-N" in pool children.
_IS_WORKER_PROC = multiprocessing.current_process().name != "MainProcess"
try:
    if (not _IS_WORKER_PROC) and torch.cuda.is_available():
        _t = torch.zeros(1, device="cuda") + 1
        del _t
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
except Exception as _e:
    print(f"CUDA unavailable ({_e}), falling back to cpu")
    device = torch.device("cpu")
if not _IS_WORKER_PROC:
    print("device:", device)
# SEEDING: main process. Workers re-seed themselves per round (see
# _play_games_worker) because "spawn" re-imports this module, which would
# otherwise give every worker the identical stream and therefore identical games.
if DETERMINISTIC:
    _seed_all(GLOBAL_SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    try:
        # warn_only: the sparse EmbeddingBag backward has no deterministic CUDA
        # kernel, so a hard error here would simply refuse to run. Everything
        # that CAN be deterministic still is.
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception:
        pass
    if not _IS_WORKER_PROC:
        print(f"seeding: GLOBAL_SEED={GLOBAL_SEED} | cudnn.deterministic=True | "
              f"PYTHONHASHSEED={os.environ.get('PYTHONHASHSEED')} | "
              f"NOTE engine card shuffles are NOT seedable -- runs will not be bit-identical",
              flush=True)

import contextlib
USE_BF16 = (device.type == "cuda") and os.environ.get("BF16", "1") == "1"
def _AUTOCAST():
    return torch.autocast("cuda", dtype=torch.bfloat16) if USE_BF16 else contextlib.nullcontext()
if not _IS_WORKER_PROC:
    print("bf16 autocast:", USE_BF16)

# Agg = render straight to PNG, no display server needed -- works headless on
# Kaggle/servers the same as it does locally.
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ===== ROSTER (v75) =========================================================
# LOADED from _assets_v75/, not hardcoded. v10.2 carried PILOT_DECK, OPP_QUOTA
# and a 26-entry OPP_DECKS as literals; the v75 roster is 69 opponents x 60
# cards, which as literals would be unreadable and would silently rot the
# moment the cluster set is regenerated. Both files ship next to the
# checkpoints they describe, so a roster change is a data change.
#
# Reading at import time is safe under multiprocessing "spawn": each worker
# re-imports this module and re-reads the same two files, exactly as it
# re-evaluated the literals before.
#
# PROVENANCE: deployment_decks_v75.json is generated from the human-readable
# deployment_decks.txt (its "DECK IDS TO PILOT" section), which also records,
# per cluster, which member list was picked and why -- keep both.
_QUOTA_PATH = os.path.join(ASSET_DIR, "opp_quota_v88.json")
_DECKS_PATH = os.path.join(ASSET_DIR, "deployment_decks_v88.json")
with open(_QUOTA_PATH, "r", encoding="utf-8") as _f:
    OPP_QUOTA = json.load(_f)
with open(_DECKS_PATH, "r", encoding="utf-8") as _f:
    _DECK_TABLE = json.load(_f)["decks"]

# The learner's own cluster. Its "_self" companion is the live mirror self-play
# slot -- a NAME in the plan, never a checkpoint, so it is excluded from
# OPP_CKPT/_OPP_SLUGS everywhere. v10.2 hardcoded the string SELF_SLUG in
# 13 places; it is a constant now so the learner can change without a sweep.
LEARNER_SLUG = os.environ.get("LEARNER_SLUG", "thwackey_dipplin_target_main")
SELF_SLUG    = LEARNER_SLUG + "_self"
assert SELF_SLUG in OPP_QUOTA, (
    f"{SELF_SLUG!r} missing from {_QUOTA_PATH} -- the quota's self slot must "
    f"match LEARNER_SLUG; found {[k for k in OPP_QUOTA if k.endswith('_self')]}")
assert LEARNER_SLUG in _DECK_TABLE, f"no deployment deck for learner {LEARNER_SLUG!r}"

# PILOT_DECK is the LEARNER'S cluster deck, resolved by name rather than copied.
# NOTE it is NOT the list v10.2 called "grimmsnarl_v1": that 60-card list is
# what the v75 clustering names grimmsnarl_v3 (verified identical). The v75
# learner cluster grimmsnarl_v1_grp is a DIFFERENT list -- 104/860/1122/1219 in
# place of 66/140/235/305/689/1159/1197/1260. Do not assume the old literal.
PILOT_DECK = list(_DECK_TABLE[LEARNER_SLUG])
assert len(PILOT_DECK) == 60
POOL_DECKS = [PILOT_DECK]

# Every opponent's own deployment deck. The self slot is excluded: it is the
# learner mirroring itself and pilots PILOT_DECK.
OPP_DECKS = {s: list(_DECK_TABLE[s]) for s in OPP_QUOTA if s != SELF_SLUG}
_missing_decks = [s for s in OPP_QUOTA if s != SELF_SLUG and s not in _DECK_TABLE]
assert not _missing_decks, (
    f"{len(_missing_decks)} quota slugs have no deployment deck: {_missing_decks[:8]} "
    f"-- a model paired with the wrong decklist loads WITHOUT error and simply "
    f"plays badly, so this is checked rather than tolerated")

if not _IS_WORKER_PROC:
    print(f"roster: {len(OPP_DECKS)} opponents + self ({SELF_SLUG}) | "
          f"learner={LEARNER_SLUG} | decks <- {os.path.basename(_DECKS_PATH)}", flush=True)

OPP_CKPT = {s: os.path.join(ASSET_DIR, "bc_models_v88_final", s + ".pth")
            for s in OPP_QUOTA if s != SELF_SLUG}
# overrides: two opponent slots use their STRONGER crossplay-trained checkpoints
# instead of their plain BC clones. The learner (shaymin_v1) still resumes from
# ITS OWN BC weights via RESUME_WEIGHTS, unaffected by these -- they only change
# what the OPPONENT side plays. Every other slot keeps its normal BC path.
# (crossplay-hardened overrides dropped -- they were old-decoder checkpoints,
# incompatible with the current decoder; every opponent slot now uses its
# fresh bc_models_v85_final/ BC checkpoint uniformly)
CROSSPLAY_GAMES = sum(OPP_QUOTA.values())

# ============================================================================
# v10.2: TRAINABLE OPPONENTS (synchronized schedule) -- sections 1-4
# ============================================================================
# Section 1: writable opponent copies. bc_models_v85_final/ is read-only source
# material and is NEVER modified -- the CKPT_EVAL_EVERY evaluation against
# _start_model and every external h2h script depend on it staying pristine.
# That frozen evaluation is the only remaining fixed yardstick once opponents
# drift (see the EVALUATION WARNING at the top of this file).
OPP_TRAIN_DIR = os.path.join(OUT_DIR, "opp_models")

TRAIN_OPPONENTS = bool(int(os.environ.get("TRAIN_OPPONENTS", "1")))
# TWO SEPARATE CADENCES (user request), not one:
#
#   OPP_TRAIN_UPDATE_EVERY (5): how often each opponent actually takes a PPO
#     step, chained onto its own previous weights via persisted optimizer
#     state -- same as any normal incremental training loop, just gated to a
#     multi-round buffer instead of every single round.
#   OPP_TRAIN_EVERY (25): how often the RESULT of that training becomes
#     visible to workers -- i.e. how often opp_versions (what get_opp actually
#     reads) advances. Between publishes the opponent's weights are quietly
#     evolving on disk, but the learner keeps facing whatever was LAST
#     published, unchanged, for the full window.
#
# OPP_TRAIN_EVERY must be a whole multiple of OPP_TRAIN_UPDATE_EVERY (25/5=5
# training steps per publish window) -- asserted at the call site.
#
# Why split them: dwell time (see file header, ALL 26 opponents synchronized)
# still requires the learner to face a FIXED opponent for a full window --
# that's what OPP_TRAIN_EVERY protects. But there is no reason the opponent's
# own weights have to sit idle for 25 rounds before taking a single giant
# step from a 25-round buffer. Training every 5 rounds instead (5 smaller,
# chained updates per window) is closer to how PPO normally trains, needs a
# much smaller buffer resident at once (see OPP_BUFFER_MAX), and spreads the
# opponent-training compute cost across 5 rounds instead of dumping all 26
# opponents' updates into one massive round.
OPP_TRAIN_UPDATE_EVERY = int(os.environ.get("OPP_TRAIN_UPDATE_EVERY", 5))
# Synchronized PUBLISH interval: ALL 26 opponents' latest trained weights
# become visible to workers together, then stay frozen for the rest of the
# window. See the file header for why this is synchronized rather than
# staggered.
OPP_TRAIN_EVERY = int(os.environ.get("OPP_TRAIN_EVERY", 25))
assert OPP_TRAIN_EVERY % OPP_TRAIN_UPDATE_EVERY == 0, \
    f"OPP_TRAIN_EVERY ({OPP_TRAIN_EVERY}) must be a whole multiple of OPP_TRAIN_UPDATE_EVERY ({OPP_TRAIN_UPDATE_EVERY})"
OPP_LR          = float(os.environ.get("OPP_LR", 5e-5))
# Per-slug hard cap (section 6). This is what bounds opponent-buffer memory,
# and it is the only thing bounding it -- the cap must hold regardless of
# OPP_TRAIN_EVERY, since memory safety comes from the cap, not from how often
# the buffer drains. Sizing: this run's heaviest slug (crustle_v1) averages
# ~13,400 opponent-side samples/round, so a 25-round window would accumulate
# ~335k samples unbounded -- at the ~2490 B/sample this file's own per-round
# memory line already measures, that is ~0.8 GB for ONE slug and ~8.4 GB for
# the whole pool. 40000 holds roughly 3 rounds of the heaviest slug and bounds
# the whole pool at ~2.6 GB worst case. See _check_worker_commit_budget (this
# constant feeds its projection directly) before raising this.
OPP_BUFFER_MAX  = int(os.environ.get("OPP_BUFFER_MAX", 40000))
# How many {slug}.v{N}.pth files survive per opponent (swept in _opp_train_all).
# Cost is linear and not small: 49 MB x 26 opponents = ~1.27 GB PER retained
# version, so 2 -> 2.5 GB, 3 -> 3.8 GB, 4 -> 5.1 GB, on top of the unversioned
# base copies (~1.27 GB) and optimizer state (~2.5 GB) that this does not touch.
#
# FUNCTIONAL REQUIREMENT IS 2, VERIFIED BY TRACING EVERY READER:
#   pub_ver[slug]   -- workers, via get_opp(slug, opp_versions[slug]); this is
#                      the ONLY version collection ever loads
#   train_ver[slug] -- _opp_train_all, resuming its own chain
#   (the end-of-run playoff calls get_opp(slug) with no version -> version 0
#   -> the BASE copy, and _scan_opp_versions on restart just re-finds the
#   chain head, so neither needs a third file)
# Nothing reads a third version. 2 is not a guess -- it is the proven floor.
#
# DEFAULT IS 3 ANYWAY, for ONE reason: on a PUBLISH round train_ver == pub_ver,
# so a cap of 2 collapses to a SINGLE retained file and leaves no rollback
# target at the exact moment the whole 26-opponent pool changes at once. If a
# published update degenerates (explained_var collapse, entropy collapse), the
# previously published weights would already be gone. The 3rd slot buys that
# one rollback point for ~1.27 GB. Set to 2 to reclaim it, or 4 for two
# rollback points; below 2 is REFUSED (asserted) because it would delete a
# file the run is actively reading.
OPP_KEEP_VERSIONS = int(os.environ.get("OPP_KEEP_VERSIONS", 3))
assert OPP_KEEP_VERSIONS >= 2, \
    (f"OPP_KEEP_VERSIONS must be >= 2, got {OPP_KEEP_VERSIONS} -- workers read "
     f"pub_ver and opponent training reads train_ver, and between publishes "
     f"those are DIFFERENT versions; retaining fewer would delete a live file "
     f"and silently revert opponents to their base BC weights")

# Section 10a: Elo ratings describe PRE-update opponents by the time a
# synchronized retrain finishes, so they are stale at exactly the moment
# _plan_excluding_self_play needs them most. A hard reset throws away real
# separation this file's own log shows takes a dozen-plus rounds to rebuild
# from flat 1500 (crustle_v1 didn't clearly distinguish itself for 12+
# rounds); leaving ratings untouched keeps stale numbers driving allocation
# indefinitely. DEFAULT is partial decay toward 1500, which keeps relative
# ordering (today's hardest opponent is probably still harder than today's
# easiest, post-update) while acknowledging the ratings are now approximate.
# This is an OPEN design question (see file header) -- 'none' and 'full' are
# both reachable via env var so the choice is explicit, not an accident.
# SET TO "full" (user request): on every publish boundary, all 26 opponents,
# every MA archive member, and the LEARNER snap back to exactly ELO_INITIAL
# (1500). The rationale above for preferring "decay" still stands on its own
# terms and is left intact deliberately -- this is an explicit choice to take
# the clean-slate behaviour instead, not an oversight. Expect the first ~12
# rounds of each 25-round window to run on near-flat ratings, i.e. allocation
# close to an even split until separation rebuilds; that is the known cost.
ELO_RESET_MODE = os.environ.get("ELO_RESET_MODE", "full")
assert ELO_RESET_MODE in ("none", "decay", "full"), \
    f"ELO_RESET_MODE must be none/decay/full, got {ELO_RESET_MODE!r}"
ELO_RESET_DECAY = float(os.environ.get("ELO_RESET_DECAY", 0.5))


def _atomic_save(obj, path):
    """torch.save to a temp file then rename. os.replace is atomic, so a reader
    sees either the whole old file or the whole new one -- never a partial.
    Also means a crash mid-save cannot leave a corrupt checkpoint behind."""
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def opp_ckpt_path(slug, version=0):
    """Resolution order for a worker reading opponent `slug` at `version`:
    the versioned file if version>0 and it exists -> the writable base copy
    -> the original BC checkpoint as last-resort fallback (covers the window
    before _init_opp_training has run, and TRAIN_OPPONENTS=0)."""
    if version > 0:
        p = os.path.join(OPP_TRAIN_DIR, f"{slug}.v{version}.pth")
        if os.path.exists(p):
            return p
    p0 = os.path.join(OPP_TRAIN_DIR, slug + ".pth")
    return p0 if os.path.exists(p0) else OPP_CKPT[slug]


_OPP_SLUGS = sorted(s for s in OPP_QUOTA if s != SELF_SLUG)

# ---- FROZEN OPPONENTS ------------------------------------------------------
# Slugs listed here are PLAYED but never TRAINED. They stay in OPP_QUOTA (so the
# roster and Elo allocation are unchanged), _init_opp_training still materialises
# their writable copies (so workers can load them), and OPP_CKPT still resolves
# -- the ONLY thing that changes is that no sample of theirs is ever collected.
#
# The mechanism is the one archived-self already uses: pass opp_sample_list=None
# and the opponent side records nothing, so its buffer is empty and _opp_train_all
# skips it via its existing `if not b: continue`. Nothing else needed, and no new
# code path can diverge from the frozen-by-construction one that already works.
#
# WHY THESE 41. Their BC finished with a NEGATIVE val explained-variance, i.e. a
# critic worse than predicting the mean. Opponent PPO computes its advantages
# from that critic, so training them makes them worse in a way the league cannot
# see. They were retrained with value_coef=0 (policy-only, dead value head) and
# are frozen here rather than left to update on garbage advantages.
#
# Empty file / missing file => nothing frozen, i.e. stock v85 behaviour.
_FROZEN_PATH = os.environ.get("FROZEN_OPPS_FILE") or os.path.join(
    ASSET_DIR, "frozen_opponents_v88.json")
FROZEN_OPPS = set()
if os.path.exists(_FROZEN_PATH):
    with open(_FROZEN_PATH, "r", encoding="utf-8") as _f:
        FROZEN_OPPS = {str(x) for x in json.load(_f)}
_unknown_frozen = sorted(FROZEN_OPPS - set(_OPP_SLUGS))
assert not _unknown_frozen, (
    f"frozen_opponents lists slugs that are not opponents: {_unknown_frozen[:5]}")
if FROZEN_OPPS:
    print(f"[frozen] {len(FROZEN_OPPS)} of {len(_OPP_SLUGS)} opponents are PLAYED "
          f"but never TRAINED (no samples collected) <- "
          f"{os.path.basename(_FROZEN_PATH)}", flush=True)


def _init_opp_training():
    """Materialise a WRITABLE copy of every opponent under OPP_TRAIN_DIR.

    Saved as a FULL state dict, not a file copy of the BC checkpoint. A BC
    checkpoint is missing value_token/value_head/self_attn, so _load_compatible
    fresh-inits those on every load -- with DIFFERENT random values each time.
    Harmless when opponents were frozen (their value head is never read,
    res_scale=0 makes self_attn a no-op), but an opponent that TRAINS must have
    one stable set of weights, not a fresh random draw per worker per round.
    Materialising once pins them.

    VALIDATES existing copies rather than trusting their presence: a crash
    mid-write can leave a truncated .pth behind, and silently trusting it would
    make every later round die on the same unreadable file."""
    os.makedirs(OPP_TRAIN_DIR, exist_ok=True)
    made = repaired = 0
    for slug in _OPP_SLUGS:
        dst = os.path.join(OPP_TRAIN_DIR, slug + ".pth")
        if os.path.exists(dst):
            try:
                _load_weights(dst, map_location="cpu")
                continue
            except Exception as e:
                print(f"  [opp {slug}] base copy unreadable ({e.__class__.__name__}); "
                      f"re-materialising from bc_models_v85_final/", flush=True)
                repaired += 1
        # BUG FIX (verified live -- crashed every round 3/3 before this): this
        # used to call MyModel(...) directly with a policy_logit_scale= kwarg
        # that MyModel.__init__ has never accepted (it takes dec_size
        # positionally, no policy_logit_scale param at all) -- a stale call
        # shape left over from an older MyModel API. new_model() is the actual
        # v85 CrossplayModel-with-sparse-bags constructor every other site in
        # this file uses (the learner included); this is the one place that
        # had drifted from it.
        om = new_model()
        _load_compatible(om, _load_weights(OPP_CKPT[slug], map_location="cpu"), quiet=True)
        # changes.md #7/#8/#9: opponents warm-start from the same BC checkpoints
        # and inherit the same untrained rows, so they face the same hazard --
        # a random vector in a row the tracker now indexes. Materialising them
        # zeroed means the whole league runs on one convention, and (unlike the
        # learner) it also pins the value that every worker will load, since
        # these copies are what opp_ckpt_path resolves to from here on.
        apply_untrained_zeroing(om)
        _atomic_save(om.state_dict(), dst)
        del om
        made += 1
    print(f"v10.2: opponent training {'ON' if TRAIN_OPPONENTS else 'OFF'} | "
          f"{len(_OPP_SLUGS)} writable copies ({made} new, {repaired} repaired) -> "
          f"{OPP_TRAIN_DIR} | train every {OPP_TRAIN_UPDATE_EVERY} rounds, "
          f"publish to pool every {OPP_TRAIN_EVERY} rounds, lr={OPP_LR:.1e}, "
          f"buffer cap {OPP_BUFFER_MAX}/slug | ELO_RESET_MODE={ELO_RESET_MODE}"
          + (f" (decay={ELO_RESET_DECAY})" if ELO_RESET_MODE == "decay" else ""), flush=True)
    print("v10.2 WARNING: once opponents train, the per-round 'WR x%' line is "
          "measured against a DRIFTING pool and is NOT a fixed progress curve -- "
          "it can fall while the bot genuinely improves. CKPT_EVAL_EVERY's eval "
          "vs _start_model is unaffected and is the real yardstick.", flush=True)


def _scan_opp_versions():
    """Rebuild the slug -> version TRAINING-CHAIN map from disk after a
    restart (section 4) -- the highest successfully-loadable v{N}.pth per
    slug, i.e. where each opponent's OWN training left off. This is NOT
    necessarily the published version workers should read (see
    _load_opp_pub_versions for that) -- the training chain can be several
    versions ahead of the last publish.

    Versions live only in memory during a run. Without this, a resumed
    session would start every opponent's training chain over from v0,
    silently discarding every 5-round update already done. A version file
    that fails to load is skipped, so a half-written file from a crash
    degrades to the previous good version rather than killing the run."""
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


OPP_PUB_VERSIONS_NAME = "shxp_opp_pub_versions.json"


def _load_opp_pub_versions():
    """Rebuild the slug -> PUBLISHED version map from disk after a restart.

    This is NOT recoverable by scanning .pth filenames the way
    _scan_opp_versions is -- a published version and an unpublished
    in-training-chain version look identical on disk (same v{N}.pth naming),
    so which one was actually handed to workers has to be persisted
    explicitly. Without this, a resumed session would fall back to treating
    the highest TRAINED version as published (see the caller), which is
    wrong whenever the training chain was mid-window (ahead of the last
    publish) at the moment the process stopped -- it would publish
    unvalidated, never-shipped weights a round early instead of resuming the
    window correctly."""
    p = os.path.join(OUT_DIR, OPP_PUB_VERSIONS_NAME)
    if not os.path.exists(p):
        return {}
    try:
        with open(p, "r", encoding="utf-8") as f:
            d = json.load(f)
        return {s: int(v) for s, v in d.items() if s in _OPP_SLUGS}
    except Exception as e:
        print(f"  opp pub-versions state unreadable ({e!r}); "
              f"falling back to 'nothing published yet'", flush=True)
        return {}


def _save_opp_pub_versions(pub_ver):
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, OPP_PUB_VERSIONS_NAME), "w", encoding="utf-8") as f:
        json.dump(pub_ver, f, indent=2)
# ============================================================================

# build_round_plan() removed -- dead code. It built a plan from OPP_QUOTA's
# static weights, but nothing calls it anymore: _plan_excluding_self_play (the
# real training-collection path) now derives its plan from live Elo instead
# (see ELO FIX below), and build_field_plan (the end-of-run playoff path,
# deliberately UNCHANGED -- see its docstring) builds its own plan directly.

# Per-worker opponent-model cache size. Sized for the ACTUAL operating config:
# GAMES_PER_ROUND=2000, N_WORKERS=4 (see N_WORKERS for the commit budget this
# feeds into -- the two MUST be changed together).
#
# PER-ROUND DISTINCT DECKS PER WORKER, at 2000 games/round:
#   2000 total - 300 live self-play = 1700 to the COMBINED pool. That pool is
#   26 meta decks + A archive members allocated by ONE Elo-weighted call (the
#   old separate "12% archived-self" carve-out no longer exists), so with
#   A ~= 2-3 by the end of a 10h run at the OPP_TRAIN_EVERY=25 snapshot
#   cadence, 1700 spreads over ~28-29 slugs ~= 60 games/slug.
#   _plan_excluding_self_play emits ONE CONTIGUOUS BLOCK PER OPPONENT, so a
#   worker's 1700/4 = 425-game slice spans ~425/60 ~= 7-8 distinct slugs.
#   Elo skew (ELO_MAX_SHARE_MULT=2.75) makes blocks uneven, so a slice landing
#   on several small blocks pushes this higher -- worst case ~9-10 distinct
#   decks per worker per round, unchanged from the earlier 1700-game sizing
#   (fewer, larger blocks per slug offsets the bigger slice).
#
# 12 is sized to COVER that worst case rather than sit just under it. Sitting
# under it looks cheap but is not: blocks are contiguous and the plan order is
# fixed, so a worker walks its decks in the same cyclic order every round --
# and a cyclic access pattern over N items through a FIFO of size < N is the
# textbook pathological case, where each entry is evicted exactly before its
# next use. MEASURED at N_WORKERS=4 with a 4-snapshot archive, per-worker
# distinct-checkpoint counts were [5, 10, 10, 8]: a cache of 8 would miss on
# essentially every block for the two 10-deck workers (~10 reloads/round at
# ~0.5-1.5s each, ~6% of a ~160s round), whereas 12 covers the observed peak
# with headroom and settles to zero reloads after round 0. The extra cost is
# only 4 x 4 x 80MB = ~1.3GB fleet-wide, which the commit budget has room for
# (see N_WORKERS). Eviction itself is SAFE -- the earlier "eviction leaks
# memory" hypothesis was tested directly (plan frozen so the per-worker deck
# set never changed) and DISPROVEN; growth was identical, and was actually a
# one-time main-process allocator ramp that plateaus. This is purely a
# throughput choice, not a safety one.
#
# MEASURED per-model cost -- an earlier comment claimed "~22MB", wrong by
# ~3.6x and a large part of why this was originally under-budgeted. Real
# figures: 12,712,962 params = 48.5MB raw fp32, and ~80MB of actual private
# commit once allocator overhead is counted (externally measured: a process
# holding 5 models sat 385-415MB above the same process holding none). Every
# worker PROCESS keeps its OWN cache (never shared), so the fleet-wide budget
# is XP_CACHE_MAX x N_WORKERS x ~80MB -- checked at startup by
# _check_worker_commit_budget().
XP_CACHE_MAX = int(os.environ.get("XP_CACHE_MAX", 12))
# Externally-measured constants that feed the startup budget check. Keep these
# in sync with reality if the model shape or worker baseline ever changes.
OPP_MODEL_COMMIT_MB   = float(os.environ.get("OPP_MODEL_COMMIT_MB", 80.0))
WORKER_BASE_COMMIT_MB = float(os.environ.get("WORKER_BASE_COMMIT_MB", 1500.0))
_XP_CACHE = {}
_XP_ORDER = []
def get_opp(slug, version=0):
    """Load one opponent clone, with a small FIFO cache so worker RAM stays
    bounded. FIX 19 (comment only): this was mislabeled LRU -- the cache never
    reorders _XP_ORDER on a hit, so eviction is strictly oldest-loaded-first,
    not least-recently-used.

    v10.2 VERSIONING: cache key is (slug, version), NOT slug alone. Opponents
    are TRAINED now (see section 3 in the constants block above), so keying on
    slug alone would keep serving a worker's FIRST-cached weights for that slug
    forever -- a silent correctness bug where opponent training would appear to
    do nothing, since every worker just keeps playing its stale in-cache copy.
    A version bump therefore naturally produces a cache MISS (new key), loads
    the new weights via opp_ckpt_path, and evicts old entries the normal FIFO
    way -- no separate invalidation path needed."""
    key = (slug, version)
    if key not in _XP_CACHE:
        while len(_XP_ORDER) >= XP_CACHE_MAX:
            _XP_CACHE.pop(_XP_ORDER.pop(0), None)
        _path = opp_ckpt_path(slug, version)
        sd = _load_weights(_path, map_location="cpu")
        # BUG FIX -- see the identical note in _init_opp_training. Was
        # MyModel(D_MODEL, ..., policy_logit_scale=POLICY_LOGIT_SCALE), which
        # raises TypeError: MyModel.__init__ has no policy_logit_scale param
        # and was missing the required dec_size arg. Confirmed live: every
        # collection round failed 3/3 and the run aborted before this fix.
        # POLICY_LOGIT_SCALE is read at call time inside CrossplayModel.forward
        # (module-level `s = POLICY_LOGIT_SCALE`), so every opponent already
        # runs at it without needing to pass it through the constructor.
        om = new_model()
        # tolerant: opponents act through the POLICY only, so their (fresh, unused)
        # value head being uninitialised is harmless -- but a strict load would
        # reject these BC checkpoints outright now that encoder_fc is gone.
        # Once _init_opp_training() has materialised the writable copies (or an
        # update has run), these are FULL state dicts and nothing is fresh-init'd
        # -- which is the point: an opponent that trains must have one STABLE
        # set of weights, not a new random value_head/self_attn draw every load.
        # quiet=True: this fires once per (worker process, opponent, version) --
        # and every single one reports the identical fresh/ignored pattern (or
        # none at all, post-materialisation), so it's pure log noise.
        _load_compatible(om, sd, quiet=True)
        # changes.md #7/#8/#9: opp_ckpt_path falls back to the PRISTINE BC
        # checkpoint whenever the writable copy does not exist -- TRAIN_OPPONENTS=0,
        # or the window before _init_opp_training has run. Those copies were not
        # zeroed by the materialisation pass, so zero them here too; otherwise
        # the same opponent is warm-started two different ways depending on a
        # config flag, which is exactly the kind of silent inconsistency that
        # makes an A/B unreadable. Materialised/versioned files are already
        # zeroed, and re-zeroing them is a no-op on rows that are already 0.
        if _path == OPP_CKPT.get(slug):
            apply_untrained_zeroing(om)
        om.eval()
        _XP_CACHE[key] = om; _XP_ORDER.append(key)
    return _XP_CACHE[key]


def get_opp_from_path(slug, path):
    """MA-ARCHIVE FIX: like get_opp, but loads from an EXPLICIT path instead of
    the module-level OPP_CKPT lookup. Archived-self snapshots (shxp_*.pth) are
    created DURING the run, so their paths cannot live in OPP_CKPT: with
    multiprocessing "spawn" each worker re-imports this file fresh at pool
    creation and never sees main-process mutations to module dicts made
    afterwards. The path is therefore threaded through the per-round worker
    args instead (see _build_collect_args' archive_info).

    Shares the SAME _XP_CACHE/_XP_ORDER as get_opp, deliberately: archive
    snapshots are opponent models of exactly the same shape and cost, so they
    must count against XP_CACHE_MAX rather than forming a second uncapped
    cache that silently doubles the per-worker budget. Archive slugs embed
    their round number and are never reused, so an evicted slug can never
    collide with a different later model.

    v10.2: keyed as (slug, 0) to match get_opp's (slug, version) scheme --
    archive snapshots are FROZEN by construction (never trained, see
    _play_games_worker), so they only ever have one "version"."""
    key = (slug, 0)
    if key not in _XP_CACHE:
        while len(_XP_ORDER) >= XP_CACHE_MAX:
            _XP_CACHE.pop(_XP_ORDER.pop(0), None)
        sd = _load_weights(path, map_location="cpu")
        # BUG FIX -- same as get_opp/_init_opp_training above.
        om = new_model()
        # Same architecture-mismatch refusal as the main loader: a snapshot
        # whose decoder_bag row count differs came from a different decoder
        # generation and must fail loudly rather than load scrambled weights.
        # Same append-only growth path as the main loader (see
        # _migrate_append_only). An archive snapshot written by an EARLIER
        # decoder generation still loads, with its appended rows at init; a
        # snapshot whose rows were removed or inserted is still refused loudly,
        # because after an insert no index means what it says.
        sd = _migrate_append_only(om, dict(sd), label=f"archive {os.path.basename(path)} ",
                                  quiet=True)
        _load_compatible(om, sd, quiet=True); om.eval()
        _XP_CACHE[key] = om; _XP_ORDER.append(key)
    return _XP_CACHE[key]


# ===========================================================================


# ============================================================================
# v85 ARCHITECTURE -- TRANSPLANTED VERBATIM FROM grimmsnarl_v85_crossplay.py.
#
# The v75 architecture this file used to carry is GONE: no `import bc_common_v75`,
# no `from history_tracker import HistoryTracker`, no wrapper-with-trailing-`sa`.
# Everything from the history tracker to CrossplayModel below is a byte-for-byte
# copy of v85's own definitions, spliced in by script rather than retyped --
# changes.md's method note is explicit that a transcription error in this region
# "would be catastrophic and invisible", and that is why v80 was built by
# copying v79 rather than by re-implementing it.
#
# WHAT ACTUALLY CHANGED, v75 -> v85 (all of it structural, none of it optional):
#   * num_words_encoder 26 -> 25. v85 removed the separate history word: history
#     is now PER-ENTITY (P_APPEARED..P_HEALED_THIS_TURN inside POKE_EXTRA_W).
#   * decoder_size 75599 -> 75631 (ATK_ENERGY 12 + NUMBER_EXT 20 appended).
#   * the live tracker is TurnMemory, NOT HistoryTracker. LogHistoryTracker is
#     copied because v85 carries it, but v85's own play path does not use it --
#     see the TurnMemory instances in every game loop below.
#   * DeckTracker feeds get_encoder_input's `deck_state` (v81 deck token).
#   * DecoderLayer is now cross-attn -> SELF-attn (ReZero, inside the layer) ->
#     FFN, with DROPOUT. v75 ran 2x cross then ONE trailing attention-only
#     block.
#   * the critic is a learned value_token + 2-layer value_head, NOT the
#     encoder_fc mean-pool. v85 measured the mean-pool critic stuck at ~0.5
#     explained variance.
#   * decoder_norm LayerNorm equalises candidate magnitude before the first
#     cross-attention query.
#   * POLICY_LOGIT_SCALE 1.0 -> 2.5 (v85 setdefault), MyModel VALUE_SCALE 6.0,
#     RL_VALUE_SCALE 3.0.
#
# !! THE TRAILING SelfAttnLayer IS DELIBERATELY NOT COPIED. v85 keeps the class
# but CrossplayModel does not use it, and its own comment says why: it wrapped
# its output in a FRESH LayerNorm, so at res_scale=0 it returned norm(x), not x
# -- measured max|sa(x)-x| = 3.70 on real activations. It was never the identity
# its docstring claimed. Copying a dead class that every reader assumes is live
# is exactly the #16/#22 hazard changes.md documents, so it is omitted and the
# self-attention lives inside DecoderLayer where v85 puts it.
#
# !! NO v75-LAYOUT CHECKPOINT CAN LOAD HERE. encoder word count and decoder row
# count both changed, so any *.pth or shxp_*.pth from a v75-layout league is
# architecturally dead for this file. It needs v85-layout weights -- what's
# in ASSET_DIR/bc_models_v85_final/ now (see the RESUME_WEIGHTS / OPP_CKPT
# note at the top of this file).
# ============================================================================
# v85 line 359: set BEFORE the inlined bc_common reads it (POLICY_LOGIT_SCALE is
# consumed at class-definition time down there, so a later assignment is a
# silent no-op -- the same import-time-capture trap as HIST_MASK just below).
os.environ.setdefault('POLICY_LOGIT_SCALE', '2.5')
import io, itertools
# ========================================================================
# BEGIN INLINED history_tracker_v78.py (LOG-BASED)
# ========================================================================
# -*- coding: utf-8 -*-
"""Cross-turn memory built from the engine's EVENT LOG, not from snapshot diffs.

WHY THIS REPLACES history_tracker.py
  The v74 tracker reconstructs what happened by comparing two board snapshots.
  Its own docstring lists the limits that approach cannot escape:

    * "damaged_by_attack OVER-fires on status damage -- distinguishing them
       would need the event log, which the observation does not carry."
    * "a Pokemon shuffled back into the deck also disappears" (looks like a KO)
    * "used_this_attack_last_turn ... for the opponent it cannot be observed"

  The observation DOES carry an event log: Observation.logs, "events that have
  occurred since the last selection". Measured: 569 events over 140 steps, with
  playerIndex on the events that need it. Everything above becomes a lookup.

  Measured cost of the old approach, over 1,820 real decisions:
    * 92 of 137 slots NEVER fired
    * H_DAMAGED / H_DMG_AMT / H_USEDATK are guarded by `if base_i == 0`, so 27
      slots describing the OPPONENT are unreachable by construction
    * H_POISONSEV never fired once

WHAT THE LOG GIVES THAT A DIFF CANNOT
  HP_CHANGE.putDamageCounter   damage counters vs attack damage, separated
  HP_CHANGE.value              the exact amount, signed (negative = damage)
  ATTACK.attackId              WHICH attack, for BOTH players
  MOVE_CARD.fromArea/toArea    KO (-> DISCARD) vs shuffled back (-> DECK)
  POISONED / BURNED / ...      status application as its own event
  events that happened AND WERE UNDONE inside a turn

LAYOUT
  Slots 0..136 keep the EXACT meanings of history_tracker.py, so a model trained
  on the old word reads the new one the same way -- they are just filled
  correctly now, and filled for BOTH players where the old code could not.
  New facts are APPENDED at 137+. Never insert.

WINDOWS
  observe() is called at every decision and obs.logs is the delta since the last
  one. The delta at the FIRST decision of a turn spans the opponent's entire
  turn; later deltas in the same turn are your own actions. Two buckets:

    _prev  "their turn"  <- the first delta of my turn
    _mine  "my turn"     <- every later delta

  Note the first window is slightly wider than "their turn": it starts at my
  last decision, so end-of-my-turn effects land in it. TURN_END / TURN_START
  markers are in the stream if that ever needs splitting further.
"""


SLOTS = 18                       # 9 mine (bench 0..7, active) + 9 theirs

# --- slots 0..136: identical meanings to history_tracker.py ---------------
H_DAMAGED   = 0                  # damaged during the window
H_DMG_AMT   = H_DAMAGED  + SLOTS # how much, / 300
H_MOVED     = H_DMG_AMT  + SLOTS # moved bench -> Active this turn
H_EVOLVED   = H_MOVED    + SLOTS # evolved this turn
H_HEALED    = H_EVOLVED  + SLOTS # healed this turn
H_POISONSEV = H_HEALED   + SLOTS # poison counters per Checkup, / 10
H_USEDATK   = H_POISONSEV + SLOTS# used its attack during the window
H_KO_MINE   = H_USEDATK  + SLOTS # any of MY Pokemon was KO'd
H_KO_THEIRS = H_KO_MINE  + 1
H_PRZ_OP    = H_KO_THEIRS + 1    # prizes THEY took, / 6
H_PRZ_ME    = H_PRZ_OP   + 1
H_PLAYED    = H_PRZ_ME   + 1     # cardType one-hot of what I played this turn

# --- v78 APPENDED, log-only facts ----------------------------------------
H_DMG_CTR   = H_PLAYED   + 7     # damage from COUNTERS (putDamageCounter)
H_STATUS    = H_DMG_CTR  + SLOTS # a status condition was applied to it
H_DMG_OTHER = H_STATUS   + SLOTS # damage that was neither attack nor counter
HISTORY_W   = H_DMG_OTHER + SLOTS        # = 191
# H_KO_POS (per-seat knockout) was REMOVED in v79. The bench is a list: when a
# benched Pokemon leaves, the ones after it slide down, so the seat a KO'd
# Pokemon occupied is immediately reoccupied by a LIVING one. Naming that seat
# told the model "this Pokemon was knocked out" about a Pokemon still on the
# board -- measured 343 false statements in 10 games. H_KO_MINE / H_KO_THEIRS
# carry the fact without needing a seat. If the identity is ever wanted, encode
# it by CARD ID, which is stable; never by position.

# cg.api LogType values, hard-coded so this module imports standalone.
L_TURN_START, L_TURN_END = 2, 3
L_MOVE_CARD, L_SWITCH, L_EVOLVE = 6, 8, 12
L_ATTACK, L_HP_CHANGE = 15, 16
L_POISONED, L_BURNED, L_ASLEEP, L_PARALYZED, L_CONFUSED = 17, 18, 19, 20, 21
A_DISCARD, A_ACTIVE, A_BENCH = 3, 4, 5


def _slots(ps):
    """bench 0..7 then active -- must match add_board_scalars exactly."""
    out = [ps.bench[j] if j < len(ps.bench) else None for j in range(8)]
    out.append(ps.active[0] if len(ps.active) > 0 else None)
    return out


def _bucket():
    return dict(dmg_atk=collections.Counter(), dmg_ctr=collections.Counter(),
                dmg_oth=collections.Counter(), healed=collections.Counter(),
                atk=set(), ko=set(), status=set(), moved=set(), evolved=set(),
                prize=collections.Counter(), played=set())


class LogHistoryTracker:
    def __init__(self):
        self.reset()

    def reset(self):
        self._turn = None
        self._owner = {}          # serial -> player index, accumulated all game
        self._prev = _bucket()    # the opponent's turn
        self._mine = _bucket()    # my turn so far
        self._poison_sev = {}
        # Last board index (0..17) each serial occupied. A knocked-out Pokemon is
        # OFF the board by the time features() runs, so a live lookup returns
        # None and the KO slot could never fire. This remembers where it was.
        self._last_pos = {}

    # -- one observation ---------------------------------------------------
    def observe(self, obs):
        st = obs.current
        yi = st.yourIndex
        # serial -> owner, kept for the whole game so a KO'd serial still resolves
        for base_i, pi in ((0, yi), (9, 1 - yi)):
            for j, pk in enumerate(_slots(st.players[pi])):
                if pk is not None:
                    self._owner[pk.serial] = pi
                    self._last_pos[pk.serial] = base_i + j

        new_turn = self._turn != st.turn
        if new_turn:
            # this delta spans the opponent's turn; my own buckets restart
            self._prev = _bucket()
            self._mine = _bucket()
            self._turn = st.turn
        tgt = self._prev if new_turn else self._mine
        self._fold(obs, tgt, yi)

    def _fold(self, obs, b, yi):
        """Classify each log event into the bucket. Order matters: an ATTACK
        marks the following HP_CHANGEs as attack damage until the next marker."""
        attacking = False
        for lg in (getattr(obs, 'logs', None) or []):
            t = lg.type
            s = getattr(lg, 'serial', None)
            if t == L_ATTACK:
                attacking = True
                if s is not None:
                    b['atk'].add(s)
                continue
            if t in (L_TURN_START, L_TURN_END):
                attacking = False
                continue
            if t == L_HP_CHANGE and s is not None:
                v = lg.value or 0
                if v > 0:
                    b['healed'][s] += v
                elif v < 0:
                    if getattr(lg, 'putDamageCounter', False):
                        b['dmg_ctr'][s] += -v      # counters, NOT attack damage
                    elif attacking:
                        b['dmg_atk'][s] += -v
                    else:
                        b['dmg_oth'][s] += -v      # ability / status / effect
            elif t == L_MOVE_CARD and s is not None:
                fa, ta = getattr(lg, 'fromArea', None), getattr(lg, 'toArea', None)
                if ta is not None and int(ta) == A_DISCARD and fa is not None \
                        and int(fa) in (A_ACTIVE, A_BENCH):
                    b['ko'].add(s)                 # to DISCARD from play = KO
                if ta is not None and int(ta) == A_ACTIVE and fa is not None \
                        and int(fa) == A_BENCH:
                    b['moved'].add(s)
                if fa is not None and int(fa) == 6:            # PRIZE
                    pi = self._owner.get(s, lg.playerIndex)
                    if pi is not None:
                        b['prize'][pi] += 1
            elif t == L_SWITCH and s is not None:
                b['moved'].add(s)
            elif t == L_EVOLVE and s is not None:
                b['evolved'].add(s)
            elif t in (L_POISONED, L_BURNED, L_ASLEEP, L_PARALYZED, L_CONFUSED) \
                    and s is not None:
                b['status'].add(s)

    # -- called when an action is committed --------------------------------
    def record_action(self, obs, action, attack_semantics=None):
        """Only for facts the log cannot express: which cardTypes I played, and
        poison severity carried by an attack's semantics."""
        try:
            from cg.api import OptionType
        except Exception:
            return
        st = obs.current
        me = st.players[st.yourIndex]
        for i in action:
            o = obs.select.option[i]
            if o.type == OptionType.PLAY:
                c = me.hand[o.index] if me.hand and o.index < len(me.hand) else None
                if c is not None:
                    self._mine['played'].add(c.id)
            elif o.type == OptionType.ATTACK and attack_semantics:
                for off, val in attack_semantics.get(o.attackId, ()):
                    if off == 111:                  # status_damage_modifier
                        op = st.players[1 - st.yourIndex]
                        if op.active:
                            self._poison_sev[op.active[0].serial] = val * 10.0

    # -- the history word --------------------------------------------------
    def features(self, obs, card_table=None):
        st = obs.current
        yi = st.yourIndex
        f = {}
        pos = {}                       # serial -> index 0..17
        for base_i, pi in ((0, yi), (9, 1 - yi)):
            for j, pk in enumerate(_slots(st.players[pi])):
                if pk is not None:
                    pos[pk.serial] = base_i + j

        P, M = self._prev, self._mine

        def put(block, serial, val=1.0):
            # live position first, last-known second: a KO'd Pokemon has left
            # the board but its slot still has to be addressable.
            i = pos.get(serial, self._last_pos.get(serial))
            if i is not None:
                f[block + i] = val

        # Per-position facts are read from BOTH windows. Damage you DEAL lands in
        # your own turn; damage you TAKE lands in theirs, and a card asking "was
        # this damaged" wants either. Reading only _prev is why every
        # opponent-side slot measured zero.
        for b in (P, M):
            for s_, d in b['dmg_atk'].items():
                put(H_DAMAGED, s_, 1.0); put(H_DMG_AMT, s_, min(d, 300) / 300.0)
            for s_, d in b['dmg_ctr'].items():
                put(H_DMG_CTR, s_, min(d, 300) / 300.0)
            for s_, d in b['dmg_oth'].items():
                put(H_DMG_OTHER, s_, min(d, 300) / 300.0)
            for s_ in b['atk']:
                put(H_USEDATK, s_)
            for s_ in b['status']:
                put(H_STATUS, s_)
            for s_ in b['moved']:
                put(H_MOVED, s_)
            for s_ in b['evolved']:
                put(H_EVOLVED, s_)
            for s_ in b['healed']:
                put(H_HEALED, s_)
            for s_ in b['ko']:
                owner = self._owner.get(s_)
                if owner == yi:
                    f[H_KO_MINE] = 1.0
                elif owner is not None:
                    f[H_KO_THEIRS] = 1.0
            if b['prize'].get(yi):
                f[H_PRZ_ME] = min(b['prize'][yi], 6) / 6.0
            if b['prize'].get(1 - yi):
                f[H_PRZ_OP] = min(b['prize'][1 - yi], 6) / 6.0

        for s_, sev in self._poison_sev.items():
            put(H_POISONSEV, s_, min(sev, 10.0) / 10.0)

        if card_table:
            for cid in M['played']:
                cd = card_table.get(cid)
                if cd is not None and cd.cardType is not None and 0 <= cd.cardType <= 6:
                    f[H_PLAYED + cd.cardType] = 1.0
        return f


HistoryTracker = LogHistoryTracker      # drop-in name



# ========================================================================
# END INLINED history_tracker_v78.py
# ========================================================================

HIST_EXTRA = bool(int(os.environ.get('HIST_EXTRA', 1)))
if HIST_EXTRA:
    os.environ['HIST_MASK'] = '0'

# ========================================================================
# BEGIN INLINED bc_common_v75.py
# ========================================================================
# -*- coding: utf-8 -*-
# ==========================================================================
# bc_common_v75 -- GENERATED by make_v75.py from bc_common_v74.py.
# Do not hand-edit; change the generator.
#
# v75 = v74 + semantics for ATTACHED cards:
#   * add_pokemon gains a 118-wide attached-semantics block (tools+energy)
#   * decoder ENERGY_CARD emits the attached card static block (v73 did
#     TOOL_CARD only)
#
# The encoder change is MID-LAYOUT, so v74 datasets are NOT readable here.
# Re-extract with bc_reextract_v75.py.
# ==========================================================================
# -*- coding: utf-8 -*-
# ===========================================================================
# bc_common_v74 -- GENERATED by make_v74.py from bc_common_v73.py.
# Do not hand-edit; change make_v74.py and regenerate.
#
# v74 = v73 + the history word (137 slots, appended last in get_encoder_input).
# Fill it with history_tracker.HistoryTracker:
#
#     tr = HistoryTracker()
#     ...per decision point:
#     tr.observe(obs)
#     sv = get_encoder_input(obs, deck, hist=tr.features(obs, card_table))
#     ...when an action is committed:
#     tr.record_action(obs, action, _ATTACK_FEATS)
#     ...at game end:
#     tr.reset()
#
# Forgetting to pass `hist` yields an all-zero history word, NOT an error.
# ===========================================================================
# -*- coding: utf-8 -*-
# ===========================================================================
# bc_common_v73 -- GENERATED by make_v73.py from bc_common_v72.py.
# Do not hand-edit; change make_v73.py and regenerate.
#
# v73 = v72 + the decoder-side fill:
#   * ATTACK options emit attack_semantics_v3.json (slots 0..133)
#   * ATTACH / TOOL_CARD emit the attached card's static block, own offset
#   * Pokemon in hand get a stage/ex/damage aggregate in the encoder
#
# Decoder blocks are APPENDED, so no existing decoder index moves. The encoder
# hand block does shift later indices -- but v72 already requires a full BC
# re-extraction, so this rides along for free.
# ===========================================================================
# -*- coding: utf-8 -*-
# ===========================================================================
# bc_common_v72 -- GENERATED by make_v72.py from bc_common_v70.py.
# Do not hand-edit; change make_v72.py and regenerate.
#
# v72 = v70 + the Item/Supporter/Stadium semantic fill:
#   * _load_semantics reads card_semantics_v3.json, range 55..172 (was 55..65)
#   * STATIC_W 66 -> 173
#   * the Stadium column gets the full static block (was card id only)
#   * the hand column gains an aggregate semantics block
#
# REQUIRES A FULL BC RE-EXTRACTION. STATIC_W sits mid-layout in the encoder, so
# every index after the first Pokemon word moves. Datasets extracted under
# v70/v71 are NOT readable by this file and would silently mean the wrong thing.
# ===========================================================================

# --- v85 line 433-455 excised on purpose -------------------------------------
# That span is a stray head-to-head docstring plus environment cruft:
#   SUB_DIR = r'C:\Users\Riyan\Downloads\_sub32'  + sys.path.insert
#   a sys.stdout TextIOWrapper rebind
#   re-imports of torch / cg.api / cg.game
# All of it is either already done correctly at the top of THIS file (which
# resolves cg relative to ASSET_DIR instead of a hardcoded profile path -- see
# _has_usable_cg) or is a hardcoded path on a machine that is not this one.
# changes.md #20 is precisely this finding. Only `io`/`itertools` were actually
# needed from it, and they are imported above.

CT = {c.cardId: c.name for c in all_card_data()}
AT = {a.attackId: a.name for a in all_attack()}
card_table = {c.cardId: c for c in all_card_data()}
attack_table = {a.attackId: a for a in all_attack()}
card_count = max(all_card_data(), key=lambda c: c.cardId).cardId + 1
attack_count = max(all_attack(), key=lambda a: a.attackId).attackId + 1
num_words_encoder = 25   # v80: 27 - board word - history word. The BC datasets
# have only 24, so bc_train_deck_v69 appends an EMPTY 25th bag per example.
encoder_size = 27000   # v70
decoder_main_feature = 8
N_ENERGY_TYPES = 12                    # EnergyType 0..11

decoder_attack_offset = 14
decoder_card_offset = decoder_attack_offset + attack_count
from cg.api import SelectContext
OLD_DECODER_SIZE = decoder_card_offset + (1 + decoder_main_feature + SelectContext.RECOVER_SPECIAL_CONDITION) * card_count
# --- target-STATE region (replaces the old 6-slot raw-bench-slot location tag) ---
# For ATTACH/EVOLVE/ABILITY board targets we now emit a signature of the target
# Pokemon's FUNCTIONAL STATE, not its arbitrary bench slot. Two targets merge
# into one decoder word iff they are genuinely interchangeable: same card id
# (already emitted via decoder_main), same active/bench role, same remaining HP,
# same damage, same attached-energy multiset, and same attached-tool multiset.
# A damaged / energized / tooled copy stays distinct; two pristine identical
# copies on different slots merge. Layout, relative to STATE_OFFSET:
#   +0 active flag | +1 bench flag | +2 hp/400 (scalar) | +3 damage/400 (scalar)
#   +4 .. +4+card_count-1 : attachment fingerprint -- for each attached energy
#        card id AND each attached tool card id, add 1 at (+4 + card_id) (summed
#        => exact multiset). Energies and tools share the block; card ids are
#        globally unique so they never collide.
STATE_OFFSET   = OLD_DECODER_SIZE
STATE_ACTIVE   = 0
STATE_BENCH    = 1
STATE_HP       = 2
STATE_DMG      = 3
STATE_ATTACH   = 4                      # start of the card_count-sized fingerprint block
NEW_LOC_OFFSET = STATE_OFFSET           # kept for back-compat references
NEW_DECODER_SIZE = STATE_OFFSET + STATE_ATTACH + card_count

# v72: the semantic table now runs 55..172 (make_semantics_v3.py, converged at
# 100% clause coverage over all 1,267 cards with 0 conflicts). Slots 0..54 are the
# card-level static block, so one contiguous 0..172 window covers both.
SEM_LO, SEM_HI = 55, 172
STATIC_W = SEM_HI + 1                          # 173

# --- v86eff: EFFECTIVE DAMAGE, on every Pokemon token ------------------------
# The join no depth can recover: my attacker is ex x their Active prevents
# damage x that prevention is gated on ex. Measured, base damage + weakness/
# resistance says "lethal" on 67 of 227 attack decisions vs crustle_v1 (29.5%)
# where the true damage is 0 -- and 0 misses in the other direction, so every
# error points at swinging into the wall.
#
# WHY THESE FOUR ROW NUMBERS. They cost NO layout change: every one is already
# inside STATIC_W and is written by nothing today.
#   50            -- dead BY DESIGN. v80 removed n_skills/2 and left the row
#                    "permanently unfired ... rather than repacked so slots
#                    51..54 and the 55..172 semantic window keep their meaning."
#   130,133,134   -- inside the semantic window but claimed by ZERO of the 421
#                    tagged cards (measured; 114 of the 118 slots are in use).
#                    That is a coincidence, not a guarantee, so the assert below
#                    turns a future make_semantics_v4 collision into a hard stop
#                    instead of silently summing a card's value into a feature.
#
# WHY BASE DAMAGE IS NOT ENOUGH, given slots 51/53 already carry it: those are a
# property of the CARD (Shadow Bullet = 0.600 on every Grimmsnarl ex, always).
# These four are a property of the PAIRING, and the gap between them is the
# entire content -- against Crustle slot 51 still reads 0.600 and the truth is 0.
#
# DEFINED SYMMETRICALLY: for any Pokemon, the target is the Active of the player
# it is opposing. On my tokens that reads "what I would do to them"; on theirs it
# reads "what they would do to me", i.e. the threat side, for free.
# v86x: the P_EFF_* block MOVED out of the semantic window and into POKE_EXTRA
# (see the block at P_EFF_KNOWN there). Slots 50/130/133/134/136 were free only
# because no card happened to claim them -- acceptable while the constraint was
# "move no row", wrong once a layout change is being paid for anyway. Facts about
# a Pokemon belong on that Pokemon's own sub-block, which is what v80/v85
# concluded. Slot 50 returns to dead-by-design; the stadium word keeps ITS OWN
# slots 50/130, which are a different row block entirely.
# --- stadium word: who owns it -----------------------------------------------
# SAME slot numbers, DIFFERENT rows: every word owns its own row block, so
# stadium slot 50 and a Pokemon's slot 50 are different absolute indices. The
# stadium calls _add_static with eff=None, so these never collide with P_EFF_*.
# Fixes a gap this file documents at the v72 STADIUM FILL note: "a Stadium is
# GLOBAL, so the same card helps or hurts depending on the board ... cannot be a
# static feature." Card.playerIndex exists and reaches nothing today.
ST_IS_MINE   = 50
ST_IS_THEIRS = 130
# P_EFF_KNOWN is not padding. SparseVector.add skips exactly 0.0, so without it
# "measured, deals nothing" and "never measured" write the identical all-zero
# vector -- the trap D_PRIZED refuses by staying silent rather than guessing.
# LETHAL is likewise its own row rather than an implied DMG>=hp: that compares
# two quantities living on two different tokens, which is exactly the argument
# that gave B_KO and P_CAN_ATK theirs.

# Effective-damage table. A MISSING file is legal and yields known=False
# everywhere, i.e. the block goes silent rather than emitting wrong claims.
try:
    import eff_damage as _EFF
except Exception:
    _EFF = None
V86_EFF = os.environ.get('V86_EFF', '1') == '1' and _EFF is not None
PLAY_STATIC_OFFSET = NEW_DECODER_SIZE          # v69 F1
NEW_DECODER_SIZE = PLAY_STATIC_OFFSET + STATIC_W

# --- v73: two new decoder blocks, both APPENDED so nothing above moves ---
# ATK_SEM: what the attack being considered actually DOES (slots 0..133).
# ATTACH_STATIC: what the card being attached does. Deliberately NOT sharing
# PLAY_STATIC_OFFSET -- one action can contain several options, and summing a
# played card's features with an attached card's features would produce a vector
# that means neither.
ATK_SEM_HI = 133
ATK_SEM_W = ATK_SEM_HI + 1                     # 134
ATK_SEM_OFFSET = NEW_DECODER_SIZE
NEW_DECODER_SIZE = ATK_SEM_OFFSET + ATK_SEM_W
ATTACH_STATIC_OFFSET = NEW_DECODER_SIZE
NEW_DECODER_SIZE = ATTACH_STATIC_OFFSET + STATIC_W
# v79: WHICH energy types an attack costs. The Attack object carries .energies
# (the type list) but only len() ever reached the encoder, so the model knew an
# attack needed "3 energy" and never "3 DARK". The v77 energy word says what is
# ATTACHED by type; this is the other half of the pair -- what is REQUIRED by
# type -- so the two can be matched directly instead of memorised per attack id.
# Appended at the end of the decoder layout, so every existing offset is intact.
# v80: ATK_ENERGY block REMOVED. What an attack costs by type is now implied on
# the encoder side by P_CAN_ATK / P_CAN_ATK_N1, which answer the question the
# policy was using this block to answer. NOTE the information is not identical:
# this told the policy the cost of EACH candidate attack, the flags only say
# whether SOME attack is affordable.
#
# v84: ATK_ENERGY restored. Measured first (not assumed) whether P_CAN_ATK
# actually subsumed this: probed 3,050 real self-play ATTACK options and
# found the engine NEVER offers an attack the active Pokemon can't afford
# (0/3050 with any energy shortfall) -- so a "still needed" shortfall block
# would be permanently zero, dead weight. This restores the RAW per-type
# REQUIREMENT instead (same content v79 had), which P_CAN_ATK genuinely
# cannot express -- it is a coarse per-Pokemon boolean lumped across both
# attack slots, never the type composition of one specific candidate. One-hot
# count per EnergyType (COLOURLESS=0 counted like any other type here; the
# encoder-side energy word and _can_attack already handle colourless being
# payable by anything -- this block just states the raw cost, unweighted).
ATK_ENERGY_W = N_ENERGY_TYPES
ATK_ENERGY_OFFSET = NEW_DECODER_SIZE
NEW_DECODER_SIZE = ATK_ENERGY_OFFSET + ATK_ENERGY_W

# fix1: NUMBER used to write `9 + min(o.number, 4)` -- so 4, 5, 6, 7... all hit
# the SAME row (13), get an IDENTICAL signature, and get_decoder_input_new
# MERGES them into one group. That is not "blurry", it makes every number
# above 4 literally unreachable. Fix: 0-4 keep their exact old rows; 5+ get
# NEW rows APPENDED at the end of the decoder table (same pattern as
# ATK_SEM_OFFSET/ATTACH_STATIC_OFFSET above). Width: measured max o.number
# across 12 real decklists (self-play, naive move selection -- a LOWER bound)
# was 9; reserving 5..24 for margin. Numbers beyond 24 clip into the last row,
# same fail-safe shape as the old min() had, just at a much higher ceiling.
NUMBER_EXT_LO = 5
NUMBER_EXT_HI = 24
NUMBER_EXT_W = NUMBER_EXT_HI - NUMBER_EXT_LO + 1
NUMBER_EXT_OFFSET = NEW_DECODER_SIZE
NEW_DECODER_SIZE = NUMBER_EXT_OFFSET + NUMBER_EXT_W

# --- v86la: ATTACK LOOKAHEAD --------------------------------------------------
# What this attack ACTUALLY does, resolved by the engine's own search API
# (search_begin/search_step -- imported since v85 and never called until now)
# instead of derived from base damage.
#
# WHY. Base damage + weakness/resistance produces a FALSE LETHAL on 67 of 227
# attack decisions vs crustle_v1 (29.5%), with 0 misses in the other direction --
# every error says "this kills" when the true damage is 0. Marnie's Grimmsnarl ex
# / Shadow Bullet reads base 180 into Crustle and deals ZERO, because Crustle
# prevents damage from ex attackers; the same board lets Marnie's Morgrem through
# for 60. That three-way join (my attacker is ex x their active prevents x the
# prevention is gated on ex) exists nowhere in the encoder input, so no amount of
# depth can recover it -- but the engine computes it for free.
#
# WHAT THE DECODER HAS TODAY, measured by reading the ATTACK branch of
# _emit_action_new: the attack id, its semantics, and its energy cost by type.
# It carries NO damage figure at all (Shadow Bullet's whole semantic entry is
# {bench_damage, bench_damage_amount, target_count} -- the 180 is nowhere) and
# NOTHING about the defender, so "my attack vs their Active" is a decoder x
# encoder join left entirely to cross-attention.
#
# APPENDED, so every existing decoder index keeps its meaning:
# _migrate_append_only grows decoder_bag and zero_untrained_rows zeroes the new
# rows, which is what makes step 0 byte-identical to the current policy.
#
# NO ANCHOR SLOT. decoder_norm (v81layernormfix) already LayerNorms every
# candidate to the same scale before the first cross-attention, so a magnitude
# floor here would be a no-op -- unlike D_ANCHOR on the encoder side, which has
# no such normalisation in front of it.
LA_OK        = 0   # the lookahead resolved AT ALL. Load-bearing: SparseVector.add
                   # skips exactly 0.0, so without this "resolved, deals nothing"
                   # and "probe failed" write identical all-zero vectors.
LA_BASE_DMG  = 1   # printed damage /300 -- the scalar the decoder never had
LA_RAW_DMG   = 2   # resolved HP loss on their Active /300 (includes end-of-turn)
LA_BG_DMG    = 3   # same root, END instead of attacking -> the end-of-turn
                   # background (Froslass's Checkup counters and friends)
LA_BLANKED   = 4   # (raw - bg) == 0 while base > 0  -- the wall, measured
LA_KO        = 5   # their Active left the board
LA_MARGIN    = 6   # (raw - bg - their_hp)/300, SIGNED
LA_BENCH_DMG = 7   # damage this attack lands on their BENCH /300, background
                   # subtracted. Measured before shipping: Shadow Bullet
                   # resolves to exactly 30 on the bench, and the engine applies
                   # it under its own DAMAGE sub-prompt.
LA_W         = 10  # 8..9 spare -- prizes / self-damage are NOT emitted: no
                   # probe has measured their fire rate. No slot ships here
                   # until it has a number.
LOOKAHEAD_OFFSET = NEW_DECODER_SIZE
NEW_DECODER_SIZE = LOOKAHEAD_OFFSET + LA_W

# --- v86la: ABILITY / SUB-PROMPT LOOKAHEAD ------------------------------------
# A SEPARATE block from the attack one, deliberately. Sharing rows would make
# LA_RAW_DMG mean "attack damage" under one option type and "counters moved"
# under another -- the same collision _load_attack_semantics exists to prevent
# ("ability slot 79 is removes_tools, attack slot 79 is reveals_hand ... they
# must never be merged").
#
# WHY. Munkidori's Adrena-Brain resolves through three sub-prompts
# (REMOVE_DAMAGE_COUNTER -> _COUNT -> DAMAGE_COUNTER) and _emit_target_state
# already gives each candidate its identity, bench/active role, HP, damage and
# attachments. What no feature carries is the CONSEQUENCE: nothing says that
# shifting 3 counters brings their Active into range. Measured: the count prompt
# writes a bare number one-hot and nothing else.
#
# No background subtraction here, unlike the attack block: using an ability does
# NOT pass the turn, so Pokemon Checkup never runs inside the chain and there is
# no Froslass ping to strip.
AB_OK        = 0   # resolved (0 => the rest is "not computed", not "zero")
AB_NOOP      = 1   # resolved and NOTHING moved -- the general dead-ability
                   # detector, and the one slot that generalises across all 421
                   # ability cards without a hand-authored condition table
AB_DMG_THEIR = 2   # damage ADDED to their board /300
AB_HEAL_MINE = 3   # damage REMOVED from my board /300
AB_DRAW      = 4   # cards added to my hand /5
AB_BENCH     = 5   # Pokemon added to my bench /5
AB_DECK      = 6   # cards taken out of my deck /10
AB_KO_THEIRS = 7   # one of theirs left the board
# v86p: the two spare slots, claimed for what PLAY needs and ABILITY did not.
# Boss's Orders' whole function is gating their Active out, and Unfair Stamp's is
# their hand -- neither shows up in any of slots 0..7, so without these two a
# gust would resolve as a NOOP.
AB_SWITCH_THEIRS = 8   # their Active is a different Pokemon afterwards
AB_OPP_HAND      = 9   # cards removed from their hand /5
# v86x: energy attached to MY board. Punk Up's whole function is "search for up
# to 5 Basic {D} and attach them", and none of slots 0..9 could see it -- the
# only trace was AB_DECK going down, which reads the same as any deck search.
AB_MY_ENERGY = 10      # energy cards added to my board /5
AB_W         = 12      # 11 spare
ABILITY_LA_OFFSET = NEW_DECODER_SIZE
NEW_DECODER_SIZE = ABILITY_LA_OFFSET + AB_W

# --- v86x: TARGET block -- what picking THIS Pokemon as the target achieves ---
# Punk Up fetches 5 energy; the decision that matters is WHICH Pokemon receives
# them, and that happens at its own ATTACH_FROM prompt. Measured over 75 such
# candidates: 31 would come online with one more attachment, 23 still could not
# attack, 21 already could. So there is a right answer most of the time.
#
# The candidates are already distinguishable -- identity plus _emit_target_state's
# hp/damage/attachment fingerprint -- but nothing says "this one can attack after
# you attach here". That is a join between the attachment fingerprint and the
# card's attack COST, i.e. exactly what a summed bag cannot compute. Same
# argument that gave P_CAN_ATK and B_KO their own slots on the encoder.
#
# NOT a lookahead: this is a direct check against the attack-cost table, so it is
# free and cannot inherit the engine's nondeterminism. It therefore sits OUTSIDE
# V86_LOOKAHEAD and has its own flag.
TGT_CAN_ATK  = 0   # this candidate can attack RIGHT NOW
TGT_ONLINE   = 1   # cannot now, but CAN with one more attachment  <- the signal
TGT_EFF_DMG  = 2   # its measured effective damage vs the opposing Active /300
# v86y: the INCOMING direction. TGT_EFF_DMG says what this candidate would deal;
# nothing said whether promoting it walks into a KO. P_EFF_KOABLE carries exactly
# this on the encoder side, but the decoder is where "which Pokemon do I promote"
# is actually chosen -- and SWITCH is the TARGET block's biggest consumer (241 of
# 349 fires). Claims the spare slot, so TGT_W does NOT change.
TGT_KOABLE   = 3   # the OPPOSING Active could KO this candidate if promoted
# v88: promoting into ABILITY range. TGT_KOABLE only asks whether their ACTIVE
# would KO this candidate -- but Munkidori kills from the BENCH (Adrena-Brain,
# measured 1,311 KOs over 16,382 uses), so "this promotion is safe from their
# Active" was a true statement that still walked into a kill. Same encoder-side
# fact as P_IN_ABL_KO, but the decoder is where the promotion is CHOSEN, and
# SWITCH is this block's biggest consumer (241 of 349 fires).
TGT_IN_ABL_KO = 4  # an enemy ABILITY on their board could KO this candidate
TGT_W        = 6   # v88: 4 -> 6, slot 5 spare
TARGET_OFFSET = NEW_DECODER_SIZE
NEW_DECODER_SIZE = TARGET_OFFSET + TGT_W
V86_TARGET = os.environ.get('V86_TARGET', '1') == '1' 

# Sub-prompt contexts the ability lookahead fires on. Deliberately NARROW:
# OptionType.CARD appears under ~30 contexts and TO_HAND alone is 710 of 4,945
# decisions with many candidates each, so an unscoped trigger would fire
# thousands of searches per game. These are the damage-counter family, where the
# choice genuinely changes the board and the consequence is invisible today.
# Contexts where taking MORE is the sensible follow-up while probing. Listed
# explicitly: a wrong entry should be a line you can argue with, not inferred.
_LA_GAIN_CTX = frozenset(int(c) for c in (
    SelectContext.ATTACH_TO, SelectContext.TO_HAND, SelectContext.TO_BENCH,
    SelectContext.TO_FIELD, SelectContext.REMOVE_DAMAGE_COUNTER,
    SelectContext.DAMAGE_COUNTER, SelectContext.DAMAGE_COUNTER_ANY,
    SelectContext.DAMAGE_COUNTER_COUNT, SelectContext.REMOVE_DAMAGE_COUNTER_COUNT,
    SelectContext.DRAW_COUNT))

# v87: WIDENED FROM 5 CONTEXTS TO 14. MEASURED WHY.
#
# The old set was the five DAMAGE_COUNTER* contexts -- correct for Munkidori's
# Adrena-Brain, which is the only ability that mattered when grimmsnarl was the
# only deck. Measured over the 87-deck pool (v87_pool/reports/subprompt_by_deck.csv,
# 87 decks x 3 mirror games, counting contexts that are REAL CHOICES inside an
# ability chain):
#
#     TO_HAND               507  64.0%      TO_BENCH               25   3.2%
#     ATTACH_TO             100  12.6%      REMOVE_DAMAGE_COUNTER  16   2.0%
#     TO_ACTIVE              41   5.2%      SWITCH                 12   1.5%
#     TO_DECK                38   4.8%      DAMAGE_COUNTER          7   0.9%
#     DISCARD                33   4.2%      DISCARD_ENERGY_CARD     7   0.9%
#
#     old scope covered 23/792 = 2.9% of them.
#
# And the need is DECK-SPECIFIC, not one missing context: slowking_main is 100%
# TO_DECK, ns_zoroark_ex_main is 100% DISCARD, ethans_typhlosion is TO_BENCH +
# TO_HAND, ionos_bellibolt is ATTACH_TO + TO_HAND + DISCARD_ENERGY_CARD. Wherever
# the context was out of scope, _emit_ability_lookahead was never CALLED, so the
# ability's whole effect went unrecorded -- the decoder saw "an ability exists"
# and nothing about what it does. Absent data, not wrong data, but the same class
# as the mid-resolution under-report the TARGET/sub-prompt work exists to kill.
#
# COST, measured before committing (v87_pool/scripts/bench_subctx.py, 720 real
# decisions across the six decks whose chains actually use the new contexts):
# decoder build 8.08 -> 11.73 ms median, +3.65 ms (+45%). Benchmarking on
# grimmsnarl alone would have shown +2.69 and understated it by half. That is
# ~+2.3 h of single-core work per deck's 2.29M-example extraction; a one-time
# cost per layout, against data that is otherwise permanently half-resolved in
# every checkpoint trained on it.
#
# NOT ADDED: TO_FIELD/DRAW_COUNT (never observed as a real choice in an ability
# chain here). Add on evidence, not on symmetry.
#
# EVOLVES_TO was initially excluded on the same rule (1 of 792 pooled) -- and
# then the deep per-deck pass (verify_all_87.py, NG=8) showed gardevoir_main
# chains through it EXCLUSIVELY: 6/6 of its ability-chain decisions, in-scope
# 0.0% without it. One deck at 100% dependence beats a pooled 0.1%. Added.
#
# LAYOUT-BREAKING: this changes what the ability rows MEAN, so it may not ship
# without the matching re-extraction -- hence it lands with LAYOUT_ID v87.
_AB_SUB_CTX = frozenset(int(c) for c in (
    SelectContext.DAMAGE_COUNTER, SelectContext.DAMAGE_COUNTER_ANY,
    SelectContext.REMOVE_DAMAGE_COUNTER, SelectContext.DAMAGE_COUNTER_COUNT,
    SelectContext.REMOVE_DAMAGE_COUNTER_COUNT,
    SelectContext.TO_HAND, SelectContext.ATTACH_TO, SelectContext.TO_ACTIVE,
    SelectContext.TO_DECK, SelectContext.DISCARD, SelectContext.TO_BENCH,
    SelectContext.SWITCH, SelectContext.DISCARD_ENERGY_CARD,
    SelectContext.SWITCH_ENERGY, SelectContext.EVOLVES_TO))
# Master switch for all three lookahead blocks. ON, with ONE block disabled
# under it -- see V86_LA_ATTACK below.
#
# MEASURED, so the split is evidence-based rather than cautious: called three
# times back to back on the same observation, the ATTACK block disagreed on 3 of
# 849 decisions (~0.35%), always on the Checkup 10, always from the raw-minus-bg
# subtraction. With the attack block off, the ability/PLAY/sub-prompt block is
# 1101/1101 identical over the same test -- it does no background subtraction,
# because using an ability or playing an item does not pass the turn, so Checkup
# never runs inside its chain.
#
# WHY 0.35% DISQUALIFIES A FEATURE. Extraction computes these rows once and play
# recomputes them; a feature that is USUALLY reproducible trains one meaning and
# plays another, which is the failure this lineage measured at 5% instead of 53%.
#
# Every flag here MUST match between extraction and play -- half-on is worse
# than off, the same rule V85_HIST carries.
V86_LOOKAHEAD = os.environ.get('V86_LOOKAHEAD', '1') == '1'
# Sub-prompt lookahead is SEPARATELY gated because it is the expensive half:
# measured 5.56 -> 21.04 ms/decision (3.8x) with it on, since a DAMAGE_COUNTER
# prompt with 6 candidates fires 6 multi-step chains. ABILITY-at-MAIN alone is
# the cheap half. Like V85_HIST, whichever setting is used MUST match between
# extraction and play.
V86_LA_SUBPROMPT = os.environ.get('V86_LA_SUBPROMPT', '1') == '1'
# The ABILITY-at-MAIN half is separately gated too. MEASURED cost per decision,
# same matchup and checkpoint, so the trade is explicit rather than discovered
# eight hours into a run:
#     none                        5.43 ms
#     attack only                 5.56 ms   (+2%)
#     + ability                  15.23 ms   (2.7x)
#     + ability + sub-prompts    21.04 ms   (3.8x)
# The attack half is nearly free; the ability half is not.
V86_LA_ABILITY = os.environ.get('V86_LA_ABILITY', '1') == '1'
# v86p: PLAY lookahead, separately gated because PLAY options are the most
# frequent option type in the game -- measure before leaving it on. Answers
# "what would playing this card actually DO", which the hand word cannot: the
# hand is a BAG, so it says "I hold a deck search" and never "this Poffin would
# put 2 on my bench right now". Reuses the ABILITY block: the quantities are the
# same units, and PLAY is already separable from ABILITY via decoder_main's
# feature index (0 vs 5) plus the card's own static block.
V86_LA_PLAY = os.environ.get('V86_LA_PLAY', '1') == '1'
# OFF, and NOT because of a bug in this file -- do not try to fix it again.
#
# THE ENGINE ITSELF IS STOCHASTIC ON AN ATTACK STEP. Measured with no driver, no
# chain and no subtraction involved: one search_begin + one search_step on the
# same option from the same root, twice, gave a DIFFERENT board on 2 of 154
# attacks (serial 22 at hp 40 vs 70 -- a 30-damage swing). An attack ends the
# turn, and the engine resolves end-of-turn plus the opponent's turn-start
# atomically before returning an observation; the special-condition and coin
# draws inside that window come from engine RNG the API does not let us seed
# ("engine card shuffles are NOT seedable"). The first post-attack observation is
# already turn+1 with yourIndex flipped, so there is no earlier point to read.
#
# Two earlier diagnoses were wrong -- the port, then an asymmetric stopping rule
# in _la_resolve. That rule WAS wrong and is fixed, but it was not the cause.
#
# The stable route for attack damage is the HARVESTED table: eff_damage stores a
# value measured once, so extraction and play read the same number, whereas live
# recomputation re-rolls the dice. That is what P_EFF_DMG / P_EFF_BLANKED on the
# encoder already use, and why their honesty rules (minimum reading, no LETHAL on
# a multi-valued key) matter -- they were guarding this noise all along.
V86_LA_ATTACK = os.environ.get('V86_LA_ATTACK', '0') == '1'

# --- v86y: ATTACK-WORD DAMAGE from the TABLE, not from simulation -------------
# Disabling the live attack lookahead above took LA_BASE_DMG down with it, which
# silently restored the original v85 gap: the ATTACK decoder word carries the
# attack id, its semantics and its energy cost, and NO DAMAGE NUMBER AT ALL. So
# at the exact decision where "don't swing into the wall" is made, the wall is
# only visible indirectly through the encoder.
#
# These slots need no simulation: printed damage is static, effective damage and
# the wall flag come from the harvested table (refined by a fitted formula on
# this board where one exists). All deterministic -- a pure function of the
# observation -- so they pass the parity test the live block failed.
#
# REUSES the reserved rows 75631..75640. Legal because V86_LA_ATTACK is off in
# every checkpoint, so those rows are exactly zero everywhere; the two flags are
# asserted mutually exclusive below so one row can never carry both meanings --
# the collision _load_attack_semantics' docstring exists to prevent.
ATK_OK       = LA_OK          # a table/formula answer exists at all
ATK_BASE_DMG = LA_BASE_DMG    # printed damage /300 -- absent since v85
ATK_EFF_DMG  = LA_RAW_DMG     # effective damage vs THEIR Active /300
ATK_BLANKED  = LA_BLANKED     # measured 0 while base > 0 -- the wall
ATK_KO       = LA_KO          # effective >= their remaining HP (measured only)
ATK_MARGIN   = LA_MARGIN      # (effective - their hp)/300, SIGNED
ATK_MAX      = LA_BENCH_DMG   # observed ceiling /300 (floor..ceiling = variable)
# v88: what this swing COSTS me. Claims LA_W's spare slot 8, so no width change.
#
# The v86y2 harvest found this by accident while measuring recoil: `rec_max` is
# defender-KEYED, which makes it a THORNS table, not just a self-damage one.
# Measured: Corkscrew Punch into Crustle costs the attacker 60, into Comfey and
# Great Tusk 30, into Mega Lopunny 20, and NOTHING into plain defenders. The
# Lopunny reading is the proof it is real rather than promotion-leak: at 260 HP
# minimum it could never be KO'd, so no promotion chain existed to contaminate.
#
# This is the outbound mirror of the wall: ATK_BLANKED says "this attack does
# nothing to them", ATK_SELF_COST says "and it hurts you to try". Nothing in the
# decoder could express the second, so "attacking into the wall costs 60" was a
# fact the bot could only learn by repeatedly paying it.
ATK_SELF_COST = 8             # measured recoil/thorns taken by ME /300
# v88: attack semantics OFF by default -- measured 0/173 argmax flips, inert.
# Rows stay reserved rather than deleted (see the emission site for why an
# offset shift is not worth the risk). Overridable so the lesion can be redone
# on a v88 checkpoint without a code change.
V88_ATK_SEM = os.environ.get('V88_ATK_SEM', '0') == '1'

# ===========================================================================
# v88 DECK FEATURES -- OFF BY DEFAULT, and additive on SPARE slots only.
#
# WHY SPARES AND NOT NEW WIDTH. Every one of these claims an already-reserved
# spare (POKE_EXTRA 27, PRIZE 3, TGT 5, AB 11), so no width changes and NO
# offset moves -- the v85->v86y encoder scramble is the failure class that rule
# exists to prevent. Consequence: a model trained WITHOUT these still loads and
# still means the same thing, and because BC_ZERO_INIT leaves untouched rows at
# exactly zero, a slot it never trained on contributes literally nothing to
# EmbeddingBag(sum). So the league can run with this ON while 67 opponents
# trained with it OFF and their encodings are unchanged.
#
# WHY TEXT DETECTION AND NOT CARD IDS. Duplicate card names are real in this
# pool (two Dwebbles, two Alakazams, four Applins) and ids differ per printing,
# so a hardcoded id silently misses a reprint. These match on the ability TEXT,
# which is what actually defines the mechanic.
# HANDOVER DEFAULT IS ON. The learner checkpoint was extracted and trained
# with these features live; playing it flag-off is the half-on mismatch the
# flag comments forbid. Opponents are unaffected either way -- their rows for
# these slots are zero (verified) -- so ON is the only safe default HERE.
V88_DECK_FEATS = os.environ.get('V88_DECK_FEATS', '1') == '1'


def _has_skill_text(card, *needles):
    """True when any of this card's abilities contains all `needles` (lower)."""
    if card is None:
        return False
    for sk in (getattr(card, 'skills', None) or []):
        t = (getattr(sk, 'text', '') or '').lower()
        if all(n in t for n in needles):
            return True
    return False


def _x2_stadium_in_play(state):
    """Festival Grounds (either side) -- the gate Festival Lead reads."""
    try:
        for c in (getattr(state, 'stadium', None) or []):
            # A stadium entry is a Card REFERENCE (id/playerIndex/serial) with no
            # .name -- measured. The name lives in card_table, so go through it;
            # reading c.name silently returns '' and the gate never fires.
            _cd = card_table.get(getattr(c, 'id', None))
            if _cd is not None and 'festival grounds' in (getattr(_cd, 'name', '') or '').lower():
                return True
    except Exception:
        pass
    return False


def _curtain_up(ps):
    """A Pokemon on THIS side preventing all damage to its benched allies."""
    try:
        for pk in (list(ps.active or []) + list(ps.bench or [])):
            if pk is None:
                continue
            if _has_skill_text(card_table.get(pk.id), 'prevent all damage', 'bench'):
                return True
    except Exception:
        pass
    return False
V86_ATK_TABLE = os.environ.get('V86_ATK_TABLE', '1') == '1'
assert not (V86_ATK_TABLE and V86_LA_ATTACK), \
    "V86_ATK_TABLE and V86_LA_ATTACK share rows 75631..75640 and cannot both be on"


V86_ATK_TABLE = os.environ.get('V86_ATK_TABLE', '1') == '1'
assert not (V86_ATK_TABLE and V86_LA_ATTACK), \
    "V86_ATK_TABLE and V86_LA_ATTACK share rows 75631..75640 and cannot both be on"


def _emit_attack_table(target, obs, opt_idx, yi):
    """Table-driven damage for THIS attack candidate. No search, no RNG."""
    if not (V86_ATK_TABLE and V86_EFF):
        return
    try:
        st = obs.current
        me, opp = st.players[yi], st.players[1 - yi]
        if not (me.active and me.active[0] and opp.active and opp.active[0]):
            return
        atk, dfd = me.active[0], opp.active[0]
        aid = obs.select.option[opt_idx].attackId
        if aid is None:
            return
        base = attack_table[aid].damage if aid in attack_table else 0
        base = base if isinstance(base, (int, float)) else 0
        d, known, blanked, _amb = _EFF.effective(atk.id, dfd.id)
        _hard = known
        if hasattr(_EFF, 'predict'):
            _r = _EFF.predict(atk.id, int(aid), dfd.id,
                              _eff_ctx(st, yi, atk, dfd))
            if _r is not None and _r[0] > d:
                d = _r[0]
                known = True
                _hard = _r[1] in ('measured', 'generalized')
        if not (known or base):
            return
        hp = getattr(dfd, 'hp', 0) or 0
        target.add(LOOKAHEAD_OFFSET + ATK_OK, 1)
        if base:    target.add(LOOKAHEAD_OFFSET + ATK_BASE_DMG, base / 300.0)
        if d:       target.add(LOOKAHEAD_OFFSET + ATK_EFF_DMG, min(d / 300.0, 1.0))
        if blanked: target.add(LOOKAHEAD_OFFSET + ATK_BLANKED, 1)
        # KO only on a MEASURED/fitted number -- never on a text estimate.
        if _hard and d and hp and d >= hp:
            target.add(LOOKAHEAD_OFFSET + ATK_KO, 1)
        if known:
            target.add(LOOKAHEAD_OFFSET + ATK_MARGIN,
                       max(-1.0, min(1.0, (d - hp) / 300.0)))
            _mx = _EFF.best_max(atk.id, dfd.id) if hasattr(_EFF, 'best_max') else 0.0
            _mx = max(_mx, d)
            if _mx: target.add(LOOKAHEAD_OFFSET + ATK_MAX, min(_mx / 300.0, 1.0))
        # v88: what the swing costs ME. Emitted outside the `known` guard --
        # thorns are a property of the DEFENDER, so they are measurable even
        # when this attacker's outbound damage never was.
        if hasattr(_EFF, 'self_cost'):
            _sc = _EFF.self_cost(atk.id, dfd.id)
            if _sc:
                target.add(LOOKAHEAD_OFFSET + ATK_SELF_COST, min(_sc / 300.0, 1.0))
        _TRUNC["atk_tbl"] += 1
    except Exception:
        _TRUNC["atk_tbl_err"] += 1


def _build_static_feats():
    feats = {}
    for c in all_card_data():
        ent = []                   # v69 F1: trainers get a cardType one-hot
        def put(off, val):
            if val: ent.append((off, float(val)))
        if c.cardType is not None and 0 <= c.cardType <= 6: put(0 + c.cardType, 1)
        put(7, (c.retreatCost or 0) / 4.0)
        if c.weakness is not None and 0 <= c.weakness <= 11:     put(8 + c.weakness, 1)
        if c.resistance is not None and 0 <= c.resistance <= 11: put(20 + c.resistance, 1)
        # BUG FIX: energyType is typed `EnergyType` (NOT `EnergyType | None`, unlike
        # weakness/resistance), so a Trainer card -- which has no energy type at
        # all -- cannot come back as None; it defaults to EnergyType(0) =
        # COLOURLESS instead, and `is not None` cannot catch that. Measured across
        # all 1,267 cards: cardType 1/2/3/4 (ITEM/TOOL/SUPPORTER/STADIUM) are 100%
        # energyType==0 with NO exceptions -- every Trainer was silently tagged
        # "COLOURLESS type", the same bit that is genuinely true for 104 real
        # colourless Pokemon. cardType 0/5/6 (Pokemon/Basic Energy/Special Energy)
        # keep the original guard -- those populations DO use energyType for real
        # (Basic Energy is 1..8 with NO zeros; Special Energy is a real mix
        # including some legitimate colourless-providing cards).
        if (c.cardType not in (1, 2, 3, 4)
                and c.energyType is not None and 0 <= c.energyType <= 11):
            put(32 + c.energyType, 1)
        if c.basic:  put(44, 1)
        if c.stage1: put(45, 1)
        if c.stage2: put(46, 1)
        if c.ex:     put(47, 1)
        if c.megaEx: put(48, 1)
        if c.tera:   put(49, 1)
        # v80: n_skills/2 removed. Slot 50 is now permanently unfired -- left in
        # place rather than repacked so slots 51..54 and the 55..172 semantic
        # window keep their meaning.
        for ai, aid in enumerate((c.attacks or [])[:2]):
            a = attack_table.get(aid)
            if a is None: continue
            base = 51 + ai * 2
            dmg = a.damage if isinstance(a.damage, (int, float)) else 0
            put(base + 0, (dmg or 0) / 300.0)
            n_energy = len(a.energies or [])
            put(base + 1, n_energy / 5.0)
        for _off, _val in _SEMANTIC_FEATS.get(c.cardId, ()):   # v70 F11
            ent.append((_off, float(_val)))
        feats[c.cardId] = ent
    return feats


def _load_semantics():
    """cardId -> [(slot, value)] for the damage-counter ability family.

    v72: reads card_semantics_v3.json (421 cards, slots 55..172) instead of the
    27-card card_semantics.json (slots 55..65).

    The range assert is KEPT, only widened. It is not bureaucracy -- it is what
    caught every wrong-slot-space bug in this project (mills_deck and energy_lock
    on the ability side, and attack slot 111 during pass 11, which fired on zero
    attacks because its rule had been anchored inside classify_ability). Do not
    remove it when the tables grow again; raise the bound.
    """
    import json as _json
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        'card_semantics_v3.json')
    raw = _json.load(open(path, encoding='utf-8'))
    out = {}
    for cid, ent in raw.items():
        if cid.startswith('_'):
            continue
        slots = []
        for k, v in ent.items():
            if k.startswith('_') or k in ('name', 'decks'):
                continue
            if not k.lstrip('-').isdigit():        # v3 carries 'name'/'note' keys
                continue
            off = int(k)
            assert SEM_LO <= off <= SEM_HI, (
                f'card {cid}: slot {off} outside the v72 range {SEM_LO}..{SEM_HI}')
            slots.append((off, float(v)))
        if slots:
            out[int(cid)] = slots
    return out
def _load_attack_semantics():
    """attackId -> [(slot, value)] from attack_semantics_v3.json (slots 0..133).

    A SEPARATE space from the ability slots. Ability slot 79 is removes_tools,
    attack slot 79 is reveals_hand -- the same number means different things in
    the two tables and they must never be merged. Keeping two loaders and two
    offsets is what prevents that.
    """
    import json as _json
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        'attack_semantics_v3.json')
    raw = _json.load(open(path, encoding='utf-8'))
    out = {}
    for aid, ent in raw.items():
        if aid.startswith('_') or not aid.lstrip('-').isdigit():
            continue
        slots = []
        for k, v in ent.items():
            if not k.lstrip('-').isdigit():        # 'name' / 'note' keys
                continue
            off = int(k)
            assert 0 <= off <= ATK_SEM_HI, (
                f'attack {aid}: slot {off} outside the v73 range 0..{ATK_SEM_HI}')
            slots.append((off, float(v)))
        if slots:
            out[int(aid)] = slots
    return out


_SEMANTIC_FEATS = _load_semantics()
# See the v86eff note at P_EFF_KNOWN: slots 130/133/134 are free only because no
# card happens to use them. Regenerate the semantics and one could be assigned,
# summing a card's value into a feature row on the same index. Same discipline as
# _load_semantics' own range assert, which its docstring credits with catching
# every wrong-slot-space bug in this project: raise, never repack silently.
_EFF_ROWS = (ST_IS_THEIRS,)   # v86x: only the stadium word still borrows a semantic slot
_claimed = {off for _ent in _SEMANTIC_FEATS.values() for off, _v in _ent}
_collide = sorted(set(_EFF_ROWS) & _claimed)
assert not _collide, (
    f"v86eff: card_semantics now claims slot(s) {_collide}, which the effective-"
    f"damage block writes. Move the block to other free slots (or widen "
    f"POKE_EXTRA_W and accept the re-extraction) -- do NOT share the rows.")
_ATTACK_FEATS = _load_attack_semantics()
STATIC_FEATS = _build_static_feats()

def _add_static(sv, cid):
    for off, val in STATIC_FEATS.get(cid, ()):
        sv.add(off, val)
    sv.add_pos(STATIC_W)


def _eff_ctx(state, owner, attacker, defender):
    """Board features for eff_damage.predict, FROM THE ATTACKER'S SEAT.

    `owner` is the ABSOLUTE player index of the Pokemon being scored, so "my_*"
    always means that Pokemon's controller. This flip is load-bearing: a fitted
    formula like Powerful Hand = 20 x my_hand was learned from the attacker's
    seat, so scoring THEIR Alakazam with MY hand count would mis-state the threat
    by 20 x (their hand - mine) -- confidently, on every threat token. Same
    viewpoint rule as `target = the Active this Pokemon opposes`.

    Order MUST match eff_damage_harvest.CTX_NAMES / eff_damage.CTX_NAMES; that is
    asserted at load in eff_damage.load_formulas.
    """
    me, opp = state.players[owner], state.players[1 - owner]
    def _en(pk):
        return len(getattr(pk, 'energyCards', None) or [])
    def _ctr(pk):
        mhp = getattr(pk, 'maxHp', 0) or 0
        return max(0, (mhp - (getattr(pk, 'hp', 0) or 0)) // 10)
    def _inplay(ps):
        out = [ps.active[0]] if (ps.active and len(ps.active) > 0
                                 and ps.active[0] is not None) else []
        return out + [p for p in (ps.bench or []) if p is not None]
    mine, theirs = _inplay(me), _inplay(opp)
    return [_en(attacker), _en(defender), _en(attacker) + _en(defender),
            int(me.handCount), int(opp.handCount),
            len(me.bench or []), len(opp.bench or []),
            len(me.bench or []) + len(opp.bench or []),
            _ctr(defender), _ctr(attacker),
            sum(_ctr(p) for p in (me.bench or []) if p is not None),
            len(mine),
            sum(1 for p in theirs if card_table[p.id].ex),
            len(opp.prize), len(me.prize),
            sum(_en(p) for p in mine)]


def _eff_for(poke, target, state=None, owner=None):
    """(known, dmg/300, blanked, lethal, koable, margin, max/300) or None.

    Every honesty rule lives in eff_damage: dmg is the MINIMUM uncapped reading,
    lethal refuses to fire on an unknown or multi-valued key, and blanked is only
    claimed when the zero is defender-attributable. Unknown pairings return
    known=False and the other three stay silent.

    v86y: when `state`/`owner` are supplied, the flat table floor is refined by
    eff_damage.predict -- a per-key or per-attack fitted formula evaluated on THIS
    board. Three tiers, and the tier controls what may be CLAIMED:

      measured / generalized  regression over engine-measured readings, gated on
                              holdout R^2 >= 0.7 and |slope| >= 5 -> may assert
                              LETHAL, KNOWN = 1.0
      text-estimate           "N damage for each X" parsed from card text for an
                              attacker with no readings at all (an off-pool deck
                              the ladder fields) -> informs DMG only, NEVER
                              LETHAL, KNOWN = 0.5

    KNOWN is graded rather than boolean so the network can learn to discount a
    guess without spending a slot on a tier flag; 0.5 vs 1.0 is the same trick as
    D_REMAIN's 0.2 offset making "0 left" distinct from "absent".
    """
    if not V86_EFF or poke is None or target is None:
        return None
    try:
        # AFFORDABILITY GATES THE TWO ASSERTIONS, not the graded quantities.
        # DMG/MARGIN stay the PLANNING view -- "if this Pokemon were paid for and
        # promoted, it hits for X" is the whole point of scoring benched Pokemon.
        # LETHAL and KOABLE are claims, and an unaffordable claim is a false
        # alarm: measured, 32 of 43 "their Active would KO mine" fired while the
        # opponent could not pay for any attack (74%). Under-claiming costs a
        # turn of caution; over-claiming tells the critic it is losing when it is
        # not, and tells the policy to panic-retreat.
        _tgt_afford = _affordable_attacks(target)
        _own_afford = _affordable_attacks(poke)
        # INCOMING first: "would their Active KO me" is a fact about this token
        # even when the OUTGOING pairing was never measured, so it must not be
        # gated behind `known` for the other direction.
        koable = _EFF.is_lethal(target.id, poke.id, getattr(poke, 'hp', 0) or 0,
                                affordable_only=_tgt_afford)
        dmg, known, blanked, _amb = _EFF.effective(poke.id, target.id)
        _thp = getattr(target, 'hp', 0) or 0
        # --- v88: INBOUND threat, computed BEFORE the unmeasured-pairing exit.
        # Same reasoning as KOABLE above: "their snipe/ability can kill this
        # token" is a fact about THIS token and must not be gated behind the
        # OUTGOING pairing having been measured. Gating it there would silence
        # the threat channel on exactly the benched Pokemon it exists for.
        _my_hp = getattr(poke, 'hp', 0) or 0
        _snipe, _snipe_ko = 0.0, False
        if hasattr(_EFF, 'bench_damage'):
            _snipe, _snipe_ko = _EFF.bench_damage(target.id, poke.id,
                                                  affordable_only=_tgt_afford)
        _snipe_leth = bool(_snipe and _my_hp and _snipe >= _my_hp)
        # Munkidori uses Adrena-Brain from the BENCH, so this scans their whole
        # board -- the reason no Active-keyed feature could ever see it.
        _abl, _abl_ko = 0.0, False
        if state is not None and owner is not None and hasattr(_EFF, 'ability_damage'):
            try:
                _opp = state.players[1 - owner]
                for _p in (list(_opp.active or []) + list(_opp.bench or [])):
                    if _p is None:
                        continue
                    _d, _k = _EFF.ability_damage(_p.id)
                    if _d > _abl:
                        _abl, _abl_ko = _d, _k
            except Exception:
                pass
        _abl_leth = bool(_abl and _my_hp and _abl >= _my_hp)
        _IN = (min(_snipe / 300.0, 1.0), _snipe_leth,
               min(_abl / 300.0, 1.0), _abl_leth)
        # --- v86y: context-conditioned refinement --------------------------
        _pred, _tier = None, None
        if state is not None and owner is not None and hasattr(_EFF, 'predict'):
            _ctx = _eff_ctx(state, owner, poke, target)
            _cd = card_table.get(poke.id)
            for _aid in (getattr(_cd, 'attacks', None) or []):
                _r = _EFF.predict(poke.id, int(_aid), target.id, _ctx)
                if _r is not None and (_pred is None or _r[0] > _pred):
                    _pred, _tier = _r
        _hard = _tier in ('measured', 'generalized')
        if not known and _pred is None:
            return (0.0, 0.0, False, False, bool(koable), 0.0, 0.0) + _IN + (0.0,)
        # PLANNING view: the best this Pokemon could do, so a fitted formula
        # raises the floor rather than replacing it (a card with one flat and one
        # formula attack should report whichever is better on THIS board).
        _eff_dmg = max(float(dmg), float(_pred or 0.0))
        _maxv = _EFF.best_max(poke.id, target.id) if hasattr(_EFF, 'best_max') else 0.0
        _maxv = max(_maxv, _eff_dmg)
        # A text-estimate is not evidence of measurement: KNOWN 0.5, and BLANKED
        # stays whatever the table said (a parsed formula cannot prove a wall).
        _known_v = 1.0 if (known or _hard) else 0.5
        leth = _EFF.is_lethal(poke.id, target.id, _thp,
                              affordable_only=_own_afford) if known else False
        # A fitted formula MAY assert lethal -- it is a regression over engine
        # measurements, gated on held-out R^2. A text estimate may NOT: it was
        # never measured, and a false lethal teaches swinging into a wall, the
        # 29.5%-false-lethal regression this whole table replaced.
        if _hard and _pred is not None and _own_afford and _thp and _pred >= _thp:
            leth = True
        marg = max(-1.0, min(1.0, (_eff_dmg - _thp) / 300.0))
        return (_known_v, min(_eff_dmg / 300.0, 1.0), bool(blanked), bool(leth),
                bool(koable), marg, min(_maxv / 300.0, 1.0)) + _IN + (
                1.0 if _known_v == 0.5 else 0.0,)
    except Exception:
        return None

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

HAND_AGG_W = 8


def add_hand_aggregate(sv, cards):
    """v73: stage / ex / damage aggregates for the Pokemon sitting in hand.

    _add_static is called only for Pokemon IN PLAY and for the Stadium, so a
    Pokemon in hand previously carried nothing but its id, cardType and
    energyType. The critic could not tell a Charizard ex in hand from a Caterpie.

    Only aggregates that survive a BAG SUM are emitted. Weakness and resistance
    are deliberately excluded: summing seven one-hots yields "something in hand
    is weak to something", which is not a fact the model can use. Counts and a
    maximum are real.
    """
    if not cards:
        sv.add_pos(HAND_AGG_W)
        return
    nb = n1 = n2 = nx = nm = nt = 0
    best_dmg = 0.0
    rt, npk = 0.0, 0
    for card in cards:
        cd = card_table.get(card.id)
        if cd is None or cd.cardType != 0:
            continue
        npk += 1
        nb += bool(cd.basic);  n1 += bool(cd.stage1); n2 += bool(cd.stage2)
        nx += bool(cd.ex);     nm += bool(cd.megaEx); nt += bool(cd.tera)
        rt += (cd.retreatCost or 0)
        for aid in (cd.attacks or [])[:2]:
            a = attack_table.get(aid)
            if a is not None and isinstance(a.damage, (int, float)):
                best_dmg = max(best_dmg, a.damage or 0)
    sv.add_single(nb / 8.0); sv.add_single(n1 / 8.0); sv.add_single(n2 / 8.0)
    sv.add_single(nx / 8.0); sv.add_single(nm / 8.0); sv.add_single(nt / 8.0)
    sv.add_single(best_dmg / 300.0)
    sv.add_single((rt / npk / 4.0) if npk else 0.0)


def add_hand_semantics(sv, cards, value):
    """v72: aggregate semantics for the cards in hand.

    This is a BAG, so the result is "my hand contains draw power and a deck
    search", not "card 3 is Ultra Ball". That matches how the hand column
    already behaves (it sums ids, cardTypes and energyTypes the same way), so it
    adds information without changing the column's character.

    The PER-CARD signal for Items and Supporters does not come from here -- it
    comes from the decoder PLAY word, which encodes exactly one candidate card.
    This block is for the critic, which never sees the decoder menu and
    otherwise cannot tell a hand full of outs from a hand full of dead cards.
    """
    if cards is not None:
        for card in cards:
            for off, val in _SEMANTIC_FEATS.get(card.id, ()):
                sv.add(off - SEM_LO, val * value)
    sv.add_pos(SEM_HI - SEM_LO + 1)


def add_hand_cards(sv, cards, value):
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
            # Same bug as _build_static_feats: energyType defaults to 0 (COLOURLESS)
            # for Trainer cards rather than None, so a hand full of Items/Tools/
            # Supporters/Stadiums was silently read as "colourless energy in hand".
            if (cd is not None and cd.cardType not in (1, 2, 3, 4)
                    and cd.energyType is not None and 0 <= cd.energyType <= 11):
                sv.add(cd.energyType, value)
    sv.add_pos(12)

ATTACHED_SEM_W = 118                   # v75: the 55..172 semantic window


def _add_attached_semantics(sv, poke):
    """v75: what is ATTACHED to this Pokemon, semantically.

    _add_static above is keyed on poke.id and therefore describes the Pokemon.
    Its tools and energy cards were reaching the encoder as bare ids, so the
    critic could not tell an armoured Pokemon from a naked one -- only the
    policy could, and only at the instant of attaching.

    Aggregate on purpose: several Energy plus a Tool all land in the same word
    regardless, and the question the critic needs answered is "is that thing
    protected / boosted", not "which slot holds which card".
    """
    if poke is not None:
        for card in list(getattr(poke, 'tools', None) or []) +                     list(getattr(poke, 'energyCards', None) or []):
            for off, val in _SEMANTIC_FEATS.get(card.id, ()):
                sv.add(off - SEM_LO, val)
    sv.add_pos(ATTACHED_SEM_W)


# v80: PER-POKEMON LIVE-STATE BLOCK.
# Three of these (HPFRAC/DMG/KO) used to live in the board word, which described
# all 18 slots from one token; they now sit on the token they describe. The other
# three did not exist anywhere.
#
# CAN_ATK is the half of the energy pair the model never had on this side.
# Attached energy by type is in the ENCODER (energy word); what an attack COSTS
# by type was in the DECODER only, so the value head could see five energy on a
# Pokemon and still not know whether that was enough to attack.
#
# These must be precomputed rows, not derived: EmbeddingBag(mode="sum") is linear
# before any nonlinearity, so "attached >= cost" cannot be recovered by summing
# the two quantities. Same argument that gave B_KO its own slot.
P_HPFRAC, P_DMG, P_KO         = 0, 1, 2
P_CAN_ATK, P_CAN_ATK_N1       = 3, 4
P_CAN_RETREAT                 = 5
# --- v85: history as PER-ENTITY features -------------------------------------
# v79 carried history as its own 191-slot WORD and it was catastrophic --
# deleting it took the model from 1.8% to 57.5% vs v75, and v80 removed it
# structurally. But history genuinely matters: a scan of all 1,267 cards found
# 164 whose text depends on state no board snapshot carries, and the two most
# format-relevant (Fezandipiti ex, Unfair Stamp) key off "was one of your
# Pokemon Knocked Out during your opponent's last turn" -- prize COUNTS are
# visible, the DELTA across the opponent's turn is not, and the KO'd Pokemon is
# already in the discard by the time you are asked to act.
#
# The v79 word failed for two STRUCTURAL reasons, and both are gone here:
#   BINDING -- it addressed Pokemon by board index 0..17 with a `_last_pos`
#     fallback for serials that had left the board. Bench slots renumber on a
#     KO, so that fallback emitted false statements. Nothing below has a slot
#     index anywhere: every fact hangs off the Pokemon's OWN word (tier 1) or
#     off `Pokemon.serial` (tier 2).
#   COMPETITION -- it was a whole extra token bidding for encoder attention.
#     These are slots on the token they describe, so nothing new competes.
#
# TIER 1 is a pure function of the observation -- no tracker, so extraction and
# play agree BY CONSTRUCTION, which is the failure mode a stateful tracker is
# the only thing in this encoder able to cause. Measured live before building
# (_probe_appearthisturn.py, 5,976 decisions / 55,776 Pokemon rows): the
# `appearThisTurn` field is never missing, fires on 11.46% of rows and touches
# 57.6% of decisions, and splits 2,811 evolved / 3,581 played -- so all four
# slots carry real, non-degenerate signal rather than being dead rows.
P_APPEARED                    = 6
P_STAGE                       = 7
P_EVOLVED_THIS_TURN           = 8
P_PLAYED_THIS_TURN            = 9
# TIER 2 is tracker-fed (TurnMemory), so it is ablatable behind V85_HIST -- the
# flag MUST match between extraction and play, half-on is worse than off.
# EVOLVED/PLAYED get their own rows rather than being left as an implicit AND of
# P_APPEARED and P_STAGE: the FFN could learn that conjunction (only the bag is
# linear, not the encoder end to end) but it would spend data rediscovering
# something already known for free.
P_ABILITY_USED                = 10
P_MOVED_TO_ACTIVE             = 11
P_ATTACKED_LAST_TURN          = 12
P_HEALED_THIS_TURN            = 13
# --- v86x: EFFECTIVE DAMAGE + ABILITY READINESS, on the Pokemon's own token ---
# The join no depth can recover: my attacker is ex x their Active prevents damage
# x that prevention is gated on ex. Measured: base damage + weakness/resistance
# calls "lethal" on 67 of 227 attack decisions vs crustle_v1 (29.5%) where the
# true damage is 0, and 0 in the other direction -- every error points at
# swinging into the wall.
#
# Base damage is ALREADY here, at static slots 51/53. That is a property of the
# CARD (Shadow Bullet reads 0.600 on every Grimmsnarl ex, always). These are a
# property of the PAIRING, and the gap between them IS the content: against
# Crustle slot 51 still says 0.600 while the truth is 0.
#
# Target is defined symmetrically -- the Active of the player this Pokemon
# opposes -- so my tokens read "what I would do to them" and theirs read "what
# they would do to me", which is v86's R_THEY_KO_ME out of the same rows.
P_EFF_KNOWN                   = 14   # a measured reading exists for this pairing
P_EFF_DMG                     = 15   # conservative effective damage /300
P_EFF_BLANKED                 = 16   # measured 0 while base damage > 0 (the wall)
P_EFF_LETHAL                  = 17   # measured, unambiguous, >= target remaining hp
P_EFF_KOABLE                  = 18   # the OPPOSING Active would KO *this* Pokemon
P_EFF_MARGIN                  = 19   # (dmg - target hp)/300, SIGNED, clipped
# P_EFF_KNOWN is not padding: SparseVector.add skips exactly 0.0, so without it
# "measured, deals nothing" and "never measured" write the identical vector --
# the trap D_PRIZED refuses by staying silent rather than guessing. LETHAL gets
# its own row rather than being an implied DMG >= hp because that compares two
# quantities living on two different tokens, the same argument that gave B_KO
# and P_CAN_ATK theirs.
#
# P_ABILITY_READY is read off the engine's OPTION LIST, not from a condition
# table: if an ABILITY option points at this Pokemon, its ability is usable right
# now. Exact for all 421 ability cards including every gate nobody enumerated --
# measured on Munkidori's {D}-energy gate at 59 offers with Dark attached and 0
# without. MY SIDE ONLY: the opponent's option list is not visible, so their
# tokens stay silent rather than asserting a readiness that may be false.
P_ABILITY_READY               = 20
# v86y: the observed CEILING for this pairing, next to P_EFF_DMG's conservative
# floor. Claims the last spare slot, so POKE_EXTRA_W does NOT change.
# Why both ends: 88 of 1,044 table keys have an uncapped spread >= 40 because
# damage depends on the board (Rapid-Fire Combo 180..300, Powerful Hand 40..300).
# Where eff_formula_fit recovered a formula, P_EFF_DMG is now the context-exact
# value and MAX is the historical ceiling; where it could not (coin flips), the
# pair floor..ceiling IS the statement "this is variable", which a lone floor
# silently mis-reports as a flat weak attack.
P_EFF_MAX                     = 21
# --- v88: INBOUND THREAT. Everything above answers "what does THIS Pokemon do
# to the Active it opposes". These five answer the reverse for the two channels
# that had no representation at all, both measured by the v86y2 harvest:
#
#   SNIPE  -- riders like Dragapult ex's Phantom Dive (60 to a benched Pokemon)
#             and Mega Starmie ex's Jetting Blow (50). The harvester only ever
#             diffed the defender's ACTIVE, so these were invisible: a benched
#             20-HP sitter in permanent kill range with nothing in the encoder
#             saying so. 84 keys carry uncapped bench damage.
#   ABILITY-- Munkidori's Adrena-Brain moved damage on 16,382/16,382 recorded
#             uses and KO'd 1,311 times; Dusclops 50, Dusknoir 130. "Their
#             Munkidori can kill my damaged bench" was unexpressible.
#
# The LETHAL/KO slots are the joins a summed bag cannot form -- "60 >= this
# token's remaining HP" is a product of two inputs, same argument that created
# P_CAN_ATK and P_EFF_KOABLE. The raw quantities alone would leave the network
# to rediscover the comparison from data it cannot multiply.
#
# HONESTY: quantities come from UNCAPPED readings only. A KO'd bench target is a
# lower bound (bch_lb) and never supplies the number -- it can only set the KO
# flag, which is a claim about existence, not magnitude.
P_IN_SNIPE                    = 22   # their Active's measured bench damage /300
P_IN_SNIPE_LETHAL             = 23   # that bench damage >= THIS token's hp
P_IN_ABL_DMG                  = 24   # max enemy-ability damage reaching me /300
P_IN_ABL_KO                   = 25   # that ability damage >= THIS token's hp
P_EFF_EST                     = 26   # 1 when the DMG above is a text-estimate
                                     # (KNOWN 0.5) -- lets the net discount a
                                     # guess without reading KNOWN's magnitude
P_ATK_X2                      = 27   # v88df: Festival-Lead style 'attack twice' is LIVE
POKE_EXTRA_W                  = 28   # v88: 22 -> 28; slot 27 now P_ATK_X2 (V88_DECK_FEATS)

# Tier 2 ablation. Tier 1 stays on either way (it needs no tracker at all).
V85_HIST = os.environ.get('V85_HIST', '1') == '1'
# Turn-word tail: how many Pokemon were Knocked Out in the last completed turn,
# my side and theirs. This is the ONE fact the highest-value card family needs
# (Fezandipiti ex, Unfair Stamp) and it cannot hang off a Pokemon token, because
# the Pokemon it describes is in the discard by the time you are asked to act.
# count/3 clipped at 3 -- 3+ KOs in one turn is already "a blowout turn".
KO_LAST_TURN_W = 2

# --- v86x: WHICH CARD IS ASKING (turn-word tail) ------------------------------
# The engine already answers "why am I being asked this" and nothing read it.
# SelectData.effect is "the card that is activating the effect currently being
# processed" and SelectData.contextCard is the card an ACTIVATE prompt is about.
# Measured over 4,945 decisions: effect is populated on 1,270 (25.7%) across 11
# distinct cards -- Spikemuth Gym 319, Marnie's Grimmsnarl ex 193, Munkidori 181,
# Poke Pad 120, Buddy-Buddy Poffin 97 -- under TO_HAND 710, ATTACH_FROM 115,
# TO_BENCH 97, DAMAGE_COUNTER 63. contextCard covers the complement: at ACTIVATE
# prompts effect is None on 153/153 while contextCard is present on 153/153.
# Both feed this one block, so the two channels are unified.
#
# THE GAP IT CLOSES: at Poffin's TO_BENCH sub-prompt the decoder gives each
# candidate its identity under a TO_BENCH tag, but nothing says the candidates
# exist BECAUSE of Poffin -- so the filter that produced them ("Basic, <=70 HP")
# is unstated. Identity AND semantics are emitted: identity so distinct trigger
# cards stay separable, semantics so the lesson generalises across the 67 cards
# sharing searches_deck rather than being relearned per card.
#
# ON THE TURN WORD, not the decoder: this is one fact about the state, identical
# across every candidate, so a decoder copy would add the same vector to every
# action word and buy nothing. The turn word is already the global-state token.
#
# NOTE effect/contextCard can be the OPPONENT's card -- _seen_elsewhere applies a
# playerIndex filter for exactly that reason -- so ownership is encoded rather
# than assumed.
EFF_PRESENT      = 0
EFF_IS_MINE      = 1
EFF_IS_THEIRS    = 2
EFF_FROM_CTXCARD = 3    # an ACTIVATE prompt (contextCard) rather than a chain
EFF_CARD_BASE    = 4    # + card_count rows: the triggering card's id
# EFF_STATIC_BASE follows; both widths are derived, never hardcoded -- the stale
# HIST_BASE = 23166 bug is what that rule exists to prevent.
V86_EFFECT_WORD = os.environ.get('V86_EFFECT_WORD', '1') == '1'
# Widths derived from card_count/STATIC_W so a table growth moves them
# automatically instead of silently misaligning the tail (the stale
# HIST_BASE = 23166 lesson).
EFF_STATIC_BASE = EFF_CARD_BASE + card_count
EFFECT_W = EFF_STATIC_BASE + STATIC_W

# --- v86y: PROMPT SHAPE (turn-word tail) --------------------------------------
# SelectData carries four numbers describing the SHAPE of the prompt -- minCount,
# maxCount, remainEnergyCost, remainDamageCounter -- and the encoder read NONE.
#
#   RETREAT. A retreat-cost discard and the promote step after it have no causing
#   CARD, so select.effect is empty and EFF_PRESENT stays silent. Measured:
#   592/592 retreat SWITCH prompts have effect=None, while Boss's Orders / Switch
#   / Giovanni SWITCH prompts all name their card. Without a positive row the two
#   are separable only by an ABSENCE, which a summed bag cannot represent -- the
#   same argument that gave P_EFF_KNOWN its own slot.
#
#   MULTI-PICK. Buddy-Buddy Poffin is ONE prompt with maxCount=2 (measured 571
#   times; it does not ask twice). max/min separate "I may bench 2" from "I may
#   bench 1", which the encoder never stated.
#
# PURE FUNCTION OF THE OBSERVATION -- read straight off obs.select, no engine
# search. That is the property V86_LA_ATTACK failed (3 disagreements in 849
# back-to-back calls) and why this is safe ON while that stays off.
PR_MINCOUNT      = 0    # minCount/4 -- how many I MUST pick
PR_MAXCOUNT      = 1    # maxCount/4 -- how many I MAY pick
PR_MULTI         = 2    # maxCount > 1: this prompt is one step of several
PR_REMAIN_ENERGY = 3    # remainEnergyCost/4 -- unpaid retreat/attack cost
# RESERVED AND NEVER EMITTED. remainDamageCounter measured 0 on 14,902/14,902
# decisions across 25 decks, including all 487 damage-counter prompts. The row
# stays reserved so a future engine build that fills the field does not shift the
# layout, but shipping an emitter for a slot with a measured fire rate of zero is
# exactly what the PS_PRZ_REVEALED lesson (0/1244) says not to do.
PR_REMAIN_DMGCTR = 4
# The EFF_PRESENT COMPLEMENT: a non-MAIN prompt that NO card explains, i.e. the
# engine itself is asking (retreat cost, retreat promote, forced promote).
PR_ENGINE_DRIVEN = 5
PROMPT_W         = 8    # 6,7 spare
V86_PROMPT = os.environ.get('V86_PROMPT', '1') == '1'

# --- v86y: PRIZE-DIFFERENCE (turn-word tail) ----------------------------------
# RESTORES a measured win that v82 removed by request. Rehomed from the deleted
# board word's B_PRZDIFF, this is the only JOINT function of the two prize counts
# -- a sum of two one-hots cannot reconstruct their difference, and when it lived
# in the board word it measured worth more than all four <=1/<=2 threshold flags
# combined. The per-side counts still exist as 7-wide one-hots in each player
# word; nothing has computed their difference since v82.
#
# Independently corroborated this session: the player-word lesion showed prize
# information carries the largest CRITIC dependence of any block measured
# (|dV| 0.326 over 2,141 decisions).
PRZ_DIFF     = 0   # (their_prizes - my_prizes)/6, SIGNED
PRZ_MY_ONE   = 1   # I am one prize from winning
PRZ_OP_ONE   = 2   # THEY are one prize from winning  <- the losing flag
PRZ_CURTAIN  = 3   # v88df: my bench is damage-protected (Flower Curtain)
PRIZE_W      = 4   # slot 3 now PRZ_CURTAIN (V88_DECK_FEATS)


def _add_poke_state(sv, pk, phist=None, eff=None, ready=None, atk_x2=False):
    hp  = getattr(pk, 'hp', None) or 0
    mhp = getattr(pk, 'maxHp', None) or 0
    if mhp:
        sv.add(P_HPFRAC, hp / mhp)
        dmg = max(0, mhp - hp)
        if dmg:
            sv.add(P_DMG, dmg / 300.0)
        if hp * 3 <= mhp:
            sv.add(P_KO, 1)
    if _can_attack(pk, 0): sv.add(P_CAN_ATK, 1)
    if _can_attack(pk, 1): sv.add(P_CAN_ATK_N1, 1)
    if _can_retreat(pk):   sv.add(P_CAN_RETREAT, 1)
    # --- v85 tier 1 -- engine fields only, zero tracker --------------------
    # getattr defaults mean an engine build without these fields degrades to
    # "never fires" instead of crashing mid-game.
    _app = bool(getattr(pk, 'appearThisTurn', False))
    _pre = getattr(pk, 'preEvolution', None) or []
    if _app:
        sv.add(P_APPEARED, 1)
    if _pre:
        sv.add(P_STAGE, min(len(_pre), 2) / 2.0)   # 0 basic, .5 stage1, 1 stage2
    if _app and _pre:
        sv.add(P_EVOLVED_THIS_TURN, 1)
    if _app and not _pre:
        sv.add(P_PLAYED_THIS_TURN, 1)
    # --- v85 tier 2 -- serial-keyed, never slot-keyed ----------------------
    if V85_HIST and phist:
        _f = phist.get(getattr(pk, 'serial', None))
        if _f:
            if 'ability_used'    in _f: sv.add(P_ABILITY_USED, 1)
            if 'moved_to_active' in _f: sv.add(P_MOVED_TO_ACTIVE, 1)
            if 'attacked_last'   in _f: sv.add(P_ATTACKED_LAST_TURN, 1)
            if 'healed'          in _f: sv.add(P_HEALED_THIS_TURN, 1)
    # --- v86x -------------------------------------------------------------
    if eff is not None:
        # v88: 12-tuple. _known is GRADED (1.0 measured/fitted, 0.5 text
        # estimate) rather than boolean -- see _eff_for's docstring. The last
        # five are v88's INBOUND channels (snipe / enemy ability), which are
        # facts about THIS token being threatened, not about what it can do.
        (_known, _dmg, _blank, _leth, _koable, _marg, _max,
         _snipe, _snipe_leth, _abl, _abl_leth, _est) = eff
        if _known:  sv.add(P_EFF_KNOWN, _known)
        if _dmg:    sv.add(P_EFF_DMG, _dmg)
        if _max:    sv.add(P_EFF_MAX, _max)
        if _blank:  sv.add(P_EFF_BLANKED, 1)
        if _leth:   sv.add(P_EFF_LETHAL, 1)
        if _koable: sv.add(P_EFF_KOABLE, 1)
        if _marg:   sv.add(P_EFF_MARGIN, _marg)
        if _snipe:      sv.add(P_IN_SNIPE, _snipe)
        if _snipe_leth: sv.add(P_IN_SNIPE_LETHAL, 1)
        if _abl:        sv.add(P_IN_ABL_DMG, _abl)
        if _abl_leth:   sv.add(P_IN_ABL_KO, 1)
        if _est:        sv.add(P_EFF_EST, 1)
    if ready and getattr(pk, 'serial', None) in ready:
        sv.add(P_ABILITY_READY, 1)
    if atk_x2:
        sv.add(P_ATK_X2, 1)          # v88df, see the module twin
    sv.add_pos(POKE_EXTRA_W)


def add_pokemon(sv, poke, phist=None, target=None, ready=None,
                state=None, owner=None):
    """v86y: `state`/`owner` carry the SEAT this Pokemon is controlled from, so
    _eff_for can build its formula context from the right side. Both default to
    None, which degrades to the flat table floor -- never to a WRONG number."""
    if poke is None:
        sv.add_single(1); sv.add_pos(1 + 3 * card_count + STATIC_W)
        sv.add_pos(ATTACHED_SEM_W)
        sv.add_pos(POKE_EXTRA_W)
    else:
        sv.add_single(0); sv.add_single(poke.hp / 400)
        add_card(sv, poke); add_cards(sv, poke.tools, 1.0); add_cards(sv, poke.energyCards, 0.5)
        _add_static(sv, poke.id)
        _add_attached_semantics(sv, poke)
        _x2 = False
        if V88_DECK_FEATS and state is not None:
            _x2 = (_x2_stadium_in_play(state)
                   and _has_skill_text(card_table.get(poke.id),
                                       'use an attack it has twice'))
        _add_poke_state(sv, poke, phist,
                        _eff_for(poke, target, state, owner), ready, _x2)

def add_player(sv, ps):
    sv.add_single(ps.deckCount / 60); sv.add_single(len(ps.discard) / 60)
    sv.add_single(ps.handCount / 8); sv.add_single(len(ps.bench) / 5)
    sv.add(len(ps.prize), 1); sv.add_pos(7)
    sv.add_single(ps.poisoned); sv.add_single(ps.burned); sv.add_single(ps.asleep)
    sv.add_single(ps.paralyzed); sv.add_single(ps.confused)
    add_cards(sv, ps.discard, 0.25)
    # v83: DISCARD_ANCHOR -- fires every state, floors the discard-pile bag's
    # magnitude so it doesn't go quiet early-game just because little has been
    # discarded yet. See the derivation comment at DISCARD_ANCHOR_W above.
    sv.add_single(DISCARD_ANCHOR_W)

# ---------------------------------------------------------------------------
# v69: BOARD-SCALAR WORD -- F5 + F9 + F10, one word appended at the very end.
# Slot order:  0..7 my bench | 8 my active | 9..16 their bench | 17 their active
BOARD_SLOTS   = 18
B_HPFRAC      = 0                      # F5  hp / maxHp
B_DMG         = B_HPFRAC + BOARD_SLOTS # F9  (maxHp-hp) / 300
B_KO          = B_DMG    + BOARD_SLOTS # F9  hp*3 <= maxHp  ("in KO range")
B_MYPRZ       = B_KO     + BOARD_SLOTS # F10 my prizes one-hot   (7)
B_OPPRZ       = B_MYPRZ  + 7           # F10 their prizes one-hot(7)
B_PRZDIFF     = B_OPPRZ  + 7           # F10 (theirs - mine) / 6
B_MY_ONE      = B_PRZDIFF + 1
B_OP_ONE      = B_MY_ONE  + 1          # THEY need 1 more prize  <- the losing flag
B_MY_TWO      = B_OP_ONE  + 1
B_OP_TWO      = B_MY_TWO  + 1
BOARD_W       = 80                     # padded; 73..79 spare
# v80: add_board_scalars is NO LONGER CALLED -- the whole board word was removed
# from get_encoder_input. B_HPFRAC/B_DMG/B_KO moved onto each Pokemon's own token
# (see _add_poke_state); prize counts already existed in add_player. Kept here so
# older analysis scripts that import these names still resolve.

# v74: cross-turn memory. Layout lives in history_tracker.py so the producer and
# the consumer cannot drift apart -- importing the width from the same module
# that computes the features is the point.
# (inlined above) from history_tracker import HISTORY_W
ENERGY_TYPE_W = 18 * N_ENERGY_TYPES    # v77: 216, appended last

# fix2: one-hot over every SelectContext value, so the encoder can tell "why"
# a NUMBER/YES/NO/etc. prompt is being asked, not just what was answered.
# Derived from the enum's own known max, not hardcoded -- same self-deriving
# style as DECK_TOKEN_BASE below, so a future engine update that grows
# SelectContext raises this automatically instead of going stale silently.
N_CONTEXTS = int(SelectContext.RECOVER_SPECIAL_CONDITION) + 1   # 49

# Slots the trained checkpoints actually use. See the note at get_encoder_input.
HIST_KEEP = (set(range(0, 54)) | set(range(72, 90))
             if os.environ.get('HIST_MASK', '1') != '0' else set(range(HISTORY_W)))


# v80: the energy pair was only ever half-connected. ATTACHED energy by type is
# in ENCODER word 26; what an attack COSTS by type is in the DECODER
# (ATK_ENERGY_OFFSET) and is therefore only ever seen by the policy. The value
# head reads the encoder alone, so it could see five energy sitting on a Pokemon
# and still not know whether that was enough to attack. Measured consequence:
# the critic is at AUC 0.55-0.69 beyond ~8 turns from the end.
#
# These MUST be precomputed rows rather than derived. EmbeddingBag(mode="sum")
# is linear before any nonlinearity, so "attached >= cost" cannot be recovered
# from summing the two quantities -- exactly the argument that gave B_KO its own
# slot rather than leaving it implicit in B_HPFRAC.
#
# EnergyType 0 is COLOURLESS. Measured, not assumed: cardType 5 (Basic Energy)
# spans energyTypes 1..8 and NOTHING provides type 0, yet type 0 accounts for
# 1464 of 2944 attack-cost entries. So types 1..8 must be matched exactly and
# type 0 is payable by any attached energy.
COLOURLESS = 0
_ATK_REQ = {}
for _aid, _a in attack_table.items():
    _h = [0] * N_ENERGY_TYPES
    for _e in (getattr(_a, 'energies', None) or []):
        _e = int(_e)
        if 0 <= _e < N_ENERGY_TYPES:
            _h[_e] += 1
    _ATK_REQ[int(_aid)] = _h


def _energy_hist(pk):
    h = [0] * N_ENERGY_TYPES
    for e in (getattr(pk, 'energies', None) or []):
        e = int(e)
        if 0 <= e < N_ENERGY_TYPES:
            h[e] += 1
    return h


def _can_attack(pk, extra=0):
    """Can pk use ANY of its first two attacks, given `extra` free attachments?

    `extra` is a wildcard: the player chooses what to attach next turn, so it can
    fill a typed shortfall as well as a colourless one.
    """
    cd = card_table.get(getattr(pk, 'id', None))
    if cd is None:
        return False
    att = _energy_hist(pk)
    total = sum(att)
    for aid in (cd.attacks or [])[:2]:
        req = _ATK_REQ.get(int(aid))
        if req is None:
            continue
        # typed costs first; colourless is paid out of whatever is left over
        short = sum(max(0, req[t] - att[t]) for t in range(1, N_ENERGY_TYPES))
        if short > extra:
            continue
        used = sum(min(att[t], req[t]) for t in range(1, N_ENERGY_TYPES))
        if (total - used) + (extra - short) >= req[COLOURLESS]:
            return True
    return False


def _affordable_attacks(pk):
    """Attack ids `pk` can pay for RIGHT NOW, same cost logic as _can_attack:
    typed costs matched exactly, colourless paid from whatever is left over."""
    cd = card_table.get(getattr(pk, 'id', None)) if pk is not None else None
    if cd is None:
        return ()
    att = _energy_hist(pk)
    total = sum(att)
    out = []
    for aid in (cd.attacks or [])[:2]:
        req = _ATK_REQ.get(int(aid))
        if req is None:
            continue
        short = sum(max(0, req[t] - att[t]) for t in range(1, N_ENERGY_TYPES))
        left = total - sum(min(req[t], att[t]) for t in range(1, N_ENERGY_TYPES))
        if short == 0 and left >= req[COLOURLESS]:
            out.append(int(aid))
    return tuple(out)


def _can_retreat(pk):
    cd = card_table.get(getattr(pk, 'id', None))
    if cd is None:
        return False
    return sum(_energy_hist(pk)) >= (cd.retreatCost or 0)


# ======================= v81: DECK TOKEN (depletion + prizes) ================
# Word 21 used to write the STATIC 60-card list the deck was BUILT from. It is
# byte-identical in every state of every game, so for a fixed pilot deck it
# carries zero information -- measured -0.0046 explained variance to the critic,
# i.e. nothing, while holding ~10.6% of layer-0 attention. It now carries what
# is LEFT and what is PRIZED.
#
#   remaining(X) = built(X) - hand - discard - in-play - preEvolution - prizes
#
# This is genuinely NEW information, not a re-encoding of something already
# present: the encoder reads `.preEvolution` zero times and reads prize CONTENTS
# zero times (only len(ps.prize)), so two terms of that subtraction are missing
# and it cannot be closed from any existing word. `obs.select.deck` -- the whole
# remaining deck, card by card, handed over on ~13.6% of decisions -- was also
# never read, because get_encoder_input only ever looked at obs.current.
D_ANCHOR_W   = 6.0                    # constant at offset 0; see the note below
DECK_TOKEN_W = 2 * card_count + 1     # D_ANCHOR | D_REMAIN | D_PRIZED | D_EXACT

# v83: HAND_ANCHOR / DISCARD_ANCHOR -- same D_ANCHOR mechanism, applied to two
# more sum-pooled words that were measured to have the identical problem.
# Confirmed directly on the trained v82 checkpoint (not assumed): encoder
# self-attention on my_hand correlated with actual hand size (0.89x uniform
# at 0-1 cards -> 1.56x at 5-8 cards), and on my_player/opp_player correlated
# with discard-pile length (3.65x uniform at 0-5 discarded -> 4.48x at 16+) --
# both words get quieter and get less attention exactly when they are
# smallest, for a reason unrelated to strategic importance.
#
# Magnitude is NOT copied from D_ANCHOR (6.0) -- that would be badly wrong
# here. Measured raw ||bag|| (pre-anchor) on real games, using v82's ALREADY
# TRAINED rows: hand word ranges ~0.00 (empty) to ~0.41 (full hand); discard-
# only contribution ranges ~0.00 (empty) to ~0.27 (16+ discarded) -- roughly
# 100x smaller than the deck token's measured 8.9-42.3 range. An anchor at
# D_ANCHOR's scale would not put a floor under these words, it would BE
# almost the entire word regardless of actual content. 0.15 sits above the
# near-zero floor for empty hand/discard without swamping the ~0.3-0.4 signal
# a full hand/discard actually carries.
# NOTE: like D_ANCHOR's original 6.0, this is a reasonable starting point
# grounded in a real measurement, NOT a fully re-tuned value. Re-check after
# the first real v83 training run, same caveat the deck token's anchor had.
HAND_ANCHOR_W    = 0.15
DISCARD_ANCHOR_W = 0.15
# DERIVED, not measured-and-hardcoded. The stale `HIST_BASE = 23166` that this
# file still carried into v80 -- pointing into the energy word once the history
# word was deleted -- is exactly what hardcoding a base index costs you. This
# recomputes from the same constants the emit path uses, so it cannot go stale
# silently; _smoke_v81.py asserts it against the real encoder output.
_POKE_W_TOTAL   = 2 + 3 * card_count + STATIC_W + ATTACHED_SEM_W + POKE_EXTRA_W
# v83: +1 each for DISCARD_ANCHOR (add_player) and HAND_ANCHOR (hand word
# below) -- MUST stay in sync with the actual add_single() calls or
# DECK_TOKEN_BASE self-derives to the WRONG absolute row silently.
_PLAYER_W       = 4 + 7 + 5 + card_count + 1
_HAND_W         = card_count + 7 + 12 + (SEM_HI - SEM_LO + 1) + HAND_AGG_W + 1
DECK_TOKEN_BASE = 4 * _POKE_W_TOTAL + 2 * _PLAYER_W + _HAND_W
D_ANCHOR_ROW    = DECK_TOKEN_BASE     # offset 0 of the deck token
#
# WHY THE ANCHOR. Encoder attention is magnitude-driven: the score is dominated
# by x_i^T W_Q^T W_K x_j, which scales with ||x_j||, and PyTorch inits
# in_proj_bias to zero so the per-key salience term does not even exist at init.
# `0.2 + 0.2*remaining` shrinks the bag as the deck empties (measured ||bag||
# 42.3 full -> 8.9 empty), and because softmax is exponential in a score linear
# in ||x_j|| that becomes a ~29x attention collapse -- the token would go silent
# exactly when the deck is thin and depletion is most decisive. A constant at
# offset 0 (no card has id 0, so the row is otherwise unused) puts a floor under
# the magnitude without touching D_REMAIN's 0.20->1.00 per-card contrast. At 6.0
# the token holds a flat ~11.5% of layer-0 attention for the whole game.
# NOTE: 6.0 was tuned against v79-era trained attention. Re-tune after the first
# real v81 BC run.


def _seen_elsewhere(obs, yi):
    """Every card of MINE that is visible somewhere OTHER than the deck.

    Keyed by SERIAL, not by id-count. One physical card can appear in two views
    at once (a Pokemon and its own preEvolution list), and counting ids would
    subtract it twice and drive `remaining` negative.
    """
    ps, out = obs.current.players[yi], {}

    def take(c, shared=False):
        if c is None or getattr(c, 'serial', None) is None:
            return
        if shared:
            # stadium / select.effect / select.contextCard can be the OPPONENT's
            # card. Counting theirs against MY deck was measured at 100% -> 53%
            # accuracy. Pokemon has no playerIndex, which is why only the shared
            # zones take this filter.
            pi = getattr(c, 'playerIndex', None)
            if pi is not None and pi != yi:
                return
        out[c.serial] = c.id

    for c in (ps.hand or []):
        take(c)
    for c in (ps.discard or []):
        take(c)
    for pk in list(ps.active or []) + list(ps.bench or []):
        if pk is None:
            continue          # face-down active in setup -- hidden, like a prize
        take(pk)
        for c in (getattr(pk, 'preEvolution', None) or []):
            take(c)
        for c in (getattr(pk, 'energyCards', None) or []):
            take(c)
        for c in (getattr(pk, 'tools', None) or []):
            take(c)
    for c in (ps.prize or []):
        take(c)               # already-revealed prizes only; face-down are None
    for c in (obs.current.stadium or []):
        take(c, shared=True)
    sel = obs.select
    if sel is not None:
        take(getattr(sel, 'effect', None), shared=True)
        take(getattr(sel, 'contextCard', None), shared=True)
    # select.deck is deliberately NOT counted -- those cards ARE the deck and are
    # already inside deckCount, so counting them would double-subtract.
    return collections.Counter(out.values())


def _compute_deck_state(obs, yi, built, cache):
    """-> (remaining: Counter, prizes: Counter|None, exact: bool)

    Three tiers. The bound is never wrong in an unbounded way: it over-counts by
    PRECISELY the number of face-down cards (594/594 decisions, measured).
    """
    ps = obs.current.players[yi]
    seen = _seen_elsewhere(obs, yi)
    nhid = (sum(1 for c in (ps.prize or []) if c is None)
            + sum(1 for pk in (ps.active or []) if pk is None))
    sel = obs.select
    sd = getattr(sel, 'deck', None) if sel is not None else None

    # TIER A -- mid-search: the engine hands over the entire remaining deck, so
    # the prizes are exactly whatever is left unaccounted for. ~13% of decisions.
    if sd:
        rem = collections.Counter(c.id for c in sd)
        prizes = +collections.Counter(
            {c: built[c] - seen[c] - rem[c] for c in built})
        cache[yi] = (nhid, prizes)
        return rem, prizes, True

    # TIER B -- prizes deduced by an earlier search, none taken since. Prizes do
    # not move once dealt, so the cached multiset stays valid until a prize is
    # TAKEN -- which is what nhid detects. ~66% of decisions.
    ent = cache.get(yi)
    if ent is not None and ent[0] == nhid:
        rem = +collections.Counter(
            {c: built[c] - seen[c] - ent[1][c] for c in built})
        # 3.2% of Tier B decisions miss by exactly -1; root cause unidentified
        # (ruled out: `looking` cards, face-down active). Validate against the
        # engine's own count and fall through to the bound rather than encode a
        # number that is wrong. Costs ~3pp of exact coverage. Keep permanently.
        if sum(rem.values()) == ps.deckCount:
            return rem, ent[1], True

    # TIER C -- no search yet, or a prize was taken since the last one. Upper
    # bound, and NO prize claim: a wrong prize claim is worse than silence,
    # whereas an over-count on `remaining` is still a usable bound.
    return (+collections.Counter({c: built[c] - seen[c] for c in built}),
            None, False)


deck_state = _compute_deck_state        # public name, per the design doc


class DeckTracker:
    """One per SEAT, reset at battle_start -- mirrors HistoryTracker's lifecycle.

    It only LOOKS like HistoryTracker. It stores a single deduced FACT (the prize
    multiset) rather than a window of events; it is rebuilt once per game on the
    first search rather than every turn; it is invalidated when a prize is taken
    rather than at a turn boundary; and it describes the PRESENT (currently
    hidden information) rather than the past.

    Crucially it is NOT required for correctness. With no tracker every decision
    simply falls back to the Tier C bound -- see get_encoder_input.
    """
    def __init__(self):
        self.reset()

    def reset(self):
        self._prize = {}

    def features(self, obs, built):
        return _compute_deck_state(obs, obs.current.yourIndex, built, self._prize)


# ===========================================================================
# v85 TurnMemory -- the tier-2 tracker
# ===========================================================================
def _live(seq):
    """`ps.active` is [None] for several decision points at the start of EVERY
    game (nothing revealed yet), so a bare ps.active[0].serial raises
    AttributeError on step 2 of every match. add_pokemon has always guarded
    this; a tracker that does not will pass every synthetic unit test and die
    on the first real game."""
    return [p for p in (seq or []) if p is not None]


def _active_serial(ps):
    a = _live(getattr(ps, 'active', None))
    return getattr(a[0], 'serial', None) if a else None


def _bench_serials(ps):
    return {s for s in (getattr(p, 'serial', None) for p in _live(getattr(ps, 'bench', None)))
            if s is not None}


class TurnMemory:
    """One per SEAT, created fresh at battle_start -- same lifecycle as
    DeckTracker. Replaces the 191-slot HistoryTracker with 4 per-Pokemon
    booleans and 2 counters.

    Every fact is derived from BOARD SNAPSHOTS or from the COMMITTED action,
    never from the event log. That is deliberate: log field names go stale
    silently -- v78's SWITCH branch never fired (68/68 observed) because
    LogType 8 carries `serialActive`/`serialBench` and not `serial`, and
    nothing errored. A prize count cannot go stale that way.

    Turn boundaries anchor on END/ATTACK, NOT on the turn number. This is
    load-bearing: you are handed decisions DURING the opponent's turn (the
    forced promotion after your Active is Knocked Out is the common case) and
    at those moments `st.turn` is THEIR turn number, so rolling on
    `st.turn != self._turn` fires twice per round -- once mid-their-turn, once
    when your own turn starts. The second roll would measure a prize delta
    over a near-empty window and report ko_last_turn = 0 for a turn in which
    you demonstrably lost a Pokemon, i.e. it would break the feature exactly
    at the prompt the feature exists for.

    KO counts are computed LIVE against the last close's prize snapshot rather
    than stored at close, so the NUMBER of prompts received in a window is
    irrelevant by construction.
    """

    # Accepts the extra positional arg the old HistoryTracker call sites pass
    # (`record_action(obs, act, feats)`, `features(obs, card_table)`) so this is
    # a drop-in at every existing call site -- encode(), play_game(), the h2h
    # harnesses and the extractor all keep working unchanged.

    def __init__(self):
        self.reset()

    def reset(self):
        self._ability_used = set()      # my side only -- cleared each close
        self._moved = set()             # both sides   -- cleared each close
        self._healed = set()            # both sides   -- cleared each close
        self._attacked_this = set()     # my side only -- rolls at close
        self._attacked_last = set()     # my side only -- published
        self._hp = {}                   # serial -> (hp, maxHp) baseline
        self._act_serial = {}           # 'me'/'opp' -> active serial
        self._bench = {}                # 'me'/'opp' -> set of bench serials
        self._prize_snap = None         # (my_remaining, opp_remaining) at close
        self._turn_at_close = None

    # -- KO deduction --------------------------------------------------------
    # `len(ps.prize)` is prizes REMAINING. Knocking out an opponent's Pokemon
    # lets YOU take a prize, so YOUR remaining count drops. Therefore:
    #   my Pokemon KO'd  <=> the OPPONENT's remaining count dropped
    def _ko_counts(self, obs):
        if self._prize_snap is None:
            return 0, 0
        st = obs.current
        yi = st.yourIndex
        me, opp = st.players[yi], st.players[1 - yi]
        snap_me, snap_opp = self._prize_snap
        return (max(0, snap_opp - len(opp.prize)),      # mine were KO'd
                max(0, snap_me - len(me.prize)))        # theirs were KO'd

    def _close_turn(self, obs):
        st = obs.current
        yi = st.yourIndex
        me, opp = st.players[yi], st.players[1 - yi]
        self._attacked_last = self._attacked_this
        self._attacked_this = set()
        self._ability_used = set()
        self._moved = set()
        self._healed = set()
        self._prize_snap = (len(me.prize), len(opp.prize))
        self._turn_at_close = getattr(st, 'turn', None)

    def observe(self, obs):
        st = obs.current
        yi = st.yourIndex
        me, opp = st.players[yi], st.players[1 - yi]
        turn = getattr(st, 'turn', None)

        if self._prize_snap is None:                    # first look of the match
            self._prize_snap = (len(me.prize), len(opp.prize))
            self._turn_at_close = turn
        elif (turn is not None and self._turn_at_close is not None
                and turn - self._turn_at_close >= 3):
            # Safety net for a close we somehow never saw (a game that ends by
            # deck-out mid-prompt, an engine path with no END/ATTACK). Degrades
            # to UNDER-reporting for one turn rather than corrupting state.
            self._close_turn(obs)

        # -- heal: hp UP at CONSTANT maxHp. The maxHp guard is what stops an
        # evolution (which raises both) from reading as a heal.
        for ps_ in (me, opp):
            for pk in _live(getattr(ps_, 'active', None)) + _live(getattr(ps_, 'bench', None)):
                s = getattr(pk, 'serial', None)
                if s is None:
                    continue
                hp = getattr(pk, 'hp', None) or 0
                mhp = getattr(pk, 'maxHp', None) or 0
                prev = self._hp.get(s)
                if prev is not None and mhp == prev[1] and hp > prev[0]:
                    self._healed.add(s)
                self._hp[s] = (hp, mhp)

        # -- moved Bench -> Active.
        # A FORCED promotion after a KO must not read as "moved this turn".
        # Distinguished purely from the board rather than from tracker state:
        # if the previous Active is now on the BENCH it was a switch/retreat; if
        # it left the board entirely it was Knocked Out and the new Active
        # arrived by forced promotion.
        for key, ps_ in (('me', me), ('opp', opp)):
            cur = _active_serial(ps_)
            prev_act = self._act_serial.get(key)
            prev_bench = self._bench.get(key) or set()
            now_bench = _bench_serials(ps_)
            if (cur is not None and prev_act is not None
                    and cur != prev_act and cur in prev_bench
                    and prev_act in now_bench):
                self._moved.add(cur)
            self._act_serial[key] = cur
            self._bench[key] = now_bench

    def record_action(self, obs, action, _feats=None):
        if not action:
            return
        st = obs.current
        yi = st.yourIndex
        ps = st.players[yi]
        sel = getattr(obs, 'select', None)
        opts = (getattr(sel, 'option', None) or []) if sel is not None else []
        closes = False
        for i in action:
            if not isinstance(i, int) or i < 0 or i >= len(opts):
                continue
            o = opts[i]
            t = o.type
            if t == OptionType.ABILITY:
                try:
                    c = get_card(obs, o.area, o.index, yi)
                except Exception:
                    c = None
                s = getattr(c, 'serial', None)
                if s is not None:
                    self._ability_used.add(s)
            elif t == OptionType.ATTACK:
                s = _active_serial(ps)
                if s is not None:
                    self._attacked_this.add(s)
                closes = True
            elif t == OptionType.END:
                closes = True
        if closes:
            self._close_turn(obs)

    def features(self, obs, _card_table=None):
        ko_mine, ko_theirs = self._ko_counts(obs)
        st = obs.current
        yi = st.yourIndex
        me = st.players[yi]
        # ability_used / attacked_last are MY-side only: board diffing recovers
        # STATE, not ACTIONS, and "used an ability" leaves no reliable board
        # trace. An opponent Pokemon simply has no entry, so those rows never
        # fire for it -- absence of a claim, never assertion of a false one.
        mine = {s for s in (getattr(p, 'serial', None)
                            for p in _live(getattr(me, 'active', None))
                                   + _live(getattr(me, 'bench', None)))
                if s is not None}
        poke = {}
        def mark(serials, key, restrict=None):
            for s in serials:
                if restrict is not None and s not in restrict:
                    continue
                poke.setdefault(s, set()).add(key)
        mark(self._ability_used,  'ability_used',    mine)
        mark(self._attacked_last, 'attacked_last',   mine)
        mark(self._moved,         'moved_to_active')
        mark(self._healed,        'healed')
        return {'poke': poke,
                'ko_last_turn': {'mine': ko_mine, 'theirs': ko_theirs}}


def add_board_scalars(sv, st, yi):
    """F5 + F9 + F10, emitted last in get_encoder_input."""
    def slots(ps):
        out = [ps.bench[j] if j < len(ps.bench) else None for j in range(8)]
        out.append(ps.active[0] if len(ps.active) > 0 else None)
        return out
    me_ps, op_ps = st.players[yi], st.players[1 - yi]
    for i, pk in enumerate(slots(me_ps) + slots(op_ps)):
        if pk is None:
            continue
        hp = getattr(pk, "hp", None) or 0
        mhp = getattr(pk, "maxHp", None) or 0
        if not mhp:
            continue
        # F5: hp/400 alone cannot separate 10/70 (one counter from death) from
        # 10/330 (a scratch). Measured before: max-HP swing ratio 1.04x.
        sv.add(B_HPFRAC + i, hp / mhp)
        dmg = max(0, mhp - hp)
        if dmg:
            # F9: damage as its OWN quantity. Before, damage existed only as
            # "less hp", so damage on the opponent read as "weak target" and
            # never as "ammunition for their ability".
            sv.add(B_DMG + i, dmg / 300.0)
        if hp * 3 <= mhp:
            sv.add(B_KO + i, 1)
    # F10: the win condition, in its own word instead of one term summed with the
    # discard-pile histogram in add_player. Measured before: V=+1.19 at 5 prizes
    # to 2 down.
    mp, op = len(me_ps.prize), len(op_ps.prize)
    if 0 <= mp <= 6: sv.add(B_MYPRZ + mp, 1)
    if 0 <= op <= 6: sv.add(B_OPPRZ + op, 1)
    sv.add(B_PRZDIFF, (op - mp) / 6.0)     # > 0 = I am ahead
    if mp <= 1: sv.add(B_MY_ONE, 1)
    if op <= 1: sv.add(B_OP_ONE, 1)
    if mp <= 2: sv.add(B_MY_TWO, 1)
    if op <= 2: sv.add(B_OP_TWO, 1)
    sv.add_pos(BOARD_W)


def get_encoder_input(obs, your_deck, hist=None, deck_state=None):
    your_index = obs.current.yourIndex
    state = obs.current
    sv = SparseVector()
    # v85: serial-keyed tier-2 flags. `hist` used to be the v79 HistoryTracker
    # dict, accepted and ignored since v80; it now carries TurnMemory's output
    # ({'poke': {serial: {flags}}, 'ko_last_turn': {'mine': n, 'theirs': n}}).
    # An empty/absent dict simply means every tier-2 row stays silent -- tier 1
    # is unaffected, so a caller that forgets to thread a tracker degrades to
    # "no history claims" rather than to WRONG history claims.
    _ph = (hist or {}).get('poke') or {}
    # v86eff: the effective-damage target for a Pokemon is the Active of the
    # player it OPPOSES. `i` is 0 for my side and 1 for theirs (i ^ your_index
    # resolves to my index at i=0 for either seat), so my tokens get scored
    # against their Active and theirs against mine -- one definition, and the
    # threat side falls out for free.
    def _act_of(pi):
        _p = state.players[pi]
        return _p.active[0] if (_p.active and len(_p.active) > 0
                                and _p.active[0] is not None) else None
    _my_act, _op_act = _act_of(your_index), _act_of(1 - your_index)
    # v86x P_ABILITY_READY: which of MY Pokemon the engine is currently offering
    # an ABILITY for. Read off the option list, so no condition table can go
    # stale. Stadium-sourced ABILITY options (measured 396 of 628) match no
    # Pokemon serial and simply set nothing.
    _ready = set()
    if obs.select is not None:
        for _o in (obs.select.option or []):
            if _o.type == OptionType.ABILITY:
                try:
                    _c = get_card(obs, _o.area, _o.index, your_index)
                except Exception:
                    _c = None
                _sr = getattr(_c, 'serial', None) if _c is not None else None
                if _sr is not None:
                    _ready.add(_sr)
    for i in range(2):
        ps = state.players[i ^ your_index]
        _tgt = _op_act if i == 0 else _my_act
        for j in range(8):
            sv.word_start(); pos = sv.pos
            if j < len(ps.bench): add_pokemon(sv, ps.bench[j], _ph, _tgt, _ready if i == 0 else None,
                                              state, i ^ your_index)
            else: add_pokemon(sv, None)
            if j != 7: sv.pos = pos
    for i in range(2):
        ps = state.players[i ^ your_index]
        _tgt = _op_act if i == 0 else _my_act
        sv.word_start()
        if 0 < len(ps.active): add_pokemon(sv, ps.active[0], _ph, _tgt, _ready if i == 0 else None,
                                           state, i ^ your_index)
        else: add_pokemon(sv, None)
    for i in range(2):
        ps = state.players[i ^ your_index]
        sv.word_start(); add_player(sv, ps)
    sv.word_start(); add_hand_cards(sv, state.players[your_index].hand, 0.25)
    add_hand_semantics(sv, state.players[your_index].hand, 0.25)   # v72
    add_hand_aggregate(sv, state.players[your_index].hand)          # v73
    # v83: HAND_ANCHOR -- fires every state, floors the hand word's magnitude
    # so it doesn't go quiet just because few cards happen to be in hand right
    # now. See the derivation comment at HAND_ANCHOR_W above.
    sv.add_single(HAND_ANCHOR_W)
    # --- v81 DECK TOKEN (was: the static built decklist) --------------------
    # `deck_state=None` recomputes Tier A/C inline with a throwaway cache. That
    # is deliberately NOT a fallback to the old constant word: a caller that
    # forgets to thread the tracker then gets a WEAKER encoding (it loses Tier
    # B's cached prize deduction, so exact coverage drops ~79% -> ~34%), never a
    # DIFFERENT one. Silent train/play divergence is the failure mode this
    # codebase has already paid for twice.
    sv.word_start()
    _built = collections.Counter(your_deck)
    if deck_state is None:
        deck_state = _compute_deck_state(obs, your_index, _built, {})
    _rem, _prz, _exact = deck_state
    sv.add(0, D_ANCHOR_W)                                     # D_ANCHOR
    # Iterate _built, NEVER _rem: Counter subtraction drops non-positive entries,
    # so iterating the remainder would silently omit exactly the EXHAUSTED cards
    # -- the single most important state this feature exists to express. The 0.2
    # offset exists for the same reason: SparseVector.add skips 0.0, so a raw
    # count of 0 would write nothing and "0 copies left" would be
    # indistinguishable from "not in my deck". 0 left reads 0.20, 4 left 1.00.
    # Iterating _built also keeps the SUPPORT equal to the built decklist, so
    # deck identity survives for crossplay where each model pilots its own list.
    for _cid in _built:
        sv.add(_cid, 0.2 + 0.2 * _rem.get(_cid, 0))           # D_REMAIN
    sv.add_pos(card_count)
    # D_PRIZED refuses to guess -- all-zeros means "prizes not yet deduced",
    # which is a DIFFERENT statement from 0.20 = "deduced, this card is not
    # prized". D_REMAIN degrades gracefully; D_PRIZED stays silent or is exact.
    if _prz is not None:
        for _cid in _built:
            sv.add(_cid, 0.2 + 0.2 * _prz.get(_cid, 0))       # D_PRIZED
    sv.add_pos(card_count)
    sv.add_single(1.0 if _exact else 0.0)                     # D_EXACT
    # --- v72 STADIUM FILL ---
    # Was: card id only. A Stadium reached the model as a single number, so what
    # it DOES had to be inferred from the id alone. 26 Stadiums, 283,633 deck-
    # appearances, and 21 of their 31 slots are used by exactly ONE Stadium --
    # so the id embedding has to carry almost all of it, and the rare ones get
    # nearly no gradient.
    #
    # Expect a modest gain here, not a large one: Spikemuth Gym, Battle Cage and
    # Nighttime Mine are 65% of all Stadium play and their ids are already well
    # trained. The win is the tail and generalisation to unseen Stadiums.
    #
    # NOTE what this still cannot express: a Stadium is GLOBAL, so the same card
    # helps or hurts depending on the board. Nighttime Mine ("Tera attacks cost
    # more") is a penalty if you play Tera and a gift if your opponent does.
    # That is a function of card x board and cannot be a static feature.
    sv.word_start(); add_cards(sv, state.stadium, 1.0)
    if state.stadium is not None and len(state.stadium) > 0:
        _st = state.stadium[0]
        for _off, _val in STATIC_FEATS.get(_st.id, ()):
            sv.add(_off, _val)
        # v86eff: WHOSE stadium. Measured 89.3% of decisions have one in play and
        # 62.0% are mine, so both rows carry real signal rather than sitting dead.
        _spi = getattr(_st, 'playerIndex', None)
        if _spi is not None:
            sv.add(ST_IS_MINE if _spi == your_index else ST_IS_THEIRS, 1)
        sv.add_pos(STATIC_W)
    else:
        sv.add_pos(STATIC_W)
    # --- F6: turn info + the five per-turn resource flags ---
    # The CRITIC is why these exist. `value` is computed from the encoder alone and
    # never sees the decoder menu, so anything that lives only in the action list is
    # invisible to it: V(s) could not separate early-in-turn from late-in-turn
    # resource state. That error is correlated with position WITHIN the turn, so it
    # does not average out -- it propagates through GAE. The policy does not need
    # them (a spent Supporter simply has no action word).
    # Appended to the LAST word, so no pre-existing index moves.
    sv.word_start(); sv.add_single(1); sv.add_single(state.turn / 10)
    sv.add_single(state.firstPlayer == your_index)
    sv.add_single(state.supporterPlayed)
    sv.add_single(state.energyAttached)
    sv.add_single(state.stadiumPlayed)
    sv.add_single(state.retreated)
    # /10 clipped at 40, NOT /20 clipped at 20: random rollouts peak near 19 but BC
    # play reaches 24, so a clip of 20 would fire and flatten the tail for any
    # policy stronger than random.
    sv.add_single(min(state.turnActionCount, 40) / 10)
    # v82: prize-difference (the v81 addition at this offset) REMOVED by request.
    # NOTE this reverts a measured win: rehomed from the deleted board word's
    # B_PRZDIFF, it was the only JOINT function of both prize counts (a sum of
    # two one-hots cannot reconstruct their difference) and measured worth more
    # than all four <=1/<=2 threshold flags combined when it lived there. The
    # raw per-side counts still exist as 7-wide one-hots in each player word,
    # but nothing computes their difference anywhere in v82's encoder.
    #
    # fix2: WHICH of the 49 possible prompts is being asked right now.
    # obs.select.context is never read anywhere on the encoder side elsewhere
    # in this file -- CARD gets its own decoder row block per context, but
    # NUMBER/YES/NO/END/SPECIAL_CONDITION do not, so e.g. "draw 3" and "remove
    # 3 damage counters" write an IDENTICAL decoder vector. EmbeddingBag(sum)
    # is linear, so this cannot be derived from anything else already present
    # -- it needs its own slot, same argument that gave P_CAN_ATK/B_KO theirs.
    # One-hot, appended after the 8 turn scalars above (pos is already at 8
    # after 8 add_single calls, so add(int(context)) lands exactly at 8+context
    # without needing a separate base constant).
    if obs.select is not None and obs.select.context is not None:
        sv.add(int(obs.select.context), 1)
    sv.add_pos(N_CONTEXTS)
    # v85 KO_LAST_TURN tail (see KO_LAST_TURN_W). Lives on the turn word rather
    # than on a Pokemon token because the Pokemon it describes has already left
    # the board. Gated on V85_HIST with the rest of tier 2 -- the row addresses
    # are reserved either way, so the flag never moves a single index.
    if V85_HIST:
        _ko = (hist or {}).get('ko_last_turn') or {}
        _km = min(int(_ko.get('mine', 0) or 0), 3) / 3.0
        _kt = min(int(_ko.get('theirs', 0) or 0), 3) / 3.0
        if _km: sv.add(0, _km)
        if _kt: sv.add(1, _kt)
    sv.add_pos(KO_LAST_TURN_W)
    # --- v86x EFFECT block (see the note at EFF_PRESENT) --------------------
    # v86y: _fx is resolved OUTSIDE the gate -- PR_ENGINE_DRIVEN is DEFINED as
    # the complement of this exact test, so it must see the same answer whether
    # V86_EFFECT_WORD is on or off. Hoisting a pure field read cannot change the
    # EFFECT block's own output.
    _fx, _from_ctx = None, False
    if obs.select is not None:
        _fx = getattr(obs.select, 'effect', None)
        if _fx is None:
            _fx = getattr(obs.select, 'contextCard', None)
            _from_ctx = _fx is not None
    if V86_EFFECT_WORD:
        if _fx is not None:
            sv.add(EFF_PRESENT, 1)
            if _from_ctx:
                sv.add(EFF_FROM_CTXCARD, 1)
            _fpi = getattr(_fx, 'playerIndex', None)
            if _fpi is not None:
                sv.add(EFF_IS_MINE if _fpi == your_index else EFF_IS_THEIRS, 1)
            _fid = getattr(_fx, 'id', None)
            if _fid is not None and 0 <= _fid < card_count:
                sv.add(EFF_CARD_BASE + _fid, 1)
                for _off, _val in STATIC_FEATS.get(_fid, ()):
                    sv.add(EFF_STATIC_BASE + _off, _val)
    sv.add_pos(EFFECT_W)
    # --- v86y PROMPT block (see the note at PR_MINCOUNT) --------------------
    if V86_PROMPT and obs.select is not None:
        _sel = obs.select
        _pmn = int(getattr(_sel, 'minCount', 0) or 0)
        _pmx = int(getattr(_sel, 'maxCount', 0) or 0)
        _pre = int(getattr(_sel, 'remainEnergyCost', 0) or 0)
        if _pmn: sv.add(PR_MINCOUNT, min(_pmn, 4) / 4.0)
        if _pmx: sv.add(PR_MAXCOUNT, min(_pmx, 4) / 4.0)
        if _pmx > 1: sv.add(PR_MULTI, 1)
        if _pre: sv.add(PR_REMAIN_ENERGY, min(_pre, 4) / 4.0)
        # PR_REMAIN_DMGCTR deliberately not emitted -- measured 0/14,902.
        if _sel.context is not None and int(_sel.context) != int(SelectContext.MAIN) \
                and _fx is None:
            sv.add(PR_ENGINE_DRIVEN, 1)
    sv.add_pos(PROMPT_W)
    # --- v86y PRIZE-DIFFERENCE (see the note at PRZ_DIFF) -------------------
    _mp = len(state.players[your_index].prize)
    _op = len(state.players[1 - your_index].prize)
    if _op != _mp: sv.add(PRZ_DIFF, (_op - _mp) / 6.0)
    if _mp == 1:   sv.add(PRZ_MY_ONE, 1)
    if V88_DECK_FEATS and _curtain_up(state.players[your_index]):
        sv.add(PRZ_CURTAIN, 1)       # v88df, see the module twin
    if _op == 1:   sv.add(PRZ_OP_ONE, 1)
    sv.add_pos(PRIZE_W)
    # --- v80: BOARD WORD REMOVED -------------------------------------------
    # It was the top attention target, but every part of it now lives somewhere
    # better: HPFRAC/DMG/KO on each Pokemon's own token (_add_poke_state), prize
    # counts already in add_player. Removing the token frees the 80 rows AND the
    # sequence position, so the remaining words shift down by BOARD_W.
    #
    # --- v80: HISTORY WORD REMOVED -----------------------------------------
    # Measured: deleting the history word took v79 from 1.8% to 57.5% vs v75.
    # Previously ablated by pinning its rows at zero (BC_NO_HIST), which left a
    # zero-vector token still occupying a sequence position. It is now gone
    # structurally, so BC_NO_HIST is neither needed nor meaningful here.
    # `hist` is still accepted and ignored, so existing callers do not break.
    # --- v77 ENERGY-TYPE WORD ------------------------------------------------
    # poke.energies is the EnergyType list actually attached. The encoder only
    # ever saw energyCards (card ids), so an attack's type requirement had to be
    # matched against ids the model had to memorise. 18 positions x 12 types,
    # value = count/5 so five of a type reads 1.0.
    #
    # APPENDED LAST, after history, so every existing word keeps its index base.
    # encoder_size (27000) had 3697 spare rows, so encoder_bag.weight does NOT
    # change shape and a BC checkpoint still loads.
    sv.word_start()
    for base_i, ps in ((0, state.players[your_index]),
                       (9, state.players[1 - your_index])):
        slots = [ps.bench[j] if j < len(ps.bench) else None for j in range(8)]
        slots.append(ps.active[0] if len(ps.active) > 0 else None)
        for j, pk in enumerate(slots):
            if pk is None:
                continue
            for e in (getattr(pk, 'energies', None) or []):
                if 0 <= int(e) < N_ENERGY_TYPES:
                    sv.add((base_i + j) * N_ENERGY_TYPES + int(e), 0.2)
    sv.add_pos(ENERGY_TYPE_W)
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

class _WordRecorder:
    __slots__ = ("writes",)
    def __init__(self): self.writes = []
    def add(self, index, value):
        value = float(value)
        if value != 0.0: self.writes.append((index, value))

# Enumerate legal selections. FIX #2/#3: the old version generated only the
# first 64 EXACTLY-maxCount-sized index combinations -- so (a) any decision with
# >64 legal combinations was silently truncated, and (b) when minCount<maxCount
# the smaller-size selections (and the empty/"pass" selection when minCount==0)
# were never enumerated at all, forcing the model to always pick the maximum.
# Now: every size from minCount..maxCount, up to ENUM_CAP raw combinations.
# get_decoder_input_new dedups functionally-identical combos afterward, so the
# cap is only reached on genuinely huge mid-range subset picks (unobserved in
# real play; realistic keep/discard-small decisions are fully covered).
ENUM_CAP = int(os.environ.get("ENUM_CAP", 1024))
def enumerate_actions(obs):
    n = len(obs.select.option)
    maxc = min(int(obs.select.maxCount), n)
    minc = getattr(obs.select, "minCount", None)
    minc = maxc if minc is None else max(0, min(int(minc), maxc))
    actions = []
    for size in range(minc, maxc + 1):
        if size == 0:
            actions.append([])
        else:
            for combo in itertools.combinations(range(n), size):
                actions.append(list(combo))
                if len(actions) >= ENUM_CAP:
                    return actions
        if len(actions) >= ENUM_CAP:
            return actions
    return actions

# ---- v86la: engine lookahead helpers ----
def _la_determinize(obs, yi, deck):
    """Hidden-zone prediction for search_begin.

    SORTED, NEVER SHUFFLED. This must be a PURE FUNCTION of (observation, deck)
    or extraction and play compute different features for the same decision with
    nothing raising -- the 5%-instead-of-53% failure this file documents at
    reinforce_agent. Verified pure: 327/327 lookaheads bit-identical across 3
    repeats on the same observation.

    ONE deck is used for BOTH sides on purpose. The real opponent list is known
    during self-play and unknown during BC extraction; threading it where it
    happens to be available would make the two disagree. The opponent's deck
    contents cannot change how much damage MY attack deals anyway -- resolution
    stops at the attack -- so the guess is inert here and consistency wins.
    """
    st = obs.current
    me, opp = st.players[yi], st.players[1 - yi]
    seen = collections.Counter()
    for c in list(me.hand or []) + list(me.discard or []):
        seen[c.id] += 1
    for pk in list(me.active or []) + list(me.bench or []):
        if pk is None:
            continue
        seen[pk.id] += 1
        for c in (list(getattr(pk, 'energyCards', None) or [])
                  + list(getattr(pk, 'tools', None) or [])
                  + list(getattr(pk, 'preEvolution', None) or [])):
            seen[c.id] += 1
    pool = sorted((collections.Counter(deck) - seen).elements())
    need = me.deckCount + len(me.prize)
    while len(pool) < need:
        pool.append(deck[0])
    opool = sorted(deck)
    oneed = opp.deckCount + len(opp.prize) + opp.handCount
    while len(opool) < oneed:
        opool.append(deck[0])
    oactive = []
    if len(opp.active) > 0 and opp.active[0] is None:
        oactive = [next(c for c in deck
                        if card_table[c].cardType == 0 and card_table[c].basic)]
    return (pool[:me.deckCount], pool[me.deckCount:need], opool[:opp.deckCount],
            opool[opp.deckCount:opp.deckCount + len(opp.prize)],
            opool[opp.deckCount + len(opp.prize):oneed], oactive)


def _la_hp_of(state, ser):
    for p in state.players:
        for pk in (list(p.active or []) + list(p.bench or [])):
            if pk is not None and getattr(pk, 'serial', None) == ser:
                return getattr(pk, 'hp', 0) or 0
    return None


def _la_resolve(root_id, opt_idx, tser, hp0, bench_before=None,
                turn0=None, side=None):
    """Step ONE option from the root and drive to a FIXED terminus.
    -> (active_delta, ko, bench_delta) or (None, False, 0) if it never settled.

    THE TERMINUS IS THE POINT, and getting it wrong is what made this block
    unusable. The first version returned as soon as the target's HP moved. That
    made the two branches stop at DIFFERENT moments: the attack branch returned
    the instant damage landed (before Pokemon Checkup), while the END baseline
    branch had no damage to trigger on and kept driving until Checkup produced
    one. Subtracting readings taken at different times is meaningless, and it
    showed up as 3 disagreements in 849 identical back-to-back calls -- always
    the Checkup 10, always flipping LA_RAW_DMG against LA_BLANKED.
    ("Stop before Checkup instead" is not available: measured, the FIRST
    observation after an attack is already turn+1 with yourIndex flipped, so no
    intermediate state exists to read.)

    Both branches now drive to the same place -- the opponent's turn -- and
    accumulate the MAXIMUM delta seen. Checkup is therefore inside both readings
    and cancels exactly in raw - bg, instead of landing in one and not the other.
    """
    try:
        s = search_step(root_id, [opt_idx])
    except Exception:
        return None, False, 0
    steps, settled = 1, False
    adelta, ko, bdelta = 0, False, 0
    while steps < 12:
        cur = s.observation.current
        h = _la_hp_of(cur, tser)
        if h is None:                       # left the board -> KO
            adelta, ko = hp0, True
        elif hp0 - h > adelta:
            adelta = hp0 - h
            ko = ko or (h == 0)
        if bench_before:
            seen = {}
            for p in cur.players:
                for pk in (list(p.active or []) + list(p.bench or [])):
                    if pk is not None and getattr(pk, 'serial', None) in bench_before:
                        seen[pk.serial] = getattr(pk, 'hp', 0) or 0
            bdelta = max(bdelta, sum(bench_before[k] - seen.get(k, bench_before[k])
                                     for k in bench_before))
        # FIXED TERMINUS: my turn is over. Identical rule for both branches, so
        # end-of-turn effects sit inside both and cancel in the subtraction.
        if turn0 is not None and side is not None:
            _t = int(getattr(cur, 'turn', turn0) or turn0)
            if _t != turn0 or cur.yourIndex != side:
                settled = True
                break
        sel = s.observation.select
        if cur.result >= 0 or sel is None or int(sel.context) == int(SelectContext.MAIN):
            settled = True
            break
        k = len(sel.option)
        mx = min(int(sel.maxCount), k)
        mn = getattr(sel, 'minCount', None)
        mn = mx if mn is None else max(0, min(int(mn), mx))
        _best = None
        if (bench_before and mx == 1 and k > 1
                and int(sel.context) == int(SelectContext.DAMAGE)):
            for _c in range(min(k, 6)):
                try:
                    _s2 = search_step(s.searchId, [_c])
                except Exception:
                    continue
                _cur2 = _s2.observation.current
                _seen = {}
                for _p in _cur2.players:
                    for _pk in (list(_p.active or []) + list(_p.bench or [])):
                        if _pk is not None and getattr(_pk, 'serial', None) in bench_before:
                            _seen[_pk.serial] = getattr(_pk, 'hp', 0) or 0
                _d = sum(bench_before[x] - _seen.get(x, bench_before[x]) for x in bench_before)
                if _best is None or _d > _best[0]:
                    _best = (_d, _s2)
        if _best is not None:
            bdelta = max(bdelta, _best[0])
            s = _best[1]
        else:
            try:
                s = search_step(s.searchId, list(range(mn)) if mn else ([0] if mx else []))
            except Exception:
                break
        steps += 1
    if not settled:
        return None, False, 0
    return adelta, ko, bdelta


def _la_board(state, yi):
    """Board summary as PER-SERIAL hp maps, not totals.

    Totals are wrong across a KO. dmg(opp) summed (maxHp - hp) over the Pokemon
    ON THE BOARD, so a KO'd Pokemon takes its accumulated damage OUT of the sum:
    the delta shrinks -- or goes negative -- exactly when the move was most
    effective. The same bug mirrored on my side, where one of my damaged Pokemon
    dying made my total drop and read as HEALING.

    Per-serial deltas fix both: a Pokemon that left the board is scored as having
    taken its remaining hp (damage), and is never credited as healed.

    Indexed by ABSOLUTE player index, not yourIndex: an ability does not pass the
    turn, but a sub-prompt observation can still be handed to the other seat, and
    reading yourIndex would silently swap 'mine' and 'theirs' mid-chain.
    """
    me, opp = state.players[yi], state.players[1 - yi]

    def hpmap(ps):
        out = {}
        for pk in (list(ps.active or []) + list(ps.bench or [])):
            if pk is not None and getattr(pk, 'serial', None) is not None:
                out[pk.serial] = getattr(pk, 'hp', 0) or 0
        return out

    def n_energy(ps):
        return sum(len(getattr(pk, 'energyCards', None) or [])
                   for pk in (list(ps.active or []) + list(ps.bench or []))
                   if pk is not None)

    _oa = (opp.active[0] if (opp.active and len(opp.active) > 0
                             and opp.active[0] is not None) else None)
    return (me.handCount, me.deckCount, len(me.bench or []),
            hpmap(me), hpmap(opp), getattr(_oa, 'serial', None), opp.handCount,
            n_energy(me))


def _la_followup(sel, mn, mx, k):
    """Which follow-up to take while resolving a lookahead chain.

    "Take minCount" systematically UNDER-reports anything that gains. Measured on
    Punk Up: ATTACH_TO comes back minCount=0 maxCount=5, the old rule fell
    through to a single option, and the lookahead reported 1 energy when taking
    the maximum got 5 on 18 of 28 resolutions. Reporting a fifth of a card's
    effect is not a conservative estimate, it is a wrong one.

    So on GAIN prompts take as many as allowed, and on count prompts take the
    largest number offered; everywhere else keep the old minimum behaviour, which
    is the safe direction for discards and returns.

    This is a heuristic follow-up policy, NOT an optimum -- the real player picks
    targets, and the per-candidate truth is what the sub-prompt lookaheads carry.
    The contexts are listed explicitly rather than inferred so a wrong one is a
    visible line to argue with, not buried behaviour.
    """
    ctx = int(sel.context)
    opts = sel.option or []
    # count prompts: pick the largest number on offer, by VALUE not by index
    if opts and all(o.type == OptionType.NUMBER for o in opts):
        if ctx in _LA_GAIN_CTX:
            best = max(range(len(opts)), key=lambda i: (opts[i].number or 0))
            return [best]
    if ctx in _LA_GAIN_CTX and mx > 0:
        return list(range(mx))
    return list(range(mn)) if mn else ([0] if mx else [])


def _emit_ability_lookahead(target, obs, opt_idx, yi, deck):
    """What this ABILITY (or damage-counter sub-choice) actually does to the board.

    Counted, never raised -- same discipline as the attack block.
    """
    try:
        before = _la_board(obs.current, yi)
        root = search_begin(obs, *_la_determinize(obs, yi, deck))
        try:
            s = search_step(root.searchId, [opt_idx])
            steps, settled = 1, False
            while steps < 12:
                cur = s.observation.current
                sel = s.observation.select
                if cur.result >= 0 or sel is None or int(sel.context) == int(SelectContext.MAIN):
                    settled = True
                    break
                k = len(sel.option)
                mx = min(int(sel.maxCount), k)
                mn = getattr(sel, 'minCount', None)
                mn = mx if mn is None else max(0, min(int(mn), mx))
                try:
                    s = search_step(s.searchId, _la_followup(sel, mn, mx, k))
                except Exception:
                    break
                steps += 1
            after = _la_board(s.observation.current, yi) if settled else None
        finally:
            search_end()
        if after is None:
            _TRUNC["ab_unresolved"] += 1
            return
        d_hand = after[0] - before[0]
        d_deck = before[1] - after[1]
        d_bench = after[2] - before[2]
        # PER-SERIAL, KO-safe. A Pokemon that left the board counts as having
        # taken its remaining hp, and is never credited as healed.
        _mb, _ma = before[3], after[3]
        _tb, _ta = before[4], after[4]
        d_mine = sum(max(0, _ma[k] - _mb[k]) for k in _mb if k in _ma)   # healed (hp up)
        d_their = sum(max(0, v - _ta.get(k, 0)) for k, v in _tb.items())  # damage
        d_ko = sum(1 for k in _tb if k not in _ta)
        d_sw = 1 if (before[5] is not None and after[5] is not None
                     and before[5] != after[5]) else 0
        d_ohand = before[6] - after[6]
        d_energy = after[7] - before[7]
        target.add(ABILITY_LA_OFFSET + AB_OK, 1)
        if not any((d_hand, d_deck, d_bench, d_mine, d_their, d_ko, d_sw,
                    d_ohand, d_energy)):
            target.add(ABILITY_LA_OFFSET + AB_NOOP, 1)
            _TRUNC["ab_noop"] += 1
        if d_their > 0: target.add(ABILITY_LA_OFFSET + AB_DMG_THEIR, d_their / 300.0)
        if d_mine > 0:  target.add(ABILITY_LA_OFFSET + AB_HEAL_MINE, d_mine / 300.0)
        if d_hand:      target.add(ABILITY_LA_OFFSET + AB_DRAW, d_hand / 5.0)
        if d_bench:     target.add(ABILITY_LA_OFFSET + AB_BENCH, d_bench / 5.0)
        if d_deck:      target.add(ABILITY_LA_OFFSET + AB_DECK, d_deck / 10.0)
        if d_ko > 0:    target.add(ABILITY_LA_OFFSET + AB_KO_THEIRS, 1)
        if d_sw:        target.add(ABILITY_LA_OFFSET + AB_SWITCH_THEIRS, 1)
        if d_ohand:     target.add(ABILITY_LA_OFFSET + AB_OPP_HAND, d_ohand / 5.0)
        if d_energy > 0: target.add(ABILITY_LA_OFFSET + AB_MY_ENERGY, d_energy / 5.0)
        _TRUNC["ab_ok"] += 1
    except Exception:
        _TRUNC["ab_err"] += 1


def _emit_attack_lookahead(target, obs, opt_idx, yi, deck):
    """Resolve THIS attack candidate and write what it really does.

    RAW and BACKGROUND are emitted SEPARATELY rather than pre-subtracted. The
    subtraction is a heuristic and it demonstrably misfires: harvesting it across
    boards produced Binacle/Scratch reading 0 against Munkidori while the same
    attack cleanly deals 30 to five other defenders. Emitting both facts lets the
    FFN take the difference itself (linear over two independent rows) while
    LA_BLANKED still precomputes the one conjunction that matters -- so if the
    arithmetic is wrong on some board the model still has the raw numbers.

    Counted, never raised: a failed probe must not kill a 2000-game round, but a
    persistent failure must not be invisible either -- same discipline as
    _TRUNC["record_action_err"].
    """
    try:
        st = obs.current
        opp = st.players[1 - yi]
        if not (opp.active and opp.active[0] is not None):
            return
        tser = getattr(opp.active[0], 'serial', None)
        hp0 = getattr(opp.active[0], 'hp', 0) or 0
        if tser is None or not hp0:
            return
        aid = obs.select.option[opt_idx].attackId
        _a = attack_table.get(aid)
        base = _a.damage if (_a is not None and isinstance(_a.damage, (int, float))) else 0
        base = base or 0
        # Their BENCH, for LA_BENCH_DMG. Shadow Bullet's "also does 30 damage to
        # 1 of your opponent's Benched Pokemon" is real damage the decoder never
        # saw: it is tagged in attack_semantics (bench_damage_amount 0.3), and
        # that table measures INERT -- ablating all 1,021 tagged attacks flips
        # 0/173 attack decisions. So the 30 reached the model only through a
        # channel it does not use.
        _bench_before = {p.serial: (getattr(p, 'hp', 0) or 0)
                         for p in (opp.bench or [])
                         if p is not None and getattr(p, 'serial', None) is not None}
        root = search_begin(obs, *_la_determinize(obs, yi, deck))
        try:
            _t0 = int(getattr(st, 'turn', 0) or 0)
            raw, ko, braw = _la_resolve(root.searchId, opt_idx, tser, hp0,
                                        _bench_before, _t0, yi)
            bg = bbg = 0
            _end = [i for i, o in enumerate(obs.select.option)
                    if o.type == OptionType.END]
            if _end:
                b, _k, bb = _la_resolve(root.searchId, _end[0], tser, hp0,
                                        _bench_before, _t0, yi)
                bg, bbg = (b or 0), (bb or 0)
        finally:
            search_end()
        if raw is None:
            _TRUNC["la_unresolved"] += 1
            return
        net = max(0, raw - bg)
        # The bench needs the SAME background subtraction as the Active:
        # Froslass's Checkup counter hits every Pokemon with an Ability on both
        # sides, bench included, so an unsubtracted reading showed 10 damage on
        # 6 of 26 Shadow Bullet resolutions where the attack's true bench
        # contribution was 0.
        bnet = max(0, braw - bbg)
        target.add(LOOKAHEAD_OFFSET + LA_OK, 1)
        if base: target.add(LOOKAHEAD_OFFSET + LA_BASE_DMG, base / 300.0)
        if raw:  target.add(LOOKAHEAD_OFFSET + LA_RAW_DMG, raw / 300.0)
        if bg:   target.add(LOOKAHEAD_OFFSET + LA_BG_DMG, bg / 300.0)
        if base > 0 and net == 0:
            target.add(LOOKAHEAD_OFFSET + LA_BLANKED, 1)
        if ko and net >= hp0:
            target.add(LOOKAHEAD_OFFSET + LA_KO, 1)
        target.add(LOOKAHEAD_OFFSET + LA_MARGIN, (net - hp0) / 300.0)
        if bnet: target.add(LOOKAHEAD_OFFSET + LA_BENCH_DMG, bnet / 300.0)
        _TRUNC["la_ok"] += 1
        if bnet: _TRUNC["la_bench"] += 1
    except Exception:
        _TRUNC["la_err"] += 1


def _emit_target_value(target, obs, area, index, player_index, yi):
    """For a CARD candidate that points at a Pokemon: can it attack, would one
    more attachment bring it online, and what would it actually deal.

    Pure lookup + the same cost arithmetic _can_attack uses -- no search, so it
    is deterministic by construction.
    """
    if not V86_TARGET or area not in (AreaType.ACTIVE, AreaType.BENCH):
        return
    try:
        pk = get_card(obs, area, index, player_index)
        if pk is None:
            return
        if _can_attack(pk, 0):
            target.add(TARGET_OFFSET + TGT_CAN_ATK, 1)
        elif _can_attack(pk, 1):
            target.add(TARGET_OFFSET + TGT_ONLINE, 1)
        if V86_EFF:
            st = obs.current
            # symmetric rule, as on the encoder: the target is the Active of the
            # player this Pokemon opposes.
            _opp = st.players[1 - player_index]
            _oa = (_opp.active[0] if (_opp.active and len(_opp.active) > 0
                                      and _opp.active[0] is not None) else None)
            if _oa is not None:
                d, known, _b, _a = _EFF.effective(pk.id, _oa.id)
                # v86y: refine with the fitted formula on THIS board, from the
                # candidate's OWNER seat (player_index), same flip as the encoder.
                if hasattr(_EFF, 'predict'):
                    _c = _eff_ctx(st, player_index, pk, _oa)
                    _cd = card_table.get(pk.id)
                    for _aid in (getattr(_cd, 'attacks', None) or []):
                        _r = _EFF.predict(pk.id, int(_aid), _oa.id, _c)
                        if _r is not None and _r[0] > d:
                            d, known = _r[0], True
                if known and d:
                    target.add(TARGET_OFFSET + TGT_EFF_DMG, min(d / 300.0, 1.0))
                # v86y TGT_KOABLE: would their Active KO this candidate if it were
                # promoted. Affordability-gated, like P_EFF_KOABLE -- 32 of 43
                # ungated threat claims were false because the attacker could not
                # pay (74%).
                if _EFF.is_lethal(_oa.id, pk.id, getattr(pk, 'hp', 0) or 0,
                                  affordable_only=_affordable_attacks(_oa)):
                    target.add(TARGET_OFFSET + TGT_KOABLE, 1)
            # v88 TGT_IN_ABL_KO -- scans their WHOLE board, not just the Active.
            # Deliberately outside the `_oa is not None` guard above: an enemy
            # ability threatens from the bench whether or not their Active is
            # readable, and Munkidori is exactly that case.
            if hasattr(_EFF, 'ability_damage'):
                _myhp = getattr(pk, 'hp', 0) or 0
                if _myhp:
                    for _p in (list(_opp.active or []) + list(_opp.bench or [])):
                        if _p is None:
                            continue
                        _d, _k = _EFF.ability_damage(_p.id)
                        if _d and _d >= _myhp:
                            target.add(TARGET_OFFSET + TGT_IN_ABL_KO, 1)
                            break
    except Exception:
        _TRUNC["tgt_err"] += 1


# ---- NEW (target-STATE) decoder path ----
def _emit_target_state(target, obs, area, index, player_index):
    """Emit the functional-state signature of a board target Pokemon (active/
    bench role + remaining HP + damage + attached energy/tool multiset), so two
    interchangeable targets merge and any state difference keeps them distinct.
    Off-board areas emit nothing (their identity is fully carried by card id)."""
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
    _mhp = getattr(pk, "maxHp", None) or 0                       # v69 F3
    dmg = max(0, _mhp - hp) if _mhp else 0
    if hp:  target.add(STATE_OFFSET + STATE_HP, hp / 400.0)
    if dmg: target.add(STATE_OFFSET + STATE_DMG, dmg / 400.0)
    for e in (getattr(pk, "energyCards", None) or []):
        eid = getattr(e, "id", None)
        if eid is not None: target.add(STATE_OFFSET + STATE_ATTACH + eid, 1)
    for t in (getattr(pk, "tools", None) or []):
        tid = getattr(t, "id", None)
        if tid is not None: target.add(STATE_OFFSET + STATE_ATTACH + tid, 1)

def _emit_action_new(target, obs, action, your_index, ps, context, deck=None):
    if len(action) == 0:
        target.add(0, 1); return
    for i in action:
        o = obs.select.option[i]
        match o.type:
            case OptionType.END: target.add(1, 1)
            case OptionType.YES | OptionType.NO:
                target.add(2 if o.type == OptionType.YES else 3, 1)
                # v86x: an ACTIVATE prompt is a real choice ("would you like to
                # activate the effect?") and both answers were writing ONE bit
                # each -- measured, 21 ACTIVATE decisions produced 0 lookahead
                # rows, all of them Marnie's Grimmsnarl ex's Punk Up. The
                # EFFECT block says WHICH ability is asking; this says what
                # answering does. Cheap: 2 options, ~2% of decisions, and it
                # does not pass the turn so nothing stochastic runs inside it.
                if (V86_LOOKAHEAD and V86_LA_ABILITY and deck is not None
                        and len(action) == 1
                        and int(context) == int(SelectContext.ACTIVATE)):
                    _emit_ability_lookahead(target, obs, i, your_index, deck)
            case OptionType.SPECIAL_CONDITION: target.add(4 + o.specialConditionType, 1)
            case OptionType.NUMBER:
                if o.number <= 4:
                    target.add(9 + o.number, 1)
                else:
                    target.add(NUMBER_EXT_OFFSET
                                + min(o.number - NUMBER_EXT_LO, NUMBER_EXT_W - 1), 1)
                # v86la: "how many counters" is a bare number one-hot today --
                # measured, it writes nothing else at all.
                if (V86_LOOKAHEAD and V86_LA_ABILITY and V86_LA_SUBPROMPT
                        and deck is not None
                        and len(action) == 1 and int(context) in _AB_SUB_CTX):
                    _emit_ability_lookahead(target, obs, i, your_index, deck)
            case OptionType.ATTACK:
                # v73: was the attack id alone. 1,022 of 1,556 attacks carry
                # semantics and none of them reached the policy.
                target.add(decoder_attack_offset + o.attackId, 1)
                # v88: attack semantics RETIRED, not deleted. Measured inert --
                # 0 argmax flips in 173 attack decisions, TV 0.0074 -- because
                # they describe a CARD-LEVEL CONSTANT and the attack-id
                # embedding above memorises those for free.
                #
                # WHY GATED RATHER THAN CUT. Deleting the 134-slot block shifts
                # every decoder offset after it, and an offset shift is exactly
                # the class of change that produced the v85->v86y encoder
                # scramble (shapes still matched, nothing errored, 33% of
                # opponent decisions silently wrong). The rows cost nothing
                # while unfired -- EmbeddingBag(sum) contributes literally zero
                # for a row that is never indexed -- so gating buys the entire
                # benefit (no gradient, no noise) at none of the risk, and the
                # reserved space stays available without another layout bump.
                if V88_ATK_SEM:
                    for _off, _val in _ATTACK_FEATS.get(o.attackId, ()):
                        target.add(ATK_SEM_OFFSET + _off, _val)
                # v84: restored -- per-type energy cost of THIS candidate
                # attack (see the derivation comment at ATK_ENERGY_OFFSET).
                _req = _ATK_REQ.get(o.attackId)
                if _req is not None:
                    for _t in range(N_ENERGY_TYPES):
                        if _req[_t]:
                            target.add(ATK_ENERGY_OFFSET + _t, _req[_t] / 3.0)
                # v86la: what this attack ACTUALLY does on THIS board.
                # `len(action) == 1` is not cosmetic -- _emit_action_new runs per
                # RAW action before dedup and ENUM_CAP is 1024, so an unguarded
                # call could fire a thousand lookaheads on one multi-select
                # prompt. Measured: MAIN maxCount == 1 on 2868/2868 decisions, so
                # the guard costs nothing and bounds the worst case.
                if (V86_LOOKAHEAD and V86_LA_ATTACK and deck is not None
                        and len(action) == 1):
                    _emit_attack_lookahead(target, obs, i, your_index, deck)
                # v86y: table-driven damage. Needs no deck and no search, so it
                # is NOT gated on V86_LOOKAHEAD or on `deck` -- the two failure
                # modes that made the lookahead silently dead in collection.
                elif len(action) == 1:
                    _emit_attack_table(target, obs, i, your_index)
            case OptionType.PLAY:
                _c = ps.hand[o.index]
                decoder_main(target, 0, _c)
                for _off, _val in STATIC_FEATS.get(_c.id, ()):   # v69 F1
                    target.add(PLAY_STATIC_OFFSET + _off, _val)
                # v86p: what playing it actually does to the board.
                if (V86_LOOKAHEAD and V86_LA_PLAY and deck is not None
                        and len(action) == 1):
                    _emit_ability_lookahead(target, obs, i, your_index, deck)
            case OptionType.ATTACH:
                _at = get_card(obs, o.area, o.index, your_index)
                decoder_main(target, 1, _at)
                decoder_main(target, 2, get_card(obs, o.inPlayArea, o.inPlayIndex, your_index))
                _emit_target_state(target, obs, o.inPlayArea, o.inPlayIndex, your_index)
                # v73: what the Tool / Special Energy being attached DOES.
                # 27 Tools (164,921 decks) + 12 Special Energy (301,373) were
                # reaching this decision as a bare id.
                if _at is not None:
                    for _off, _val in STATIC_FEATS.get(_at.id, ()):
                        target.add(ATTACH_STATIC_OFFSET + _off, _val)
            case OptionType.EVOLVE:
                decoder_main(target, 3, get_card(obs, o.area, o.index, your_index))
                decoder_main(target, 4, get_card(obs, o.inPlayArea, o.inPlayIndex, your_index))
                _emit_target_state(target, obs, o.inPlayArea, o.inPlayIndex, your_index)
            case OptionType.ABILITY:
                _ac = get_card(obs, o.area, o.index, your_index)
                decoder_main(target, 5, _ac)
                _emit_target_state(target, obs, o.area, o.index, your_index)
                for _off, _val in STATIC_FEATS.get(_ac.id, ()):    # v70 F11
                    target.add(PLAY_STATIC_OFFSET + _off, _val)
                # v86la: what using it actually DOES to the board.
                if (V86_LOOKAHEAD and V86_LA_ABILITY and deck is not None
                        and len(action) == 1):
                    _emit_ability_lookahead(target, obs, i, your_index, deck)
            case OptionType.DISCARD: decoder_main(target, 6, get_card(obs, o.area, o.index, your_index))
            case OptionType.RETREAT: decoder_main(target, 7, ps.active[0])
            case OptionType.CARD:
                decoder_card(target, context, get_card(obs, o.area, o.index, o.playerIndex))
                if o.playerIndex is not None:                    # v69 F2
                    _emit_target_state(target, obs, o.area, o.index, o.playerIndex)
                    # v86x: and what choosing THIS target achieves.
                    _emit_target_value(target, obs, o.area, o.index,
                                       o.playerIndex, your_index)
                # v86la: damage-counter sub-choices (Munkidori's chain). Scoped
                # to _AB_SUB_CTX -- CARD spans ~30 contexts and TO_HAND alone is
                # 710/4945 decisions, so an unscoped trigger would fire thousands
                # of searches per game.
                if (V86_LOOKAHEAD and V86_LA_ABILITY and V86_LA_SUBPROMPT
                        and deck is not None
                        and len(action) == 1 and int(context) in _AB_SUB_CTX):
                    _emit_ability_lookahead(target, obs, i, your_index, deck)
            case OptionType.TOOL_CARD:
                card = get_card(obs, o.area, o.index, o.playerIndex)
                _tc = card.tools[o.toolIndex]
                decoder_card(target, context, _tc)
                if _tc is not None:                                   # v73
                    for _off, _val in STATIC_FEATS.get(_tc.id, ()):
                        target.add(ATTACH_STATIC_OFFSET + _off, _val)
            case OptionType.ENERGY_CARD | OptionType.ENERGY:
                card = get_card(obs, o.area, o.index, o.playerIndex)
                _ec = card.energyCards[o.energyIndex]
                decoder_card(target, context, _ec)
                # v75: v73 gave this to TOOL_CARD and missed its twin. Special
                # Energy is 301,373 deck-appearances -- MORE than Tools.
                if _ec is not None:
                    for _off, _val in STATIC_FEATS.get(_ec.id, ()):
                        target.add(ATTACH_STATIC_OFFSET + _off, _val)
            case OptionType.SKILL: decoder_card_id(target, context, o.cardId)

# Cap the number of DISTINCT decoder groups (not raw combos). Multi-select
# decisions (select K of N visible cards) can dedup into thousands of distinct
# card-multisets; storing a full decoder vector per group blows up memory during
# extraction. GROUP_CAP bounds it: once reached, further distinct actions are
# dropped (rare -- real decisions have far fewer distinct card-multisets than the
# raw combination count). The old code capped RAW combos at 64 which both
# truncated legal actions AND accidentally bounded memory; this caps the thing
# that actually matters for memory (distinct groups) at a much higher, safe level.
GROUP_CAP = int(os.environ.get("GROUP_CAP", 128))
def get_decoder_input_new(obs, actions, deck=None):
    sv = SparseVector()
    your_index = obs.current.yourIndex
    ps = obs.current.players[your_index]
    context = obs.select.context
    seen = {}; group_actions = []
    for action in actions:
        rec = _WordRecorder()
        _emit_action_new(rec, obs, action, your_index, ps, context, deck)
        sig = tuple(sorted(rec.writes))
        gi = seen.get(sig)
        if gi is None:
            if len(group_actions) >= GROUP_CAP:
                continue  # distinct-group cap reached; drop this action
            gi = len(group_actions); seen[sig] = gi; group_actions.append([])
            sv.word_start()
            for idx, val in rec.writes: sv.add(idx, val)
        group_actions[gi].append(action)
    return sv, group_actions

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

# Encoder layout contract -- bump whenever index assignment changes.
# v81 = v80 + the deck token (word 21 widened 1268 -> 2537: depletion + prize
# deduction) + prize-difference rehomed to turn word offset 8 (width 8 -> 9).
# Still 25 words. MUST NOT stay 'v80': the row meaning of every index above
# 20393 has changed, so training on bc_pairs_v80 with this encoder would read
# every shifted feature as the wrong one. The trainer's layout guard is what
# turns that into a hard stop instead of a silent mistrain -- it only works if
# this string moves.
# v81layernormfix: LAYOUT_ID stayed 'v81' ON PURPOSE there -- that fork
# changed the MODEL only (decoder_norm), no row ever moved.
#
# v82 = v81layernormfix (keeps decoder_norm) + three real layout changes,
# so THIS one MUST bump the string, unlike layernormfix:
#   (1) decoder NUMBER rows: 0-4 unchanged, 5+ moved off the old min(.,4)
#       collision onto NEW_DECODER_SIZE..+20 (appended, decoder_bag grows
#       75,599 -> 75,619 rows -- additive, an old checkpoint still loads via
#       load_ckpt's growth path, but the MEANING of "5+" only exists here).
#   (2) turn word: prize-difference (v81 offset 8) REMOVED.
#   (3) turn word: +49-wide SelectContext one-hot ADDED in its place.
#   Turn word width: 9 (v81) -> 8 + 49 = 57. Net encoder shift: every row
#   from the stadium word onward through energy_type moves by +48 vs v81/
#   v81layernormfix. bc_pairs_v81 is NOT valid input -- re-extraction required.
#
# v83 = v82 + HAND_ANCHOR (my_hand word, +1 slot) + DISCARD_ANCHOR (my_player/
# opp_player words, +1 slot each). Confirmed via direct measurement (not
# assumed) that both words' encoder self-attention share tracked their own
# bag magnitude, which tracked how many cards happened to be summed in --
# same mechanism the deck token's D_ANCHOR already fixed, applied here to two
# more words. my_hand: 20393->one slot wider; my_player/opp_player: each one
# slot wider -> DECK_TOKEN_BASE shifts (+2 from players, +1 from hand = +3
# rows before the deck token even starts) vs v82. bc_pairs_v82 is NOT valid
# input -- re-extraction required.
#
# v83forkdropout: LAYOUT_ID stayed 'v83' ON PURPOSE, same reasoning as every
# other model-only fork -- adds DROPOUT (default 0.1, BC_DROPOUT env var) to
# every attention/FFN sub-block in both encoder and decoder, previously 0
# everywhere. No encoder/decoder ROW moves, bc_pairs_v83 was byte-valid.
#
# v84 = v83forkdropout + ATK_ENERGY restored (per-candidate energy-type cost
# in the decoder, see ATK_ENERGY_OFFSET above). Real decoder shape change --
# decoder_bag gains N_ENERGY_TYPES (12) rows, every offset from
# NUMBER_EXT_OFFSET onward shifts. bc_pairs_v83 is NOT valid input --
# re-extraction required, new LAYOUT_ID.
#
# v85 = v84 + history as PER-ENTITY features (see the P_APPEARED..
# P_HEALED_THIS_TURN block and TurnMemory). ENCODER shape change:
#   POKE_EXTRA_W      6 ->   14   (+4 tier 1, +4 tier 2)
#   _POKE_W_TOTAL             +8
#   DECK_TOKEN_BASE          +32   (= 4 x 8; SELF-DERIVES, no edit needed --
#                                   that self-deriving form is what prevents a
#                                   repeat of the stale HIST_BASE = 23166 bug)
#   turn word         57 ->  59   (+ KO_LAST_TURN_W), shifting the energy word
# Decoder table UNCHANGED at 75,631. bc_pairs_v84 is NOT valid input --
# re-extraction required, new LAYOUT_ID.
# v86la = v85 + the ATTACK LOOKAHEAD decoder block (see LOOKAHEAD_OFFSET).
# APPENDED at the very end of the decoder table, so no existing decoder index
# moves and decoder_bag grows 75631 -> 75641 through _migrate_append_only's
# append-only path -- a v85 checkpoint still warm-starts and, with the new rows
# zeroed, plays byte-identically at step 0. The ENCODER is untouched.
#
# The string still MUST move. bc_pairs_v85 stays readable (the new rows simply
# never fire in it) but readable is not valid: training on it would leave the
# block permanently dead while the play path fills it, which is the train/play
# divergence in its most silent form. Re-extraction required.
# v86la_eff = v86la + the effective-damage block on every Pokemon token
# (P_EFF_KNOWN/DMG/BLANKED/LETHAL, see the note at P_EFF_KNOWN). NO index moves:
# all four rows already existed inside STATIC_W and were written by nothing, so
# encoder_size, POKE_EXTRA_W and every downstream offset are untouched and a
# v86la checkpoint stays meaningful.
#
# The string still MUST move. Those rows go from never-fired to live, so a
# dataset extracted before this has them permanently zero while the play path
# fills them -- readable, but training on it would leave the block dead in one
# half of the loop. That is the train/play divergence in its quietest form.
# v86y: turn word gained PROMPT_W(8) + PRIZE_W(4), so every encoder row after it
# SHIFTS -- this is NOT an append-only change and no v86x checkpoint is valid.
# Re-extraction was mandatory regardless: wiring eff_damage.predict into _eff_for
# changes what P_EFF_DMG MEANS (context-conditioned, not a flat floor), so a
# dataset extracted under v86x would train one meaning while play computes
# another -- the 5%-instead-of-53% failure class. Because a full re-extraction is
# owed anyway, the PROMPT and PRIZE blocks are placed where they semantically
# belong (the turn word is the global-state token) rather than being appended
# after the energy word to preserve an append-only property that buys nothing
# here. P_EFF_MAX and TGT_KOABLE took existing spare slots, so neither
# POKE_EXTRA_W nor TGT_W changed.
# v88 -- CLEAN BREAK. No v75/v85/v86 checkpoint is loadable, by design.
#
# WHAT CHANGED FROM v86y (all layout-breaking, hence one bump for the batch):
#   * _AB_SUB_CTX 5 -> 15 contexts. Ability-chain sub-prompt coverage measured
#     2.9% -> 100% across all 87 decks; lookahead rows now land on 86.1% of
#     decisions vs 63.2%. Costs +3.65 ms/decision (measured, not estimated).
#   * POKE_EXTRA_W 22 -> 28: P_IN_SNIPE, P_IN_SNIPE_LETHAL, P_IN_ABL_DMG,
#     P_IN_ABL_KO, P_EFF_EST (+1 spare). The inbound-threat channels -- bench
#     snipe riders and enemy ability damage -- had NO representation at all.
#   * TGT_W 4 -> 6: TGT_IN_ABL_KO (+1 spare).
#   * ATK_SELF_COST claims LA_W's spare slot 8 (thorns/recoil, defender-keyed).
#   * Attack semantics retired via V88_ATK_SEM=0 (rows reserved, not deleted).
#
# WHY A CLEAN BREAK IS THE SAFE CHOICE HERE, not a reckless one: all 87 decks
# get fresh BC training on this layout, so there is no population of older
# checkpoints to keep alive. The migration machinery that existed to bridge
# v85 -> v86y is precisely what failed silently (shapes matched, 33% of
# opponent decisions wrong, a 5h run that ended worse than its own start).
# Refusing is strictly safer than remapping when nothing needs remapping.
LAYOUT_ID = 'v88'
TURN_FLAGS = True
BOARD_WORD = True

# ========================================================================
# END INLINED bc_common_v75.py -- crossplay body follows
# ========================================================================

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


# ============================================================================
# LEAGUE ADAPTERS over the transplanted v85 architecture.
# Nothing here changes a tensor shape or a state_dict key -- these only give the
# league's existing call sites the names they already use.
# ============================================================================
decoder_size = NEW_DECODER_SIZE          # 75631
all_card     = all_card_data()

# v85 hardcodes these inside CrossplayModel (MyModel(128, 4, 256, 2, 2, ...)).
# They are kept as named constants because the league's own call sites and the
# commit-budget comments refer to them -- asserted against v85's literals so the
# two can never drift apart silently.
D_MODEL            = 128
NUM_HEADS          = 4
D_FEEDFORWARD      = 256
NUM_LAYERS_ENCODER = 2
NUM_LAYERS_DECODER = 2
assert D_MODEL % NUM_HEADS == 0

# v85 line 2039. Distinct from MyModel's VALUE_SCALE (6.0, the BC critic bound
# inside the transplanted region): this is the RL critic's tanh bound, used by
# CrossplayModel.forward. The two names exist separately for the reason v85's
# own header gives -- both sources defined `VALUE_SCALE`, and the later
# definition would silently win. The ENV VAR is still 'VALUE_SCALE', matching
# v85 exactly, so an existing launch script keeps working.
RL_VALUE_SCALE = float(os.environ.get('VALUE_SCALE', 3.0))

# === TEST-C/D CONSTANTS -- RE-RESTORED AFTER THE v85 TRANSPLANT =============
# These four sat inside the old v75 encoder/decoder region and were deleted
# along with it, while every USE site survived further down the file. That is
# the SECOND time this exact loss has happened here -- the block's original
# comment records the first: "the run died with NameError:
# 'SAMPLING_TEMPERATURE' is not defined on round 0, three times, and gave up."
# Caught this time by the AST undefined-name sweep instead of by a wasted run,
# which is the whole argument for running that sweep after a bulk edit.
#
# If you delete these again, delete their uses too:
#   LEARNER_TEMP / OPP_TEMP -- reinforce_agent, the lp_old recompute, the epoch
#                           loop's log_softmax, the entropy softmax, metrics
#   KL_COEF / KL_EXACT   -- the loss term and the exact-KL table in ppo_update
#   KL_EXACT_MAX_MB      -- the exact-KL table's memory cap
#
# probs = softmax(logits / T). T<1 sharpens toward argmax; T=1 is stock.
# Applied CONSISTENTLY between collection and the update FOR THE SAME SIDE, so
# the PPO ratio for that side compares one distribution against itself -- the
# learner's own update must reuse LEARNER_TEMP and each opponent's own update
# must reuse OPP_TEMP, never the other side's value. T=1.0 disables it without
# breaking anything.
#
# Split from the old single SAMPLING_TEMPERATURE (crossplay's own ROLLOUT_TEMP
# / OPP_TEMP split, applied here): the learner samples at T=1 (stock, no
# sharpening) while opponents sample sharper/more deterministic at T=0.5 for
# stronger, lower-variance opposition. SAMPLING_TEMPERATURE, if still set in
# the environment, seeds LEARNER_TEMP's default so an old launch command does
# not silently go inert.
LEARNER_TEMP = float(os.environ.get("LEARNER_TEMP",
                     os.environ.get("SAMPLING_TEMPERATURE", 1.0)))
OPP_TEMP = float(os.environ.get("OPP_TEMP", 0.5))
assert LEARNER_TEMP > 0, "LEARNER_TEMP must be > 0"
assert OPP_TEMP > 0, "OPP_TEMP must be > 0"
# KL_COEF * KL(pi_old || pi_new) added to the loss, alongside (not replacing)
# the clip. Direction is the standard PPO-penalty anchor -- expectation under
# pi_old, so it punishes the new policy for DROPPING actions the old one liked.
KL_COEF = float(os.environ.get("KL_COEF", 0.2))
# 1 = exact sum over every action (low variance, needs the full old
# distribution); 0 = k3 single-sample estimator from the chosen action only.
KL_EXACT = bool(int(os.environ.get("KL_EXACT", "1")))
# Cap on the stored [n_samples x max_actions] old-logprob table; above this the
# code falls back to k3 rather than risking an OOM mid-round.
KL_EXACT_MAX_MB = float(os.environ.get("KL_EXACT_MAX_MB", 768.0))
# === end re-restored block ==================================================


def new_model(*_a, **_kw):
    """Build the league's learner/opponent model: v85's CrossplayModel, with the
    two big tables swapped to sparse gradients.

    SPARSE SWAP (v10.2 FIX 12, and changes.md #4, which measured plain Adam
    moving an untouched row 5.9x further than SparseAdam through pure momentum
    coasting). Same module class, same names, SAME SHAPES -> identical
    state_dict keys, so this is invisible to any checkpoint and the model stays
    a true ditto of v85's; only the gradient TYPE differs, which is what main()'s
    Adam + SparseAdam split requires. Done by replacement because MyModel
    hardcodes dense.

    Accepts and ignores *_a/**_kw so the league's existing
    MyModel(D_MODEL, NUM_HEADS, ...) call shape stays valid at sites not worth
    rewriting -- but every real call site was rewritten to plain new_model().
    """
    m = CrossplayModel(decoder_size)
    m.base.encoder_bag = torch.nn.EmbeddingBag(encoder_size, D_MODEL, mode="sum", sparse=True)
    m.base.decoder_bag = torch.nn.EmbeddingBag(decoder_size, D_MODEL, mode="sum", sparse=True)
    return m


def _freeze(sv):
    """H8 FIX, re-applied to v85's SparseVector.

    v85's SparseVector accumulates into PYTHON LISTS and has no freeze(), same
    as bc_common_v75's did. Without this, _forward_batch's np.concatenate falls
    back to converting hundreds of python lists per minibatch, MEASURED at
    36-43% of update time before the original fix. Converting in place right
    after construction restores it without editing the transplanted region --
    which must stay byte-identical to v85.

    int32 matches what _forward_batch feeds the model; encoder_size (27000) and
    decoder_size (75631) sit nowhere near int32's limit even summed across a
    full minibatch.
    """
    if not getattr(sv, "_frozen", False):
        sv.index  = np.asarray(sv.index,  dtype=np.int32)
        sv.value  = np.asarray(sv.value,  dtype=np.float32)
        sv.offset = np.asarray(sv.offset, dtype=np.int32)
        sv._frozen = True
    return sv


_ENC_RAW = get_encoder_input
_DEC_RAW = get_decoder_input_new


def enc_input(obs, your_deck, hist=None, deck_state=None):
    """v85 encoder + the league's numpy freeze.

    `hist` is TurnMemory.features() and `deck_state` is DeckTracker.features()
    -- see v85's encode(). Passing either as None is LEGAL and silently yields
    zeros for that block, which is why every call site in this file threads both
    through: the v75 lineage measured 5% instead of 53% when play-time history
    disagreed with train-time history.
    """
    return _freeze(_ENC_RAW(obs, your_deck, hist=hist, deck_state=deck_state))


def dec_input(obs, actions, deck=None):
    """v85 decoder. Same dedup-into-groups contract as before: one word per
    functionally-distinct action, group_actions maps each word back to every raw
    action sharing it.

    v86la: `deck` feeds the ATTACK lookahead's determinization. Passing None is
    LEGAL and silently drops the lookahead block -- which is precisely the
    train/play divergence trap this file has paid for twice, so the BC extractor
    MUST pass the same deck reinforce_agent does. Watch _TRUNC["la_ok"]: a run
    where it stays 0 while attacks are being offered means the block is dead.
    """
    sv, group_actions = _DEC_RAW(obs, actions, deck)
    return _freeze(sv), group_actions


if not _IS_WORKER_PROC:
    print(f"v85 layout: {LAYOUT_ID} | words={num_words_encoder} "
          f"encoder_size={encoder_size} decoder_size={decoder_size} "
          f"STATIC_W={STATIC_W} | semantics: {len(_SEMANTIC_FEATS)} cards / "
          f"{len(_ATTACK_FEATS)} attacks | POLICY_LOGIT_SCALE={POLICY_LOGIT_SCALE} "
          f"| VALUE_SCALE(bc critic)={VALUE_SCALE} RL_VALUE_SCALE={RL_VALUE_SCALE} "
          f"| tracker=TurnMemory + DeckTracker (V85_HIST={V85_HIST})", flush=True)


# ============================================================================
# changes.md #21 + #15 -- COUNTERS FOR THINGS THAT USED TO HAPPEN IN SILENCE.
#
# Both findings are the same shape: a real event with no counter, so the only
# evidence it ever occurred is that the model is worse than it should be.
#
#   'enum'  -- enumerate_actions hit ENUM_CAP (1024 raw combinations). The best
#              line may simply not be in the list. changes.md's example: a
#              5-of-12 discard ranked 1100th in itertools.combinations order is
#              unreachable and nothing says so.
#   'group' -- get_decoder_input hit GROUP_CAP (128 distinct groups).
#   'record_action_err' -- the swallowed exception from finding #15. H_PLAYED
#              and H_POISONSEV (and this layout's equivalents) are filled ONLY
#              by record_action, so a persistent non-zero here means those
#              slots are dead for the whole run with no error and no log line.
#
# Process-local by construction: workers are spawned, so each has its own
# counter and returns it in its result tuple to be summed in the parent (same
# mechanism sample_counts already uses). Resetting per round is what makes the
# printed number "this round", not "since this worker started".
# ============================================================================
_TRUNC = collections.Counter()


def _trunc_reset():
    _TRUNC.clear()


def _trunc_snapshot():
    return dict(_TRUNC)


# ============================================================================
# changes.md #7/#8/#9 -- zero_untrained_rows(): WHICH ROWS DID BC ACTUALLY
# TRAIN, MEASURED RATHER THAN ASSUMED.
#
# THE PROBLEM, restated for THIS file. A row of encoder_bag/decoder_bag that BC
# never indexed is still a live parameter: torch initialised it to N(0,1) and
# nothing ever moved it. If the RL layout, the history tracker, or the engine
# then indexes that row, the warm-started model gets a random vector fed into a
# post-LayerNorm transformer that has never seen anything but zeros there. That
# is a silent corruption of a checkpoint that took 20 BC epochs to produce, and
# it presents as "PPO is learning slowly", not as an error.
#
# This file had NO zeroing at all. v79 at least zeroed the complement of its
# XP_HIST_KEEP (119 slots); here nothing was zeroed, so every untrained row --
# history or otherwise -- entered PPO at random init.
#
# THE MEASUREMENT (changes.md's method, and the reason this is safe to run
# automatically). Every checkpoint in bc_models_v85_final/ was created from the
# SAME torch init, so:
#     a row bit-identical between two checkpoints was trained by NEITHER,
#     and that shared value IS the init.
# Two independently trained 128-float rows cannot coincide bitwise. That makes
# the error strictly one-directional:
#     * a row we zero was PROVABLY never trained -> no BC information is lost
#     * a row we miss stays at init            -> incomplete, never wrong
# There is no case where this destroys something BC learned. That asymmetry is
# the whole justification; without it this would need a human check per row.
#
# changes.md is explicit that the earlier row-NORM version of this test was
# WRONG -- training moves rows without changing their norms much. Diffing is
# the detector. Do not "optimise" this into a norm comparison.
#
# WHAT DIFFERS FROM v80, and why. v80 zeroes three regions: the history word,
# the v77 energy word, and the 12 appended v79 ATK_ENERGY decoder rows. This
# file is on the v75 layout: there is no energy word and no appended decoder
# tail (decoder_size 75599 == what the BC checkpoints carry). So on today's
# assets the energy/decoder-tail passes find nothing -- they are implemented
# anyway, driven off the ACTUAL shape difference between model and checkpoint
# rather than off hardcoded v79 indices, so a future layout bump is covered
# without editing this function. Finding #9 -- the untrained history slots --
# is the one that bites here and now.
#
# GUARDS, each of which changes the answer if removed:
#   * the resume checkpoint is excluded from the reference set by path. Diffing
#     a checkpoint against itself marks every row "identical" = untrained.
#   * a reference identical on EVERY row is the same checkpoint under another
#     name; OR-ing it in would mark the whole table untrained and zero the
#     model. Skipped, loudly.
#   * fewer than 2 usable references -> refuse and change nothing. A one-sided
#     "measurement" is a guess.
# ZERO_REFS (default 12) sets how many references to read: more references
# means fewer MISSES, never more false zeroing.
# ============================================================================
# DEFAULT CHANGED "layout" -> "off" (v86x). "layout" builds its mask from
# ZERO_REFS reference checkpoints, and every reference on disk is v85 --
# 75,631 decoder rows. Rows 75631..75656 (the v86x ATTACK / ABILITY-PLAY /
# TARGET blocks) therefore do not EXIST in any reference, come back zero-filled
# from the migration in all of them, register as "bit-identical across every
# reference", and get zeroed as provably-never-trained-by-BC.
#
# They were trained by BC. MEASURED: the v86x BC checkpoint carries 11/12
# ability/play rows at max|w| 0.331 and 3/4 TARGET rows at 0.128; after a league
# launch under "layout" all 26 read exactly 0.0. Cost: the gauntlet vs the
# frozen BC field scored 83.7% with them zeroed and 96.3% with them kept --
# same starting checkpoint, same round 10.
#
# "layout" cannot become correct again until the references are regenerated on
# a v86x layout, so the safe value is the default rather than something you
# must remember to type. Still overridable: ZERO_UNTRAINED=layout|all|off.
ZERO_UNTRAINED = os.environ.get("ZERO_UNTRAINED", "off").strip().lower()
assert ZERO_UNTRAINED in ("layout", "all", "off"), \
    f"ZERO_UNTRAINED must be layout/all/off, got {ZERO_UNTRAINED!r}"
ZERO_REFS = int(os.environ.get("ZERO_REFS", 12))
# Persisted so spawned workers can apply the identical mask without each
# re-reading 12 x 49 MB of checkpoints. Computed once in the main process.
UNTRAINED_MASK_NAME = "shxp_untrained_mask.pt"
_UNTRAINED_MASK = None          # {"encoder": bool tensor, "decoder": bool tensor}
_UNTRAINED_MASK_LOADED = False


def _history_word_base():
    """First encoder_bag row of the HISTORY word, or None if it cannot be
    established.

    Deliberately not hardcoded. A literal here would be exactly the drift
    changes.md #11 describes, where growing the history word silently relocated
    everything downstream of it while a stale constant kept pointing at the old
    place -- and v85's own header names that bug directly ("that self-deriving
    form is what prevents a repeat of the stale HIST_BASE = 23166 bug").

    !! v85 SPECIFIC, AND THE REASON THIS USUALLY RETURNS None NOW: v85 REMOVED
    the standalone history word. num_words_encoder went 26 -> 25 precisely
    because history became PER-ENTITY (P_APPEARED..P_HEALED_THIS_TURN inside
    POKE_EXTRA_W) rather than a contiguous 191-slot block. So there is normally
    no single "history word base" to find, the encoder region of `layout` mode
    contributes nothing, and that is CORRECT rather than a failure -- the rows
    that finding #9 was about no longer exist as a block. The decoder/appended
    passes still run. Left in place, rather than deleted, because a future
    layout may reintroduce a contiguous block and because HISTORY_W/HIST_KEEP
    are still defined above.

    Resolution order: explicit env override, then any module-level int whose
    name identifies a history base. If none is found this returns None and the
    caller SKIPS the encoder pass rather than guessing an offset -- zeroing the
    wrong rows would destroy real BC weights, which is the one outcome the
    bit-identity measurement is otherwise incapable of producing."""
    _env = os.environ.get("HISTORY_WORD_BASE", "").strip()
    if _env:
        return int(_env)
    _g = globals()
    for _name in ("HISTORY_BASE", "HIST_BASE", "HISTORY_OFFSET", "HIST_OFFSET",
                  "HISTORY_START", "HIST_START", "ENC_HISTORY_BASE"):
        v = _g.get(_name)
        if isinstance(v, int) and not isinstance(v, bool):
            return v
    for _name, v in list(_g.items()):
        up = _name.upper()
        if ("HIST" in up and any(k in up for k in ("BASE", "OFFSET", "START"))
                and isinstance(v, int) and not isinstance(v, bool)):
            return v
    return None


def _bag_key(sd, which):
    """Find encoder_bag/decoder_bag weights in a state dict that may be FLAT
    (an older, pre-v85 checkpoint) or NESTED (bc_models_v85_final/*.pth, or
    this file's own output -- both base.*)."""
    want = f"{which}_bag.weight"
    for k in sd:
        if k == want or k.endswith("." + want):
            return k
    return None


def _reference_checkpoints(exclude_paths=()):
    """BC checkpoints to diff against, newest-irrelevant -- any siblings will
    do, since they all share one init. The resume/learner checkpoint is
    excluded by real path (see the guards above)."""
    _ex = {os.path.abspath(p) for p in exclude_paths if p}
    out = []
    for slug in _OPP_SLUGS:
        p = OPP_CKPT.get(slug)
        if not p or not os.path.exists(p) or os.path.abspath(p) in _ex:
            continue
        out.append(p)
        if len(out) >= max(ZERO_REFS, 0):
            break
    return out


def _measure_untrained(model, exclude_paths=()):
    """Return {"encoder": mask, "decoder": mask}, True where the row is
    provably untrained (bit-identical across every reference that has it).

    A row is marked untrained only if it matched on EVERY reference pair
    examined -- one reference disagreeing is proof that somebody trained it."""
    refs = _reference_checkpoints(exclude_paths)
    if len(refs) < 2:
        print(f"[zero] only {len(refs)} usable reference checkpoint(s) "
              f"(need >=2) -- NOT zeroing anything. A one-sided comparison "
              f"cannot distinguish 'untrained' from 'this is the only copy'.",
              flush=True)
        return None
    own = model.state_dict()
    tables = {}
    for which in ("encoder", "decoder"):
        ok = _bag_key(own, which)
        if ok is not None:
            tables[which] = own[ok].shape[0]
    if not tables:
        return None

    # ONE streaming pass. Only the base reference's bags stay resident, so peak
    # cost is two checkpoints (~100 MB) rather than ZERO_REFS x ~50 MB -- which
    # matters on a box whose commit headroom is already the binding constraint
    # (see _check_worker_commit_budget).
    #
    # DUPLICATE DETECTION IS A WHOLE-FILE PROPERTY, NOT A PER-TABLE ONE. A
    # reference that is "the same checkpoint under another name" is identical on
    # every row of EVERY bag. Deciding this per table conflates that with the
    # legitimate case of a table BC barely trained (where two honest siblings
    # genuinely do agree everywhere), and would throw away every reference for
    # that table -- leaving it un-zeroed. Caught by the synthetic test, where a
    # never-trained decoder table discarded all four references.
    masks = {w: torch.ones(n, dtype=torch.bool) for w, n in tables.items()}
    base = None
    used = 0
    for rp in refs:
        try:
            sd = _load_weights(rp, map_location="cpu")
        except Exception as e:
            print(f"[zero] reference {os.path.basename(rp)} unreadable ({e!r}); skipped", flush=True)
            continue
        bags = {}
        for which in tables:
            rk = _bag_key(sd, which)
            if rk is not None:
                bags[which] = sd[rk]
        if not bags:
            continue
        if base is None:
            base = bags
            continue
        per_table = {}
        for which, rows in tables.items():
            if which not in bags or which not in base:
                continue
            b, w = base[which], bags[which]
            n = min(b.shape[0], w.shape[0], rows)
            same = (b[:n] == w[:n]).all(dim=1)
            m = torch.zeros(rows, dtype=torch.bool)
            m[:n] = same
            # rows past the reference's end were never in BC at all -> untrained
            if n < rows:
                m[n:] = True
            per_table[which] = m
        if not per_table:
            continue
        if all(bool(m.all()) for m in per_table.values()):
            print(f"[zero] reference {os.path.basename(rp)} is identical to the base "
                  f"reference on EVERY row of EVERY table -- that is the same "
                  f"checkpoint under another name, not evidence. Skipped: OR-ing it "
                  f"in would mark the whole model untrained and zero it.", flush=True)
            continue
        for which, m in per_table.items():
            masks[which] &= m
        used += 1
    if base is None or used < 1:
        print(f"[zero] no usable reference pairs after the duplicate guard -- "
              f"NOT zeroing anything.", flush=True)
        return None
    print(f"[zero] measured against {used + 1} reference checkpoint(s) "
          f"({used} comparison(s))", flush=True)
    return masks or None


def _layout_regions(model):
    """Row ranges the LAYOUT grew since BC, per table -- the 'layout' mode's
    scope. Everything here is derived from live shapes/offsets, never from a
    v79 index literal, so a future bump needs no edit.

      encoder: a contiguous history word if this layout still has one (see
               _history_word_base -- v85 does NOT, history is per-entity now),
               plus any rows past what the BC checkpoints carry.
      decoder: any rows past what the BC checkpoints carry. On v85 this is the
               live case: the model's decoder_bag is 75631 rows while v75-era
               BC checkpoints carry 75599, so the appended ATK_ENERGY (12) and
               NUMBER_EXT (20) rows are exactly the "at init, never trained"
               region findings #8 and #9 describe.
    """
    own = model.state_dict()
    regions = {"encoder": [], "decoder": []}
    hb = _history_word_base()
    hw = globals().get("HISTORY_W")
    if hb is not None and isinstance(hw, int) and hw > 0:
        regions["encoder"].append((hb, hb + hw, "history word"))
    else:
        print("[zero] no contiguous history-word base resolved -- EXPECTED on the "
              "v85 layout, where history is per-entity (POKE_EXTRA_W) rather than "
              "a standalone word, so there is no block to zero. Skipping that "
              "region rather than guessing an offset; the appended-row passes "
              "below still run. Set HISTORY_WORD_BASE=<int> to force one.",
              flush=True)
    refs = _reference_checkpoints()
    for which in ("encoder", "decoder"):
        ok = _bag_key(own, which)
        if ok is None or not refs:
            continue
        rows = own[ok].shape[0]
        ckpt_rows = None
        for rp in refs:
            try:
                sd = _load_weights(rp, map_location="cpu")
            except Exception:
                continue
            rk = _bag_key(sd, which)
            if rk is not None:
                ckpt_rows = sd[rk].shape[0]
                break
        if ckpt_rows is not None and rows > ckpt_rows:
            regions[which].append((ckpt_rows, rows, "appended rows (layout grew)"))
    return regions


def compute_untrained_mask(model, exclude_paths=()):
    """Build (and cache) the zeroing mask. Returns the same dict shape as
    _measure_untrained, already restricted to the configured scope."""
    global _UNTRAINED_MASK, _UNTRAINED_MASK_LOADED
    if ZERO_UNTRAINED == "off":
        print("[zero] ZERO_UNTRAINED=off -- untrained rows are left at random "
              "init (this is v79's behaviour and what changes.md #7/#8/#9 are "
              "about; only sensible if you have retrained BC on this layout).",
              flush=True)
        _UNTRAINED_MASK, _UNTRAINED_MASK_LOADED = None, True
        return None
    measured = _measure_untrained(model, exclude_paths)
    if not measured:
        _UNTRAINED_MASK, _UNTRAINED_MASK_LOADED = None, True
        return None
    if ZERO_UNTRAINED == "all":
        # every untrained row in both tables, INCLUDING card ids that appear in
        # no BC deck. Defensible -- an unseen card is then described by its
        # static/semantic block instead of a random signature -- but it changes
        # how unseen cards behave, which is not a warm-start fix. Not default.
        final = measured
    else:
        final = {}
        regions = _layout_regions(model)
        for which, mask in measured.items():
            scoped = torch.zeros_like(mask)
            for lo, hi, _label in regions.get(which, []):
                lo = max(0, lo); hi = min(hi, mask.shape[0])
                if hi > lo:
                    scoped[lo:hi] = mask[lo:hi]
            final[which] = scoped
    _UNTRAINED_MASK = final
    _UNTRAINED_MASK_LOADED = True
    try:
        os.makedirs(OUT_DIR, exist_ok=True)
        _atomic_save({k: v for k, v in final.items()},
                     os.path.join(OUT_DIR, UNTRAINED_MASK_NAME))
    except Exception as e:
        print(f"[zero] could not persist the mask ({e!r}); workers will skip "
              f"zeroing on any pristine-BC fallback load", flush=True)
    return final


def _get_untrained_mask():
    """Worker-side accessor: load the persisted mask once per process."""
    global _UNTRAINED_MASK, _UNTRAINED_MASK_LOADED
    if _UNTRAINED_MASK_LOADED:
        return _UNTRAINED_MASK
    _UNTRAINED_MASK_LOADED = True
    if ZERO_UNTRAINED == "off":
        _UNTRAINED_MASK = None
        return None
    p = os.path.join(OUT_DIR, UNTRAINED_MASK_NAME)
    try:
        if os.path.exists(p):
            _UNTRAINED_MASK = torch.load(p, map_location="cpu")
    except Exception:
        _UNTRAINED_MASK = None
    return _UNTRAINED_MASK


def apply_untrained_zeroing(model, mask=None, quiet=True):
    """Zero the masked rows of both bags, in place. Returns rows zeroed."""
    mask = mask if mask is not None else _get_untrained_mask()
    if not mask:
        return 0
    total = 0
    with torch.no_grad():
        own = model.state_dict()
        for which in ("encoder", "decoder"):
            m = mask.get(which)
            k = _bag_key(own, which)
            if m is None or k is None:
                continue
            w = own[k]
            n = min(m.shape[0], w.shape[0])
            idx = torch.nonzero(m[:n], as_tuple=True)[0]
            if idx.numel():
                w[idx] = 0.0
                total += int(idx.numel())
    if not quiet:
        print(f"[zero] zeroed {total} untrained row(s)", flush=True)
    zero_eff_rows(model, quiet=False)
    return total


# v86eff: zero_untrained_rows only zeroes APPENDED rows, and the effective-
# damage block appends nothing -- it revives four rows that already existed
# inside STATIC_W and were never indexed. So the measured pass reports
# "encoder 0/27000" and leaves them at torch init, which is precisely the hazard
# that function's own docstring describes: "a random vector in a row the tracker
# now indexes ... presents as 'PPO is learning slowly', not as an error."
# Derived from the constants, never hardcoded -- the stale HIST_BASE = 23166 bug
# is what that rule exists to prevent.
_POKE_W_TOTAL_EFF = 2 + 3 * card_count + STATIC_W + ATTACHED_SEM_W + POKE_EXTRA_W
_STATIC_BASE_IN_WORD = 2 + 3 * card_count
_PEXTRA_BASE_IN_WORD = 2 + 3 * card_count + STATIC_W + ATTACHED_SEM_W
_PLAYER_W_EFF = 4 + 7 + 5 + card_count + 1
_HAND_W_EFF   = (card_count + 7 + 12) + (SEM_HI - SEM_LO + 1) + HAND_AGG_W + 1
_DECK_W_EFF   = 2 * card_count + 1          # D_ANCHOR shares row 0 of D_REMAIN
_STADIUM_STATIC_BASE = (4 * _POKE_W_TOTAL_EFF + 2 * _PLAYER_W_EFF
                        + _HAND_W_EFF + _DECK_W_EFF + card_count)
EFF_ENC_ROWS = tuple(
    b * _POKE_W_TOTAL_EFF + _PEXTRA_BASE_IN_WORD + slot
    for b in range(4)                       # my bench blk, opp bench blk, my act, opp act
    # v86y: P_EFF_MAX joins the set. It takes a slot that already existed inside
    # POKE_EXTRA_W but was never indexed, so it is a REVIVED row -- exactly the
    # case zero_untrained_rows cannot see (it only zeroes APPENDED rows) and the
    # reason this explicit set exists.
    # v88: the five INBOUND slots join the set for the same reason -- a
    # warm-start from any earlier checkpoint would leave them at torch init,
    # and a random vector in a row the encoder now indexes reads as "PPO is
    # learning slowly", never as an error. (v88 is a clean break so BC trains
    # from zero anyway, but this must stay correct for any warm-start path.)
    for slot in (P_EFF_KNOWN, P_EFF_DMG, P_EFF_BLANKED, P_EFF_LETHAL,
                 P_EFF_KOABLE, P_EFF_MARGIN, P_ABILITY_READY, P_EFF_MAX,
                 P_IN_SNIPE, P_IN_SNIPE_LETHAL, P_IN_ABL_DMG, P_IN_ABL_KO,
                 P_EFF_EST)
) + tuple(_STADIUM_STATIC_BASE + slot for slot in (ST_IS_MINE, ST_IS_THEIRS))


def zero_eff_rows(model, quiet=True):
    """Zero the revived effective-damage rows so step 0 is unchanged."""
    import torch as _t
    w = model.base.encoder_bag.weight if hasattr(model, 'base') else model.encoder_bag.weight
    with _t.no_grad():
        for r in EFF_ENC_ROWS:
            w[r].zero_()
    if not quiet:
        print(f"[zero] v86eff: {len(EFF_ENC_ROWS)} revived encoder row(s) zeroed "
              f"(slots {P_EFF_KNOWN}/{P_EFF_DMG}/{P_EFF_BLANKED}/{P_EFF_LETHAL} "
              f"x 4 Pokemon blocks)", flush=True)
    return len(EFF_ENC_ROWS)


def zero_untrained_rows(model, exclude_paths=()):
    """Entry point: measure, report, zero. Called once on the learner at
    startup, before _start_model is cloned -- so the drift baseline and every
    later checkpoint agree with what actually trains."""
    mask = compute_untrained_mask(model, exclude_paths)
    if not mask:
        return None
    own = model.state_dict()
    parts = []
    for which in ("encoder", "decoder"):
        m = mask.get(which)
        k = _bag_key(own, which)
        if m is None or k is None:
            continue
        parts.append(f"{which} {int(m.sum())}/{own[k].shape[0]}")
    n = apply_untrained_zeroing(model, mask)
    print(f"[zero] ZERO_UNTRAINED={ZERO_UNTRAINED} refs={ZERO_REFS} -- "
          f"{n} row(s) zeroed ({', '.join(parts) if parts else 'none'}). "
          f"Rows zeroed here were bit-identical across every reference "
          f"checkpoint, i.e. provably never trained by BC; a row we MISS stays "
          f"at init, which is incomplete but never wrong.", flush=True)
    zero_eff_rows(model, quiet=False)
    return mask


def _check_layout_id():
    """changes.md #10, as much of it as this file can honestly do.

    The stale-LAYOUT_ID guard belongs in bc_common_v75 (which is where the
    constant and the dataset check live, and which this patch does not own).
    What IS ownable here: refuse to be surprised by it. If the imported layout
    is not the one this trainer's constants were written against, say so at
    startup -- the failure it prevents is a full BC run waved into a changed
    encoder, which costs hours and produces a model that is wrong in a way no
    loss curve shows."""
    want = os.environ.get("EXPECT_LAYOUT_ID", "v85").strip()
    got = str(globals().get("LAYOUT_ID", "?"))
    if want and got != want:
        print(f"[layout] !! the transplanted architecture reports LAYOUT_ID "
              f"{got!r} but this trainer expects {want!r}. changes.md #10: "
              f"LAYOUT_ID sat stale at 'v75' through THREE index changes, so a "
              f"mismatch here means encoder/decoder indices may have moved under "
              f"the checkpoints. Verify before trusting this run, or set "
              f"EXPECT_LAYOUT_ID={got}.",
              flush=True)
    else:
        print(f"[layout] LAYOUT_ID={got} (expected {want!r})  OK", flush=True)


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

# 1.0 / -1.0, adopted from grimmsnarl_v75_crossplay.py (was 3.0 / -3.0).
# This is what makes RL_VALUE_SCALE=2.0 correct rather than saturating: with the
# milestone schedule summing to 1.0, max |return| = WIN_REWARD + 1.0 = exactly
# 2.0, so the critic's tanh bound matches the reward range it has to predict --
# no impossible range wasted, nothing clipped. Changing either one without the
# other re-breaks that pairing; _check_value_scale() re-derives it at startup.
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
# The schedule sums to 1.00, which is load-bearing twice over: it sets max
# |return| = WIN_REWARD + 1.0 = 2.0 (matching RL_VALUE_SCALE), and v75 asserts it
# as "shaping must not outrank the game result".
#
# WIN>DRAW>LOSS, verified by enumerating the extremes at WIN_REWARD=1.0 rather
# than by the inequality the v10.2 comment used to quote here (that formula did
# not account for the mirrored penalty and gave the wrong bound at small
# WIN_REWARD). Total return = outcome + my milestones - their milestones:
#     win   best +2.00 (6-0)   worst +1.32 (6-5)
#     draw       +0.00 -- a draw has EQUAL prize counts, so the zero-sum
#                          shaping cancels EXACTLY; there is no "best" draw
#     loss  best -1.32 (5-6)   worst -2.00 (0-6)
# Worst win (+1.32) still clears a draw (0.00), and a draw still clears the
# best loss (-1.32), so no inversion. Re-run that enumeration if either the
# schedule or WIN_REWARD changes -- the margin is 1.32 here, not huge.
PRIZE_MILESTONES = [float(x) for x in os.environ.get(
    "PRIZE_MILESTONES", "0.06,0.09,0.13,0.17,0.23,0.32").split(",")]
assert len(PRIZE_MILESTONES) == N_PRIZES, f"PRIZE_MILESTONES needs {N_PRIZES} comma-separated values"


def _check_value_scale():
    """Is the critic's tanh bound wide enough for the returns it must predict?

    value = RL_VALUE_SCALE*tanh(x/RL_VALUE_SCALE) is HARD-bounded to +-RL_VALUE_SCALE.
    If max |return| exceeds it, the critic cannot represent a decisive outcome
    at all -- it saturates, under-predicts every win, and that bias flows into
    every GAE advantage. The symptom is explained_var stalling well short of 1
    forever, which reads like "the critic is still learning" rather than "the
    critic is structurally unable to express the target". A one-line startup
    check is much cheaper than diagnosing that from a 10-hour curve.

    Deliberately a WARNING, not an assert: an intentional squash (accepting
    saturation on rare blowouts to get finer resolution near 0) is a legitimate
    choice. Being told is the point; being blocked is not."""
    max_ret = max(abs(WIN_REWARD), abs(LOSS_REWARD)) + sum(abs(m) for m in PRIZE_MILESTONES)
    ok = RL_VALUE_SCALE >= max_ret - 1e-9
    print(f"[value] RL_VALUE_SCALE={RL_VALUE_SCALE:.2f} vs max |return| {max_ret:.2f} "
          f"(|reward| {max(abs(WIN_REWARD), abs(LOSS_REWARD)):.2f} + milestones "
          f"{sum(abs(m) for m in PRIZE_MILESTONES):.2f})"
          + ("  OK" if ok else ""), flush=True)
    if not ok:
        print(f"[value] !! THE CRITIC CANNOT REACH ITS OWN TARGETS. tanh bounds it to "
              f"+-{RL_VALUE_SCALE:.2f} but returns run to +-{max_ret:.2f}, so every outcome "
              f"beyond the bound is clipped and systematically under-predicted -- "
              f"expect explained_var to stall. Fix by EITHER setting "
              f"WIN_REWARD=1.0 / LOSS_REWARD=-1.0 (v75's reward scale, max |return| "
              f"= 2.00, matches RL_VALUE_SCALE=2.0) OR raising RL_VALUE_SCALE to "
              f">= {max_ret:.2f} (keeps this file's WIN_REWARD={WIN_REWARD:.1f}).",
              flush=True)


DIAG_KEYS = ("prize_bonus_sum", "opp_prize_penalty_sum")

def _empty_diag():
    return {k: 0.0 for k in DIAG_KEYS}

# Resolved BEFORE IS_RESUME/LR/ENTROPY_COEF are read, because IS_RESUME must
# reflect whether a checkpoint was ACTUALLY found -- not just whether the
# RESUME_WEIGHTS env var happened to be set. If those two disagree, a run can
# silently resume from a checkpoint while using the fresh-run LR/entropy
# schedule meant for training from scratch.
# Derived from LEARNER_SLUG, not a hardcoded filename: the learner's BC
# checkpoint must be the one trained to pilot PILOT_DECK, and PILOT_DECK is
# itself resolved from LEARNER_SLUG (see the roster block). Spelling the name
# out twice is how those two silently diverge -- a checkpoint piloting a
# different list loads WITHOUT error and simply plays badly.
_resume_name    = os.environ.get(
    "RESUME_WEIGHTS", os.path.join(ASSET_DIR, "bc_models_v88_final", LEARNER_SLUG + ".pth"))
RESUME_WEIGHTS  = _find_weights(_resume_name) if _resume_name else None

IS_RESUME = RESUME_WEIGHTS is not None
# TEST FILE -- HARD GATE. The stock file only warns when the learner's BC
# checkpoint is missing, then trains from RANDOM INIT: a 7-hour run that looks
# normal in every log line and produces garbage. LEARNER_SLUG defaults to
# grimmsnarl_v1_grp, which HAS a deck in deployment_decks_v75.json but ships no
# .pth in bc_models_v85_final/, so this fires unless that file is actually
# present -- e.g. extracted from bc_models_v85_zeroinit_policy.zip.
# Set ALLOW_RANDOM_INIT=1 only if training from scratch is genuinely intended.
if not IS_RESUME and os.environ.get("ALLOW_RANDOM_INIT", "0") != "1":
    raise SystemExit(
        f"\nREFUSING TO START: no weights found for LEARNER_SLUG={LEARNER_SLUG!r}.\n"
        f"  looked for : {_resume_name}\n"
        f"  without it this trains from RANDOM INIT and the run is wasted.\n"
        f"  fix: supply that .pth, or set LEARNER_SLUG to one that exists,\n"
        f"       or set ALLOW_RANDOM_INIT=1 to proceed deliberately.\n")
LR                   = float(os.environ.get("LR", 5e-5))
LR_FINAL             = float(os.environ.get("LR_FINAL", 1e-5))
# 0 = decay starts immediately and ramps linearly across the WHOLE session,
# reaching LR_FINAL exactly at MAX_HOURS. NOTE: a value of exactly 1 here makes
# _decay_window (below) exactly 0, which trips its "<=0" fallback and pins
# lr_now to LR_FINAL from round 0 onward -- i.e. "decay never starts" reads as
# "already fully decayed", the opposite of what the name suggests. Keep this
# below 1 unless that fallback behavior is specifically what's wanted.
LR_DECAY_START_FRAC  = float(os.environ.get("LR_DECAY_START_FRAC", 0.1))
GRAD_CLIP        = 1.0
# 2000 = 300 live self-play (SELF_PLAY_GAMES_PER_ROUND) + 1700 to the COMBINED
# opponent pool (meta decks + MA archive, one Elo-weighted allocation -- see
# _round_split / _plan_excluding_self_play). Was CROSSPLAY_GAMES (309, the
# OPP_QUOTA sum), which was only ever the fallback when the launch environment
# didn't set GAMES_PER_ROUND -- the real runs always overrode it via env var,
# so the default disagreed with every comment in this file. Pinned to the
# actual operating value instead. An env var still overrides this.
GAMES_PER_ROUND  = int(os.environ.get("GAMES_PER_ROUND", 2250))
MAX_HOURS        = float(os.environ.get("MAX_HOURS", 10.0))
CHECKPOINT_EVERY = int(os.environ.get("CHECKPOINT_EVERY", 5))
# EVAL-CADENCE FIX: was 50, which at ~60 rounds per 10h run fired exactly ONCE
# (round 50). That left the peak ladder (shxp_peak1/2/3.pth) populated at most
# once and gave essentially no signal on whether the model was improving
# against the fixed start anchor across the run. 10 gives ~6 evals.
# CKPT_EVAL_GAMES cut 500 -> 250 to keep the added wall-clock modest, since
# this eval CONTENDS with collection for the same worker pool -- it is not
# free, and its cost is logged separately as `eval` in the round timing line.
CKPT_EVAL_EVERY  = int(os.environ.get("CKPT_EVAL_EVERY", 10))
EVAL_GAMES       = int(os.environ.get("EVAL_GAMES", 500))
CKPT_EVAL_GAMES  = int(os.environ.get("CKPT_EVAL_GAMES", 250))
EVAL_MAX_TURNS     = int(os.environ.get("EVAL_MAX_TURNS", 250))
EVAL_MAX_DECISIONS = int(os.environ.get("EVAL_MAX_DECISIONS", 2000))
TRAIN_MAX_TURNS    = int(os.environ.get("TRAIN_MAX_TURNS", 250))
PLAYOFF_GAMES    = int(os.environ.get("PLAYOFF_GAMES", 500))
FINAL_EVAL       = bool(int(os.environ.get("FINAL_EVAL", "1")))
# 4 (user request). Was 1; v75's crossplay file uses 2.
#
# WHY 1 WAS SAFE TO LEAVE: v10.2 pinned this at 1 for two reasons, and BOTH have
# since been fixed, so the original argument no longer applies --
#   * "extra epochs are unmonitored": clip_frac/approx_kl are now accumulated
#     PER EPOCH (cf_sum[_epoch]/kl_sum[_epoch]) and the round log prints one
#     pair per epoch, so 4 epochs give clip_frac_e0..e3 and approx_kl_e0..e3.
#   * "extra epochs reuse the same gradients": minibatches used to be built once
#     and merely reordered, so every epoch saw the same batch-mates. They are now
#     re-dealt every epoch with a random tie-break inside MB_LEN_BUCKET-wide
#     bands (see _make_minibatches), so each pass is a genuinely new partition.
# v75's own rationale for >1 is the positive case: the clip term does no work
# until the policy has moved off the data-collecting policy, so a single pass
# leaves the ratio at ~1 and the clipping inert -- it is policy gradient with
# extra steps, not PPO.
#
# WHAT TO WATCH AT 4: ppo_update freezes ONE lp_old baseline for all four
# passes, and clipping bounds the per-sample gradient, not the optimizer's
# cumulative travel. Drift compounds across epochs. approx_kl_e3 is the number
# that tells you whether 4 is too many -- if it climbs steeply relative to
# approx_kl_e0, or clip_frac_e3 approaches 1, the later passes are training
# against a stale baseline and this should come down to 2.
PPO_EPOCHS       = int(os.environ.get("PPO_EPOCHS",   4))
# Opponents get FEWER epochs per update than the learner (user request) --
# same buffer, same minibatching, just fewer passes over it before the
# ReZero-gated opponent moves on. See ppo_update's `epochs` param and
# _opp_train_all's call site.
OPP_PPO_EPOCHS   = int(os.environ.get("OPP_PPO_EPOCHS", 2))
CLIP_EPS         = float(os.environ.get("CLIP_EPS",   0.2))
VALUE_COEF       = float(os.environ.get("VALUE_COEF", 0.8))
ENTROPY_COEF     = float(os.environ.get("ENTROPY_COEF", 0.01))
ENTROPY_COEF_FINAL = float(os.environ.get("ENTROPY_COEF_FINAL", 0.001))
# Flat minibatch size cap, nothing derived from sample count or a target
# step count -- every ppo_update call (learner and opponents alike) chunks
# its samples into MINIBATCH_SIZE-sized pieces, full stop.
MINIBATCH_SIZE = int(os.environ.get("MINIBATCH_SIZE", 2048))
# Width of the length-bucket _make_minibatches groups samples into (see that
# function, below ppo_update). Grouping by EXACT action count left the tie
# pool at each count too thin for the random tie-break to actually reallocate
# samples across minibatches between epochs -- with many distinct action
# counts and few samples sharing any single one, each epoch's minibatches
# ended up holding close to the SAME samples, just reordered. Widening the
# grouping key to a bucket of this many action-count values gives the
# tie-break a much bigger pool per bucket to permute within, at the cost of
# up to this many extra padding slots per sample (small next to the
# MINIBATCH_SIZE=2048 batches themselves).
MB_LEN_BUCKET = int(os.environ.get("MB_LEN_BUCKET", 8))


# WORKER COMMIT BUDGET -- N_WORKERS and XP_CACHE_MAX must be chosen TOGETHER;
# changing one without redoing this math is what previously wedged the box.
# MEASURED on this machine: commit limit ~39.6GB, of which ~21.6GB is fixed
# (main process ~8.7GB after its one-time allocator ramp plateaus, plus ~12.9GB
# OS/other baseline). That leaves ~18GB, and targeting ~75% overall system
# commit means keeping workers to roughly ~8GB.
#
#   per worker = XP_CACHE_MAX x 80MB (cache) + ~1500MB (torch/python baseline)
#              = 12 x 80MB + 1500MB = ~2.46GB
#   x 4 workers = ~9.8GB  ->  ~9.8 + 21.6 = ~31.4GB of 39.6GB = ~79%
#
# 4 workers with a 12-deck cache is the chosen point: it covers the MEASURED
# per-worker peak of ~10 distinct checkpoints (see XP_CACHE_MAX) so steady-
# state reloads go to zero, while still running 2x the workers the never-evict
# alternative would allow (XP_CACHE_MAX=26 forces N_WORKERS=2 on the same
# budget). _check_worker_commit_budget() re-derives this at startup
# against the LIVE commit limit and warns if the box disagrees with these
# assumptions, so a different machine surfaces the mismatch immediately
# instead of silently paging itself to death mid-run.
N_WORKERS           = int(os.environ.get("N_WORKERS", 4))
# Fraction of the TOTAL system commit limit the projected footprint may reach
# before the startup check warns.
WORKER_COMMIT_WARN_FRACTION = float(os.environ.get("WORKER_COMMIT_WARN_FRACTION", 0.85))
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
# ELO FIX (user request): replace OPP_QUOTA's static, ladder-frequency-based
# per-round game allocation with a LIVE Elo rating per opponent deck, so
# opponents currently harder for the learner get MORE games each round and
# opponents the learner has mastered get fewer. OPP_QUOTA itself is untouched
# and still used for: the list of valid opponent slugs, OPP_CKPT, and
# build_field_plan (the end-of-run playoff eval -- deliberately still uniform/
# static, since an unbiased "how good are you against the real field" metric
# should NOT be skewed by the same curriculum that shaped training).
#
# Mechanics: opponent MODELS are frozen BC clones -- their true skill never
# changes -- so what's tracked is each opponent's Elo AS MEASURED FROM GAMES
# AGAINST THE LEARNER, which is inherently relative. An opponent the learner
# is currently losing to keeps gaining rating (score=1 losses for the
# opponent); as the learner improves and starts winning more, that same
# opponent's tracked rating drifts back down on its own -- no separate
# "has this been solved" detector needed, the allocation self-corrects as a
# natural side effect of standard Elo bookkeeping.
#
# Persisted like anneal state (JSON in OUT_DIR) so a resumed session continues
# the same rating history instead of resetting every opponent to a flat prior.
# ============================================================================
ELO_STATE_NAME = "shxp_elo.json"
ELO_INITIAL  = float(os.environ.get("ELO_INITIAL", 1500.0))
ELO_K        = float(os.environ.get("ELO_K", 16.0))
# Every deck's floor share of each round's non-self-play budget, before the
# Elo-weighted remainder is added on top -- keeps the model from ever fully
# losing recent data on an opponent it currently beats easily (which would
# both stop the rating from ever being allowed to correct back up if that
# opponent becomes relevant again, and risks slow regression on that matchup
# from zero refresher games). 0.3 means 30% of the round is split dead-even
# across all 26 decks; the other 70% is where Elo actually drives allocation.
ELO_FLOOR_FRACTION = float(os.environ.get("ELO_FLOOR_FRACTION", 0.3))
# Ceiling on how far the Elo-weighted 70% may concentrate, as a MULTIPLE of a
# deck's even-split baseline share (other_total / 26). Without a cap, that 70%
# is distributed strictly proportional to min-subtracted Elo excess with no
# ceiling, so a single deck that spikes in rating can absorb most of the round
# -- the floor only guarantees each OTHER deck ~1.15% (30%/26), which is not
# enough to prevent the learner over-training on its single worst matchup and
# regressing against decks it had already handled. 2.75x means no opponent can
# exceed ~10.6% of the round's meta games; clipped excess is redistributed
# proportional to the remaining headroom of the uncapped decks.
ELO_MAX_SHARE_MULT = float(os.environ.get("ELO_MAX_SHARE_MULT", 2.75))
# Reference game count a deck's update is scaled TOWARD -- a deck played this
# many times (or more) this round gets ~full-weight rating movement; fewer
# games scales the update down proportionally (see CONFIDENCE SCALING in
# _update_elo_from_games). Without this, a thin/noisy sample (a deck the
# allocation formula has already squeezed to a handful of games) moves that
# deck's rating exactly as much as a well-sampled one, and since allocation is
# ratio-based, that noise gets outsized leverage over the NEXT round's split.
ELO_CONF_REFERENCE_GAMES = int(os.environ.get("ELO_CONF_REFERENCE_GAMES", 40))


def _load_elo_state(opp_slugs):
    p = os.path.join(OUT_DIR, ELO_STATE_NAME)
    if os.path.exists(p):
        with open(p, "r", encoding="utf-8") as f:
            d = json.load(f)
        elo = {s: float(d["opponents"].get(s, ELO_INITIAL)) for s in opp_slugs}
        return elo, float(d.get("learner", ELO_INITIAL)), True
    return {s: ELO_INITIAL for s in opp_slugs}, ELO_INITIAL, False


def _save_elo_state(elo, learner_elo):
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, ELO_STATE_NAME), "w", encoding="utf-8") as f:
        json.dump({"opponents": elo, "learner": learner_elo}, f, indent=2)


def _elo_expected(elo_a, elo_b):
    return 1.0 / (1.0 + 10.0 ** ((elo_b - elo_a) / 400.0))


def _update_elo_from_games(elo, learner_elo, game_stats, k=ELO_K):
    """BATCH Elo update, one per opponent per round, against round-start
    ratings (unchanged from the magnitude fix).

    CONFIDENCE SCALING (new): a deck's update magnitude is scaled by how many
    games were actually played against it this round, relative to
    ELO_CONF_REFERENCE_GAMES. A deck played 112 times this round gets ~full
    weight; one played 17 times gets ~17/40 = 0.425x. Without this, a thin,
    noisy sample moves a deck's rating exactly as much as a well-sampled one
    -- and since the allocation formula is ratio-based, that noise then has
    outsized leverage over next round's game split for exactly the decks
    least able to support a confident estimate.

    Draws and live self-play (won is None) contribute nothing. UNIFIED POOL
    (user request): archived-self slugs are NO LONGER excluded here -- they
    are seeded into `elo` at ELO_INITIAL the moment each snapshot is created
    (see the archive-snapshot block in main()), so as regular members of this
    dict they now get rated by this same function exactly like meta decks.
    The `slug not in elo` guard itself is unchanged code -- it now simply
    never fires for a real archive slug, since one always exists in `elo` by
    the time any game against it could be reported here. It still correctly
    skips anything that was never seeded (a defensive fallback, not the
    primary archive-exclusion mechanism it used to be)."""
    per_opp = {}
    for won, slug in game_stats:
        if won is None or slug not in elo:
            continue
        a = per_opp.setdefault(slug, [0, 0])  # [wins, games]
        a[0] += won
        a[1] += 1
    new_elo = dict(elo)
    learner_delta = 0.0
    for slug, (w, g) in per_opp.items():
        s_learner = w / g
        e_learner = _elo_expected(learner_elo, elo[slug])
        conf = min(g / ELO_CONF_REFERENCE_GAMES, 1.0)
        d = k * conf * (s_learner - e_learner)
        learner_delta += d
        new_elo[slug] = elo[slug] - d
    return new_elo, learner_elo + learner_delta


# LIVE mirror self-play (learner vs its CURRENT weights), as a fixed count
# rather than a share of the opponent pool. It used to be just
# OPP_QUOTA[SELF_SLUG]'s weight (8) inside the ~309-total quota pool, so
# its real per-round count silently scaled with GAMES_PER_ROUND -- at the
# operating size of 1700 that would drift to ~44 games rather than staying at
# a deliberate number. Pinned here instead, independent of GAMES_PER_ROUND --
# see _build_collect_args/collect_games for where it is spliced in.
# OPP_QUOTA[SELF_SLUG]'s own value is now VESTIGIAL (still present, but
# never read for game counts).
#
# This is DISTINCT from archived-self below: this plays the current weights
# (no checkpoint load, no cache slot, and both sides are the learner so there
# is no meaningful win/loss); archived-self plays FROZEN PAST snapshots.
#
# Operating config: GAMES_PER_ROUND=2000 = 300 self-play (this constant) +
# 1700 to the COMBINED opponent pool (meta decks + MA archive together, see
# _round_split / _plan_excluding_self_play). Self-play is still a fixed
# count, independent of the combined pool's size -- if GAMES_PER_ROUND is set
# differently, self-play stays fixed and the combined pool absorbs whatever's
# left.
SELF_PLAY_GAMES_PER_ROUND = int(os.environ.get("SELF_PLAY_GAMES_PER_ROUND", 300))

# ============================================================================
# MA ARCHIVE -- past-self snapshots as real opponents.
#
# Round snapshots (shxp_<round>.pth) were being written, pruned to the last 5,
# and then never used for anything: nothing in the training loop ever loaded
# one back as an opponent, so the model never played any past version of
# itself. The pruning loop is gone (archive is uncapped for this single
# continuous time-bounded run), and archive members now compete for games
# through the SAME mechanism as meta decks.
#
# UNIFIED POOL (user request): archive members are no longer a separately
# even-split, separately-budgeted carve-out. They are full participants in
# _plan_excluding_self_play's Elo-weighted allocation, alongside the 26 meta
# decks, sharing ONE combined game budget. A snapshot the learner is
# currently losing to gets MORE games, exactly like a hard meta deck would --
# not a fixed, strength-blind even split anymore.
#
# Each new archive member's Elo is SEEDED AT ELO_INITIAL (1500) the moment
# it's created (see the archive-snapshot block in main()), and -- because it
# then just lives in the same `elo` dict as every meta deck -- it is rated by
# the ordinary _update_elo_from_games path and reset by
# _elo_reset_after_opp_update on the same OPP_TRAIN_EVERY cadence as
# everything else. No special-casing needed for either; both fall out of
# "archive slugs are regular members of `elo` now."
#
# These load through the same get_opp_from_path/_XP_CACHE path as meta decks
# and COUNT AGAINST XP_CACHE_MAX (see that constant's per-worker deck math,
# which already includes them).
#
# NOTE on unbounded growth: safe only because this is a single continuous
# time-bounded run. Snapshot cadence is OPP_TRAIN_EVERY (user request: taken
# just before each synchronized opponent update, see main()), not
# CHECKPOINT_EVERY -- e.g. ~2-3 snapshots over a 60-round run at the default
# OPP_TRAIN_EVERY=25, versus the ~12 a CHECKPOINT_EVERY=5 cadence would have
# produced. If this ever becomes a resumed multi-session setup, the archive
# needs a cap or a pruning policy again.


# ============================================================================
# MEMORY FIX 4 -- commit-headroom + sample-footprint visibility.
#
# The run that wedged did so silently: Windows COMMIT (not physical RAM) was
# the binding limit, and once it ran out every process just blocked on paging.
# From the outside that looked identical to "still working" -- alive PIDs,
# no traceback, no log line -- and physical RAM even read as ~10 GB FREE,
# because everything had already been evicted to the pagefile. These two
# numbers make that state visible one round ahead of time instead.
# ============================================================================
def _commit_stats():
    """(committed_MB, limit_MB, pct_used) for the whole system, or None.
    Uses GlobalMemoryStatusEx: ullTotalPageFile/ullAvailPageFile are the
    COMMIT LIMIT and commit headroom -- NOT physical RAM, which is the
    distinction the wedged run turned on."""
    try:
        import ctypes
        class _MS(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
        st = _MS(); st.dwLength = ctypes.sizeof(_MS)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
            return None
        limit = st.ullTotalPageFile / (1024 * 1024)
        avail = st.ullAvailPageFile / (1024 * 1024)
        used = limit - avail
        return used, limit, (100.0 * used / limit if limit else 0.0)
    except Exception:
        return None


# Section 9: externally-measured constant this file's own memory log has
# already reported ("samples NNN MB (2436 B/sample)"), reused here as the
# startup-time estimate for the opponent-buffer projection below -- no live
# samples exist yet at startup, so unlike the per-round _sample_bytes() this
# cannot be measured fresh each time. Same role as OPP_MODEL_COMMIT_MB /
# WORKER_BASE_COMMIT_MB just above: an externally-measured constant feeding
# the startup projection.
SAMPLE_BYTES_EST = float(os.environ.get("SAMPLE_BYTES_EST", 2436.0))
# One opponent's resident training footprint during its update: the model
# clone plus dense-Adam + SparseAdam moment buffers (2 extra buffers/param
# beyond the raw weights). Coarser than the other budget constants -- if a
# specific measurement is taken later, replace this rather than tune blindly.
OPP_TRAIN_TRANSIENT_MB = float(os.environ.get("OPP_TRAIN_TRANSIENT_MB", 400.0))


def _check_worker_commit_budget():
    """Startup sanity check for the N_WORKERS/XP_CACHE_MAX pair.

    The wedge this guards against is silent by construction: once Windows
    COMMIT (not physical RAM) runs out, every process blocks on paging with
    alive PIDs, no traceback, and ~0% CPU -- indistinguishable from "still
    working" without external tooling. N_WORKERS and XP_CACHE_MAX are derived
    together against MEASURED constants (see their comments), so this re-runs
    that same arithmetic against the LIVE commit limit at startup and says so
    loudly if this machine does not match the assumptions those defaults were
    picked under.

    v10.2 section 9: extends this SAME arithmetic (not a parallel check) with
    two new consumers that did not exist in v9.2 -- the opponent sample
    buffers (worst case: every slug simultaneously at its OPP_BUFFER_MAX cap)
    and one opponent's transient training footprint (the worker pool is
    persistent across rounds, so this lands ON TOP of whatever workers are
    already holding, not in isolation)."""
    cache_mb  = XP_CACHE_MAX * N_WORKERS * OPP_MODEL_COMMIT_MB
    base_mb   = N_WORKERS * WORKER_BASE_COMMIT_MB
    worker_mb = cache_mb + base_mb
    opp_buf_mb = (len(_OPP_SLUGS) * OPP_BUFFER_MAX * SAMPLE_BYTES_EST / (1024 * 1024)
                  if TRAIN_OPPONENTS else 0.0)
    opp_train_mb = OPP_TRAIN_TRANSIENT_MB if TRAIN_OPPONENTS else 0.0
    total_new_mb = worker_mb + opp_buf_mb + opp_train_mb
    cs = _commit_stats()
    if not cs:
        print(f"[budget] projected worker commit ~{worker_mb/1024:.1f} GB "
              f"({N_WORKERS}w x [{XP_CACHE_MAX} x {OPP_MODEL_COMMIT_MB:.0f}MB cache + "
              f"{WORKER_BASE_COMMIT_MB/1024:.1f}GB base]) + opp buffers "
              f"<={opp_buf_mb/1024:.1f} GB + opp training ~{opp_train_mb:.0f} MB "
              f"-- commit limit unavailable, cannot verify", flush=True)
        return
    used_mb, limit_mb, _ = cs
    # `used_mb` right now already includes this process and the OS baseline,
    # but NOT the workers (the pool has not been created yet), so projected
    # total is current + workers + opponent buffers + opponent training.
    projected_mb = used_mb + total_new_mb
    frac = projected_mb / limit_mb if limit_mb else 0.0
    msg = (f"[budget] {N_WORKERS} workers x [{XP_CACHE_MAX} x {OPP_MODEL_COMMIT_MB:.0f}MB cache + "
           f"{WORKER_BASE_COMMIT_MB/1024:.1f}GB base] = {worker_mb/1024:.1f} GB")
    if TRAIN_OPPONENTS:
        msg += (f" + opp buffers <={opp_buf_mb/1024:.1f} GB "
                f"({len(_OPP_SLUGS)} slugs x {OPP_BUFFER_MAX} x {SAMPLE_BYTES_EST:.0f}B) "
                f"+ opp training ~{opp_train_mb:.0f} MB")
    msg += (f" | now {used_mb/1024:.1f} GB -> projected {projected_mb/1024:.1f}/{limit_mb/1024:.1f} GB "
            f"({100*frac:.0f}% of commit limit)")
    if frac > WORKER_COMMIT_WARN_FRACTION:
        print(msg + f"\n[budget] !! ABOVE the {100*WORKER_COMMIT_WARN_FRACTION:.0f}% warn threshold -- "
                    f"lower N_WORKERS / XP_CACHE_MAX / OPP_BUFFER_MAX / GAMES_PER_ROUND, "
                    f"or this run risks the silent page-thrash wedge (alive PIDs, ~0% CPU, "
                    f"no traceback).", flush=True)
    else:
        print(msg + "  OK", flush=True)


def _self_commit_mb():
    """This process's OWN private commit (PagefileUsage), via
    GetProcessMemoryInfo -- separates 'is it the main process growing' from
    'is it the worker pool growing', which _commit_stats() (system-wide)
    can't distinguish on its own."""
    try:
        import ctypes, ctypes.wintypes as wt
        class _PMC(ctypes.Structure):
            _fields_ = [("cb", wt.DWORD), ("PageFaultCount", wt.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
        # Explicit argtypes/restype -- without these, ctypes assumes c_int
        # (32-bit) for both the HANDLE return of GetCurrentProcess and the
        # BOOL return of GetProcessMemoryInfo, which silently produced 0.0 in
        # testing on this 64-bit interpreter rather than raising.
        _GCP = ctypes.windll.kernel32.GetCurrentProcess
        _GCP.restype = wt.HANDLE
        _GPMI = ctypes.windll.psapi.GetProcessMemoryInfo
        _GPMI.argtypes = [wt.HANDLE, ctypes.POINTER(_PMC), wt.DWORD]
        _GPMI.restype = wt.BOOL
        c = _PMC(); c.cb = ctypes.sizeof(c)
        h = _GCP()
        if not _GPMI(h, ctypes.byref(c), c.cb):
            return None
        return c.PagefileUsage / (1024 * 1024)
    except Exception:
        return None


def _sample_bytes(samples, n_probe=256):
    """Approximate per-sample RAM footprint (bytes), from the numpy buffers a
    frozen SparseVector actually holds. Sampled, not exhaustive -- this runs
    every round and the list can hold ~1M entries."""
    if not samples:
        return 0.0
    step = max(1, len(samples) // n_probe)
    probe = samples[::step][:n_probe]
    tot = 0
    for s in probe:
        for sv in (s.sv_enc, s.sv_dec):
            for arr in (sv.index, sv.value, sv.offset):
                tot += getattr(arr, "nbytes", 0)
    # +~450B/sample of Python object overhead (RSample + 6 ndarray headers)
    return tot / len(probe) + 450.0


# ============================================================================
# Training-curve logging + live PNG plots (policy/value/entropy loss).
# Same persist-and-resume pattern as TrueSkill/anneal state above: the CSV is
# searched for via _find() so a re-attached out/ dataset picks up where the
# last session's curve left off instead of restarting the x-axis at 0 -- round
# and game counts here are CUMULATIVE across every session, not per-session.
# Three separate PNGs (never one combined plot) so each metric gets its own
# y-axis scale instead of being squashed by the other two.
# ============================================================================
# changes.md CSV note: the backport ADDS columns (prize shaping, trunc, rec_err,
# trained_d/grown_d). Appending those to an existing v1 file would silently
# shift every column in the rows already written -- v80 hit this and answered it
# by writing a new filename, which is what this does. The old file is still READ
# for curve continuity (read-only, so nothing shifts) and never written again.
METRICS_LOG_NAME = "shxp_metrics_v2.csv"
METRICS_LOG_NAME_LEGACY = "shxp_metrics.csv"
# Long-format per-opponent log: one row per (round, slug) instead of one wide
# column per opponent, so it stays valid if OPP_QUOTA's roster ever changes
# composition. Append-only, same persist-across-sessions pattern as the main
# metrics CSV -- no in-memory history is kept for this one since nothing plots
# it live, it's purely for post-hoc analysis (pandas groupby/pivot on `slug`).
PER_OPP_METRICS_LOG_NAME = "shxp_per_opp_metrics.csv"
PLOT_EVERY = int(os.environ.get("PLOT_EVERY", 1))


def _load_metrics_history():
    # SCOPED to OUT_DIR (see _load_anneal_state) -- never adopt another run's curve.
    # Reads the v2 file if present, else falls back to the legacy one so a run
    # resumed across the backport keeps ONE continuous x-axis instead of
    # restarting at 0. DictReader + the .get() fallbacks below mean the older,
    # narrower header loads without a KeyError.
    p = os.path.join(OUT_DIR, METRICS_LOG_NAME)
    if not os.path.exists(p):
        p = os.path.join(OUT_DIR, METRICS_LOG_NAME_LEGACY)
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
# enumerate_actions / ENUM_CAP / GROUP_CAP now come from bc_common_v75 (see
# the v75 encoder/decoder block above). The semantics are unchanged from
# v10.2: every subset size minCount..maxCount up to ENUM_CAP=1024 raw combos,
# deduplicated into at most GROUP_CAP=128 distinct decoder groups.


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
    # TEST FILE: two extra slots, both write-only diagnostics.
    # v80 MID-RESOLUTION GAE FIX: `mid` is NOT a diagnostic -- it is read by the
    # GAE substitution in play_one_game and by the value-loss mask in
    # ppo_update. See _v80_mid_resolution_note below.
    __slots__ = ("sv_enc", "sv_dec", "action", "cost", "ret", "val", "log_prob_old",
                 "mc_ret", "turn", "mid")
    def __init__(self, sv_enc, sv_dec, action, log_prob_old=0.0, val=0.0, turn=0,
                 mid=False):
        self.sv_enc = sv_enc; self.sv_dec = sv_dec; self.action = action
        self.cost = 0.0; self.ret = 0.0; self.val = val; self.log_prob_old = log_prob_old
        self.mc_ret = 0.0; self.turn = turn; self.mid = mid


# ============================================================================
# v80 MID-RESOLUTION GAE FIX  (v80_mid_resolution_gae_fix.md)
#
# THE PROBLEM. The engine exposes ONE card's resolution as SEVERAL selections.
# Between them the board is PARTIALLY APPLIED -- the cost is paid but the
# benefit has not arrived, or the reverse -- so the critic reads a board that
# does not correspond to any real position and V moves when nothing has
# happened. Measured on grimmsnarl_v79.pth, Buddy-Buddy Poffin (effect=1086):
#
#   entry 4  Main     effect=None   hand(6) bench=1   V +0.0036
#   entry 5  ToBench  effect=1086   hand(5) bench=1   V -0.1117  <- Poffin gone,
#   entry 6  Main     effect=None   hand(5) bench=3   V +0.0113     nothing gained
#
# and the credit that falls out of it is INVERTED:
#   delta(4) = 0.995*(-0.1117) - (+0.0036) = -0.1147   <- PLAYING the card
#   delta(5) = 0.995*(+0.0113) - (-0.1117) = +0.1229   <- the FORCED follow-up
# Playing the card is punished; the pick that playing it forced is rewarded.
# Systematic, not noise -- it repeats on every staged effect. The direction is
# not always a dip: Munkidori heals BEFORE placing its counter, so its
# intermediate states read better than reality and V rises instead.
#
# SCALE: 36.1% of decisions (355 of 984 over 6 replays); 89.6% of those are
# real choices averaging 3.85 options. Munkidori (~115) and Marnie's Grimmsnarl
# (~70) are over half of it.
#
# DETECTION is `select.effect is not None`. Note that `select.context` is NOT a
# reliable marker and must not be substituted for it -- ToHand splits 119
# effect-set vs 31 effect-None (the 31 are taking a prize after a KO, a game
# rule), and Switch splits 15/11 (Boss's Orders vs a plain retreat).
#
# THE FIX is semi-MDP framing: V is defined at ENCLOSING decisions and
# sub-steps INHERIT it, so delta across a resolution is ~0 instead of +-0.11.
# It is a training-loop change only -- no encoder change, no re-extraction, no
# trunk retrain -- so it is independent of the v85 layout work.
#
# REJECTED ALTERNATIVE (do not reintroduce): telling the ENCODER about it via a
# mid-resolution flag + context one-hot + effect STATIC block. That leaves the
# misleading board in place and asks the model to learn a compensating
# correction from it -- a hint, not a fix -- and it is redundant once these
# states never have their V used and never enter the value loss.
# ============================================================================
def _v80_mid_resolution_note():
    """Documentation anchor for the three sites this fix touches:
         1. reinforce_agent      -- records RSample.mid from select.effect
         2. play_one_game        -- substitutes the inherited value before GAE
         3. ppo_update           -- masks mid states out of the VALUE loss only
       They must move together; any one alone is worse than none."""


def reinforce_agent(obs_dict, your_deck, model, greedy=False, obs_obj=None, hist=None,
                    dtr=None, temp=None):
    """v85: `hist` is a TurnMemory.features() dict and `dtr` the DeckTracker,
    both for THIS side (see play_one_game).

    Passing either as None is LEGAL and silently yields zeros for that block
    rather than raising -- which is exactly why every call site in this file
    threads both through. The v75 lineage measured 5% instead of 53% when the
    history the model saw at play time disagreed with the one it was trained on,
    and `deck_state` is the same trap one layer down: omitting it costs the v81
    deck token (depletion + prize deduction) with no error anywhere. Do not add
    a call site that silently omits either.

    `temp`: which side's sampling temperature to apply (LEARNER_TEMP vs
    OPP_TEMP). Defaults to LEARNER_TEMP -- callers acting for an opponent MUST
    pass OPP_TEMP explicitly (see play_one_game), or that side silently samples
    at the learner's temperature instead of its own."""
    _t = LEARNER_TEMP if temp is None else temp
    obs = obs_obj if obs_obj is not None else to_observation_class(obs_dict)
    # v85 encode(): the DeckTracker needs the deck as a multiset, and the
    # tracker is per-SEAT, so this is computed here rather than cached globally.
    _ds = dtr.features(obs, collections.Counter(your_deck)) if dtr is not None else None
    actions = enumerate_actions(obs)
    # changes.md #21: both caps DROP LEGAL ACTIONS and neither said so. Hitting
    # the cap exactly is the signal -- enumerate_actions stops emitting at
    # ENUM_CAP raw combinations and get_decoder_input at GROUP_CAP distinct
    # groups, so a count sitting exactly on the cap means the list was cut,
    # not that it happened to end there. Counted, never raised: a truncated
    # menu is still playable, it just may not contain the best line.
    if len(actions) >= ENUM_CAP:
        _TRUNC["enum"] += 1
    sv_enc = enc_input(obs, your_deck, hist=hist, deck_state=_ds)
    sv_dec, group_actions = dec_input(obs, actions, your_deck)
    if len(group_actions) >= GROUP_CAP:
        _TRUNC["group"] += 1
    with torch.no_grad():
        scores, value = policy_scores(sv_enc, sv_dec, model)
        probs = torch.softmax(scores / _t, dim=0)   # TEST: temperature (per-side)
    a = int(torch.argmax(probs)) if greedy else int(torch.multinomial(probs, 1))
    lp = float(torch.log(probs[a].clamp_min(1e-9)))
    try:
        _turn = int(obs_dict["current"]["turn"])   # TEST: for EV phase bucketing
    except Exception:
        _turn = 0
    # v80 MID-RESOLUTION GAE FIX, site 1 of 3 (see _v80_mid_resolution_note).
    # `select.effect is not None` is the detector -- NOT select.context, which
    # the measurement shows is unreliable in both directions (ToHand is 119
    # effect-set vs 31 effect-None, and those 31 are a game rule, not a card).
    # Defaults to False on any read failure: a missed flag degrades to today's
    # behaviour for that one decision, whereas a spurious True would erase a
    # real value transition.
    try:
        _mid = getattr(obs.select, "effect", None) is not None
    except Exception:
        _mid = False
    return group_actions[a][0], RSample(sv_enc, sv_dec, a, lp, val=float(value),
                                        turn=_turn, mid=_mid)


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
    # v75 HISTORY WORD: one tracker PER SIDE. A player only ever observes its
    # own decision points and never sees the opponent's turn unfold, so "what
    # happened during their turn" is recovered by diffing this side's last
    # observation of its previous turn against its first observation of this
    # one. A shared tracker would interleave both players' turn boundaries and
    # produce garbage for both. Fresh per game -- no reset() needed.
    _tr = {0: TurnMemory(), 1: TurnMemory()}
    # v85: one DeckTracker per SEAT too, same lifecycle as the TurnMemory above
    # (fresh per game, never shared between sides). It feeds get_encoder_input's
    # deck_state -- the v81 deck token. A shared instance would mix both
    # players' deck knowledge, which is exactly the leak the per-seat design
    # exists to prevent.
    _dtr = {0: DeckTracker(), 1: DeckTracker()}
    steps = [] if log else None
    known_hand = {0: None, 1: None}
    revealed_prizes = {0: [], 1: []}
    # FIX 20: obs["logs"] is the full CUMULATIVE log from game start, not a
    # per-decision delta -- rescanning it whole every decision re-appended
    # every previously-seen prize reveal, duplicating entries. This cursor
    # tracks how much of the log has already been scanned so each decision
    # only walks the NEW entries since the last look.
    _prize_scan_cursor = 0
    diag = _empty_diag()
    # v10.2: the OPPONENT side's prize shaping is credited into a THROWAWAY
    # diag so the logged prize_bonus_sum / opp_prize_penalty_sum keep their
    # v9.2 meaning ("shaping applied to the learner"). The shaping is zero-sum,
    # so pooling both sides into one diag would make it read ~0 and hide a
    # real imbalance. The opponent's samples still get their own .cost
    # credited normally -- only this DIAGNOSTIC accumulator is separated.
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
        # observe() BEFORE encoding: the tracker's turn-boundary bookkeeping has
        # to see this observation to answer "what happened last turn", and
        # get_encoder_input consumes the answer in the same breath.
        _tr[side].observe(obs_cls)
        selected, s = reinforce_agent(obs, _deck_for[side], actor, obs_obj=obs_cls,
                                      hist=_tr[side].features(obs_cls, card_table),
                                      dtr=_dtr[side],
                                      temp=(OPP_TEMP if is_opp else LEARNER_TEMP))
        # record_action AFTER choosing: attacks used and cards played are facts
        # no later observation diff can recover. Guarded because a malformed
        # option index must not kill a 2000-game round over one bad history slot.
        if selected:
            try:
                _tr[side].record_action(obs_cls, selected, _ATTACK_FEATS)
            except Exception:
                # changes.md #15: still swallowed -- one malformed option index
                # must not kill a 2000-game round -- but no longer INVISIBLE.
                # The action-sourced history slots are filled ONLY here, so a
                # persistent non-zero RECERR means they are dead for the whole
                # run with no error and nothing in the log.
                _TRUNC["record_action_err"] += 1
        if log:
            if detail == "full":
                pls = obs["current"].get("players") or []
                if side < len(pls):
                    known_hand[side] = pls[side].get("hand")
                _logs = obs.get("logs") or []
                for l in _logs[_prize_scan_cursor:]:
                    if l.get("type") == 6 and l.get("fromArea") == 6:
                        owner = l.get("playerIndex")
                        if owner in (0, 1):
                            revealed_prizes[owner].append(l.get("cardId"))
                _prize_scan_cursor = len(_logs)
                steps.append(_full_step(obs, selected, side, known_hand, revealed_prizes))
            else:
                steps.append(_lite_step(obs, selected, side))
        # v10.2 section 5: when opp_sample_list is given, the OPPONENT side
        # records samples too. reinforce_agent already computed that side's
        # log_prob_old and val using the OPPONENT's own model (`actor`), so
        # those samples are PPO-correct as they stand -- v9.2 simply discarded
        # them (the `if not is_opp:` guard this replaces).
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
            _logs = obs.get("logs") or []
            for l in _logs[_prize_scan_cursor:]:
                if l.get("type") == 6 and l.get("fromArea") == 6:
                    owner = l.get("playerIndex")
                    if owner in (0, 1):
                        revealed_prizes[owner].append(l.get("cardId"))
            _prize_scan_cursor = len(_logs)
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
        # v80 MID-RESOLUTION GAE FIX, site 2 of 3 (see _v80_mid_resolution_note).
        #
        # A mid-resolution board is a PARTIALLY-APPLIED TRANSACTION, not a
        # position, so the value function should not be asked about it. V is
        # defined at the enclosing decision and the sub-steps inherit it.
        #
        # WRITTEN BACK INTO seq[t].val, NOT into a local copy -- and this is the
        # one place this file differs from the doc's v79 snippet, which keeps a
        # local `v` list because its gae() is a standalone function. Here .val
        # is read AGAIN in ppo_update as `vals_old`, the advantage baseline
        # (adv = returns - vals_old, which recovers A_gae exactly because
        # ret = A_gae + val). Substituting only locally would leave ppo_update
        # subtracting the ORIGINAL misleading value from a return built on the
        # inherited one, so the inversion this fix removes from `delta` would
        # come straight back in `adv` -- with no symptom other than the same
        # bad credit. explained_var / ev_mc read the same field, so they stay
        # consistent too.
        #
        # i > 0 guard: the FIRST recorded decision has nothing to inherit from,
        # so it keeps its own value. Chaining v[t] = v[t-1] left-to-right is
        # what makes several CONSECUTIVE sub-steps (Munkidori is three
        # selections) all inherit the same enclosing value rather than each
        # inheriting a partially-applied neighbour.
        _n_mid = 0
        for t in range(T):
            if getattr(seq[t], "mid", False) and t > 0:
                seq[t].val = seq[t - 1].val
                _n_mid += 1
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
        # TEST FILE -- lambda-INDEPENDENT target. seq[t].ret is the lambda-return,
        # which is built FROM seq[t].val, so EV against it is partly the critic
        # grading itself (measured on v10.2: 0.62 reported vs 0.39 true).
        # mc_ret is the plain discounted sum of REALISED rewards -- no .val in it.
        # Truncation bootstraps off the critic exactly as the GAE path does.
        mc = 0.0
        for t in reversed(range(T)):
            if t == T - 1 and capped:
                mc = seq[t].val
                seq[t].mc_ret = mc
                continue
            r_t = seq[t].cost + (terminal if t == T - 1 else 0.0)
            mc = r_t + GAMMA * mc
            seq[t].mc_ret = mc
        # v10.2 routing: the learner's decisions go to sample_list, the
        # opponent's to opp_sample_list (caller keys it by slug). In live
        # self-play learner_side is None and BOTH sides ARE the learner, so
        # everything goes to sample_list exactly as in v9.2. Games against
        # archived-self also pass opp_sample_list=None (see
        # _play_games_worker), so archive opponents are never trained --
        # frozen by construction.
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
    # H8 FIX: samples' sv_enc/sv_dec are pre-frozen numpy arrays (SparseVector.
    # freeze()). Per-sample offsets are shifted by the running eb/db BEFORE
    # concatenation (each sample needs its OWN shift applied while its array is
    # still separate -- concatenating first and shifting after would apply one
    # shift to entries that each need a different one). np.concatenate merges
    # in C; this replaces list.extend() + torch.tensor(), which was measured at
    # 36-43% of update time because torch.tensor() cost scales with total data
    # volume converted, not call count -- and that data volume is unchanged by
    # minibatch padding (fix 8), so it had to be fixed independently of it.
    ei_parts = []; ev_parts = []; eo_parts = []; eb = 0
    di_parts = []; dv_parts = []; do_parts = []; db = 0
    n_words = [len(samples[i].sv_dec.offset) for i in sub]
    max_w = max(n_words) if n_words else 0
    for i in sub:
        se = samples[i].sv_enc
        eo_parts.append(se.offset + eb)
        ei_parts.append(se.index); ev_parts.append(se.value); eb += len(se.index)
        sd = samples[i].sv_dec
        do_parts.append(sd.offset + db)
        di_parts.append(sd.index); dv_parts.append(sd.value); db += len(sd.index)
        # Pad to max_w. An offset equal to the END of this sample's index block is
        # a zero-length bag, which EmbeddingBag(mode="sum") returns as a zero
        # vector -- so a padded slot performs no embedding lookup at all; it only
        # costs the (cheap) per-position decoder work that the rectangular shape
        # requires anyway.
        _pad_n = max_w - len(sd.offset)
        if _pad_n:
            do_parts.append(np.full(_pad_n, db, dtype=np.int32))
    ei = np.concatenate(ei_parts) if ei_parts else np.empty(0, dtype=np.int32)
    ev = np.concatenate(ev_parts) if ev_parts else np.empty(0, dtype=np.float32)
    eo = np.concatenate(eo_parts) if eo_parts else np.empty(0, dtype=np.int32)
    di = np.concatenate(di_parts) if di_parts else np.empty(0, dtype=np.int32)
    dv = np.concatenate(dv_parts) if dv_parts else np.empty(0, dtype=np.float32)
    do = np.concatenate(do_parts) if do_parts else np.empty(0, dtype=np.int32)
    pad_mask = None
    if max_w and min(n_words) != max_w:      # skip the tensor entirely when uniform
        _nw = torch.tensor(n_words, dtype=torch.int32, device=device)
        pad_mask = torch.arange(max_w, dtype=torch.int32, device=device).unsqueeze(0) >= _nw.unsqueeze(1)
    value, p = model(
        torch.from_numpy(ei).to(device),
        torch.from_numpy(ev).to(device),
        torch.from_numpy(eo).to(device),
        torch.from_numpy(di).to(device),
        torch.from_numpy(dv).to(device),
        torch.from_numpy(do).to(device),
        pad_mask=pad_mask)
    # pad_mask also returned: fix 16 needs it outside this function to normalize
    # entropy by the TRUE (unpadded) action count, not the batch's padded width.
    return value, p, pad_mask


# ============================================================================
# PPO update: clip-ratio actor loss + MSE critic loss + entropy bonus.
# ============================================================================
def ppo_update(model, optimizer, sparse_optimizer, samples, entropy_coef=None, temp=None, epochs=None):
    """`temp` MUST match whatever temperature collected `samples` (LEARNER_TEMP
    for the learner's own buffer, OPP_TEMP for an opponent's -- see
    _opp_train_all's call site). Mismatching it here silently invalidates the
    importance ratio: lp_old was stored at collection time under one T, and if
    this recompute uses a different T the "ratio" it produces is comparing two
    different distributions, not old-vs-new policy under the same one.

    `epochs` defaults to PPO_EPOCHS (the learner's own pass count). Opponents
    get fewer -- see _opp_train_all's call site, which passes OPP_PPO_EPOCHS
    explicitly. Unlike `temp`, getting this one wrong doesn't corrupt anything
    (lp_old/the ratio are recomputed fresh every epoch regardless of count) --
    it only changes how many gradient passes that buffer gets before being
    discarded, same lp_old-staleness tradeoff PPO_EPOCHS's own comment
    describes for the learner."""
    if entropy_coef is None:
        entropy_coef = ENTROPY_COEF
    _t = LEARNER_TEMP if temp is None else temp
    _epochs = PPO_EPOCHS if epochs is None else epochs
    if not samples:
        return {}
    n = len(samples)
    # FIX 12: clip_grad_norm_ below only covers this dense group -- sparse
    # gradients (the two EmbeddingBag weights) are excluded deliberately, since
    # clip_grad_norm_ isn't meant for sparse .grad tensors. Exploding gradients
    # are a transformer/head risk, which is exactly what stays covered.
    _dense_params = [p for pname, p in model.named_parameters() if "bag" not in pname]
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
    # === TEST DIAGNOSTIC A ==================================================
    _ev_mc = 0.0
    _ev_buckets = []
    try:
        _mc = torch.tensor([s.mc_ret for s in samples], dtype=torch.float32, device=device)
        _turns = torch.tensor([s.turn for s in samples], dtype=torch.int32, device=device)
        _mcv = float(_mc.var())
        _ev_mc = float(1.0 - (_mc - vals_old).var() / _mcv) if _mcv > 1e-12 else 0.0
        for _lo, _hi in ((1, 5), (5, 10), (10, 15), (15, 25), (25, 10 ** 9)):
            _m = (_turns >= _lo) & (_turns < _hi)
            _nb = int(_m.sum())
            if _nb < 200:
                continue
            _mb_, _vb_ = _mc[_m], vals_old[_m]
            _vv = float(_mb_.var())
            _eb = float(1.0 - (_mb_ - _vb_).var() / _vv) if _vv > 1e-12 else 0.0
            _ev_buckets.append((_lo, _hi, _nb, _eb, float(_mb_.std()),
                                float(_vb_.std()), float(_vb_.mean())))
    except Exception as _e:
        print(f"  [TEST] ev_mc diagnostic failed: {_e!r}", flush=True)
    # === end TEST DIAGNOSTIC A ==============================================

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
    #
    # REBUCKET FIX: the tie-break above was keyed on the EXACT action count, so
    # its reshuffling power was capped by however many samples happened to
    # share one exact count -- with PPO_EPOCHS=2 this meant epoch 1's
    # minibatches were, in practice, nearly the same GROUPS as epoch 0's, just
    # in a different order, since two samples with different exact counts can
    # never swap minibatches under an exact-count sort no matter how the tie
    # is broken. Grouping into MB_LEN_BUCKET-wide bands instead (still ordered
    # by length, so the padding-locality win above is preserved) gives the
    # tie-break a real pool of same-band samples to permute across minibatches
    # every epoch, not just reorder.
    n_words_all = [len(s.sv_dec.offset) for s in samples]

    # v80 MID-RESOLUTION GAE FIX, site 3 of 3 (see _v80_mid_resolution_note).
    #
    # MASK MID STATES OUT OF THE VALUE LOSS -- AND ONLY THE VALUE LOSS.
    #
    # After site 2 the target for a mid state is already "be flat", so training
    # the critic on it is TEMPTING: it looks like it would teach continuity
    # directly. Don't. The critic cannot see WHY it should be flat -- its input
    # still shows a card missing from hand -- so it would be pushed toward a
    # target it is structurally unable to hit, and on this architecture that
    # noise lands in the trunk SHARED with the policy.
    #
    # THEY STAY IN THE POLICY LOSS. They are 36% of real decisions at a mean of
    # 3.85 options -- which Basic to fetch, which card to draw, where to place a
    # damage counter. Dropping them from the policy would leave it untrained on
    # choices it still has to make at play time.
    _mid_all = torch.tensor([bool(getattr(s, "mid", False)) for s in samples],
                            dtype=torch.bool, device=device)
    _n_mid_tot = int(_mid_all.sum())

    # M1 FIX: `lp_old` above came from reinforce_agent's collection-time forward
    # pass -- CPU/fp32, no autocast (workers never move the model to CUDA). Every
    # PPO epoch below instead runs the GPU/bf16 path under _AUTOCAST(). Comparing
    # a bf16 ratio against an fp32 baseline burns ~9% of the 20% clip window on
    # pure precision noise even at ROUND 0 (zero policy staleness by
    # construction), which was conflated with real policy drift in every
    # clip_frac/approx_kl reading. Recompute lp_old ONCE, right now, from the
    # exact same GPU/bf16 forward path the epoch loop uses, so the stored
    # baseline matches the numerics it will be compared against.
    mb_size = MINIBATCH_SIZE

    # TEST: exact-KL support -- keep the WHOLE old distribution, not just the
    # chosen action's log-prob. Same forward pass, nothing extra computed.
    _W_max = max(n_words_all) if n_words_all else 0
    _lp_full = None
    if KL_EXACT and KL_COEF != 0.0 and _W_max > 0:
        _need_mb = n * _W_max * 4 / (1024.0 * 1024.0)
        if _need_mb <= KL_EXACT_MAX_MB:
            _lp_full = torch.full((n, _W_max), -60.0, dtype=torch.float32, device=device)
        else:
            print(f"  [TEST] exact-KL table would need {_need_mb:.0f} MB "
                  f"(> KL_EXACT_MAX_MB={KL_EXACT_MAX_MB:.0f}); falling back to k3",
                  flush=True)

    with torch.no_grad():
        _lp_recomputed = torch.empty(n, dtype=torch.float32, device=device)
        _order0 = sorted(range(n), key=lambda i: n_words_all[i])   # length-sorted: less padding waste
        for _c in range(0, n, mb_size):
            _sub0 = _order0[_c:_c + mb_size]
            _sub0_t = torch.tensor(_sub0, device=device)
            with _AUTOCAST():
                _, _p0, _ = _forward_batch(model, samples, _sub0)
                _logp0 = torch.log_softmax(_p0 / _t, dim=1)   # TEST: temperature (per-side)
                if _lp_full is not None:
                    # clamp: padded slots sit at MASK_FILL and would store -inf,
                    # whose later exp()-and-subtract can produce NaN. -60 is
                    # exp() ~ 1e-26, i.e. zero for the weighted sum's purposes.
                    _lp_full[_sub0_t, :_p0.size(1)] = _logp0.float().clamp_min(-60.0)
                _acts0 = torch.tensor([samples[i].action for i in _sub0], device=device)
                _chosen0 = _logp0.gather(1, _acts0.view(-1, 1)).squeeze(1)
            _lp_recomputed[_sub0_t] = _chosen0.float()
    lp_old = _lp_recomputed

    def _make_minibatches():
        # bucket (not exact count) is the primary key -- see REBUCKET FIX above.
        # random.random() as the secondary key fully permutes membership WITHIN
        # a bucket on every call (sorted() ties are broken by insertion order
        # otherwise, which would silently undo the point of rebucketing).
        order = sorted(range(n),
                       key=lambda i: (n_words_all[i] // MB_LEN_BUCKET, random.random()))
        mbs = [order[c:c + mb_size] for c in range(0, n, mb_size)]
        random.shuffle(mbs)      # decorrelate the ORDER too, not just membership
        return mbs

    total_pl = total_vl = ent_sum = el_sum = gn_sum = 0.0
    gn_all = []        # TEST DIAGNOSTIC B: every PRE-clip norm, for percentiles
    klpen_sum = 0.0    # TEST: running sum of the penalised KL
    n_steps = 0
    # FIX 3 gap, GENERALIZED: with PPO_EPOCHS=2 the second epoch's drift away
    # from the frozen lp_old baseline was the exact blind spot this diagnostic
    # was built to close -- measuring only _epoch==0 stopped covering it the
    # moment a second epoch was reintroduced. Tracked per-epoch now (keyed by
    # _epoch) instead of epoch-0-only, so every epoch PPO_EPOCHS actually runs
    # gets its own clip_frac/approx_kl reading -- see the per-epoch loop in the
    # return dict below and the round-print in main().
    cf_sum = collections.defaultdict(float)
    kl_sum = collections.defaultdict(float)
    n_ep   = collections.defaultdict(int)
    for _epoch in range(_epochs):
        for sub in _make_minibatches():
            sub_t = torch.tensor(sub, device=device)

            with _AUTOCAST():
                val, p, pad_mask = _forward_batch(model, samples, sub)
                logp  = torch.log_softmax(p / _t, dim=1)   # TEST: temperature (per-side)
                acts  = torch.tensor([samples[i].action for i in sub], device=device)
                chosen_logp = logp.gather(1, acts.view(-1, 1)).squeeze(1)

                ratio   = torch.exp(chosen_logp - lp_old[sub_t])
                adv_sub = adv[sub_t]
                surr1   = ratio * adv_sub
                surr2   = torch.clamp(ratio, 1.0 - CLIP_EPS, 1.0 + CLIP_EPS) * adv_sub
                pl      = -torch.min(surr1, surr2).mean()

                # v80: value loss over NON-mid samples only (site 3). The
                # `.any()` guard matters -- a minibatch that happens to be all
                # mid would otherwise take mean() of an empty tensor, which is
                # NaN, and the non-finite-loss check below would then skip the
                # minibatch entirely, silently discarding its POLICY gradient
                # too. Falling back to a 0.0 value term keeps the policy half of
                # that minibatch training normally.
                _keep_v = ~_mid_all[sub_t]
                if bool(_keep_v.any()):
                    vl = VALUE_COEF * ((val.squeeze(1)[_keep_v]
                                        - returns[sub_t][_keep_v]) ** 2).mean()
                else:
                    vl = torch.zeros((), device=val.device, dtype=val.dtype)

                # FIX 16: raw entropy scales with log(menu size) at its maximum (a
                # uniform distribution over K actions has entropy log(K)), so a
                # 2-action menu and a 128-action menu are not comparable on the
                # same raw scale -- A8 measured 0.60 -> 3.25 raw entropy purely
                # from action-count bucket, which distorts both the entropy bonus
                # (over-rewards exploration on big menus, under on small ones) and
                # the printed entropy diagnostic. p.size(1) is the PADDED width,
                # not the true per-sample action count -- dividing by that would
                # divide every sample by the same ceiling and undo the fix, so the
                # true count comes from pad_mask instead.
                pp  = torch.softmax(p / _t, dim=1)   # TEST: temperature (per-side)
                if pad_mask is not None:
                    n_acts = (~pad_mask).sum(1).to(torch.float32)
                else:
                    n_acts = torch.full((p.size(0),), float(p.size(1)), device=p.device)
                raw_ent = -(pp * torch.log(pp.clamp_min(1e-9))).sum(dim=1)
                ent = (raw_ent / n_acts.clamp_min(2.0).log()).mean()
                el  = -entropy_coef * ent
                # TEST: differentiable KL(old||new), k3 estimator. The existing
                # approx_kl below is the same formula but under no_grad, so it
                # cannot train anything -- this one can.
                _logratio = chosen_logp - lp_old[sub_t]
                if _lp_full is not None:
                    # EXACT KL(pi_old || pi_new), summed over every legal action.
                    _lpo = _lp_full[sub_t, :p.size(1)]
                    _po  = _lpo.exp()
                    _terms = _po * (_lpo - logp)
                    if pad_mask is not None:
                        _terms = _terms.masked_fill(pad_mask, 0.0)
                    kl_pen = _terms.sum(dim=1).mean()
                else:
                    kl_pen = ((ratio - 1.0) - _logratio).mean()   # k3 fallback
                _loss = pl + vl + el + KL_COEF * kl_pen

            with torch.no_grad():
                _cf = ((ratio - 1.0).abs() > CLIP_EPS).float().mean()
                _kl = ((ratio - 1.0) - (chosen_logp - lp_old[sub_t])).mean()
                cf_sum[_epoch] += float(_cf); kl_sum[_epoch] += float(_kl); n_ep[_epoch] += 1
                klpen_sum += float(kl_pen)   # TEST: the penalised (grad-carrying) KL

            optimizer.zero_grad(set_to_none=True)
            sparse_optimizer.zero_grad(set_to_none=True)
            if not torch.isfinite(_loss):
                # One bad loss value would otherwise write NaN into every parameter
                # on the next optimizer.step(), with training continuing silently --
                # every later checkpoint and eval would be garbage with no error.
                # Caught before backward() even runs, so this minibatch is skipped
                # for free rather than corrupting the gradient buffers.
                print(f"!! non-finite loss (epoch {_epoch}) -- skipping minibatch", flush=True)
                continue
            _loss.backward()
            # clip_grad_norm_ returns the PRE-clip total norm across the DENSE
            # params only (see _dense_params above -- fix 12 split the two
            # EmbeddingBag weights into sparse_optimizer, and clip_grad_norm_
            # isn't meant for sparse .grad tensors).
            # error_if_nonfinite=True: a finite loss can still backward into a
            # non-finite gradient; this turns that into a loud crash instead of a
            # silent step into corrupted weights.
            # changes.md #4 (detail): v80 filters on p.grad.is_sparse rather
            # than on the parameter NAME. The name filter above is correct for
            # THIS model, but it is correct by coincidence -- it relies on
            # "bag" appearing in exactly the two sparse parameters' names, so
            # renaming a module or adding a third sparse table would feed a
            # sparse .grad to clip_grad_norm_, which raises NotImplementedError
            # (no Sparse{CPU,CUDA} kernel for linalg_vector_norm). Filtering on
            # the gradient's actual layout is the invariant the function
            # requires, so do that instead of trusting the naming convention.
            _clip_params = [p for p in _dense_params
                            if p.grad is None or not p.grad.is_sparse]
            grad_norm = torch.nn.utils.clip_grad_norm_(_clip_params, GRAD_CLIP,
                                                        error_if_nonfinite=True)
            optimizer.step()
            sparse_optimizer.step()

            total_pl += float(pl.item())
            total_vl += float(vl.item())
            ent_sum  += float(ent.item())
            el_sum   += float(el.item())
            gn_sum   += float(grad_norm.item())
            gn_all.append(float(grad_norm.item()))   # TEST DIAGNOSTIC B
            n_steps  += 1

    denom = max(n_steps, 1)
    ret_std = float(returns.std()) if n > 1 else 0.0
    # v9 diagnostic: distribution of decoder-word counts. Decoder self-attention is
    # O(A^2), so these percentiles are what say whether that cost is ~15% (A~20) or
    # ~60% (A~128). Also the input to any future GROUP_CAP decision.
    _nw = sorted(n_words_all)
    def _q(f):
        return _nw[min(len(_nw) - 1, int(f * len(_nw)))] if _nw else 0
    # ReZero-gate diagnostic. MOVED AGAIN for v85, and this line has now been
    # wrong in BOTH directions -- which is the whole point of reading it off the
    # live module instead of a remembered layout:
    #   v10.2  gate on every decoder layer (self-attention built into the layer)
    #   v75    no res_scale on the cross layers; ONE gate on a trailing
    #          SelfAttnLayer. Reading model.decoder raised AttributeError.
    #   v85    the trailing block is GONE and self-attention is back INSIDE
    #          DecoderLayer, so there is one gate PER decoder layer again and
    #          `model.sa` is the thing that no longer exists. Left as-is this
    #          raised AttributeError and killed the first update -- exactly the
    #          changes.md #16 failure, in the same file, on the same attribute.
    # Discovered by grepping for `.sa` after the transplant rather than by a
    # crashed round. Starts at exactly 0 (each layer is identity); if it stays
    # there, the decoder self-attention is not earning its keep.
    _gates = [float(_l.res_scale.detach().mean()) for _l in model.base.decoder
              if hasattr(_l, "res_scale")]
    # per-epoch trust-region readings for every epoch THIS CALL actually ran
    # (was epoch-0-only -- see the FIX 3 gap comment above). Uses _epochs, not
    # the global PPO_EPOCHS: an opponent call with epochs=OPP_PPO_EPOCHS only
    # ran that many, and iterating past it would read cf_sum/kl_sum entries
    # that were never populated -- defaulting to 0.0, i.e. a fake "zero clip"
    # reading for an epoch that never happened, not an error.
    _trust_region = {}
    for _e in range(_epochs):
        _denom_e = max(n_ep[_e], 1)
        _trust_region[f"clip_frac_e{_e}"] = cf_sum[_e] / _denom_e
        _trust_region[f"approx_kl_e{_e}"] = kl_sum[_e] / _denom_e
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
        # === TEST exports ===
        "ev_mc":      _ev_mc,
        "ev_buckets": _ev_buckets,
        "kl_pen":     (klpen_sum / max(n_steps, 1)),
        "kl_exact":   bool(_lp_full is not None),
        "temperature": _t,
        "gn_p50":   (sorted(gn_all)[len(gn_all) // 2] if gn_all else 0.0),
        "gn_p90":   (sorted(gn_all)[min(len(gn_all) - 1, int(0.90 * len(gn_all)))] if gn_all else 0.0),
        "gn_p99":   (sorted(gn_all)[min(len(gn_all) - 1, int(0.99 * len(gn_all)))] if gn_all else 0.0),
        "gn_max":   (max(gn_all) if gn_all else 0.0),
        "gn_min":   (min(gn_all) if gn_all else 0.0),
        "gn_clipped_frac": (sum(1 for g in gn_all if g > GRAD_CLIP) / len(gn_all)) if gn_all else 0.0,
        "n_steps":      n_steps,
        "mb_size":      mb_size,
        # v80: share of this round's samples that were mid-resolution. The doc
        # measured 36.1% over 6 replays; a reading far from that means the
        # detector is not firing (0.0 = `select.effect` never read, i.e. the fix
        # is inert) or is over-firing, and either way the credit assignment is
        # not what it is documented to be.
        "mid_frac":     (_n_mid_tot / n) if n else 0.0,
        "mid_n":        _n_mid_tot,
        **_trust_region,
    }


# ============================================================================
# Eval: greedy current model vs a frozen opponent model.
# ============================================================================
def _greedy_move(model, deck, obs, tr, dtr=None):
    """One greedy decision with v85's per-entity history AND deck state threaded
    through.

    Exists so the EVAL paths cannot silently drift from the training path. The
    encoder's history is only correct if observe() runs before encoding and
    record_action() runs after choosing, per side -- three separate lines that a
    new eval loop would have to remember. The v75 lineage measured 5% instead of
    53% from exactly this train/play mismatch, so it is wrapped rather than
    repeated. Callers own the `tr` dict ({0: TurnMemory(), 1: ...}) and the
    matching `dtr` ({0: DeckTracker(), 1: ...}) because both must live for the
    whole game, not one decision.

    `dtr` defaults to None so an eval loop that has not been given one still
    RUNS -- but it then plays on a zeroed deck token while training plays on a
    filled one, which is the same train/play divergence in a new place. Every
    caller in this file passes it.
    """
    obs_cls = to_observation_class(obs)
    cur = obs_cls.current.yourIndex
    tr[cur].observe(obs_cls)
    selected, _s = reinforce_agent(obs, deck, model, greedy=True, obs_obj=obs_cls,
                                   hist=tr[cur].features(obs_cls, card_table),
                                   dtr=(dtr[cur] if dtr is not None else None))
    if selected:
        try:
            tr[cur].record_action(obs_cls, selected, _ATTACK_FEATS)
        except Exception:
            _TRUNC["record_action_err"] += 1   # changes.md #15
    return selected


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
            _tr = {0: TurnMemory(), 1: TurnMemory()}   # v75 history, per game
            _dtr = {0: DeckTracker(), 1: DeckTracker()}   # v85 deck token, per seat
            n_dec = 0
            while obs["current"]["result"] < 0 and obs["current"]["turn"] <= EVAL_MAX_TURNS and n_dec < EVAL_MAX_DECISIONS:
                cur = obs["current"]["yourIndex"]
                m = model if cur == model_side else opp_model
                selected = _greedy_move(m, PILOT_DECK, obs, _tr, _dtr)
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
    m = new_model()
    m.load_state_dict(state_dict)
    m.eval()
    opp = new_model()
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
            _tr = {0: TurnMemory(), 1: TurnMemory()}   # v75 history, per game
            _dtr = {0: DeckTracker(), 1: DeckTracker()}   # v85 deck token, per seat
            n_dec = 0
            while obs["current"]["result"] < 0 and obs["current"]["turn"] <= EVAL_MAX_TURNS and n_dec < EVAL_MAX_DECISIONS:
                cur = obs["current"]["yourIndex"]
                mm = m if cur == model_side else opp
                selected = _greedy_move(mm, PILOT_DECK, obs, _tr, _dtr)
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


def build_field_plan(seed=None):
    """Like build_round_plan, but excludes the self-play quota slot. FIX 4:
    the final playoff should measure the candidate against the REAL 26-deck
    field it was trained on, not a self-play slot with no well-defined win/loss
    (OPP_DECKS naturally excludes the self slot already, so this just mirrors
    that same exclusion at the plan level)."""
    rng = random.Random(seed)
    slugs = [s for s in OPP_QUOTA if s != SELF_SLUG]
    rng.shuffle(slugs)
    plan = []
    for slug in slugs:
        plan.extend([slug] * OPP_QUOTA[slug])
    return plan

def _eval_games_worker_field(args):
    """FIX 4: playoff/candidate-selection eval against the real crossplay field
    (by the same OPP_QUOTA weights training uses), not a pure mirror-match vs a
    second model. Otherwise selection can favor a candidate that's simply
    better-tuned to beat its own earlier self, which is not the same thing as
    being the stronger deck pilot against the actual opponent pool."""
    torch.set_num_threads(1)
    state_dict, n_games, xp_plan = args
    m = new_model()
    m.load_state_dict(state_dict)
    m.eval()
    wins = losses = draws = played = 0
    with torch.inference_mode():
        for gi in range(n_games):
            slug = xp_plan[gi % len(xp_plan)] if xp_plan else None
            if slug is None:
                continue
            opp = get_opp(slug)
            model_side = gi % 2
            _deck_for = {model_side: PILOT_DECK, 1 - model_side: OPP_DECKS[slug]}
            obs, start = battle_start(_deck_for[0], _deck_for[1])
            if start.errorPlayer >= 0:
                battle_finish()
                continue
            _tr = {0: TurnMemory(), 1: TurnMemory()}   # v75 history, per game
            _dtr = {0: DeckTracker(), 1: DeckTracker()}   # v85 deck token, per seat
            n_dec = 0
            while obs["current"]["result"] < 0 and obs["current"]["turn"] <= EVAL_MAX_TURNS and n_dec < EVAL_MAX_DECISIONS:
                cur = obs["current"]["yourIndex"]
                mm = m if cur == model_side else opp
                selected = _greedy_move(mm, _deck_for[cur], obs, _tr, _dtr)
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


# ============================================================================
# TEST-F: FROZEN GAUNTLET -- greedy eval vs a FIXED, NEVER-TRAINED opponent set.
#
# WHY THIS EXISTS. Every in-run progress number this file already prints is
# measured against something that MOVES:
#   * the per-round `WR x%` line  -- the whole league trains, so this is you
#     versus a moving target. It can fall while you improve and rise while you
#     rot. The file's own startup banner says as much.
#   * `eval vs start`             -- one fixed anchor, but it SATURATES. Past
#     ~80% each extra point of win rate is worth ~11 Elo, so a real 30-Elo gain
#     hides inside the +-5pp error bar of a 250-game eval.
#   * `eval_vs_field_parallel`    -- routes through get_opp(), and
#     opp_ckpt_path() PREFERS THE TRAINED COPY. So it too drifts.
#
# The failure mode that leaves: a policy can degrade for dozens of rounds while
# win rate, policy loss, value loss, grad norm and entropy all look normal,
# because none of them is anchored to anything fixed.
#
# This gauntlet loads OPP_CKPT[slug] DIRECTLY -- the pristine BC checkpoint,
# never the writable opp_models/ copy -- so it cannot drift even with
# TRAIN_OPPONENTS=1. Same slugs, same decks, same greedy policy, every time.
# Per-slug win rates are printed as well as the aggregate, so a collapse against
# one archetype is visible instead of being averaged away.
#
# Slugs are dispatched in CONTIGUOUS blocks so each worker touches only one or
# two distinct checkpoints -- otherwise every worker would load all of them.
# ============================================================================
GAUNTLET_EVERY = int(os.environ.get("GAUNTLET_EVERY", 10))
GAUNTLET_GAMES = int(os.environ.get("GAUNTLET_GAMES", 600))
_g_env = [s.strip() for s in os.environ.get("GAUNTLET_SLUGS", "").split(",") if s.strip()]
# Default: the highest-quota archetypes, i.e. the decks that actually define
# this meta. Override with GAUNTLET_SLUGS=a,b,c to pin a custom panel.
GAUNTLET_SLUGS = ([s for s in _g_env if s in OPP_DECKS] or
                  sorted((s for s in OPP_QUOTA if s != SELF_SLUG),
                         key=lambda s: -OPP_QUOTA[s])[:6])
_GAUNTLET_CACHE = {}


def _gauntlet_opp(slug):
    """Load a gauntlet opponent from the ORIGINAL BC checkpoint. Deliberately
    bypasses get_opp()/opp_ckpt_path(), which would hand back the trained copy
    and make this yardstick drift like everything else."""
    m = _GAUNTLET_CACHE.get(slug)
    if m is None:
        m = new_model()
        _load_compatible(m, _load_weights(OPP_CKPT[slug], map_location="cpu"), quiet=True)
        # changes.md #7/#8/#9: the gauntlet's whole value is that it CANNOT
        # drift, so it must be built the same deterministic way every time.
        # Zeroing is part of that construction, not a change to it -- without
        # this the yardstick's opponents carry random rows that the league's
        # own opponents (materialised zeroed) do not, so the two would not be
        # measuring the same field.
        apply_untrained_zeroing(m)
        m.eval()
        _GAUNTLET_CACHE[slug] = m
    return m


def _gauntlet_worker(args):
    torch.set_num_threads(1)
    state_dict, plan = args
    m = new_model()
    m.load_state_dict(state_dict)
    m.eval()
    per = {}
    with torch.inference_mode():
        for gi, slug in enumerate(plan):
            opp = _gauntlet_opp(slug)
            model_side = gi % 2
            _deck_for = {model_side: PILOT_DECK, 1 - model_side: OPP_DECKS[slug]}
            obs, start = battle_start(_deck_for[0], _deck_for[1])
            if start.errorPlayer >= 0:
                battle_finish()
                continue
            _tr = {0: TurnMemory(), 1: TurnMemory()}
            _dtr = {0: DeckTracker(), 1: DeckTracker()}   # v85 deck token, per seat
            n_dec = 0
            while (obs["current"]["result"] < 0 and obs["current"]["turn"] <= EVAL_MAX_TURNS
                   and n_dec < EVAL_MAX_DECISIONS):
                cur = obs["current"]["yourIndex"]
                selected = _greedy_move(m if cur == model_side else opp, _deck_for[cur], obs, _tr, _dtr)
                obs = battle_select(selected)
                n_dec += 1
            res = obs["current"]["result"]
            if res < 0:
                rem = [len(obs["current"]["players"][k]["prize"]) for k in range(2)]
                res = 2 if rem[0] == rem[1] else (0 if rem[0] < rem[1] else 1)
            battle_finish()
            w, g = per.get(slug, (0, 0))
            per[slug] = (w + (1 if res == model_side else 0), g + 1)
    return per


def gauntlet_eval(model, pool):
    """Returns (overall_wr, elo, {slug: (wins, games)}). Deterministic plan."""
    if not GAUNTLET_SLUGS:
        return 0.0, 0.0, {}
    state_dict = {k: v.cpu() for k, v in model.state_dict().items()}
    per_slug = max(1, GAUNTLET_GAMES // len(GAUNTLET_SLUGS))
    plan = []
    for s in GAUNTLET_SLUGS:          # CONTIGUOUS blocks -> cache locality
        plan.extend([s] * per_slug)
    if pool is None:
        results = [_gauntlet_worker((state_dict, plan))]
    else:
        base, rem = divmod(len(plan), N_WORKERS)
        counts = [base + (1 if i < rem else 0) for i in range(N_WORKERS)]
        off = 0; slices = []
        for c in counts:
            slices.append(plan[off:off + c]); off += c
        results = pool.map(_gauntlet_worker,
                           [(state_dict, sl) for sl in slices if sl])
    agg = {}
    for r in results:
        for s, (w, g) in r.items():
            aw, ag = agg.get(s, (0, 0))
            agg[s] = (aw + w, ag + g)
    tw = sum(w for w, _ in agg.values()); tg = sum(g for _, g in agg.values())
    wr = tw / max(tg, 1)
    _p = min(max(wr, 1e-4), 1 - 1e-4)
    elo = -400.0 * math.log10(1.0 / _p - 1.0)
    return wr, elo, agg


def eval_vs_field_parallel(model, n_games, pool, seed=0):
    """FIX 4: same win/loss/draw accounting as eval_vs_model_parallel, but the
    n_games are distributed across the real opponent pool by OPP_QUOTA weight
    (via build_field_plan) instead of all being played against one fixed
    opponent model. Falls back to sequential (no pool) the same way
    eval_vs_model_parallel does."""
    state_dict = {k: v.cpu() for k, v in model.state_dict().items()}
    _plan = build_field_plan(seed=seed)
    if len(_plan) < n_games:
        _plan = (_plan * (n_games // len(_plan) + 1))[:n_games]
    elif len(_plan) > n_games:
        _plan = _plan[:n_games]
    if pool is None:
        wins, losses, draws, played = _eval_games_worker_field((state_dict, n_games, _plan))
    else:
        base, rem = divmod(n_games, N_WORKERS)
        counts = [base + (1 if i < rem else 0) for i in range(N_WORKERS)]
        _off = 0; _slices = []
        for c in counts:
            _slices.append(_plan[_off:_off + c]); _off += c
        args = [(state_dict, c, _slices[w]) for w, c in enumerate(counts) if c > 0]
        results = pool.map(_eval_games_worker_field, args)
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
            _tr = {0: TurnMemory(), 1: TurnMemory()}   # v75 history, per game
            _dtr = {0: DeckTracker(), 1: DeckTracker()}   # v85 deck token, per seat
            n_dec = 0
            while obs["current"]["result"] < 0 and obs["current"]["turn"] <= EVAL_MAX_TURNS and n_dec < EVAL_MAX_DECISIONS:
                cur = obs["current"]["yourIndex"]
                m = model if cur == model_side else opp
                selected = _greedy_move(m, PILOT_DECK, obs, _tr, _dtr)
                obs.pop("search_begin_input", None)
                obs_log.append(obs)
                action_log.append(selected)
                obs = battle_select(selected)
                n_dec += 1
            res = obs["current"]["result"]
            if res < 0:
                rem = [len(obs["current"]["players"][k]["prize"]) for k in range(2)]
                res = 2 if rem[0] == rem[1] else (0 if rem[0] < rem[1] else 1)
            # FIX 18: visualize_data() serializes this game's full engine trace --
            # not free -- and was previously called for every one of n_games even
            # though only save_games (reservoir-sampled) ever get written to disk.
            # Decide the reservoir slot FIRST (same algorithm, same RNG call
            # pattern as before) and only pay for visualize_data() -- which must
            # run before battle_finish() tears down the engine's battle state --
            # when this game is actually going to be kept.
            if len(kept) < save_games:
                _keep_idx = len(kept)
            else:
                _j = random.randint(0, played)
                _keep_idx = _j if _j < save_games else None
            if _keep_idx is not None:
                vis = json.loads(visualize_data())
                for i in range(len(vis)):
                    vis[i]["obs"]    = obs_log[i]    if i < len(obs_log)    else None
                    vis[i]["action"] = [action_log[i], action_log[i]] if i < len(action_log) else [None, None]
                if _keep_idx == len(kept):
                    kept.append(vis)
                else:
                    kept[_keep_idx] = vis
            battle_finish()
            if res == 2:            draws   += 1
            elif res == model_side: wins    += 1
            else:                   losses  += 1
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
    # archive_info: {slug: checkpoint_path} for the archived-self snapshots
    # THIS worker's slice actually needs. Passed explicitly per round because
    # spawned workers re-import this module fresh and never observe
    # main-process mutations made after the pool was created (see
    # get_opp_from_path). Only the slugs present in this slice are sent, so the
    # pickled payload stays small regardless of how large the archive grows.
    # opp_versions: {slug: version} so this worker reads each opponent's
    # CURRENT trained weights (see get_opp/opp_ckpt_path). Same rationale as
    # archive_info -- spawned workers never see main-process mutations, so the
    # version map is handed over explicitly each round.
    state_dict, n_games, log_count, tag, xp_plan, archive_info, opp_versions = args
    # SEEDING: `tag` is f"r{round}w{worker}", so each worker gets its own stream
    # each round -- distinct across workers, identical across runs.
    if DETERMINISTIC:
        _seed_all(GLOBAL_SEED, tag)
    # changes.md #21/#15: per-round, per-worker. Workers are spawned and the
    # pool is PERSISTENT across rounds, so without this reset the returned
    # counts would be cumulative-since-worker-start and the round line would
    # only ever climb -- which reads as a worsening problem rather than as a
    # constant one.
    _trunc_reset()
    if log_count > 0:
        os.makedirs(LOG_DIR, exist_ok=True)
    m = new_model()  # learner and every opponent run at POLICY_LOGIT_SCALE
    m.load_state_dict(state_dict)
    m.eval()
    samples = []
    game_stats = []
    diag_totals = _empty_diag()
    # per-opponent sample/decision counter: how many training samples this
    # worker's games against each slug actually contributed, not just how many
    # games were played. Measured as a delta on `samples` around each game
    # rather than threading slug through RSample/play_one_game -- the samples
    # a game contributes are exactly `len(samples)` before vs. after that call.
    sample_counts = {}
    # v10.2 section 5/6: OPPONENT-side training samples, keyed by slug, kept
    # entirely separate from `samples` (the learner's own PPO batch). Archived
    # self and live self-play never contribute here -- see below.
    opp_samples = collections.defaultdict(list)
    for gi in range(n_games):
        do_log = gi < log_count
        gid = f"{tag}_{gi}" if do_log else None
        slug = xp_plan[gi % len(xp_plan)] if xp_plan else SELF_SLUG
        _n_before = len(samples)
        if slug == SELF_SLUG:
            # LIVE mirror self-play: learner vs ITSELF (this round's current
            # weights). opp_model=None -> both sides pilot PILOT_DECK and BOTH
            # sides collect samples. No separate opponent to train.
            res, diag = play_one_game(m, samples, log=do_log, game_id=gid)
            learner_side = None          # both sides ARE the learner -> no w/l
        else:
            # learner_side alternates for BOTH meta decks and archived-self, so
            # archived-self games produce real win/loss records rather than the
            # None that live mirror self-play yields.
            learner_side = gi % 2
            if slug in archive_info:
                # archived-self: a FROZEN past snapshot, piloting the same
                # PILOT_DECK the learner does (it is a past copy of this model).
                # NEVER trained -- the whole point of an archive member is a
                # fixed past skill level -- so _obuf stays None here.
                _opp_model = get_opp_from_path(slug, archive_info[slug])
                _opp_deck  = PILOT_DECK
                _obuf = None
            else:
                _opp_model = get_opp(slug, opp_versions.get(slug, 0))
                _opp_deck  = OPP_DECKS[slug]
                _obuf = [] if (TRAIN_OPPONENTS and slug not in FROZEN_OPPS) else None
            res, diag = play_one_game(m, samples, log=do_log, game_id=gid,
                                      opp_model=_opp_model,
                                      opp_deck=_opp_deck,
                                      learner_side=learner_side,
                                      opp_sample_list=_obuf)
            if _obuf:
                opp_samples[slug].extend(_obuf)
        sample_counts[slug] = sample_counts.get(slug, 0) + (len(samples) - _n_before)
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
    return (samples, game_stats, diag_totals, sample_counts, dict(opp_samples),
            _trunc_snapshot())

# MEMORY FIX 5: fixed seed for the one-time opponent-block shuffle in
# _plan_excluding_self_play -- see that function's docstring. Any constant
# works; what matters is that it does NOT vary with round_id.
_PLAN_SHUFFLE_SEED = 0


def _plan_excluding_self_play(other_total, elo, archive_slugs=()):
    """Opponent slugs for this round's non-self-play games, as ONE CONTIGUOUS
    BLOCK PER OPPONENT. other_total is total_games MINUS the fixed
    SELF_PLAY_GAMES_PER_ROUND, since self-play is spliced back in separately
    by the caller. Blocks stay contiguous (cache-locality: MEMORY FIX 2).

    UNIFIED POOL (user request): `archive_slugs` -- the currently-existing MA
    archive members -- are now part of THIS SAME Elo-weighted allocation,
    not a separately even-split carve-out (see the MA ARCHIVE comment block).
    They compete for games exactly like the 26 meta decks: a snapshot the
    learner is losing to gets more games, subject to the same floor and cap.

    ORDERING, extended carefully for a GROWING candidate set (MEMORY FIX 5):
    the 26 meta decks keep their ORIGINAL fixed shuffle (seed=
    _PLAN_SHUFFLE_SEED, unchanged from before archive slugs existed).
    Archive slugs are appended AFTER them, sorted by their own embedded round
    number (oldest first) -- NOT reshuffled together with the meta decks and
    NOT re-shuffled relative to each other as new members arrive. This
    matters: naively re-shuffling the FULL combined list with the same seed
    every time the archive grows would produce a completely different
    permutation each time (a shuffle's output depends on the whole input
    list, not just its tail), silently reintroducing the exact cache-churn
    pathology MEMORY FIX 5 was built to eliminate. With this ordering, a
    worker's assigned slice only ever grows at the tail as new archive
    members are created -- everything that existed before keeps its position.

    ELO FIX (user request): block SIZE is no longer OPP_QUOTA's static, ladder-
    frequency weight. It's now `elo` (a {slug: rating} dict, updated every
    round from actual game outcomes -- see _update_elo_from_games), so
    opponents currently harder for the learner get proportionally MORE games.
    Every deck still gets a guaranteed ELO_FLOOR_FRACTION-share floor split
    evenly (default 30% of the round), so an opponent the learner currently
    crushes doesn't fully lose refresher games -- the remaining share goes to
    whichever decks have the highest CURRENT rating relative to the weakest
    one this round (min-subtracted, so only relative standing matters, not
    the absolute Elo scale) -- and is CAPPED at ELO_MAX_SHARE_MULT x the
    even-split baseline so no single matchup can dominate the round.

    DIFFICULTY-CHASING IS THE CHOSEN REGIME (decided explicitly, not by
    default -- do not "fix" this). Allocation is a pure difficulty ladder:
    weight increases monotonically with opponent rating, so the learner plays
    its hardest matchups most. The learner's OWN rating is deliberately not
    read here -- only min-subtracted opponent ratings matter -- which makes
    _learner_elo telemetry only (still updated, printed and persisted as a
    run-progress signal, but it has no effect on the plan).

    The alternative regime -- weighting toward _elo_expected(learner, opp)
    ~= 0.5 so the learner mostly plays closely-matched opponents -- was
    considered and rejected for this run. It is a different training strategy,
    not a bug fix; switching would mean reading _learner_elo here and peaking
    the weight at even odds instead of at maximum opponent rating. The
    over-training risk that regime guards against is instead handled by
    ELO_MAX_SHARE_MULT's cap below.

    Because this already varied round to round in principle for meta decks
    (not just once, like the old fixed-OPP_QUOTA blocks), and the archive
    portion of the candidate set now GROWS over the run too, a worker's
    cumulative touched-deck set is expected to keep growing over a long run
    -- see XP_CACHE_MAX and N_WORKERS's comments for how the memory budget
    was sized for that."""
    meta_slugs = [s for s in OPP_QUOTA if s != SELF_SLUG]
    rng = random.Random(_PLAN_SHUFFLE_SEED)
    rng.shuffle(meta_slugs)
    # Sort archive slugs by their embedded round number (e.g. "arch_shxp_25"
    # -> 25), not lexically -- "arch_shxp_100" must sort AFTER
    # "arch_shxp_25", and plain string sort would put it before.
    def _archive_round_num(s):
        try:
            return int(s.rsplit("_", 1)[1])
        except (IndexError, ValueError):
            return 0
    slugs = meta_slugs + sorted(archive_slugs, key=_archive_round_num)
    if not slugs or other_total <= 0:
        return []
    n = len(slugs)

    floor_total = other_total * ELO_FLOOR_FRACTION
    elo_total   = other_total - floor_total
    min_elo = min(elo.get(s, ELO_INITIAL) for s in slugs)
    excess  = {s: max(0.0, elo.get(s, ELO_INITIAL) - min_elo) for s in slugs}
    excess_sum = sum(excess.values())

    raw = {}
    for s in slugs:
        share = floor_total / n
        share += (elo_total * excess[s] / excess_sum) if excess_sum > 1e-9 else (elo_total / n)
        raw[s] = share

    # SKEW CAP: clip anyone above ELO_MAX_SHARE_MULT x the even-split baseline
    # and redistribute the clipped excess proportional to the REMAINING HEADROOM
    # of the decks still under the cap. Redistributing by headroom (rather than
    # by current share) means no recipient can be pushed over the cap by the
    # redistribution itself, so a single pass suffices whenever there is enough
    # total headroom -- and there always is, since cap x n = MULT x other_total
    # > other_total for MULT > 1. The loop is float-safety, not iteration need.
    cap = ELO_MAX_SHARE_MULT * (other_total / n)
    for _ in range(4):
        over = {s: raw[s] - cap for s in slugs if raw[s] > cap}
        if not over:
            break
        spill = sum(over.values())
        for s in over:
            raw[s] = cap
        room = {s: cap - raw[s] for s in slugs if raw[s] < cap - 1e-9}
        room_sum = sum(room.values())
        if room_sum <= 1e-9:
            break
        for s, r in room.items():
            raw[s] += spill * (r / room_sum)

    # floor everyone, then hand the rounding remainder to whichever slugs have
    # the largest fractional part (largest-remainder rounding) -- guarantees
    # sum(counts) == other_total exactly, and int() truncating toward zero on
    # positive floats means remainder is always in [0, n), so this never runs
    # out of slugs to bump.
    counts = {s: int(raw[s]) for s in slugs}
    remainder = other_total - sum(counts.values())
    for s in sorted(slugs, key=lambda s: raw[s] - int(raw[s]), reverse=True)[:remainder]:
        counts[s] += 1

    plan = []
    for slug in slugs:
        plan.extend([slug] * counts[slug])
    return plan


def _archive_slug(path):
    """Stable, collision-free slug for an archived-self snapshot. Derived from
    the filename (which embeds the round number), so a snapshot evicted from a
    worker's cache and reloaded later keeps the same identity, and two
    different snapshots can never share a slug."""
    return "arch_" + os.path.splitext(os.path.basename(path))[0]


def _round_split(total_games, archive_paths):
    """How one round's game budget divides TWO ways now (user request):
    live mirror self-play (fixed), and the COMBINED opponent pool -- meta
    decks and MA archive members together, allocated by ONE Elo-weighted
    call to _plan_excluding_self_play (see that function). `archive_paths`
    is accepted only for signature-compatibility with existing callers; it
    no longer changes this function's own arithmetic (previously it gated a
    separate archive carve-out that no longer exists)."""
    sp_count  = min(SELF_PLAY_GAMES_PER_ROUND, total_games)
    opp_total = max(0, total_games - sp_count)
    return sp_count, opp_total


def collect_games(model, total_games, elo, pool=None, round_id=0, archive_paths=(),
                  opp_versions=None):
    """Sequential fallback used only when the worker pool failed to start."""
    opp_versions = opp_versions or {}
    if not LOG_GAMES:
        log_total = 0
    elif LOG_GAMES_PER_ROUND <= 0:
        log_total = total_games
    else:
        log_total = min(LOG_GAMES_PER_ROUND, total_games)
    if pool is not None:
        return _aggregate_results(
            pool.map(_play_games_worker,
                     _build_collect_args(model, elo, round_id, total_games, archive_paths,
                                         opp_versions)))
    samples = []
    game_stats = []
    diag_totals = _empty_diag()
    sample_counts = {}
    opp_samples = collections.defaultdict(list)
    _trunc_reset()          # changes.md #21/#15: this path runs in-process
    _sp_count, _opp_total = _round_split(total_games, archive_paths)
    # UNIFIED POOL (user request): archive_info is still needed for PATH
    # resolution (get_opp_from_path), but the GAME COUNT each archive slug
    # gets no longer comes from a separate even-split -- it comes from the
    # SAME Elo-weighted call that allocates meta decks (see
    # _plan_excluding_self_play).
    _arch_info = {_archive_slug(p): p for p in archive_paths}
    _plan = (_plan_excluding_self_play(_opp_total, elo, archive_slugs=list(_arch_info))
             + [SELF_SLUG] * _sp_count)
    for gi in range(total_games):
        do_log = gi < log_total
        gid = f"r{round_id}_{gi}" if do_log else None
        slug = _plan[gi % len(_plan)]
        _n_before = len(samples)
        if slug == SELF_SLUG:
            res, diag = play_one_game(model, samples, log=do_log, game_id=gid)
            learner_side = None
        else:
            learner_side = gi % 2
            if slug in _arch_info:
                # archived-self is frozen -- never trained (see _play_games_worker)
                _opp_model, _opp_deck = get_opp_from_path(slug, _arch_info[slug]), PILOT_DECK
                _obuf = None
            else:
                _opp_model = get_opp(slug, opp_versions.get(slug, 0))
                _opp_deck  = OPP_DECKS[slug]
                _obuf = [] if (TRAIN_OPPONENTS and slug not in FROZEN_OPPS) else None
            res, diag = play_one_game(model, samples, log=do_log, game_id=gid,
                                      opp_model=_opp_model, opp_deck=_opp_deck,
                                      learner_side=learner_side,
                                      opp_sample_list=_obuf)
            if _obuf:
                opp_samples[slug].extend(_obuf)
        sample_counts[slug] = sample_counts.get(slug, 0) + (len(samples) - _n_before)
        if res is not None:
            won = None if (learner_side is None or res == 2) else (1 if res == learner_side else 0)
            game_stats.append((won, slug))
            for k in DIAG_KEYS:
                diag_totals[k] += diag.get(k, 0.0)
    return (samples, game_stats, diag_totals, sample_counts, dict(opp_samples),
            _trunc_snapshot())


# --- async pipeline helpers (overlap collection with GPU update) -----------
def _build_collect_args(model, elo, round_id=0, total_games=None, archive_paths=(),
                        opp_versions=None):
    opp_versions = opp_versions or {}
    total_games = total_games or GAMES_PER_ROUND
    if not LOG_GAMES:
        log_total = 0
    elif LOG_GAMES_PER_ROUND <= 0:
        log_total = total_games
    else:
        log_total = min(LOG_GAMES_PER_ROUND, total_games)
    state_dict = {k: v.cpu() for k, v in model.state_dict().items()}
    # Two-way split (see _round_split): the COMBINED Elo-weighted opponent
    # pool (meta decks + MA archive members together, user request), and live
    # mirror self-play. The combined pool stays CONTIGUOUS across the worker
    # slicing below, for cache locality -- each worker then touches only a
    # few distinct checkpoints. Live self-play needs no checkpoint at all (no
    # get_opp/XP_CACHE lookup), so it is split evenly instead, purely to keep
    # worker load balanced.
    _sp_count, _opp_total = _round_split(total_games, archive_paths)
    _arch_info = {_archive_slug(p): p for p in archive_paths}
    # H11 FIX: the plan must always have exactly the expected entry count -- a
    # short plan used to leave later workers with EMPTY slices that silently
    # fell through to pure self-play, a "100% crossplay" run quietly becoming
    # part mirror-match with no warning. _plan_excluding_self_play uses
    # largest-remainder rounding that guarantees the exact count (see its
    # docstring); asserted here as a safety net.
    _opp_plan = _plan_excluding_self_play(_opp_total, elo, archive_slugs=list(_arch_info))
    assert len(_opp_plan) == _opp_total, (len(_opp_plan), _opp_total)
    base, rem = divmod(_opp_total, N_WORKERS)
    counts = [base + (1 if i < rem else 0) for i in range(N_WORKERS)]
    sp_base, sp_rem = divmod(_sp_count, N_WORKERS)
    sp_counts = [sp_base + (1 if i < sp_rem else 0) for i in range(N_WORKERS)]
    lbase, lrem = divmod(log_total, N_WORKERS)
    log_counts = [lbase + (1 if i < lrem else 0) for i in range(N_WORKERS)]
    _off = 0; _slices = []
    for w in range(N_WORKERS):
        _slices.append(_opp_plan[_off:_off + counts[w]] + [SELF_SLUG] * sp_counts[w])
        _off += counts[w]
    # Send each worker ONLY the archive entries its own slice references, so
    # the pickled per-round payload stays small as the archive grows. The
    # opponent version map is small (one int per meta deck) and sent whole.
    return [(state_dict, counts[w] + sp_counts[w], log_counts[w], f"r{round_id}w{w}", _slices[w],
             {s: _arch_info[s] for s in set(_slices[w]) if s in _arch_info},
             opp_versions)
            for w in range(N_WORKERS)]


def _aggregate_results(results):
    samples, game_stats = [], []
    diag_totals = _empty_diag()
    sample_counts = {}
    opp_samples = collections.defaultdict(list)
    trunc = collections.Counter()      # changes.md #21/#15, summed across workers
    for sm, g, d, sc, osm, tr in results:
        samples.extend(sm); game_stats.extend(g)
        for k in DIAG_KEYS:
            diag_totals[k] += d.get(k, 0.0)
        for slug, cnt in sc.items():
            sample_counts[slug] = sample_counts.get(slug, 0) + cnt
        for slug, lst in osm.items():
            opp_samples[slug].extend(lst)
        trunc.update(tr or {})
    return (samples, game_stats, diag_totals, sample_counts, dict(opp_samples),
            dict(trunc))


# ============================================================================
# v10.2 sections 6-7: per-slug buffers and the synchronized opponent update.
# ============================================================================
# TEST: reservoir state. One int per slug; the RNG is DEDICATED so drawing
# from it cannot perturb the global random stream that build_round_plan and
# _plan_excluding_self_play consume (that would silently change which games
# get played, which is not a change this patch is entitled to make).
_OPP_SEEN = collections.defaultdict(int)
_OPP_RES_RNG = random.Random(0xC0FFEE)
OPP_BUFFER_RESERVOIR = bool(int(os.environ.get("OPP_BUFFER_RESERVOIR", "1")))


def _opp_absorb(buf, incoming):
    """Fold this round's opponent samples into the per-slug buffers.

    RESERVOIR SAMPLING (Algorithm R) instead of the original drop-oldest FIFO.
    Identical memory: `b` still never exceeds OPP_BUFFER_MAX, so the cap still
    bounds opponent-buffer memory exactly as before, and nothing here is ever
    written to disk. What changes is WHICH samples occupy the slots.

    WHY. At 2000 games/round the Elo allocator hands hard opponents up to
    ELO_MAX_SHARE_MULT (2.75x) the average share -- roughly 68 games, ~7500
    samples, per round. Against an 8000 cap those slugs saturate in ~1 round
    and FIFO then discards ~79% of a 5-round window, keeping only the tail.
    So the opponents the learner is LOSING to -- the ones whose training
    matters most -- were the ones training on the least data.

    FIFO'S USUAL JUSTIFICATION DOES NOT APPLY HERE. "Keep the newest" is
    normally about staleness, but in this design every sample in a buffer was
    generated by BYTE-IDENTICAL opponent weights:
      * buf[slug] is cleared at every update, so a window is
        OPP_TRAIN_UPDATE_EVERY rounds;
      * workers load pub_ver, which only changes every OPP_TRAIN_EVERY rounds;
      * OPP_TRAIN_EVERY % OPP_TRAIN_UPDATE_EVERY == 0 is asserted, so a buffer
        window never straddles a publish.
    With no staleness gradient inside the window, recency preserves nothing
    and a uniform sample strictly dominates.

    Also marginally LOWER peak memory than the original: that did b.extend(lst)
    and trimmed afterwards, transiently holding cap + len(lst) entries. This
    never overshoots the cap at all.

    Set OPP_BUFFER_RESERVOIR=0 to restore the FIFO behaviour."""
    for slug, lst in incoming.items():
        b = buf.setdefault(slug, [])
        if not OPP_BUFFER_RESERVOIR:
            b.extend(lst)
            if len(b) > OPP_BUFFER_MAX:
                del b[:len(b) - OPP_BUFFER_MAX]      # drop oldest (original)
            continue
        for s in lst:
            n = _OPP_SEEN[slug]
            _OPP_SEEN[slug] = n + 1
            if len(b) < OPP_BUFFER_MAX:
                b.append(s)                          # fill phase
            else:
                j = _OPP_RES_RNG.randrange(n + 1)    # keep with prob k/n
                if j < OPP_BUFFER_MAX:
                    b[j] = s                         # evict a uniform slot


def _opp_train_due(rnd):
    """TRAINING trigger (every OPP_TRAIN_UPDATE_EVERY rounds): True on rounds
    where opponents take a PPO step from whatever their buffer has
    accumulated. `rnd` here is the round about to be entered (rnd+1 at the
    call site), matching CHECKPOINT_EVERY's own '(rnd + 1) % N == 0'
    convention elsewhere in this file. This does NOT by itself mean workers
    see anything new -- see _opp_publish_due for that."""
    return (TRAIN_OPPONENTS and OPP_TRAIN_UPDATE_EVERY > 0
            and (rnd % OPP_TRAIN_UPDATE_EVERY) == 0)


def _opp_publish_due(rnd):
    """PUBLISH trigger (every OPP_TRAIN_EVERY rounds): True on rounds where
    the training chain's CURRENT weights become visible to workers -- i.e.
    opp_versions (what get_opp actually reads) advances. Since OPP_TRAIN_EVERY
    is asserted to be a whole multiple of OPP_TRAIN_UPDATE_EVERY, every publish
    round is automatically also a training round (the training step and the
    publish happen together on that round; see _opp_train_all's `publish`
    argument -- there is no separate extra PPO step for publishing)."""
    return (TRAIN_OPPONENTS and OPP_TRAIN_EVERY > 0
            and (rnd % OPP_TRAIN_EVERY) == 0)


def _opp_train_all(buf, train_ver, pub_ver, ent_coef, publish):
    """Run PPO on every opponent with a non-empty buffer, ONE AT A TIME, every
    OPP_TRAIN_UPDATE_EVERY rounds. `train_ver` is the TRAINING CHAIN's current
    version per slug (continues from here regardless of what's published);
    `pub_ver` is what workers are actually told to load. When `publish` is
    True (every OPP_TRAIN_EVERY rounds -- a whole multiple of
    OPP_TRAIN_UPDATE_EVERY), this update's result is ALSO copied into `pub_ver`
    so it reaches workers; otherwise it stays purely internal to the training
    chain and workers keep reading whatever was last published.

    DISK RETENTION (user request): at most OPP_KEEP_VERSIONS (default 3)
    version files survive per opponent -- see the sweep at the end of the
    loop, and that constant for why the functional floor is 2 and why the
    default sits one above it. At 49 MB per checkpoint x 26 opponents each
    retained version costs ~1.27 GB. The old `prev_pub_ver` grace slot is
    gone: retention is now a straight cap, not a tracked hand-off.

    Models and optimizer state live on DISK and are loaded sequentially by
    design (spec section 7): holding 26 resident Adam+SparseAdam pairs would
    be several GB, which this box cannot spare -- the v9.2 run this file
    descends from already died once at round 54 from commit exhaustion with
    far less new memory pressure than this feature adds. One at a time costs
    a few hundred MB peak and a few seconds of I/O per opponent.

    SPARSE SPLIT: mirrors the learner's dense-Adam + SparseAdam pair exactly
    (MyModel's two EmbeddingBags are sparse=True -- FIX 12 -- and plain Adam
    cannot consume sparse gradients; skipping this would raise on the very
    first opponent backward pass)."""
    done = []
    for slug in _OPP_SLUGS:
        if slug in FROZEN_OPPS:
            continue          # played, never trained -- see FROZEN_OPPS
        b = buf.get(slug) or []
        if not b:
            continue
        optp = os.path.join(OPP_TRAIN_DIR, slug + ".opt.pt")
        om = new_model()
        # Continue the TRAINING CHAIN from wherever IT left off -- NOT
        # necessarily the published version. Between publishes the chain can
        # be several versions ahead of what workers are currently seeing;
        # loading train_ver (not pub_ver) is what makes this a genuine
        # incremental chain rather than repeatedly restarting from the last
        # published snapshot.
        om.load_state_dict(_load_weights(opp_ckpt_path(slug, train_ver.get(slug, 0)),
                                         map_location="cpu"))
        om.to(device); om.train()
        _od = [p for pname, p in om.named_parameters() if "bag" not in pname]
        _os = [om.base.encoder_bag.weight, om.base.decoder_bag.weight]
        opt   = torch.optim.Adam(_od, lr=OPP_LR)
        s_opt = torch.optim.SparseAdam(_os, lr=OPP_LR)
        if os.path.exists(optp):
            try:
                # map_location "cpu", NOT device (friend's fix, reapplied after a
                # bundle rebuild lost it): deserializing an optimizer state
                # straight onto the GPU inside this 70-slug loop spikes VRAM by
                # the full Adam state while the previous slug's tensors may
                # still be resident. Adam.load_state_dict casts state tensors
                # to the params' device anyway, so "cpu" here costs nothing.
                _st = torch.load(optp, map_location="cpu")
                opt.load_state_dict(_st["dense"]); s_opt.load_state_dict(_st["sparse"])
            except Exception as e:
                print(f"  [opp {slug}] optimizer state unusable ({e!r}); starting fresh", flush=True)
        for _o in (opt, s_opt):
            for _pg in _o.param_groups:
                _pg["lr"] = OPP_LR
        try:
            # OPP_TEMP, not the LEARNER_TEMP default: buffer `b` was collected
            # in play_one_game with the opponent acting at OPP_TEMP (see the
            # temp=(OPP_TEMP if is_opp else LEARNER_TEMP) call), so lp_old was
            # stored under OPP_TEMP. Recomputing here at any other T would
            # compare it against a different distribution and corrupt the
            # ratio -- same hazard ppo_update's own docstring calls out.
            # OPP_PPO_EPOCHS, not the PPO_EPOCHS default: opponents take fewer
            # passes over their own buffer than the learner (user request).
            mm = ppo_update(om, opt, s_opt, b, entropy_coef=ent_coef, temp=OPP_TEMP,
                            epochs=OPP_PPO_EPOCHS)
        except Exception as e:
            # Section 7 requirement: one opponent failing must not abort the
            # round or the run. Weights are left unchanged (not saved).
            print(f"  [opp {slug}] update FAILED ({e!r}); weights left unchanged", flush=True)
            mm = None
        if mm:
            om.to("cpu")
            _nv = train_ver.get(slug, 0) + 1
            _atomic_save(om.state_dict(), os.path.join(OPP_TRAIN_DIR, f"{slug}.v{_nv}.pth"))
            _atomic_save({"dense": opt.state_dict(), "sparse": s_opt.state_dict()}, optp)
            train_ver[slug] = _nv

            if publish:
                pub_ver[slug] = _nv

            # STORAGE CAP (user request): keep AT MOST 2 version files per
            # opponent. 49 MB x 26 opponents means every extra retained
            # version is ~1.3 GB, and the training chain emits a new one
            # every OPP_TRAIN_UPDATE_EVERY rounds, so this has to be swept
            # actively rather than left to accumulate.
            #
            # The 2 kept are chosen by ROLE, not by "highest 2 version
            # numbers" -- those are NOT the same set and picking by number
            # would corrupt the run. Between publishes the training chain
            # runs ahead (e.g. head=v11 while workers still read pub=v5), so
            # "the 2 newest" would be v11+v10 and would delete v5 -- the file
            # workers are actively loading. opp_ckpt_path() falls back to the
            # BASE copy when a version file is missing, so that deletion
            # would NOT crash: every opponent would silently revert to its
            # original BC weights mid-run, undoing all opponent training
            # while the logs kept reporting normal updates. The two roles:
            #   train_ver[slug] -- the chain head the NEXT update resumes from
            #   pub_ver[slug]   -- what get_opp() currently loads
            # On a publish round these coincide (_nv is both), so only one
            # file is retained; between publishes they differ and both are
            # load-bearing.
            #
            # SAFE TO DELETE THE OUTGOING PUBLISHED VERSION IMMEDIATELY (this
            # is what removed the old `prev_pub_ver` one-cycle grace slot):
            # main() calls _pf.get() -- which BLOCKS until the in-flight
            # collection has fully finished -- before it ever calls this
            # function, and only dispatches the next round AFTER we return.
            # So no worker is mid-game against the outgoing version at the
            # moment it is unlinked. Workers that cached it keep their
            # in-memory copy (_XP_CACHE is keyed by (slug, version) and never
            # re-reads the file), and the next dispatch asks for the new
            # version by number. If that ordering in main() is ever changed
            # so collection overlaps this call, restore a grace slot.
            #
            # Sweep-by-glob rather than deleting specific tracked versions:
            # it also reclaims orphans left by a crash or an interrupted
            # restart, which the old tracked-set approach explicitly leaked.
            _on_disk = {}
            for _p in glob.glob(os.path.join(OPP_TRAIN_DIR, f"{slug}.v*.pth")):
                try:
                    # rsplit on the LAST ".v" -- slugs themselves contain "_v1"
                    # style suffixes (grimmsnarl_v1.v3.pth), so splitting on the
                    # first occurrence would parse the wrong field.
                    _on_disk[int(os.path.basename(_p)[:-4].rsplit(".v", 1)[1])] = _p
                except (ValueError, IndexError):
                    continue
            # Required first, THEN fill the remaining budget with the newest
            # leftovers. Ordering matters: the required pair is never charged
            # against the extras, so a low pub_ver can never be evicted by a
            # run of newer chain versions. Subtracting len(_required) from the
            # budget (rather than keeping the top-N outright) is what makes the
            # cap EXACT -- retained files per slug is always <=
            # OPP_KEEP_VERSIONS, so the storage figures above hold literally.
            _required = {v for v in (train_ver.get(slug, 0), pub_ver.get(slug, 0)) if v > 0}
            _budget = max(0, OPP_KEEP_VERSIONS - len(_required))
            _keep = _required | {v for v in sorted(
                (v for v in _on_disk if v not in _required), reverse=True)[:_budget]}
            for _v, _p in _on_disk.items():
                if _v not in _keep:
                    try:
                        os.remove(_p)
                    except OSError:
                        pass
            # TEST: carry ev_mc through too. ev_lambda is inflated (measured
            # 2.6-3.7x on this lineage at TD_LAMBDA=0.95), so an opponent whose
            # critic is doing nothing can still report a healthy-looking EV.
            done.append((slug, len(b), mm.get("explained_var", 0.0), mm.get("ev_mc", 0.0)))
        buf[slug] = []
        _OPP_SEEN[slug] = 0        # TEST: restart the reservoir for the next window
        del om, opt, s_opt
    # ONCE, after the loop -- not per slug (friend's fix, reapplied after a
    # bundle rebuild lost it). empty_cache() synchronizes and hands memory back
    # to the driver; calling it 70x per training round just forces the next
    # slug to re-allocate the same arenas. The allocator already reuses freed
    # blocks between slugs without any help.
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return done


def _elo_reset_after_opp_update(elo, learner_elo):
    """Section 10a (OPEN design question -- see file header). By the time a
    synchronized retrain finishes, Elo ratings describe PRE-update opponents
    AND a learner rating measured against those pre-update opponents -- both
    are stale together, so both reset together. 'none' leaves everything
    untouched (stale numbers keep driving allocation); 'full' resets
    everyone, learner included, to ELO_INITIAL (throws away real separation
    this file's own log shows takes 12+ rounds to rebuild); the DEFAULT
    'decay' partially pulls every rating -- opponents and learner alike --
    back toward 1500, keeping relative ORDERING (today's hardest opponent is
    probably still harder post-update, and the learner's rating relative to
    the field is probably still in the right ballpark) while acknowledging
    the numbers are now approximate."""
    if ELO_RESET_MODE == "none":
        return elo, learner_elo
    if ELO_RESET_MODE == "full":
        return {s: ELO_INITIAL for s in elo}, ELO_INITIAL
    new_elo = {s: ELO_INITIAL + ELO_RESET_DECAY * (v - ELO_INITIAL) for s, v in elo.items()}
    new_learner = ELO_INITIAL + ELO_RESET_DECAY * (learner_elo - ELO_INITIAL)
    return new_elo, new_learner


def _opp_buffer_mb(buf, bytes_per_sample):
    """Resident MB currently held in the opponent sample buffers -- reported
    per round so this new allocation is visible rather than showing up only as
    unexplained main-process growth (see section 9)."""
    return sum(len(b) for b in buf.values()) * bytes_per_sample / (1024 * 1024)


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

    model = new_model().to(device)  # learner: POLICY_LOGIT_SCALE
    if RESUME_WEIGHTS:
        _load_model_weights(model, RESUME_WEIGHTS, map_location=device)
        print("resumed from checkpoint:", RESUME_WEIGHTS)
    else:
        print("WARNING: no weights found -- training from random init")
    # changes.md #10 (as far as this file can): is the imported layout the one
    # these constants were written against?
    _check_layout_id()
    # changes.md #7/#8/#9: zero the rows BC provably never trained, BEFORE the
    # _start_model clone below. Order is load-bearing three times over --
    #   * _start_model is the eval anchor AND the drift baseline; cloning it
    #     from an un-zeroed model would measure drift against weights that no
    #     longer exist anywhere in the run;
    #   * shxp_ckpt1.pth is written from this state dict a few lines down and
    #     would otherwise ship the random rows;
    #   * the mask is persisted here so spawned workers apply the IDENTICAL one
    #     without re-reading 12 checkpoints each.
    # RESUME_WEIGHTS is excluded from the reference set by path: diffing a
    # checkpoint against itself would mark every row identical, i.e. untrained,
    # and zero the entire table.
    zero_untrained_rows(model, exclude_paths=[RESUME_WEIGHTS])
    # FIX 12: the two big EmbeddingBag tables get their own SparseAdam instead of
    # riding along in the dense Adam -- A7 measured 5.3%/1.4% row coverage per
    # round, so >94% of these tables were getting decayed-momentum updates from
    # dense Adam despite nothing touching them. weight_decay stays unset
    # (default 0) on both, same as before the split -- nothing lost there.
    _dense_params  = [p for pname, p in model.named_parameters() if "bag" not in pname]
    _sparse_params = [model.base.encoder_bag.weight, model.base.decoder_bag.weight]
    optimizer        = torch.optim.Adam(_dense_params, lr=LR)
    sparse_optimizer = torch.optim.SparseAdam(_sparse_params, lr=LR)
    # FIX: Adam's moment estimates are part of the training state. Rebuilding the
    # optimizer fresh on every resume zeroes them, and Adam's first steps after a
    # reset are abnormally large until the second-moment estimate re-warms -- which
    # showed up as a quality dip right after every session boundary. Restore them
    # if this OUT_DIR has them.
    _opt_path = os.path.join(OUT_DIR, OPT_STATE_NAME)
    if os.path.exists(_opt_path):
        try:
            _opt_state = torch.load(_opt_path, map_location=device)
            if isinstance(_opt_state, dict) and "dense" in _opt_state and "sparse" in _opt_state:
                optimizer.load_state_dict(_opt_state["dense"])
                sparse_optimizer.load_state_dict(_opt_state["sparse"])
                print("restored optimizer (dense Adam + sparse Adam) state:", _opt_path, flush=True)
            else:
                # FIX 12 changed the state-dict SHAPE: a pre-fix-12 file is one
                # Adam covering ALL params (including the then-dense embedding
                # bags), which does not line up with the now-smaller dense-only
                # param group -- load_state_dict would raise on the param-count
                # mismatch. Refused cleanly rather than guessed at; both
                # optimizers start fresh instead.
                print(f"optimizer state at {_opt_path} predates the sparse-embedding "
                      f"split (fix 12) -- starting both Adam and SparseAdam fresh", flush=True)
        except Exception as _e:
            print(f"optimizer state present but unloadable ({_e!r}); starting Adam fresh", flush=True)
    else:
        print("no optimizer state found; starting Adam fresh", flush=True)
    # changes.md #22 (doc drift): this line hardcoded "LOGIT_SCALE=5.0" for both
    # sides while POLICY_LOGIT_SCALE has been 1.0 since the v75 adoption, and
    # claimed "reward=win/loss only" while PRIZE_MILESTONES shaping is live and
    # summing to 1.0. Both now read the actual constants. A banner that lies
    # about the run's own configuration is worse than no banner -- it is what
    # every later reader anchors on.
    print(f"IS_RESUME={IS_RESUME} | LR={LR:.1e} ENT={ENTROPY_COEF}->{ENTROPY_COEF_FINAL} "
          f"LOGIT_SCALE={POLICY_LOGIT_SCALE:g} (learner and all opponents) | "
          f"reward=win/loss ({WIN_REWARD:+g}/{LOSS_REWARD:+g}) + zero-sum prize "
          f"milestones (sum {sum(PRIZE_MILESTONES):.2f}) | RL_VALUE_SCALE={RL_VALUE_SCALE:g}",
          flush=True)

    _start_model = new_model().to(device)  # clone of the learner: POLICY_LOGIT_SCALE
    _start_model.load_state_dict(model.state_dict())
    _start_model.eval()
    # changes.md #22 / v80's trained_d / grown_d split. The v79 diagnostic
    # averaged over never-trained rows (finding #17) and so could not tell the
    # two failure modes apart. Split on the MEASURED mask instead:
    #   trained_d -- mean |delta| on rows that CARRY BC INFORMATION. Growth
    #                here is the diffusion that cost the v79 lineage
    #                78.1% -> 71.2% -> 56.0% greedy strength. It is the number
    #                KL_COEF exists to hold down.
    #   grown_d   -- mean |delta| on rows that start at exactly 0 (the ones
    #                just zeroed). Movement here is PPO learning something BC
    #                never had, which is the good direction.
    # Both are measured against _start_model, which is this run's step-0 state.
    _drift_ref = {}
    _drift_idx = {}
    with torch.no_grad():
        _sd0 = _start_model.state_dict()
        _mask0 = _UNTRAINED_MASK or {}
        for _which in ("encoder", "decoder"):
            _k = _bag_key(_sd0, _which)
            if _k is None:
                continue
            _drift_ref[_which] = _sd0[_k].detach().to("cpu").clone()
            _m = _mask0.get(_which)
            _rows = _sd0[_k].shape[0]
            if _m is None:
                _m = torch.zeros(_rows, dtype=torch.bool)
            _n = min(_m.shape[0], _rows)
            _full = torch.zeros(_rows, dtype=torch.bool)
            _full[:_n] = _m[:_n]
            _drift_idx[_which] = {
                "grown":   torch.nonzero(_full,  as_tuple=True)[0],
                "trained": torch.nonzero(~_full, as_tuple=True)[0],
            }

    def _drift_now():
        """(trained_d, grown_d) -- mean absolute per-row movement since step 0,
        over both bags pooled. Cheap: two masked subtractions on CPU copies."""
        _acc = {"trained": [0.0, 0], "grown": [0.0, 0]}
        with torch.no_grad():
            _sd = model.state_dict()
            for _which, _ref in _drift_ref.items():
                _k = _bag_key(_sd, _which)
                if _k is None:
                    continue
                _cur = _sd[_k].detach().to("cpu", copy=False).float()
                _d = (_cur - _ref.float()).abs().mean(dim=1)
                for _grp, _ix in _drift_idx.get(_which, {}).items():
                    if _ix.numel():
                        _acc[_grp][0] += float(_d[_ix].sum())
                        _acc[_grp][1] += int(_ix.numel())
        return (_acc["trained"][0] / max(_acc["trained"][1], 1),
                _acc["grown"][0] / max(_acc["grown"][1], 1))
    _ckpt_count = 1
    torch.save(model.state_dict(), OUT_DIR + "/shxp_ckpt1.pth")
    print(f"  saved {OUT_DIR}/shxp_ckpt1.pth", flush=True)
    _peak1_wr = _peak2_wr = _peak3_wr = 0.0

    _decay_frac_floor, _anneal_loaded = _load_anneal_state()
    print(f"LR/entropy anneal state {'loaded from prior session' if _anneal_loaded else 'fresh (0.0)'}: "
          f"decay_frac_floor={_decay_frac_floor:.4f} "
          f"(this session's lr/ecoef will not go back below wherever the last session left off)", flush=True)

    # MA ARCHIVE: snapshot paths usable as archived-self opponents. Seeded by
    # globbing OUT_DIR so a mid-run restart inherits whatever is already on
    # disk rather than starting the archive empty, then appended to at every
    # save. Sorted by round number (numeric, not string -- "100" sorts before
    # "95" lexically) purely for stable, readable logging.
    #
    # MOVED BEFORE the Elo load (was after) -- UNIFIED POOL (user request):
    # archive members are now regular members of the SAME `elo` dict as meta
    # decks, so _load_elo_state needs to know about any archive slugs already
    # on disk (a resumed run) BEFORE it seeds/loads ratings, not after.
    def _scan_archive():
        found = []
        for p in glob.glob(os.path.join(OUT_DIR, "shxp_[0-9]*.pth")):
            try:
                int(os.path.basename(p).rsplit("_", 1)[1][:-4])
            except (IndexError, ValueError):
                continue
            found.append(p)
        return sorted(found, key=lambda p: int(os.path.basename(p).rsplit("_", 1)[1][:-4]))

    _archive_paths = _scan_archive()
    print(f"MA archive: {len(_archive_paths)} existing snapshot(s) in OUT_DIR "
          f"(unified into the same Elo-weighted pool as meta decks, see "
          f"_plan_excluding_self_play)", flush=True)

    # ELO FIX: opponent slugs list + live Elo state, loaded from a prior
    # session if present (same persist-across-sessions reasoning as anneal
    # state above). UNIFIED POOL (user request): the seed list now includes
    # any archive slugs already on disk too, so a resumed run restores their
    # ratings correctly instead of treating them as new (ELO_INITIAL) every
    # restart.
    _opp_slugs = ([s for s in OPP_QUOTA if s != SELF_SLUG]
                  + [_archive_slug(p) for p in _archive_paths])
    _elo, _learner_elo, _elo_loaded = _load_elo_state(_opp_slugs)
    print(f"Elo state {'loaded from prior session' if _elo_loaded else f'fresh ({ELO_INITIAL:.0f} for all)'}: "
          f"learner={_learner_elo:.0f} | K={ELO_K:.0f} | floor_fraction={ELO_FLOOR_FRACTION:.2f} | "
          f"max_share={ELO_MAX_SHARE_MULT:.2f}x | {len(_archive_paths)} archive member(s) rated too", flush=True)

    # v10.2 sections 1-4: writable opponent copies + restart-safe version maps.
    # MUST run before _check_worker_commit_budget (section 9's projection
    # depends on TRAIN_OPPONENTS/_OPP_SLUGS) and before the pool is created.
    #
    # TWO separate version maps (user request: train every
    # OPP_TRAIN_UPDATE_EVERY rounds, publish every OPP_TRAIN_EVERY rounds):
    #   _opp_train_versions -- the training CHAIN's current version per slug
    #     (each opponent's own weights; can run ahead of publish).
    #   _opp_pub_versions   -- what's PUBLISHED, i.e. the only dict ever
    #     passed to workers via _build_collect_args/collect_games. This is
    #     what get_opp actually loads.
    # These two ARE the disk-retention set: _opp_train_all keeps exactly the
    # version files these dicts point at and sweeps every other v*.pth away,
    # capping opponent checkpoints at 2 per slug (~49 MB each x 26 slugs).
    # A third map (_opp_prev_pub_versions) used to exist to hold a
    # one-publish-ago file back from deletion for a grace cycle; it was
    # removed with that grace period -- see _opp_train_all for why immediate
    # deletion is safe given main()'s _pf.get() ordering.
    _opp_train_versions = {}
    _opp_pub_versions = {}
    _opp_buffers  = {}
    if TRAIN_OPPONENTS:
        _init_opp_training()
        _opp_train_versions = _scan_opp_versions()
        _opp_pub_versions = _load_opp_pub_versions()
        if _opp_train_versions:
            print(f"v10.2: resumed opponent TRAINING chain from disk -- "
                  f"{len(_opp_train_versions)}/{len(_OPP_SLUGS)} slugs already trained "
                  f"(max v{max(_opp_train_versions.values())})", flush=True)
        if _opp_pub_versions:
            print(f"v10.2: resumed opponent PUBLISHED versions from disk -- "
                  f"{len(_opp_pub_versions)}/{len(_OPP_SLUGS)} slugs published "
                  f"(max v{max(_opp_pub_versions.values())}) -- workers will read these "
                  f"until the next publish boundary", flush=True)
    else:
        print("v10.2: TRAIN_OPPONENTS=0 -- opponents stay FROZEN "
              "(v9.2-equivalent behaviour)", flush=True)

    # CRITICAL: verify the N_WORKERS/XP_CACHE_MAX pair fits this box's commit
    # limit BEFORE the pool is created -- see _check_worker_commit_budget.
    _check_worker_commit_budget()
    # Critic bound vs reward range -- see _check_value_scale. Printed next to the
    # commit budget so both "will this run at all" checks land together.
    _check_value_scale()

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
                                   "grad_norm", "update_step", "explained_var",
                                   # changes.md backport columns
                                   "rawA", "ev_mc", "kl_pen",
                                   "prize_bonus_sum", "opp_prize_penalty_sum",
                                   "trunc_enum", "trunc_group", "rec_err",
                                   "trained_d", "grown_d"])
    _per_opp_path = os.path.join(OUT_DIR, PER_OPP_METRICS_LOG_NAME)
    _per_opp_is_new = not os.path.exists(_per_opp_path)
    _per_opp_file = open(_per_opp_path, "a", newline="", encoding="utf-8")
    _per_opp_writer = csv.writer(_per_opp_file)
    if _per_opp_is_new:
        _per_opp_writer.writerow(["round", "games_cum", "slug", "wins", "games", "win_rate_pct", "samples"])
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
    # ASYNC PIPELINE: prime round-0 collection (workers use pre-update weights)
    # so the NEXT round's games are already being played by CPU workers while
    # the GPU is busy running ppo_update on THIS round -- collection time gets
    # hidden behind update time instead of adding to it.
    _pf = None
    if pool is not None:
        _pf = pool.map_async(_play_games_worker,
                             _build_collect_args(model, _elo, 0, archive_paths=_archive_paths,
                                                 opp_versions=_opp_pub_versions))
    _round_t0 = time.time()
    _round_fail_streak = 0
    try:
        try:
          while time.time() < deadline:
            try:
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
                for _pg in sparse_optimizer.param_groups:
                    _pg["lr"] = lr_now
                # v10.2 sections 4/7: two INDEPENDENT triggers now (user
                # request). Decided before dispatching next round's args so,
                # if either fires, the effects below reach it.
                #   _opp_train_due_now:   opponents take a PPO step (every
                #     OPP_TRAIN_UPDATE_EVERY rounds) -- purely internal to the
                #     training chain unless publish is also due.
                #   _opp_publish_due_now: that step's result becomes visible
                #     to workers (every OPP_TRAIN_EVERY rounds -- a whole
                #     multiple of the above, so publish always coincides with
                #     a training step, never a separate extra one).
                _opp_train_due_now   = _opp_train_due(rnd + 1)
                _opp_publish_due_now = _opp_publish_due(rnd + 1)
                if pool is not None:
                    _t_c = time.time()
                    (samples, game_stats, diag_totals, sample_counts, opp_new,
                     _trunc_now) = _aggregate_results(_pf.get())   # THIS round (overlapped)
                    _t_collect = time.time() - _t_c
                    # ELO FIX: update from THIS round's outcomes before dispatching
                    # NEXT round's collection, so the next round's allocation
                    # already reflects the freshest ratings (same one-round-stale
                    # pattern the async pipeline already accepts for model weights).
                    _elo, _learner_elo = _update_elo_from_games(_elo, _learner_elo, game_stats)
                    # v10.2 section 6: fold in this round's opponent samples,
                    # then (if due) run the training step BEFORE dispatching
                    # next round's args, so _opp_pub_versions -- if this is
                    # also a publish boundary -- is the post-update map the
                    # next round's workers actually get.
                    _opp_absorb(_opp_buffers, opp_new)
                    _t_opp = 0.0
                    _opp_done = []
                    if _opp_train_due_now:
                        if _opp_publish_due_now:
                            # MA ARCHIVE (user request): snapshot the learner
                            # into the archive on the PUBLISH cadence (not the
                            # more frequent training cadence), immediately
                            # BEFORE the opponent update runs. Retains EVERY
                            # snapshot for the run's duration (uncapped growth,
                            # acceptable only because this is a single
                            # continuous time-bounded run).
                            _arch_snap_path = f"{OUT_DIR}/shxp_{rnd+1}.pth"
                            torch.save(model.state_dict(), _arch_snap_path)
                            _archive_paths.append(_arch_snap_path)
                            # UNIFIED POOL (user request): seed this new
                            # member's Elo at ELO_INITIAL so it's a full
                            # participant in _plan_excluding_self_play from
                            # the very next round -- without this it would
                            # read ELO_INITIAL via elo.get() fallback anyway
                            # (same numeric result this round), but would
                            # never actually persist to shxp_elo.json or show
                            # up in the printed Elo table until its first
                            # real rating update.
                            _elo[_archive_slug(_arch_snap_path)] = ELO_INITIAL
                            print(f"  saved {_arch_snap_path} | MA archive: {len(_archive_paths)} snapshot(s) "
                                  f"(every {OPP_TRAIN_EVERY} rounds, just before opp publish, unified into "
                                  f"the Elo-weighted pool at {ELO_INITIAL:.0f})", flush=True)
                        _t_o = time.time()
                        _OPP_SEEN_SNAPSHOT = dict(_OPP_SEEN)   # TEST: reset inside the call
                        _opp_done = _opp_train_all(_opp_buffers, _opp_train_versions, _opp_pub_versions,
                                                   ent_coef_now,
                                                   publish=_opp_publish_due_now)
                        _t_opp = time.time() - _t_o
                        if _opp_publish_due_now:
                            # Elo describes ratings against what the learner is
                            # ACTUALLY PLAYING -- only publishing changes that,
                            # so the reset only makes sense tied to publish,
                            # not every internal training step.
                            _elo, _learner_elo = _elo_reset_after_opp_update(_elo, _learner_elo)
                            _save_opp_pub_versions(_opp_pub_versions)
                    _pf = pool.map_async(_play_games_worker,
                                         _build_collect_args(model, _elo, rnd + 1,
                                                             archive_paths=_archive_paths,
                                                             opp_versions=_opp_pub_versions))
                    _t_u = time.time()
                    m = ppo_update(model, optimizer, sparse_optimizer, samples, entropy_coef=ent_coef_now)
                    _t_update = time.time() - _t_u
                else:
                    _t_c = time.time()
                    (samples, game_stats, diag_totals, sample_counts, opp_new,
                     _trunc_now) = collect_games(
                        model, GAMES_PER_ROUND, _elo, pool=None, round_id=rnd,
                        archive_paths=_archive_paths, opp_versions=_opp_pub_versions)
                    _t_collect = time.time() - _t_c
                    _elo, _learner_elo = _update_elo_from_games(_elo, _learner_elo, game_stats)
                    _opp_absorb(_opp_buffers, opp_new)
                    _t_opp = 0.0
                    _opp_done = []
                    if _opp_train_due_now:
                        if _opp_publish_due_now:
                            # MA ARCHIVE (user request): same cadence as the
                            # opponent PUBLISH, taken immediately before it runs.
                            _arch_snap_path = f"{OUT_DIR}/shxp_{rnd+1}.pth"
                            torch.save(model.state_dict(), _arch_snap_path)
                            _archive_paths.append(_arch_snap_path)
                            _elo[_archive_slug(_arch_snap_path)] = ELO_INITIAL
                            print(f"  saved {_arch_snap_path} | MA archive: {len(_archive_paths)} snapshot(s) "
                                  f"(every {OPP_TRAIN_EVERY} rounds, just before opp publish, unified into "
                                  f"the Elo-weighted pool at {ELO_INITIAL:.0f})", flush=True)
                        _t_o = time.time()
                        _OPP_SEEN_SNAPSHOT = dict(_OPP_SEEN)   # TEST: reset inside the call
                        _opp_done = _opp_train_all(_opp_buffers, _opp_train_versions, _opp_pub_versions,
                                                   ent_coef_now,
                                                   publish=_opp_publish_due_now)
                        _t_opp = time.time() - _t_o
                        if _opp_publish_due_now:
                            _elo, _learner_elo = _elo_reset_after_opp_update(_elo, _learner_elo)
                            _save_opp_pub_versions(_opp_pub_versions)
                    _t_u = time.time()
                    m = ppo_update(model, optimizer, sparse_optimizer, samples, entropy_coef=ent_coef_now)
                    _t_update = time.time() - _t_u

                # MEMORY FIX 4: measured, not estimated -- this round's actual
                # sample footprint in the PARENT, plus system commit headroom.
                _samp_b = _sample_bytes(samples)
                _samp_mb = _samp_b * len(samples) / (1024 * 1024)
                _cs = _commit_stats()
                _self_mb = _self_commit_mb()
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
                      f"steps {m.get('n_steps',0)} (mb {m.get('mb_size',0)}) | "
                      f"ecoef {ent_coef_now:.4f} | WR {_wr:.1f}% ({len(_dec)}g)", flush=True)
                _tr_line = " | ".join(
                    f"clip_frac_e{_e} {m.get(f'clip_frac_e{_e}', 0):.4f} approx_kl_e{_e} {m.get(f'approx_kl_e{_e}', 0):+.4f}"
                    for _e in range(PPO_EPOCHS))
                print(f"         trust region | {_tr_line}", flush=True)
                # ===================== TEST DIAGNOSTICS ======================
                _p50 = m.get("gn_p50", 0.0); _p99 = m.get("gn_p99", 0.0)
                print(f"         [TEST-C/D] temp {m.get('temperature', 1.0):.2f} | "
                      f"KL({'exact-sum' if m.get('kl_exact') else 'k3-1sample'}, old||new) "
                      f"{m.get('kl_pen', 0):+.5f} x KL_COEF {KL_COEF} "
                      f"= {KL_COEF * m.get('kl_pen', 0):+.5f} of loss", flush=True)
                print(f"         [TEST-A] ev_mc {m.get('ev_mc', 0):+.3f}  (lambda-INDEPENDENT)"
                      f"   vs   ev_lambda {m.get('explained_var', 0):+.3f}  (TD_LAMBDA={TD_LAMBDA})",
                      flush=True)
                for _b in m.get("ev_buckets", []):
                    _lo, _hi, _nb, _eb, _sdm, _sdv, _mnv = _b
                    _hs = "inf" if _hi > 10 ** 8 else str(_hi)
                    print(f"         [TEST-A] turn {_lo:>2}-{_hs:<3} | ev_mc {_eb:+.3f} | n {_nb:7d} "
                          f"| std(MC) {_sdm:6.3f} | std(V) {_sdv:6.3f} | mean(V) {_mnv:+6.3f}", flush=True)
                print(f"         [TEST-B] grad_norm | min {m.get('gn_min', 0):7.3f} | p50 {_p50:7.3f} "
                      f"| p90 {m.get('gn_p90', 0):7.3f} | p99 {_p99:7.3f} | max {m.get('gn_max', 0):8.3f} "
                      f"| p99/p50 {(_p99 / _p50 if _p50 > 1e-9 else 0):5.2f} "
                      f"| >clip({GRAD_CLIP}) {100.0 * m.get('gn_clipped_frac', 0):5.1f}%", flush=True)
                # =================== end TEST DIAGNOSTICS ====================
                print(f"         actions | mean {m.get('acount_mean',0):5.1f} | p50 {m.get('acount_p50',0):3d} | p90 {m.get('acount_p90',0):3d} | p99 {m.get('acount_p99',0):3d} | max {m.get('acount_max',0):3d} | res_scale {m.get('res_scale',0):+.4f}", flush=True)
                # ============== changes.md BACKPORT DIAGNOSTICS ==============
                # #3: prize shaping was credited every game into diag_totals
                # and then read by NOTHING -- the exact finding, and the exact
                # thing play_one_game's own comment demands ("never ship
                # shaping without a counter proving it fired"). The two sums
                # are mirror images by construction (zero-sum), so what matters
                # is that they are NON-ZERO and roughly opposite; a bonus sum
                # pinned at 0.0 means the milestone credit never landed.
                _pb = diag_totals.get("prize_bonus_sum", 0.0)
                _pp = diag_totals.get("opp_prize_penalty_sum", 0.0)
                print(f"         [#3] prize shaping | bonus {_pb:+9.2f} | penalty {_pp:+9.2f} "
                      f"| net {_pb + _pp:+8.2f} | per-game {(_pb + _pp)/n_games:+.4f}"
                      + ("   <-- ZERO: milestone credit never fired" if _pb == 0.0 else ""),
                      flush=True)
                # #21/#15: legal actions dropped by the caps, and swallowed
                # record_action exceptions. RECERR>0 means the action-sourced
                # history slots are dead -- silently, for the whole run.
                _te = _trunc_now.get("enum", 0)
                _tg = _trunc_now.get("group", 0)
                _re = _trunc_now.get("record_action_err", 0)
                print(f"         [#21] trunc={_te}/{_tg} (enum/group, decisions "
                      f"hitting ENUM_CAP={ENUM_CAP}/GROUP_CAP={GROUP_CAP}) | RECERR={_re}"
                      + ("   <-- history action-slots are DEAD" if _re else ""), flush=True)
                # v86la: the lookahead block's tripwire. It was already summed
                # across workers by _aggregate_results and then never printed,
                # which makes it useless as a tripwire -- LA_OK=0 while attacks
                # are being offered means the block is dead in the collection
                # path (deck not threaded into dec_input), exactly the silent
                # train/play divergence V85_HIST's flag rule exists to prevent.
                # v86y FIX. This used to read ONLY `la_ok`, which is set by
                # _emit_attack_lookahead alone -- and V86_LA_ATTACK is 0 by
                # design (engine RNG on an ATTACK search_step, 2/154 divergent).
                # So it printed "lookahead block is DEAD this round" on EVERY
                # round of every run, whether or not the ability/play/target
                # blocks were working: a tripwire that always fires is worse
                # than none, because it trains you to ignore it. Each live block
                # now reports its OWN counter, and each is flagged dead only
                # when its OWN flag says it should have fired.
                _lo = _trunc_now.get("la_ok", 0)
                _lerr = _trunc_now.get("la_err", 0)
                _ab = _trunc_now.get("ab_ok", 0)
                _abn = _trunc_now.get("ab_noop", 0)
                _aberr = _trunc_now.get("ab_err", 0)
                _at = _trunc_now.get("atk_tbl", 0)
                _aterr = _trunc_now.get("atk_tbl_err", 0)
                _dead = []
                if V86_LOOKAHEAD and V86_LA_ATTACK and _lo == 0:
                    _dead.append("ATTACK-LA")
                if V86_LOOKAHEAD and (V86_LA_ABILITY or V86_LA_PLAY) and _ab == 0:
                    _dead.append("ABILITY/PLAY-LA")
                if V86_ATK_TABLE and V86_EFF and _at == 0:
                    _dead.append("ATK-TABLE")
                print(f"         [v86y] AB_OK={_ab} noop={_abn} err={_aberr} | "
                      f"ATK_TBL={_at} err={_aterr} | LA_OK={_lo} err={_lerr} "
                      f"(attack LA {'on' if V86_LA_ATTACK else 'off by design'})"
                      + ("   <-- DEAD: " + ", ".join(_dead) if _dead else ""),
                      flush=True)
                # #22 / v80: drift split on the MEASURED mask. trained_d rising
                # is the diffusion out of BC that cost the v79 lineage
                # 78.1% -> 56.0%; grown_d rising is PPO filling rows that
                # started at exactly 0, which is the good direction.
                _trained_d, _grown_d = _drift_now()
                print(f"         [#22] drift vs step0 | trained_d {_trained_d:.5f} "
                      f"(rows carrying BC info) | grown_d {_grown_d:.5f} "
                      f"(rows zeroed at start)", flush=True)
                # v80 mid-resolution: expect ~36% (doc measured 36.1% over 6
                # replays). 0.0% means the detector never fired and the fix is
                # inert -- V is still being read off partially-applied boards.
                _mf = m.get("mid_frac", 0.0)
                print(f"         [v80] mid-resolution | {100.0*_mf:5.1f}% of samples "
                      f"({m.get('mid_n', 0)}) | V inherited from the enclosing "
                      f"decision, excluded from the value loss, KEPT in the policy loss"
                      + ("   <-- 0%: detector not firing, fix is INERT" if _mf == 0.0 else ""),
                      flush=True)
                # ============ end changes.md BACKPORT DIAGNOSTICS ============
                _opp_timing = f" | opp_train {_t_opp:6.1f}s" if _opp_train_due_now else ""
                print(f"         timing | collect(wait) {_t_collect:6.1f}s | update {_t_update:6.1f}s{_opp_timing} | "
                      f"round_wall {_round_wall:6.1f}s | {GAMES_PER_ROUND/max(_round_wall,1e-6):5.2f} games/s | "
                      f"{1000.0*_round_wall/GAMES_PER_ROUND:6.1f} ms/game", flush=True)
                # v10.2 section 7: report the training step explicitly, and
                # whether it was ALSO published -- this round is meant to look
                # visibly different from a normal one (26 sequential PPO
                # updates), not like an unexplained stall, and "trained but
                # not published yet" vs "trained AND published" are genuinely
                # different events workers experience differently.
                if _opp_train_due_now:
                    _pub_tag = "TRAINED + PUBLISHED" if _opp_publish_due_now else "trained (internal only, not yet published)"
                    if _opp_done:
                        _od_str = " | ".join(f"{sl} n={n} EVl{ev:+.2f}/EVmc{evm:+.2f}"
                                             for sl, n, ev, evm in _opp_done)
                        _n_all = [n for _, n, _, _ in _opp_done]
                        _mc_all = [evm for _, _, _, evm in _opp_done]
                        _seen_all = [_OPP_SEEN_SNAPSHOT.get(sl, 0) for sl, _, _, _ in _opp_done]
                        _kept = (100.0 * sum(_n_all) / max(sum(_seen_all), 1)) if _seen_all else 100.0
                        print(f"         [TEST] opp critics | ev_mc mean {sum(_mc_all)/len(_mc_all):+.3f} "
                              f"| min {min(_mc_all):+.3f} | max {max(_mc_all):+.3f} "
                              f"| buffer n: min {min(_n_all)} / med {sorted(_n_all)[len(_n_all)//2]} "
                              f"/ max {max(_n_all)} (cap {OPP_BUFFER_MAX})", flush=True)
                        print(f"         [TEST] opp buffers | mode "
                              f"{'RESERVOIR' if OPP_BUFFER_RESERVOIR else 'FIFO'} "
                              f"| offered {sum(_seen_all)} -> kept {sum(_n_all)} ({_kept:.1f}%) "
                              f"| worst slug kept {min((_n_all[i]/max(_seen_all[i],1)*100) for i in range(len(_n_all))):.1f}%",
                              flush=True)
                        print(f"         opp update | {len(_opp_done)}/{len(_OPP_SLUGS)} slugs {_pub_tag} "
                              + (f"(ELO_RESET_MODE={ELO_RESET_MODE}) " if _opp_publish_due_now else "")
                              + f"| {_od_str}", flush=True)
                    else:
                        print(f"         opp update | 0/{len(_OPP_SLUGS)} slugs {_pub_tag} "
                              f"(all buffers empty)", flush=True)
                # MEMORY FIX 4: the wedged run showed NOTHING before it stalled --
                # watch commit%, not physical RAM. Sustained >90% means the next
                # round is at risk of the same silent, unrecoverable page-thrash.
                if _cs:
                    _cu, _cl, _cp = _cs
                    _warn = "  <-- HIGH, reduce GAMES_PER_ROUND/N_WORKERS/XP_CACHE_MAX" if _cp > 90 else ""
                    _self_str = f" | main-proc {_self_mb/1024:5.2f} GB" if _self_mb is not None else ""
                    # v10.2 section 9: opponent buffers are new resident memory
                    # that v9.2 never had -- surfaced here so it's visible
                    # rather than showing up only as unexplained main-proc growth.
                    _opp_str = (f" | opp_buf {_opp_buffer_mb(_opp_buffers, _samp_b)/1024:5.2f} GB"
                                if TRAIN_OPPONENTS else "")
                    print(f"         memory | samples {_samp_mb:7.0f} MB ({_samp_b:5.0f} B/sample) | "
                          f"commit {_cu/1024:5.1f}/{_cl/1024:.1f} GB ({_cp:4.1f}%){_self_str}{_opp_str}{_warn}", flush=True)
                # per-opponent breakdown: WR (from _per_slug) + sample/decision
                # count (from sample_counts) per deck. _per_slug never contains
                # SELF_SLUG (self-play has no learner-relative win/loss,
                # filtered out of _dec above); sample_counts does, since
                # self-play still produces training samples -- union the two
                # key sets so self-play's sample count still shows up, with a
                # "-" win rate since it has none.
                _all_opp_slugs = sorted(set(_per_slug) | set(sample_counts))
                _opp_cols = []
                for _sl in _all_opp_slugs:
                    _w, _g = _per_slug.get(_sl, [0, 0])
                    _samp = sample_counts.get(_sl, 0)
                    _wr_str = f"{100.0*_w/_g:5.1f}%" if _g else " n/a "
                    _opp_cols.append(f"{_sl:16s} {_w:>2d}/{_g:<3d} {_wr_str} s{_samp:<5d}")
                for _row_start in range(0, len(_opp_cols), 3):
                    print("         per-opp | " + " | ".join(_opp_cols[_row_start:_row_start + 3]), flush=True)
                # ELO FIX: current ratings (the same ones that determined THIS
                # round's -- or drove what NEXT round's, for the async-pool
                # path -- allocation) sorted highest (hardest for the learner
                # right now) first, so the games-count column above and the
                # ranking here can be eyeballed against each other directly.
                _elo_cols = [f"{_sl:16s} {_elo[_sl]:6.0f}" for _sl in
                             sorted(_elo, key=lambda s: _elo[s], reverse=True)]
                print(f"         elo | learner {_learner_elo:6.0f}", flush=True)
                for _row_start in range(0, len(_elo_cols), 4):
                    print("         elo | " + " | ".join(_elo_cols[_row_start:_row_start + 4]), flush=True)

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
                                           _explained_var_now,
                                           # changes.md backport columns
                                           m.get("raw_adv_mag", 0.0), m.get("ev_mc", 0.0),
                                           m.get("kl_pen", 0.0),
                                           diag_totals.get("prize_bonus_sum", 0.0),
                                           diag_totals.get("opp_prize_penalty_sum", 0.0),
                                           _trunc_now.get("enum", 0), _trunc_now.get("group", 0),
                                           _trunc_now.get("record_action_err", 0),
                                           _trained_d, _grown_d])
                _metrics_file.flush()
                # per-opponent CSV: long format, one row per (round, slug), so
                # post-hoc analysis (pandas groupby/pivot on `slug`) works
                # regardless of how OPP_QUOTA's roster changes over time.
                for _sl in _all_opp_slugs:
                    _w, _g = _per_slug.get(_sl, [0, 0])
                    _samp = sample_counts.get(_sl, 0)
                    _wr_pct = f"{100.0*_w/_g:.1f}" if _g else ""
                    _per_opp_writer.writerow([_cum_round, _cum_games, _sl, _w, _g, _wr_pct, _samp])
                _per_opp_file.flush()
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
                    # MA archive snapshot moved OFF this cadence -- it now
                    # fires on the OPP_TRAIN_EVERY (publish) boundary, just
                    # before the opponent update (see _opp_publish_due_now
                    # above). This block keeps only the lightweight
                    # resumability saves on their original, more frequent
                    # CHECKPOINT_EVERY cadence. _opp_pub_versions is also
                    # re-saved here redundantly (already saved at each actual
                    # publish) purely as a resumability backstop, matching the
                    # anneal/Elo/optimizer pattern.
                    _save_anneal_state(_decay_frac)
                    _save_elo_state(_elo, _learner_elo)
                    if TRAIN_OPPONENTS:
                        _save_opp_pub_versions(_opp_pub_versions)
                    torch.save({"dense": optimizer.state_dict(), "sparse": sparse_optimizer.state_dict()},
                           os.path.join(OUT_DIR, OPT_STATE_NAME))
                # ===== TEST-F: frozen gauntlet =====
                if GAUNTLET_EVERY > 0 and (rnd + 1) % GAUNTLET_EVERY == 0:
                    _t_g = time.time()
                    _gwr, _gelo, _gper = gauntlet_eval(model, pool)
                    _gt = time.time() - _t_g
                    _gn = sum(g for _, g in _gper.values())
                    _gse = 100.0 * ((_gwr * (1 - _gwr) / max(_gn, 1)) ** 0.5)
                    print(f"  [TEST-F] GAUNTLET (frozen BC, greedy) {_gwr:.1%} +-{_gse:.1f}pp "
                          f"| Elo {_gelo:+.0f} | {_gn} games | {_gt:.1f}s", flush=True)
                    for _s in GAUNTLET_SLUGS:
                        _w, _g = _gper.get(_s, (0, 0))
                        if _g:
                            print(f"  [TEST-F]   {_s:<24} {_w:4d}/{_g:<4d} {100.0*_w/_g:5.1f}%",
                                  flush=True)
                # ===== end TEST-F =====
                if (rnd + 1) % CKPT_EVAL_EVERY == 0:
                    _t_e = time.time()
                    wr, w, l, d = eval_vs_model_parallel(model, _start_model, CKPT_EVAL_GAMES, pool)
                    _t_eval = time.time() - _t_e
                    print(f"  eval vs start: {wr:.1%}  ({w}W-{l}L-{d}D) [{CKPT_EVAL_GAMES} games] "
                          f"| eval wall {_t_eval:.1f}s (contends with collection for the pool)", flush=True)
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
            except Exception as _round_e:
                _round_fail_streak += 1
                print(f"!! round {rnd} failed ({_round_e!r}) -- fail streak {_round_fail_streak}/3", flush=True)
                if _round_fail_streak >= 3:
                    raise
                continue
            else:
                _round_fail_streak = 0

        finally:
            # FIX 9: the final save + anneal-state save now live in THIS finally
            # block, one level inside the outer pool-cleanup try/finally below --
            # so they run whether the training loop finished normally, broke out
            # after 3 consecutive round failures, or an unrelated exception
            # (Ctrl-C, OOM, engine crash) unwound the loop. Previously all of this
            # sat AFTER the try/finally entirely, so any exception escaping the
            # loop skipped the final save, the anneal state, the zips, and the
            # whole playoff with zero trace of the run's final weights.
            try:
                torch.save(model.state_dict(), OUT_DIR + "/shxp_final.pth")
                print(f"done. final: {OUT_DIR}/shxp_final.pth")
            except Exception as _save_e:
                print(f"!! final save FAILED: {_save_e!r}", flush=True)
            if rnd > 0:
                _save_anneal_state(_decay_frac)
                _save_elo_state(_elo, _learner_elo)
                if TRAIN_OPPONENTS:
                    _save_opp_pub_versions(_opp_pub_versions)
                torch.save({"dense": optimizer.state_dict(), "sparse": sparse_optimizer.state_dict()},
                           os.path.join(OUT_DIR, OPT_STATE_NAME))
                print(f"  saved final anneal state: decay_frac={_decay_frac:.4f} "
                      f"(lr={lr_now:.2e}, ecoef={ent_coef_now:.4f}) -> {OUT_DIR}/{ANNEAL_STATE_NAME}", flush=True)
                print(f"  saved final Elo state: learner={_learner_elo:.0f} -> {OUT_DIR}/{ELO_STATE_NAME}", flush=True)
            _metrics_file.close()
            _per_opp_file.close()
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

        if LOG_GAMES:
            zip_logs(LOG_DIR, OUT_DIR + "/replay_logs_v3.zip")
        zip_logs(DETAIL_DIR, OUT_DIR + "/detail_logs_v3.zip")

        if not FINAL_EVAL:
            print("FINAL_EVAL=0: no end-of-run playoff/BC eval.", flush=True)
            return

        # FIX 4: selection now measures each candidate against the REAL 26-deck
        # crossplay field (quota-weighted, via eval_vs_field_parallel), not a
        # pure mirror-match vs starting weights -- training is 100% crossplay,
        # so a mirror-only playoff could pick the candidate best-tuned to beat
        # its own earlier self rather than the one strongest against the field.
        # Pool is still alive here (Fix 9 moved pool.terminate() to after the
        # whole playoff), so this runs in parallel across workers.
        print("=== THREE-WAY PLAYOFF vs the crossplay field ===", flush=True)
        candidates = {}

        wr, w, l, d = eval_vs_field_parallel(model, PLAYOFF_GAMES, pool, seed=0)
        print(f"  final vs field:  {wr:.1%}  ({w}W-{l}L-{d}D) [{PLAYOFF_GAMES} games]", flush=True)
        candidates["final"] = (wr, model.state_dict())

        if os.path.exists(OUT_DIR + "/shxp_peak3.pth"):
            _peak3_model = new_model().to(device)  # learner snapshot: POLICY_LOGIT_SCALE
            _peak3_sd = _load_weights(OUT_DIR + "/shxp_peak3.pth", map_location=device)
            # v9: tolerant -- a 10-hour run must not die at the finish line on an
            # old-architecture peak file left in OUT_DIR.
            _load_compatible(_peak3_model, _peak3_sd); _peak3_model.eval()
            wr, w, l, d = eval_vs_field_parallel(_peak3_model, PLAYOFF_GAMES, pool, seed=1)
            print(f"  peak3 vs field:  {wr:.1%}  ({w}W-{l}L-{d}D) [{PLAYOFF_GAMES} games]", flush=True)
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
            _winner_model = new_model().to(device)  # learner snapshot: POLICY_LOGIT_SCALE
            _load_compatible(_winner_model, _winner_sd); _winner_model.eval()   # v9: tolerant

        generate_final_eval(_winner_model, None, n_games=PLAYOFF_GAMES, save_games=5)
        _vis_logs = sorted(glob.glob(os.path.join(VIS_DIR, "*.json")))
        if _vis_logs:
            import zipfile as _zf
            with _zf.ZipFile(OUT_DIR + "/vis_logs_v3.zip", "w", _zf.ZIP_DEFLATED) as _z:
                for _f in _vis_logs:
                    _z.write(_f, os.path.basename(_f))
            print(f"zipped {len(_vis_logs)} vis log(s) -> {OUT_DIR}/vis_logs_v3.zip", flush=True)
    finally:
        if pool is not None:
            pool.terminate()
            pool.join()


if __name__ == "__main__":
    main()
