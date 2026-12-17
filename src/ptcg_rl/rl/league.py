# -*- coding: utf-8 -*-
"""League mechanics, VERBATIM excerpts of rl/train_league.py for reading: Elo-weighted opponent
allocation (floor / max share), self-play share, opponent training + publish cadence, the
moving-average archive of past learners. Not importable on its own.
"""

# ---- train_league.py lines 1072-1127 ----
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


# ---- train_league.py lines 5828-5835 ----
def _load_elo_state(opp_slugs):
    p = os.path.join(OUT_DIR, ELO_STATE_NAME)
    if os.path.exists(p):
        with open(p, "r", encoding="utf-8") as f:
            d = json.load(f)
        elo = {s: float(d["opponents"].get(s, ELO_INITIAL)) for s in opp_slugs}
        return elo, float(d.get("learner", ELO_INITIAL)), True
    return {s: ELO_INITIAL for s in opp_slugs}, ELO_INITIAL, False


# ---- train_league.py lines 5838-5841 ----
def _save_elo_state(elo, learner_elo):
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, ELO_STATE_NAME), "w", encoding="utf-8") as f:
        json.dump({"opponents": elo, "learner": learner_elo}, f, indent=2)


# ---- train_league.py lines 5844-5845 ----
def _elo_expected(elo_a, elo_b):
    return 1.0 / (1.0 + 10.0 ** ((elo_b - elo_a) / 400.0))


# ---- train_league.py lines 5848-5887 ----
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


# ---- train_league.py lines 7671-7794 ----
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


# ---- train_league.py lines 7797-7802 ----
def _archive_slug(path):
    """Stable, collision-free slug for an archived-self snapshot. Derived from
    the filename (which embeds the round number), so a snapshot evicted from a
    worker's cache and reloaded later keeps the same identity, and two
    different snapshots can never share a slug."""
    return "arch_" + os.path.splitext(os.path.basename(path))[0]


# ---- train_league.py lines 8010-8018 ----
def _opp_train_due(rnd):
    """TRAINING trigger (every OPP_TRAIN_UPDATE_EVERY rounds): True on rounds
    where opponents take a PPO step from whatever their buffer has
    accumulated. `rnd` here is the round about to be entered (rnd+1 at the
    call site), matching CHECKPOINT_EVERY's own '(rnd + 1) % N == 0'
    convention elsewhere in this file. This does NOT by itself mean workers
    see anything new -- see _opp_publish_due for that."""
    return (TRAIN_OPPONENTS and OPP_TRAIN_UPDATE_EVERY > 0
            and (rnd % OPP_TRAIN_UPDATE_EVERY) == 0)


# ---- train_league.py lines 8021-8030 ----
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


# ---- train_league.py lines 8033-8201 ----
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


# ---- train_league.py lines 8204-8223 ----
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

