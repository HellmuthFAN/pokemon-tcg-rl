# -*- coding: utf-8 -*-
"""PPO-clip + exact KL penalty + GAE, VERBATIM excerpts of rl/train_league.py for reading.
Not importable on its own: these functions use the trainer's globals. Run the league with
python -m ptcg_rl.rl.train_league (see docs/training.md).
"""

# ---- train_league.py lines 6413-6673 ----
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


# ---- train_league.py lines 6735-7130 ----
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

