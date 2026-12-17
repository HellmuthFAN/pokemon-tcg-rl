# -*- coding: utf-8 -*-
"""Extract BC pairs from the 70 deck clusters under bc_common_v75.

Differs from bc_reextract_v75.py in ONE important way, and it is the mistake
HANDOFF_BC_CLUSTERS.md section 1 opens with:

    A cluster contains SEVERAL different 60-card decklists. Every game carries
    its OWN `deck_key` and must be encoded with THAT list.

bc_reextract_v75 encodes one exact decklist, so it passes a single DECK to every
game. Here the deck comes from the game record. Using a cluster representative
instead would assert "you hold Tool Scrapper" for games where the pilot actually
held Xerosic's, while training on decisions that reflect not holding it. Wrong
input, right label, on every state of that game -- and no error anywhere.

RATING FILTER
  Already applied per cluster when the manifests were built: 30 clusters were cut
  to score >= 1000, 40 thin ones kept whole. `game_list` is post-filter. Do NOT
  add a global floor -- 13 clusters have ZERO games at >= 1000 (chandelure,
  mlucario, togekiss, crustle, ...) and would vanish entirely. That is exactly
  the failure the per-cluster rule exists to prevent.

CAP
  shaymin_v1_grp + grimmsnarl_v1_grp are 43% of all kept games. --cap N samples
  N games per cluster (deterministically, by a fixed stride) so the pool is not
  dominated by two archetypes. Sampling is by STRIDE not by head, so the day
  range and pilot mix stay representative rather than being whatever the first N
  records happened to be.

OUTPUT
  One npz per cluster in bc_pairs_v75/. The full corpus is ~15.7M pairs / ~42 GB,
  which is not one file.

Run:  python bc_extract_clusters_v75.py                 all 70
      python bc_extract_clusters_v75.py --cap 4000      balanced pool
      python bc_extract_clusters_v75.py grimmsnarl_v3   one cluster
      python bc_extract_clusters_v75.py --list          show clusters, extract nothing
"""
import os, sys, json, time, zipfile, collections
from concurrent.futures import ProcessPoolExecutor

try: sys.stdout.reconfigure(encoding='utf-8', errors='replace')
except Exception: pass
HERE = r'C:\Users\Riyan\Downloads'
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '_sub32'))
os.environ.setdefault('CUDA_VISIBLE_DEVICES', '-1')   # workers are CPU-only

CLUSTER_DIR = os.path.join(HERE, 'bc_clusters')
GAMMA = float(os.environ.get('BC_GAMMA', 0.995))   # == v79 crossplay GAMMA

# The tracker WRITES the history word and the module READS it. They are separate
# files, so deleting a slot in one and not the other shifts every later offset
# silently -- H_KO_POS was removed from the module but left in the tracker, which
# put H_STATUS at 173 in the data and 155 in the encoder. Nothing errors; the
# model just trains on one meaning and plays on another. Check it every run.
def _assert_history_layout():
    import history_tracker_v78 as _T
    import grimmsnarl_v79_crossplay as _V
    bad = [n for n in ('H_DAMAGED', 'H_DMG_AMT', 'H_MOVED', 'H_EVOLVED', 'H_HEALED',
                       'H_POISONSEV', 'H_USEDATK', 'H_KO_MINE', 'H_KO_THEIRS',
                       'H_PRZ_OP', 'H_PRZ_ME', 'H_PLAYED', 'H_DMG_CTR', 'H_STATUS',
                       'H_DMG_OTHER', 'HISTORY_W')
           if getattr(_T, n, None) != getattr(_V, n, None)]
    if bad:
        raise SystemExit('HISTORY LAYOUT MISMATCH between history_tracker_v78 and '
                         'grimmsnarl_v79_crossplay: ' + ', '.join(bad) +
                         '\n  Extracting now would write data the encoder reads '
                         'wrong.')


# BC_OUT_DIR lets an ablation write to its OWN directory instead of overwriting
# the baseline pairs. Extraction is ~5 min, so keeping both datasets beats
# re-running whenever you want to switch back. Shards follow: f'{OUT}_p{n}'.
OUT = os.path.join(HERE, os.environ.get('BC_OUT_DIR', 'bc_pairs_v79'))

# BC_NO_HIST=1 blanks the history WORD without changing the LAYOUT. The word is
# still emitted -- still 27 encoder words, still encoder_size 27000, still
# layout_id 'v79' -- but as an EMPTY bag, so its embedding sum is the exact zero
# vector. That keeps the dataset loadable by the unmodified model and trainer;
# only the history content is withheld. The tracker still observes and still
# records actions, so nothing else about the encoding shifts.
NO_HIST = os.environ.get('BC_NO_HIST') == '1'
# 22 workers each holding a chunk of encoded pairs OOM'd on 5k-game clusters.
# Each pair is ~1-3k Python ints/floats across two sparse vectors, so worker
# memory scales with chunk size x concurrency. 10 is what the proven single-
# cluster run used. Override with N_PROCS if you have headroom.
N_PROCS = int(os.environ.get('N_PROCS', min(10, max(1, (os.cpu_count() or 4) - 2))))
# Max pairs held in RAM before a shard is flushed. The parent used to accumulate
# an ENTIRE cluster before writing -- fine for 500 games, fatal for 41,137
# (~3.6M pairs). Shards are written as <cluster>.npz inside bc_pairs_v75_pN/,
# and bc_train_deck reads a comma-separated BC_DATA_DIR, so the trainer needs no
# change: BC_DATA_DIR=bc_pairs_v75_p0,bc_pairs_v75_p1,...
SHARD_PAIRS = int(os.environ.get('SHARD_PAIRS', 250_000))
# Max GAMES per worker task. This is the one that actually bounds WORKER memory,
# and it is the bound that matters: SHARD_PAIRS only limits what the PARENT
# holds. Chunking as len(jobs)//N_PROCS made each worker's chunk scale with
# cluster size, so grimmsnarl_v1_grp (41,137 games) and shaymin_v1_grp (35,618)
# both died with "a process in the process pool was terminated abruptly" while
# every cluster under ~6k games passed. A worker returns every encoded pair for
# its chunk at once, so the chunk must be bounded in absolute terms, not as a
# fraction of the job.
CHUNK_GAMES = int(os.environ.get('CHUNK_GAMES', 120))

args = [a for a in sys.argv[1:]]
CAP = 0
if '--cap' in args:
    i = args.index('--cap'); CAP = int(args[i + 1]); del args[i:i + 2]
FLOOR = 0.0
if '--floor' in args:
    i = args.index('--floor'); FLOOR = float(args[i + 1]); del args[i:i + 2]
LIST_ONLY = '--list' in args
if LIST_ONLY:
    args.remove('--list')
ONLY = args


def worker(task):
    """One chunk of games from ONE zip. Each game carries its own deck."""
    zpath, jobs = task
    import grimmsnarl_v79_crossplay as C
    from cg.api import to_observation_class
    from history_tracker_v78 import HistoryTracker
    z = zipfile.ZipFile(zpath)
    out = []
    st = collections.Counter()
    for (ep, side, deck, reward) in jobs:
        try:
            g = json.loads(z.open(ep + '.json').read())
        except Exception:
            st['bad_json'] += 1; continue
        steps = g.get('steps') or []
        outcome = 1 if reward == 1 else (-1 if reward == -1 else 0)
        tr = HistoryTracker()                       # one per game per side
        match_id = int(ep) if str(ep).isdigit() else (hash(ep) & 0x7fffffff)
        first = len(out)          # where this game's pairs start
        for s in range(len(steps) - 1):
            rec = steps[s][side]
            if rec.get('status') != 'ACTIVE':
                continue
            ob = rec.get('observation') or {}
            if ob.get('select') is None:
                continue
            # Parse and OBSERVE before any training-sample filter: the tracker
            # diffs consecutive frames, so skipping 'forced' steps first would
            # make "end of my previous turn" mean "last frame that happened to
            # be a good sample" and corrupt the KO / damage diffs.
            try:
                obs = to_observation_class(ob)
            except Exception:
                st['parse_err'] += 1; continue
            tr.observe(obs)
            opt = ob['select'].get('option') or []
            act = steps[s + 1][side].get('action') or []
            if act:
                try:
                    tr.record_action(obs, act, C._ATTACK_FEATS)
                except Exception:
                    st['rec_err'] += 1
            if len(opt) < 2:
                st['forced'] += 1; continue          # no real choice
            if len(act) == 0:
                st['empty'] += 1; continue
            if len(act) >= 60:
                st['decksubmit'] += 1; continue      # initial deck submission
            try:
                cands = C.enumerate_actions(obs)
                want = sorted(act)
                k = next((i for i, c in enumerate(cands) if sorted(c) == want), None)
                if k is None:
                    st['unmatched'] += 1; continue
                # BC_NO_HIST: withhold the tracker's output from the encoder.
                # get_encoder_input's `if hist:` is then False, so the word is
                # emitted empty rather than omitted -- layout is untouched.
                # st['hist_any'] going to 0 is the proof the ablation took.
                _h = {} if NO_HIST else tr.features(obs, C.card_table)
                sv_enc = C.get_encoder_input(obs, deck, hist=_h)
                sv_dec, groups = C.get_decoder_input_new(obs, cands)
                gi = next((gg for gg, grp in enumerate(groups) if cands[k] in grp), None)
                if gi is None:
                    st['nogroup'] += 1; continue
            except Exception:
                st['encode_err'] += 1; continue
            # liveness -- a feature that never fires is indistinguishable from a
            # feature that does not help (handoff section 5)
            for idx_ in sv_dec.index:
                o2 = idx_ - C.ATK_SEM_OFFSET
                if 0 <= o2 <= C.ATK_SEM_HI: st['atksem'] += 1
                o2 = idx_ - C.ATTACH_STATIC_OFFSET
                if 0 <= o2 < C.STATIC_W: st['attach'] += 1
                o2 = idx_ - C.PLAY_STATIC_OFFSET
                if 55 <= o2 <= 172: st['playsem'] += 1
            if _h:
                st['hist_any'] += 1
            out.append(((list(sv_enc.index), list(sv_enc.value), list(sv_enc.offset)),
                        (list(sv_dec.index), list(sv_dec.value), list(sv_dec.offset)),
                        gi, len(groups), outcome, 0.0, match_id))
            st['labeled'] += 1

        # ---- discounted return, filled once the game's length is known -------
        # The v75 datasets stored the flat game outcome (+-1) on EVERY state, so a
        # value head regressed against it learns the deck's base rate and nothing
        # about the position -- measured explained variance -0.065, worse than a
        # constant. Discounting from the terminal state makes the target depend on
        # HOW FAR the state is from the result, which is the only signal a
        # terminal-reward game can give the critic.
        #
        # gamma matches grimmsnarl_v79_crossplay.GAMMA so BC and crossplay regress
        # toward the same quantity; if they disagree, crossplay's first updates
        # undo the BC critic.
        n_pairs = len(out) - first
        for j in range(n_pairs):
            e = out[first + j]
            out[first + j] = e[:5] + (outcome * (GAMMA ** (n_pairs - 1 - j)), e[6])
        st['games_done'] += 1
        st['ret_pairs'] += n_pairs
    return out, st


def run_cluster(name, t0):
    _assert_history_layout()
    doc = json.load(open(os.path.join(CLUSTER_DIR, name + '.json'), encoding='utf-8'))
    games = doc['game_list']
    # --floor applies a rating floor ON TOP of the per-cluster rule already baked
    # into game_list. The manifests were built at >=1000 (handoff section 3);
    # final_clusters.py separately DISPLAYS an "@floor" column that defaults to
    # 1100 and is used only to pick each cluster's representative deck. The two
    # are different numbers for different jobs, so if you want the 1100 subset
    # for training you have to ask for it here.
    #
    # Do NOT apply this globally: 13 clusters have zero games at >=1000 and
    # would vanish. It is a per-cluster opt-in.
    if FLOOR:
        before = len(games)
        games = [g for g in games if (g.get('score') or 0) >= FLOOR]
        print(f'  {name:<24} floor {FLOOR:.0f}: {before:,} -> {len(games):,} games',
              flush=True)
    if CAP and len(games) > CAP:
        # STRIDE, not head: keeps the day range and pilot mix representative.
        stride = len(games) / CAP
        games = [games[int(i * stride)] for i in range(CAP)]
    perzip = collections.defaultdict(list)
    for g in games:
        deck = [int(x) for x in g['deck_key'].split(',')]   # THIS game's own list
        perzip[os.path.join(HERE, g['zip'])].append((g['ep'], g['side'], deck, g['reward']))
    tasks = []
    for zp, jobs in perzip.items():
        ch = min(CHUNK_GAMES, max(1, len(jobs) // max(1, N_PROCS) + 1))
        for i in range(0, len(jobs), ch):
            tasks.append((zp, jobs[i:i + ch]))

    import grimmsnarl_v79_crossplay as C, bc_store
    pairs = []
    stat = collections.Counter()
    shard = 0
    total_pairs = 0
    written = []

    def _flush(final=False):
        nonlocal pairs, shard, total_pairs
        if not pairs and not (final and shard == 0):
            return
        d = OUT if shard == 0 else f'{OUT}_p{shard}'
        os.makedirs(d, exist_ok=True)
        p = os.path.join(d, f'{name}.npz')
        bc_store.save(p, pairs, dict(META, shard=shard))
        written.append((p, len(pairs), os.path.getsize(p) / 1e6))
        total_pairs += len(pairs)
        pairs = []
        shard += 1

    META = {
        'slug': name, 'cluster': name,
        'members': doc.get('members'), 'diameter': doc.get('diameter'),
        'deployment_deck': doc.get('deployment_deck'),
        'deployment_slug': doc.get('deployment_slug'),
        'games': len(games), 'games_in_manifest': len(doc['game_list']),
        'cap': CAP, 'floor': FLOOR, 'per_game_deck_key': True,
        'rating_rule': doc.get('rating_rule'),
        'dec_size': C.NEW_DECODER_SIZE, 'encoder_size': C.encoder_size,
        'layout_id': C.LAYOUT_ID, 'static_w': C.STATIC_W,
        'history_w': C.HISTORY_W, 'energy_type_w': C.ENERGY_TYPE_W,
        'history_source': 'event_log', 'ret_gamma': GAMMA,
        'has_ret': True, 'has_match_id': True,
    }
    # Tasks are run in BATCHES, not handed to pool.map all at once.
    #
    # ProcessPoolExecutor.map submits every task immediately and must yield
    # results IN ORDER, so results that finish out of order pile up in the
    # parent until the one ahead of them lands. With 297 tasks that is most of
    # the cluster resident in RAM no matter how small each chunk is -- which is
    # why capping CHUNK_GAMES alone did not save shaymin_v1_grp (35,618 games)
    # or grimmsnarl_v1_grp (41,137), while every cluster up to garchomp_v1_grp
    # (12,906, the largest success) passed.
    #
    # Batching bounds in-flight results to BATCH tasks, so peak parent memory is
    # BATCH x CHUNK_GAMES games' worth of pairs regardless of cluster size.
    BATCH = max(1, N_PROCS * 2)
    with ProcessPoolExecutor(max_workers=N_PROCS) as pool:
        for b in range(0, len(tasks), BATCH):
            for o, s in pool.map(worker, tasks[b:b + BATCH]):
                pairs.extend(o); stat.update(s)
            if len(pairs) >= SHARD_PAIRS:
                _flush()
    _flush(final=True)
    # Completion sentinel. A crashed run can leave a FULL-LOOKING npz behind:
    # _flush fires at SHARD_PAIRS, so grimmsnarl_v1_grp died after writing shard
    # 0 and left 419,150 pairs of ~2.67M, with meta claiming games=41137 (the
    # INTENDED count, not the encoded one). Existence of the npz therefore proves
    # nothing. Only this file, written after the last shard, means "finished".
    with open(os.path.join(OUT, name + '.done'), 'w') as _fh:
        _fh.write(f'{total_pairs} pairs in {len(written)} shard(s)')

    live = {k: stat[k] for k in ('hist_any', 'atksem', 'attach', 'playsem')}
    dead = [k for k, v in live.items() if v == 0]
    mb = sum(w[2] for w in written)
    print(f'  {name:<24} {len(games):>6} games -> {total_pairs:>8,} pairs  '
          f'{mb:>6.0f} MB in {len(written)} shard(s)  [{int(time.time()-t0)}s]'
          + ('   *** DEAD: ' + ','.join(dead) + ' ***' if dead else ''), flush=True)
    return total_pairs, stat


if __name__ == '__main__':
    t0 = time.time()
    names = [f[:-5] for f in sorted(os.listdir(CLUSTER_DIR)) if f.endswith('.json')
             and f != 'CLUSTERS.md']
    if ONLY:
        names = [n for n in names if n in ONLY]
        if not names:
            raise SystemExit(f'no such cluster; have {len(names)} in {CLUSTER_DIR}')
    idx = {e['cluster']: e for e in
           json.load(open(os.path.join(HERE, 'bc_clusters_index.json'), encoding='utf-8'))}

    if LIST_ONLY:
        tot = 0
        for n in sorted(names, key=lambda x: -int(idx.get(x, {}).get('games', 0))):
            e = idx.get(n, {})
            g = int(e.get('games', 0))
            g2 = min(g, CAP) if CAP else g
            tot += g2
            print(f'  {n:<26}{g:>8,}' + (f' -> {g2:>7,}' if CAP else ''))
        print(f'\n{len(names)} clusters, {tot:,} games'
              + (f' after --cap {CAP}' if CAP else ''))
        raise SystemExit(0)

    print(f'{len(names)} clusters -> {OUT}   procs={N_PROCS}'
          + (f'   cap={CAP}/cluster' if CAP else '   NO CAP'), flush=True)
    total = 0
    agg = collections.Counter()
    for n in names:
        if os.path.exists(os.path.join(OUT, n + '.done')) and '--force' not in sys.argv:
            print(f'  {n:<24} skip (already extracted)', flush=True); continue
        # No sentinel but an npz present = a previous run died mid-cluster.
        # Remove the partial shards or they would be silently merged with the
        # fresh ones by BC_DATA_DIR globbing.
        for _d in [OUT] + [f'{OUT}_p{i}' for i in range(1, 64)]:
            _p = os.path.join(_d, n + '.npz')
            if os.path.exists(_p):
                os.remove(_p)
                print(f'  {n:<24} removed PARTIAL {_p}', flush=True)
        try:
            p, s = run_cluster(n, t0)
            total += p; agg.update(s)
        except Exception as ex:
            print(f'  {n:<24} FAILED: {ex}', flush=True)
    print(f'\n{total:,} pairs total in {int(time.time()-t0)}s -> {OUT}')
    print('liveness (0 anywhere = do not train): '
          + ', '.join(f'{k}={agg[k]:,}' for k in
                      ('labeled', 'hist_any', 'atksem', 'attach', 'playsem')))
    print('dropped: ' + ', '.join(f'{k}={v:,}' for k, v in sorted(agg.items())
                                  if k not in ('labeled', 'hist_any', 'atksem',
                                               'attach', 'playsem')))
