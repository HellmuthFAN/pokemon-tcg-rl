# -*- coding: utf-8 -*-
"""Extract v88 BC datasets straight from the RAW daily Kaggle episode archives.

    bc_archive/raw_0711_0801/pokemon-tcg-ai-battle-episodes-YYYY-MM-DD.zip
    + opponent_pool (6).csv                ->  bc_data_v88/<slug>/

WHY A SEPARATE FILE FROM bc_extract_v86x.py. That extractor reads
`clusters_out/<cluster>.zip`, archives that were pre-segregated one-episode-one-
zip and carry a `_manifest.json` naming each side's slug, reward and rating. The
raw daily dumps have none of that: they are flat `<episode_id>.json` + a
manifest.csv that knows only episode-level scores. Everything the old extractor
READ from a manifest has to be DERIVED here. The encoding half is deliberately
identical -- same layout module, same gates, same output files -- so the two
datasets are interchangeable inputs to bc_train_v86x_ours.py.

SOURCE ARCHIVES. Only the flat `pokemon-tcg-ai-battle-episodes-*.zip` are read.
The three `daily logs kaggle-*.zip` bundles in the same folder are NESTED zips
holding 08-02/03/04/07/09/10, and every one of those dates is already present
flat at a byte-identical size -- verified before writing this. Reading them too
would double-count those six days.

SELECTION comes from the CSV's `episode_ids`, not from a rating join. Every row
of `opponent_pool (6).csv` carries `train_on = ">1000"` and its `episode_ids`
count equals its `games>1000_rating` count exactly (54,754 for Marnie's
Grimmsnarl ex MAIN, and so on for all 87) -- i.e. the rating filter has already
been applied upstream. Re-filtering here would silently narrow it twice.

WHICH SEAT PLAYED THE DECK. The raw episode never says. It is recovered from the
deck REGISTRATION: `steps[1][seat]['action']` is the pilot's real 60-card list
(the old extractor skips it with `len(act) >= 60`). Each seat's registration is
compared against the CSV deck as a multiset and the best match wins.

ONE EPISODE, ONE SIDE -- the default, and it is not arbitrary. bc_extract's
`_sides_for` records that admitting the second seat of a mirror match "re-admits
exactly the games the floor excluded -- measured at 16.1% of grimmsnarl_v1_grp,
of which 5,534 were below 1000 and 801 unrated, and NOT ONE was at or above the
floor." The CSV lists an episode because ONE side qualified, so only the
best-matching side is taken. BOTH_SEATS=1 overrides, and prints what it added.

EVERY GAME IS ENCODED WITH ITS OWN DECK. Matching identifies the slug; the
vector is then built from that seat's REGISTERED list, not the CSV's canonical
one. Variants differ by 1-3 cards, and the encoder writes the decklist into a
word, so using the canonical list would misencode every game played on a
sibling list. This is the same rule bc_clusters_index.json carries in capitals.

OUTCOME. Raw `rewards` are already (+1, -1) per seat, with None on an ERROR
seat -- sampled and confirmed, and identical to what the v86y dataset holds
(1.0: 1,349,458 / -1.0: 938,044 / 0.0: 1,162). A seat whose status is ERROR is
dropped outright: a timeout or an illegal move is not expert play.

    python bc_extract_v88_pool.py --list
    python bc_extract_v88_pool.py marnies_grimmsnarl_ex_main
    python bc_extract_v88_pool.py --slugs a,b,c --workers 10
    python bc_extract_v88_pool.py --index-only        # build the episode index

Env: BC_RAW_DIR, BC_POOL_CSV, BOTH_SEATS=1, BC_LAYOUT (default v88)
"""
import argparse
import collections
import csv
import json
import os
import re
import shutil
import sys
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
sys.path.insert(0, HERE)
csv.field_size_limit(10 ** 9)          # episode_ids cells run to ~700 KB

# Importing is safe: bc_extract_v86x guards its CLI behind __main__. Reusing its
# module loader is the point -- a second copy of "which layout module and how to
# load it" is how v69 drifted.
import bc_extract_v86x as BX

RAW_DIR = os.environ.get('BC_RAW_DIR') or os.path.join(HERE, 'bc_archive', 'raw_0711_0801')
POOL_CSV = os.environ.get('BC_POOL_CSV') or os.path.join(HERE, 'opponent_pool (6).csv')
LAYOUT = os.environ.get('BC_LAYOUT', 'v88')
OUTROOT = os.path.join(HERE, f'bc_data_{LAYOUT}')
INDEX_PATH = os.path.join(HERE, f'_raw_episode_index_{os.path.basename(RAW_DIR)}.json')
BOTH_SEATS = os.environ.get('BOTH_SEATS', '0') == '1'
# Deck source. Override when piloting a list that is not in the v87 pool.
DEPLOY_JSON = os.environ.get('BC_DEPLOY_JSON') or os.path.join(
    HERE, 'deployment_decks_v87.json')
# Minimum cards a seat's REGISTERED deck must share with the target list to be
# accepted as the pilot. 55 separates sibling variants of the same archetype
# (they differ by 1-3 cards). It must be LOWERED when training a list the games
# were not actually played with: measured on thwackey/dipplin, the pilot seat
# overlaps the target list 51/60 and 50/60 while the opposing seat reaches 49,
# so 50 is the only value that admits the pilot and still excludes the opponent.
# Seat choice itself is best-of-two, so this is a floor, not the discriminator.
MATCH_MIN = int(os.environ.get('MATCH_MIN', '55'))
ARRAYS = BX.ARRAYS
DAILY_RE = re.compile(r'^pokemon-tcg-ai-battle-episodes-\d{4}-\d{2}-\d{2}\.zip$')


def sanitize(s):
    """Slug rule copied from v87_pool/scripts/build_pool_v87.py so the names
    produced here are the SAME strings as deployment_decks_v87.json's keys."""
    s = s.replace('’', '').replace("'", '')
    return re.sub(r'[^A-Za-z0-9]+', '_', s).strip('_').lower()


# --------------------------------------------------------------------------
# pool CSV -> {slug: (deck, episode_ids)}
# --------------------------------------------------------------------------
def load_pool():
    """Decks come from deployment_decks_v87.json when the slug is present.

    That file was built by build_pool_v87.py, which aborts unless
    marnies_grimmsnarl_ex_main resolves EXACTLY to v75's grimmsnarl_v1_grp --
    i.e. it is already validated against the deck this project runs. Re-running
    a name resolver here would risk a different duplicate-id choice (two
    Dwebbles, two Alakazams, four Applins) and produce decks that silently
    disagree with the harvest tables keyed on those ids.
    """
    dep_path = DEPLOY_JSON
    dep = {}
    if os.path.exists(dep_path):
        dep = json.load(open(dep_path, encoding='utf-8'))['decks']
    pool, missing = {}, []
    with open(POOL_CSV, encoding='utf-8', newline='') as fh:
        for r in csv.DictReader(fh):
            slug = sanitize(r['archetype']) + '_' + sanitize(r['variant'])
            eps = [e for e in (r.get('episode_ids') or '').split(';') if e]
            deck = dep.get(slug)
            if deck is None:
                missing.append(slug)
                continue
            pool[slug] = {'deck': [int(x) for x in deck],
                          'eps': set(eps),
                          'archetype': r['archetype'], 'variant': r['variant'],
                          'train_on': r.get('train_on')}
    if missing:
        print(f'  !! {len(missing)} CSV rows have no deck in '
              f'deployment_decks_v87.json and are SKIPPED: {missing[:6]}'
              + (' ...' if len(missing) > 6 else ''), flush=True)
    return pool


# --------------------------------------------------------------------------
# episode -> which daily zip holds it
# --------------------------------------------------------------------------
def build_index(force=False):
    """{episode_id: zip_basename}, cached.

    Only the zip CENTRAL DIRECTORY is read -- no episode is decompressed -- so
    this is seconds per archive, not minutes. It has to exist because the CSV
    says WHICH episodes a deck played but nothing about WHERE they live, and a
    single day is 21 GB uncompressed: opening the wrong archive to find out is
    the one cost worth paying up front exactly once.
    """
    if os.path.exists(INDEX_PATH) and not force:
        idx = json.load(open(INDEX_PATH, encoding='utf-8'))
        print(f'episode index: {len(idx)} episodes (cached '
              f'{os.path.basename(INDEX_PATH)})', flush=True)
        return idx
    zips = sorted(f for f in os.listdir(RAW_DIR) if DAILY_RE.match(f))
    print(f'indexing {len(zips)} daily archives in {RAW_DIR} ...', flush=True)
    idx, dupes = {}, 0
    for i, zn in enumerate(zips, 1):
        with zipfile.ZipFile(os.path.join(RAW_DIR, zn)) as z:
            for n in z.namelist():
                if not n.endswith('.json'):
                    continue
                ep = os.path.basename(n)[:-5]
                if ep in idx:
                    dupes += 1
                    continue                  # first archive wins, deterministic
                idx[ep] = zn
        if i % 10 == 0 or i == len(zips):
            print(f'  {i}/{len(zips)} archives, {len(idx)} episodes', flush=True)
    if dupes:
        print(f'  {dupes} episode ids seen in more than one archive '
              f'(first wins)', flush=True)
    json.dump(idx, open(INDEX_PATH, 'w', encoding='utf-8'))
    print(f'wrote {INDEX_PATH}', flush=True)
    return idx


# --------------------------------------------------------------------------
# worker
# --------------------------------------------------------------------------
def _worker(task):
    """Encode every decision the matched seat made, for a slice of episodes.

    Mirrors bc_extract_v86x._worker deliberately: same tracker choice, same
    label gate, same drop rules. The ONLY additions are the seat match and the
    reward/status read, because the raw archive carries no manifest.
    """
    zpath, names, want_slugs, decks, keep_forced, both_seats, match_min = task
    m = BX._mod()
    from cg.api import to_observation_class

    e_idx, e_val, e_off, e_ptr = [], [], [], [0]
    d_idx, d_val, d_off, d_ptr, d_optr = [], [], [], [0], [0]
    label, ng_a, out_a, prov = [], [], [], []
    stat = collections.Counter()
    # Multiset of the canonical list per candidate SLUG, built once per chunk.
    # Keyed off `decks`, not `want_slugs` -- the latter is keyed by EPISODE.
    want_ct = {s: collections.Counter(d) for s, d in decks.items()}

    with zipfile.ZipFile(zpath) as z:
        for name in names:
            ep = os.path.basename(name)[:-5]
            try:
                g = BX._loads(z.read(name))
            except Exception:
                stat['unreadable'] += 1
                continue
            steps = g.get('steps') or []
            if len(steps) < 2:
                stat['too_short'] += 1
                continue
            rewards = g.get('rewards') or []
            statuses = g.get('statuses') or []
            slug = want_slugs.get(ep)          # {episode_id: slug}
            cands = [slug] if slug else []

            # --- seat match -------------------------------------------------
            seats = []
            for seat in (0, 1):
                st = statuses[seat] if seat < len(statuses) else None
                if st == 'ERROR':
                    stat['seat_error'] += 1
                    continue
                s1 = steps[1][seat] if seat < len(steps[1]) else None
                reg = (s1 or {}).get('action')
                if not reg or len(reg) != 60:
                    stat['no_registration'] += 1
                    continue
                rc = collections.Counter(int(x) for x in reg)
                best_s, best_ov = None, -1
                for s in cands:
                    ov = sum((rc & want_ct[s]).values())
                    if ov > best_ov:
                        best_s, best_ov = s, ov
                if best_s is not None:
                    seats.append((seat, best_s, best_ov, [int(x) for x in reg]))
            if not seats:
                stat['no_seat_matched'] += 1
                continue
            # Floor only -- seat CHOICE is best-of-two below. See MATCH_MIN.
            seats = [t for t in seats if t[2] >= match_min]
            if not seats:
                stat['below_match_threshold'] += 1
                continue
            if not both_seats and len(seats) > 1:
                seats = [max(seats, key=lambda t: t[2])]
                stat['mirror_second_seat_dropped'] += 1

            for seat, slug, ov, deck in seats:
                rw = rewards[seat] if seat < len(rewards) else None
                outcome = float(rw) if rw is not None else 0.0
                tr = m.TurnMemory()
                dtr = m.DeckTracker()
                deck_ct = collections.Counter(deck)
                for t in range(len(steps) - 1):
                    s = steps[t][seat] if seat < len(steps[t]) else None
                    if not s or s.get('status') != 'ACTIVE':
                        continue
                    ob = s.get('observation') or {}
                    if not ob.get('select'):
                        continue
                    nxt = steps[t + 1][seat] if seat < len(steps[t + 1]) else None
                    act = (nxt or {}).get('action')
                    if act is None or len(act) >= 60:   # None, or registration
                        continue
                    try:
                        oc = to_observation_class(ob)
                    except Exception:
                        stat['bad_obs'] += 1
                        continue
                    nopt = len(oc.select.option)
                    mx = min(int(oc.select.maxCount), nopt)
                    mn = getattr(oc.select, 'minCount', None)
                    mn = mx if mn is None else max(0, min(int(mn), mx))
                    if any((not isinstance(i, int)) or i < 0 or i >= nopt
                           for i in act):
                        stat['bad_index'] += 1
                        continue
                    if not (mn <= len(act) <= mx):
                        stat['bad_count'] += 1
                        continue
                    tr.observe(oc)
                    try:
                        acts = m.enumerate_actions(oc)
                    except Exception:
                        stat['decoder_error'] += 1
                        continue
                    # A single legal action can only ever produce a single
                    # group, so this decision is forced and would be dropped
                    # below anyway -- skip the decoder build rather than pay
                    # ~12 ms to discover it. record_action still runs: the
                    # tracker must see every move or the history features
                    # desync from here to the end of the game.
                    if len(acts) <= 1 and not keep_forced:
                        stat['forced_dropped'] += 1
                        stat['forced_skipped_early'] += 1
                        tr.record_action(oc, act, m._ATTACK_FEATS)
                        continue
                    try:
                        dec, groups = m.get_decoder_input_new(oc, acts, deck)
                    except Exception:
                        stat['decoder_error'] += 1
                        continue
                    k = tuple(sorted(act))
                    lab = None
                    for gi, gl in enumerate(groups):
                        if any(tuple(sorted(a2)) == k for a2 in gl):
                            lab = gi
                            break
                    if lab is None:
                        stat['label_not_found'] += 1
                        continue
                    n_groups = len(groups)
                    if n_groups < 2 and not keep_forced:
                        stat['forced_dropped'] += 1
                        tr.record_action(oc, act, m._ATTACK_FEATS)
                        continue
                    try:
                        enc = m.get_encoder_input(
                            oc, deck,
                            hist=tr.features(oc, m.card_table),
                            deck_state=dtr.features(oc, deck_ct))
                    except Exception:
                        stat['encoder_error'] += 1
                        continue
                    if len(enc.offset) != m.num_words_encoder:
                        stat['bad_word_count'] += 1
                        continue
                    e_idx.extend(enc.index); e_val.extend(enc.value)
                    e_off.extend(enc.offset); e_ptr.append(len(e_idx))
                    d_idx.extend(dec.index); d_val.extend(dec.value)
                    d_off.extend(dec.offset)
                    d_ptr.append(len(d_idx)); d_optr.append(len(d_off))
                    label.append(lab); ng_a.append(n_groups); out_a.append(outcome)
                    prov.append((ep, seat, slug))
                    stat['examples'] += 1
                    tr.record_action(oc, act, m._ATTACK_FEATS)
                stat['sides'] += 1

    pack = {
        'e_idx': np.asarray(e_idx, np.int32), 'e_val': np.asarray(e_val, np.float32),
        'e_off': np.asarray(e_off, np.int32), 'e_ptr': np.asarray(e_ptr, np.int64),
        'd_idx': np.asarray(d_idx, np.int32), 'd_val': np.asarray(d_val, np.float32),
        'd_off': np.asarray(d_off, np.int32), 'd_ptr': np.asarray(d_ptr, np.int64),
        'd_optr': np.asarray(d_optr, np.int64),
        'label': np.asarray(label, np.int32), 'ng': np.asarray(ng_a, np.int32),
        'out': np.asarray(out_a, np.float32),
    }
    return pack, dict(stat), prov


# --------------------------------------------------------------------------
def extract(slug, pool, index, workers=10, max_games=None, keep_forced=False):
    entry = pool[slug]
    deck = entry['deck']
    eps = entry['eps']
    by_zip = collections.defaultdict(list)
    unplaced = 0
    for ep in eps:
        zn = index.get(ep)
        if zn is None:
            unplaced += 1
            continue
        by_zip[zn].append(ep)
    if max_games:
        kept, budget = collections.defaultdict(list), max_games
        for zn, e in sorted(by_zip.items()):
            take = e[:budget]
            if take:
                kept[zn] = take
                budget -= len(take)
            if budget <= 0:
                break
        by_zip = kept
    n_eps = sum(len(v) for v in by_zip.values())
    if not n_eps:
        raise SystemExit(f'{slug}: none of its {len(eps)} episodes are in {RAW_DIR}')

    m = BX._mod()
    outdir = os.path.join(OUTROOT, slug)
    os.makedirs(outdir, exist_ok=True)
    print(f'[{slug}] {n_eps} of {len(eps)} episodes present across '
          f'{len(by_zip)} archives  |  {BX._loader().describe(m)}', flush=True)
    if unplaced:
        print(f'  {unplaced} episodes ({100*unplaced/max(len(eps),1):.1f}%) are not '
              f'in this archive set -- outside the date range it covers', flush=True)
    print(f'  seats: {"BOTH per episode" if BOTH_SEATS else "best match only"}',
          flush=True)

    tasks = []
    for zn, e in sorted(by_zip.items()):
        zp = os.path.join(RAW_DIR, zn)
        nm = sorted(f'{x}.json' for x in e)
        want = {x: slug for x in e}
        chunk = max(1, len(nm) // max(workers * 2, 1))
        tasks += [(zp, nm[i:i + chunk], want, {slug: deck}, keep_forced, BOTH_SEATS,
                   MATCH_MIN)
                  for i in range(0, len(nm), chunk)]

    fh = {n: open(os.path.join(outdir, f'{n}.bin'), 'wb') for n, _ in ARRAYS}
    counts = {n: 0 for n, _ in ARRAYS}
    base = {'e_ptr': 0, 'd_ptr': 0, 'd_optr': 0}
    stat = collections.Counter()
    prov_all = []
    t0 = time.time()
    done = 0
    # as_completed rather than map, so a chunk on a slow core cannot hold
    # finished chunks behind it. Consuming out of order is safe: chunks are
    # independent, pointer arrays are rebased onto the RUNNING totals as each
    # lands, and provenance rows are appended in the same order the arrays are
    # written, so rows stay aligned with their (ep, seat).
    #
    # MEASURED, and it did NOT speed anything up -- 4,000 episodes ran 160 s
    # with map and 170 s with this, i.e. head-of-line blocking was never the
    # constraint. Kept because it is not worse and removes a failure mode;
    # recorded here so nobody re-tries it expecting a win. What the profile
    # actually shows: 12 workers = 59% total CPU at ~160 s, 22 workers = 93%
    # CPU at ~155 s. The extra workers land on E-cores and SMT siblings and
    # burn 34 more points of CPU for ~4% more throughput. 8 P-cores are doing
    # the work and ~12 workers is the efficient operating point.
    try:
        with ProcessPoolExecutor(max_workers=workers) as pool_ex:
            futs = [pool_ex.submit(_worker, t) for t in tasks]
            for fut in as_completed(futs):
                pack, st, prov = fut.result()
                stat.update(st)
                prov_all.extend(prov)
                for n, dt in ARRAYS:
                    a = pack[n]
                    if n in base:
                        a = a[1:] + base[n]      # drop leading 0, rebase
                        if len(a):
                            base[n] = int(a[-1])
                    a.astype(dt).tofile(fh[n])
                    counts[n] += len(a)
                done += 1
                if done % 8 == 0 or done == len(tasks):
                    el = time.time() - t0
                    eta = el / done * (len(tasks) - done) / 60
                    print(f'  [{el:6.0f}s] {done}/{len(tasks)} chunks, '
                          f'{stat["examples"]} examples, ~{eta:.0f} min left',
                          flush=True)
    finally:
        for f in fh.values():
            f.close()

    n = counts['label']
    meta = {
        'name': slug, 'cluster': slug,
        'source': 'RAW daily kaggle archives + opponent_pool (6).csv',
        'raw_dir': RAW_DIR, 'pool_csv': os.path.basename(POOL_CSV),
        'rating_floor': None,
        'rating_note': f'selection is the CSV episode_ids '
                       f'(train_on={entry.get("train_on")}); no floor applied here',
        'seat_rule': 'both seats' if BOTH_SEATS else 'best-matching seat only',
        'match_min': MATCH_MIN,
        'deploy_json': os.path.basename(DEPLOY_JSON),
        'deck_used': 'each seat\'s own registered 60-card list',
        'layout_id': m.LAYOUT_ID,
        'dec_size': int(m.NEW_DECODER_SIZE),
        'enc_size': int(m.encoder_size),
        'num_words_encoder': int(m.num_words_encoder),
        'history_w': int(m.HISTORY_W),
        'history_slots_trained': len(m.HIST_KEEP),
        'policy_logit_scale_at_extract': float(m.POLICY_LOGIT_SCALE),
        'v86x_flags': {
            'V86_EFF': bool(m.V86_EFF),
            'V86_EFFECT_WORD': bool(m.V86_EFFECT_WORD),
            'V86_LOOKAHEAD': bool(m.V86_LOOKAHEAD),
            'V86_LA_ATTACK': bool(m.V86_LA_ATTACK),
            'V86_LA_ABILITY': bool(m.V86_LA_ABILITY),
            'V86_LA_PLAY': bool(m.V86_LA_PLAY),
            'V86_LA_SUBPROMPT': bool(m.V86_LA_SUBPROMPT),
            'V86_TARGET': bool(m.V86_TARGET),
            'V85_HIST': bool(m.V85_HIST),
        },
        'eff_table_keys': (len(m._EFF.TABLE) if m.V86_EFF else 0),
        'n_examples': n,
        'keep_forced': keep_forced,
        'archetype': entry['archetype'], 'variant': entry['variant'],
        'deployment_slug': slug,
        'decklists': {slug: deck},
        'episodes_in_csv': len(eps),
        'episodes_found': n_eps,
        'episodes_missing_from_archives': unplaced,
        'counts': counts, 'stats': dict(stat),
        'generated': time.strftime('%Y-%m-%d %H:%M:%S'),
        'arrays': {k: v for k, v in ARRAYS},
    }
    json.dump(meta, open(os.path.join(outdir, 'meta.json'), 'w', encoding='utf-8'),
              indent=1, ensure_ascii=False)
    with open(os.path.join(outdir, 'provenance.csv'), 'w', encoding='utf-8') as f:
        f.write('ep,seat,slug\n')
        for ep, seat, sl in prov_all:
            f.write(f'{ep},{seat},{sl}\n')

    bad = sum(v for k, v in stat.items()
              if k.startswith('bad_') or k.endswith('_error') or k == 'label_not_found')
    mb = sum(os.path.getsize(os.path.join(outdir, f'{n}.bin')) for n, _ in ARRAYS) / 1e9
    print(f'[{slug}] {n} examples in {(time.time()-t0)/60:.1f} min '
          f'({mb:.2f} GB) -> {outdir}')
    print(f'  {dict(stat)}')
    if bad:
        print(f'  WARNING {bad} decisions dropped as malformed '
              f'({100*bad/max(bad+n,1):.2f}%)')
    return meta


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('slug', nargs='?', help='deck slug to extract')
    ap.add_argument('--slugs', help='comma-separated slugs')
    ap.add_argument('--all', action='store_true', help='every deck in the CSV')
    ap.add_argument('--list', action='store_true', help='list slugs + episode counts')
    ap.add_argument('--index-only', action='store_true', help='build the index and stop')
    ap.add_argument('--reindex', action='store_true', help='rebuild the episode index')
    ap.add_argument('--resume', action='store_true',
                    help='skip decks already extracted (a COMPLETE one has '
                         'meta.json; meta is written last, so a deck killed '
                         'mid-run has .bin files and no meta and is redone)')
    ap.add_argument('--workers', type=int, default=10)
    ap.add_argument('--max-games', type=int, default=None)
    ap.add_argument('--keep-forced', action='store_true')
    a = ap.parse_args()

    pool = load_pool()
    if a.list:
        idx = build_index(a.reindex)
        rows = []
        for s, e in pool.items():
            present = sum(1 for x in e['eps'] if x in idx)
            rows.append((present, len(e['eps']), s))
        rows.sort(reverse=True)
        print(f'\n{"present":>8} {"in csv":>8}  slug')
        for p, t, s in rows:
            print(f'{p:>8} {t:>8}  {s}')
        print(f'\n{len(rows)} decks | {sum(r[0] for r in rows)} episodes present '
              f'of {sum(r[1] for r in rows)} listed')
        return
    idx = build_index(a.reindex)
    if a.index_only:
        return

    if a.all:
        slugs = list(pool)
    elif a.slugs:
        slugs = [s.strip() for s in a.slugs.split(',') if s.strip()]
    elif a.slug:
        slugs = [a.slug]
    else:
        raise SystemExit('give a slug, --slugs, --all, or --list')
    unknown = [s for s in slugs if s not in pool]
    if unknown:
        raise SystemExit(f'unknown slug(s): {unknown}')

    if a.resume:
        # meta.json is written AFTER every array file is closed, so its
        # presence is the completion marker. A deck interrupted mid-write has
        # .bin files and no meta -- redo it rather than resume into it, since
        # its arrays end at an arbitrary chunk boundary and appending would
        # splice two runs' pointer bases together.
        done, redo = [], []
        for s in list(slugs):
            dd = os.path.join(OUTROOT, s)
            if os.path.exists(os.path.join(dd, 'meta.json')):
                done.append(s)
            elif os.path.isdir(dd):
                redo.append(s)
        slugs = [s for s in slugs if s not in done]
        print(f'resume: {len(done)} already complete, {len(slugs)} to go',
              flush=True)
        for s in redo:
            print(f'  re-doing INCOMPLETE {s} (no meta.json)', flush=True)

    free = shutil.disk_usage(HERE).free / 1e9
    print(f'disk free: {free:.1f} GB | layout {LAYOUT} -> {OUTROOT}', flush=True)
    if free < 15:
        print('  !! under 15 GB free -- a single large deck can exceed that '
              '(grimmsnarl_v1_grp_1100 is 6.5 GB at v86y)', flush=True)

    os.makedirs(OUTROOT, exist_ok=True)
    for i, s in enumerate(slugs, 1):
        print(f'\n=== [{i}/{len(slugs)}] {s} ===', flush=True)
        extract(s, pool, idx, workers=a.workers, max_games=a.max_games,
                keep_forced=a.keep_forced)


if __name__ == '__main__':
    main()
