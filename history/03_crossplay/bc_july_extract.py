# -*- coding: utf-8 -*-
"""Extract BC pairs from the July 1-10 dumps for the selected archetypes.

Selection per archetype (matches the user's standing rule):
  * only teams with a leaderboard Score (>= FLOOR), pooled within BAND of that
    archetype's best-scoring team  -> one playstyle tier, not a skill blur
  * capped at CAP games per archetype
Labels use the PROVEN off-by-one pairing: obs[s] answered by action[s+1].
Encoding is the NEW location-fix decoder (73853), same as bc_extract_decks.py,
so these pairs merge directly with bc_data/*.pkl.

Output: bc_archive/pairs/<slug>.pkl        (this window's pairs, per archetype)
        bc_archive/july_decklists.json     (canonical deck per archetype)
        bc_archive/july_extract_report.txt

Run:  python bc_july_extract.py [N_PROCS] [CAP]
"""
import os, sys, json, zipfile, pickle, time, collections
from concurrent.futures import ProcessPoolExecutor

try: sys.stdout.reconfigure(encoding='utf-8', errors='replace')
except Exception: pass
HERE = r'C:\Users\Riyan\Downloads'
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '_sub32'))

RAW = os.path.join(HERE, 'bc_archive', 'raw')
N_PROCS = int(sys.argv[1]) if len(sys.argv) > 1 else 18
CAP = int(sys.argv[2]) if len(sys.argv) > 2 else 800
BAND = float(os.environ.get('BC_BAND', '80'))     # pool within this many rating pts of best; huge = disable
FLOOR = float(os.environ.get('BC_FLOOR', '1000'))  # never pool a team below this
ONLY = [s for s in os.environ.get('BC_ONLY', '').split(',') if s]  # restrict to these slugs
OUTDIR = os.environ.get('BC_OUTDIR', os.path.join('bc_archive', 'pairs'))

# archetype -> slug. Existing 6 keep their slugs so pairs merge with bc_data/.
SLUG = {
    "Marnie's Grimmsnarl ex": 'grimmsnarl',
    'Shaymin': 'shaymin',
    "Cynthia's Garchomp ex": 'garchomp',
    'Dragapult ex': 'dragapult',
    "Team Rocket's Mewtwo ex": 'mewtwo',
    'Mega Sharpedo ex': 'sharpedo',
    # new, high-rated in this window
    'Mega Kangaskhan ex': 'kangaskhan',
    'Cornerstone Mask Ogerpon ex': 'ogerpon',
    'Archaludon ex': 'archaludon',
    'Mega Starmie ex': 'starmie',
    'Bloodmoon Ursaluna': 'ursaluna',
    'Genesect': 'genesect',
    'Yveltal': 'yveltal',
    'Hop’s Snorlax': 'snorlax',
}


def worker(args):
    """Extract BC pairs for a batch of (zip, member, side, deck) jobs."""
    zpath, jobs = args
    import bc_common as C
    from cg.api import to_observation_class
    z = zipfile.ZipFile(zpath)
    out = []; st = collections.Counter()
    for (member, side, deck, reward) in jobs:
        try:
            g = json.loads(z.open(member).read())
        except Exception:
            st['bad_json'] += 1; continue
        steps = g.get('steps') or []
        outcome = 1 if reward == 1 else (-1 if reward == -1 else 0)
        for s in range(len(steps) - 1):
            rec = steps[s][side]
            if rec.get('status') != 'ACTIVE': continue
            ob = rec.get('observation') or {}
            if ob.get('select') is None: continue
            opt = ob['select'].get('option') or []
            if len(opt) < 2: st['forced'] += 1; continue
            act = steps[s + 1][side].get('action') or []
            if len(act) == 0: st['empty'] += 1; continue
            if len(act) >= 60: continue
            try:
                obs = to_observation_class(ob)
                cands = C.enumerate_actions(obs)
                want = sorted(act)
                k = next((i for i, c in enumerate(cands) if sorted(c) == want), None)
                if k is None: st['unmatched'] += 1; continue
                sv_enc = C.get_encoder_input(obs, deck)
                sv_dec, groups = C.get_decoder_input_new(obs, cands)
                gi = next((gg for gg, grp in enumerate(groups) if cands[k] in grp), None)
                if gi is None: st['nogroup'] += 1; continue
            except Exception:
                st['encode_err'] += 1; continue
            out.append(((list(sv_enc.index), list(sv_enc.value), list(sv_enc.offset)),
                        (list(sv_dec.index), list(sv_dec.value), list(sv_dec.offset)),
                        gi, len(groups), outcome))
            st['labeled'] += 1
    return out, st


if __name__ == '__main__':
    t0 = time.time()
    recs = json.load(open(os.path.join(HERE, 'bc_archive', 'july_index.json')))
    by = collections.defaultdict(list)
    for r in recs:
        if r['arch'] in SLUG and (not ONLY or SLUG[r['arch']] in ONLY): by[r['arch']].append(r)

    os.makedirs(os.path.join(HERE, OUTDIR), exist_ok=True)
    report = ['=' * 96, f'JULY 1-10 BC EXTRACTION  (cap={CAP}, band={BAND}, floor={FLOOR}, out={OUTDIR})',
              f'{"ARCHETYPE":30} {"slug":12} {"best":>6} {"teams":>6} {"games":>7} {"pairs":>9}', '-' * 96]
    decklists = {}

    for arch, lst in sorted(by.items(), key=lambda x: -len(x[1])):
        slug = SLUG[arch]
        scored = [r for r in lst if r['score'] is not None and r['score'] >= FLOOR]
        if not scored:
            report.append(f'{arch[:30]:30} {slug:12} {"-":>6} {"-":>6} {"0":>7} {"skip: no team >= floor":>9}')
            continue
        best = max(r['score'] for r in scored)
        # quality-first, but widen the band if the top tier is too thin to be useful
        MIN_GAMES = 150
        used_band = BAND
        for b in (BAND, 150.0, 250.0, 400.0):
            keep = [r for r in scored if r['score'] >= best - b]
            used_band = b
            if len(keep) >= MIN_GAMES: break
        keep.sort(key=lambda r: -r['score'])
        keep = keep[:CAP]
        teams = sorted({r['team'] for r in keep})
        # canonical deck = most common decklist among the kept games
        dk = collections.Counter(r['deck_key'] for r in keep).most_common(1)[0][0]
        decklists[slug] = {'archetype': arch, 'deck': [int(x) for x in dk.split(',')],
                           'best_score': best, 'teams': teams}
        # group jobs by zip
        perzip = collections.defaultdict(list)
        for r in keep:
            zp = os.path.join(RAW, f"pokemon-tcg-ai-battle-episodes-{r['day']}.zip")
            perzip[zp].append((r['ep'] + '.json', r['side'],
                               [int(x) for x in r['deck_key'].split(',')], r['reward']))
        tasks = []
        for zp, jobs in perzip.items():
            CH = max(1, len(jobs) // max(1, N_PROCS) + 1)
            for i in range(0, len(jobs), CH):
                tasks.append((zp, jobs[i:i + CH]))
        pairs = []; stat = collections.Counter()
        with ProcessPoolExecutor(max_workers=N_PROCS) as pool:
            for o, s in pool.map(worker, tasks):
                pairs.extend(o); stat.update(s)
        import bc_common as C, bc_store
        npairs = len(pairs)
        bc_store.save(os.path.join(HERE, OUTDIR, f'{slug}.npz'), pairs,
                      {'slug': slug, 'archetype': arch, 'deck': decklists[slug]['deck'],
                       'dec_size': C.NEW_DECODER_SIZE,
                       'window': '2026-07-01..2026-07-10', 'teams': teams, 'best_score': best})
        del pairs[:]
        line = f"{arch[:30]:30} {slug:12} {best:>6.0f} {len(teams):>6} {len(keep):>7} {npairs:>9}  band±{used_band:.0f}"
        report.append(line)
        print(f'[{int(time.time()-t0)}s] {line}', flush=True)

    json.dump(decklists, open(os.path.join(HERE, 'bc_archive', 'july_decklists.json'), 'w'), indent=1)
    report.append('-' * 96)
    report.append(f'elapsed {int(time.time()-t0)}s; pairs -> bc_archive/pairs/, decks -> bc_archive/july_decklists.json')
    txt = '\n'.join(report)
    open(os.path.join(HERE, 'bc_archive', 'july_extract_report.txt'), 'w', encoding='utf-8').write(txt)
    print('\n' + txt)
