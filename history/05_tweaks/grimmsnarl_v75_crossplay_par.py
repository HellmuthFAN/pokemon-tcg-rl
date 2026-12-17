# -*- coding: utf-8 -*-
"""Parallel game generation for grimmsnarl_v75_crossplay.

WHY PROCESSES AND NOT GPU BATCHING
  The engine keeps ONE battle in process-global state:

      battle_select(select_list) -> dict          # no battle handle

  So N games cannot be interleaved inside one process, which rules out batching
  many games into one GPU forward pass. Each game must own a process.

  Workers therefore play on CPU with torch.set_num_threads(1): a batch-1 forward
  on a 13M-param model is small, and 12 processes contending for one GPU is
  slower than 12 CPU threads. Measured on the identical workload in
  h2h_parallel.py: 500 games went 268s -> 29s, a 9.2x speedup, with byte-
  identical results.

  The PPO update stays on GPU in the parent, where batching actually applies --
  ~32k samples at MINIBATCH_SIZE 2048.

WEIGHT BROADCAST
  The learner changes every round, so workers cannot hold a stale copy. Each
  round the parent writes state_dict to one file and workers load it. That is
  ~55 MB read by 12 processes per round -- a few hundred ms against ~30s of
  game play, so it is not worth optimising.

EVERYTHING ELSE IS IMPORTED
  Config, model, play_game, gae and ppo_update all come from
  grimmsnarl_v75_crossplay. This file only replaces the game loop. Two copies of
  the encoder or the reward rule is exactly how v69 drifted.

Run:  python grimmsnarl_v75_crossplay_par.py
Env:  WORKERS (default cpu_count-2, capped 12), plus every var the base file reads
"""
import os, sys, json, time, random, collections, math
import numpy as np
import torch
from concurrent.futures import ProcessPoolExecutor

HERE = r'C:\Users\Riyan\Downloads'
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '_sub32'))

import grimmsnarl_v75_crossplay as X    # __main__ guard keeps its loop from firing

WORKERS = int(os.environ.get('WORKERS', min(12, max(1, (os.cpu_count() or 4) - 2))))
WEIGHTS = os.path.join(X.OUT_DIR, '_bcast.pth')
# Opponent models held per worker. Each is ~55 MB, so this x WORKERS is the
# resident cost. Jobs are sorted by opponent, so 2 is enough to avoid reloads.
# Greedy strength against the FROZEN pool, run automatically. Today's collapse
# (78.1% -> 56.0%) was invisible in wr / pl / vl / gn -- every training metric
# looked normal while the deployed policy lost 22 points. The in-run `wr` cannot
# see it because the pool moves too. This is the only number that can.
EVAL_EVERY = int(os.environ.get('EVAL_EVERY', '25'))
EVAL_GAMES = int(os.environ.get('EVAL_GAMES', '6'))
EVAL_BASE  = float(os.environ.get('EVAL_BASE', '78.1'))     # BC baseline, %
# Head-to-head against specific frozen BC clusters, every H2H_EVERY rounds.
# grimmsnarl_v1_grp is a MIRROR (same deck) -- the cleanest read on whether the
# model itself improved. shaymin_v1_grp is a different deck, so it is a matchup
# result and moves for deck reasons too; read the trend, not the absolute.
H2H_EVERY = int(os.environ.get('H2H_EVERY', '100'))
H2H_GAMES = int(os.environ.get('H2H_GAMES', '500'))
H2H_OPPS  = [c for c in os.environ.get(
    'H2H_OPPS', 'grimmsnarl_v1_grp,shaymin_v1_grp').split(',') if c]
EV_EVERY  = int(os.environ.get('EV_EVERY', '50'))   # print the per-deck table every N rounds
OPP_CACHE = int(os.environ.get('OPP_CACHE', 2))
# Cap opponent decisions kept per WON game. 69 opponents x a full game each
# would be ~800k samples resident in the parent; this bounds it.
OPP_PER_GAME = int(os.environ.get('OPP_PER_GAME', 40))


class SV:
    """Minimal stand-in for bc_common's SparseVector, rebuilt parent-side."""
    __slots__ = ('index', 'value', 'offset')
    def __init__(self, i, v, o):
        self.index, self.value, self.offset = i, v, o


def _pack(sv):
    return (np.asarray(sv.index, np.int32), np.asarray(sv.value, np.float32),
            np.asarray(sv.offset, np.int64))


# 'scratch' is ONE opponent-shaped model reused for every opponent. Building a
# CrossplayModel costs ~87ms (13.6M params, mostly embeddings) while loading a
# state_dict into an existing one costs ~1.5ms -- and the old code constructed a
# fresh model per opponent per round, which the profiler showed was 19.6% of all
# generation time. Jobs are sorted by opponent, so one scratch model suffices.
_W = {'model': None, 'stamp': None, 'opp_name': None, 'scratch': None, 'deck': {}}


def worker(task):
    """Play an assigned slice of the round. Returns packed trajectories."""
    stamp, jobs = task
    torch.set_num_threads(1)
    # X.t32 / X.tf read the module-level `dev` at call time. In the parent that
    # is cuda; here the model lives on CPU, so the two must agree or every
    # forward raises "indices is on cuda:0, other tensors on cpu". This is a
    # separate process, so rebinding it cannot affect the parent's GPU update.
    X.dev = torch.device('cpu')
    if _W['stamp'] != stamp:
        m = X.CrossplayModel(X.C.NEW_DECODER_SIZE)
        m.load_state_dict(torch.load(WEIGHTS, map_location='cpu'), strict=False)
        m.eval()
        _W['model'], _W['stamp'] = m, stamp
        _W['opp_name'] = None                # opponents may have been retrained
    learner = _W['model']

    out, opp_out, wins, played = [], [], 0, 0
    pz = [0.0, 0.0, 0]                        # prize bonus / penalty / events
    per = {}                                  # name -> [wins, played], for EV
    # Sort by opponent so each is loaded ONCE and the cache stays tiny.
    # Caching every opponent a shuffled schedule touches meant 69 x 55 MB per
    # worker x 12 workers ~= 45 GB, which killed the pool. Seat alternation is
    # unaffected: it keys off the original game index gi, not list position.
    for gi, name in sorted(jobs, key=lambda t: t[1]):
        if name.endswith('_self'):
            opp, deck = learner, X.LEARNER_DECK
        else:
            if _W['opp_name'] != name:
                if _W['scratch'] is None:
                    _W['scratch'] = X.CrossplayModel(X.C.NEW_DECODER_SIZE)
                    # sa.* at construction is zero-init = exact identity. Keep a
                    # pristine copy: BC/trained opponent files are BARE, so they
                    # only overwrite base.*, and a reused module would otherwise
                    # inherit sa.* from whichever snap_* opponent loaded before
                    # it. Fresh-per-opponent construction hid this; reuse does not.
                    _W['sa0'] = {k: v.clone() for k, v in
                                 _W['scratch'].sa.state_dict().items()}
                mm = _W['scratch']
                p = os.path.join(X.OPP_TRAIN_DIR, name + '.pth')
                src = (os.path.join(X.POOL_DIR, name + '.pth') if name.startswith('snap_')
                       else (p if os.path.exists(p) else os.path.join(X.OPP_DIR, name + '.pth')))
                if not name.startswith('snap_'):
                    mm.sa.load_state_dict(_W['sa0'])   # drop any inherited sa.*
                X.load_ckpt(src, mm)          # format-aware, asserts the keys matched
                mm.eval()
                _W['opp_name'] = name
            opp = _W['scratch']
            if name.startswith('snap_'):
                deck = X.LEARNER_DECK
            else:                             # deck_of() re-reads a json every call
                if name not in _W['deck']:
                    _W['deck'][name] = X.deck_of(name)
                deck = _W['deck'][name]
        traj, res, osamp = X.play_game(learner, opp, deck, gi)
        pz[0] += X.LAST_PRIZE['bonus']; pz[1] += X.LAST_PRIZE['penalty']
        pz[2] += X.LAST_PRIZE['events']
        if not traj or res is None:
            continue
        adv, ret = X.gae(traj)
        for s, a, r in zip(traj, adv, ret):
            e, d = _pack(s['enc']), _pack(s['dec'])
            out.append((e, d, s['k'], s['lp'], a, r))
        # EVERY game, win or lose. The opponent is now trained by the same PPO
        # as the learner, so a loss is not waste -- it produces negative
        # advantage and teaches the opponent what NOT to do. The old code kept
        # only won games because cross-entropy cloning has no way to express
        # "don't"; PPO does. Self-play is still skipped: that is the learner.
        if X.TRAIN_OPPONENTS and osamp and not name.endswith('_self'):
            oadv, oret = X.gae(osamp)
            for s2, a2, r2 in zip(osamp, oadv, oret):
                opp_out.append((name, _pack(s2['enc']), _pack(s2['dec']),
                                s2['k'], s2['lp'], a2, r2))
        wins += res; played += 1
        e_ = per.setdefault(name, [0, 0]); e_[0] += res; e_[1] += 1
    return out, wins, played, opp_out, per, pz


if __name__ == '__main__':
    torch.multiprocessing.set_start_method('spawn', force=True)
    dev = X.dev
    print(f'device={dev}  workers={WORKERS}  learner={X.LEARNER}', flush=True)
    learner = X.CrossplayModel(X.C.NEW_DECODER_SIZE).to(dev)
    X.load_ckpt(X.RESUME, learner)

    HIST_BASE = 23166
    EXTRA = sorted(set(range(X.C.HISTORY_W)) - X.HIST_KEEP)
    if X.HIST_EXTRA:
        with torch.no_grad():
            for _sl in EXTRA:
                learner.base.encoder_bag.weight[HIST_BASE + _sl].zero_()
        print(f'HIST_EXTRA: {len(EXTRA)} slots enabled and ZEROED', flush=True)
    _W0 = learner.base.encoder_bag.weight[HIST_BASE:HIST_BASE + X.C.HISTORY_W].detach().clone()
    print(f'resumed {X.RESUME}', flush=True)

    # Opponent files left in OPP_TRAIN_DIR by a PREVIOUS run are picked up
    # silently by the workers, so a run can inherit a pool it never trained.
    # That is exactly what produced a bogus 71.5% win rate: 57 files written
    # while the resume-prefix bug was live (fine-tuned from random init) made
    # the learner look like it had learned in 3 rounds. Inheriting is only
    # correct when deliberately continuing a run -- make it opt-in.
    _inh = [f for f in os.listdir(X.OPP_TRAIN_DIR)] if os.path.isdir(X.OPP_TRAIN_DIR) else []
    _inh = [f for f in _inh if f.endswith('.pth')]
    if _inh:
        if os.environ.get('RESUME_OPP', '0') == '1':
            print(f'INHERITING {len(_inh)} trained opponents from a previous run '
                  f'(RESUME_OPP=1)', flush=True)
        else:
            _arc = os.path.join(X.OPP_TRAIN_DIR, '_stale')
            os.makedirs(_arc, exist_ok=True)
            for f in _inh:
                os.replace(os.path.join(X.OPP_TRAIN_DIR, f), os.path.join(_arc, f))
            print(f'archived {len(_inh)} stale opponent files -> {_arc}  '
                  f'(set RESUME_OPP=1 to keep them instead)', flush=True)

    # Cumulative per-opponent record. Each round gives an opponent only ~5
    # games, so a per-round win rate is almost pure noise (+-45pp at n=5).
    # The cumulative number is the one that actually means something.
    # Two scratch models reused for every opponent: building one costs ~87ms
    # and there are up to 70 per cycle.
    _OPP_SCRATCH = (X.CrossplayModel(X.C.NEW_DECODER_SIZE).to(dev),
                    X.CrossplayModel(X.C.NEW_DECODER_SIZE).to(dev))
    for _p in _OPP_SCRATCH[1].parameters():
        _p.requires_grad_(False)

    # Per-round metrics CSV + PNG plots, as garchomp_v10_crossplay.py did.
    # A run you cannot plot is a run whose failure you find at the end.
    import csv as _csv
    CSVP = os.path.join(X.OUT_DIR, 'metrics.csv')
    _new = not os.path.exists(CSVP)
    _csvf = open(CSVP, 'a', newline='', encoding='utf-8')
    _csvw = _csv.writer(_csvf)
    if _new:
        _csvw.writerow(['round', 'games', 'wr', 'samples', 'policy_loss',
                        'value_loss', 'entropy', 'kl', 'grad_norm', 'clip_frac',
                        'prize_bonus', 'prize_penalty', 'prize_events',
                        'kept_d', 'extra_d', 'lr', 'ent_coef', 'gen_s', 'upd_s'])
        _csvf.flush()
    HIST = []

    def _plots():
        try:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
        except Exception:
            return
        if len(HIST) < 2:
            return
        xs = [h['round'] for h in HIST]
        panels = [('wr', 'win rate %', 'tab:blue'),
                  ('policy_loss', 'policy loss', 'tab:red'),
                  ('value_loss', 'value loss', 'tab:orange'),
                  ('entropy', 'entropy', 'tab:green'),
                  ('kl', 'KL to reference', 'tab:purple'),
                  ('prize_bonus', 'prize bonus / round', 'tab:brown')]
        fig, axes = plt.subplots(2, 3, figsize=(15, 7))
        for ax, (k, lbl, col) in zip(axes.ravel(), panels):
            ax.plot(xs, [h[k] for h in HIST], linewidth=0.9, color=col)
            ax.set_title(lbl); ax.set_xlabel('round'); ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(X.OUT_DIR, 'metrics.png'), dpi=100)
        plt.close(fig)

    PLOT_EVERY = int(os.environ.get('PLOT_EVERY', 10))

    CUM = collections.defaultdict(lambda: [0, 0])

    # Frozen BC reference for the KL anchor. Lives in the PARENT only -- the
    # rollout workers never need it, and shipping it to them would double their
    # memory for nothing.
    if X.KL_COEF > 0:
        _ref = X.CrossplayModel(X.C.NEW_DECODER_SIZE).to(dev)
        X.load_ckpt(X.KL_REF, _ref)
        _ref.eval()
        for _p in _ref.parameters():
            _p.requires_grad_(False)
        X._REF = _ref
        print(f'KL anchor: coef={X.KL_COEF} ref={X.KL_REF}', flush=True)
    print(f'rollout temperature: {X.ROLLOUT_TEMP}', flush=True)

    opt = torch.optim.Adam(learner.parameters(), lr=X.LR)
    snaps = []
    OPP_BUF = collections.defaultdict(list)
    OPP_ROUNDS = collections.Counter()      # how many times each has trained
    _opp_w0 = {}                            # first-seen weights, for drift


    def train_opponents(rnd, lr_now, ent):
        """Supervised pass on each opponent's own WINNING decisions.

        Writes to OPP_TRAIN_DIR -- bc_models_v75_final/ stays read-only so it
        remains a fixed yardstick to measure drift and progress against.
        """
        done = []
        for nm, buf in list(OPP_BUF.items()):
            if nm.startswith('snap_'):
                # Snapshots are FROZEN past selves of the learner -- they exist to
                # stop the pool drifting away from earlier strategies. Training
                # them defeats the purpose, and their files live in POOL_DIR, not
                # OPP_DIR, so the old code raised FileNotFoundError at round 100
                # (the first SNAP_EVERY boundary) and killed the run.
                OPP_BUF[nm] = []
                continue
            if len(buf) < X.OPP_MIN_SAMPLES:
                continue
            m = _OPP_SCRATCH[0]
            live = os.path.join(X.OPP_TRAIN_DIR, nm + '.pth')
            # `live` was written as m.base.state_dict() -- BARE keys. Loading it
            # into the full CrossplayModel matches nothing under strict=False and
            # silently resets the opponent to random init on its SECOND and every
            # later training round. Both branches must go through load_ckpt.
            X.load_ckpt(live if os.path.exists(live)
                        else os.path.join(X.OPP_DIR, nm + '.pth'), m)
            m.train()
            if nm not in _opp_w0:
                _opp_w0[nm] = m.base.decoder_fc.weight.detach().clone()
            # Same KL anchor the learner gets, but each opponent is anchored to
            # ITS OWN frozen BC checkpoint -- otherwise PPO would erode the pool
            # exactly the way it eroded the learner (78.1% -> 56.0%).
            rf = None
            if X.KL_COEF > 0:
                rf = _OPP_SCRATCH[1]
                X.load_ckpt(os.path.join(X.OPP_DIR, nm + '.pth'), rf)
                rf.eval()
            # Identical optimiser/loss to the learner: clipped surrogate on GAE
            # advantages + value loss + entropy + KL, PPO_EPOCHS passes.
            o2 = torch.optim.Adam(m.parameters(), lr=lr_now)
            st2 = X.ppo_update(m, o2, buf, ent, ref=rf, temp=X.OPP_TEMP)
            nb = max(st2['n'], 1)
            tot = st2['pl'] + X.VALUE_COEF * st2['vl']
            if nb:
                m.eval()
                torch.save(m.base.state_dict(), live)   # BARE keys, like BC
                OPP_ROUNDS[nm] += 1
                drift = float((m.base.decoder_fc.weight.detach() - _opp_w0[nm]).norm())
                done.append((nm, len(buf), tot / nb, drift, OPP_ROUNDS[nm]))
            OPP_BUF[nm] = []
            del o2
        return done
    # Workers play on CPU (X.dev is rebound to cpu inside worker()), but with
    # spawn they re-import this module and torch maps the whole CUDA DLL set
    # anyway -- ~12 x that reservation exhausted the Windows paging file and
    # killed the pool with WinError 1455. Children inherit the environment at
    # spawn time, so blanking it here makes every worker a CPU-only torch. The
    # parent is unaffected: its CUDA context is already initialised above (the
    # learner is on `dev` and _W0 was read off it), and this variable is only
    # consulted at CUDA init.
    assert learner.base.encoder_bag.weight.device.type == dev.type
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    pool = ProcessPoolExecutor(max_workers=WORKERS)

    _t_start = time.time()
    for rnd in range(1, X.ROUNDS + 1):
        t0 = time.time()
        frac = rnd / X.ROUNDS
        for g in opt.param_groups:
            g['lr'] = X.LR + (X.LR_FINAL - X.LR) * frac
        ent = X.ENTROPY_COEF + (X.ENTROPY_COEF_FINAL - X.ENTROPY_COEF) * frac

        torch.save(learner.state_dict(), WEIGHTS)      # broadcast this round

        sched = []
        for c, n in X.QUOTA.items():
            sched += [c] * n
        sched += [s for s in snaps for _ in range(X.SNAP_GAMES)]
        random.shuffle(sched)
        jobs = list(enumerate(sched))
        # contiguous slices keep game-index parity, so each worker alternates
        # seats internally -- an uneven split would bias the seat advantage
        step = math.ceil(len(jobs) / WORKERS)
        tasks = [(rnd, jobs[i:i + step]) for i in range(0, len(jobs), step)]

        samples, wins, played = [], 0, 0
        PER = collections.defaultdict(lambda: [0, 0])
        PZ = [0.0, 0.0, 0]
        for got, w, p, opp_got, per, pz in pool.map(worker, tasks):
            wins += w; played += p
            PZ[0] += pz[0]; PZ[1] += pz[1]; PZ[2] += pz[2]
            for _nm, (_w, _n) in per.items():
                PER[_nm][0] += _w; PER[_nm][1] += _n
            for e, d, k, lp, a, r in got:
                samples.append(dict(enc=SV(*e), dec=SV(*d), k=k, lp=lp, adv=a, ret=r))
            for nm, e, d, k, lp, a2, r2 in opp_got:
                buf = OPP_BUF[nm]
                buf.append(dict(enc=SV(*e), dec=SV(*d), k=k, lp=lp, adv=a2, ret=r2))
                if len(buf) > X.OPP_BUFFER_MAX:
                    del buf[:len(buf) - X.OPP_BUFFER_MAX]
        gen = time.time() - t0

        st = X.ppo_update(learner, opt, samples, ent)
        n = max(st['n'], 1)
        w = learner.base.encoder_bag.weight[HIST_BASE:HIST_BASE + X.C.HISTORY_W].detach()
        dd = (w - _W0).norm(dim=1)
        kk = torch.tensor(sorted(X.HIST_KEEP), device=dd.device)
        hx = f'  kept d={dd[kk].mean():.4f}'
        if X.HIST_EXTRA and EXTRA:
            ee = torch.tensor(EXTRA, device=dd.device)
            hx += f' extra d={dd[ee].mean():.4f}'
        print(f'[r{rnd:>4}] {played:>4}g wr={100*wins/max(played,1):5.1f}%  '
              f'{len(samples):>6} smp  pl={st["pl"]/n:+.4f} vl={st["vl"]/n:.4f} '
              f'ent={st["ent"]/n:.3f} kl={st["kl"]/n:.4f} '
              f'prize={PZ[0]:+.0f}/{PZ[1]:+.0f}({PZ[2]}ev) '
              f'gn={st["gn"]/n:.2f}/{100*st["clipped"]/n:.0f}%clip'
              f'  gen={gen:.0f}s upd={time.time()-t0-gen:.0f}s'
              + hx, flush=True)

        HIST.append(dict(round=rnd, wr=100*wins/max(played, 1),
                         policy_loss=st['pl']/n, value_loss=st['vl']/n,
                         entropy=st['ent']/n, kl=st['kl']/n,
                         prize_bonus=PZ[0]))
        _csvw.writerow([rnd, played, round(100*wins/max(played, 1), 2), len(samples),
                        round(st['pl']/n, 6), round(st['vl']/n, 6),
                        round(st['ent']/n, 4), round(st['kl']/n, 6),
                        round(st['gn']/n, 4), round(st['clipped']/n, 4),
                        round(PZ[0], 2), round(PZ[1], 2), PZ[2],
                        round(float(dd[kk].mean()), 5),
                        round(float(dd[torch.tensor(EXTRA, device=dd.device)].mean()), 5)
                        if EXTRA else 0.0,
                        opt.param_groups[0]['lr'], ent,
                        round(gen, 1), round(time.time() - t0 - gen, 1)])
        _csvf.flush()
        if PLOT_EVERY and rnd % PLOT_EVERY == 0:
            _plots()

        for _nm, (_w, _n) in PER.items():
            CUM[_nm][0] += _w; CUM[_nm][1] += _n
        if rnd % EV_EVERY == 0:
            rows = sorted(CUM.items(), key=lambda kv: kv[1][0] / max(kv[1][1], 1))
            print(f'  --- EV per deck (cumulative over {rnd} rounds, '
                  f'worst first) ---', flush=True)
            for i in range(0, len(rows), 3):
                print('   ' + ' | '.join(
                    f'{k:<22}{v[0]:>4}/{v[1]:<4}{100*v[0]/max(v[1],1):5.1f}%'
                    for k, v in rows[i:i + 3]), flush=True)
            _tw = sum(v[0] for _, v in rows); _tn = sum(v[1] for _, v in rows)
            print(f'   TOTAL {_tw}/{_tn} = {100*_tw/max(_tn,1):.1f}%  '
                  f'(sampled policy -- greedy runs far higher)', flush=True)

        if X.TRAIN_OPPONENTS and rnd % X.OPP_TRAIN_EVERY == 0:
            done = train_opponents(rnd, opt.param_groups[0]['lr'], ent)
            if done:
                done.sort(key=lambda t: -t[1])
                print(f'  OPP TRAINED {len(done)}/{len(X.QUOTA)-1}: ' + ', '.join(
                    f'{nm}(n={k},loss={l:+.3f},drift={dr:.4f},x{c})'
                    for nm, k, l, dr, c in done[:6])
                    + (f'  +{len(done)-6} more' if len(done) > 6 else ''), flush=True)
            else:
                _pend = sum(len(v) for v in OPP_BUF.values())
                print(f'  OPP TRAINED 0 -- none reached OPP_MIN_SAMPLES='
                      f'{X.OPP_MIN_SAMPLES} ({_pend} buffered across '
                      f'{len([v for v in OPP_BUF.values() if v])} opponents)', flush=True)
        torch.save(learner.state_dict(), os.path.join(X.OUT_DIR, 'latest.pth'))
        if EVAL_EVERY and rnd % EVAL_EVERY == 0:
            import subprocess, re
            _lp = os.path.join(X.OUT_DIR, 'latest.pth')
            _r = subprocess.run(
                [sys.executable, 'eval_pool.py', _lp, str(EVAL_GAMES), str(WORKERS)],
                cwd=HERE, capture_output=True, text=True,
                env=dict(os.environ, OPP_DIR='bc_models_v75_final',
                         CUDA_VISIBLE_DEVICES='-1'))
            _m = re.search(r'OVERALL\s+(\d+)/(\d+)\s+=\s+([\d.]+)%', _r.stdout or '')
            if _m:
                _pct = float(_m.group(3))
                _d = _pct - EVAL_BASE
                print(f'  >>> GREEDY vs FROZEN POOL @r{rnd}: {_m.group(1)}/{_m.group(2)} '
                      f'= {_pct:.1f}%   baseline {EVAL_BASE:.1f}%   {_d:+.1f}pp'
                      f'   {"OK" if _d > -3 else "*** DEGRADING ***"}', flush=True)
            else:
                print(f'  >>> greedy eval FAILED: {(_r.stderr or "")[-200:]}', flush=True)

        if H2H_EVERY and rnd % H2H_EVERY == 0:
            import subprocess, re
            _lp = os.path.join(X.OUT_DIR, 'latest.pth')
            for _cl in H2H_OPPS:
                _r = subprocess.run(
                    [sys.executable, 'h2h_bc.py', _lp, _cl, str(H2H_GAMES), str(WORKERS)],
                    cwd=HERE, capture_output=True, text=True,
                    env=dict(os.environ, CUDA_VISIBLE_DEVICES='-1'))
                _m = re.search(r'^H2H .*$', _r.stdout or '', re.M)
                print(f'  >>> @r{rnd} vs BC {_m.group(0)[4:] if _m else "FAILED: " + (_r.stderr or "")[-160:]}',
                      flush=True)

        if rnd % X.SNAP_EVERY == 0:
            nm = f'snap_r{rnd}'
            torch.save(learner.state_dict(), os.path.join(X.POOL_DIR, nm + '.pth'))
            snaps.append(nm)
            print(f'  snapshot {nm} -> pool ({len(snaps)} total)', flush=True)
        if X.MAX_HOURS and (time.time() - _t_start) / 3600 >= X.MAX_HOURS:
            print(f'MAX_HOURS {X.MAX_HOURS} reached at round {rnd}; '
                  f'latest.pth is saved and usable.', flush=True)
            break
    pool.shutdown()
