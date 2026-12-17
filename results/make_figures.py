# -*- coding: utf-8 -*-
"""Regenerate every figure in results/figures/ from results/data/*.csv.

    python results/make_figures.py

Dark theme to match the README GIFs. Categorical slots (validated on #0f1420 with
the dataviz palette checker: lightness, chroma, CVD and contrast all pass):
blue #338ced, orange #e76624, aqua #00a888 - used in that fixed order.
"""
import os, csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

HERE = os.path.dirname(os.path.abspath(__file__))
DATA, FIG = os.path.join(HERE, 'data'), os.path.join(HERE, 'figures')
os.makedirs(FIG, exist_ok=True)
SURF, TXT, TXT2, GRID = '#0f1420', '#efefef', '#9c9c9c', '#262f44'
S1, S2, S3 = '#338ced', '#e76624', '#00a888'
plt.rcParams.update({'figure.facecolor': SURF, 'axes.facecolor': SURF, 'savefig.facecolor': SURF,
                     'axes.edgecolor': GRID, 'axes.labelcolor': TXT2, 'xtick.color': TXT2, 'ytick.color': TXT2,
                     'text.color': TXT, 'font.size': 11, 'axes.titlesize': 14, 'axes.titleweight': 'bold',
                     'axes.titlelocation': 'left', 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.8,
                     'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False,
                     'legend.labelcolor': TXT})


def rows(name): return list(csv.DictReader(open(os.path.join(DATA, name), encoding='utf-8')))
def save(fig, name):
    fig.savefig(os.path.join(FIG, name), dpi=150, bbox_inches='tight'); plt.close(fig); print('wrote', name)
pct = FuncFormatter(lambda v, _: f'{v:.0f}%')


# 2. the two v88 leagues: win rate vs training pool (line) + eval vs its own start (dots)
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
for ax, (name, title) in zip(axes, (('league_v88_thwackey', 'Thwackey / Dipplin league'),
                                    ('league_v88_mega_lucario', 'Mega Lucario league'))):
    c = [r for r in rows(name + '.csv') if r['session'] == '1']
    e = [r for r in rows(name + '_evals.csv') if r['eval'] == 'eval_vs_start' and r['session'] == '1']
    ax.plot([int(r['round']) for r in c], [float(r['win_rate_vs_training_pool']) for r in c], color=S1, lw=1.6,
            label='win rate vs the (also-training) pool')
    ax.plot([int(r['after_round']) for r in e], [float(r['win_rate']) for r in e], color=S2, lw=0, marker='o', ms=8,
            mec=SURF, mew=2, label='eval vs its own BC start (1,000 games)')
    ax.axhline(50, color=TXT2, lw=1, ls='--'); ax.yaxis.set_major_formatter(pct); ax.set_ylim(0, 100)
    ax.set_title(title + ' (first session)'); ax.set_xlabel('league round')
axes[0].legend(loc='lower right', fontsize=10)
fig.suptitle('v88 leagues: the pool win rate drifts with the opponents; the eval vs start is the real progress signal',
             x=0.01, ha='left', fontsize=11, color=TXT2, y=1.02)
save(fig, 'league_v88_curves.png')

# 3. head-to-head: what each change was worth (bars vs a 50% line)
h = rows('headtohead.csv')
pick = [r for r in h if r['model'].startswith(('v79', 'v80', 'v81', 'v83', 'v84', 'v85', 'v86y BC', 'v88 BC', 'v89',
                                               'v88 league'))]
fig, ax = plt.subplots(figsize=(9, 0.42 * len(pick) + 1.2))
ys = list(range(len(pick)))[::-1]
vals = [float(r['win_rate_pct']) for r in pick]
ax.barh(ys, vals, color=S1, height=0.62)
ax.axvline(50, color=TXT2, lw=1, ls='--')
ax.set_yticks(ys, [f"{r['model']}  vs  {r['opponent']}" for r in pick], fontsize=9.5)
for y, v, r in zip(ys, vals, pick):
    ax.text(v + 1, y, f"{v:.1f}%  ({int(r['games']):,} g)", va='center', fontsize=9.5, color=TXT)
ax.set_xlim(0, 100); ax.xaxis.set_major_formatter(pct); ax.grid(axis='y', visible=False)
ax.set_title('Head-to-head win rate of each change  (50% = no difference)')
save(fig, 'headtohead.png')

# 4. critic quality across runs
fig, ax = plt.subplots(figsize=(9, 3.8))
for name, lab, col in (('garchomp_v10_crossplay', 'Garchomp v10 crossplay (Jul)', S3),
                       ('thwackey_v88_league', 'v88 Thwackey league (Aug)', S1),
                       ('mega_lucario_v88_league', 'v88 Mega Lucario league (Aug)', S2)):
    c = rows(os.path.join('training_curves', name + '.csv')); xs = [int(r['round']) for r in c]
    ys_ = [float(r['explained_variance']) for r in c]
    k = 9; sm = [sum(ys_[max(0, i - k):i + 1]) / len(ys_[max(0, i - k):i + 1]) for i in range(len(ys_))]
    ax.plot(xs, sm, color=col, lw=2, label=lab)
ax.set_ylim(0, 1); ax.set_xlabel('round'); ax.set_ylabel('explained variance (10-round mean)')
ax.set_title("Critic quality: how much of the game's outcome the value head explains")
ax.legend(loc='lower right', fontsize=10)
save(fig, 'critic_explained_variance.png')

# 4b. one 2x2 training-curve sheet per model (only runs whose model identity is verified)
MODELS = [
    ('garchomp_v9_crossplay', "Garchomp v9 crossplay  ·  Cynthia's Garchomp ex  ·  Jul 27  ·  654 rounds",
     'value token + decoder self-attention  ·  result: 84.2% vs 4 meta copy-bots at round 650'),
    ('garchomp_v10_crossplay', "Garchomp v10 crossplay  ·  Cynthia's Garchomp ex  ·  Jul 28-29  ·  1,180 rounds",
     'opponents train too  ·  result: 79.4% vs the Grimmsnarl v3 copy-bot at round 445'),
    ('grimmsnarl_v11_crossplay', "Grimmsnarl v11 crossplay  ·  Marnie's Grimmsnarl ex  ·  Aug 1  ·  200 rounds",
     'new move (action) features  ·  result: 90.4% vs the Garchomp copy-bot'),
    ('grimmsnarl_v12_crossplay', "Grimmsnarl v12 crossplay  ·  Marnie's Grimmsnarl ex  ·  Aug 1  ·  200 rounds",
     'new board features + loss reweighting  ·  result: 77.2% vs the Garchomp copy-bot'),
    ('thwackey_v88_league', 'v88 Thwackey / Dipplin league  ·  Aug 16-17  ·  239 rounds (two sessions)',
     'v88 league recipe  ·  result: 57% -> 77% vs its own starting copy-bot over the first 110 rounds'),
    ('mega_lucario_v88_league', 'v88 Mega Lucario league  ·  Aug 16  ·  92 rounds',
     'v88 league recipe  ·  result: 58% -> 68% vs its own starting copy-bot'),
]
PANELS = [('policy_loss', 'Policy loss (PPO clip objective)', None),
          ('value_loss', 'Value loss (critic MSE)', None),
          ('grad_norm', 'Gradient norm (before clipping)', None),
          ('explained_variance', 'Explained variance (critic)', (0, 1))]
for name, title, sub in MODELS:
    c = rows(os.path.join('training_curves', name + '.csv'))
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.4))
    for ax, (col, lab, ylim) in zip(axes.flat, PANELS):
        pts = [(int(r['round']), float(r[col])) for r in c if r[col] not in ('', None)]
        ax.set_title(lab, fontsize=12)
        if not pts:
            ax.text(0.5, 0.5, 'not logged for this run', ha='center', va='center', color=TXT2,
                    transform=ax.transAxes, fontsize=11)
            ax.set_xticks([]); ax.set_yticks([]); continue
        xs, ys_ = zip(*pts); k = 9
        sm = [sum(ys_[max(0, i - k):i + 1]) / len(ys_[max(0, i - k):i + 1]) for i in range(len(ys_))]
        ax.plot(xs, ys_, color=S1, lw=1, alpha=0.35)
        ax.plot(xs, sm, color=S1, lw=2)
        if ylim: ax.set_ylim(*ylim)
        ax.set_xlabel('round', fontsize=10)
    fig.suptitle(title, x=0.01, ha='left', fontsize=14, fontweight='bold', color=TXT, y=1.03)
    fig.text(0.01, 0.975, sub + '   (faint: per round, solid: 10-round mean)', ha='left', fontsize=10.5, color=TXT2)
    fig.tight_layout(h_pad=2.2)
    save(fig, f'curves_{name}.png')

# 5. the meta: top archetypes, Jul 11 - Aug 1
m = rows('meta_2026-07-11_08-01.csv')[:12][::-1]
fig, ax = plt.subplots(figsize=(9, 5.2))
cols = [S2 if 'Grimmsnarl' in r['archetype'] else S1 for r in m]
ax.barh(range(len(m)), [int(r['games']) for r in m], color=cols, height=0.62)
ax.set_yticks(range(len(m)), [r['archetype'] for r in m])
for i, r in enumerate(m):
    ax.text(int(r['games']) + 600, i, f"{int(r['games']):,}  ·  WR {r['win_rate_pct']}%",
            va='center', fontsize=9.5, color=TXT)
ax.set_xlim(0, 90000); ax.grid(axis='y', visible=False); ax.set_xlabel('games on the ladder (episode-sides)')
ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v / 1000:.0f}k'))
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=S2, label='our deck'), Patch(color=S1, label='other archetypes')],
          loc='lower right', fontsize=10)
ax.set_title('Most-played decks on the ladder, Jul 11 - Aug 1')
save(fig, 'meta_top_decks.png')
