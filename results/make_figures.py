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


# 1. leaderboard climb (rank, lower is better)
lb = rows('leaderboard.csv')
fig, ax = plt.subplots(figsize=(8, 3.6))
x = list(range(len(lb))); rk = [int(r['rank']) for r in lb]
ax.plot(x, rk, color=S1, lw=2, marker='o', ms=8, mec=SURF, mew=2)
ax.invert_yaxis(); ax.set_xticks(x, [r['date'][5:] for r in lb]); ax.set_ylabel('public leaderboard rank')
for i, r in enumerate(lb):
    ax.annotate(f"#{int(r['rank']):,} of {int(r['teams']):,}\nscore {float(r['score']):.0f}", (i, rk[i]),
                textcoords='offset points', xytext=(48, 6) if i == 0 else (0, -30), ha='center', fontsize=10, color=TXT)
ax.set_ylim(3500, -300); ax.set_title('Team Phil_Hellmuth on the Kaggle ladder (2026)')
save(fig, 'leaderboard_climb.png')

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
for name, lab, col in (('crossplay_garchomp_v10.csv', 'Garchomp v10 crossplay (Jul)', S3),
                       ('league_v88_thwackey.csv', 'v88 Thwackey league (Aug)', S1),
                       ('league_v88_mega_lucario.csv', 'v88 Mega Lucario league (Aug)', S2)):
    c = [r for r in rows(name) if r.get('session', '1') == '1']; xs = [int(r['round']) for r in c]
    ys_ = [float(r['explained_variance']) for r in c]
    k = 9; sm = [sum(ys_[max(0, i - k):i + 1]) / len(ys_[max(0, i - k):i + 1]) for i in range(len(ys_))]
    ax.plot(xs, sm, color=col, lw=2, label=lab)
ax.set_ylim(0, 1); ax.set_xlabel('round'); ax.set_ylabel('explained variance (10-round mean)')
ax.set_title("Critic quality: how much of the game's outcome the value head explains")
ax.legend(loc='lower right', fontsize=10)
save(fig, 'critic_explained_variance.png')

# 5. the meta: top archetypes, Jul 11 - Aug 1
m = rows('meta_2026-07-11_08-01.csv')[:12][::-1]
fig, ax = plt.subplots(figsize=(9, 5.2))
cols = [S2 if 'Grimmsnarl' in r['archetype'] else S1 for r in m]
ax.barh(range(len(m)), [int(r['games']) for r in m], color=cols, height=0.62)
ax.set_yticks(range(len(m)), [r['archetype'] for r in m])
for i, r in enumerate(m):
    ax.text(int(r['games']) + 600, i, f"{int(r['games']):,}  ·  WR {r['win_rate_pct']}%  ·  best {r['best_team_rating']}",
            va='center', fontsize=9.5, color=TXT)
ax.set_xlim(0, 90000); ax.grid(axis='y', visible=False); ax.set_xlabel('games on the ladder (episode-sides)')
ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v / 1000:.0f}k'))
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=S2, label='our deck'), Patch(color=S1, label='other archetypes')],
          loc='lower right', fontsize=10)
ax.set_title('Most-played decks on the ladder, Jul 11 - Aug 1 (306k sides scanned over 32 days)')
save(fig, 'meta_top_decks.png')
