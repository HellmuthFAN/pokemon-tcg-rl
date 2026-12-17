#### [← Back to README](../README.md) &nbsp;·&nbsp; [Glossary →](glossary.md)

<br>

# Training curves, one model at a time

Every chart on this page belongs to **one named training run**: we know which deck, which version, when it
ran, and what the resulting model measured in head-to-head games. Runs whose logs can't be tied to a
specific model are left out.

<br>

## How to read the four panels

| Panel | What it is | What "healthy" looks like |
|---|---|---|
| **Policy loss** | The PPO clipped objective on each round's games. It's built from *normalised* advantages, so it hovers near zero by design. | Small, noisy, no drift. A loss that keeps sliding means the policy is changing too fast. |
| **Value loss** | Mean squared error of the critic's prediction against the actual discounted return. | Falls quickly at the start, then settles. A rise late in a run means the opponents changed. |
| **Gradient norm** | Size of the gradient before clipping (clip = 1.0). | Stable. Steady growth or spikes mean the updates are getting unstable. |
| **Explained variance** | How much of the game's outcome the critic explains: 1 = perfect, 0 = no better than guessing the average. | Climbs early, then plateaus. Higher is a better critic, and better advantages for PPO. |

Faint line: each round. Solid line: 10-round mean.

<br>

---

<br>

## v88 Thwackey / Dipplin league

*August 16-17 · 239 rounds over two sessions · learner: Thwackey/Dipplin BC-trained bot warm start, 68-opponent pool*

![Thwackey v88 league curves](../results/figures/curves_thwackey_v88_league.png)

- **Result:** 57% → 77% against its own starting BC-trained bot over the first 110 rounds (1,000-game evals every 10 rounds).
- The critic learns fast (explained variance 0.1 → 0.6 in ~10 rounds) and keeps improving slowly to ~0.7.
- Value loss rises over the first ~25 rounds, then falls steadily.

<br>

---

<br>

## v88 Mega Lucario league

*August 16 · 92 rounds · learner: Mega Lucario BC-trained bot warm start*

![Mega Lucario v88 league curves](../results/figures/curves_mega_lucario_v88_league.png)

- **Result:** 58% → 68% against its own starting BC-trained bot.
- This run's log has no gradient-norm column, so that panel is empty rather than filled from another run.
- The critic settles at ~0.55 explained variance, lower than Thwackey's ~0.7.

<br>

---

<br>

## Grimmsnarl v11 crossplay

*August 1 · 200 rounds · Marnie's Grimmsnarl ex · new move (action) features*

![Grimmsnarl v11 crossplay curves](../results/figures/curves_grimmsnarl_v11_crossplay.png)

- **Result:** 90.4% against the Garchomp BC-trained bot.
- v11 taught the move words what Supporters and Trainers do and made identical-looking targets
  distinguishable. It was the better **player** of the two August 1 runs.

<br>

---

<br>

## Grimmsnarl v12 crossplay

*August 1 · 200 rounds · Marnie's Grimmsnarl ex · new board features + loss reweighting*

![Grimmsnarl v12 crossplay curves](../results/figures/curves_grimmsnarl_v12_crossplay.png)

- **Result:** 77.2% against the Garchomp BC-trained bot.
- Same setup as v11, but it changed how the **board** is described and up-weighted losing positions in the
  value loss. It was the better-calibrated **critic** but the weaker player, which is why v11's features were
  kept and the reweighting was dropped.

<br>

---

<br>

## Garchomp v10 crossplay

*July 28-29 · 1,180 rounds · Cynthia's Garchomp ex · opponents train too*

![Garchomp v10 crossplay curves](../results/figures/curves_garchomp_v10_crossplay.png)

- **Result:** 79.4% against the Grimmsnarl v3 BC-trained bot at round 445.
- The longest run in the project: explained variance reaches ~0.75 and stays there.

<br>

---

<br>

## Garchomp v9 crossplay

*July 27 · 654 rounds · Cynthia's Garchomp ex · first run with the `[VALUE]` token and decoder self-attention*

![Garchomp v9 crossplay curves](../results/figures/curves_garchomp_v9_crossplay.png)

- **Result:** 84.2% against four meta BC-trained bots (Lucario, Dragapult, Kangaskhan, Ogerpon) at round 650.

<br>

---

<br>

## Not shown

- **The final v88 Grimmsnarl league** (the model behind the final submission) ran on a rented server, and its
  training log isn't in this repository. Its results are the measured head-to-heads: 57.7% / 59.3% / 58.8%
  against its own start at three checkpoints ([`results/data/headtohead.csv`](../results/data/headtohead.csv)).
- Smoke tests, crashed runs, and the Aug 14 league that trained against wrongly loaded opponents.

Data: [`results/data/training_curves/`](../results/data/training_curves/) · Charts: `python results/make_figures.py`
