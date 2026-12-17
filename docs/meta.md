# The decks on the leaderboard

Every ladder game in the Kaggle daily episode dumps was classified by deck (both sides), then
joined to the public leaderboard by team name. These scans told us **what to imitate** (which
pilots to clone, at what rating floor) and **what to train against** (the opponent pool and its
per-deck quotas).

![Most-played decks, Jul 11 - Aug 1](../results/figures/meta_top_decks.png)

How to read the columns:

- **Games**: episode-sides that played the archetype (a game between two decks counts once per side).
- **Best team rating**: the highest current leaderboard score among teams piloting it, from the leaderboard
  snapshot of that window. It's a team's standing, not the strength of every game.
- **Teams ≥1050**: how many distinct teams rated 1050+ played it. This is the best single "is this deck
  really good" signal: volume alone mostly measures one or two heavy submitters.
- **Lists**: distinct exact 60-card decklists seen under the archetype name.
- **Win rate**: across all its games, all pilot strengths.

Raw tables: [`results/data/meta_2026-07-11_08-01.csv`](../results/data/meta_2026-07-11_08-01.csv),
[`results/data/meta_2026-07-01_07-10.csv`](../results/data/meta_2026-07-01_07-10.csv).

## Jul 11 - Aug 1 (42 archetypes, 176,312 sides)

| # | Archetype | Games | Share | Teams | Best team rating | Teams ≥1050 | Lists | Win rate |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | Marnie's Grimmsnarl ex | 62,883 | 35.7% | 268 | 1216 | 33 | 55 | 49.9% |
| 2 | Shaymin | 40,143 | 22.8% | 194 | 1187 | 18 | 34 | 48.9% |
| 3 | Mega Kangaskhan ex | 23,381 | 13.3% | 113 | 1187 | 18 | 44 | 50.0% |
| 4 | Team Rocket's Mewtwo ex | 13,490 | 7.7% | 47 | 1187 | 10 | 31 | 53.0% |
| 5 | Cynthia's Garchomp ex | 8,604 | 4.9% | 48 | 1095 | 6 | 17 | 49.8% |
| 6 | Alakazam (engine-only) | 5,774 | 3.3% | 64 | 1216 | 7 | 35 | 46.4% |
| 7 | Dragapult ex | 4,780 | 2.7% | 25 | 1194 | 7 | 28 | 51.3% |
| 8 | Mega Starmie ex | 3,912 | 2.2% | 19 | 1080 | 2 | 27 | 51.4% |
| 9 | Thwackey | 3,556 | 2.0% | 21 | 1094 | 7 | 10 | 52.8% |
| 10 | Mega Lopunny ex | 2,610 | 1.5% | 16 | 1194 | 5 | 15 | 56.6% |
| 11 | Cornerstone Mask Ogerpon ex | 1,620 | 0.9% | 18 | 1120 | 3 | 12 | 45.8% |
| 12 | Teal Mask Ogerpon ex | 1,276 | 0.7% | 12 | 1187 | 4 | 4 | 59.1% |
| 13 | Mega Lucario ex | 700 | 0.4% | 36 | 1194 | 1 | 22 | 38.1% |
| 14 | Brambleghast | 596 | 0.3% | 7 | 984 | 0 | 7 | 46.1% |
| 15 | Blaziken ex | 521 | 0.3% | 3 | 1065 | 1 | 3 | 51.8% |
| 16 | Archaludon ex | 518 | 0.3% | 45 | 1002 | 0 | 30 | 38.6% |
| 17 | Genesect | 394 | 0.2% | 4 | 1094 | 1 | 2 | 56.9% |
| 18 | Team Rocket's Articuno | 367 | 0.2% | 5 | 1074 | 1 | 6 | 48.0% |
| 19 | Togekiss | 310 | 0.2% | 5 | 870 | 0 | 6 | 45.2% |
| 20 | Crustle | 256 | 0.1% | 15 | 961 | 0 | 8 | 39.1% |
| 21 | N’s Zoroark ex | 83 | 0.0% | 1 | 920 | 0 | 4 | 49.4% |
| 22 | Seaking | 76 | 0.0% | 2 | 996 | 0 | 2 | 64.5% |
| 23 | Mega Venusaur ex | 74 | 0.0% | 2 | 1105 | 1 | 2 | 62.2% |
| 24 | Mega Gardevoir ex | 68 | 0.0% | 1 | 935 | 0 | 7 | 35.3% |
| 25 | Hydrapple ex | 68 | 0.0% | 1 | 1048 | 0 | 2 | 50.0% |
| 26 | Rillaboom | 45 | 0.0% | 1 | 1094 | 1 | 1 | 51.1% |

## Jul 1 - 10 (43 archetypes, 102,780 sides, top 20)

| # | Archetype | Games | Share | Teams | Best team rating | Teams ≥1050 | Lists | Win rate |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | Marnie's Grimmsnarl ex | 23,570 | 22.9% | 73 | 1179 | 11 | 32 | 51.9% |
| 2 | Alakazam (engine-only) | 15,902 | 15.5% | 125 | 1176 | 7 | 72 | 46.3% |
| 3 | Mega Kangaskhan ex | 10,469 | 10.2% | 23 | 1150 | 2 | 17 | 54.9% |
| 4 | Shaymin | 9,738 | 9.5% | 31 | 1179 | 3 | 37 | 50.6% |
| 5 | Cornerstone Mask Ogerpon ex | 6,395 | 6.2% | 18 | 1176 | 2 | 9 | 49.3% |
| 6 | Archaludon ex | 6,104 | 5.9% | 172 | 1111 | 3 | 65 | 45.6% |
| 7 | Mega Starmie ex | 6,033 | 5.9% | 22 | 1179 | 2 | 22 | 52.9% |
| 8 | Cynthia's Garchomp ex | 5,336 | 5.2% | 25 | 1092 | 2 | 14 | 53.9% |
| 9 | Mega Lucario ex | 3,771 | 3.7% | 42 | 993 | 0 | 23 | 47.8% |
| 10 | Chandelure | 2,265 | 2.2% | 6 | 953 | 0 | 3 | 47.9% |
| 11 | Dragapult ex | 2,029 | 2.0% | 28 | 1177 | 2 | 20 | 50.9% |
| 12 | Togekiss | 1,768 | 1.7% | 7 | 1027 | 0 | 17 | 42.2% |
| 13 | Team Rocket's Mewtwo ex | 1,274 | 1.2% | 3 | 1039 | 0 | 9 | 55.7% |
| 14 | Crustle | 1,143 | 1.1% | 22 | 971 | 0 | 3 | 39.8% |
| 15 | Yveltal | 988 | 1.0% | 2 | 1084 | 1 | 2 | 46.6% |
| 16 | Genesect | 875 | 0.9% | 7 | 1111 | 1 | 5 | 41.3% |
| 17 | Fan Rotom | 837 | 0.8% | 6 | 902 | 0 | 5 | 44.3% |
| 18 | Hop’s Snorlax | 760 | 0.7% | 7 | 1179 | 1 | 5 | 50.4% |
| 19 | Teal Mask Ogerpon ex | 660 | 0.6% | 4 | 1038 | 0 | 1 | 50.3% |
| 20 | Mega Lopunny ex | 503 | 0.5% | 3 | 959 | 0 | 3 | 48.1% |

## What the scans changed in the project

- **Our deck was the most-played deck on the ladder.** Marnie's Grimmsnarl ex was the #1 archetype in both
  windows, so the mirror matters as much as any other matchup: self-play and a Grimmsnarl copy-bot always sat in
  the training pool.
- **An archetype name hides several decks.** Clustering exact lists by card overlap showed, for example, that
  "Mega Kangaskhan ex" is three different decks (a Crustle wall, a toolbox list and a third build, 43+ cards
  apart), while the Grimmsnarl variants are mostly 1-3 card swaps. Copy-bots were therefore trained per
  **cluster** (lists within 3 swaps of each other): 70 clusters in v75, 88 in v88.
- **A higher rating floor made copy-bots worse**, not better: Grimmsnarl v3 trained on pilots rated ≥1050 / ≥1100 /
  ≥1150 reached 77.4% / 76.3% / 75.3% imitation accuracy, because the stricter floors keep 5x less data from a
  handful of pilots. The fleet uses ≥1100 only where a cluster has enough games.
- **The decks we lost to are small but sharp.** Teal Mask Ogerpon ex is only 0.7% of games (Jul 11 - Aug 1) but wins 59.1% of them;
  our v88 league bot beat one Ogerpon list 88% of the time and only 18% against another (1,000 games each). That's why the lookahead
  (`docs/semantics-and-lookahead.md`) was built around reading energy-scaling attacks.
