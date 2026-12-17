#### [← Back to README](../README.md) &nbsp;·&nbsp; [Glossary →](glossary.md)

<br>

# Engineering

## The engine

The competition ships the game as a C library (`cg.dll` / `libcg.so`) with a thin Python wrapper (`cg/`).
It isn't redistributed here. Get it from the competition's starter kit and put the `cg/` folder on
`PYTHONPATH`. Besides `battle_start` / `battle_select`, it exposes a **search API** (`search_begin`,
`search_step`, `search_end`) that runs a move on a private copy of the game. Every lookahead feature and the
lethal-search rule are built on it. Hidden information stays hidden inside a search: the opponent's hand is
filled with placeholders the encoder can't see.

## GPU-served game collection

A league round is ~2,250 full games, each ~200 decisions, each needing a forward pass, all bottlenecked on
the CPU-side engine. The batched collector (`ajspidy` in the trainer) runs games in worker processes and
serves every worker's network calls from one GPU thread in batches:

- 2,000 games: **240 s → 108 s** (2.2×), with memory down from 9.9 GB to 7.8 GB, same win rate and samples per game.
- BF16 for the PPO update: update step 16 s → 10 s.
- CUDA graph replay was 4.6× faster on batch-8 forwards but produced NaN logits after weights were rewritten
  in place, so it ships disabled (`GPU_INFER_GRAPHS=0`).

## Keeping a 5-hour run alive on Windows

The most common way a run died was **commit exhaustion** (`WinError 1450`), not a Python error. Fixes that
mattered: a startup `[budget]` line projecting commit use, capping the opponent replay buffer, fewer
workers, and a supervisor that resumes from the newest numbered checkpoint. Two checkpoint traps cost hours:
`shxp_ckpt1.pth` is rewritten at startup (newest timestamp, oldest weights), and `shxp_final.pth` is only
written on a clean exit.

## Parity checks (the bugs that never raise)

Every serious failure in this project was a silent train/play mismatch:

| Bug | Symptom | Guard now |
|---|---|---|
| v79 extractor recorded the label before the history features | 85.8% accuracy, 1.3% win rate | extraction order asserted; replay-vs-live feature density probe |
| v86x collector didn't pass the deck to the decoder builder | lookahead dead for 49 rounds | tripwire: "lookahead block is DEAD this round" |
| v85 checkpoints loaded into the v86 layout without remapping | opponents played blind; league numbers fake | `_migrate_v85_encoder` on every load path, 16-check test, refuses to load unmapped |
| BC trained at logit scale 1.0, league run at 2.5 | flat league, KL 3-5× too small | scale recorded in the checkpoint sidecar and asserted |

[`tools/parity_check.py`](../src/ptcg_rl/tools/parity_check.py) runs this repository's `src/` and the
shipped Kaggle bundle side by side in live games. Last run: **183/183 decisions** with identical encoder
input, identical decoder input, identical logits (max |diff| = 0) and identical moves.

## Kaggle submission gotchas

- `kaggle_environments` runs `main.py` through `exec` with **no `__file__`**: a bare `__file__` reference
  made both agents error with zero steps. The bundle finds its own folder by marker files instead.
- The agent must accept `agent(observation, configuration)`: a one-argument agent passes the deck-selection
  call and then crashes on the first real move.
- Time bank: 600 s per game. The search-based submission enforces a per-move budget plus a reserve.
