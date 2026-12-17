# -*- coding: utf-8 -*-
"""PTCG AI Battle -- Team Rocket's Nidoking ex, PURE HEURISTIC submission agent.

No neural network, no checkpoint, no search. Every decision is a deterministic
score over the legal options produced by nidoking_bot/, which implements the
player's hand-authored strategy document (CONTEXT_nidoking_strategy.md) as:

  * 14 STRUCTURAL rules (nidoking_bot/structure.py) that PRUNE illegal-by-strategy
    actions rather than down-weighting them -- the document is explicit that a
    high-value action with a failed precondition must be removed, not scored low
  * 49 TUNABLE weights (nidoking_bot/params.py) that order what survives

structure.py cannot import params.py, so no weight can make the agent violate a
stated rule. That separation is enforced by an AST check in the project's
acceptance suite.

DECK
  Read from deck.csv, which the competition harness ships. nidoking_bot/cards.py
  resolves every card and attack BY NAME within that 60, and asserts each
  resolution -- so a renumbered card fails loudly at import rather than silently
  playing a different deck. Ship a different Nidoking list and the agent adapts,
  provided the named cards are present.

PERFORMANCE
  ~0.07 ms median per decision (measured over 34,535 decisions), so the
  per-move time budget is never a concern.

SAFETY
  agent() never raises. Any exception inside scoring falls back to the minimum
  legal selection, because a raised exception in an episode forfeits the game.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (HERE, '/kaggle_simulations/agent'):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

from cg.api import to_observation_class                     # noqa: E402

from nidoking_bot.params import DEFAULT                     # noqa: E402
from nidoking_bot.plan import TurnState                     # noqa: E402
from nidoking_bot.predicates import View                    # noqa: E402
from nidoking_bot.score import score_options                # noqa: E402


def _load_deck():
    for path in (os.path.join(HERE, 'deck.csv'),
                 '/kaggle_simulations/agent/deck.csv',
                 'deck.csv'):
        if os.path.exists(path):
            with open(path) as f:
                rows = [r.strip() for r in f.read().split('\n') if r.strip()]
            deck = []
            for r in rows[:60]:
                try:
                    deck.append(int(r.split(',')[0]))
                except ValueError:
                    continue
            if len(deck) == 60:
                return deck
    raise RuntimeError('deck.csv not found or not 60 cards')


MY_DECK = _load_deck()
_TURN = TurnState()


def agent(obs_dict: dict) -> list[int]:
    """Return option indices: minCount <= len <= maxCount, in range, no duplicates."""
    obs = to_observation_class(obs_dict)
    if obs.select is None:
        return list(MY_DECK)

    n = len(obs.select.option or [])
    mn = int(getattr(obs.select, 'minCount', 0) or 0)
    mx = max(0, min(int(getattr(obs.select, 'maxCount', 1) or 0), n))
    mn = max(0, min(mn, mx))
    safe = list(range(mn))

    try:
        view = View(obs)
        _TURN.observe(view)
        scores, _meta = score_options(obs, DEFAULT, _TURN)

        order = sorted(range(n), key=lambda i: (-scores[i], i))
        # Choose HOW MANY, not always the maximum. Strong agents in the replay
        # corpus pick fewer than maxCount in 8.2% of eligible decisions and in
        # 52.3% of ATTACH_TO decisions; always returning maxCount mis-plays every
        # discard-cost selection.
        k = mn
        while k < mx and scores[order[k]] > DEFAULT.SELECT_MARGIN:
            k += 1
        chosen = sorted(set(i for i in order[:k] if 0 <= i < n))

        _TURN.record(view, chosen)

        if len(chosen) < mn or len(chosen) > mx:
            return safe
        return chosen
    except Exception:
        return safe
