# -*- coding: utf-8 -*-
"""Team Rocket's Nidoking ex -- rule-based teacher agent.

Built to NIDOKING_PHASE4_SPEC.md. Two things to know before using it:

  * It is a TEACHER for behavioural cloning, not a Kaggle submission (Q6). Its
    product is `score_options(obs) -> list[float]`, a ranking over every legal
    option. `agent()` is a thin argmax wrapper over that.
  * Every weight in params.py is a HAND-SET GUESS awaiting tuning. The Nidoking deck
    appears in zero of the 195,409 Kaggle games analysed, so none of them could have
    been fitted to data even in principle.

Layer separation is load-bearing: structure.py holds rules that must never be tuned
away and does not import params.py. See NIDOKING_PHASE5_HANDOVER.md.
"""
from .params import DEFAULT, Params, REGISTRY, summary          # noqa: F401
from .score import choose, score_options                         # noqa: F401
from .plan import TurnState                                      # noqa: F401
from .predicates import View                                     # noqa: F401

__all__ = ['DEFAULT', 'Params', 'REGISTRY', 'summary',
           'choose', 'score_options', 'TurnState', 'View']
