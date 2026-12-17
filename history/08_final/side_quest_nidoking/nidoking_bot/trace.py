# -*- coding: utf-8 -*-
"""Decision tracing and the behavioural-cloning dump.

Per Q6 the bot is a TEACHER: its product is a per-decision ranking over legal
options, and that ranking is what gets distilled. This module turns a scoring call
into a `(state, legal_options, ranked_scores)` record a BC trainer can consume, and
into a human-readable trace for answering "why did it do that".

ENCODING CONVENTION -- matches this project's existing BC pipeline:
  pruned option  -> MASK_FILL = -1e9   (same sentinel bc_common_* uses for illegal
                    actions; a masked-softmax trainer will ignore these columns)
  lethal override-> LETHAL_FILL = +1e9 (finite so it survives JSON and arithmetic)

Both are finite on purpose: +/-inf does not round-trip through JSON and poisons any
mean/normalisation a downstream trainer might apply.

KNOWN TRAP, carried over from this project's history: if you feed these scores to
torch cross-entropy with label_smoothing, the smoothing epsilon leaks onto the
MASK_FILL columns and produces a nonsense loss while accuracy still looks fine. Use a
masked CE that drops the masked columns before the softmax.
"""
import json
import math

from cg.api import OptionType

from .constants import LETHAL_SCORE, PRUNED
from .predicates import get_card

MASK_FILL = -1e9
LETHAL_FILL = 1e9


def _finite(x):
    if x == PRUNED or (isinstance(x, float) and math.isinf(x) and x < 0):
        return MASK_FILL
    if x == LETHAL_SCORE or (isinstance(x, float) and math.isinf(x) and x > 0):
        return LETHAL_FILL
    return float(x)


def _option_repr(view, o):
    """Small, stable, JSON-safe description of one option."""
    d = {'type': int(o.type), 'type_name': OptionType(o.type).name}
    for attr in ('number', 'index', 'playerIndex', 'inPlayIndex', 'attackId',
                 'cardId', 'serial', 'toolIndex', 'energyIndex', 'count'):
        v = getattr(o, attr, None)
        if v is not None:
            d[attr] = int(v)
    for attr in ('area', 'inPlayArea'):
        v = getattr(o, attr, None)
        if v is not None:
            d[attr] = int(v)
    # resolve the card behind the option where one exists -- this is what makes the
    # dump readable without re-deriving it downstream
    card = None
    if o.type == OptionType.PLAY:
        from cg.api import AreaType
        card = get_card(view.obs, AreaType.HAND, o.index, view.me_idx)
    elif o.type in (OptionType.ATTACH, OptionType.EVOLVE, OptionType.ABILITY,
                    OptionType.CARD, OptionType.DISCARD):
        pi = getattr(o, 'playerIndex', None)
        card = get_card(view.obs, o.area, o.index,
                        view.me_idx if pi is None else pi)
    if card is not None:
        d['card_id'] = int(card.id)
    return d


def record(view, scores, meta, chosen):
    """One BC training record for one decision point."""
    st = view.st
    return {
        'turn': int(st.turn or 0),
        'your_index': int(view.me_idx),
        'context': int(view.ctx) if view.ctx is not None else None,
        'select_type': int(getattr(view.sel, 'type', 0) or 0),
        'min_count': int(getattr(view.sel, 'minCount', 0) or 0),
        'max_count': int(getattr(view.sel, 'maxCount', 0) or 0),
        'prizes_ours': view.prizes_ours,
        'prizes_theirs': view.prizes_theirs,
        'options': [_option_repr(view, o) for o in view.options],
        'scores': [_finite(s) for s in scores],
        'pruned': [bool(r) for r in meta.get('prunes', [])],
        'prune_reasons': list(meta.get('prunes', [])),
        'chosen': list(chosen),
        'all_pruned_fallback': bool(meta.get('all_pruned_fallback', False)),
    }


def explain(view, scores, meta, chosen, top=8):
    """Human-readable trace -- for when the bot does something surprising."""
    lines = []
    ctx = view.ctx
    lines.append(f'turn={view.st.turn} ctx={ctx} '
                 f'min={getattr(view.sel, "minCount", None)} '
                 f'max={getattr(view.sel, "maxCount", None)} '
                 f'options={len(view.options)}')
    plan = meta.get('plan')
    if plan is not None:
        lines.append(f'  plan: lethal={sorted(plan.lethal_attack_ids)} '
                     f'incoming_lethal={plan.incoming_lethal} '
                     f'switch_supply={plan.switch_supply}'
                     + (f'  [{plan.lethal_note}]' if plan.lethal_note else ''))
    if meta.get('all_pruned_fallback'):
        lines.append('  !! ALL OPTIONS PRUNED -- safety fallback fired')
    order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
    for rank, i in enumerate(order[:top]):
        o = view.options[i]
        mark = '*' if i in chosen else ' '
        why = meta.get('prunes', [None] * len(scores))[i]
        s = 'PRUNED' if why else f'{scores[i]:.1f}'
        name = OptionType(o.type).name
        extra = f'  <- {why}' if why else ''
        lines.append(f'  {mark}[{rank}] opt{i:<3} {name:<10} {s:>12}{extra}')
    return '\n'.join(lines)


class DumpWriter:
    """Streams BC records to JSON Lines. One file per run, one record per decision."""

    def __init__(self, path):
        self.path = path
        self._fh = open(path, 'w', encoding='utf-8')
        self.n = 0

    def write(self, rec):
        self._fh.write(json.dumps(rec, separators=(',', ':')) + '\n')
        self.n += 1

    def close(self):
        try:
            self._fh.close()
        except Exception:
            pass

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()
