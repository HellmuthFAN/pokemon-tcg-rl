# -*- coding: utf-8 -*-
"""Per-turn plan -- computed once per turn, then biases every downstream decision.

This is the one pattern worth keeping from the sample agent (Phase 0 sec 3.1): decide
the turn's shape once, then let each micro-decision serve it. It is also what sec 10.4
requires -- you must know how many switches the intended plan needs before you can
tell whether the plan is legal at all.

THIS FILE IS FACTUAL ONLY and imports no parameters. Everything here is a computed
fact about the position (is this lethal, how many switches exist, what would Run Away
Draw promote). Preferences live in score.py.

NO SIMULATION (Q7). Every "what happens after" below is computed analytically from the
observation. Where that is impossible -- anything behind a shuffle, a coin flip, or an
unseen card -- the fact is simply not available and the scorer falls back to judging
the action on its own merits. That limit is real and is recorded in the handover note.
"""
from cg.api import AreaType, CardType, OptionType

from . import cards as C
from .constants import (DAMAGE_PER_COUNTER, MOCHI_BONUS, PERILOUS_JUNGLE_EXTRA_COUNTERS,
                        RESISTANCE_REDUCTION, SNEASEL_DAMAGE_PER_COUNTER,
                        TAINTED_HORN_POISON_COUNTERS)
from .predicates import counters_on, get_card


# ------------------------------------------------------------------ damage
def _type_of(card_id):
    cd = C.CARD.get(card_id)
    return None if cd is None else int(cd.energyType)


def damage_against(view, attack_id, attacker, defender, defender_is_bench):
    """Damage `attacker` would deal to `defender` with `attack_id`.

    Exact for the flat and simple-scaling attacks in this deck. Weakness doubles,
    Resistance subtracts, Binding Mochi adds 40 -- but ONLY against the opponent's
    ACTIVE Pokemon (Phase 0 D4: the card says "to your opponent's Active Pokemon",
    so Mochi does nothing for Strike the Sleeper).
    """
    if attacker is None or defender is None:
        return 0

    if attack_id == C.STRIKE_THE_SLEEPER:
        # 20 damage per damage counter already on that benched Pokemon.
        # Weakness/Resistance are explicitly not applied to benched Pokemon.
        return SNEASEL_DAMAGE_PER_COUNTER * counters_on(defender)

    if attack_id == C.IRRITATED_OUTBURST:
        base = C.attack_damage(attack_id) * view.prizes_taken_by_opponent
    else:
        base = C.attack_damage(attack_id)

    if base <= 0:
        return 0

    # Binding Mochi: +40 before Weakness/Resistance, holder must be Poisoned,
    # target must be the opponent's Active.
    if (not defender_is_bench
            and view.self_active_poisoned
            and attacker.serial == (view.my_active.serial if view.my_active else None)
            and any(t.id == C.BINDING_MOCHI for t in (attacker.tools or []))):
        base += MOCHI_BONUS

    if defender_is_bench:
        return base

    dcd = C.CARD.get(defender.id)
    atype = _type_of(attacker.id)
    if dcd is not None and atype is not None:
        if dcd.weakness is not None and int(dcd.weakness) == atype:
            base *= 2
        elif dcd.resistance is not None and int(dcd.resistance) == atype:
            base = max(0, base - RESISTANCE_REDUCTION)
    return base


def poison_damage_next_checkup(view, defender):
    """Damage Tainted Horn's poison will deal at the next Pokemon Checkup.

    8 counters, plus 2 more under Perilous Jungle if the defender is not {D}
    (Phase 0 D3, confirmed 9x in live play). Used for information only -- it lands
    on the OPPONENT'S turn, so it is deliberately NOT counted as lethal-this-turn.
    """
    n = TAINTED_HORN_POISON_COUNTERS
    stadium = (view.st.stadium or [])
    if stadium and stadium[0].id == C.PERILOUS_JUNGLE:
        if _type_of(defender.id) != _type_of(C.NIDOKING_EX):
            n += PERILOUS_JUNGLE_EXTRA_COUNTERS
    return n * DAMAGE_PER_COUNTER


# ------------------------------------------------------------------- plan
class Plan:
    __slots__ = ('turn', 'lethal_attack_ids', 'lethal_note', 'incoming_lethal',
                 'switch_supply', 'gust_in_hand', 'best_target', 'best_target_bench')

    def __init__(self):
        self.turn = None
        self.lethal_attack_ids = frozenset()
        self.lethal_note = ''
        self.incoming_lethal = False
        self.switch_supply = 0
        self.gust_in_hand = False
        self.best_target = None
        self.best_target_bench = False


def _hand_ids(view):
    return [c.id for c in (view.me.hand or [])]


def compute_plan(view):
    """Recomputed per decision; cheap enough not to need caching, and caching it
    across a turn would risk serving stale board facts after our own actions."""
    p = Plan()
    p.turn = view.st.turn

    hand = _hand_ids(view)
    p.gust_in_hand = (C.BOSS_ORDERS in hand) and not view.supporter_used

    # ---- lethal detection (sec 14.3 hard override) -----------------------
    lethal = set()
    need = view.prizes_ours
    attacker = view.my_active
    if attacker is not None:
        for o in view.options:
            if o.type != OptionType.ATTACK or o.attackId is None:
                continue
            aid = o.attackId
            if aid == C.STRIKE_THE_SLEEPER:
                for d in view.opp_bench():
                    if damage_against(view, aid, attacker, d, True) >= (d.hp or 0):
                        if C.prize_value(d.id) >= need:
                            lethal.add(aid)
                            p.lethal_note = f'Strike the Sleeper KOs benched {d.id}'
                continue
            # reachable defenders: their Active always; a benched one too if we
            # still hold Boss's Orders and have not used our Supporter.
            defenders = []
            if view.opp_active is not None:
                defenders.append((view.opp_active, False))
            if p.gust_in_hand:
                defenders.extend((d, False) for d in view.opp_bench())
            for d, is_bench in defenders:
                if damage_against(view, aid, attacker, d, is_bench) >= (d.hp or 0):
                    if C.prize_value(d.id) >= need:
                        lethal.add(aid)
                        p.lethal_note = f'{aid} KOs {d.id} for the last {need} prize(s)'
    p.lethal_attack_ids = frozenset(lethal)

    # ---- incoming threat (sec 20.1) --------------------------------------
    # Threshold test for ONE-SHOT removal, which is exactly how sec 20.1 frames the
    # threat model. APPROXIMATE by construction: we cannot see their hand, the
    # energy they are about to attach, or ability chains. Under-detection is the
    # expected failure mode and is recorded as gap G3.
    p.incoming_lethal = False
    if view.my_active is not None and view.opp_active is not None:
        mine = view.my_active
        cd = C.CARD.get(view.opp_active.id)
        worst = 0
        for aid in ((cd.attacks or []) if cd else []):
            if not C.can_pay(C.energy_units(view.opp_active), C.attack_cost(aid)):
                continue
            dmg = C.attack_damage(aid)
            mycd = C.CARD.get(mine.id)
            otype = _type_of(view.opp_active.id)
            if mycd is not None and otype is not None:
                if mycd.weakness is not None and int(mycd.weakness) == otype:
                    dmg *= 2
                elif mycd.resistance is not None and int(mycd.resistance) == otype:
                    dmg = max(0, dmg - RESISTANCE_REDUCTION)
            worst = max(worst, dmg)
        p.incoming_lethal = worst >= (mine.hp or 0)

    # ---- switch supply (sec 10.4) ----------------------------------------
    supply = 0
    if view.chain_available:
        supply += 1
    if view.my_active is not None and any(t.id == C.AIR_BALLOON
                                          for t in (view.my_active.tools or [])):
        supply += 1
    if view.draw_engine_available:
        supply += 1
    if any(o.type == OptionType.RETREAT for o in view.options):
        supply += 1
    p.switch_supply = supply

    # ---- best opposing target --------------------------------------------
    best, best_v = None, -1.0
    for d in view.opp_board:
        v = float(C.prize_value(d.id)) * DAMAGE_PER_COUNTER + counters_on(d)
        if v > best_v:
            best, best_v = d, v
    p.best_target = best
    p.best_target_bench = bool(best is not None and view.opp_active is not None
                               and best.serial != view.opp_active.serial)
    return p


def runaway_promotion_candidates(view):
    """What Run Away Draw would promote (sec 18.4, the named trap play).

    EXACT -- the promotion set is fully observable, no simulation needed. Returns
    the benched Pokemon that could be promoted after Dudunsparce shuffles itself
    away, so the scorer can check whether they are all unloaded LINE_PIECEs.
    """
    out = []
    for pk in (view.me.bench or []):
        if pk is None or pk.id == C.DUDUNSPARCE:
            continue
        out.append(pk)
    return out


def promotion_is_trap(view):
    """True when every promotable body is an unloaded LINE_PIECE -- exactly the
    sec 18.4 failure: "using Run Away Draw puts the unloaded Pokemon into the Active
    spot, where it is useless and gets Knocked Out next turn"."""
    cands = runaway_promotion_candidates(view)
    if not cands:
        return True          # nothing to promote at all is strictly worse
    for pk in cands:
        if pk.id not in C.LINE_PIECE:
            return False
        if C.energy_units(pk):
            return False
    return True


class TurnState:
    """Per-turn memory of what WE actually did, reset when State.turn changes.

    The sample agent has this idea and gets it wrong: it sets `ability_used` only
    when the ability happened to be the top-scoring option, so the flag desynced
    whenever it wasn't. Here it records what was actually returned.
    """

    __slots__ = ('turn', 'surge_used', 'chains_used', 'chip_used', 'draw_used')

    def __init__(self):
        self.turn = None
        self.reset(None)

    def reset(self, turn):
        self.turn = turn
        self.surge_used = False
        self.chains_used = False
        self.chip_used = False
        self.draw_used = False

    def observe(self, view):
        if view.st.turn != self.turn:
            self.reset(view.st.turn)

    def record(self, view, chosen_indices):
        for i in chosen_indices:
            if i < 0 or i >= len(view.options):
                continue
            o = view.options[i]
            if o.type != OptionType.ABILITY:
                continue
            src = get_card(view.obs, o.area, o.index, view.me_idx)
            if src is None:
                continue
            if src.id == C.TOXTRICITY:
                self.surge_used = True
            elif src.id == C.PECHARUNT_EX:
                self.chains_used = True
            elif src.id == C.MUNKIDORI:
                self.chip_used = True
            elif src.id == C.DUDUNSPARCE:
                self.draw_used = True
