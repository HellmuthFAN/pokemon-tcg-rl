# -*- coding: utf-8 -*-
"""STRUCTURAL LAYER -- rules that must never be tuned away.

THIS FILE MUST NOT IMPORT params.py. That is acceptance criterion 1 and the whole
point of the structural/tunable split: a tuner can move any weight it likes and can
never make the bot violate a stated rule.

Two kinds of thing live here:

  PRUNES      remove an option from consideration entirely (strategy doc sec 18.3:
              "a bot should treat an action whose precondition fails as PRUNED, not
              as low-scoring -- a high-value action with a failed precondition will
              otherwise outscore a legal one").
  BANDS       turn-phase ordering. Tunable scores move options within a band and can
              never cross one.

Rules S1-S3   hard rules, sec 21.1, all [S]
Rules S4-S10  structural exclusions, sec 21.2, [G] derived from [S]
Rules S11-S13 hard overrides, sec 14.3 / 18.3
Rule  S14     Sinister Surge target guard, scoped per the player 2026-08-13

SAFETY INVARIANT: pruning must never make a select unsatisfiable. score.py restores
the least-bad pruned option if every option was pruned, and records that it did.
"""
from cg.api import AreaType, CardType, OptionType, SelectContext

from . import cards as C
from .constants import (BAND_ABILITY, BAND_ATTACH, BAND_ATTACK, BAND_END,
                        BAND_EVOLVE, BAND_PLAY, BAND_REPOSITION, PRUNED)
from .predicates import counters_on, get_card


# --------------------------------------------------------------------- bands
def band_of(option):
    """Turn-phase band. Order is the measured hi1050 ordering (Phase 3 sec 2.4)."""
    t = option.type
    if t == OptionType.EVOLVE:
        return BAND_EVOLVE
    if t == OptionType.ABILITY:
        return BAND_ABILITY
    if t == OptionType.ATTACH:
        return BAND_ATTACH
    if t == OptionType.PLAY:
        return BAND_PLAY
    if t in (OptionType.RETREAT, OptionType.DISCARD):
        return BAND_REPOSITION
    if t == OptionType.ATTACK:
        return BAND_ATTACK
    if t == OptionType.END:
        return BAND_END
    # non-MAIN option types (CARD, NUMBER, YES/NO, ENERGY...) are not banded --
    # those selects contain one kind of thing, so banding would be a no-op.
    return BAND_PLAY


# --------------------------------------------------------- individual rules
def _hand_card(view, option):
    if option.type == OptionType.PLAY:
        return get_card(view.obs, AreaType.HAND, option.index, view.me_idx)
    if option.type in (OptionType.ATTACH, OptionType.EVOLVE):
        return get_card(view.obs, option.area, option.index, view.me_idx)
    return None


def _attach_target(view, option):
    return get_card(view.obs, option.inPlayArea, option.inPlayIndex, view.me_idx)


def _ability_source(view, option):
    return get_card(view.obs, option.area, option.index, view.me_idx)


def s1_dunsparce_energy(view, option):
    """S1 (sec 21.1 rule 1) -- NEVER attach Energy to the Dunsparce line."""
    if option.type != OptionType.ATTACH:
        return None
    card = _hand_card(view, option)
    tgt = _attach_target(view, option)
    if card is None or tgt is None:
        return None
    ct = C.card_type(card.id)
    if ct not in (CardType.BASIC_ENERGY, CardType.SPECIAL_ENERGY):
        return None
    if tgt.id in (C.DUNSPARCE, C.DUDUNSPARCE):
        return 'S1 never attach energy to the Dunsparce line'
    return None


def s3_secret_box_when_developed(view, option):
    """S3 (sec 21.1 rule 3 / 17.4) -- do not play Secret Box once developed.

    The stated exception (a specific Boss's Orders needed to finish and win) is
    handled by S11: if the turn is lethal, the lethal override fires before any of
    this and the prune never applies."""
    if option.type != OptionType.PLAY:
        return None
    card = _hand_card(view, option)
    if card is not None and card.id == C.SECRET_BOX and view.board_developed:
        return 'S3 Secret Box with a developed board'
    return None


def s4_line_piece_never_attacks(view, option):
    """S4 (sec 8.2 / 21.2) -- LINE_PIECE Pokemon never attack.

    Toxel's Call for Family is exempt: it is a TUTOR attack and sec 6.1 makes it the
    recommended going-second opener, so it is not what the exclusion is about."""
    if option.type != OptionType.ATTACK:
        return None
    if option.attackId in C.LINE_PIECE_ATTACK_EXEMPT:
        return None
    src = view.my_active
    if src is not None and src.id in C.LINE_PIECE:
        return 'S4 LINE_PIECE never attacks'
    return None


def s5_trading_places(view, option):
    """S5 (sec 12.1 / 21.2) -- Trading Places is never used."""
    if option.type == OptionType.ATTACK and option.attackId == C.TRADING_PLACES:
        return 'S5 Trading Places is never used'
    return None


def s6_s7_second_engine(view, option):
    """S6/S7 (sec 5.3, Q19/Q38) -- never put a SECOND accel or chip engine in play.

    NOTE ON THE RATIONALE. sec 5.3 justifies these with "the ability, not the body,
    is the limiting resource". The Phase 3 engine probe showed that is FALSE for both
    cards: Sinister Surge stacked in 184 of 200 turns where two Toxtricity both
    offered it, and Adrena-Brain in 14 of 18. Only Pecharunt's Subjugating Chains
    carries the explicit "no more than 1 each turn" clause.

    The RULES are kept exactly as written because Q19 and Q38 are [S]. What changed
    is why: this is BENCH-SLOT ECONOMY -- five bench slots, five distinct roles
    (sec 5.1) -- not "a second copy adds nothing". sec 25's transfer note exports the
    wrong version and should be corrected before it is ported to another deck."""
    if option.type not in (OptionType.PLAY, OptionType.EVOLVE):
        return None
    card = _hand_card(view, option)
    if card is None:
        return None
    if card.id in C.ACCEL_ENGINE and view.in_play_role(C.ACCEL_ENGINE):
        return 'S6 second ACCEL_ENGINE'
    if card.id in C.CHIP_ENGINE and view.in_play_role(C.CHIP_ENGINE):
        return 'S7 second CHIP_ENGINE'
    return None


def s8_mochi_without_chain(view, option):
    """S8 (sec 13.3, Q29) -- Binding Mochi without a self-poison source is a dead
    card. Pecharunt's Subjugating Chains is the ONLY self-poison source in the deck
    (Q26), so without Pecharunt in play Mochi can never be switched on."""
    if option.type not in (OptionType.PLAY, OptionType.ATTACH):
        return None
    card = _hand_card(view, option)
    if card is not None and card.id == C.BINDING_MOCHI:
        if not view.in_play_role(C.SWITCH_ENABLER):
            return 'S8 Binding Mochi with no Pecharunt in play'
    return None


def s9_sneasel_without_target(view, option, min_counters):
    """S9 (sec 16.3, Q42) -- BENCH_SNIPER is not benched proactively.

    `min_counters` is SNEASEL_DEPLOY_MIN_COUNTERS. It is passed IN rather than
    imported, because this file must not import params.py: the caller supplies it,
    so the threshold stays tunable while the rule stays structural."""
    if option.type != OptionType.PLAY:
        return None
    card = _hand_card(view, option)
    if card is None or card.id not in C.BENCH_SNIPER:
        return None
    _, best = view.best_stored_bench_target()
    if best < min_counters:
        return 'S9 Sneasel benched with no worthwhile target'
    return None


def s10_poffin_when_developed(view, option):
    """S10 (sec 6.6, Q4) -- Poffin has no value once the board is developed."""
    if option.type != OptionType.PLAY:
        return None
    card = _hand_card(view, option)
    if card is not None and card.id == C.POFFIN and view.board_developed:
        return 'S10 Poffin with a developed board'
    return None


def s12_attack_lexicographic(view, option, lethal_attack_ids):
    """S12 (sec 14.1 / 14.3) -- Tainted Horn always, unless Kingly Impact is lethal.

    Implemented as a PRUNE of the non-default attack rather than a scored
    comparison, because sec 14.3 is explicit that "a weighted comparison between 240
    and 100 will pick Kingly Impact constantly and play the deck wrong"."""
    if option.type != OptionType.ATTACK:
        return None
    src = view.my_active
    if src is None or src.id != C.NIDOKING_EX:
        return None
    if option.attackId == C.KINGLY_IMPACT and option.attackId not in lethal_attack_ids:
        return 'S12 Kingly Impact is not lethal -- Tainted Horn is the default'
    return None


def s14_surge_target_guard(view, option, surge_unused):
    """S14 -- Sinister Surge target guard. SCOPED, per the player 2026-08-13.

    sec 18.3 constraint #2: the Sinister Surge target must be BENCHED when the
    ability resolves. An earlier draft protected that by banding ABILITY above
    EVOLVE globally; the player rejected that as too blunt, and checking the
    mechanism showed it was also unnecessary -- evolution happens IN PLACE and every
    line in this deck preserves {D} (Nidoran -> Nidorino -> Nidoking ex, Toxel ->
    Toxtricity), so no EVOLVE can invalidate a target.

    The actions that genuinely can are the SWITCH CLASS: they move a benched Pokemon
    into the Active spot, where Sinister Surge cannot reach it.

    So the guard is narrow: when we are choosing which of OUR benched Pokemon to
    promote, and Surge is still unused this turn, and the candidate is the ONLY
    legal Surge target left, promoting it destroys the ability's whole target set.
    Prune that specific candidate. The sec 10.4 two-switch pattern is exactly this:
    Surge BEFORE the switch, not after.
    """
    if not surge_unused:
        return None
    if view.ctx not in (SelectContext.SWITCH, SelectContext.TO_ACTIVE):
        return None
    if option.type != OptionType.CARD or option.playerIndex != view.me_idx:
        return None
    cand = get_card(view.obs, option.area, option.index, option.playerIndex)
    if cand is None:
        return None
    legal_targets = [p for p in (view.me.bench or [])
                     if p is not None and _is_dark(p.id)]
    if len(legal_targets) == 1 and legal_targets[0].serial == cand.serial:
        return 'S14 promoting the only legal Sinister Surge target'
    return None


def _is_dark(card_id):
    from .constants import E_DARKNESS
    cd = C.CARD.get(card_id)
    return bool(cd is not None and int(cd.energyType) == E_DARKNESS)


# ------------------------------------------------------------------ driver
PRUNE_RULES_SIMPLE = (
    s1_dunsparce_energy,
    s3_secret_box_when_developed,
    s4_line_piece_never_attacks,
    s5_trading_places,
    s6_s7_second_engine,
    s8_mochi_without_chain,
    s10_poffin_when_developed,
)


def structural_pass(view, plan, sneasel_min_counters, surge_unused):
    """Return (bands, prune_reasons) parallel to view.options.

    `sneasel_min_counters` is injected by the caller so S9's threshold stays tunable
    without this module importing params.py.
    """
    bands, reasons = [], []
    for option in view.options:
        bands.append(band_of(option))
        why = None
        for rule in PRUNE_RULES_SIMPLE:
            why = rule(view, option)
            if why:
                break
        if not why:
            why = s9_sneasel_without_target(view, option, sneasel_min_counters)
        if not why:
            why = s12_attack_lexicographic(view, option, plan.lethal_attack_ids)
        if not why:
            why = s14_surge_target_guard(view, option, surge_unused)
        reasons.append(why)

    # S14 is a PREFERENCE about ordering dressed as a precondition: keeping the
    # Surge target benched is only worth anything if some other promotion is
    # actually available. When it would prune the entire option set, the guard has
    # nothing to protect -- the switch is happening either way -- so withdraw it
    # rather than let the global safety fallback undo every prune indiscriminately.
    # Measured before this: the guard emptied the set on 0.30% of decisions, all of
    # them SWITCH/TO_ACTIVE selects with a single legal promotion.
    if reasons and all(reasons):
        survivors = [i for i, r in enumerate(reasons) if r and r.startswith('S14')]
        if len(survivors) == len(reasons):
            for i in survivors:
                reasons[i] = None
    return bands, reasons
