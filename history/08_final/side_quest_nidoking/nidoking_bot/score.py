# -*- coding: utf-8 -*-
"""TUNABLE LAYER -- scores legal options. Every magnitude comes from params.py.

ACCEPTANCE CRITERION 4: no numeric literal appears in this file except 0 and 1.
Anything else is either a registered tunable (params.py) or a structural constant
(constants.py). If you find yourself typing a number here, it belongs in one of those.

THE PRODUCT IS THE RANKING. Per Q6 this bot is a teacher for behavioural cloning, so
`score_options` returns a score for EVERY legal option and choosing one is a thin
wrapper. The ordering is what gets distilled into the network, which is why a weight
that produces a defensible ranking matters more than one that wins more games.

DETERMINISTIC: no RNG, no clock, no iteration over unordered containers.
"""
from cg.api import AreaType, CardType, OptionType, SelectContext

from . import cards as C
from . import structure as S
from .constants import (BAND_DEVELOP, BAND_END, BAND_WIDTH, ENERGY_FLOOR_ACTIVE,
                        KINGLY_IMPACT_COST, LETHAL_SCORE, PRUNED, STARTING_PRIZES)
from .params import DEFAULT
from .plan import compute_plan, damage_against, promotion_is_trap
from .predicates import View, counters_on, get_card


# --------------------------------------------------------------- small helpers
def _hand_card(view, o):
    if o.type == OptionType.PLAY:
        return get_card(view.obs, AreaType.HAND, o.index, view.me_idx)
    if o.type in (OptionType.ATTACH, OptionType.EVOLVE):
        return get_card(view.obs, o.area, o.index, view.me_idx)
    return None


def _is_energy(card_id):
    return C.card_type(card_id) in (CardType.BASIC_ENERGY, CardType.SPECIAL_ENERGY)


def _needs_energy(view, pk):
    """Units short of the floor for its intended attack."""
    if pk is None:
        return 0
    aid = view.intended_attack(pk)
    if aid is None:
        return 0
    need = len(C.attack_cost(aid))
    return max(0, need - len(C.energy_units(pk)))


def _target_value(view, P, defender, is_bench, damage):
    """How much we want to hit this opposing Pokemon. Threat and killability are
    kept as SEPARATE terms -- the sample agent conflates them by adding raw HP to a
    damage-ratio score, which is incoherent (Phase 0 sec 3.2)."""
    v = float(C.prize_value(defender.id)) * P.W_PRIZE_PER_CARD
    v += len(C.energy_units(defender)) * P.W_TARGET_ENERGY_INVESTED
    cd = C.CARD.get(defender.id)
    if cd is not None:
        if cd.stage2:
            v += P.W_TARGET_STAGE2
        elif cd.stage1:
            v += P.W_TARGET_STAGE1
    hp = defender.hp or 0
    if hp > 0 and damage >= hp:
        v += P.W_TARGET_KO_REACHABLE
    elif hp > 0:
        v += P.W_TARGET_DAMAGE_FRACTION * (float(damage) / float(hp))
    if is_bench:
        v += counters_on(defender) * P.W_STORED_BENCH_DAMAGE_PER_COUNTER
    return v


# --------------------------------------------------------------- MAIN scorers
def _score_ability(view, P, plan, o):
    src = get_card(view.obs, o.area, o.index, view.me_idx)
    if src is None:
        return 0.0
    cid = src.id

    if cid == C.TOXTRICITY:
        # Sinister Surge: Bench-only acceleration. Worth most when a benched body
        # is short of its floor -- sec 9.4 makes Bench->Active the deck's natural
        # energy flow precisely because this ability cannot touch the Active spot.
        short = max((_needs_energy(view, p) for p in (view.me.bench or []) if p),
                    default=0)
        if short <= 0:
            return 0.0
        base = P.W_ENERGY_TO_BACKUP
        if view.in_play_role(C.CHIP_ENGINE):
            base += P.ROUTE_BACKUP_VS_CHIP_BIAS
        return base

    if cid == C.PECHARUNT_EX:
        # Subjugating Chains: the deck's only free switch AND its only self-poison.
        # sec 1.3 calls this the tightest structural bottleneck -- one ability, two
        # jobs, one use per turn.
        #
        # sec 10.2 is explicit that it is "strategic rather than automatic". Scoring
        # it unconditionally made it fire every single turn, which repeatedly swapped
        # a fully loaded Nidoking OFF the Active spot and was a large part of why the
        # bot attacked once in four games.
        v = 0.0
        promotable = [p for p in (view.me.bench or [])
                      if p is not None and p.id != C.PECHARUNT_EX]
        if not promotable:
            return 0.0
        if plan.incoming_lethal and view.backup_online:
            v += P.W_INCOMING_LETHAL_EVADE + P.W_CHAINS_REPOSITION
        elif not view.attacker_online:
            # Only reposition when the Active is NOT already a working attacker and
            # the Bench holds something strictly better to bring up.
            best = max((len(C.energy_units(p)) for p in promotable
                        if p.id in C.ATTACKER_LINE), default=-1)
            cur = len(C.energy_units(view.my_active)) if view.my_active else -1
            if best > cur or (view.my_active is not None
                              and view.my_active.id not in C.ATTACKER_LINE
                              and best >= 0):
                v += P.W_CHAINS_REPOSITION
        if any(t.id == C.BINDING_MOCHI for p in promotable for t in (p.tools or [])):
            v += P.W_CHAINS_ENABLE_MOCHI
        return v

    if cid == C.MUNKIDORI:
        # sec 15.1: use Adrena-Brain every turn it is possible.
        # Every use BOTH drains one of ours and loads one of theirs -- there are no
        # two competing modes (player re-derivation, 2026-08-13). The source and
        # destination are separate follow-up selects; this only decides whether to
        # use it at all.
        v = P.W_ADRENA_DEST_PER_COUNTER
        if plan.incoming_lethal:
            v += P.W_ADRENA_SOURCE_RELIEVES_LETHAL
        return v

    if cid == C.DUDUNSPARCE:
        # Run Away Draw. sec 18.4: its cost is not "lose Dudunsparce", it is
        # "promote whatever is on the Bench". Exactly computable, no simulation.
        v = P.W_TUTOR_ROLE_GAP
        if promotion_is_trap(view):
            v += P.W_RUNAWAY_BAD_PROMOTE
        return v

    # Not one of our four engine abilities. In practice a Stadium ability from the
    # opponent's deck that both players may use. Unknown value, real tempo cost, and
    # the one actually observed (Spikemuth Gym, "search for a Marnie's Pokemon") does
    # literally nothing for a deck running zero Marnie's Pokemon.
    return P.W_UNKNOWN_ABILITY


def _score_attach(view, P, plan, o):
    card = _hand_card(view, o)
    tgt = get_card(view.obs, o.inPlayArea, o.inPlayIndex, view.me_idx)
    if card is None or tgt is None:
        return 0.0

    if card.id == C.AIR_BALLOON:
        v = P.W_AIR_BALLOON_ATTACH
        if not view.in_play_role(C.SWITCH_ENABLER):
            v += P.W_AIR_BALLOON_ATTACH     # sec 10.1: doubly wanted with no Pecharunt
        return v
    if card.id == C.BINDING_MOCHI:
        return P.W_CHAINS_ENABLE_MOCHI

    if not _is_energy(card.id):
        return 0.0

    # ---- the sec 9.3 routing ladder ------------------------------------
    #   1. Active attacker to the 3-energy floor
    #   2. the 4th energy if it makes this turn lethal
    #   3. CHIP_ENGINE      <- player decision 2026-08-13 (was 4)
    #   4. BACKUP_ATTACKER  <- was 3
    is_active = (o.inPlayArea == AreaType.ACTIVE)
    units = len(C.energy_units(tgt))

    # The target is judged against the ATTACKER LINE, not against Nidoking ex alone.
    # Energy survives evolution, so energy on Nidoran / Nidorino is energy on the
    # future attacker -- sec 6.5 and sec 7.1 both describe exactly that as the
    # turn-1/turn-2 target board. Scoring only the evolved card meant the bot never
    # powered up before evolving and never reached the floor on schedule.
    # Energy cards are NOT interchangeable. Team Rocket's Energy provides 2 units,
    # everything else 1, so it closes twice as much of the 3-unit floor per
    # attachment -- and the manual attachment is once per turn, which makes this
    # worth a whole turn of development. Scoring flat left the choice to list order.
    provided = C.energy_units_provided(card.id)

    if is_active and tgt.id in C.ATTACKER_LINE:
        if units < ENERGY_FLOOR_ACTIVE:
            deficit = ENERGY_FLOOR_ACTIVE - units
            return P.W_ENERGY_TO_ACTIVE_BELOW_FLOOR * min(provided, deficit)
        if tgt.id not in C.PRIMARY_ATTACKER:
            return 0.0
        if units < KINGLY_IMPACT_COST:
            # sec 14.4: the 4th energy exists solely to unlock Kingly Impact, and
            # only matters when it converts this turn into a lethal one.
            for d in view.opp_board:
                if damage_against(view, C.KINGLY_IMPACT, tgt, d, False) >= (d.hp or 0):
                    if C.prize_value(d.id) >= view.prizes_ours:
                        return P.W_ENERGY_4TH_ENABLES_LETHAL
        return 0.0

    if tgt.id in C.CHIP_ENGINE:
        # Adrena-Brain needs a {D} energy attached and Sinister Surge cannot supply
        # it (Munkidori is a {P}-type Pokemon, so it is not a legal Surge target).
        # A manual attachment is the only route -- sec 9.2 / 15.5.
        #
        # But sec 15.5 is explicit about WHEN: "usually mid-game, once the board is
        # developed enough to afford spending the attachment on it", and sec 9.3's
        # ladder puts the attacker's floor at step 1. Scoring this unconditionally
        # let Munkidori soak 24% of manual attaches BEFORE any attacker was powered
        # (measured, 30 games vs native Cornerstone), which is a large part of why
        # the active's energy curve stalled at ~1 unit. The chip claim only earns
        # its weight once some attacker-line body has reached the floor.
        attacker_fed = view.attacker_online or any(
            len(C.energy_units(p)) >= ENERGY_FLOOR_ACTIVE
            for p in view.my_board if p.id in C.ATTACKER_LINE)
        if not attacker_fed:
            return 0.0
        return P.W_ENERGY_TO_CHIP + P.ROUTE_BACKUP_VS_CHIP_BIAS

    if tgt.id in C.ATTACKER_LINE:
        # Bench-build (sec 9.4): the ACCEL_ENGINE cannot touch the Active spot, so
        # the deck's natural energy flow is Bench -> Active. A benched Nidoran being
        # loaded now is the backup attacker being built ahead of the threat.
        # Same unit-count scaling as the Active line -- 2 units beats 1.
        deficit = max(1, ENERGY_FLOOR_ACTIVE - units)
        v = P.W_ENERGY_TO_BACKUP * min(provided, deficit)
        if plan.incoming_lethal:
            v += P.W_BACKUP_PREBUILD    # sec 10.5: investment must LEAD the threat
        return v

    return 0.0


def _score_play(view, P, plan, o, index_in_options):
    card = _hand_card(view, o)
    if card is None:
        return 0.0
    cid = card.id

    if C.is_pokemon(cid):
        # Score a body by the role it fills OR is the pre-evolution of. Matching only
        # the evolved form gave every Basic a raw 0, so bench plays lost to every Tool
        # attach and the board never developed.
        v = 0.0
        for role in view.unfilled_roles():
            if C.fills_or_leads_to(cid, role):
                v += P.W_BENCH_ROLE_GAP
                # PLAYER TECH: the accel engine and the switch enabler are the two
                # roles the deck cannot function without and cannot cheaply tutor
                # for -- 10 energy cards total means Sinister Surge IS the energy
                # supply, and Pecharunt is the only free switch.
                if role is C.ACCEL_ENGINE or role is C.SWITCH_ENABLER:
                    v += P.W_ENGINE_ROLE_BONUS
        return v

    if cid == C.RARE_CANDY:
        # sec 8.1: spend it on the line that is ON THE CLOCK, withhold it from the
        # line that is not.
        #
        # Reading the rule properly matters here. sec 8.1's second branch is gated on
        # "ELSE IF there is SPARE TIME -- evolve the benched second Nidoran manually,
        # going slow on that line". Spare time presumes an attacker already exists;
        # the slow path is for the INSURANCE copy. When there is no Nidoking in play
        # at all, whichever Nidoran we can convert IS the line on the clock, and the
        # rule's own stated rationale -- "puts an attacker on the board" -- applies.
        #
        # Scoring the bench line negative unconditionally made Rare Candy, the deck's
        # main speed card at 3 copies, DEAD in every game that did not happen to open
        # with Nidoran Active. Measured before this fix: 58% of games never put a
        # Nidoking into play at all.
        if view.my_active is not None and view.my_active.id == C.NIDORAN:
            return P.W_RARE_CANDY_ACTIVE_LINE
        if not view.in_play_role(C.PRIMARY_ATTACKER):
            return P.W_RARE_CANDY_ACTIVE_LINE
        return P.W_RARE_CANDY_BENCH_LINE

    if cid == C.POFFIN:
        return P.W_POFFIN_PER_UNFILLED_ROLE * len(view.unfilled_roles())

    if cid == C.ULTRA_BALL:
        # sec 17.1: route each search through the CHEAPEST tutor that can legally
        # reach the target. Ultra Ball's discard is only worth paying for the two
        # cards Poke Pad cannot reach -- Nidoking ex and Pecharunt ex.
        return P.W_TUTOR_ROLE_GAP * len(view.unfilled_roles()) + P.W_ULTRA_BALL_DISCARD_COST

    if cid == C.POKE_PAD:
        return P.W_TUTOR_ROLE_GAP * len(view.unfilled_roles())

    if cid == C.DAWN:
        # Phase 0 D2: Nidoking ex is the ONLY Stage 2 in the 60, so Dawn's Stage-2
        # slot has exactly one legal choice every time. It is a hard Nidoking tutor,
        # not the flexible card sec 17.1 describes.
        #
        # It is also the only card that assembles the WHOLE attacker line in one
        # play -- Basic + Stage 1 + Stage 2 = Nidoran + Nidorino + Nidoking ex --
        # and it needs no discard, unlike Ultra Ball. Scoring it flat left it below
        # Poke Pad (which scales with role gaps) exactly when the board was emptiest
        # and Dawn was most valuable. Measured bottleneck: the attacker reaches its
        # energy floor in only ~55% of games.
        return P.W_DAWN_BASE + P.W_TUTOR_ROLE_GAP * len(view.unfilled_roles())

    if cid == C.POKEGEAR:
        return P.W_TUTOR_ROLE_GAP

    if cid == C.NIGHT_STRETCHER:
        return P.W_TUTOR_ROLE_GAP

    if cid == C.SECRET_BOX:
        # sec 17.4: state-based -- "take the best set of cards to boost
        # development". Flat scoring ignored how much development it would
        # actually buy AND ignored the 3-card discard, so it fired on turn 1 with
        # a full hand and sat dead later. S3 still prunes it outright once the
        # board is developed; this prices the rest.
        gaps = len(view.unfilled_roles())
        if gaps == 0:
            return 0.0
        return (P.W_SECRET_BOX_DEVELOPMENT + P.W_TUTOR_ROLE_GAP * gaps
                + P.W_SECRET_BOX_DISCARD_COST)

    if cid == C.LILLIE:
        # THE CORRECTED sec 17.2 RULE (player restatement, 2026-08-13).
        # Not "every card must be unplayable" -- "do not cycle while real board
        # DEVELOPMENT is still available". Dead and situational cards left in hand
        # are fine; skipping an evolution or an attachment to cycle is not.
        dev = view.development_options_available(exclude_index=index_in_options)
        return P.W_RESET_SUPPORTER_BASE + P.W_RESET_PER_DEV_REMAINING * dev

    if cid == C.BOSS_ORDERS:
        # sec 17.2 / 18.2: primarily prize sniping. The null action is real -- if no
        # target is worth it, holding must be able to outscore playing it.
        best, best_v = None, 0.0
        for d in view.opp_bench():
            dmg = 0
            if view.my_active is not None:
                aid = view.intended_attack(view.my_active)
                if aid is not None:
                    dmg = damage_against(view, aid, view.my_active, d, False)
            v = _target_value(view, P, d, False, dmg)
            if v > best_v:
                best, best_v = d, v
        if best is None:
            return -P.W_HOLD_GUST
        return best_v - P.W_HOLD_GUST

    if cid == C.XEROSIC:
        # sec 17.2, two conjuncts: the game is NEUTRAL and their hand is oversized.
        if abs(view.prize_diff) > P.W_XEROSIC_NEUTRAL_BAND:
            return 0.0
        excess = view.opp_hand_count - STARTING_PRIZES + STARTING_PRIZES
        return P.W_XEROSIC_PER_OPP_HAND_CARD * max(0, view.opp_hand_count)

    if cid == C.PERILOUS_JUNGLE:
        # sec 17.3 dual mode: damage modifier if the poison plan is online, else
        # Stadium removal, else hold. The third branch is what a naive "play your
        # Stadium" heuristic gets wrong.
        if view.attacker_online:
            return P.W_POISON_APPLY_BONUS
        if view.st.stadium:
            return P.W_TUTOR_ROLE_GAP
        return 0.0

    return 0.0


def _score_attack(view, P, plan, o):
    attacker = view.my_active
    if attacker is None or o.attackId is None:
        return 0.0
    aid = o.attackId
    best = 0.0
    if aid == C.STRIKE_THE_SLEEPER:
        for d in view.opp_bench():
            dmg = damage_against(view, aid, attacker, d, True)
            v = _target_value(view, P, d, True, dmg)
            v += counters_on(d) * P.W_SNEASEL_SNIPE_PER_COUNTER
            best = max(best, v)
        return best
    if view.opp_active is not None:
        dmg = damage_against(view, aid, attacker, view.opp_active, False)
        best = _target_value(view, P, view.opp_active, False, dmg)
        if aid == C.TAINTED_HORN:
            # sec 4.2: the loop's value is not its damage number. Poison keeps
            # working on their turn and stores damage for later collection.
            # UNVERIFIED -- see params group G and DISABLE_POISON_PLAN.
            best += P.W_POISON_APPLY_BONUS
    return best


def _score_main(view, P, plan, o, i):
    t = o.type
    if t == OptionType.ABILITY:
        return _score_ability(view, P, plan, o)
    if t == OptionType.EVOLVE:
        # sec 8.3 / 8.4: always evolve, as fast as possible. Bands no longer force
        # evolutions ahead of everything, so the preference has to live here.
        card = _hand_card(view, o)
        if card is not None and card.id in C.PRIMARY_ATTACKER:
            return P.W_EVOLVE_ATTACKER
        return P.W_EVOLVE_ENGINE
    if t == OptionType.ATTACH:
        return _score_attach(view, P, plan, o)
    if t == OptionType.PLAY:
        return _score_play(view, P, plan, o, i)
    if t == OptionType.ATTACK:
        return _score_attack(view, P, plan, o)
    if t == OptionType.RETREAT:
        v = 0.0
        if plan.incoming_lethal and view.backup_online:
            v += P.W_INCOMING_LETHAL_EVADE     # sec 10.5 main defensive manoeuvre
        act = view.my_active
        if act is not None:
            units = C.energy_units(act)
            v += P.W_RETREAT_ENERGY_COST * len(units)
            # sec 21.1 rule 2 -- a very large weight, deliberately NOT a prune. The
            # player confirmed "unless genuinely required" was meant literally, so a
            # big enough value on the other side should still be able to outbid it.
            if any(c.id == C.TR_ENERGY for c in (act.energyCards or [])):
                v += P.W_TR_ENERGY_RETREAT_PENALTY
        return v
    if t == OptionType.END:
        return P.W_END_TURN_BASE
    return 0.0


# ----------------------------------------------------------- non-MAIN scorers
def _score_card_option(view, P, plan, o):
    """CARD options cover most sub-selects. Which one we want depends entirely on
    the context that spawned it."""
    ctx = view.ctx
    card = get_card(view.obs, o.area, o.index, o.playerIndex)
    if card is None:
        return 0.0
    cid = card.id
    mine = (o.playerIndex == view.me_idx)

    if ctx == SelectContext.SETUP_ACTIVE_POKEMON:
        # sec 6.1. Going second the Active slot is an ATTACK slot on turn 1, so
        # Toxel's Call for Family is the best opener -- but only if we can pay {D}
        # for it (Phase 0 D5: TR Energy cannot, Toxel is not a Team Rocket's
        # Pokemon). Going first the slot is a liability to be vacated.
        if not view.going_first:
            if cid == C.TOXEL and any(c.id == C.BASIC_DARK for c in (view.me.hand or [])):
                return P.W_TUTOR_ROLE_GAP + P.W_TUTOR_ROLE_GAP
            if cid == C.TOXEL:
                return P.W_TUTOR_ROLE_GAP
        if cid == C.NIDORAN and any(c.id == C.TR_ENERGY for c in (view.me.hand or [])):
            return P.W_TUTOR_ROLE_GAP + P.W_TUTOR_ROLE_GAP
        if cid == C.DUNSPARCE:
            return P.W_TUTOR_ROLE_GAP
        if cid == C.NIDORAN:
            return P.W_TUTOR_ROLE_GAP
        return 0.0

    if ctx == SelectContext.SETUP_BENCH_POKEMON or ctx == SelectContext.TO_BENCH:
        # sec 6.6 Poffin priority is already the complete legal target set.
        for rank, want in enumerate(C.POFFIN_PRIORITY):
            if cid == want:
                return P.W_POFFIN_PER_UNFILLED_ROLE * (len(C.POFFIN_PRIORITY) - rank)
        return P.W_TUTOR_ROLE_GAP * len([r for r in view.unfilled_roles() if cid in r])

    if ctx == SelectContext.TO_HAND:
        # fills_or_leads_to, NOT raw role membership -- the role sets name the
        # EVOLVED forms, so `cid in role` scored Toxel 0 for a search whose whole
        # point was reaching Toxtricity. Same defect as bench-play bug B4, missed
        # here. Measured cost: 45% of turns had NO accel-line body in play and the
        # tutors were not fetching one.
        v = 0.0
        for role in view.unfilled_roles():
            if C.fills_or_leads_to(cid, role):
                v += P.W_TUTOR_ROLE_GAP
                if role is C.ACCEL_ENGINE or role is C.SWITCH_ENABLER:
                    v += P.W_ENGINE_ROLE_BONUS
        if C.fills_or_leads_to(cid, C.PRIMARY_ATTACKER):
            v += P.W_TUTOR_ROLE_GAP
        return v

    if ctx in (SelectContext.SWITCH, SelectContext.TO_ACTIVE):
        if not mine:
            # choosing one of THEIRS to drag up -- this is a gust resolution
            dmg = 0
            if view.my_active is not None:
                aid = view.intended_attack(view.my_active)
                if aid is not None:
                    dmg = damage_against(view, aid, view.my_active, card, False)
            return _target_value(view, P, card, False, dmg)
        v = 0.0
        if cid in C.PRIMARY_ATTACKER:
            v += P.W_ENERGY_TO_ACTIVE_BELOW_FLOOR
            if _needs_energy(view, card) == 0:
                v += P.W_INCOMING_LETHAL_EVADE
        if cid in C.LINE_PIECE and not C.energy_units(card):
            v += P.W_RUNAWAY_BAD_PROMOTE      # sec 18.4, same trap by another route
        # PLAYER TECH: engines belong on the BENCH. Sinister Surge only reaches
        # benched Pokemon, Subjugating Chains cannot switch Pecharunt itself, and
        # Adrena-Brain works from anywhere -- so an engine promoted to Active does
        # nothing and is handed over as a prize. This branch previously scored all
        # of them 0, so a forced promotion picked by list order.
        if (cid in C.ACCEL_ENGINE or cid in C.SWITCH_ENABLER
                or cid in C.CHIP_ENGINE or cid in C.DRAW_ENGINE):
            v += P.W_PROMOTE_ENGINE_PENALTY
        if cid in C.FODDER:
            v += P.W_PROMOTE_FODDER           # sec 12.4: Dunsparce is the give-up
        return v

    if ctx in (SelectContext.DAMAGE_COUNTER, SelectContext.DAMAGE,
               SelectContext.DAMAGE_COUNTER_ANY):
        # Adrena-Brain DESTINATION -- always one of theirs.
        if mine:
            return 0.0
        dmg = counters_on(card)
        v = P.W_ADRENA_DEST_PER_COUNTER * dmg
        hp = card.hp or 0
        if hp > 0 and hp <= P.W_ADRENA_DEST_PER_COUNTER:
            v += P.W_ADRENA_DEST_ENABLES_KO
        v += _target_value(view, P, card, True, 0) / P.ADRENA_DEST_OVER_SOURCE_RATIO
        return v

    if ctx == SelectContext.REMOVE_DAMAGE_COUNTER:
        # Adrena-Brain SOURCE -- always one of ours. sec 15.3 makes this the
        # SUBORDINATE half, expressed as the ratio rather than as a mode choice.
        if not mine:
            return 0.0
        v = P.W_ADRENA_SOURCE_RELIEVES_LETHAL * counters_on(card)
        if view.my_active is not None and card.serial == view.my_active.serial:
            v = v * P.ADRENA_DEST_OVER_SOURCE_RATIO
        return v / P.ADRENA_DEST_OVER_SOURCE_RATIO

    if ctx in (SelectContext.DISCARD, SelectContext.DISCARD_CARD_OR_ATTACHED_CARD,
               SelectContext.TO_DECK, SelectContext.TO_DECK_BOTTOM):
        # discard cost: we want to give up the LEAST useful card, so score is the
        # negative of keep-value.
        keep = 0.0
        if cid in C.PRIMARY_ATTACKER:
            keep += P.W_PRIZE_PER_CARD
        elif C.is_pokemon(cid):
            for role in view.unfilled_roles():
                if C.fills_or_leads_to(cid, role):   # pre-evolutions count (B4)
                    keep += P.W_TUTOR_ROLE_GAP
        elif cid == C.TR_ENERGY or cid == C.BASIC_DARK:
            keep += P.W_ENERGY_TO_ACTIVE_BELOW_FLOOR
        return -keep

    # Choosing one of OUR Pokemon to receive energy. This covers ATTACH_FROM /
    # ATTACH_TO and, critically, whatever context Sinister Surge uses to pick its
    # target -- the ability itself is scored at MAIN, but WHICH benched body gets the
    # energy is decided here.
    #
    # This previously matched only PRIMARY_ATTACKER, so a benched Nidoran or Nidorino
    # scored 0 and Surge energy landed on an arbitrary body (index 0 wins ties) --
    # usually Toxtricity or Pecharunt, neither of which ever attacks. Measured with
    # that bug: energy on the Active plateaued at ~1.1 units through turn 8 against a
    # 3-unit requirement, so Tainted Horn was almost never payable.
    if mine and C.is_pokemon(cid):
        return _our_pokemon_energy_want(view, P, card)

    return 0.0


def _our_pokemon_energy_want(view, P, pk):
    """How much this body of ours wants the next energy. Energy survives evolution,
    so the whole attacker line counts, not just the evolved card."""
    cid = pk.id
    if cid in C.ATTACKER_LINE:
        short = _needs_energy(view, pk)
        is_active = (view.my_active is not None
                     and pk.serial == view.my_active.serial)
        if cid in C.PRIMARY_ATTACKER and short <= 0:
            return 0.0
        if is_active:
            return P.W_ENERGY_TO_ACTIVE_BELOW_FLOOR
        return P.W_ENERGY_TO_BACKUP
    if cid in C.CHIP_ENGINE:
        # Adrena-Brain only needs ONE {D} energy attached; more is waste.
        if C.energy_units(pk):
            return 0.0
        return P.W_ENERGY_TO_CHIP + P.ROUTE_BACKUP_VS_CHIP_BIAS
    return 0.0


def _score_other(view, P, plan, o):
    t = o.type
    if t == OptionType.CARD:
        return _score_card_option(view, P, plan, o)
    if t == OptionType.NUMBER:
        return float(o.number or 0)
    if t == OptionType.YES:
        return P.W_TUTOR_ROLE_GAP
    if t == OptionType.NO:
        return 0.0
    if t == OptionType.ATTACK:
        return _score_attack(view, P, plan, o)
    return 0.0


# ------------------------------------------------------------------- driver
def score_options(obs, params=None, turn_state=None):
    """Score EVERY legal option. Returns (scores, meta).

    meta carries the trace: prune reasons, bands, the plan, and whether the
    all-pruned safety fallback fired.
    """
    P = params or DEFAULT
    view = View(obs)
    plan = compute_plan(view)
    surge_unused = not (turn_state.surge_used if turn_state else False)

    bands, reasons = S.structural_pass(
        view, plan, P.SNEASEL_DEPLOY_MIN_COUNTERS, surge_unused)

    scores = []
    for i, o in enumerate(view.options):
        if reasons[i]:
            scores.append(PRUNED)
            continue
        # S11: the lethal check short-circuits evaluation entirely (sec 14.3).
        if o.type == OptionType.ATTACK and o.attackId in plan.lethal_attack_ids:
            scores.append(LETHAL_SCORE)
            continue
        raw = _score_main(view, P, plan, o, i) if view.is_main \
            else _score_other(view, P, plan, o)
        band = bands[i]
        # A development action worth NOTHING must not outrank attacking.
        #
        # The band gap is larger than any raw score, so a band is an absolute
        # priority. That is correct for "finish developing before you attack" but
        # only while the development is actually worth something: with a flat band,
        # a Tool attach scoring 0 -- or a retreat scoring -400 -- still beat an
        # attack worth thousands, and the bot ended turn after turn without swinging.
        # Demoting zero-value development below ATTACK makes the intended sequencing
        # (develop first, then attack, then pass) fall out of the values instead of
        # being imposed on top of them.
        if view.is_main and band == BAND_DEVELOP and raw <= 0:
            band = BAND_END
        scores.append(band * BAND_WIDTH + raw)

    # SAFETY INVARIANT: pruning must never make a select unsatisfiable.
    fallback = False
    if view.options and all(s == PRUNED for s in scores):
        fallback = True
        scores = [bands[i] * BAND_WIDTH for i in range(len(view.options))]

    meta = {'plan': plan, 'view': view, 'bands': bands, 'prunes': reasons,
            'all_pruned_fallback': fallback}
    return scores, meta


def choose(obs, params=None, turn_state=None):
    """Thin wrapper over the ranking: prune -> score -> order -> choose HOW MANY."""
    P = params or DEFAULT
    scores, meta = score_options(obs, P, turn_state)
    sel = obs.select
    n = len(scores)
    if n == 0:
        return [], meta

    mn = int(getattr(sel, 'minCount', 0) or 0)
    mx = int(getattr(sel, 'maxCount', 1) or 0)
    mx = max(0, min(mx, n))
    mn = max(0, min(mn, mx))

    order = sorted(range(n), key=lambda i: (-scores[i], i))   # index breaks ties

    # ---- how many to select --------------------------------------------
    # Measured (Phase 3 sec D): strong agents pick fewer than maxCount in 8.2% of
    # eligible decisions and 52.3% of ATTACH_TO decisions. The sample agent's
    # `return desc_indices[:maxCount]` is therefore wrong, not merely crude.
    k = mn
    while k < mx and scores[order[k]] > P.SELECT_MARGIN:
        k += 1
    chosen = order[:k]
    meta['chosen'] = chosen
    meta['scores'] = scores
    return chosen, meta
