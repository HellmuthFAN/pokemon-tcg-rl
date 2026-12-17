# -*- coding: utf-8 -*-
"""State predicates -- strategy doc sec 2, computed from an Observation.

DESIGN CHOICE worth understanding before editing: ability-availability predicates
(`accel_in_play`, `chain_available`, `chip_available`, `draw_engine_available`) are
read OFF THE OFFERED OPTION LIST, not reconstructed from the rules. The engine already
knows what is legal; re-deriving it here would be a second, divergent rules engine.

A pleasant consequence: the whole D1 stacking question is irrelevant to correctness.
Whether "Once during your turn" binds per-Pokemon or per-player, the engine simply
offers the ability or does not, and we read that.

Those four predicates are therefore only meaningful in a MAIN select, since abilities
are not offered elsewhere. `*_in_play` variants are provided for the rest.
"""
from cg.api import AreaType, CardType, OptionType, SelectContext

from . import cards as C
from .constants import DAMAGE_PER_COUNTER, STARTING_PRIZES


def get_card(obs, area, index, player_index):
    """Safe accessor -- returns None rather than raising on any bad coordinate."""
    try:
        st = obs.current
        ps = st.players[player_index]
        if area == AreaType.HAND:
            return (ps.hand or [])[index]
        if area == AreaType.ACTIVE:
            return (ps.active or [])[index]
        if area == AreaType.BENCH:
            return (ps.bench or [])[index]
        if area == AreaType.DISCARD:
            return (ps.discard or [])[index]
        if area == AreaType.PRIZE:
            return (ps.prize or [])[index]
        if area == AreaType.DECK:
            return (obs.select.deck or [])[index]
        if area == AreaType.STADIUM:
            return (st.stadium or [])[index]
        if area == AreaType.LOOKING:
            return (st.looking or [])[index]
    except (IndexError, TypeError, AttributeError):
        return None
    return None


def counters_on(pokemon):
    """Damage counters. There is no counter field in the API -- it is derived from
    maxHp - hp, which is why every damage-counter rule in the deck routes through
    this one function."""
    if pokemon is None:
        return 0
    mx = getattr(pokemon, 'maxHp', None) or 0
    hp = getattr(pokemon, 'hp', None) or 0
    return max(0, (mx - hp) // DAMAGE_PER_COUNTER)


class View:
    """Everything the scorer needs about the current state, computed once."""

    __slots__ = ('obs', 'sel', 'st', 'ctx', 'me_idx', 'opp_idx', 'me', 'opp',
                 'options', 'is_main', '_ability_src', '_play_ids',
                 'my_board', 'opp_board', 'my_active', 'opp_active')

    def __init__(self, obs):
        self.obs = obs
        self.sel = obs.select
        self.st = obs.current
        self.ctx = getattr(self.sel, 'context', None) if self.sel else None
        self.me_idx = self.st.yourIndex
        self.opp_idx = 1 - self.me_idx
        self.me = self.st.players[self.me_idx]
        self.opp = self.st.players[self.opp_idx]
        self.options = list(self.sel.option) if self.sel else []
        self.is_main = (self.ctx == SelectContext.MAIN)

        self.my_active = (self.me.active or [None])[0] if (self.me.active or []) else None
        self.opp_active = (self.opp.active or [None])[0] if (self.opp.active or []) else None
        self.my_board = [p for p in ([self.my_active] + list(self.me.bench or [])) if p]
        self.opp_board = [p for p in ([self.opp_active] + list(self.opp.bench or [])) if p]

        # card ids behind every ABILITY option offered right now
        self._ability_src = set()
        self._play_ids = []
        for o in self.options:
            if o.type == OptionType.ABILITY:
                c = get_card(obs, o.area, o.index, self.me_idx)
                if c is not None:
                    self._ability_src.add(c.id)
            elif o.type == OptionType.PLAY:
                c = get_card(obs, AreaType.HAND, o.index, self.me_idx)
                if c is not None:
                    self._play_ids.append(c.id)

    # ---- phase / resource (all direct from the API) ------------------------
    @property
    def going_first(self):
        return self.st.firstPlayer == self.me_idx

    @property
    def turn_index(self):
        """Our own turn number. State.turn counts both players: 1 = first player's
        first turn, 2 = second player's first turn, 3 = first player's second."""
        return (int(self.st.turn or 0) + 1) // 2

    @property
    def prizes_ours(self):
        return len(self.me.prize or [])

    @property
    def prizes_theirs(self):
        return len(self.opp.prize or [])

    @property
    def prizes_taken_by_opponent(self):
        return STARTING_PRIZES - self.prizes_ours

    @property
    def prize_diff(self):
        """Positive = we are ahead (they have more left than we do)."""
        return self.prizes_theirs - self.prizes_ours

    @property
    def energy_attached_this_turn(self):
        return bool(self.st.energyAttached)

    @property
    def supporter_used(self):
        return bool(self.st.supporterPlayed)

    @property
    def stadium_played(self):
        return bool(self.st.stadiumPlayed)

    @property
    def bench_free(self):
        return max(0, int(self.me.benchMax or 0) - len(self.me.bench or []))

    @property
    def opp_active_poisoned(self):
        return bool(self.opp.poisoned)

    @property
    def self_active_poisoned(self):
        return bool(self.me.poisoned)

    @property
    def opp_hand_count(self):
        return int(self.opp.handCount or 0)

    # ---- engine availability, read off the option list ---------------------
    def ability_offered(self, card_id):
        return card_id in self._ability_src

    def in_play(self, card_id):
        return any(p.id == card_id for p in self.my_board)

    def in_play_role(self, role):
        return any(p.id in role for p in self.my_board)

    @property
    def accel_in_play(self):
        return self.ability_offered(C.TOXTRICITY)

    @property
    def chain_available(self):
        return self.ability_offered(C.PECHARUNT_EX)

    @property
    def chip_available(self):
        return self.ability_offered(C.MUNKIDORI)

    @property
    def draw_engine_available(self):
        return self.ability_offered(C.DUDUNSPARCE)

    # ---- attacker state ----------------------------------------------------
    def online(self, pokemon, attack_id=None):
        """Does `pokemon` have the energy for its intended attack? For Nidoking the
        intended attack is Tainted Horn (sec 14.1 makes it the default), so a
        Nidoking with 3 units is 'online' even though Kingly Impact needs 4."""
        if pokemon is None:
            return False
        if attack_id is None:
            attack_id = self.intended_attack(pokemon)
        if attack_id is None:
            return False
        return C.can_pay(C.energy_units(pokemon), C.attack_cost(attack_id))

    def intended_attack(self, pokemon):
        if pokemon is None:
            return None
        if pokemon.id == C.NIDOKING_EX:
            return C.TAINTED_HORN
        cd = C.CARD.get(pokemon.id)
        atks = (cd.attacks or []) if cd else []
        return atks[0] if atks else None

    @property
    def attacker_active(self):
        return self.my_active is not None and self.my_active.id in C.PRIMARY_ATTACKER

    @property
    def attacker_online(self):
        return self.attacker_active and self.online(self.my_active)

    @property
    def backup_present(self):
        return any(p.id in C.PRIMARY_ATTACKER for p in (self.me.bench or []))

    @property
    def backup_online(self):
        return any(p.id in C.PRIMARY_ATTACKER and self.online(p)
                   for p in (self.me.bench or []))

    # ---- development -------------------------------------------------------
    @property
    def board_developed(self):
        """The stable six (sec 5.1) as a ROLE allocation, not a card list: a primary
        attacker Active, a second on the Bench, plus accel, switch and chip engines.
        The draw-engine slot is deliberately excluded -- sec 5.2 makes it the slot
        that rotates out in favour of the chip engine once the board is set up, so
        requiring it would mean the board is never 'developed'."""
        if not self.attacker_active:
            return False
        return (self.backup_present
                and self.in_play_role(C.ACCEL_ENGINE)
                and self.in_play_role(C.SWITCH_ENABLER)
                and self.in_play_role(C.CHIP_ENGINE))

    def unfilled_roles(self):
        """Roles from the stable six with no body in play. Drives tutor value: a
        search card is worth the number of unfilled roles it can legally fill
        (sec 6.6), and decays to nothing once they are all filled."""
        out = []
        if not self.attacker_active and not self.backup_present:
            out.append(C.PRIMARY_ATTACKER)
        elif not self.backup_present:
            out.append(C.PRIMARY_ATTACKER)
        for role in (C.ACCEL_ENGINE, C.SWITCH_ENABLER, C.CHIP_ENGINE, C.DRAW_ENGINE):
            if not self.in_play_role(role):
                out.append(role)
        return out

    def development_options_available(self, exclude_index=None):
        """Count of DEVELOPMENT actions still offered this select.

        This is the predicate behind the corrected sec 17.2 rule. Development means
        an evolution, an energy attachment, or a Pokemon going down -- NOT any legal
        play. A redundant tutor is a legal play but not development, and the player's
        restatement (2026-08-13) is explicit that leaving dead or situational cards
        in hand is fine.
        """
        n = 0
        for i, o in enumerate(self.options):
            if exclude_index is not None and i == exclude_index:
                continue
            if o.type == OptionType.EVOLVE:
                n += 1
            elif o.type == OptionType.ATTACH:
                # ENERGY attachments only. The player's wording is "evolutions,
                # energy attachments, engine pieces going down" -- a Tool is not
                # board development. Counting Tool attaches meant an Air Balloon or
                # Binding Mochi sitting in hand permanently suppressed the reset
                # supporter, so the bot never cycled and never found its pieces.
                c = get_card(self.obs, o.area, o.index, self.me_idx)
                if c is not None and C.card_type(c.id) in (CardType.BASIC_ENERGY,
                                                           CardType.SPECIAL_ENERGY):
                    n += 1
            elif o.type == OptionType.PLAY:
                c = get_card(self.obs, AreaType.HAND, o.index, self.me_idx)
                if c is not None and C.is_pokemon(c.id):
                    n += 1
        return n

    def hand_dead_count(self):
        """Cards in hand with no PLAY/ATTACH/EVOLVE option this select."""
        hand = self.me.hand or []
        if not hand:
            return 0
        live = set()
        for o in self.options:
            if o.type == OptionType.PLAY and o.index is not None:
                live.add(o.index)
            elif o.type in (OptionType.ATTACH, OptionType.EVOLVE):
                if o.area == AreaType.HAND and o.index is not None:
                    live.add(o.index)
        return len(hand) - len(live)

    # ---- opponent ----------------------------------------------------------
    def opp_bench(self):
        return [p for p in (self.opp.bench or []) if p]

    def best_stored_bench_target(self):
        """The opposing BENCHED Pokemon carrying the most damage counters -- the
        payoff target for Strike the Sleeper and Boss's Orders (sec 4.3 / 16)."""
        best, best_n = None, 0
        for p in self.opp_bench():
            n = counters_on(p)
            if n > best_n:
                best, best_n = p, n
        return best, best_n
