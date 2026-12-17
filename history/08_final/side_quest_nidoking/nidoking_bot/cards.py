# -*- coding: utf-8 -*-
"""Card and attack identity, resolved BY NAME from the engine's own card database.

The sample agent hardcodes numeric ids throughout (983 = Mega Brave, 1267 = Lumiose
City, 112 = Munkidori). That was rejected in Phase 0: a card renumber would silently
make the bot play a different deck. Here every id is resolved by name at import and
every resolution is asserted, so a renumber crashes at startup with a clear message
instead of degrading quietly.

Role membership (strategy doc sec 1.1) is defined over the resolved ids, so the rest
of the bot reads ROLES rather than card names. Concrete card identity appears in this
file and nowhere else.
"""
from cg.api import all_card_data, all_attack, CardType, EnergyType

from .constants import (E_COLORLESS, E_DARKNESS, E_PSYCHIC, E_TEAM_ROCKET,
                        E_RAINBOW, FLEXIBLE_UNITS)

# ---------------------------------------------------------------- raw tables
_CARDS = all_card_data()
CARD = {c.cardId: c for c in _CARDS}
ATTACK = {a.attackId: a for a in all_attack()}


class CardResolutionError(RuntimeError):
    pass


def _load_deck_ids():
    """Card ids in OUR 60.

    Name resolution is scoped to these. The pool contains SEVERAL distinct cards
    sharing a name -- there are multiple 'Dunsparce', and a global name lookup
    silently returned one with attacks 'Gnaw'/'Dig' instead of our card 305 with
    'Trading Places'. Resolving within the decklist makes a name unambiguous AND
    guarantees every id the bot reasons about is a card it actually plays.
    """
    import json as _json
    import os as _os
    here = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
    pkg = _os.path.dirname(_os.path.abspath(__file__))

    # deck.csv FIRST -- on Kaggle that is the only decklist that exists, and it is
    # also the authoritative one there (the harness ships the deck, we do not).
    # Reading the cluster JSON first would work locally and crash in submission,
    # which is the worst possible ordering.
    for path in (_os.environ.get('NIDOKING_DECK_CSV'),
                 _os.path.join(here, 'deck.csv'),
                 _os.path.join(pkg, 'deck.csv'),
                 '/kaggle_simulations/agent/deck.csv'):
        if path and _os.path.exists(path):
            with open(path) as f:
                rows = [r.strip() for r in f.read().split('\n') if r.strip()]
            ids = []
            for r in rows[:60]:
                try:
                    ids.append(int(r.split(',')[0]))
                except ValueError:
                    continue
            if len(ids) == 60:
                return frozenset(ids)

    for path in (_os.environ.get('NIDOKING_DECK_JSON'),
                 _os.path.join(here, 'bc_clusters', 'nidoking_v1.json')):
        if path and _os.path.exists(path):
            with open(path) as f:
                deck = _json.load(f)['deployment_deck']
            return frozenset(int(x) for x in deck)
    return frozenset()


DECK_IDS = _load_deck_ids()

_BY_NAME_DECK = {}
_BY_NAME_ANY = {}
for _c in _CARDS:
    _BY_NAME_ANY.setdefault(_c.name, _c)
    if _c.cardId in DECK_IDS:
        _BY_NAME_DECK.setdefault(_c.name, _c)


def must_resolve(name, in_deck=True):
    """Card id by exact name, resolved WITHIN OUR DECK by default.

    Raises rather than returning a wrong or missing id -- a card renumber or a pool
    change should crash at import with a clear message, not degrade into playing a
    different deck.
    """
    c = _BY_NAME_DECK.get(name) if in_deck else None
    if c is None and not in_deck:
        c = _BY_NAME_ANY.get(name)
    if c is None:
        alt = _BY_NAME_ANY.get(name)
        if alt is not None and in_deck:
            raise CardResolutionError(
                f"card {name!r} exists in the pool as id {alt.cardId} but is NOT in "
                f"the decklist ({len(DECK_IDS)} ids loaded). Either the decklist "
                f"changed or the name is shared by several cards -- do not guess an id.")
        raise CardResolutionError(
            f"card {name!r} not found in the engine card database. "
            f"The card pool changed -- fix nidoking_bot/cards.py, do not guess an id.")
    return c.cardId


def must_resolve_attack(card_id, attack_name):
    """Attack id by name, restricted to the attacks that card actually has."""
    cd = CARD.get(card_id)
    if cd is None:
        raise CardResolutionError(f"unknown card id {card_id}")
    for aid in (cd.attacks or []):
        a = ATTACK.get(aid)
        if a is not None and a.name == attack_name:
            return aid
    have = [ATTACK[a].name for a in (cd.attacks or []) if a in ATTACK]
    raise CardResolutionError(
        f"attack {attack_name!r} not found on {cd.name!r}; it has {have}")


# ---------------------------------------------------------------- our 60
NIDOKING_EX = must_resolve("Team Rocket's Nidoking ex")
NIDORINO = must_resolve("Team Rocket's Nidorino")
NIDORAN = must_resolve("Team Rocket's Nidoran♂")
TOXTRICITY = must_resolve("Toxtricity")
TOXEL = must_resolve("Toxel")
PECHARUNT_EX = must_resolve("Pecharunt ex")
MUNKIDORI = must_resolve("Munkidori")
SNEASEL = must_resolve("Team Rocket's Sneasel")
DUNSPARCE = must_resolve("Dunsparce")
DUDUNSPARCE = must_resolve("Dudunsparce")

ULTRA_BALL = must_resolve("Ultra Ball")
XEROSIC = must_resolve("Xerosic’s Machinations")
RARE_CANDY = must_resolve("Rare Candy")
POFFIN = must_resolve("Buddy-Buddy Poffin")
LILLIE = must_resolve("Lillie's Determination")
POKE_PAD = must_resolve("Poké Pad")
AIR_BALLOON = must_resolve("Air Balloon")
NIGHT_STRETCHER = must_resolve("Night Stretcher")
POKEGEAR = must_resolve("Pokégear 3.0")
PERILOUS_JUNGLE = must_resolve("Perilous Jungle")
SECRET_BOX = must_resolve("Secret Box")
DAWN = must_resolve("Dawn")
BINDING_MOCHI = must_resolve("Binding Mochi")
BOSS_ORDERS = must_resolve("Boss’s Orders")
TR_ENERGY = must_resolve("Team Rocket's Energy")
BASIC_DARK = must_resolve("Basic {D} Energy")

# attacks / abilities we reason about by name
TAINTED_HORN = must_resolve_attack(NIDOKING_EX, "Tainted Horn")
KINGLY_IMPACT = must_resolve_attack(NIDOKING_EX, "Kingly Impact")
IRRITATED_OUTBURST = must_resolve_attack(PECHARUNT_EX, "Irritated Outburst")
STRIKE_THE_SLEEPER = must_resolve_attack(SNEASEL, "Strike the Sleeper")
CALL_FOR_FAMILY = must_resolve_attack(TOXEL, "Call for Family")
TRADING_PLACES = must_resolve_attack(DUNSPARCE, "Trading Places")

# ---------------------------------------------------------------- roles (sec 1.2)
PRIMARY_ATTACKER = frozenset([NIDOKING_EX])
LINE_PIECE = frozenset([NIDORAN, NIDORINO, TOXEL])

# The whole Nidoran line, INCLUDING the pre-evolutions. Energy stays attached
# through evolution, so energy put on Nidoran / Nidorino is energy on the future
# attacker -- which is exactly what sec 6.5 ("Team Rocket's Energy attached to
# Nidoran") and sec 7.1 ("Nidoran Active already carrying Team Rocket's Energy")
# describe as the turn-1/turn-2 target board. Routing that treats only Nidoking ex
# as a valid energy destination never powers the attacker up before it evolves and
# badly breaks the sec 7 development curve.
ATTACKER_LINE = frozenset([NIDORAN, NIDORINO, NIDOKING_EX])
ACCEL_ENGINE = frozenset([TOXTRICITY])
CHIP_ENGINE = frozenset([MUNKIDORI])
SWITCH_ENABLER = frozenset([PECHARUNT_EX])
DRAW_ENGINE = frozenset([DUDUNSPARCE])
BENCH_SNIPER = frozenset([SNEASEL])
LATE_ATTACKER = frozenset([PECHARUNT_EX, SNEASEL])
FODDER = frozenset([DUNSPARCE])

# sec 8.2 / 21.2: LINE_PIECE Pokemon never attack. Toxel's Call for Family is a
# TUTOR attack that sec 6.1 explicitly endorses as the going-second opener, so it
# is exempted here rather than being caught by the LINE_PIECE exclusion.
LINE_PIECE_ATTACK_EXEMPT = frozenset([CALL_FOR_FAMILY])

# the stable six (sec 5.1) expressed as roles, not cards
STABLE_SIX_ROLES = (PRIMARY_ATTACKER, PRIMARY_ATTACKER, ACCEL_ENGINE,
                    SWITCH_ENABLER, DRAW_ENGINE, CHIP_ENGINE)

# Which role a card is on the way to filling. The role sets above name the EVOLVED
# forms, so without this a Basic scores nothing for filling a role it is the only
# route to -- Nidoran is not in PRIMARY_ATTACKER, Toxel is not in ACCEL_ENGINE, and
# Dunsparce is not in DRAW_ENGINE. That gap made every bench play score raw 0 and was
# half of why the bot never developed (see constants.py for the other half).
LEADS_TO = {
    NIDORAN: PRIMARY_ATTACKER,
    NIDORINO: PRIMARY_ATTACKER,
    NIDOKING_EX: PRIMARY_ATTACKER,
    TOXEL: ACCEL_ENGINE,
    TOXTRICITY: ACCEL_ENGINE,
    DUNSPARCE: DRAW_ENGINE,
    DUDUNSPARCE: DRAW_ENGINE,
    PECHARUNT_EX: SWITCH_ENABLER,
    MUNKIDORI: CHIP_ENGINE,
}


def fills_or_leads_to(card_id, role):
    """True if `card_id` is that role, or is a pre-evolution on the way to it."""
    return card_id in role or LEADS_TO.get(card_id) is role

# Poffin search order (sec 6.6) -- already the complete legal target set, since
# Poffin only fetches Basics with <= 70 HP and those are exactly these three.
POFFIN_PRIORITY = (NIDORAN, TOXEL, DUNSPARCE)


# ---------------------------------------------------------------- helpers
def is_pokemon(card_id):
    c = CARD.get(card_id)
    return c is not None and c.cardType == CardType.POKEMON


def card_type(card_id):
    c = CARD.get(card_id)
    return None if c is None else c.cardType


def is_supporter(card_id):
    return card_type(card_id) == CardType.SUPPORTER


def is_item(card_id):
    return card_type(card_id) == CardType.ITEM


def prize_value(card_id):
    """Prizes the opponent takes for KO'ing this. Mega ex = 3, ex = 2, else 1."""
    c = CARD.get(card_id)
    if c is None:
        return 1
    if c.megaEx:
        return 3
    if c.ex:
        return 2
    return 1


def has_rule_box(card_id):
    """Poke Pad can only fetch Pokemon WITHOUT a Rule Box. In this deck that
    excludes exactly Nidoking ex and Pecharunt ex (Phase 0, verified)."""
    c = CARD.get(card_id)
    return bool(c is not None and (c.ex or c.megaEx))


def energy_units_provided(card_id):
    """How many ENERGY UNITS attaching this card contributes.

    Mechanical, from card text -- not a tunable. Team Rocket's Energy reads
    "provides 2 in any combination of {P} and {D}", confirmed against the engine:
    a Pokemon holding one shows energies == [11, 11], two units of TEAM_ROCKET.
    Every other energy card in this deck provides 1.

    This matters more than it looks. Tainted Horn's floor is 3 units, so
    TR + Basic reaches it in TWO attachments where 3x Basic needs THREE -- a full
    turn earlier on a deck that gets ~6.5 turns per game. Scoring all energy
    attachments flat made the two indistinguishable, so the bot chose by list order
    and, with 6 Basic Dark against 4 TR Energy in the 60, usually took the slow one.
    """
    if card_id == TR_ENERGY:
        return 2
    c = CARD.get(card_id)
    if c is None:
        return 0
    return 1 if c.cardType in (CardType.BASIC_ENERGY, CardType.SPECIAL_ENERGY) else 0


def energy_units(pokemon):
    """Energy units attached, as a list of EnergyType ints. One entry per UNIT --
    Team Rocket's Energy contributes TWO entries of E_TEAM_ROCKET."""
    return [int(e) for e in (getattr(pokemon, 'energies', None) or [])]


def _unit_pays(unit, req):
    if unit == req:
        return True
    allowed = FLEXIBLE_UNITS.get(unit, ())
    if allowed is None:          # rainbow: pays for anything
        return True
    return req in (allowed or ())


def can_pay(units, cost):
    """Can `units` (list of EnergyType) pay `cost` (list of EnergyType)?

    Typed requirements are matched first and greedily prefer an exact-type unit
    over a flexible one, so a Team Rocket's Energy is not wasted paying a {D}
    requirement a Basic Dark could have covered. Colorless is paid last from
    whatever remains. Cost lists here are at most 4 long, so the greedy pass is
    exact for every attack in this pool.
    """
    pool = list(units)
    typed = [c for c in cost if c != E_COLORLESS]
    colorless = len(cost) - len(typed)
    for req in typed:
        exact = next((i for i, u in enumerate(pool) if u == req), None)
        if exact is not None:
            pool.pop(exact)
            continue
        flex = next((i for i, u in enumerate(pool) if _unit_pays(u, req)), None)
        if flex is None:
            return False
        pool.pop(flex)
    return len(pool) >= colorless


def attack_cost(attack_id):
    a = ATTACK.get(attack_id)
    return [int(e) for e in (a.energies or [])] if a else []


def attack_damage(attack_id):
    a = ATTACK.get(attack_id)
    return int(a.damage or 0) if a else 0


def is_tr_pokemon(card_id):
    """Team Rocket's Energy may only be attached to a Team Rocket's Pokemon; if
    attached elsewhere it is discarded. Name-based because that is exactly how the
    card is worded."""
    c = CARD.get(card_id)
    return bool(c is not None and c.name.startswith("Team Rocket's"))
