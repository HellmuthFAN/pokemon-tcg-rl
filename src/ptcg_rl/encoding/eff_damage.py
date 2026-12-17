"""Effective-damage lookup, built from effective_damage.json.

Consumed by the encoder (per-Pokemon slots) so the bot knows what each of its
Pokemon would ACTUALLY do to the opponent's current Active -- before committing,
not at attack time. Base damage + weakness/resistance is not a substitute:
measured 67/227 false lethals vs crustle_v1 (29.5%), every error in the
"swing into the wall" direction.

THREE HONESTY RULES, asymmetric on purpose:
  * KNOWN=0 when the pair was never observed. An unmeasured pair must NEVER read
    as "deals zero" -- that is the same trap D_PRIZED refuses by staying silent
    rather than guessing.
  * LETHAL uses the MINIMUM observed reading. 23% of keys are multi-valued (the
    (attacker, attack, defender) key ignores attached tools/energy), so an
    optimistic reading must never be allowed to assert a KO.
  * NULLIFIED is claimed only when the MAXIMUM observed reading is 0 while base
    damage is > 0. One nonzero reading is enough to withdraw the claim.

`capped` readings are lower bounds (damage clipped by the defender's remaining
HP) and are never used to assert lethality either.
"""
import os, json

from cg.api import all_card_data, all_attack

_HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'assets')
_PATH = os.environ.get("EFF_DAMAGE_PATH", os.path.join(_HERE, "effective_damage.json"))

_CARDS = {c.cardId: c for c in all_card_data()}
_ATKS = {a.attackId: a for a in all_attack()}

TABLE = {}
META = {}


# A zero reading is only DEFENDER-attributable if the same attack is observed
# doing real damage to some OTHER defender. Measured why this is required:
# Hop's Cramorant / Fickle Spitting reads 0 against five different defenders
# because its own text says "If your opponent doesn't have exactly 3 or 4 Prize
# cards remaining, this attack does nothing" -- an ATTACKER-side condition on
# prize count. Without this test it would be recorded as "Marnie's Impidimp
# nullifies Fickle Spitting", which is false, and the encoder would emit a
# confident 0 for a pairing that really deals 120 at the right prize count.
# Shadow Bullet passes: it deals 180 to most defenders and 0 only to Crustle,
# Cornerstone Mask Ogerpon ex and Walrein.
MIN_READINGS_FOR_NULL = 8
_ATTACK_MAX = {}          # (attacker_id, attack_id) -> max damage over all defenders


def load(path=_PATH):
    """Missing file is LEGAL and yields an empty table -- every lookup then
    returns known=False, i.e. the encoder emits no claim. A caller that forgets
    the table degrades to "no information", never to wrong information."""
    global TABLE, META, _ATTACK_MAX
    if not os.path.exists(path):
        TABLE, META, _ATTACK_MAX = {}, {"_missing": path}, {}
        return TABLE
    raw = json.load(open(path, encoding="utf-8"))
    META = raw.pop("_meta", {})
    TABLE = raw
    _ATTACK_MAX = {}
    for k, v in TABLE.items():
        a, atk, _d = k.split(":")
        kk = (int(a), int(atk))
        _ATTACK_MAX[kk] = max(_ATTACK_MAX.get(kk, 0), v["max"])
    return TABLE


def _defender_attributable(attacker_id, attack_id):
    """Does this attack ever do real damage to ANYONE? If not, its zeros are a
    property of the attack's own condition, not of the defender."""
    return _ATTACK_MAX.get((int(attacker_id), int(attack_id)), 0) > 0


load()


def _entry(attacker_id, attack_id, defender_id):
    return TABLE.get(f"{attacker_id}:{attack_id}:{defender_id}")


def lookup(attacker_id, attack_id, defender_id):
    """-> dict or None. Raw access to one measured pair."""
    return _entry(attacker_id, attack_id, defender_id)


def effective(attacker_id, defender_id, affordable_only=None):
    """Best effective damage `attacker_id` can do to `defender_id`.

    affordable_only: an iterable of attack ids to restrict to (pass the attacks
        the Pokemon can actually pay for right now). None = consider every
        attack the card has, which is the PLANNING view -- a benched Pokemon
        with no energy still has a real number, and P_CAN_ATK already carries
        whether it is payable.

    -> (dmg, known, nullified, ambiguous)
        dmg        conservative (minimum) effective damage, 0.0 if unknown
        known      any measured reading exists for this pairing
        nullified  every reading was 0 while base damage was > 0
        ambiguous  some key was multi-valued, so `dmg` is a lower bound
    """
    cd = _CARDS.get(attacker_id)
    if cd is None:
        return 0.0, False, False, False
    aids = list(cd.attacks or [])
    if affordable_only is not None:
        keep = set(int(a) for a in affordable_only)
        aids = [a for a in aids if int(a) in keep]
    best_min = 0.0
    known = False
    ambiguous = False
    all_zero = True
    any_base = False
    null_ok = False
    for aid in aids:
        e = _entry(attacker_id, int(aid), defender_id)
        if e is None:
            continue
        # An attack whose zeros are self-conditional teaches nothing about this
        # defender -- skip it entirely rather than report a confident 0.
        if e["max"] == 0 and not _defender_attributable(attacker_id, aid):
            continue
        known = True
        # UNCAPPED readings only. A capped reading is a lower bound (damage
        # clipped by remaining HP), so mixing it in would drag `min` down and
        # make a real lethal look survivable.
        lo, hi = e.get("min_unc"), e.get("max_unc")
        if lo is None:
            ambiguous = True            # never observed uncapped -> lower bound
            lo = hi = e["max"]
        elif lo != hi:
            ambiguous = True
        if e.get("base", 0) > 0:
            any_base = True
        if e["max"] > 0:
            all_zero = False
        elif e.get("n_bg0", 0) >= MIN_READINGS_FOR_NULL:
            # n_bg0, NOT n: only readings with a zero background are clean
            # evidence. Entries harvested before this field existed have no
            # n_bg0 and therefore cannot claim a nullification until refreshed
            # -- absence of a claim, never a stale one.
            null_ok = True
        # MIN, not max: never let an optimistic reading claim a KO.
        if lo > best_min:
            best_min = float(lo)
    return best_min, known, bool(known and any_base and all_zero and null_ok), ambiguous


def best_max(attacker_id, defender_id, affordable_only=None):
    """Highest UNCAPPED reading observed for this pairing -- the ceiling that
    pairs with effective()'s conservative floor. 0.0 when never observed
    uncapped, so an unmeasured pairing stays silent rather than guessing."""
    cd = _CARDS.get(attacker_id)
    if cd is None:
        return 0.0
    aids = list(cd.attacks or [])
    if affordable_only is not None:
        keep = set(int(a) for a in affordable_only)
        aids = [a for a in aids if int(a) in keep]
    best = 0.0
    for aid in aids:
        e = _entry(attacker_id, int(aid), defender_id)
        if e is None:
            continue
        if e["max"] == 0 and not _defender_attributable(attacker_id, aid):
            continue
        hi = e.get("max_unc")
        if hi is not None and hi > best:
            best = float(hi)
    return best


def is_lethal(attacker_id, defender_id, defender_hp, affordable_only=None):
    """True only on a MEASURED, UNAMBIGUOUS reading that clears remaining HP.
    Unknown or ambiguous pairings return False -- a missed lethal costs a turn,
    a false lethal actively teaches the policy to swing into a wall."""
    dmg, known, _null, ambiguous = effective(attacker_id, defender_id, affordable_only)
    if not known or ambiguous:
        return False
    return dmg >= (defender_hp or 0) and dmg > 0


# --- v86y: FITTED FORMULAS ---------------------------------------------------
# eff_formula_fit.py regresses damage = w0 + w1*feature per key from harvested
# context readings, gated on held-out R^2. This makes the 19 board-dependent
# attacks ("20 per energy", "30 per hand card") context-CONDITIONED instead of
# a conservative floor. Coin flips and gates fail the R^2 gate at fit time and
# never appear here, so a missing key falls back to effective()'s floor.
#
# PARITY WARNING -- read before wiring into the encoder: using predict() in
# _eff_for changes what P_EFF_DMG MEANS, so it must not ship without a BC
# re-extraction, and eff_formulas.json must travel with the table (a missing
# file degrades to the floor, never to a different number). Same rule as every
# other feature: extraction and play must compute the identical value.
FORMULAS = {}
GENERAL = {}
_FPATH = os.environ.get("EFF_FORMULAS_PATH",
                        os.path.join(_HERE, "eff_formulas.json"))

# ctx feature order -- MUST match eff_damage_harvest.CTX_NAMES. Asserted against
# the formulas file's own meta at load so a drift fails loudly, not silently.
CTX_NAMES = ["att_energy", "def_energy", "both_energy", "my_hand", "opp_hand",
             "my_bench", "opp_bench", "both_bench", "def_counters",
             "att_counters", "my_bench_counters", "my_inplay", "opp_ex_inplay",
             "opp_prizes", "my_prizes", "my_total_energy"]
_CTX_IDX = {n: i for i, n in enumerate(CTX_NAMES)}


def load_formulas(path=_FPATH):
    global FORMULAS, GENERAL
    if not os.path.exists(path):
        FORMULAS, GENERAL = {}, {}
        return FORMULAS
    raw = json.load(open(path, encoding="utf-8"))
    m = raw.pop("_meta", {})
    if m.get("ctx_names") is not None:
        assert m["ctx_names"] == CTX_NAMES, \
            "ctx feature order drifted between harvester and eff_damage"
    GENERAL = raw.pop("_general", {})
    FORMULAS = raw
    return FORMULAS


load_formulas()

# --- tier 3: TEXT-parsed formula (estimate-only) -----------------------------
# For an attacker with NO readings at all (an off-pool card the ladder fields),
# "N damage for each X" is parsed from the attack text and X is mapped onto the
# same visible features. Better than nothing, worse than measurement -- so it is
# the LAST tier, its output is capped, and it must NEVER feed a LETHAL claim.
# Only the unambiguous template forms are mapped; anything else returns None
# and the caller falls back to base damage. Mapping is approximate on purpose
# where the text is narrower than the feature (e.g. "{L} Energy attached to all
# of your Iono's Pokemon" -> my_total_energy counts every energy): in the decks
# that run such attacks the two nearly coincide, and an over-estimate of a
# THREAT is the safe direction of error.
import re as _re
_TEXT_RULES = [
    (r"for each card in your hand", "my_hand"),
    (r"for each card in your opponent[’']s hand", "opp_hand"),
    (r"for each of your benched pok", "my_bench"),
    (r"for each benched pok", "both_bench"),
    (r"for each (?:\{\w\} )?energy attached to your opponent[’']s active", "def_energy"),
    (r"for each (?:\{\w\} )?energy attached to both active", "both_energy"),
    (r"for each (?:\{\w\} )?energy attached to all of your", "my_total_energy"),
    (r"for each (?:\{\w\} )?energy attached to this pok", "att_energy"),
    (r"for each damage counter on your opponent[’']s active", "def_counters"),
    (r"for each damage counter on this pok", "att_counters"),
    (r"for each of your opponent[’']s pok[eé]mon \{?ex\}?", "opp_ex_inplay"),
]
_PER = _re.compile(r"does (\d+)(?: more)? damage for each", _re.I)


def text_formula(attack_id):
    """-> {w0, w1, feat_idx} parsed from card text, or None."""
    ad = _ATKS.get(int(attack_id))
    if ad is None:
        return None
    txt = (getattr(ad, "text", "") or "").lower()
    if "coin" in txt:
        return None                      # randomness is never a formula
    m = _PER.search(txt)
    if not m:
        return None
    for pat, feat in _TEXT_RULES:
        if _re.search(pat, txt):
            base = ad.damage if isinstance(ad.damage, (int, float)) else 0
            return {"w0": float(base or 0), "w1": float(m.group(1)),
                    "feat_idx": _CTX_IDX[feat], "feature": feat}
    return None


def _weak_mod(attacker_id, defender_id):
    """x2 on weakness -- verified twice in the fits themselves (Rocket Rush
    30->60, Do the Wave 20->40.5 against the weak defender)."""
    ca, cd = _CARDS.get(attacker_id), _CARDS.get(defender_id)
    if ca is None or cd is None:
        return 1.0
    try:
        if int(cd.weakness) == int(ca.energyType):
            return 2.0
    except Exception:
        pass
    return 1.0


def predict(attacker_id, attack_id, defender_id, ctx):
    """Context-conditioned damage, best available tier, or None.

    -> (value, tier)   tier in {"measured", "generalized", "text-estimate"}

    ctx: the board_ctx() feature list built from the CURRENT observation,
    FROM THE ATTACKER'S SEAT -- "my_hand" is the attacker's hand count. When a
    threat-direction token is scored (their Pokemon vs my Active), the caller
    must build ctx from THEIR side, the same viewpoint flip as `target = the
    Active this Pokemon opposes`.

    Tier 1 clamps to that pairing's observed uncapped range. Tier 2 clamps to
    the pooled range, then applies the weakness x2. Tier 3 is capped at 400 and
    is an ESTIMATE -- callers must never let it assert LETHAL.
    """
    f = FORMULAS.get(f"{attacker_id}:{attack_id}:{defender_id}")
    if f is not None:
        val = f["w0"] + f["w1"] * ctx[f["feat_idx"]]
        lo, hi = f.get("clamp_lo"), f.get("clamp_hi")
        if lo is not None:
            val = max(float(lo), val)
        if hi is not None:
            val = min(float(hi), val)
        return max(0.0, val), "measured"
    g = GENERAL.get(f"{attacker_id}:{attack_id}")
    if g is not None:
        val = g["w0"] + g["w1"] * ctx[g["feat_idx"]]
        val = max(float(g["clamp_lo"]), min(float(g["clamp_hi"]), val))
        return max(0.0, val * _weak_mod(attacker_id, defender_id)), "generalized"
    t = text_formula(attack_id)
    if t is not None:
        val = t["w0"] + t["w1"] * ctx[t["feat_idx"]]
        val = max(0.0, min(400.0, val * _weak_mod(attacker_id, defender_id)))
        return val, "text-estimate"
    return None


def coverage():
    """(keys, nullified_keys, ambiguous_keys, capped_keys) -- for the fire-rate
    check that must happen BEFORE this is wired into a training run."""
    n_null = sum(1 for v in TABLE.values() if v.get("base", 0) > 0 and v["max"] == 0)
    n_amb = sum(1 for v in TABLE.values() if v["min"] != v["max"])
    n_cap = sum(1 for v in TABLE.values() if v.get("capped"))
    return len(TABLE), n_null, n_amb, n_cap


# --- v88: INBOUND THREAT CHANNELS -------------------------------------------
# Two things the encoder could never see, both measured by the v86y2 harvest
# extension and both INBOUND (facts about a token being threatened, not about
# what it can do):
#
#   bench_damage()  -- snipe riders. _resolve only ever diffed the defender's
#                      ACTIVE, so "180 to the Active + 30 to one benched" read
#                      as 180 and the 30 was invisible. Measured across 84 keys:
#                      Dragapult ex Phantom Dive 60, Mega Starmie ex Jetting
#                      Blow 50, Shadow Bullet 30 -- all previously unencodable.
#   ability_damage()-- enemy-board damage from an ABILITY. Munkidori's
#                      Adrena-Brain moved damage on 16,382/16,382 recorded uses
#                      and directly KO'd 1,311 times; Dusclops 50, Dusknoir 130.
#                      Nothing in the encoder could express "their Munkidori can
#                      kill my damaged bench sitter".
#
# HONESTY, same rules as the rest of this module:
#   * `bch_max` is the max UNCAPPED single-target bench reading. KO'd targets are
#     lower bounds and live in `bch_lb`, which is NEVER returned as a quantity --
#     a lower bound cannot support a lethality claim.
#   * ability_damage returns `emax` (uncapped) and separately whether ANY KO was
#     observed. `emax_lb` is reported so a caller can see a bound exists, but
#     `lethal` is decided on emax alone.
#   * Absent key -> (0.0, False). Silence, never a guessed zero.
ABILITY = {}
_APATH = os.environ.get("ABILITY_DAMAGE_PATH",
                        os.path.join(_HERE, "ability_damage.json"))


def load_ability(path=_APATH):
    """Missing file is LEGAL and yields an empty table -- every lookup then
    returns 0/False, i.e. the encoder emits no claim. Same degrade-to-silence
    contract as load()."""
    global ABILITY
    if not os.path.exists(path):
        ABILITY = {}
        return ABILITY
    raw = json.load(open(path, encoding="utf-8"))
    raw.pop("_meta", None)
    ABILITY = raw
    return ABILITY


load_ability()


def bench_damage(attacker_id, defender_id, affordable_only=None):
    """Max UNCAPPED single-target BENCH damage this attacker deals when hitting
    `defender_id`'s Active. -> (damage, any_ko_observed).

    Keyed on the Active pairing because that is how the rider was measured: the
    snipe accompanies an attack aimed at the Active. Returns 0.0 when never
    observed uncapped -- `bch_lb` (KO'd bench targets, a lower bound) is
    deliberately NOT used as the quantity."""
    cd = _CARDS.get(attacker_id)
    if cd is None:
        return 0.0, False
    aids = list(cd.attacks or [])
    if affordable_only is not None:
        keep = set(int(a) for a in affordable_only)
        aids = [a for a in aids if int(a) in keep]
    best, ko = 0.0, False
    for aid in aids:
        e = _entry(attacker_id, int(aid), defender_id)
        if e is None:
            continue
        v = e.get("bch_max")
        if v is not None and float(v) > best:
            best = float(v)
        if e.get("bch_ko"):
            ko = True
    return best, ko


def self_cost(attacker_id, defender_id, affordable_only=None):
    """Measured recoil/THORNS this attacker takes when swinging into
    `defender_id`. -> damage, 0.0 when never observed uncapped.

    `rec_max` is defender-keyed, which is what makes it a thorns table rather
    than a plain recoil one: Corkscrew Punch costs 60 into Crustle, 30 into
    Comfey/Great Tusk, 20 into Mega Lopunny, 0 into plain defenders. `rec_lb`
    (self-KO lower bounds) is deliberately NOT used -- a lower bound cannot
    carry a magnitude, same rule as bch_lb."""
    cd = _CARDS.get(attacker_id)
    if cd is None:
        return 0.0
    aids = list(cd.attacks or [])
    if affordable_only is not None:
        keep = set(int(a) for a in affordable_only)
        aids = [a for a in aids if int(a) in keep]
    best = 0.0
    for aid in aids:
        e = _entry(attacker_id, int(aid), defender_id)
        if e is None:
            continue
        v = e.get("rec_max")
        if v is not None and float(v) > best:
            best = float(v)
    return best


def ability_damage(card_id):
    """Max enemy-board damage this card's ABILITY has been measured to deal.
    -> (emax, any_ko_observed). emax is the UNCAPPED ceiling; a card whose
    ability never touched an enemy board returns 0.0."""
    e = ABILITY.get(str(int(card_id)))
    if not e:
        return 0.0, False
    return float(e.get("emax") or 0.0), bool(e.get("ko"))


if __name__ == "__main__":
    k, nn, na, nc = coverage()
    print(f"table: {_PATH}")
    print(f"  meta        : {META}")
    print(f"  keys        : {k}")
    print(f"  nullified   : {nn}")
    print(f"  ambiguous   : {na}")
    print(f"  capped-only : {nc}")
    # Marnie's Grimmsnarl ex (648) vs Crustle (345) -- the target case.
    d, known, null, amb = effective(648, 345)
    print(f"  648 vs 345  : dmg={d} known={known} nullified={null} ambiguous={amb}")
    print(f"  is_lethal   : {is_lethal(648, 345, 120)}")
    d2, k2, n2, a2 = effective(647, 345)
    print(f"  647 vs 345  : dmg={d2} known={k2} nullified={n2} ambiguous={a2}")
