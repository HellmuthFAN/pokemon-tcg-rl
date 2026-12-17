"""Harvest the EFFECTIVE-DAMAGE table from the engine's own resolution.

WHY THIS EXISTS. Base damage + weakness/resistance is wrong on 29.5% of attack
decisions vs crustle_v1 (measured: 67/227 false lethals, 0 misses -- every error
in the "swing into the wall" direction). The engine resolves the real number,
including prevention, conditional bonuses and Checkup counters, so the table is
harvested rather than derived.

  key   attackerCardId:attackId:defenderCardId
  value {dmg, base, n, capped, min, max, hp_min, ex, sig_n}

HONESTY RULES BAKED IN
  * `capped` -- observed damage is clipped by the defender's remaining HP, so a
    reading is only EXACT when dmg < hp_before. Capped readings are stored as a
    lower bound and never used to assert lethality.
  * `min`/`max` -- the 3-tuple key ignores attached tools/energy and board
    context, which CAN change damage. Any key where min != max is reporting that
    the key is too coarse. That count is printed; do not skip it.
  * Nothing is inferred. A pair never observed simply has no entry, which is what
    lets the encoder emit KNOWN=0 instead of a confident zero.

Standalone: engine only, no torch. Random play on purpose -- it reaches a wider
spread of attacker/defender pairs than a trained policy, which funnels into its
own best line.

v86y2 EXTENSION -- two blind spots closed, both measured-not-derived:
  * BENCH-SNIPE RIDERS. _resolve only ever diffed the defender's ACTIVE, so
    "180 to the Active + 30 to one benched" recorded as 180 and the 30 was
    invisible. Attack readings now also diff every defender bench serial
    (background-subtracted like the Active) and store the max single-target
    bench damage on the same key: n_bch / bch_nz / bch_max / bch_lb / bch_ko.
  * ABILITY DAMAGE. Enemy-board damage from abilities (Munkidori moving
    counters) had no channel at all. ABILITY options are now branched from the
    same search root and their chain driven to completion taking the MAX
    allowed at each follow-up (the threat view), then the ENEMY board is
    diffed per serial -> ability_damage.json keyed by owner card id. Abilities
    resolve INSIDE the turn -- no turn-end RNG, no Checkup background -- the
    same property that makes the decoder's ability lookahead deterministic.
  Neither field is read by any encoder slot yet; wiring waits for the next
  layout bump. This file only makes the data exist.

  python eff_damage_harvest.py                    # default slice
  DECKS=crustle_v1,mkangaskhan_v3 NG=6 python eff_damage_harvest.py
  OUT=effective_damage.json python eff_damage_harvest.py
"""
import os, sys, json, time, random, collections

os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from cg.api import (OptionType, SelectContext, AreaType, all_card_data,
                    all_attack, to_observation_class, search_begin,
                    search_step, search_end)
from cg.game import battle_start, battle_select, battle_finish

CARDS = {c.cardId: c for c in all_card_data()}
ATKS = {a.attackId: a for a in all_attack()}
# DECK_JSON: which pool file defines LEARNER/DECKS slugs. Default stays v75 so
# every existing grimmsnarl pipeline is untouched; the 87-deck sweep passes
# deployment_decks_v87.json. Keys in the output tables are CARD IDS, so
# readings from different pools merge into the same global tables safely.
DECK_JSON = os.environ.get("DECK_JSON", "deployment_decks_v75.json")
DECK_TABLE = json.load(open(DECK_JSON, encoding="utf-8"))["decks"]

LEARNER = os.environ.get("LEARNER", "grimmsnarl_v1_grp")
NG = int(os.environ.get("NG", 4))
MAX_TURNS = int(os.environ.get("MAX_TURNS", 30))
OUT = os.environ.get("OUT", "effective_damage.json")
SEED = int(os.environ.get("SEED", 17))
# Default = EVERY deck including the learner (the mirror is a real matchup --
# SELF_SLUG pilots PILOT_DECK). Read straight from the table, never routed
# through the shell: at least one slug carries a cp1252 curly apostrophe
# (hop\x92s_snorlax_v1) and a DECKS= round trip mangles it into a KeyError.
_d = os.environ.get("DECKS")
OPPS = ([s.strip() for s in _d.split(",") if s.strip()] if _d
        else list(DECK_TABLE))
_missing = [s for s in OPPS if s not in DECK_TABLE]
assert not _missing, f"unknown deck slug(s): {_missing[:4]}"
random.seed(SEED)

ME = list(DECK_TABLE[LEARNER])


def determinize(o, side, mydeck, oppdeck):
    """Deterministic (sorted, never shuffled) -- a pure function of the
    observation, so a harvested reading is reproducible at play time."""
    st = o.current
    me, opp = st.players[side], st.players[1 - side]
    seen = collections.Counter()
    for c in list(me.hand or []) + list(me.discard or []):
        seen[c.id] += 1
    for pk in list(me.active or []) + list(me.bench or []):
        if pk is None:
            continue
        seen[pk.id] += 1
        for c in (list(getattr(pk, "energyCards", None) or [])
                  + list(getattr(pk, "tools", None) or [])
                  + list(getattr(pk, "preEvolution", None) or [])):
            seen[c.id] += 1
    pool = sorted((collections.Counter(mydeck) - seen).elements())
    need = me.deckCount + len(me.prize)
    while len(pool) < need:
        pool.append(mydeck[0])
    opool = sorted(oppdeck)
    oneed = opp.deckCount + len(opp.prize) + opp.handCount
    while len(opool) < oneed:
        opool.append(oppdeck[0])
    oactive = []
    if len(opp.active) > 0 and opp.active[0] is None:
        oactive = [next(c for c in oppdeck
                        if CARDS[c].cardType == 0 and CARDS[c].basic)]
    return (pool[:me.deckCount], pool[me.deckCount:need],
            opool[:opp.deckCount],
            opool[opp.deckCount:opp.deckCount + len(opp.prize)],
            opool[opp.deckCount + len(opp.prize):oneed], oactive)


def _find(state, ser):
    for p in state.players:
        for pk in (list(p.active or []) + list(p.bench or [])):
            if pk is not None and getattr(pk, "serial", None) == ser:
                return pk
    return None


def hp_of(state, ser):
    pk = _find(state, ser)
    return None if pk is None else (getattr(pk, "hp", 0) or 0)


def _en_of(pk):
    return len(getattr(pk, "energyCards", None) or [])


def _diff_fx(st, fx0, def_idx, tser):
    """v86y2b: side-effect diffs at the frozen/settled state, RAW (the caller
    subtracts the END baseline). Measures what an attack does BESIDES damaging
    the defender's Active: recoil / self-KO, drain-heal, self-energy discard,
    own-bench splash, defender energy stripped, and gust (target alive but no
    longer Active). Status riders are deliberately NOT captured: they only
    exist as log events (L_POISONED...), log parsing is the documented
    staleness trap, and status is ~0.07% of the meta."""
    apk = _find(st, fx0["aser"])
    evolved = False
    if apk is None and def_idx is not None:
        # EVOLUTION, NOT KO (measured: Ascension read rec_ko on 176/176 uses).
        # An evolve-attack replaces the attacker's serial; the stack survives
        # with the old card in preEvolution. Match by pre-evo serial, fall back
        # to card id. HP deltas across forms are meaningless (maxHp changes),
        # so an evolved attacker reports no self-damage/heal; energy carries
        # over, so the discard diff stays valid against the evolved form.
        ai = 1 - def_idx
        p = st.players[ai]
        for pk in (list(p.active or []) + list(p.bench or [])):
            if pk is None:
                continue
            for c in (getattr(pk, "preEvolution", None) or []):
                if (getattr(c, "serial", None) == fx0["aser"]
                        or c.id == fx0["aid"]):
                    apk, evolved = pk, True
                    break
            if evolved:
                break
    if apk is None and def_idx is not None:
        # SELF-BOUNCE, NOT KO (Meowth ex / Tuck Tail returns itself to hand;
        # read rec_ko lb 160). Serial gone but the card sits in the acting
        # hand -> tempo cost, not damage. Not bulletproof (a second copy in
        # hand aliases), but the alternative records full HP as recoil.
        _hand = st.players[1 - def_idx].hand or []
        if any(getattr(c, "id", None) == fx0["aid"] for c in _hand):
            sdmg, sko, sheal, sen = 0, False, 0, None
            return {"self_dmg": sdmg, "self_ko": sko, "self_heal": sheal,
                    "self_en": sen, "ob": {}, "def_en": None, "gust": False}
    if apk is None:
        sdmg, sko, sheal, sen = fx0["ahp"], True, 0, None
    elif evolved:
        sdmg, sko, sheal = 0, False, 0
        sen = max(0, fx0["aen"] - _en_of(apk))
    else:
        hp = getattr(apk, "hp", 0) or 0
        sdmg, sko = max(0, fx0["ahp"] - hp), False
        sheal = max(0, hp - fx0["ahp"])
        sen = max(0, fx0["aen"] - _en_of(apk))
    ob = {}
    for ser, h0 in fx0["obench"].items():
        h = hp_of(st, ser)
        ob[ser] = (h0, True) if h is None else (max(0, h0 - h), False)
    dpk = _find(st, tser)
    den = None if dpk is None else max(0, fx0["den"] - _en_of(dpk))
    gust = False
    if dpk is not None and def_idx is not None:
        _act = st.players[def_idx].active
        _aser = _act[0].serial if (_act and _act[0] is not None) else None
        gust = _aser is not None and _aser != tser
    return {"self_dmg": sdmg, "self_ko": sko, "self_heal": sheal,
            "self_en": sen, "ob": ob, "def_en": den, "gust": gust}


def attacker_sig(pk):
    """Coarse state signature -- used ONLY to explain multi-valued keys."""
    en = len(getattr(pk, "energyCards", None) or [])
    to = tuple(sorted(t.id for t in (getattr(pk, "tools", None) or [])))
    return f"{en}|{','.join(map(str, to))}"


TABLE = {}
sigs = collections.defaultdict(set)
stats = collections.Counter()

# --- v86y FORMULA CONTEXT ----------------------------------------------------
# 19 attacks in the pool compute damage from a BOARD quantity ("20 more for each
# {L} Energy", "30 for each card in your opponent's hand", ...). The 3-tuple key
# collapses those into one wide [min..max] entry and the encoder can only emit
# the conservative floor. Instead of hand-authoring 19 formulas (the per-card
# trap this project already rejected once for ability gates), each UNCAPPED
# reading now records the visible board quantities it was measured under, and
# eff_formula_fit.py regresses damage = w0 + w1*x per key. The game's formulas
# are linear in one visible quantity, so a 1-feature fit recovers them exactly
# -- and coin-flip attacks simply fail the R^2 gate and keep today's floor.
# Every feature is visible to the acting player at decision time (hand COUNTS
# are public; only hand contents are hidden), so a fitted formula stays a pure
# function of the observation -- the parity property this file already keeps.
CTX_NAMES = ["att_energy", "def_energy", "both_energy", "my_hand", "opp_hand",
             "my_bench", "opp_bench", "both_bench", "def_counters",
             "att_counters", "my_bench_counters", "my_inplay", "opp_ex_inplay",
             "opp_prizes", "my_prizes", "my_total_energy"]
CTX_CAP = int(os.environ.get("CTX_CAP", 250))   # reservoir cap per key


def board_ctx(st, side, attacker, defender):
    me, opp = st.players[side], st.players[1 - side]
    def en(pk):
        return len(getattr(pk, "energyCards", None) or [])
    def ctr(pk):
        mhp = getattr(pk, "maxHp", 0) or 0
        hp = getattr(pk, "hp", 0) or 0
        return max(0, (mhp - hp) // 10)
    def inplay(ps):
        out = [ps.active[0]] if (ps.active and len(ps.active) > 0
                                 and ps.active[0] is not None) else []
        return out + [p for p in (ps.bench or []) if p is not None]
    mine, theirs = inplay(me), inplay(opp)
    return [en(attacker), en(defender), en(attacker) + en(defender),
            int(me.handCount), int(opp.handCount),
            len(me.bench or []), len(opp.bench or []),
            len(me.bench or []) + len(opp.bench or []),
            ctr(defender), ctr(attacker),
            sum(ctr(p) for p in (me.bench or []) if p is not None),
            len(mine),
            sum(1 for p in theirs if CARDS[p.id].ex),
            len(opp.prize), len(me.prize),
            sum(en(p) for p in mine)]

# MERGE + INCREMENTAL CHECKPOINT. The first deep run was killed at deck 50/70
# after 206s and lost every reading, because the table was only written at the
# end. Now: MERGE=1 folds this run into whatever is already on disk, and the
# file is rewritten after EVERY deck, so a kill costs at most one deck and
# coverage accumulates across runs instead of restarting from zero.
MERGE = os.environ.get("MERGE", "1") != "0"


def merge_entry(dst, src):
    dst["n"] += src["n"]
    dst["n_unc"] = dst.get("n_unc", 0) + src.get("n_unc", 0)
    dst["min"] = min(dst["min"], src["min"])
    dst["max"] = max(dst["max"], src["max"])
    dst["hp_min"] = min(dst["hp_min"], src["hp_min"])
    for a, b, f in (("min_unc", "min_unc", min), ("max_unc", "max_unc", max)):
        if src.get(b) is not None:
            dst[a] = src[b] if dst.get(a) is None else f(dst[a], src[b])
    dst["capped"] = dst["n_unc"] == 0
    # v86y2/b fields -- counts sum, maxes max, absent-in-either tolerated
    for f in ("n_bch", "bch_nz", "bch_ko",
              "n_fx", "rec_ko", "gust_n", "ob_ko"):
        if src.get(f):
            dst[f] = dst.get(f, 0) + src[f]
    for f in ("bch_max", "bch_lb", "rec_max", "rec_lb", "heal_max",
              "sen_max", "den_max", "ob_max", "ob_lb"):
        if src.get(f) is not None:
            dst[f] = src[f] if dst.get(f) is None else max(dst[f], src[f])
    return dst


def flush(path):
    """Atomic rewrite: temp file then replace, so a kill mid-write cannot leave
    a truncated table where a valid one used to be."""
    multi = [k for k, v in TABLE.items()
             if v["min_unc"] is not None and v["min_unc"] != v["max_unc"]]
    null = [k for k, v in TABLE.items() if v["base"] > 0 and v["max"] == 0]
    meta = {"_meta": {"learner": LEARNER, "games_per": NG, "seed": SEED,
                      "keys": len(TABLE), "recorded": stats["recorded"],
                      "unresolved": stats["unresolved"],
                      "multivalued": len(multi), "nullified": len(null),
                      "not_own_attack": stats["not_own_attack"],
                      "runs_merged": stats["runs_merged"] + 1,
                      "ctx_names": CTX_NAMES, "ctx_cap": CTX_CAP}}
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump({**meta, **TABLE}, f, indent=0)
    os.replace(tmp, path)


if MERGE and os.path.exists(OUT):
    _prev = json.load(open(OUT, encoding="utf-8"))
    _pm = _prev.pop("_meta", {})
    TABLE.update(_prev)
    stats["runs_merged"] = int(_pm.get("runs_merged", 1))
    print(f"merged {len(TABLE)} existing keys from {OUT} "
          f"({stats['runs_merged']} prior run(s))", flush=True)


# --- v86y2 ABILITY-DAMAGE TABLE ---------------------------------------------
# Separate file on purpose: eff_damage.load() parses effective_damage.json keys
# as attacker:attack:defender triples, and a foreign key shape there would be
# the silent-schema-drift class of bug. ability_damage.json has its own loader
# whenever the encoder grows a slot for it; until then it is pure data.
ABL_OUT = os.environ.get("ABL_OUT", "ability_damage.json")
ABILITY = {}
# Kill switch: V86Y2=0 restores the pre-extension harvester EXACTLY (attack
# gate only, no bench watch, no ability probes) -- kept because the extra
# search branches advance the engine's internal RNG, so the two versions play
# DIFFERENT games from the same seed; this flag is what makes an equivalence
# check possible at all.
V86Y2 = os.environ.get("V86Y2", "1") != "0"

if MERGE and os.path.exists(ABL_OUT):
    _aprev = json.load(open(ABL_OUT, encoding="utf-8"))
    _aprev.pop("_meta", None)
    ABILITY.update(_aprev)
    print(f"merged {len(ABILITY)} existing ability keys from {ABL_OUT}",
          flush=True)


def _opt_owner(o, opt, side):
    """Resolve an ABILITY option to the card that owns it, via the option's
    (area, index) -- the same resolution get_card() does in the crossplay
    module. Board Pokemon and hand cards both carry .id."""
    ps = o.current.players[side]
    try:
        a, idx = opt.area, int(opt.index)
        if a == AreaType.ACTIVE:
            return ps.active[idx]
        if a == AreaType.BENCH:
            return ps.bench[idx]
        if a == AreaType.HAND:
            return ps.hand[idx]
    except Exception:
        return None
    return None


def record_ability(owner, hits):
    """hits: {enemy_serial: (dmg, koed)}. koed readings are LOWER BOUNDS (the
    Pokemon left the board, so the delta is clipped at its remaining HP) and
    are kept out of emax exactly the way capped attack readings are kept out
    of min_unc/max_unc."""
    k = str(owner.id)
    e = ABILITY.get(k)
    if e is None:
        e = ABILITY[k] = {"name": CARDS[owner.id].name, "n": 0, "nz": 0,
                          "emax": 0, "emax_lb": 0, "ko": 0, "tot_max": 0}
    unc = [d for d, koed in hits.values() if not koed and d > 0]
    lb = [d for d, koed in hits.values() if koed]
    e["n"] += 1
    e["nz"] += 1 if (unc or lb) else 0
    if unc:
        e["emax"] = max(e["emax"], max(unc))
    if lb:
        e["emax_lb"] = max(e["emax_lb"], max(lb))
    e["ko"] += 1 if lb else 0
    e["tot_max"] = max(e["tot_max"], sum(d for d, _ in hits.values()))


def flush_abl(path):
    meta = {"_meta": {"learner": LEARNER, "keys": len(ABILITY),
                      "recorded": stats["abl_recorded"],
                      "unresolved": stats["abl_unresolved"],
                      "no_owner": stats["abl_noowner"],
                      "note": "enemy-board damage per ability use; emax is the"
                              " max single-target UNCAPPED reading, emax_lb the"
                              " max lower bound from a KO'd target"}}
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump({**meta, **ABILITY}, f, indent=0)
    os.replace(tmp, path)


def record(attacker, aid, defender, dmg, hp0, capped, bg=0, ctx=None,
           bench=None, fx=None):
    base = ATKS[aid].damage if isinstance(ATKS[aid].damage, (int, float)) else 0
    base = base or 0
    k = f"{attacker.id}:{aid}:{defender.id}"
    e = TABLE.get(k)
    if e is not None and "n_unc" not in e:      # entry from an older schema
        e["n_unc"] = 0 if e.get("capped", True) else e.get("n", 0)
        e.setdefault("min_unc", None); e.setdefault("max_unc", None)
    if e is None:
        e = TABLE[k] = {"base": base, "n": 0, "n_unc": 0, "n_bg0": 0,
                        "min": dmg, "max": dmg,
                        "min_unc": None, "max_unc": None, "hp_min": hp0,
                        "ex": bool(CARDS[attacker.id].ex),
                        "atk_name": ATKS[aid].name,
                        "attacker": CARDS[attacker.id].name,
                        "defender": CARDS[defender.id].name}
    e["n"] += 1
    # Readings taken with a ZERO background are the only clean evidence for a
    # nullification claim. Measured why: Froslass's Checkup counter hits every
    # Pokemon with an Ability in BOTH the attack branch and the baseline branch,
    # and when the two entangle, raw-bg collapses to 0 and invents a wall --
    # Binacle/Scratch reads 0 vs Munkidori (n=31) while doing a clean 30 to five
    # other defenders. A zero measured against bg=0 has no such failure mode.
    e["n_bg0"] = e.get("n_bg0", 0) + (1 if not bg else 0)
    e["min"] = min(e["min"], dmg)
    e["max"] = max(e["max"], dmg)
    e["hp_min"] = min(e["hp_min"], hp0)
    # CAPPED READINGS ARE LOWER BOUNDS and must be kept out of the conservative
    # estimate. A 180-damage attack into a target sitting at 10 HP reads as 10;
    # letting that into `min` drags the whole key down to 10 and makes a real
    # lethal look survivable. Uncapped readings are tracked separately and are
    # the only ones the encoder is allowed to reason about quantitatively.
    if not capped:
        e["n_unc"] += 1
        e["min_unc"] = dmg if e["min_unc"] is None else min(e["min_unc"], dmg)
        e["max_unc"] = dmg if e["max_unc"] is None else max(e["max_unc"], dmg)
    e["capped"] = e["n_unc"] == 0
    # v86y: context rows for the formula fit -- UNCAPPED readings only (a capped
    # reading is a lower bound; feeding it to a regression drags the fitted
    # slope down exactly the way capped readings used to poison `min`).
    # Reservoir-sampled against a dedicated counter so hot keys stay bounded
    # and every reading has equal probability of surviving.
    if ctx is not None and not capped:
        e["ctx_seen"] = e.get("ctx_seen", 0) + 1
        lst = e.setdefault("ctx", [])
        if len(lst) < CTX_CAP:
            lst.append([dmg] + ctx)
        else:
            j = random.randrange(e["ctx_seen"])
            if j < CTX_CAP:
                lst[j] = [dmg] + ctx
    # v86y2: bench-snipe summary for this reading. bch_max only ever takes
    # uncapped single-target values; a KO'd bench target is a lower bound and
    # lands in bch_lb -- same discipline as min_unc/max_unc on the Active.
    if bench is not None:
        e["n_bch"] = e.get("n_bch", 0) + bench["obs"]
        e["bch_nz"] = e.get("bch_nz", 0) + (1 if bench["nz"] else 0)
        if bench["max_unc"] is not None:
            e["bch_max"] = max(e.get("bch_max") or 0, bench["max_unc"])
        if bench["max_lb"] is not None:
            e["bch_lb"] = max(e.get("bch_lb") or 0, bench["max_lb"])
        e["bch_ko"] = e.get("bch_ko", 0) + (1 if bench["ko"] else 0)
    # v86y2b: side-effect aggregates. Max-style like the bench fields; recoil
    # that KO'd the attacker is a lower bound (rec_lb), never rec_max.
    if fx is not None:
        e["n_fx"] = e.get("n_fx", 0) + 1
        if fx["rec_ko"]:
            e["rec_ko"] = e.get("rec_ko", 0) + 1
            if fx["rec"]:
                e["rec_lb"] = max(e.get("rec_lb") or 0, fx["rec"])
        elif fx["rec"]:
            e["rec_max"] = max(e.get("rec_max") or 0, fx["rec"])
        if fx["heal"]:
            e["heal_max"] = max(e.get("heal_max") or 0, fx["heal"])
        if fx["sen"]:
            e["sen_max"] = max(e.get("sen_max") or 0, fx["sen"])
        if fx["den"]:
            e["den_max"] = max(e.get("den_max") or 0, fx["den"])
        if fx["gust"]:
            e["gust_n"] = e.get("gust_n", 0) + 1
        if fx["ob_unc"] is not None:
            e["ob_max"] = max(e.get("ob_max") or 0, fx["ob_unc"])
        if fx["ob_lb"] is not None:
            e["ob_lb"] = max(e.get("ob_lb") or 0, fx["ob_lb"])
        if fx["ob_ko"]:
            e["ob_ko"] = e.get("ob_ko", 0) + 1
    sigs[k].add(attacker_sig(attacker))


def _resolve(root_id, opt_idx, tser, hp0, watch=None, def_idx=None, fx0=None):
    """Step ONE option from the root and follow the chain until the target's HP
    moves. -> (delta, capped, bench_hits).

    The Active reading keeps its ORIGINAL first-HP-change semantics -- `delta`
    is frozen the moment the target's HP first moves, and the watch=None
    control flow is line-identical to the pre-v86y2 code (same 10-step cap,
    same follow-up picks, same settled logic). NOTE a run-level regression
    against the old file is impossible: the ENGINE seeds its own RNG for
    shuffles/coin flips, so two same-seed runs play different games -- measured
    old-vs-old before concluding this. What changed: with a
    `watch` map ({defender bench serial: hp0}), the chain is driven on to
    completion after that (a snipe rider's target is picked by a FOLLOW-UP
    prompt, so bench damage can land after the Active's HP has already moved)
    and the watched serials are diffed at the settled state. bench_hits is
    {serial: (dmg, koed)} or None; koed means the Pokemon left the board, so
    the delta is a lower bound clipped at its remaining HP.

    PROMOTION FREEZE (measured bug, probe_dipplin.py): when the attack KOs the
    Active, the chain's settle point lies BEYOND the defender's promotion --
    and the promoted Pokemon's serial is still in the bench watch, so any
    damage it then takes as the NEW ACTIVE was misattributed as bench damage
    (Dipplin "bench 140" = a promoted Pokemon eating a follow-on hit). Real
    snipe riders resolve BEFORE any promotion prompt, so the bench window ends
    the moment players[def_idx]'s Active serial is something other than tser:
    diff there, where the promoted Pokemon's HP is still untouched."""
    try:
        s = search_step(root_id, [opt_idx])
    except Exception:
        stats["branch_err"] += 1
        return None, False, None, None
    steps, settled = 1, False
    delta, capped, seen = None, False, False
    drive_full = bool(watch) or bool(fx0)
    limit = 12 if drive_full else 10   # bare call reproduces the old cap
    while s.observation.current.result < 0 and steps < limit:
        cur = s.observation.current
        h = hp_of(cur, tser)
        if not seen:
            if h is None:                       # left the board -> KO
                delta, capped, seen = hp0, True, True
            elif h != hp0:
                delta, capped, seen = hp0 - h, (h == 0), True
        if seen and not drive_full:
            break                               # pre-v86y2 behaviour exactly
        if drive_full and def_idx is not None:
            _act = cur.players[def_idx].active
            _aser = (_act[0].serial if (_act and _act[0] is not None) else None)
            if _aser is not None and _aser != tser:
                break                # promotion/gust: observation window ends
        sel = s.observation.select
        if sel is None or int(sel.context) == int(SelectContext.MAIN):
            settled = True
            break
        k = len(sel.option)
        mx = min(int(sel.maxCount), k)
        mn = getattr(sel, "minCount", None)
        mn = mx if mn is None else max(0, min(int(mn), mx))
        try:
            s = search_step(s.searchId, list(range(mn)) if mn else ([0] if mx else []))
        except Exception:
            break
        steps += 1
    settled = settled or s.observation.current.result >= 0
    # `settled` distinguishes "the chain finished and the target's HP never
    # moved" (a REAL zero -- prevention, or a damageless attack) from "ran out
    # of steps / errored" (genuinely unknown). Without it a nullified attack is
    # indistinguishable from a failed probe and the nullified reading -- the
    # whole point of this table -- is silently dropped.
    if not seen:
        if not settled:
            return None, False, None, None
        delta, capped = 0, False
    hits, fx = None, None
    st = s.observation.current
    if watch:
        hits = {}
        for ser, h0 in watch.items():
            h = hp_of(st, ser)
            hits[ser] = (h0, True) if h is None else (max(0, h0 - h), False)
    if fx0:
        fx = _diff_fx(st, fx0, def_idx, tser)
    return delta, capped, hits, fx


def _resolve_ability(root_id, opt_idx, watch, def_idx=None, aser0=None):
    """Branch an ABILITY option and drive its chain to COMPLETION, taking the
    MAXIMUM allowed at every follow-up -- the threat view: what is the most
    this ability can do (the decoder's lookahead makes the same choice for
    gain-contexts). Returns {enemy_serial: (dmg, koed)} or None if the chain
    never settled. No background subtraction: abilities resolve inside the
    turn, so Checkup never fires in the branch. Same promotion freeze as
    _resolve: a KO-capable ability (Dusknoir) forces a promotion, and the
    watch must not observe anything past it."""
    try:
        s = search_step(root_id, [opt_idx])
    except Exception:
        stats["branch_err"] += 1
        return None
    steps, settled = 1, False
    while s.observation.current.result < 0 and steps < 12:
        if def_idx is not None and aser0 is not None:
            _act = s.observation.current.players[def_idx].active
            _aser = (_act[0].serial if (_act and _act[0] is not None) else None)
            if _aser is not None and _aser != aser0:
                settled = True
                break                           # promotion: window ends
        sel = s.observation.select
        if sel is None or int(sel.context) == int(SelectContext.MAIN):
            settled = True
            break
        opts = sel.option or []
        k = len(opts)
        mx = min(int(sel.maxCount), k)
        # COUNT PROMPTS are single-pick with the quantity in the option VALUES
        # (maxCount=1, options [1,2,3]) -- range(mx) takes the FIRST = smallest
        # number, which is how Munkidori harvested as 10 when Adrena-Brain
        # moves 30. Same fix as the trainer's _la_followup: choose the largest
        # NUMBER by value. That is the threat view this driver exists for.
        if opts and all(o.type == OptionType.NUMBER for o in opts):
            pick = [max(range(k), key=lambda i: (opts[i].number or 0))]
        else:
            pick = list(range(mx)) if mx else []
        try:
            s = search_step(s.searchId, pick)
        except Exception:
            break
        steps += 1
    if not (settled or s.observation.current.result >= 0):
        return None
    st = s.observation.current
    return {ser: ((h0, True) if (h := hp_of(st, ser)) is None
                 else (max(0, h0 - h), False))
            for ser, h0 in watch.items()}


def harvest_decision(o, side, mydeck, oppdeck, atk_idx, abl_idx=()):
    st = o.current
    me, opp = st.players[side], st.players[1 - side]
    if not (me.active and me.active[0] and opp.active and opp.active[0]):
        return
    attacker, defender = me.active[0], opp.active[0]
    tser = defender.serial
    hp0 = hp_of(st, tser)
    if hp0 is None:
        return
    # v86y2: watched serials. bench0 = the defender's bench (snipe riders);
    # enemy0 = their whole board (ability damage can land anywhere).
    bench0 = {} if not V86Y2 else {
        pk.serial: (getattr(pk, "hp", 0) or 0)
        for pk in (opp.bench or [])
        if pk is not None and getattr(pk, "serial", None) is not None}
    enemy0 = dict(bench0)
    enemy0[tser] = hp0
    # v86y2b: side-effect snapshot (attacker seat + defender energy)
    fx0 = None
    if V86Y2:
        fx0 = {"aser": attacker.serial, "aid": attacker.id,
               "ahp": getattr(attacker, "hp", 0) or 0,
               "aen": _en_of(attacker),
               "obench": {pk.serial: (getattr(pk, "hp", 0) or 0)
                          for pk in (me.bench or [])
                          if pk is not None
                          and getattr(pk, "serial", None) is not None},
               "den": _en_of(defender)}
    ctx = board_ctx(st, side, attacker, defender)   # v86y: one per decision
    d = determinize(o, side, mydeck, oppdeck)
    root = search_begin(o, *d)
    try:
        # BASELINE. Attacking passes the turn, so Pokemon Checkup fires before
        # the next observation -- Froslass's counters land on the target and
        # read as attack damage. Measured: Shadow Bullet into Crustle harvested
        # as 0..10 when the true attack damage is 0. Checkup is identical across
        # every branch from this root, so ending the turn WITHOUT attacking
        # isolates it, and attack damage = raw - background. Done by subtraction
        # rather than by parsing obs.logs on purpose: TurnMemory's docstring
        # records that log field names go stale silently (LogType 8 carries
        # serialActive/serialBench, not serial -- 68/68 missed, no error).
        bg, bg_bench, bfx = 0, {}, None
        if atk_idx:
            end_idx = [i for i, op in enumerate(o.select.option)
                       if op.type == OptionType.END]
            if end_idx:
                b, _, bh, bfx = _resolve(root.searchId, end_idx[0], tser, hp0,
                                         bench0 or None, def_idx=1 - side,
                                         fx0=fx0)
                if b is not None:
                    bg = b
                    stats["baseline_ok"] += 1
                    if b:
                        stats["baseline_nonzero"] += 1
                    # per-serial bench background (Checkup hits bench too). A
                    # bench Pokemon KO'd by the BASELINE is left at bg 0 -- the
                    # attack branch then reports the same KO as its own lower
                    # bound, which lands in bch_lb, never in bch_max.
                    if bh:
                        bg_bench = {ser: dv for ser, (dv, koed) in bh.items()
                                    if not koed}
            else:
                stats["baseline_missing"] += 1
        own = set(int(a) for a in (CARDS[attacker.id].attacks or []))
        for i in atk_idx:
            aid = o.select.option[i].attackId
            if aid is None or aid not in ATKS:
                continue
            # INTEGRITY GATE. OptionType.ATTACK also appears under prompts that
            # are not "use this attack" -- SelectContext.DISABLE_ATTACK offers
            # the OPPONENT's attacks. Without this the harvest credited Team
            # Rocket's Murkrow with Shadow Bullet, Mind Bend and Frost Smash,
            # none of which it has. Only attacks the acting Pokemon actually
            # owns are recorded.
            if int(aid) not in own:
                stats["not_own_attack"] += 1
                continue
            raw, capped, bh, afx = _resolve(root.searchId, i, tser, hp0,
                                            bench0 or None, def_idx=1 - side,
                                            fx0=fx0)
            if raw is None:
                stats["unresolved"] += 1
            else:
                dmg = max(0, raw - bg)      # strip the Checkup background
                if raw != dmg:
                    stats["decontaminated"] += 1
                bsum = None
                if bench0:
                    vals_unc, vals_lb, ko_any = [], [], False
                    for ser, (bd, koed) in (bh or {}).items():
                        net = max(0, bd - bg_bench.get(ser, 0))
                        if koed:
                            ko_any = True
                            vals_lb.append(net)
                        elif net > 0:
                            vals_unc.append(net)
                    bsum = {"obs": 1, "nz": bool(vals_unc or vals_lb),
                            "max_unc": max(vals_unc) if vals_unc else None,
                            "max_lb": max(vals_lb) if vals_lb else None,
                            "ko": ko_any}
                # v86y2b: net the side-effects against the END baseline, the
                # same subtraction that isolates Checkup from attack damage.
                fxs = None
                if afx is not None:
                    _b = bfx or {}
                    rec = max(0, afx["self_dmg"] - (_b.get("self_dmg") or 0))
                    heal = max(0, afx["self_heal"] - (_b.get("self_heal") or 0))
                    sen = None
                    if afx["self_en"] is not None:
                        sen = max(0, afx["self_en"] - (_b.get("self_en") or 0))
                    den = None
                    if afx["def_en"] is not None:
                        den = max(0, afx["def_en"] - (_b.get("def_en") or 0))
                    ob_bg = {ser: dv for ser, (dv, koed)
                             in (_b.get("ob") or {}).items() if not koed}
                    o_unc, o_lb, o_ko = [], [], False
                    for ser, (od, koed) in afx["ob"].items():
                        net = max(0, od - ob_bg.get(ser, 0))
                        if koed:
                            o_ko = True
                            o_lb.append(net)
                        elif net > 0:
                            o_unc.append(net)
                    fxs = {"rec": rec, "rec_ko": afx["self_ko"], "heal": heal,
                           "sen": sen, "den": den, "gust": afx["gust"],
                           "ob_unc": max(o_unc) if o_unc else None,
                           "ob_lb": max(o_lb) if o_lb else None, "ob_ko": o_ko}
                record(attacker, aid, defender, dmg, hp0, capped, bg, ctx,
                       bsum, fxs)
                stats["recorded"] += 1
        # v86y2: ability probes share the root -- no baseline needed (abilities
        # never pass the turn, so Checkup cannot contaminate the branch).
        for i in abl_idx:
            owner = _opt_owner(o, o.select.option[i], side)
            if owner is None or getattr(owner, "id", None) is None:
                stats["abl_noowner"] += 1
                continue
            hits = _resolve_ability(root.searchId, i, enemy0,
                                    def_idx=1 - side, aser0=tser)
            if hits is None:
                stats["abl_unresolved"] += 1
            else:
                record_ability(owner, hits)
                stats["abl_recorded"] += 1
    finally:
        search_end()


t0 = time.time()
for oi, slug in enumerate(OPPS):
    opp_deck = list(DECK_TABLE[slug])
    for g in range(NG):
        obs, start = battle_start(ME, opp_deck)
        if start.errorPlayer >= 0:
            battle_finish()
            continue
        n = 0
        while (obs["current"]["result"] < 0
               and obs["current"]["turn"] <= MAX_TURNS and n < 300):
            o = to_observation_class(obs)
            sel = o.select
            side = o.current.yourIndex
            atk = [i for i, op in enumerate(sel.option)
                   if op.type == OptionType.ATTACK]
            abl = ([i for i, op in enumerate(sel.option)
                    if op.type == OptionType.ABILITY] if V86Y2 else [])
            if (atk or abl) and obs.get("search_begin_input") is not None:
                try:
                    harvest_decision(o, side, ME if side == 0 else opp_deck,
                                     opp_deck if side == 0 else ME, atk, abl)
                except Exception:
                    stats["begin_err"] += 1
                    try: search_end()
                    except Exception: pass
            k = len(sel.option)
            mx = min(int(sel.maxCount), k)
            mn = getattr(sel, "minCount", None)
            mn = mx if mn is None else max(0, min(int(mn), mx))
            sz = random.randint(mn, mx) if mx >= mn else 0
            obs = battle_select(random.sample(range(k), sz) if sz else [])
            n += 1
        battle_finish()
    flush(OUT)          # checkpoint: a kill now costs at most this one deck
    flush_abl(ABL_OUT)
    print(f"[{oi+1}/{len(OPPS)}] {slug:26s} keys={len(TABLE):5d} "
          f"recorded={stats['recorded']:6d} abl={stats['abl_recorded']:5d} "
          f"({time.time()-t0:.0f}s)", flush=True)

multi = [k for k, v in TABLE.items()
         if v["min_unc"] is not None and v["min_unc"] != v["max_unc"]]
capped = [k for k, v in TABLE.items() if v["capped"]]
null = [k for k, v in TABLE.items() if v["base"] > 0 and v["max"] == 0]
lbonly = [k for k, v in TABLE.items() if v["n_unc"] == 0]
flush(OUT)
flush_abl(ABL_OUT)

print()
print(f"wrote {OUT}")
print(f"  distinct (attacker,attack,defender) keys : {len(TABLE)}")
print(f"  readings recorded / unresolved           : {stats['recorded']} / {stats['unresolved']}")
print(f"  NULLIFIED keys (base>0, always dealt 0)  : {len(null)}")
print(f"  keys that are LOWER BOUNDS only (capped) : {len(capped)} "
      f"({100.0*len(capped)/max(len(TABLE),1):.1f}%)")
print(f"  LOWER-BOUND-ONLY keys (never uncapped)   : {len(lbonly)} "
      f"({100.0*len(lbonly)/max(len(TABLE),1):.1f}%)")
print(f"  attack options rejected (not own attack) : {stats['not_own_attack']}")
print(f"  MULTI-VALUED among UNCAPPED readings     : {len(multi)} "
      f"({100.0*len(multi)/max(len(TABLE),1):.1f}%)")
for k in multi[:8]:
    v = TABLE[k]
    print(f"     {v['attacker']} / {v['atk_name']} vs {v['defender']}: "
          f"{v['min_unc']}..{v['max_unc']} (uncapped, n={v['n_unc']})  "
          f"attacker states seen={len(sigs[k])}")
for k in null[:10]:
    v = TABLE[k]
    print(f"  NULLIFIED: {v['attacker']} (ex={v['ex']}) / {v['atk_name']} "
          f"vs {v['defender']}: base {v['base']} -> 0  (n={v['n']})")

# --- v86y2 summaries --------------------------------------------------------
snipe = sorted(((k, v) for k, v in TABLE.items() if v.get("bch_max")),
               key=lambda kv: -kv[1]["bch_max"])
print()
print(f"wrote {ABL_OUT}")
print(f"  BENCH-SNIPE keys (uncapped bench dmg > 0) : {len(snipe)}")
for k, v in snipe[:10]:
    print(f"     {v['attacker']} / {v['atk_name']} vs {v['defender']}: "
          f"bench {v['bch_max']}"
          f"{' (+KO lb ' + str(v['bch_lb']) + ')' if v.get('bch_lb') else ''}"
          f"  nz {v['bch_nz']}/{v.get('n_bch', 0)}")
adm = sorted(ABILITY.items(),
             key=lambda kv: -(max(kv[1]["emax"], kv[1]["emax_lb"])))
alive = [kv for kv in adm if kv[1]["nz"]]
print(f"  ability keys / with enemy damage          : {len(ABILITY)} / {len(alive)}")
for k, v in alive[:10]:
    print(f"     {v['name']:28s} emax {v['emax']:3d}  lb {v['emax_lb']:3d}  "
          f"ko {v['ko']:3d}  nz {v['nz']}/{v['n']}  tot_max {v['tot_max']}")


def _top(field, n=6):
    rows = sorted(((k, v) for k, v in TABLE.items() if v.get(field)),
                  key=lambda kv: -kv[1][field])[:n]
    return [f"{v['attacker']} / {v['atk_name']} vs {v['defender']}: "
            f"{v[field]}" for _k, v in rows]

print()
print("v86y2b SIDE-EFFECT / RIDER summary")
for field, label in (("rec_max", "RECOIL (self dmg, uncapped)"),
                     ("rec_lb", "SELF-KO recoil (lower bound)"),
                     ("sen_max", "SELF energy discarded"),
                     ("den_max", "DEFENDER energy stripped"),
                     ("heal_max", "self HEAL / drain"),
                     ("ob_max", "OWN-bench splash")):
    rows = _top(field)
    print(f"  {label}: {len([1 for v in TABLE.values() if v.get(field)])} keys")
    for r in rows[:4]:
        print(f"     {r}")
gusts = sorted(((k, v) for k, v in TABLE.items() if v.get("gust_n")),
               key=lambda kv: -kv[1]["gust_n"])
print(f"  GUST attacks (forced switch, no KO): {len(gusts)} keys")
for _k, v in gusts[:4]:
    print(f"     {v['attacker']} / {v['atk_name']} vs {v['defender']}: "
          f"{v['gust_n']}/{v.get('n_fx', 0)}")
