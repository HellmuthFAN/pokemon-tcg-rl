"""Fit per-key damage formulas from harvested context readings.

For every table key with enough UNCAPPED context rows and real damage spread,
try a 1-feature linear fit  damage ~ w0 + w1 * feature  for each visible board
feature, score on a held-out split, and keep the best feature ONLY if it clears
the R^2 gate. Output: eff_formulas.json.

Why 1-feature linear: every formula attack in this pool is literally
"N damage for each X" -- linear in one visible quantity. Anything that is NOT
(coin flips, prize gates, choice-dependent discards) fails the gate and keeps
today's conservative floor. The gate IS the honesty rule: the fitter must know
which formulas it recovered and say so, per key, in the report.

    python eff_formula_fit.py            # fit + report
    R2_MIN=0.8 N_MIN=30 python eff_formula_fit.py
"""
import os, sys, json, random

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
sys.path.insert(0, HERE)

import numpy as np
from cg.api import all_card_data

_CARDS = {c.cardId: c for c in all_card_data()}

SRC = os.environ.get("EFF_DAMAGE_PATH", os.path.join(HERE, "effective_damage.json"))
OUT = os.environ.get("OUT", os.path.join(HERE, "eff_formulas.json"))
R2_MIN = float(os.environ.get("R2_MIN", 0.70))   # holdout R^2 gate
N_MIN = int(os.environ.get("N_MIN", 25))         # min ctx rows to attempt a fit
SPREAD_MIN = int(os.environ.get("SPREAD_MIN", 20))
# Minimum |slope| in damage units per feature unit. Formulas in this pool run
# 10..70 per unit; a near-flat key with correlated noise can clear R^2 with a
# negligible slope (measured: Shadow Bullet, flat 180, "fit" as -0.7 per
# att_counter at R^2 0.83). A fit whose slope changes nothing is not a formula.
W1_MIN = float(os.environ.get("W1_MIN", 5.0))
random.seed(7)

raw = json.load(open(SRC, encoding="utf-8"))
meta = raw.pop("_meta", {})
NAMES = meta.get("ctx_names")
assert NAMES, "table has no ctx_names -- run the context-recording harvester first"

fits, rejected, skipped = {}, [], 0
for k, v in raw.items():
    ctx = v.get("ctx") or []
    if len(ctx) < N_MIN:
        skipped += 1
        continue
    A = np.asarray(ctx, dtype=np.float64)
    y, X = A[:, 0], A[:, 1:]
    if y.max() - y.min() < SPREAD_MIN:
        continue                                   # flat key: floor is already right
    # held-out split, seeded -- a fit judged on its own training rows would
    # accept noise
    idx = list(range(len(y)))
    random.shuffle(idx)
    cut = max(8, int(len(idx) * 0.3))
    te, tr = idx[:cut], idx[cut:]
    best = None
    for f in range(X.shape[1]):
        xtr, xte = X[tr, f], X[te, f]
        if xtr.std() < 1e-9:
            continue                               # feature constant in sample
        w1, w0 = np.polyfit(xtr, y[tr], 1)
        pred = w0 + w1 * xte
        ss_tot = ((y[te] - y[te].mean()) ** 2).sum()
        if ss_tot < 1e-9:
            continue
        r2 = 1.0 - ((y[te] - pred) ** 2).sum() / ss_tot
        if best is None or r2 > best[0]:
            best = (r2, f, float(w0), float(w1))
    if best is None:
        rejected.append((k, v, 0.0, None)); continue
    r2, f, w0, w1 = best
    if r2 >= R2_MIN and abs(w1) >= W1_MIN:
        fits[k] = {"feature": NAMES[f], "feat_idx": f, "w0": round(w0, 3),
                   "w1": round(w1, 3), "r2_holdout": round(r2, 4),
                   "n_ctx": len(ctx),
                   "clamp_lo": v.get("min_unc"), "clamp_hi": v.get("max_unc"),
                   "attacker": v["attacker"], "atk_name": v["atk_name"],
                   "defender": v["defender"]}
    else:
        rejected.append((k, v, r2, NAMES[f]))

# --- v86y GENERALIZED per-attack fits ----------------------------------------
# A formula is a property of the ATTACK, not the pairing: 20 x hand is 20 x hand
# against every defender, and weakness just doubles it (measured twice -- Rocket
# Rush 30->60 and Do the Wave 20->40.5 against the weak defender). So pool the
# context rows across NEUTRAL defenders only (weakness/resistance/walls would
# corrupt a slope meant to transfer), fit once per attack, and let predict()
# re-apply the x2 analytically. This is what covers a defender the harvest never
# saw with this attacker. Requires rows from >= 2 distinct defenders -- a
# one-defender "generalization" is just the per-key fit wearing a bigger name.
pooled = {}
for k, v in raw.items():
    ctx = v.get("ctx") or []
    if not ctx:
        continue
    a, atk, dfd = (int(x) for x in k.split(":"))
    ca, cd = _CARDS.get(a), _CARDS.get(dfd)
    if ca is None or cd is None:
        continue
    def _same(x, y):
        try:
            return x is not None and y is not None and int(x) == int(y)
        except (TypeError, ValueError):
            return False
    if _same(cd.weakness, ca.energyType) or _same(cd.resistance, ca.energyType):
        continue
    if v.get("base", 0) > 0 and v.get("max", 0) == 0:
        continue                                     # wall defender
    e = pooled.setdefault((a, atk), {"rows": [], "defs": set(),
                                     "who": (v["attacker"], v["atk_name"])})
    e["rows"] += ctx
    e["defs"].add(dfd)

gen = {}
for (a, atk), e in pooled.items():
    if len(e["defs"]) < 2 or len(e["rows"]) < N_MIN:
        continue
    A = np.asarray(e["rows"], dtype=np.float64)
    y, X = A[:, 0], A[:, 1:]
    if y.max() - y.min() < SPREAD_MIN:
        continue
    idx = list(range(len(y)))
    random.shuffle(idx)
    cut = max(8, int(len(idx) * 0.3))
    te, tr = idx[:cut], idx[cut:]
    best = None
    for f in range(X.shape[1]):
        xtr, xte = X[tr, f], X[te, f]
        if xtr.std() < 1e-9:
            continue
        w1, w0 = np.polyfit(xtr, y[tr], 1)
        pred = w0 + w1 * xte
        ss_tot = ((y[te] - y[te].mean()) ** 2).sum()
        if ss_tot < 1e-9:
            continue
        r2 = 1.0 - ((y[te] - pred) ** 2).sum() / ss_tot
        if best is None or r2 > best[0]:
            best = (r2, f, float(w0), float(w1))
    if best and best[0] >= R2_MIN and abs(best[3]) >= W1_MIN:
        r2, f, w0, w1 = best
        gen[f"{a}:{atk}"] = {
            "feature": NAMES[f], "feat_idx": f, "w0": round(w0, 3),
            "w1": round(w1, 3), "r2_holdout": round(r2, 4),
            "n_ctx": len(e["rows"]), "n_defenders": len(e["defs"]),
            "clamp_lo": float(y.min()), "clamp_hi": float(y.max()),
            "attacker": e["who"][0], "atk_name": e["who"][1]}

json.dump({"_meta": {"src": SRC, "r2_min": R2_MIN, "n_min": N_MIN,
                     "ctx_names": NAMES, "fits": len(fits),
                     "general_fits": len(gen)},
           "_general": gen, **fits},
          open(OUT, "w", encoding="utf-8"), indent=1)

print(f"=== FORMULA FIT REPORT  (gate: holdout R^2 >= {R2_MIN}, n >= {N_MIN}) ===")
print(f"keys with enough ctx: {len(raw) - skipped} of {len(raw)} | "
      f"fits ACCEPTED: {len(fits)} | rejected: {len(rejected)}")
print()
print("--- accepted (formula RECOVERED from data, no card text read) ---")
by_atk = {}
for k, f in sorted(fits.items(), key=lambda kv: -kv[1]["r2_holdout"]):
    print(f"  {f['attacker']:<22} {f['atk_name']:<20} vs {f['defender']:<24} "
          f"= {f['w0']:+7.1f} {f['w1']:+6.1f} x {f['feature']:<16} "
          f"R2={f['r2_holdout']:.3f} n={f['n_ctx']}")
    by_atk.setdefault((f['attacker'], f['atk_name']), []).append(f)
print()
print("--- consistency across defenders (same attack should find the same slope) ---")
for (a, an), fl in by_atk.items():
    if len(fl) >= 2:
        sl = [f["w1"] for f in fl]
        ft = {f["feature"] for f in fl}
        print(f"  {a:<22} {an:<20} slopes {min(sl):+.1f}..{max(sl):+.1f} "
              f"feature(s) {sorted(ft)}")
print()
print(f"--- GENERALIZED per-attack fits (transfer to UNSEEN defenders) : {len(gen)} ---")
for k, f in sorted(gen.items(), key=lambda kv: -kv[1]["r2_holdout"]):
    print(f"  {f['attacker']:<22} {f['atk_name']:<20} "
          f"= {f['w0']:+7.1f} {f['w1']:+6.1f} x {f['feature']:<16} "
          f"R2={f['r2_holdout']:.3f} n={f['n_ctx']} defenders={f['n_defenders']}")
print()
print("--- rejected despite spread (coin flips / gates / choices -- floor stays) ---")
for k, v, r2, fname in sorted(rejected, key=lambda t: -(t[1].get('max_unc') or 0))[:10]:
    print(f"  {v['attacker']:<22} {v['atk_name']:<20} vs {v['defender']:<24} "
          f"unc[{v.get('min_unc')}..{v.get('max_unc')}] best R2={r2:.2f} ({fname})")
