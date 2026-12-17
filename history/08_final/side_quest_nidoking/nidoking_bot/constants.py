# -*- coding: utf-8 -*-
"""Structural constants -- NOT tunable, NOT part of the parameter registry.

Everything here is either printed on a card, defined by the rules, or fixed by the
turn-phase ordering measured in Phase 3. None of it has a magnitude a tuner could
move without changing what the bot IS rather than how strongly it prefers things.

structure.py imports this. structure.py must NEVER import params.py -- that
separation is acceptance criterion 1 and is checkable with one grep.
"""

# ---- mechanical, printed on cards ------------------------------------------
DAMAGE_PER_COUNTER = 10          # a damage counter is 10 HP, everywhere
ENERGY_FLOOR_ACTIVE = 3          # Tainted Horn costs {D}{D}* = 3 units
KINGLY_IMPACT_COST = 4           # {D}{D}{D}* = 4 units
POFFIN_HP_CAP = 70               # Buddy-Buddy Poffin: Basics with 70 HP or less
MOCHI_BONUS = 40                 # Binding Mochi: +40, ACTIVE TARGET ONLY (Phase 0 D4)
TAINTED_HORN_POISON_COUNTERS = 8  # "put 8 damage counters instead of 1"  (Phase 0 D3)
PERILOUS_JUNGLE_EXTRA_COUNTERS = 2   # on Poisoned NON-{D} Pokemon, both sides
STARTING_PRIZES = 6
SNEASEL_DAMAGE_PER_COUNTER = 20  # Strike the Sleeper: 20 dmg per counter on the target
RESISTANCE_REDUCTION = 30        # standard Resistance value in this era's card pool

# ---- turn-phase bands (strategy doc sec 18.3) -------------------------------
# Bands encode HARD SEQUENCING ONLY. Tunable scores move options within a band and
# can never cross one, so a band is a claim that one action type must ALWAYS precede
# another regardless of value. There are only two such claims in this game:
#
#     an attack ends the turn  ->  everything you meant to do must come first
#     ending the turn ends it  ->  it is last by definition
#
# Everything else -- abilities, evolutions, attachments, plays, retreats -- genuinely
# interleaves and must compete on VALUE, not on type.
#
# WHY THIS WAS WRONG BEFORE (fixed 2026-08-13 after the Grimmsnarl h2h returned 0/24):
# The first version gave each OptionType its own band, ordered by the Phase 3 measured
# mean ordinal position inside a turn (EVOLVE 3.59 < ABILITY 3.70 < ATTACH 3.87 <
# PLAY 4.27 < RETREAT 5.24 < ATTACK 6.08). That statistic is DESCRIPTIVE -- it says
# when actions tend to happen -- and turning it into a PRESCRIPTIVE hard priority is a
# category error. With ATTACH above PLAY, every Tool in hand outranked putting a
# Pokemon on the Bench, always. The bot spent turn 1 attaching Air Balloon and Binding
# Mochi to a lone Pecharunt, never benched anything, never evolved, and therefore never
# attacked: 0 attacks and 6 prizes remaining in every game.
#
# The measured ordering is still the right thing to REPRODUCE -- but it should emerge
# from the value scores (development is worth more early, attacking is worth more once
# the board is set), not be imposed as a lattice the scores cannot cross.
BAND_DEVELOP = 2      # ABILITY, EVOLVE, ATTACH, PLAY, RETREAT, DISCARD -- compete on value
BAND_ATTACK = 1
BAND_END = 0

# retained as aliases so any reference outside this file keeps working
BAND_EVOLVE = BAND_ABILITY = BAND_ATTACH = BAND_PLAY = BAND_REPOSITION = BAND_DEVELOP

BAND_WIDTH = 100000              # band b contributes b * BAND_WIDTH
LETHAL_SCORE = float('inf')      # sec 14.3 hard override -- never a weighted compare
PRUNED = float('-inf')           # a pruned option must never win, ever

# ---- energy typing ----------------------------------------------------------
# Confirmed empirically against cg.dll: Pokemon.energies is one entry per ENERGY
# UNIT. A Basic {D} Energy shows as [7]; Team Rocket's Energy shows as [11, 11]
# -- two units of TEAM_ROCKET, each payable as {P} or {D}.
E_COLORLESS = 0
E_PSYCHIC = 5
E_DARKNESS = 7
E_RAINBOW = 10
E_TEAM_ROCKET = 11

# what a unit of each type is allowed to pay for
_WILD = (E_RAINBOW,)
FLEXIBLE_UNITS = {
    E_TEAM_ROCKET: (E_PSYCHIC, E_DARKNESS),
    E_RAINBOW: None,                 # None == pays for anything
}
