# -*- coding: utf-8 -*-
"""THE PARAMETER REGISTRY -- every tunable in the bot, in one file.

Read this before tuning anything. Three facts about these numbers:

1. EVERY VALUE IS A HAND-SET INITIAL GUESS AWAITING TUNING. None is a measurement.
   The Nidoking deck appears in zero of the 195,409 Kaggle games analysed, so no
   weight here could have been fitted to data even in principle.

2. PROVENANCE says where the SHAPE came from, never the magnitude:
     [doc]   a stated rule in CONTEXT_nidoking_strategy.md fixes the shape
     [log]   a DECK-INDEPENDENT measurement informs the starting value
     [guess] no anchor at all -- these are the tuner's real search space
   45 tunables: 30 [doc], 4 [log], 11 [guess].  (kept in sync by nid_validate_bot.py)

3. structure.py MUST NOT IMPORT THIS FILE. Structural rules prune actions and must
   not be reachable by a tuner. That separation is acceptance criterion 1.

The bot is a TEACHER for behavioural cloning (Q6), so the job of these weights is to
induce a defensible PREFERENCE ORDERING over legal options -- that ordering is what
gets distilled into the network. A weight that produces a sane ranking beats a weight
that wins more games.
"""
from dataclasses import dataclass, fields


@dataclass(frozen=True)
class Param:
    name: str
    init: float
    lo: float
    hi: float
    prov: str      # 'doc' | 'log' | 'guess'
    group: str
    doc: str


REGISTRY = [
    # ---- A. target & prize value ------------------------------------------
    Param('W_PRIZE_PER_CARD', 1000, 300, 3000, 'log', 'A',
          'Value of one prize. P(win) rises monotonically ~12.5pp per prize of '
          'differential across 9.7M decisions (Phase 3 T5). Slope informs the '
          'starting value; the level does not transfer.'),
    Param('W_TARGET_ENERGY_INVESTED', 120, 0, 400, 'guess', 'A',
          'Per energy unit on an opposing Pokemon -- KOing it destroys that '
          'investment.'),
    Param('W_TARGET_STAGE2', 200, 0, 500, 'guess', 'A', 'Stage 2 targets cost more to rebuild.'),
    Param('W_TARGET_STAGE1', 100, 0, 300, 'guess', 'A', 'Stage 1 targets.'),
    Param('W_TARGET_KO_REACHABLE', 800, 200, 2500, 'guess', 'A',
          'Bonus when the target is actually KOable this turn, not merely valuable.'),
    Param('W_TARGET_DAMAGE_FRACTION', 300, 0, 800, 'guess', 'A',
          'Scales with fraction of the target HP we remove when we cannot KO.'),

    # ---- B. energy routing (sec 9.3) --------------------------------------
    Param('W_ENERGY_TO_ACTIVE_BELOW_FLOOR', 900, 300, 2000, 'doc', 'B',
          'Reaching the 3-energy floor on the Active attacker is step 1 of the '
          'sec 9.3 ladder.'),
    Param('W_ENERGY_4TH_ENABLES_LETHAL', 1500, 500, 4000, 'doc', 'B',
          'sec 14.4: the 4th energy exists solely to unlock Kingly Impact for lethal.'),
    Param('W_ENERGY_TO_BACKUP', 300, 0, 900, 'doc', 'B',
          'Backup attacker on the bench. Equalised with the chip weight on purpose '
          '-- ROUTE_BACKUP_VS_CHIP_BIAS owns the tradeoff.'),
    Param('W_ENERGY_TO_CHIP', 300, 0, 900, 'doc', 'B',
          'Munkidori. Adrena-Brain requires a {D} energy attached and Sinister Surge '
          'cannot supply it (Munkidori is {P}-type), so this is the only route.'),
    Param('ROUTE_BACKUP_VS_CHIP_BIAS', 200, -400, 400, 'doc', 'B',
          'Open question #3, RESOLVED by the player 2026-08-13: once the floor is '
          'met, route to the CHIP ENGINE over the backup attacker by default. '
          'POSITIVE favours chip, negative favours backup, zero is indifferent. '
          'One signed knob so a tuner can sweep the decision directly.'),

    # ---- C. development & tutors ------------------------------------------
    Param('W_BENCH_ROLE_GAP', 700, 100, 2000, 'doc', 'C',
          'Playing a Pokemon that fills, or is the pre-evolution on the way to, an '
          'unfilled role from the stable six (sec 5.1). This must outweigh a Tool '
          'attachment: benching the body that becomes the attacker is development, '
          'attaching Air Balloon to a lone Pecharunt is not.'),
    Param('W_EVOLVE_ATTACKER', 950, 200, 2500, 'doc', 'C',
          'sec 8.3/8.4: always evolve, as fast as possible. Evolving toward the '
          'PRIMARY_ATTACKER is the deck reaching its whole point.'),
    Param('W_EVOLVE_ENGINE', 500, 100, 1500, 'doc', 'C',
          'Evolving toward an engine role (Toxtricity, Dudunsparce).'),
    Param('W_POFFIN_PER_UNFILLED_ROLE', 250, 50, 600, 'doc', 'C',
          'sec 6.6: a tutor is worth the number of unfilled roles it can legally fill.'),
    Param('W_TUTOR_ROLE_GAP', 200, 50, 600, 'doc', 'C',
          'Same principle for the general tutor suite.'),
    Param('W_RARE_CANDY_ACTIVE_LINE', 900, 300, 2000, 'doc', 'C',
          'sec 8.1: spend Rare Candy on the line that is on the clock.'),
    Param('W_RARE_CANDY_BENCH_LINE', -300, -800, 0, 'doc', 'C',
          'sec 8.1: withhold it from the bench line, which is insurance, not clock.'),
    Param('W_ULTRA_BALL_DISCARD_COST', -150, -500, 0, 'doc', 'C',
          'sec 17.1: pay the 2-card discard only for what Poke Pad cannot reach. '
          'Partly recoverable via Night Stretcher.'),
    Param('W_DAWN_BASE', 400, 100, 900, 'log', 'C',
          'Phase 0 D2: Nidoking ex is the ONLY Stage 2 in the 60, so Dawn is a hard '
          'Nidoking tutor, not the flexible card sec 17.1 describes.'),
    Param('W_SECRET_BOX_DEVELOPMENT', 500, 100, 1200, 'doc', 'C',
          'sec 17.4: development-phase card. Structurally pruned once developed (S3).'),

    Param('W_ENGINE_ROLE_BONUS', 600, 0, 2000, 'doc', 'C',
          'PLAYER TECH (2026-08-14), on top of W_BENCH_ROLE_GAP / W_TUTOR_ROLE_GAP '
          'for the ACCEL_ENGINE and SWITCH_ENABLER roles. Stated reason: the deck '
          'runs only 10 energy cards, so Toxtricity is what makes board development '
          'possible at all, and Pecharunt is the only free switch. Both are also '
          'hard to find -- Poffin caps at 70 HP (Pecharunt is 190) and Poke Pad '
          'cannot fetch a Rule Box card, so neither has a cheap tutor. Measured '
          'before: no Pecharunt on board 62% of turns, no Toxel/Toxtricity 41%.'),
    Param('W_PROMOTE_ENGINE_PENALTY', -900, -3000, 0, 'doc', 'C',
          'PLAYER TECH (2026-08-14): engines belong ON THE BENCH. Applied when a '
          'promotion candidate is an ACCEL/SWITCH/CHIP/DRAW engine. Sinister Surge '
          'only reaches the BENCH, Subjugating Chains cannot switch Pecharunt '
          'itself, and Adrena-Brain does not care where it sits -- so an engine in '
          'the Active spot does nothing and dies as a prize. Measured before: 98 '
          'engine promotions across 40 games (Munkidori 32, Pecharunt 24, Toxel 21, '
          'Toxtricity 21) because promotion scored them all at exactly 0.'),
    Param('W_PROMOTE_FODDER', 400, 0, 1500, 'doc', 'C',
          'sec 12.4: no designated sacrifice, but Dunsparce is always an option to '
          'give up. Makes the fodder body the preferred promotion when no attacker '
          'is available, ahead of any engine.'),
    Param('W_SECRET_BOX_DISCARD_COST', -400, -1500, 0, 'doc', 'C',
          'sec 17.4 / 21.1 rule 3: the ACE SPEC costs a 3-card discard, and the '
          'player calls paying it on a developed board a hard error. S3 already '
          'prunes that case; this prices the discard so it is also declined when '
          'the hand is too thin to afford it.'),

    # ---- D. supporter economy (sec 17.2, 18.2) ----------------------------
    Param('W_RESET_SUPPORTER_BASE', 400, 100, 1000, 'doc', 'D',
          'Base value of Lillie\'s Determination.'),
    Param('W_RESET_PER_DEV_REMAINING', -250, -800, 0, 'log', 'D',
          'THE CORRECTED sec 17.2 RULE (player restatement, 2026-08-13). Penalty per '
          'unplayed DEVELOPMENT option still available -- an evolution, an energy '
          'attachment, a Pokemon going down. NOT per unplayed card: dead and '
          'situational cards in hand are fine. Measured: strong agents cycle with no '
          'development available 65.3% of the time vs a 40.7% baseline for other '
          'supporters (n=17,745).'),
    Param('W_HOLD_GUST', 350, 0, 900, 'doc', 'D',
          'sec 18.2: the null action has positive value. Holding Boss\'s Orders when '
          'its target is wrong must be able to outscore playing it.'),
    Param('W_XEROSIC_PER_OPP_HAND_CARD', 60, 0, 200, 'doc', 'D',
          'sec 17.2: play it when the opponent has drawn far too many cards. Xerosic '
          'strips them to 3, so value scales with the excess.'),
    Param('W_XEROSIC_NEUTRAL_BAND', 1, 0, 3, 'doc', 'D',
          'sec 17.2 second conjunct: the game must be NEUTRAL. Max prize differential '
          '(either direction) still counted as neutral.'),
    Param('W_END_TURN_BASE', 0, -200, 200, 'doc', 'D',
          'The do-nothing baseline. sec 18.2 requires passing to be scorable ABOVE '
          'real actions, so this is a real parameter, not a floor.'),

    # ---- E. switching (sec 10) --------------------------------------------
    Param('W_CHAINS_REPOSITION', 500, 100, 1200, 'doc', 'E',
          'sec 10.2: Subjugating Chains is the primary switching method.'),
    Param('W_CHAINS_ENABLE_MOCHI', 200, 0, 800, 'doc', 'E',
          'sec 13: Chains self-poisons the incoming Pokemon, which is Binding Mochi\'s '
          'only enabler. Competes with using Chains to reposition.'),
    Param('W_AIR_BALLOON_ATTACH', 300, 0, 800, 'doc', 'E',
          'sec 10.4 second switch, and sec 10.1 whenever Pecharunt is not benched.'),
    Param('W_RETREAT_ENERGY_COST', -200, -600, 0, 'guess', 'E',
          'Per energy unit discarded to retreat.'),
    Param('W_TR_ENERGY_RETREAT_PENALTY', -2000, -5000, -500, 'doc', 'E',
          'sec 21.1 rule 2. Deliberately a very large WEIGHT and not a structural '
          'prune: the player confirmed 2026-08-13 that "unless genuinely required" '
          'was meant literally, so a large enough value on the other side of the '
          'comparison should still be able to outbid it.'),
    Param('W_RUNAWAY_BAD_PROMOTE', -1200, -3000, 0, 'doc', 'E',
          'sec 18.4, the named trap play: Run Away Draw promoting an unloaded '
          'LINE_PIECE into the Active spot. Post-state is exactly computable.'),

    # ---- F. chip engine (sec 15) ------------------------------------------
    Param('W_ADRENA_DEST_PER_COUNTER', 90, 20, 300, 'guess', 'F',
          'Per counter moved onto an opposing Pokemon.'),
    Param('W_ADRENA_DEST_ENABLES_KO', 900, 200, 2500, 'doc', 'F',
          'sec 15.3: moving counters to set up a KO.'),
    Param('W_ADRENA_SOURCE_RELIEVES_LETHAL', 400, 0, 1500, 'doc', 'F',
          'sec 15.3: moving counters to keep Nidoking alive -- explicitly the '
          'SUBORDINATE half of the priority.'),
    Param('ADRENA_DEST_OVER_SOURCE_RATIO', 2.0, 1.0, 5.0, 'doc', 'F',
          'sec 15.3 says KO setup "always" takes priority. Since every Adrena-Brain '
          'use does BOTH (source is always ours, destination always theirs), the '
          'priority is only expressible as a ratio between the two terms, not as a '
          'choice between two modes.'),

    # ---- G. the sec 4.3 descendants -- UNVERIFIED --------------------------
    # Phase 3 returned NO DATA on the poison-forcing assumption these rest on.
    # DISABLE_POISON_PLAN zeroes all four as a block.
    Param('W_POISON_APPLY_BONUS', 400, 0, 1500, 'guess', 'G',
          'Value of applying poison BEYOND its damage -- the sec 4.3 forcing effect. '
          'UNVERIFIED: poison occurs in 0.073% of games; 0 poisoned player-turns in '
          '10M decisions.'),
    Param('W_STORED_BENCH_DAMAGE_PER_COUNTER', 40, 0, 200, 'guess', 'G',
          'Value of a damage counter parked on an opposing BENCHED Pokemon, waiting '
          'for Sneasel or Boss\'s Orders. UNVERIFIED, same reason.'),
    Param('W_SNEASEL_SNIPE_PER_COUNTER', 150, 50, 400, 'doc', 'G',
          'sec 16. Mechanically anchored: Strike the Sleeper does 20 damage per '
          'counter on the target.'),
    Param('SNEASEL_DEPLOY_MIN_COUNTERS', 4, 2, 10, 'guess', 'G',
          'sec 16.3 / S9: minimum counters on a benched opposing Pokemon before '
          'benching Sneasel is worthwhile. Gates a STRUCTURAL exclusion, so moving it '
          'changes which actions are legal, not merely how they score.'),

    Param('W_UNKNOWN_ABILITY', -50, -400, 0, 'guess', 'E',
          'Abilities whose source is NOT one of our four engine cards. In practice '
          'these are Stadium abilities from the OPPONENT deck, usable by both '
          'players. Measured: the bot used Spikemuth Gym 2.7 times per game -- it '
          'searches for a Marnie Pokemon, of which this deck runs zero, so every '
          'use was a no-op that shuffled our own deck. Negative so an unrecognised '
          'ability is never taken; raise toward 0 only if a shared Stadium ever '
          'becomes worth using.'),

    # ---- H. defence (sec 20) ----------------------------------------------
    Param('W_INCOMING_LETHAL_EVADE', 1100, 300, 3000, 'doc', 'H',
          'sec 10.5: retreat a damaged Nidoking, replace with a loaded fresh one. '
          'The stated main defensive manoeuvre.'),
    Param('W_BACKUP_PREBUILD', 250, 0, 800, 'doc', 'H',
          'sec 10.5: backup investment must LEAD the threat, not follow it.'),

    # ---- I. selection count -----------------------------------------------
    Param('SELECT_MARGIN', 0.0, -200, 200, 'log', 'I',
          'Add another selection only while its marginal score exceeds this. '
          'Measured: strong agents pick fewer than maxCount in 8.2% of eligible '
          'decisions and 52.3% of ATTACH_TO decisions (n=1,331,462). The sample '
          'agent always returns maxCount, which is simply wrong.'),
]

REGISTRY_BY_NAME = {p.name: p for p in REGISTRY}


class Params:
    """Live values. Mutable so a tuner can set them; defaults come from REGISTRY."""

    def __init__(self, **overrides):
        for p in REGISTRY:
            setattr(self, p.name, float(p.init))
        # sec 4.3 kill switch -- a supported experiment path, confirmed by the
        # player 2026-08-13, not an internal convenience.
        #
        # It zeroes group G only. It does NOT disable Tainted Horn: sec 14.1 is a
        # structural lexicographic rule and the attack keeps being used. What it
        # removes is the EXTRA value the bot assigns to poison beyond its damage,
        # the stored-bench-damage term that follows from it, and Sneasel's
        # deployment. That isolates the sec 4.3 economy from the attack choice --
        # otherwise the experiment would confound "is poison-forcing real?" with
        # "is Tainted Horn a good attack?", and the second already has an answer.
        self.DISABLE_POISON_PLAN = False
        for k, v in overrides.items():
            if k != 'DISABLE_POISON_PLAN' and k not in REGISTRY_BY_NAME:
                raise KeyError(f'unknown parameter {k!r}')
            setattr(self, k, v)
        if self.DISABLE_POISON_PLAN:
            self.W_POISON_APPLY_BONUS = 0.0
            self.W_STORED_BENCH_DAMAGE_PER_COUNTER = 0.0
            self.W_SNEASEL_SNIPE_PER_COUNTER = 0.0
            self.SNEASEL_DEPLOY_MIN_COUNTERS = 0.0

    def as_dict(self):
        return {p.name: getattr(self, p.name) for p in REGISTRY}

    def out_of_range(self):
        """Names whose current value sits outside the registered plausible range."""
        bad = []
        for p in REGISTRY:
            v = getattr(self, p.name)
            if not (p.lo <= v <= p.hi):
                bad.append((p.name, v, p.lo, p.hi))
        return bad


DEFAULT = Params()


def summary():
    """One line per tunable -- what the tuner sees."""
    out = [f'{"name":38} {"init":>8} {"lo":>7} {"hi":>7}  prov  grp']
    for p in REGISTRY:
        out.append(f'{p.name:38} {p.init:>8} {p.lo:>7} {p.hi:>7}  {p.prov:5} {p.group}')
    counts = {}
    for p in REGISTRY:
        counts[p.prov] = counts.get(p.prov, 0) + 1
    out.append('')
    out.append(f'{len(REGISTRY)} tunables: ' +
               ', '.join(f'{v} [{k}]' for k, v in sorted(counts.items())))
    return '\n'.join(out)
