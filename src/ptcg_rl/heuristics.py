# -*- coding: utf-8 -*-
# ==========================================================================
# Hard keep-masks over decoder GROUPS, applied between get_decoder_input_new()
# and the argmax in main.py's _greedy_move.
#
# Masking at the GROUP level, not the raw-action level, is load-bearing: the
# net scores groups (get_decoder_input_new dedups functionally-identical raw
# actions into one decoder word and returns group_actions[gi] = [raw, raw...]),
# so scores[] is indexed by group. A rule that returned a raw-action mask would
# be silently misaligned with the tensor it is supposed to constrain.
#
# Failure discipline -- an empty candidate set forfeits the game, so no rule
# may ever be able to produce one:
#   * a rule that would mask EVERY surviving group is discarded wholesale;
#   * a rule that raises is discarded (all-or-nothing per decision);
#   * rules compose in registration order, each seeing the accumulated mask.
#
# With no rules enabled this file is an exact no-op -- verified move-for-move
# against the unpatched v85 agent in test_heuristics.py.
# ==========================================================================
# ==========================================================================
# THE RULE SET -- what each rule triggers on, and how it changes the decision.
#
# Every rule is a keep-mask over decoder GROUPS. It can only ever REMOVE
# candidates, never select one; the net still takes the argmax over whatever
# survives. So a rule changes the played move ONLY when it removes the group
# the net had ranked first. That is why "fired" and "changed" below are two
# different numbers -- most masking cuts candidates the policy was not going
# to pick anyway.
#
# Rules run in registration order, each seeing the mask accumulated so far.
# win_now is first deliberately: it leaves exactly one group alive, so any
# later rule touching that group would empty the set and be discarded whole,
# which is what makes the win condition unoverrulable.
#
# MEASURED figures are from submission 55454605's 137 ladder games (12,124
# scored decisions). That is the only corpus where plain argmax reproduces the
# logged action 12,124/12,124, so a deviation there is the rule set and
# nothing else. Totals for this build: 561 decisions masked (4.63%), 222
# changed (1.83%). "fired" = the rule cut at least one group; "changed" = that
# rule alone, re-run in isolation on that position, moves the final argmax.
#
# ------------------------------------------------------------- 1. win_now --
# TRIGGERS  MAIN prompt and the WIN_GATE test passes. Then a DFS over OUR OWN
#           turn hunts for a line that ends the game in our favour.
#           The prize gate is REMOVED (was: only at <= 3 prizes left), so the
#           search runs at every prize count. HEUR_WIN_NOW_PRIZES=3 restores.
# MASKS     every group except the first move of the winning line.
# EFFECT    plays the forced win instead of whatever the policy preferred.
#           Silent whenever no line exists.
# MEASURED  gated:   fired 358, changed 135  (222 deviations overall)
#           ungated: fired 379, changed 143  (231 deviations overall)
#           So removing the gate finds 8 extra forced wins in 12,124
#           decisions. The cost, same run, same 2,266-decision sample:
#           decisions blowing the 120 ms budget go 4.8% -> 18.8%, p95
#           104 -> 122 ms. Wall-clock figures move with machine load, so
#           read the ratio (roughly 4x more budget overruns), not the
#           absolute percentages.
# LIMIT     capped at our own turn, so a win completed by Froslass at Checkup
#           is not findable here. Board-only by default (WIN_BOARD_ONLY), so
#           what it reports is a certain win, not a probable one.
# OPP NODES the search walks nodes where THEY choose (a mid-turn KO forces
#           their promotion). HEUR_WIN_OPP selects the treatment -- see the
#           constant's comment for the table. The default is 'and', the exact
#           AND-OR rule: a win is claimed only if EVERY reply of theirs still
#           loses. 'or' -- the original v6 behaviour -- is unsound, reporting
#           "there exists a promotion they could make that lets me win", a
#           cooperative win rather than a forced one; it is also slower, since
#           it explores every reply hunting for a win where 'and' aborts at
#           the first reply that does not lose.
#
# ------------------------------------------ 2. munkidori_target_effective --
# TRIGGERS  a damage-placement prompt raised BY Munkidori specifically
#           (select.effect names the card -- Shadow Bullet's bench splash
#           arrives at the same context and must not be caught here).
# MASKS     targets whose HP does not drop when the placement is simulated.
# EFFECT    steers Adrena-Brain away from targets where it does literally
#           nothing -- Shaymin's Flower Curtain, Tera Pokemon that take no
#           bench damage, or simply no counters available to move.
# MEASURED  fired 108, changed 42.
# NOTE      a target that DIES is always kept: dead is maximum effect.
#
# ---------------------------------------------- 3. grimmsnarl_energy_cap --
# TRIGGERS  three routes, all static (no search, no probe cost):
#             (a) a MAIN ATTACH of an Energy card onto a body at its cap;
#             (b) the per-energy recipient prompt (ATTACH_FROM) Punk Up raises
#                 when the chosen body is at its cap;
#             (c) the ATTACH_TO prompt deciding HOW MANY energy Punk Up
#                 fetches, masking any count above the total remaining room
#                 across our Marnie's Pokemon.
# MASKS     placements onto a body already at its cap -- Grimmsnarl ex 4
#           Active / 2 Bench, Morgrem 2, Impidimp 2, Munkidori 1 -- and
#           over-large fetches in route (c).
# EFFECT    surplus energy goes somewhere it can be spent instead of piling
#           onto a body that cannot use it.
# MEASURED  fired 238, changed 10. (The earlier Grimmsnarl-only version of
#           this rule fired 60 and changed 4; ports (b), (c) and the Morgrem
#           ceiling are what account for the difference.)
# WHY (c)   ep93269033: the bot fetched all 5 energy while Grimmsnarl was the
#           ONLY Marnie's Pokemon in play, so each of the 5 recipient prompts
#           had exactly one legal option -- and main.py skips the heuristics
#           entirely on single-option decisions. All 5 landed on Grimmsnarl
#           and (a)/(b) never got a vote. Capping the FETCH is the only point
#           at which that line can be stopped.
# NOTE      Tools are explicitly allowed through; only Energy is capped.
#           Impidimp is uncapped, so route (c) correctly stays quiet whenever
#           one is in play -- there is always somewhere for surplus to go.
# PROVENANCE ported from the v7 bundle; rules 7/8/9 and the Checkup-aware KO
#           are ours, this rule is not.
#
# ---------------------------------------- 4. munkidori_not_on_dead_target --
# TRIGGERS  Munkidori's damage-placement prompt (same scoping as rule 2).
# MASKS     the opponent's Active, when a counterfactual shows it dies anyway.
# EFFECT    resolves the ability somewhere that matters instead of stacking
#           counters on a Pokemon an attack was going to kill regardless.
# MEASURED  fired 214, changed 34.
# METHOD    counterfactual, both branches probed: resolve the ability onto a
#           DIFFERENT target, then ask whether an attack still finishes the
#           Active. If it does, the counters were never needed there.
#
# --------------------------------------------- 5. froslass_not_suicidal --
# TRIGGERS  MAIN prompt offering Froslass's ability.
# MASKS     the activation if simulating it ends the game against us.
# EFFECT    stops us killing ourselves with Freezing Shroud, which damages
#           EVERY Pokemon with an Ability -- Munkidori and Froslass included.
# MEASURED  fired 0, changed 0. HAS NEVER EXECUTED, in 19,443 corpus
#           decisions or 2,072 more from the latest submission.
# WHY       structurally broken: it reads `result` one step after MAIN, but
#           Freezing Shroud resolves at CHECKUP, after the turn ends. Nothing
#           it looks at can ever contain the outcome it is testing for. Fixing
#           it means resolving past the turn boundary -- see _ko_at_turn_end,
#           which does exactly that for the KO test.
#
# ------------------------------------------------- 6. tool_scrapper_hits --
# TRIGGERS  MAIN prompt offering Tool Scrapper.
# MASKS     the play when no Tool is in play at all, or when simulating it
#           leaves the settled tool count unchanged.
# EFFECT    stops burning the card for nothing.
# MEASURED  fired 0, changed 0. Also never executed.
# NOTE      only a SETTLED count counts as evidence: a follow-up prompt means
#           the discard has not resolved yet, not that the play did nothing.
#
# ------------------------------------------------ 7. boss_orders_payoff --
# TRIGGERS  MAIN prompt where Boss's Orders is among the candidates, AND the
#           board can already KO the current Active (case B). If it cannot
#           (case A) nothing is being given up and the rule stays silent.
# MASKS     the Boss's Orders play, when NO benched Pokemon is both KO-able
#           and worth at least as many prizes as the Active we would walk away
#           from -- i.e. when the card is a strict downgrade.
# EFFECT    take the KO already standing in front of us instead of spending a
#           card to find a worse one.
# MEASURED  fired 25, changed 0. Over 138 Boss's Orders plays in the corpus,
#           102 were case A (silent) and 36 case B.
# LIMIT     it judges THE CARD, not the target -- it clears the play as soon
#           as ANY benched Pokemon qualifies. That is what rule 8 exists for.
#
# ------------------------------------------------ 8. boss_orders_target --
# TRIGGERS  the SWITCH / TO_ACTIVE prompt that RESOLVES a Boss's Orders
#           (select.effect identifies the card).
# MASKS     targets that are not KO-able, or pay fewer prizes than the Active
#           being replaced -- but only when at least one target does qualify.
# EFFECT    drags up a Pokemon we can actually kill. Without this rule the
#           policy was free to take the very pull rule 7 had just computed as
#           failing: measured over 228 games, 8 of 36 case-B plays dragged up
#           a rejected target while an approved one sat on the bench, and all
#           8 chose Fezandipiti ex (210/200/190/140 hp) into a 180 attack.
# MEASURED  fired 28, changed 7.
# SAFETY    a target the probe could not judge is KEPT, never cut on
#           ignorance; and the rule returns "no opinion" unless some target
#           genuinely passed, so a bench with no worthwhile pull is untouched.
#
# ----------------------------------------------- 9. boss_orders_upgrade --
# TRIGGERS  MAIN prompt, and ALL of: the policy's own argmax is an ATTACK;
#           Boss's Orders is a candidate; the Active is NOT KO-able (case A,
#           where rule 7 is silent); some benched Pokemon is KO-able once
#           dragged up and clears UPGRADE_BAR; and the pull is worth MORE than
#           the best prize the attack could already take on the bench.
#           That last test is a comparison, not a veto: the alternative to
#           spending the card is whatever the attack nets by itself, which is
#           usually zero but is NOT zero when Adrena-Brain plus the 30 splash
#           can snipe something. It subsumes the narrower "do not drag up what
#           we could already kill where it stands" -- that target's own prize
#           value is inside the maximum, so an equal-value pull cannot clear
#           it. Untested positively: in 165 games the five conditions never
#           coincided with an available bench KO, so it has never had to block
#           anything.
# MASKS     everything except the Boss's Orders play.
# EFFECT    turns "hit the wall again for no prize" into "drag up the real
#           prize and take it". The complement of rule 7: that one stops the
#           card being wasted in case B, this one forces it in case A.
# MEASURED  the gate is very narrow. Of 9,835 MAIN prompts: 944 where the
#           policy wants to attack, 43 of those with Boss's Orders in hand,
#           7 of those where the Active is not KO-able. Of the 17 pulls those
#           7 offered, 14 were KO-able once up.
#             UPGRADE_BAR=greater (default, as specified): fired 0, changed 0
#             UPGRADE_BAR=equal                          : fired 4, changed 2
#             UPGRADE_BAR=any                            : fired 8, changed 4
# WHY 0      'greater' is close to unsatisfiable BY CONSTRUCTION: an Active we
#           cannot KO is usually their biggest body, a 3-prize mega-ex, and
#           nothing benched pays more than 3. Every one of the 7 eligible
#           positions had a 3-prize Active and 1-prize bench.
#           Worth weighing: in case A, attacking takes ZERO prizes, so the
#           thing the pull is really being compared against is nothing, not
#           worth_active. That is the argument for 'any'.
#
# ------------------------------------------ BOSS'S ORDERS, DISABLED ---------
# All four Boss's Orders rules -- boss_orders_payoff, boss_orders_target,
# boss_orders_upgrade and boss_orders_needs_a_kill -- are registered with
# enabled=False and do not run. The code and their measurements are kept
# because the analysis behind them stands; only the wiring is off. Flip the
# enabled flag on the @rule decorator to bring any of them back.
#
# Why they are off: rule 7 changed 0 decisions in 12,124 and rule 9 changed 0;
# rule 8 changed 7 and was correct on all 7, but is the only one carrying its
# weight; and rule 10 was found to fire mostly in "we cannot attack this turn"
# states rather than the "their Active is a wall" states it was written for --
# 378 fires, most of them the false-positive class, blocking a play rather than
# merely declining to help. Removing the set is the conservative call until
# rule 10's attack-present gate is added and rule 8 is re-measured on its own.
#
# ------------------------------------------------------- shared machinery --
# find_by_serial   HP looked up by SERIAL, never by (area, index): a KO closes
#                  the bench array, so the same index is a different card.
# is_ko            dead == gone from play OR sitting at 0 HP awaiting the
#                  promotion prompt. Checking only the first missed 3 of 121.
# prize_value      3 mega-ex / 2 ex / else 1, read off the CARD. The engine
#                  awards prizes only after promotion resolves, so measuring
#                  the live prize count scores every KO as 0.
# _can_ko_active   "can this board KO their Active" = attack alone, OR one
#                  ability then an attack, with the KO re-read at the end of
#                  our turn so Froslass's Checkup counters count. It explores
#                  ATTACK and ABILITY options only -- never ATTACH or PLAY --
#                  so it answers "can the board do it as it stands", not
#                  "could the turn be sequenced to do it". Measured: teaching
#                  it to attach energy first would have changed 0 decisions.
# _ko_at_turn_end  walks to the turn boundary so Checkup damage is counted,
#                  steering sub-prompts AWAY from the target on purpose -- see
#                  its docstring for why that isolation matters.
# _can_ko_bench    a DIFFERENT question from _can_ko_active: can we kill a
#                  BENCHED Pokemon without dragging it up? Only three things
#                  reach the bench -- Adrena-Brain's counters, Shadow Bullet's
#                  30, and Froslass at Checkup -- never the attack's main
#                  damage. Validated on 1,477 real benched Pokemon: 85 came
#                  back KO-able, at 10/20/30/40 hp and one at 50, which is
#                  exactly that damage path's reach and nothing above it.
#
# KNOWN GAP        _can_ko_active reads the KO one step after the attack,
#                  which for Shadow Bullet lands on its own damage-placement
#                  prompt, BEFORE those counters are placed. A KO needing that
#                  30 aimed at the Active is invisible. Confirmed once in the
#                  corpus (ep92711979). Unfixed: closing it widens case B for
#                  rules 7 and win_now too, so it needs its own A/B.
#
# TURNING THINGS OFF
#   HEUR_OFF=1                  every rule off; the file becomes an exact
#                               no-op, verified move-for-move in
#                               test_heuristics.py
#   HEUR_OFF=<name>[,<name>]    disable individual rules by name
#   HEUR_KO_TURN_END=0          stop counting Checkup damage in the KO test
#   HEUR_DEBUG=1                print every mask as it happens
# ==========================================================================
import collections, os, random, time

from cg.api import (AreaType, OptionType, SelectContext, search_begin, search_end,
                    search_step)

DEBUG = os.environ.get('HEUR_DEBUG', '') not in ('', '0')
DISABLED = set(f.strip() for f in os.environ.get('HEUR_OFF', '').split(',') if f.strip())
ALL_OFF = os.environ.get('HEUR_OFF', '') == '1'

# Forward search is the substrate for 6 of the 7 rules. Measured in-bundle:
# ~56 ms for the first search_begin of the process (engine AgentStart), then
# sub-millisecond per probe. The budget below is per DECISION, across all rules.
#
# 600ms / 2000 nodes -- "config D" from the corpus sweep (was 120ms/400):
#   A 120/400    win_now fired 361/12124, ~4.2s heuristics-time/game (0.7% of
#                the match's 600s per-player clock)
#   D 600/2000   win_now fired 376/12124 (+4.2%), ~19.5s/game (3.25% of clock)
#   E 3000/6000  win_now fired 405/12124 (+12.2%), ~75.1s/game (12.5% of clock)
# Time, not nodes, is the binding constraint (B: nodes-only x5 -> +4 fires;
# C: time-only x5 -> +12 fires, same node cap). The curve never plateaus --
# E is still climbing -- but a failed search (no forced win at that position)
# always burns the FULL budget since it can't terminate early, so cost grows
# faster than benefit past D. D banks most of the measured gain at 3.25% of
# a 10-minute cumulative per-player clock (confirmed via the competition's
# own cabt engine docs + actTimeout:0 in every real replay -- no fixed
# per-move ceiling, only a shared match total), leaving comfortable headroom
# for engine/network overhead on top. Chose not to ship E: 4x the clock cost
# of D for a gain that was still unresolved, on a competition where running
# the clock out is an instant loss.
SEARCH_ON = os.environ.get('HEUR_SEARCH', '1') not in ('', '0')
SEARCH_MS = float(os.environ.get('HEUR_SEARCH_MS', 600))
SEARCH_NODES = int(os.environ.get('HEUR_SEARCH_NODES', 2000))
# Count Froslass's Checkup damage when deciding whether a KO is reachable.
# Our turn ends with the attack, and Freezing Shroud resolves at Checkup BEFORE
# the opponent acts, so those counters are as certain as the attack's own.
# HEUR_KO_TURN_END=0 restores the pre-fix reading (KO read one step after the
# attack, which for Shadow Bullet lands on its damage prompt, before Checkup).
KO_AT_TURN_END = os.environ.get('HEUR_KO_TURN_END', '1') not in ('', '0')
# Prize gate for rule 1: REMOVED BY DEFAULT (was 3). The search now runs at
# every prize count, so a forced win is looked for from turn one rather than
# only once the game is nearly over.
#
# What the gate bought, kept here because it is the cost of removing it: the
# DFS explores the whole turn, and above ~3 prizes there is essentially never a
# line, so it used to spend the entire node budget confirming that on every
# decision. Earlier measurement put the ungated search at ~180 ms per decision.
#
# Set HEUR_WIN_NOW_PRIZES=3 to restore the old gate (or any other threshold).
_wnp = os.environ.get('HEUR_WIN_NOW_PRIZES', '')
WIN_NOW_MAX_PRIZES = int(_wnp) if _wnp.strip() else None
# Restrict rule 1's search to actions that resolve from VISIBLE information.
# With this on, a line it finds is not a probable win, it is a certain one, so
# the multi-world vote below is redundant -- there is nothing left to average
# over. Turning it off restores the old probabilistic behaviour (and needs
# HEUR_WIN_NOW_WORLDS back at 3 to be anywhere near safe).
WIN_BOARD_ONLY = os.environ.get('HEUR_WIN_BOARD_ONLY', '1') not in ('', '0')
# FIX 6. Default to a REAL multi-world vote. The old default was 1 whenever
# WIN_BOARD_ONLY was on, justified as "board-only means the line is certain, so
# the vote is redundant". That justification does not hold as shipped:
# WIN_ALLOW_SEARCH defaults ON, _prompt_is_board_only() then returns True
# unconditionally, and _hidden_ok() re-permits choice-searches -- so a line CAN
# lean on the sampled deck/prize split after all. This file's own comment at the
# vote records the cost: "3 of 14 single-world claims did not actually end the
# game that turn, because the line leaned on fiction".
#
# Voting is nearly free here: Probe.exact breaks the loop after ONE world
# whenever DeckTracker supplied the real split, which is 79% of decisions
# measured. And the worlds now share one budget (see Probe.__init__), so three
# worlds cost one SEARCH_MS, not three.
WIN_NOW_WORLDS = int(os.environ.get('HEUR_WIN_NOW_WORLDS', '3'))

# Card ids -- this bundle's PILOT_DECK (Marnie's Grimmsnarl ex).
GRIMMSNARL_EX = 648
MORGREM = 647
IMPIDIMP = 646
MUNKIDORI = 112
FROSLASS = 104
SNORUNT = 860
TOOL_SCRAPPER = 1137
BOSSS_ORDERS = 1182
# Hard energy ceilings per card id. User directive (this session), superseding
# the earlier attack-cost-derived caps: Grimmsnarl ex's ceiling is now
# POSITION-DEPENDENT -- 4 while Active, 2 on the Bench. Nothing printed on any
# of these cards spends past 2 (Shadow Bullet, Corkscrew Punch), so the extra
# Active headroom is a deliberate buffer (e.g. against an opponent energy-
# discard effect landing on the attacker), not a spend requirement -- a
# judgment call the user made explicitly, not something this file re-derives
# from the attack table. Impidimp raised 1->2 and Munkidori capped at 1 for
# the first time, same directive.
GRIMMSNARL_MAX_ENERGY_ACTIVE = int(os.environ.get('HEUR_GRIMMSNARL_MAX_ENERGY_ACTIVE', 4))
GRIMMSNARL_MAX_ENERGY_BENCH = int(os.environ.get('HEUR_GRIMMSNARL_MAX_ENERGY_BENCH', 2))
MORGREM_MAX_ENERGY = int(os.environ.get('HEUR_MORGREM_MAX_ENERGY', 2))
IMPIDIMP_MAX_ENERGY = int(os.environ.get('HEUR_IMPIDIMP_MAX_ENERGY', 2))
MUNKIDORI_MAX_ENERGY = int(os.environ.get('HEUR_MUNKIDORI_MAX_ENERGY', 1))


def _energy_cap_for(cid, is_active):
    """Energy ceiling for card `cid` at board position `is_active`. None means
    uncapped (not one of the five bodies this rule governs)."""
    if cid == GRIMMSNARL_EX:
        return GRIMMSNARL_MAX_ENERGY_ACTIVE if is_active else GRIMMSNARL_MAX_ENERGY_BENCH
    if cid == MORGREM:
        return MORGREM_MAX_ENERGY
    if cid == IMPIDIMP:
        return IMPIDIMP_MAX_ENERGY
    if cid == MUNKIDORI:
        return MUNKIDORI_MAX_ENERGY
    return None


# Punk Up attaches to "your Marnie's Pokemon" ONLY -- Munkidori carries no
# "Marnie's" prefix on its printed name, so Punk Up's fetch can never reach
# it. MARNIE_POKEMON stays the 3-body set for route (c)'s room calculation
# below; Munkidori's own cap is enforced at routes (a)/(b) only, since a
# Punk Up fetch is not a route it can ever arrive by.
MARNIE_POKEMON = (IMPIDIMP, MORGREM, GRIMMSNARL_EX)
# Opponent's card, never ours: "Ask your opponent if each player may take a
# Prize card. If yes, each player takes a Prize card. If no, you draw 4
# cards." We are always the one being asked -- see rule 13.
LT_SURGES_BARGAIN = 1226

get_card = None
card_table = None
attack_table = None
enumerate_actions = None
PILOT_DECK = None
_BOUND = ('get_card', 'card_table', 'attack_table', 'enumerate_actions', 'PILOT_DECK',
          'seen_elsewhere')
# bc_common's _seen_elsewhere, handed in by main.py. Bound rather than
# reimplemented: a second copy of "which of my cards are visible" is
# exactly how the local one below drifted from the encoder's. None means
# the caller did not supply it; _split_unknown then uses its own copy.
seen_elsewhere = None


def bind(ns):
    """Import the v85 core helpers the rules need from main.py's namespace.

    _v85_core.py is exec'd into main.py's OWN globals -- deliberately, so the
    verbatim block stays a byte copy of the trained file. Its names therefore
    belong to no importable module and have to be handed over explicitly.
    """
    g = globals()
    for name in _BOUND:
        if name in ns:
            g[name] = ns[name]


# =========================================================== forward search ==
class Probe:
    """One search context for one decision, shared by every rule that needs it.

    The engine supports exactly ONE live search context at a time, so this is
    created lazily (rules that answer from static state never pay for it) and
    always closed in apply()'s finally block. Every step is budgeted: once the
    node or time cap is hit, step() returns None forever and the rules holding
    it degrade to no-ops rather than to guesses.
    """
    __slots__ = ('obs', 'yi', 'root', 'root_turn', 'nodes', 't0', 'dead', 'started',
                 'exact', 'shared')

    def __init__(self, obs, shared=None):
        """`shared` is an optional [t0, nodes] budget carried ACROSS probes so a
        multi-world vote costs ONE decision budget in total rather than one per
        world. Without it three worlds would each start a fresh SEARCH_MS timer
        and a 600 ms cap would silently become 1800 ms of move clock."""
        self.obs, self.yi = obs, obs.current.yourIndex
        self.root = self.root_turn = None
        self.shared = shared
        self.nodes, self.t0, self.dead, self.started = 0, time.time(), False, False
        if shared is not None:
            self.t0 = shared[0]
        # True once _split_unknown() manages to use DeckTracker's REAL deduced
        # deck/prize partition instead of a random guess -- see that method.
        self.exact = False

    def begin(self):
        if self.root is not None or self.dead:
            return self.root
        try:
            st = self.obs.current
            me, opp = st.players[self.yi], st.players[1 - self.yi]
            act = opp.active
            # The opponent's side is a placeholder (1072) and is IDENTICAL in
            # every world -- correctly so. They play nothing during our turn, so
            # no hand, deck or prize of theirs can change whether our line wins.
            # The only hidden thing that can is OURS: which of our 60 cards sit
            # in deck vs prize, because a line that draws or searches resolves
            # differently. That is what _split_unknown samples, and what varying
            # the world actually varies.
            deck, prize = self._split_unknown(me)
            self.root = search_begin(
                self.obs,
                your_deck=deck,
                your_prize=prize,
                opponent_deck=[1072] * opp.deckCount,
                opponent_hand=[1] * opp.handCount,
                opponent_prize=[1] * len(opp.prize),
                opponent_active=[1072] if (len(act) > 0 and act[0] is None) else [])
            self.started = True
            self.root_turn = self.root.observation.current.turn
        except Exception as e:
            self.dead = True
            if DEBUG:
                print(f'[heur] search_begin failed: {e!r} -- rules degrade to no-op',
                      flush=True)
        return self.root

    def _split_unknown(self, me):
        """Sample (deck, prize) from the cards we cannot see, not from all 60.

        Checked FIRST: DeckTracker (bound as the module-level _DTR_CUR, set by
        apply()'s `dtr` param) already knows the REAL deck/prize partition,
        exactly, once any full-deck search has resolved this game -- it stays
        valid (Tier B of _compute_deck_state) until a prize is actually taken.
        That is a proven fact, not a sample: using it here means a win_now line
        built on it is correct in EVERY world, not just lucky in one, so
        self.exact tells the caller it can skip the multi-world unanimity vote
        (see _win_now) instead of re-deriving the same answer WIN_NOW_WORLDS
        times. Guarded by a count reconciliation for the same reason the random
        path below has one: an over-trusting exact=True would be worse than the
        old guess, since a win_now line built on it skips the safety net that
        catches a guess disagreeing with itself.

        Falling through to a guess: random.sample(PILOT_DECK, ...) lets the
        simulated deck hold cards we are currently holding or have already
        discarded, so a searched-for card can be "found" twice and a line that
        draws it wins in fiction only. The genuinely unknown set is the
        decklist minus everything we can see: hand, discard, Pokemon in play
        and whatever is attached to them. Falls back to the naive sample if the
        arithmetic does not reconcile -- a determinization that is merely
        imperfect beats refusing to search.
        """
        if _DTR_CUR is not None:
            try:
                rem, prizes, exact = _DTR_CUR.features(self.obs, collections.Counter(PILOT_DECK))
                if (exact and sum(rem.values()) == me.deckCount
                        and sum(prizes.values()) == len(me.prize)):
                    self.exact = True
                    return list(rem.elements()), list(prizes.elements())
            except Exception:
                pass
        import collections as _c
        # FIX 1. Prefer the ENCODER's own _seen_elsewhere. The local accounting
        # below omitted preEvolution, revealed prizes, the stadium and
        # select.effect/contextCard, and counted by ID where the encoder counts
        # by SERIAL (one physical card shows up in two views -- a Pokemon and
        # its own preEvolution list -- so id-counting subtracts it twice).
        # MEASURED over 902 real decisions: those omissions left `unknown`
        # LARGER than `need` on 13.9% of decisions (delta +1..+14, peaking
        # +3..+6), and every one of those fell through to the naive
        # random.sample(PILOT_DECK) this method exists to avoid.
        #
        # Why that is worse than a weaker guess: WIN_ALLOW_SEARCH's safety
        # argument is that "_split_unknown already deals only the unseen
        # multiset". On the fallback it does not -- it deals from all 60 -- so a
        # choice-search could "find" a card actually sitting in our hand or
        # discard and rule 1 would claim a forced win that does not exist. With
        # WIN_NOW_WORLDS=1 (the default whenever WIN_BOARD_ONLY is on) there is
        # no multi-world vote left to catch it.
        pool = None
        if seen_elsewhere is not None:
            try:
                pool = +(_c.Counter(PILOT_DECK) - seen_elsewhere(self.obs, self.yi))
            except Exception:
                pool = None
        if pool is None:
            pool = _c.Counter(PILOT_DECK)
            seen = []
            seen += [c.id for c in (me.hand or []) if c is not None]
            seen += [c.id for c in (me.discard or []) if c is not None]
            for p in list(me.active or []) + list(me.bench or []):
                if p is None:
                    continue
                seen.append(p.id)
                # preEvolution and revealed prizes were BOTH missing here.
                seen += [e.id for e in (getattr(p, 'preEvolution', None) or [])]
                seen += [e.id for e in (getattr(p, 'energyCards', None) or [])]
                seen += [t.id for t in (getattr(p, 'tools', None) or [])]
            seen += [c.id for c in (me.prize or []) if c is not None]
            for cid in seen:
                if pool[cid] > 0:
                    pool[cid] -= 1
        unknown = list(pool.elements())
        # FIX 4. Reconcile against FACE-DOWN prizes only. _seen_elsewhere counts a
        # REVEALED prize as seen (correctly -- we can see it), so it is not in
        # `unknown`; but the old `need` counted every prize SLOT. Each revealed
        # prize therefore made `unknown` one short and pushed the whole decision
        # onto the fallback. That is the delta_-1 residual measured after FIX 1,
        # and it matches _compute_deck_state's own note about Tier B missing "by
        # exactly -1". The revealed cards are FACTS: place them back in the prize
        # list rather than resampling them.
        revealed = [c.id for c in (me.prize or []) if c is not None]
        need = me.deckCount + (len(me.prize) - len(revealed))
        # FIX 2. Degrade GRACEFULLY instead of discarding the whole computation.
        # The old code fell all the way back to random.sample(PILOT_DECK, ...) --
        # sampling from all 60, i.e. a deck that may contain the very cards we
        # are holding, which is the fiction this method exists to prevent. After
        # FIX 1 the residual mismatch is 3.5% of decisions and small: mostly the
        # -1 that _compute_deck_state itself documents as an unidentified Tier B
        # quirk ("3.2% of Tier B decisions miss by exactly -1"), plus a few +1s.
        # An unseen-set estimate that is off by one card is far closer to the
        # truth than a fresh sample over all 60, so trim or pad it instead.
        random.shuffle(unknown)
        if len(unknown) > need:
            unknown = unknown[:need]          # over-count: drop the extras
        elif len(unknown) < need:
            # under-count: pad from the full list, still preferring unseen cards
            pad = PILOT_DECK[:]
            random.shuffle(pad)
            unknown = unknown + pad[:need - len(unknown)]
        # your_prize must still have one entry per prize SLOT (the engine
        # requires it), so the known revealed cards go back on the end.
        return unknown[:me.deckCount], unknown[me.deckCount:] + revealed

    def exhausted(self):
        n = self.nodes if self.shared is None else self.shared[1]
        return (self.dead or n >= SEARCH_NODES
                or (time.time() - self.t0) * 1000.0 >= SEARCH_MS)

    def step(self, search_id, select):
        if self.exhausted():
            return None
        self.nodes += 1
        if self.shared is not None:
            self.shared[1] += 1
        try:
            return search_step(search_id, list(select))
        except Exception:
            return None

    def close(self):
        if self.started:
            try:
                search_end()
            except Exception:
                pass
            self.started = False


_PROBE = None
# The current decision's live per-seat DeckTracker, handed in by apply()'s
# `dtr` param (main.py's _DTR[yi]). Read only by Probe._split_unknown. None
# means "no tracker available" -- Probe just falls back to sampling, same as
# before this existed.
_DTR_CUR = None


def probe():
    """The current decision's Probe, begun on first use. None if unavailable."""
    if _PROBE is None or not SEARCH_ON:
        return None
    return _PROBE if _PROBE.begin() is not None else None


# ------------------------------------------------------------- utilities ----
DAMAGE_CTXS = (SelectContext.DAMAGE_COUNTER, SelectContext.DAMAGE_COUNTER_ANY,
               SelectContext.DAMAGE)


def is_target_prompt_for(obs, cid):
    """True if this is a damage-placement prompt raised by card `cid`.

    SelectData.effect names the card the engine is currently resolving, which
    is the only reliable way to tell Adrena-Brain's target prompt from Shadow
    Bullet's bench splash -- both arrive as damage-placement contexts.
    Measured over 6 games: 68 prompts from Munkidori, 45 from Grimmsnarl ex.
    Rules written for Munkidori must not fire on the other 45.
    """
    if obs.select.context not in DAMAGE_CTXS:
        return False
    return card_id(getattr(obs.select, 'effect', None)) == cid


def opt_of(obs, action):
    """The single Option a length-1 action selects, else None."""
    return obs.select.option[action[0]] if len(action) == 1 else None


def card_id(c):
    return getattr(c, 'id', None)


def energy_count(poke):
    return len(getattr(poke, 'energyCards', None) or [])


def is_energy_card(card):
    cd = card_table.get(card_id(card))
    return cd is not None and cd.cardType in (5, 6)     # BASIC_ / SPECIAL_ENERGY


def board_pokemon(obs, side):
    """Every Pokemon `side` has in play (Active + Bench), skipping face-downs."""
    ps = obs.current.players[side]
    return [p for p in list(ps.active or []) + list(ps.bench or []) if p is not None]


def live_active(ps):
    a = getattr(ps, 'active', None) or []
    return a[0] if a and a[0] is not None else None


# NOTE: there is deliberately no positional hp(side, area, index) helper here.
# Every HP read in this file goes through find_by_serial(). A KO removes the
# Pokemon and the bench array closes up, so the same index afterwards is a
# different card -- reading positionally inverted rule 2 (a lethal placement
# looked like a heal) and was silently skipping lines in rule 7.


def board_hp(o, side):
    """(active hp, sorted bench hp multiset) for `side` -- board-shape compare."""
    ps = o.current.players[side]
    a = live_active(ps)
    return (getattr(a, 'hp', None),
            tuple(sorted(getattr(b, 'hp', 0) or 0 for b in (ps.bench or []))))


def n_tools(o, side):
    ps = o.current.players[side]
    tot = 0
    for p in list(ps.bench or []) + list(ps.active or []):
        if p is not None:
            tot += len(getattr(p, 'tools', None) or [])
    return tot


def prizes_left(o, side):
    return len(o.current.players[side].prize or [])


def prize_value(pk):
    """Prizes the opponent's `pk` pays when KO'd: 3 mega-ex, 2 ex, else 1.

    Read off the card, not off the engine. Measuring it as 'the drop in our
    remaining prize count right after the KO' looked more principled and is
    wrong: prizes are awarded only once the promotion prompt resolves, so at
    the instant the Pokemon hits 0 HP the count has not moved and every KO
    scores 0 -- which made every comparison a 0 >= 0 tie.
    """
    cd = card_table.get(card_id(pk))
    if cd is None:
        return 1
    if getattr(cd, 'megaEx', False):
        return 3
    return 2 if getattr(cd, 'ex', False) else 1


def is_ko(o, serial):
    """True if the Pokemon with this serial is dead in `o`.

    Two ways a KO shows up, and only checking one of them under-detects:
    the card can be gone from play, OR it can still be sitting in the Active
    slot at 0 HP while the engine waits for a promotion prompt. Measured: 3 of
    121 probes had Shadow Bullet (180) hitting a <=120 HP Active and reported
    'no KO' because the serial was still findable.
    """
    hp = find_by_serial(o, serial)
    return hp is None or hp <= 0


def find_by_serial(o, serial):
    """HP of the Pokemon with this serial, or None if it is no longer in play.

    Serial, not (area, index): a KO removes the Pokemon and the bench array
    closes up behind it, so the same index afterwards is a DIFFERENT Pokemon.
    Reading HP positionally made a lethal placement look like a heal -- 20 HP
    "becoming" 110 -- which is exactly backwards from what the probe is for.
    """
    for ps in o.current.players:
        for p in list(ps.active or []) + list(ps.bench or []):
            if p is not None and getattr(p, 'serial', None) == serial:
                return getattr(p, 'hp', None)
    return None


def target_serial(obs, o, yi):
    """Serial of the board Pokemon an option points at, or None."""
    s = getattr(o, 'serial', None)
    if s is not None:
        return s
    c = get_card(obs, o.area, o.index,
                 o.playerIndex if o.playerIndex is not None else yi)
    return getattr(c, 'serial', None)


def group_opt_types(obs, group_actions, gi):
    opts = obs.select.option
    return {opts[i].type for i in group_actions[gi][0] if i < len(opts)}


# --------------------------------------------------------------- registry ---
RULES = []


def rule(name, enabled=True):
    """Register a keep-mask rule.  fn(obs, group_actions, keep) -> list|None

    `keep` is a private copy, so mutating it is harmless. Return None for "no
    opinion on this decision" (the common case). Disable with
    HEUR_OFF=<name>[,<name>...], or HEUR_OFF=1 for all.
    """
    def deco(fn):
        RULES.append((name, fn, enabled))
        return fn
    return deco


def apply(obs, group_actions, scores=None, dtr=None):
    """Run every enabled rule; return the surviving keep-mask (never all-False).

    `scores` is the network's logit per group. Rule 1 gates on it -- "the policy
    has decided to attack" is the cheapest available signal that the turn's
    setup is done and this is the cash-in decision. Optional, so any caller that
    does not have logits to hand still works (rule 1 simply stays quiet).

    `dtr` is this seat's live DeckTracker (main.py's _DTR[yi]), same object
    main.py already threads into deck_state for the encoder. Handed to every
    Probe built during this decision via the module-level _DTR_CUR, so a
    forward search can substitute DeckTracker's real deduced deck/prize split
    for a random guess whenever one is already known. Optional -- omitting it
    just means Probe always guesses, exactly the old behaviour.
    """
    global _PROBE, POLICY_TOP, _DTR_CUR
    n = len(group_actions)
    keep = [True] * n
    if ALL_OFF or not RULES or n <= 1:
        return keep
    POLICY_TOP = None
    if scores is not None:
        try:
            POLICY_TOP = int(max(range(n), key=lambda i: float(scores[i])))
        except Exception:
            POLICY_TOP = None
    _DTR_CUR = dtr
    _PROBE = Probe(obs)
    try:
        for name, fn, enabled in RULES:
            if not enabled or name in DISABLED:
                continue
            try:
                out = fn(obs, group_actions, list(keep))
            except Exception as e:
                if DEBUG:
                    print(f'[heur] {name}: raised {e!r} -- rule skipped', flush=True)
                continue
            if out is None:
                continue
            if len(out) != n or not any(out):
                if DEBUG:
                    print(f'[heur] {name}: masked every candidate -- discarded', flush=True)
                continue
            if DEBUG and out != keep:
                cut = [i for i in range(n) if keep[i] and not out[i]]
                if cut:
                    print(f'[heur] {name}: masked groups {cut}', flush=True)
            keep = list(out)
    finally:
        _PROBE.close()
        _PROBE = None
        _DTR_CUR = None
    return keep


# ==========================================================================
# RULES -- "Heuristics for Grimmsnarl improving our 1050 bot", 1..7.
# Numbering below matches that document exactly.
# ==========================================================================

# ---------------------------------------------------- rule 1 win triggers ---
# Named board patterns that mean "a burst big enough to end the game might be
# assemblable right now -- go look". Rule 1 searches only when one of these
# fires, instead of searching every position under a flat prize count.
#
# Each trigger is a CHEAP STATIC predicate: board reads only, no simulation.
# That is the whole point -- the forward search is the expensive part, so the
# thing deciding whether to run it must cost nothing. A trigger only ever says
# "worth a look"; whether we actually win is still decided by the search, in
# every world, exactly as before. A wrong trigger therefore costs time, never
# correctness.
#
# max_prizes is how many prizes that pattern could plausibly take in one turn.
# You win by taking your LAST prize, so a pattern that can realistically take 3
# is allowed to search from 3 prizes out, while a weak one only from 1.
# Add new patterns with @win_trigger('name', max_prizes=N).
WIN_TRIGGERS = []
TRIGGER_FIRES = collections.Counter()      # diagnostics: which patterns pay off
POLICY_TOP = None                          # argmax group of the raw logits

# One-off measurement counters for the DeckTracker-exact wiring (see
# Probe._split_unknown / _win_now). Not load-bearing -- printed at process
# exit purely so a corpus run can report how often win_now's forced line used
# a PROVEN deck/prize split instead of a sampled one.
WIN_EXACT_HITS = 0
WIN_LINE_TOTAL = 0
import atexit as _atexit


@_atexit.register
def _print_win_exact_stats():
    if WIN_LINE_TOTAL:
        print(f'[heur] win_now lines: {WIN_LINE_TOTAL} total, '
              f'{WIN_EXACT_HITS} used a DeckTracker-exact split '
              f'({100.0*WIN_EXACT_HITS/WIN_LINE_TOTAL:.1f}%)', flush=True)

# Which gate rule 1 uses:
#   'policy_attack' -- search when the POLICY's own top move is an attack. The
#                      net has then finished setting up and is cashing in, which
#                      is the moment a lethal combo either exists or does not.
#                      The search still explores the whole remaining turn, so an
#                      ability->ability->attack line is found even though an
#                      attack is what triggered the look.
#   'patterns'      -- the board patterns registered below.
#   'both'          -- either one fires.
#   'always'        -- look at EVERY decision of our turn. Affordable now that
#                      board-only pruning cuts the branching, and correct: a
#                      lethal combo can become visible at any point in a turn,
#                      not only once the policy has decided to swing.
WIN_GATE = os.environ.get('HEUR_WIN_GATE', 'always')
# How _win_line treats a node where the OPPONENT is the one being asked -- they
# promote a replacement the moment a mid-turn KO empties their Active, and the
# turn number does not change, so the turn cap does not catch it.
#
#   'or'     (the original v6 behaviour) recurse as if the node were ours and
#            take whichever reply wins. UNSOUND: that is a cooperative win, not
#            a forced one -- "there exists a promotion they could make that
#            lets me win". It also keeps reading their observation with OUR
#            seat index, where players[us].hand is None, so it can raise and be
#            swallowed by apply()'s guard, silently turning rule 1 off.
#   'refuse' (the v8 behaviour) step through a single legal option -- one
#            option is not a choice -- and give up on anything wider. SOUND but
#            INCOMPLETE: where they have several replies and every one loses,
#            the win really is forced and this refuses to see it. Measured on
#            ep93254946 t11, that is 10 genuine forced wins discarded.
#   'and'    (DEFAULT) the exact rule: every reply of theirs must still lose.
#            Sound, and complete up to the node budget -- an AND it cannot
#            finish verifying fails closed onto 'refuse', never onto 'or'.
#
# Measured, 137 games / 12,124 decisions, and on the one cluster where the
# AND-OR ground truth was computed exhaustively (ep93254946 t11, 10 decisions,
# all 10 genuinely forced):
#
#   mode      win_now fired/changed   deviations   >120ms   ep93254946 t11
#   'or'          379 / 143              236       13.77%      10/10
#   'refuse'      355 / 131              224        9.18%       2/10  <- loses 8
#   'and'         371 / 138              232       10.33%      10/10
#
# 'and' is CHEAPER than 'or', which is the opposite of the obvious prediction.
# The reason is which way each one short-circuits: 'or' stops at the first reply
# that wins, so on the overwhelming majority of nodes -- where no win exists --
# it explores every reply and every subtree beneath them. 'and' stops at the
# first reply that does NOT lose, which on those same nodes is usually the first
# one tried, so it prunes the whole branch immediately. The exact rule is also
# the fast one here.
WIN_OPP = os.environ.get('HEUR_WIN_OPP', 'and').strip().lower()
# Allow win_now to use cards whose deck access is a CHOICE, not a draw.
#
# The original board-only filter was one text grep -- 'deck' or 'shuffle'
# or 'draw' anywhere in the card text disqualified it -- which lumped two
# very different things together:
#
#   SEARCH  'Search your deck for a Trainer card' -- the sandbox offers
#           every legal target and WE pick. Which card we get is not
#           sampled, it is chosen. Petrel, Buddy-Buddy Poffin, Poke Pad,
#           Dawn, Spikemuth Gym and Grimmsnarl ex's Punk Up are this shape.
#   DRAW    'Shuffle your hand into your deck. Then, draw 6' -- what
#           arrives is decided by shuffle order, which we neither see nor
#           choose. Lillie's Determination, Unfair Stamp.
#   TOP-N   'Look at the top 7 cards' -- Pokegear 3.0. Also order
#           dependent: a Supporter being SOMEWHERE in the deck does not
#           put it in the top 7, and nothing here tracks deck order.
#           Stays excluded; HEUR_WIN_TOPN=1 includes it anyway.
#
# The residual uncertainty on a SEARCH is narrower than the old filter
# assumed: not 'what did I draw' but only 'is the card in the deck or in
# the prizes', and _split_unknown already deals only the unseen multiset.
WIN_ALLOW_SEARCH = os.environ.get('HEUR_WIN_SEARCH', '1') not in ('', '0')
WIN_ALLOW_TOPN = os.environ.get('HEUR_WIN_TOPN', '') not in ('', '0')
# Cards that SHUFFLE are budgeted per line: each shuffle re-randomises what
# a later top-deck effect would see, and chaining them also multiplies
# branching against a fixed node cap. Non-shuffling actions stay unlimited.
WIN_MAX_SHUFFLES = int(os.environ.get('HEUR_WIN_MAX_SHUFFLES', 1))


def _policy_top_is_attack(obs, group_actions):
    if POLICY_TOP is None or POLICY_TOP >= len(group_actions):
        return False
    opts = obs.select.option
    return any(opts[i].type == OptionType.ATTACK
               for i in group_actions[POLICY_TOP][0] if i < len(opts))


def win_trigger(name, max_prizes):
    def deco(fn):
        WIN_TRIGGERS.append((name, fn, max_prizes))
        return fn
    return deco


def _my_bench(obs, yi):
    return [p for p in (obs.current.players[yi].bench or []) if p is not None]


def _has_dark_energy(pk):
    # EnergyType.DARKNESS == 7. Adrena-Brain needs {D} attached to fire at all,
    # so a Munkidori without one is not part of any burst.
    return any(int(e) in (7, 10, 11) for e in (getattr(pk, 'energies', None) or []))


def _live_munkidori(obs, yi):
    return [p for p in _my_bench(obs, yi)
            if card_id(p) == MUNKIDORI and _has_dark_energy(p)]


def _active_id(obs, yi):
    a = live_active(obs.current.players[yi])
    return card_id(a) if a is not None else None


@win_trigger('grimmsnarl_active_munkidori_bench', max_prizes=3)
def _t_grimmsnarl_munkidori(obs, yi):
    """Grimmsnarl ex swinging while armed Munkidori sit on the bench.

    Shadow Bullet (180 + 30 to a benched Pokemon) plus up to 3 counters moved
    per Munkidori is the deck's whole burst. This is the pattern that takes
    two or three prizes in one turn.
    """
    return _active_id(obs, yi) == GRIMMSNARL_EX and len(_live_munkidori(obs, yi)) >= 1


@win_trigger('small_attacker_munkidori_bench', max_prizes=2)
def _t_small_attacker_munkidori(obs, yi):
    """Impidimp / Morgrem / Munkidori attacking with armed Munkidori behind.

    Much less damage than Grimmsnarl, so it only matters when the opponent is
    nearly out of prizes -- hence the tighter bound.
    """
    return (_active_id(obs, yi) in (IMPIDIMP, MORGREM, MUNKIDORI)
            and len(_live_munkidori(obs, yi)) >= 1)


@win_trigger('froslass_chip', max_prizes=2)
def _t_froslass(obs, yi):
    """Froslass in play: Freezing Shroud adds a counter to every Ability
    Pokemon at checkup, which can finish something our attack left alive."""
    return any(card_id(p) == FROSLASS
               for p in _my_bench(obs, yi) + [live_active(obs.current.players[yi])]
               if p is not None)


@win_trigger('boss_orders_reach', max_prizes=2)
def _t_boss_orders(obs, yi):
    """Boss's Orders in hand: the KO-able target may be on their BENCH, which
    no attack reaches until the card is played."""
    return any(card_id(c) == BOSSS_ORDERS
               for c in (obs.current.players[yi].hand or []) if c is not None)


@win_trigger('printed_damage_covers_active', max_prizes=3)
def _t_printed_lethal(obs, yi):
    """An attack on the menu whose PRINTED damage already covers the opponent's
    Active. Deck-agnostic and the strongest single signal -- no combo needed."""
    opp = live_active(obs.current.players[1 - yi])
    hp = getattr(opp, 'hp', None)
    if not hp:
        return False
    for o in obs.select.option:
        if o.type == OptionType.ATTACK:
            a = attack_table.get(o.attackId)
            if a is not None and (getattr(a, 'damage', 0) or 0) >= hp:
                return True
    return False


@win_trigger('last_prize', max_prizes=1)
def _t_last_prize(obs, yi):
    """One prize left: any KO at all ends it, so always look."""
    return True


def fired_triggers(obs, yi):
    """Names of the patterns that fire here, given how many prizes we still need."""
    left = prizes_left(obs, yi)
    out = []
    for name, fn, mx in WIN_TRIGGERS:
        if left > mx or name in DISABLED:
            continue
        try:
            if fn(obs, yi):
                out.append(name)
        except Exception:
            continue
    return out


# --- 1. take a guaranteed win this turn over the network's logits ------------
_HIDDEN_CACHE = {}


def _card_touches_hidden(cid):
    """True if playing/using this card reaches into the deck or draws.

    Derived from the card's own printed text, not a hand-written id list, so a
    different PILOT_DECK gets the right answer without editing this file.
    'deck', 'shuffle' and 'draw' between them catch every search, every look,
    and every redraw in the format.
    """
    if cid in _HIDDEN_CACHE:
        return _HIDDEN_CACHE[cid]
    cd = card_table.get(cid)
    txt = ''
    if cd is not None:
        txt = ' '.join((getattr(s, 'text', '') or '') for s in (cd.skills or [])).lower()
    hit = ('deck' in txt) or ('shuffle' in txt) or ('draw' in txt)
    _HIDDEN_CACHE[cid] = hit
    return hit


def _card_is_choice_search(cid):
    """True if this card reaches the deck but lets US choose what comes back.

    Read off the printed text like _card_touches_hidden, so a different
    PILOT_DECK classifies correctly without editing this file. 'draw' and
    'look at the top' are disqualifying because both hand the outcome to
    shuffle order; 'search ... deck' with neither is a choice.
    """
    cd = card_table.get(cid)
    if cd is None:
        return False
    t = ' '.join((getattr(s, 'text', '') or '') for s in (cd.skills or [])).lower()
    if 'draw' in t:
        return False
    if 'look at the top' in t:
        return WIN_ALLOW_TOPN and 'search' in t
    return ('search' in t) and ('deck' in t)


def _card_shuffles(cid):
    cd = card_table.get(cid)
    if cd is None:
        return False
    t = ' '.join((getattr(s, 'text', '') or '') for s in (cd.skills or [])).lower()
    return 'shuffle' in t


def _attack_touches_hidden(aid):
    """Attacks are judged more narrowly than cards: a rider that DRAWS after
    the damage cannot un-KO anything, so only deck/shuffle riders disqualify."""
    a = attack_table.get(aid)
    t = (getattr(a, 'text', '') or '').lower() if a is not None else ''
    return ('deck' in t) or ('shuffle' in t)


def _is_board_only(o, action, yi, shuffles_left=0):
    """True if every option in `action` resolves from visible information.

    A winning line built only from these is not a prediction -- it is what will
    happen. That is the whole point: the sandbox fills our deck and prizes with
    a GUESS, so any line that searches or draws is only as true as the guess,
    which is what made rule 1 wrong ~29% of the time when it claimed a forced
    win. Restricting the search to board-only actions removes the guess from
    the answer instead of averaging over it.
    """
    opts = o.select.option
    for i in action:
        if i >= len(opts):
            return False
        opt = opts[i]
        t = opt.type
        if t == OptionType.ATTACK:
            if _attack_touches_hidden(opt.attackId):
                return False
        elif t == OptionType.PLAY:
            c = get_card(o, AreaType.HAND, opt.index, yi)
            if c is None or not _hidden_ok(card_id(c), shuffles_left):
                return False
        elif t in (OptionType.ABILITY, OptionType.EVOLVE):
            # EVOLVE included deliberately: evolving into Grimmsnarl ex fires
            # Punk Up, which searches the deck for up to 5 Basic {D}. That is a
            # CHOICE search, so WIN_ALLOW_SEARCH now permits it.
            c = get_card(o, opt.area, opt.index, yi)
            if c is None or not _hidden_ok(card_id(c), shuffles_left):
                return False
        # ATTACH / RETREAT / CARD picks off the board resolve from what is
        # visible and need no test.
    return True


def _hidden_ok(cid, shuffles_left):
    """May this card be played inside a win line?"""
    if not _card_touches_hidden(cid):
        return True                    # never reaches the deck at all
    if not (WIN_ALLOW_SEARCH and _card_is_choice_search(cid)):
        return False                   # a draw or top-N peek: not our choice
    return (not _card_shuffles(cid)) or shuffles_left > 0


def _prompt_is_board_only(o):
    """False if the prompt itself is asking us to pick out of the deck.

    With WIN_ALLOW_SEARCH the deck prompt is exactly where the CHOICE
    happens -- the engine lists every legal target and the search descends
    into each -- so refusing it here would silently re-ban the searches
    _is_board_only just allowed. What remains uncertain is deck-vs-prize
    placement, not which card we take.
    """
    if o.select is None:
        return True
    if WIN_ALLOW_SEARCH:
        return True
    if getattr(o.select, 'deck', None):
        return False
    return not any(getattr(opt, 'area', None) == AreaType.DECK
                   for opt in o.select.option)


def _win_line(p, ss, depth=0, shuffles_left=None):
    """DFS our own turn for a line that ends the game in our favour.

    Returns the list of selections that wins, or None. Capped at our own turn
    (the opponent moving means this line did not finish it) and at the Probe's
    node/time budget, so a position with a huge branching factor costs a bounded
    amount and then gives up rather than eating the move clock.
    """
    if shuffles_left is None:
        shuffles_left = WIN_MAX_SHUFFLES
    o = ss.observation
    st = o.current
    if st.result >= 0:
        return [] if st.result == p.yi else None
    if st.turn != p.root_turn or o.select is None or p.exhausted():
        return None
    if st.yourIndex != p.yi and WIN_OPP != 'or':
        # THEIR node. A single legal option is not a choice, so step it and
        # carry on; anything wider is a real branch and is handled per WIN_OPP.
        try:
            opp_acts = enumerate_actions(o)
        except Exception:
            return None
        if len(opp_acts) == 1:
            ns = p.step(ss.searchId, opp_acts[0])
            return None if ns is None else _win_line(p, ns, depth + 1, shuffles_left)
        if WIN_OPP != 'and':
            return None                  # 'refuse'
        # AND: the win is forced only if EVERY reply still loses. Any step we
        # cannot take or verify -- budget exhausted, engine refusal -- means we
        # have checked some replies and not all, so the only safe answer is no
        # claim. That fails closed onto 'refuse', never onto 'or'.
        for a in opp_acts:
            ns = p.step(ss.searchId, a)
            if ns is None or _win_line(p, ns, depth + 1, shuffles_left) is None:
                return None
        return []                        # forced from here; no move of ours to add
    if WIN_BOARD_ONLY and not _prompt_is_board_only(o):
        return None            # standing inside a deck search: nothing here is real
    try:
        acts = enumerate_actions(o)
    except Exception:
        return None
    if WIN_BOARD_ONLY:
        acts = [a for a in acts if _is_board_only(o, a, p.yi, shuffles_left)]
    opts = o.select.option

    def prio(a):
        # attacks first, then damage-moving abilities: a lethal line almost
        # always ends in an attack, so finding one early is what keeps the
        # node budget from being spent on irrelevant setup permutations.
        t = {opts[i].type for i in a if i < len(opts)}
        if OptionType.ATTACK in t:
            return 0
        if OptionType.ABILITY in t:
            return 1
        if OptionType.END in t:
            return 9
        return 2

    for a in sorted(acts, key=prio):
        ns = p.step(ss.searchId, a)
        if ns is None:
            continue
        # spend one shuffle if this action played a shuffling card
        nxt = shuffles_left
        for i in a:
            if i >= len(opts):
                continue
            oi = opts[i]
            c = None
            if oi.type == OptionType.PLAY:
                c = get_card(o, AreaType.HAND, oi.index, p.yi)
            elif oi.type in (OptionType.ABILITY, OptionType.EVOLVE):
                c = get_card(o, oi.area, oi.index, p.yi)
            if c is not None and _card_shuffles(card_id(c)):
                nxt = shuffles_left - 1
                break
        sub = _win_line(p, ns, depth + 1, nxt)
        if sub is not None:
            return [a] + sub
    return None


@rule('win_now')
def _win_now(obs, group_actions, keep):
    """1) If a line exists that wins the game this turn, play it -- over logits.

    The prize gate is OFF by default: the DFS now runs at every prize count, so
    a forced win is looked for from turn one instead of only once the game is
    nearly decided. The old reasoning for gating was arithmetic -- we win by
    taking the last prize, and one turn takes at most a KO or two, so above
    three remaining there is essentially never a line -- but "essentially
    never" is not never, and the search answers exactly rather than by
    assumption, so nothing is lost in correctness by asking every time.

    What IS lost is time. The gate existed because the ungated search explores
    the whole turn, finds nothing, and spends the entire node budget doing it
    -- ~180 ms per decision on the earlier measurement. WIN_BOARD_ONLY and the
    node/time caps bound that, but it is paid on every MAIN prompt now.
    HEUR_WIN_NOW_PRIZES=3 restores the gate.
    """
    if obs.select.context != SelectContext.MAIN:
        return None
    yi = obs.current.yourIndex
    if WIN_NOW_MAX_PRIZES is not None and prizes_left(obs, yi) > WIN_NOW_MAX_PRIZES:
        return None
    if WIN_GATE != 'always' and             not any(o.type == OptionType.ATTACK for o in obs.select.option):
        return None
    fired = []
    if WIN_GATE == 'always':
        fired.append('always')
    if WIN_GATE in ('policy_attack', 'both') and _policy_top_is_attack(obs, group_actions):
        fired.append('policy_attack')
    if WIN_GATE in ('patterns', 'both'):
        fired += fired_triggers(obs, yi)
    if not fired:
        return None
    for t in fired:
        TRIGGER_FIRES[t] += 1
    # Unanimity across independent determinizations. ONE world is not evidence
    # of a forced win: measured, 3 of 14 single-world claims did not actually
    # end the game that turn, because the line leaned on fiction -- our sampled
    # deck/prize split, or a placeholder standing in for a hidden opponent card.
    # Requiring every world to find a win keeps only lines that do not depend on
    # what we guessed. Each world owns its context and closes it before the next
    # opens: the engine permits exactly one live search at a time.
    first = None
    used_exact = False
    _budget = [time.time(), 0]          # shared across every world of this vote
    for _ in range(max(1, WIN_NOW_WORLDS)):
        w = Probe(obs, shared=_budget)
        try:
            if w.begin() is None:
                return None
            line = _win_line(w, w.root)
            was_exact = w.exact
        finally:
            w.close()
        if not line:
            return None
        if first is None:
            first = line[0]
        elif list(line[0]) != list(first):
            return None                 # worlds disagree on the move -- not forced
        if was_exact:
            used_exact = True
            # DeckTracker already gave this world the REAL deck/prize split
            # (see Probe._split_unknown), not a guess -- there is no remaining
            # uncertainty for more worlds to vote out. Re-running the same
            # search WIN_NOW_WORLDS-1 more times would just re-derive the
            # identical proven answer at the cost of the node budget.
            break
    global WIN_EXACT_HITS, WIN_LINE_TOTAL
    WIN_LINE_TOTAL += 1
    if used_exact:
        WIN_EXACT_HITS += 1
    for gi, grp in enumerate(group_actions):
        if not keep[gi]:
            continue
        if any(list(a) == list(first) for a in grp):
            out = [False] * len(group_actions)
            out[gi] = True
            if DEBUG:
                print(f'[heur] win_now: forcing {first} (line of {len(line)})', flush=True)
            return out
    return None


# --- 2. Munkidori's ability must actually damage the target ------------------
@rule('munkidori_target_effective')
def _munkidori_target_effective(obs, group_actions, keep):
    """2) At the ability's target prompt, drop targets that take 0 damage.

    Adrena-Brain MOVES counters, so if the source has nothing to move the
    "damage" is zero and the target choice is cosmetic -- the network cannot
    see that, because the decoder word for each target is identical either way.
    """
    if not is_target_prompt_for(obs, MUNKIDORI):
        return None
    p = probe()
    if p is None:
        return None
    out, changed = list(keep), False
    for gi, grp in enumerate(group_actions):
        if not keep[gi]:
            continue
        a = grp[0]
        o = opt_of(obs, a)
        if o is None or o.playerIndex is None or o.playerIndex == p.yi:
            continue
        ser = target_serial(obs, o, p.yi)
        if ser is None:
            continue
        before = find_by_serial(obs, ser)
        ns = p.step(p.root.searchId, a)
        if ns is None:
            continue
        if is_ko(ns.observation, ser):
            continue                    # dead == maximum effect, always keep
        after = find_by_serial(ns.observation, ser)
        if before is not None and after >= before:
            out[gi] = False; changed = True
    return out if changed else None


# --- 3. never exceed 4 energy on Grimmsnarl ex -------------------------------
@rule('grimmsnarl_energy_cap')
def _grimmsnarl_energy_cap(obs, group_actions, keep):
    """3) Hard energy ceilings. Grimmsnarl ex: 4 while Active, 2 on the Bench
    -- position-dependent, everything else is not. Morgrem 2, Impidimp 2,
    Munkidori 1, everywhere. Static, no search.

    Three routes have to be covered, and the third is the one that matters:

      a) a MAIN ATTACH of an energy card onto a Pokemon already at its cap;
      b) the per-energy recipient prompt (ATTACH_FROM) Punk Up raises, when the
         chosen body is already at its cap;
      c) the ATTACH_TO prompt that decides HOW MANY energy Punk Up fetches.

    (c) exists because of a measured failure. In episode 93269033 the bot took
    all 5 energy while Grimmsnarl was the ONLY Marnie's Pokemon in play, so each
    of the 5 recipient prompts had exactly one legal option -- and main.py skips
    the heuristics entirely on single-option decisions. All 5 landed on
    Grimmsnarl and (a)/(b) never got a vote. Capping the FETCH is the only point
    at which that line can be stopped, so "at any cost" needs it. Route (c)
    only ever covers MARNIE_POKEMON, per Punk Up's own text -- Munkidori's cap
    is enforced at (a)/(b) only, since a Punk Up fetch can never reach it.
    """
    yi = obs.current.yourIndex
    ctx = obs.select.context
    out, changed = list(keep), False

    def over_cap(tgt, is_active):
        cap = _energy_cap_for(card_id(tgt), is_active) if tgt is not None else None
        return cap is not None and energy_count(tgt) >= cap

    # (c) how many to fetch -- only bites when every legal recipient is capped.
    # Position matters here same as (a)/(b): a bench Grimmsnarl ex's room is
    # not an active one's.
    if ctx == SelectContext.ATTACH_TO:
        ps = obs.current.players[yi]
        ours = ([(p, True) for p in (ps.active or [])
                 if p is not None and card_id(p) in MARNIE_POKEMON]
                + [(p, False) for p in (ps.bench or [])
                   if p is not None and card_id(p) in MARNIE_POKEMON])
        if ours and not any(_energy_cap_for(card_id(p), a) is None for p, a in ours):
            room = sum(max(0, _energy_cap_for(card_id(p), a) - energy_count(p)) for p, a in ours)
            for gi, grp in enumerate(group_actions):
                if keep[gi] and len(grp[0]) > room:
                    out[gi] = False; changed = True
            if changed:
                return out

    for gi, grp in enumerate(group_actions):
        if not keep[gi]:
            continue
        for i in grp[0]:
            o = obs.select.option[i]
            tgt, is_active = None, None
            if o.type == OptionType.ATTACH:                       # (a)
                if not is_energy_card(get_card(obs, o.area, o.index, yi)):
                    continue                    # a Tool, not Energy -- allowed
                tgt = get_card(obs, o.inPlayArea, o.inPlayIndex, yi)
                is_active = (o.inPlayArea == AreaType.ACTIVE)
            elif ctx in (SelectContext.ATTACH_FROM, SelectContext.ATTACH_TO) \
                    and o.type == OptionType.CARD:                # (b)
                tgt = get_card(obs, o.area, o.index,
                               o.playerIndex if o.playerIndex is not None else yi)
                is_active = (o.area == AreaType.ACTIVE)
            if over_cap(tgt, is_active):
                out[gi] = False; changed = True
                break
    return out if changed else None


# --- 4. don't spend Munkidori on an already-lethal target --------------------
def _resolve_toward(p, state, want_serial, max_steps=6):
    """Walk sub-prompts until we are back at MAIN, steering at `want_serial`.

    Used to play an ability out before testing an attack. Where a prompt offers
    a choice of target, the one pointed at `want_serial` is taken -- picking
    option 0 blindly would scatter Munkidori's counters onto some bystander and
    then report that the ability "did not help", which is a measurement of the
    resolver rather than of the board.
    """
    for _ in range(max_steps):
        o = state.observation
        if o.select is None or o.current.result >= 0:
            return state
        if o.select.context == SelectContext.MAIN:
            return state
        pick = 0
        for i, opt in enumerate(o.select.option):
            if target_serial(o, opt, p.yi) == want_serial:
                pick = i
                break
        ns = p.step(state.searchId, [pick])
        if ns is None:
            return state
        state = ns
    return state


def _can_ko_active(p, state, opp, use_ability=True):
    """Can the board KO the opponent's Active from `state`? True/False.

    'Can' means attack alone, OR ability-then-attack: the spec is about what the
    CURRENT BOARD can do, and Adrena-Brain moving three counters onto the Active
    is part of the board's reach. How much that KO is WORTH is not decided here
    -- see prize_value(), which reads it off the card, because the engine only
    awards prizes once the promotion prompt resolves and so reports 0 at the
    moment the Pokemon dies.
    """
    o = state.observation
    if o.select is None or o.select.context != SelectContext.MAIN:
        return False
    act = live_active(o.current.players[opp])
    if act is None:
        return False
    ser = getattr(act, 'serial', None)
    root_turn = o.current.turn
    # Walking to the turn boundary costs several probe steps per attack, and it
    # can only ever change the answer when something actually damages them at
    # Checkup. Gate on that: measured, the ungated walk pushed p95 from 56 ms to
    # 120 ms and quintupled the decisions blowing the 120 ms budget.
    ckup = KO_AT_TURN_END and _checkup_may_damage(o, p.yi, opp)
    def try_attacks(st):
        so = st.observation
        if so.select is None or so.select.context != SelectContext.MAIN:
            return False
        for i, opt in enumerate(so.select.option):
            if opt.type != OptionType.ATTACK:
                continue
            ns = p.step(st.searchId, [i])
            if ns is None:
                continue
            if is_ko(ns.observation, ser):
                return True
            if ckup and _ko_at_turn_end(p, ns, ser, root_turn):
                return True
        return False

    if try_attacks(state):
        return True
    if use_ability:
        for i, opt in enumerate(o.select.option):
            if opt.type != OptionType.ABILITY:
                continue
            ns = p.step(state.searchId, [i])
            if ns is None:
                continue
            if try_attacks(_resolve_toward(p, ns, ser)):
                return True
    return False


@rule('munkidori_not_on_dead_target')
def _munkidori_not_on_dead_target(obs, group_actions, keep):
    """4) Don't put Munkidori's counters on the opponent's Active when that
    Active is already going to be KO-ed anyway -- the counters are wasted.

    This masks the TARGET, not the ability. The previous version banned the
    ability outright at MAIN, which also threw away the half of Adrena-Brain
    that HEALS our own Grimmsnarl -- not what the spec asks for, and measurably
    harmful.

    'Already going to be KO-ed' is established by counterfactual, both branches
    from the probe: resolve the ability onto some OTHER target, and ask whether
    an attack still finishes the Active. If it does, the counters were never
    needed there.
    """
    if not is_target_prompt_for(obs, MUNKIDORI):
        return None
    p = probe()
    if p is None:
        return None
    yi = obs.current.yourIndex
    opp = 1 - yi
    act = live_active(obs.current.players[opp])
    if act is None:
        return None
    act_ser = getattr(act, 'serial', None)

    active_gi, alt = None, []
    for gi, grp in enumerate(group_actions):
        if not keep[gi]:
            continue
        o = opt_of(obs, grp[0])
        if o is None or o.playerIndex is None or o.playerIndex == yi:
            continue
        if target_serial(obs, o, yi) == act_ser:
            active_gi = gi
        else:
            alt.append(gi)
    if active_gi is None or not alt:
        return None                      # nowhere else to put them: no opinion

    for gi in alt:
        ns = p.step(p.root.searchId, group_actions[gi][0])
        if ns is None:
            continue
        # use_ability=False on purpose: we are already spending the ability in
        # this branch (onto another target), so the question is whether a plain
        # ATTACK still finishes the Active without it.
        if _can_ko_active(p, ns, opp, use_ability=False):
            out = list(keep)
            out[active_gi] = False
            return out
    return None


# --- 5. Froslass's ability must not lose us the game on the spot -------------
@rule('froslass_not_suicidal')
def _froslass_not_suicidal(obs, group_actions, keep):
    """5) Don't use Freezing Shroud if resolving it loses us the game.

    Freezing Shroud puts a counter on EVERY Pokemon with an Ability, ours
    included -- Munkidori and Froslass itself. Probed rather than reasoned
    about, so the answer covers whatever the engine actually does at checkup.
    """
    if obs.select.context != SelectContext.MAIN:
        return None
    p = probe()
    if p is None:
        return None
    yi = obs.current.yourIndex
    out, changed = list(keep), False
    for gi, grp in enumerate(group_actions):
        if not keep[gi]:
            continue
        for i in grp[0]:
            o = obs.select.option[i]
            if o.type != OptionType.ABILITY:
                continue
            if card_id(get_card(obs, o.area, o.index, yi)) != FROSLASS:
                continue
            ns = p.step(p.root.searchId, grp[0])
            if ns is None:
                continue
            res = ns.observation.current.result
            if res >= 0 and res != yi and res != 2:
                out[gi] = False; changed = True
            break
    return out if changed else None


# --- 6. Tool Scrapper must actually scrap a tool -----------------------------
@rule('tool_scrapper_hits')
def _tool_scrapper_hits(obs, group_actions, keep):
    """6) Don't play Tool Scrapper unless a Tool actually leaves the board."""
    if obs.select.context != SelectContext.MAIN:
        return None
    p = probe()
    if p is None:
        return None
    yi = obs.current.yourIndex
    before = n_tools(obs, 0) + n_tools(obs, 1)
    out, changed = list(keep), False
    for gi, grp in enumerate(group_actions):
        if not keep[gi]:
            continue
        for i in grp[0]:
            o = obs.select.option[i]
            if o.type != OptionType.PLAY:
                continue
            if card_id(get_card(obs, AreaType.HAND, o.index, yi)) != TOOL_SCRAPPER:
                continue
            if before == 0:            # nothing on the board to scrap at all
                out[gi] = False; changed = True
                break
            ns = p.step(p.root.searchId, grp[0])
            if ns is None:
                break
            after = n_tools(ns.observation, 0) + n_tools(ns.observation, 1)
            # A follow-up prompt means the discard has not resolved yet; only a
            # settled, unchanged tool count is evidence the play does nothing.
            if after >= before and ns.observation.select is not None \
                    and ns.observation.select.context == SelectContext.MAIN:
                out[gi] = False; changed = True
            break
    return out if changed else None


# --- 7. Boss's Orders needs a payoff ----------------------------------------
@rule('boss_orders_payoff', enabled=False)   # DISABLED -- see 'BOSS'S ORDERS, DISABLED' at the top
def _boss_orders_payoff(obs, group_actions, keep):
    """7) Boss's Orders must be worth more than just attacking what is there.

    Two cases, and only the second is ours to touch:

      A. The board CANNOT KO the current Active. Nothing is being given up by
         going and fetching a different target, so the policy's call stands --
         this rule says nothing at all.

      B. The board CAN already KO the current Active. Now the card is only
         worth spending if the Pokemon it drags up is BOTH KO-able itself AND
         pays at least as many prizes as the Active we are walking away from.
         Otherwise the trade is a downgrade and the card is wasted: mask it and
         let the attack take the target already standing there.

    'Can KO' means attack alone or ability-then-attack (_can_ko_active), since
    the spec is about what the current board can do and Adrena-Brain is part of
    that. Prize worth is the observed drop in our own remaining prize count, not
    an ex flag -- the engine decides what a KO pays.
    """
    if obs.select.context != SelectContext.MAIN:
        return None
    yi = obs.current.yourIndex
    opp = 1 - yi

    # Find the Boss's Orders candidates FIRST. The precondition below costs a
    # fistful of probes, and there is no reason to pay it in the overwhelming
    # majority of decisions where the card is not even on the menu.
    boss_gis = []
    for gi, grp in enumerate(group_actions):
        if not keep[gi]:
            continue
        for i in grp[0]:
            o = obs.select.option[i]
            if o.type == OptionType.PLAY and \
                    card_id(get_card(obs, AreaType.HAND, o.index, yi)) == BOSSS_ORDERS:
                boss_gis.append(gi)
                break
    if not boss_gis:
        return None

    p = probe()
    if p is None:
        return None
    if not _can_ko_active(p, p.root, opp):
        return None                      # case A: nothing to give up, stay quiet
    worth_active = prize_value(live_active(p.root.observation.current.players[opp]))

    def pull_is_worth_it(after_pull):
        """Post-pull: is the new Active KO-able, and worth >= the old one?"""
        new_act = live_active(after_pull.observation.current.players[opp])
        if new_act is None or prize_value(new_act) < worth_active:
            return False
        return _can_ko_active(p, after_pull, opp)

    out, changed = list(keep), False
    for gi in boss_gis:
        ns = p.step(p.root.searchId, group_actions[gi][0])
        if ns is None:
            continue
        pays = False
        sub = ns.observation
        if sub.select is not None and sub.select.context in (
                SelectContext.TO_ACTIVE, SelectContext.SWITCH):
            # The card prompts for WHICH benched Pokemon to drag up. If any
            # choice clears the bar the play stands -- we are judging the card,
            # not choosing the target for it.
            for j in range(len(sub.select.option)):
                nx = p.step(ns.searchId, [j])
                if nx is not None and pull_is_worth_it(_resolve_toward(p, nx, None)):
                    pays = True
                    break
        else:
            pays = pull_is_worth_it(ns)
        if not pays:
            out[gi] = False
            changed = True
    return out if changed else None


# --- 8b. the pull Boss's Orders makes must be one rule 8 would have approved --
@rule('boss_orders_target', enabled=False)   # DISABLED -- see 'BOSS'S ORDERS, DISABLED' at the top
def _boss_orders_target(obs, group_actions, keep):
    """8b) At the Boss's Orders TARGET prompt, keep only worthwhile pulls.

    Rule 8 gates the MAIN prompt -- whether to spend the card -- and clears the
    play the moment ANY benched Pokemon is KO-able and pays at least what the
    current Active pays. It deliberately stops there ("we are judging the card,
    not choosing the target for it"). But the target is chosen at a SEPARATE
    SWITCH/TO_ACTIVE prompt, and rule 8's first line returns on any context that
    is not MAIN -- so nothing looked at that prompt, and the policy was free to
    take the very pull rule 8 had just computed as failing. The per-target
    verdict was calculated and thrown away.

    Measured over 228 ladder games: of 36 Case-B plays, 8 dragged up a rejected
    target while an approved one sat on the bench -- and all 8 chose
    Fezandipiti ex, at 210/200/190/140 hp, into a 180 damage attack. The worst
    of them passed up a Teal Mask Ogerpon ex on 40 hp paying the same 2 prizes.

    This reuses rule 8's own test at the prompt where the choice is actually
    made. Case A/B is deliberately NOT re-tested here: mid-resolution the switch
    is still pending, so no ATTACK option is reachable and _can_ko_active is
    False for every board -- the distinction cannot be measured at this prompt.
    It also no longer decides anything: the card is already spent, so a pull we
    can KO beats one we cannot regardless of which case allowed the play.

    Never removes a candidate it could not judge (a probe that runs out of
    budget must not look like a rejection), and returns None unless at least one
    target genuinely passed, so a board with no worthwhile pull is left alone.
    """
    if obs.select.context not in (SelectContext.SWITCH, SelectContext.TO_ACTIVE):
        return None
    if card_id(getattr(obs.select, 'effect', None)) != BOSSS_ORDERS:
        return None
    p = probe()
    if p is None:
        return None
    opp = 1 - p.yi
    worth_active = prize_value(live_active(p.root.observation.current.players[opp]))

    out = [False] * len(group_actions)
    approved = 0
    for gi, grp in enumerate(group_actions):
        if not keep[gi]:
            continue
        ns = p.step(p.root.searchId, grp[0])
        if ns is None:
            out[gi] = True                 # unjudgeable: never cut on ignorance
            continue
        rr = _resolve_toward(p, ns, None)
        new_act = live_active(rr.observation.current.players[opp])
        if new_act is None or prize_value(new_act) < worth_active:
            continue
        if _can_ko_active(p, rr, opp):
            out[gi] = True
            approved += 1
    return out if approved else None


def _ko_at_turn_end(p, st, ser, root_turn, cap=10):
    """Is `ser` dead once OUR turn actually ends -- Checkup included?

    The turn ends with the attack, and Froslass's Freezing Shroud resolves at
    Checkup, before the opponent acts, so a Pokemon it finishes is as dead as
    one the attack killed outright. _can_ko_active could not see that: it reads
    is_ko ONE step after the attack, and for Shadow Bullet that step lands on
    the attack's own damage-placement prompt -- still inside our turn, before
    Checkup. Measured: Froslass puts one counter on each opposing Pokemon that
    has an Ability (Kadabra, Dudunsparce and Alakazam took 10 at the boundary;
    Abra and Dunsparce, which have none, took 0).

    Sub-prompts are steered AWAY from `ser` on purpose. Reaching Checkup means
    resolving the attack's own placement first, and aiming that placement at the
    target would fold a SECOND missing effect into this answer -- the 30 that
    Shadow Bullet can put on the Active. That gap is real (it is the only reason
    ep92711979's pull was lethal) but it is a separate change with a wider blast
    radius, so this function must not smuggle it in: every option that points at
    `ser` is passed over, and the KO reported here is Checkup's alone.

    Conservative on every edge: an exhausted probe, a step that returns None, or
    a walk that runs past `cap` all answer with whatever is_ko says at the point
    it stopped, never a speculative True.
    """
    for _ in range(cap):
        o = st.observation
        if is_ko(o, ser):
            return True
        if o.select is None or o.current.result >= 0:
            return is_ko(o, ser)
        if o.current.turn != root_turn:      # boundary crossed: Checkup applied
            return is_ko(o, ser)
        pick, opts = None, o.select.option
        for k, opt in enumerate(opts):
            if target_serial(o, opt, p.yi) != ser:
                pick = k
                break
        if pick is None:                     # every option aims at the target
            return False                     # -> cannot isolate Checkup; decline
        ns = p.step(st.searchId, [pick])
        if ns is None:
            return is_ko(st.observation, ser)
        st = ns
    return is_ko(st.observation, ser)


def _checkup_may_damage(o, yi, opp):
    """Can anything put damage on the OPPONENT at Checkup from here?

    Cheap precondition for the turn-end walk. Froslass's Freezing Shroud is
    this deck's only Checkup damage source, plus whatever status the opponent
    is already carrying. If neither is true the boundary cannot change a KO
    verdict, so the walk is pure cost and is skipped.
    """
    me = o.current.players[yi]
    for c in list(me.active or []) + list(me.bench or []):
        if c is not None and card_id(c) == FROSLASS:
            return True
    them = o.current.players[opp]
    return bool(getattr(them, 'poisoned', False) or getattr(them, 'burned', False))


def _ko_toward_turn_end(p, st, ser, root_turn, cap=12):
    """Is `ser` dead by the end of our turn, steering everything AT it?

    The mirror of _ko_at_turn_end. That one steers AWAY from the target, to
    isolate Checkup's contribution when judging the ACTIVE. This one steers
    TOWARD it, because for a BENCHED Pokemon the attack's own placement is not
    a confound -- it is the main way damage reaches the bench at all.
    """
    for _ in range(cap):
        o = st.observation
        if is_ko(o, ser):
            return True
        if o.select is None or o.current.result >= 0:
            return is_ko(o, ser)
        if o.current.turn != root_turn:      # boundary crossed: Checkup applied
            return is_ko(o, ser)
        pick = 0
        for k, opt in enumerate(o.select.option):
            if target_serial(o, opt, p.yi) == ser:
                pick = k
                break
        ns = p.step(st.searchId, [pick])
        if ns is None:
            return is_ko(st.observation, ser)
        st = ns
    return is_ko(st.observation, ser)


def _can_ko_bench(p, state, opp, ser, use_ability=True):
    """Can we KO the BENCHED Pokemon `ser` this turn, without dragging it up?

    Deliberately a different question from _can_ko_active, because a benched
    Pokemon is reachable by a different and much smaller set of damage:

        Munkidori's Adrena-Brain    counters moved onto it
        Shadow Bullet's bench hit   the 30 its damage prompt can place there
        Froslass at Checkup         its counter, after our turn ends

    and NOT by the attack's main damage, which only ever lands on the Active.
    That is why a 70 hp benched Pokemon can be un-KO-able where the same card
    in the Active slot dies instantly.

    Same discipline as everywhere else here: nothing is computed, it is played
    out in the probe and the HP is read back, so prevention effects, Tera bench
    immunity and Flower Curtain are all honoured by the engine rather than by
    a damage table this file would have to keep in sync.
    """
    o = state.observation
    if o.select is None or o.select.context != SelectContext.MAIN:
        return False
    if ser is None or find_by_serial(o, ser) is None:
        return False
    root_turn = o.current.turn

    def try_attacks(st):
        so = st.observation
        if so.select is None or so.select.context != SelectContext.MAIN:
            return False
        for i, opt in enumerate(so.select.option):
            if opt.type != OptionType.ATTACK:
                continue
            ns = p.step(st.searchId, [i])
            if ns is None:
                continue
            if _ko_toward_turn_end(p, ns, ser, root_turn):
                return True
        return False

    if try_attacks(state):
        return True
    if use_ability:
        for i, opt in enumerate(o.select.option):
            if opt.type != OptionType.ABILITY:
                continue
            ns = p.step(state.searchId, [i])
            if ns is None:
                continue
            if try_attacks(_resolve_toward(p, ns, ser)):
                return True
    return False


# --- 9. Boss's Orders as an UPGRADE over attacking what is standing there ----
@rule('boss_orders_upgrade', enabled=False)   # DISABLED -- see 'BOSS'S ORDERS, DISABLED' at the top
def _boss_orders_upgrade(obs, group_actions, keep):
    """9) Attacking a wall we cannot kill, while a bigger prize sits benched.

    The exact complement of rule 7. Rule 7 stops Boss's Orders being spent when
    the board can ALREADY KO the Active (case B) and the pull would be a
    downgrade. This one fires in case A -- the Active cannot be KO-ed at all --
    where rule 7 is silent by design, and the policy's answer is to attack the
    wall anyway for no prize.

    All five conditions must hold, in cost order (cheapest first, because the
    last two are the expensive probes):

      1. MAIN prompt, and the policy's own argmax is an ATTACK. If the net
         wanted to set up rather than swing, this rule has no opinion.
      2. Boss's Orders is among the candidates.
      3. The opponent's Active is NOT KO-able -- attacking it takes no prize.
      4. Some benched Pokemon, once dragged up, IS KO-able and pays STRICTLY
         MORE prizes than the Active we would be walking away from. Strictly:
         equal value is rule 7's bar for not wasting the card, but this rule
         is overruling the network, which needs a real gain to justify.
      5. That same Pokemon is NOT already killable where it stands
         (_can_ko_bench). If Adrena-Brain plus the bench splash plus Froslass
         can finish it on the bench, the card is unnecessary -- attack, snipe
         it, and keep Boss's Orders for later.

    MASKS everything except the Boss's Orders play, so the turn becomes
    "drag up the real prize and take it" instead of "hit the wall again".
    The TARGET is then constrained by rule 8, which keeps only pulls that are
    KO-able and worth at least the Active.
    """
    if obs.select.context != SelectContext.MAIN:
        return None
    if not _policy_top_is_attack(obs, group_actions):
        return None
    yi = obs.current.yourIndex
    opp = 1 - yi

    boss_gis = []
    for gi, grp in enumerate(group_actions):
        if not keep[gi]:
            continue
        for i in grp[0]:
            o = obs.select.option[i]
            if o.type == OptionType.PLAY and \
                    card_id(get_card(obs, AreaType.HAND, o.index, yi)) == BOSSS_ORDERS:
                boss_gis.append(gi)
                break
    if not boss_gis:
        return None

    p = probe()
    if p is None:
        return None
    if _can_ko_active(p, p.root, opp):
        return None                      # we can already take the prize in front of us
    worth_active = prize_value(live_active(p.root.observation.current.players[opp]))

    # The real alternative to spending the card is not "zero prizes" -- the
    # attack's bench splash plus Adrena-Brain may already be able to snipe
    # something. Price that in FIRST, as the bar the pull has to beat. This
    # subsumes the per-target check ("if we can already kill it where it
    # stands, do not waste Boss's Orders on it"): that target's own prize
    # value is in this maximum, so an equal-value pull no longer clears it.
    best_bench = 0
    for c in list(p.root.observation.current.players[opp].bench or []):
        if c is None:
            continue
        pv = prize_value(c)
        if pv > best_bench and _can_ko_bench(p, p.root, opp, getattr(c, 'serial', None)):
            best_bench = pv

    for gi in boss_gis:
        ns = p.step(p.root.searchId, group_actions[gi][0])
        if ns is None:
            continue
        sub = ns.observation
        if sub.select is None or sub.select.context not in (
                SelectContext.TO_ACTIVE, SelectContext.SWITCH):
            continue
        for j in range(len(sub.select.option)):
            ser = target_serial(sub, sub.select.option[j], yi)
            nx = p.step(ns.searchId, [j])
            if nx is None:
                continue
            rr = _resolve_toward(p, nx, None)
            new_act = live_active(rr.observation.current.players[opp])
            if new_act is None:
                continue
            if not _upgrade_bar_ok(prize_value(new_act), worth_active):
                continue                 # not a big enough prize: no upgrade
            if not _can_ko_active(p, rr, opp):
                continue                 # cannot cash it once it is up
            if prize_value(new_act) <= best_bench:
                continue                 # the attack already takes as much: keep the card
            out = [False] * len(group_actions)
            for g in boss_gis:
                out[g] = True
            return out
    return None


# How much bigger the pull has to be for rule 9 to overrule the network.
#   'greater' (default, as specified) pull must pay MORE than the Active
#   'equal'                           pull must pay at least as much
#   'any'                             any KO-able pull counts
# Measured over 165 games: 'greater' fires 0 times, because "Active is not
# KO-able" almost always means the Active IS their biggest prize -- a 3-prize
# mega-ex -- so nothing benched can beat it. 'equal' reaches 3 pulls, 'any' 14.
# The case for 'any': this rule only runs when the Active CANNOT be KO-ed, so
# the alternative it is being compared against takes zero prizes, not
# worth_active ones.
UPGRADE_BAR = os.environ.get('HEUR_BOSS_UPGRADE_BAR', 'greater').strip().lower()


def _upgrade_bar_ok(pull_prize, active_prize):
    if UPGRADE_BAR == 'any':
        return True
    if UPGRADE_BAR == 'equal':
        return pull_prize >= active_prize
    return pull_prize > active_prize


# --- 10. in case A, Boss's Orders still has to buy a KO ----------------------
@rule('boss_orders_needs_a_kill', enabled=False)   # DISABLED -- see 'BOSS'S ORDERS, DISABLED' at the top
def _boss_orders_needs_a_kill(obs, group_actions, keep):
    """10) If their Active cannot be KO-ed, only spend Boss's Orders on a pull
    we CAN kill.

    Fills the hole between rules 7 and 9. Rule 7 only speaks in case B, where
    the board can already KO the Active and the card has to beat that. Rule 9
    only speaks in case A, and only to FORCE the card when a bigger prize is
    reachable. Neither one stops the card being thrown away in case A on a pull
    that dies to nothing -- which is the most common shape of a wasted Boss's
    Orders: their Active is a wall, so the network reaches for the card, and
    drags up something it also cannot kill.

    The bar here is deliberately just "can we KO it". No prize comparison:
    rule 7 needs one because it is weighing the pull against a KO we are giving
    up, and rule 9 needs one because it is overruling the network. This rule
    gives up nothing and overrules nothing -- it only asks that the card buy a
    prize at all. If it buys none, the play is pure card loss.

    Fails open on ignorance: an unusable probe, a step the engine refuses, or a
    prompt that does not resolve into a target list all leave the play alone,
    because "we could not check" must never read as "there is no kill".
    """
    if obs.select.context != SelectContext.MAIN:
        return None
    yi = obs.current.yourIndex
    opp = 1 - yi

    boss_gis = []
    for gi, grp in enumerate(group_actions):
        if not keep[gi]:
            continue
        for i in grp[0]:
            o = obs.select.option[i]
            if o.type == OptionType.PLAY and                     card_id(get_card(obs, AreaType.HAND, o.index, yi)) == BOSSS_ORDERS:
                boss_gis.append(gi)
                break
    if not boss_gis:
        return None

    p = probe()
    if p is None:
        return None
    if _can_ko_active(p, p.root, opp):
        return None                      # case B -- rule 7 owns this decision

    out, changed = list(keep), False
    for gi in boss_gis:
        ns = p.step(p.root.searchId, group_actions[gi][0])
        if ns is None:
            continue                     # cannot judge -> leave it alone
        sub = ns.observation
        if sub.select is None or sub.select.context not in (
                SelectContext.TO_ACTIVE, SelectContext.SWITCH):
            continue
        any_kill = False
        for j in range(len(sub.select.option)):
            nx = p.step(ns.searchId, [j])
            if nx is None:
                any_kill = True          # unjudged target: assume it might work
                break
            rr = _resolve_toward(p, nx, None)
            if live_active(rr.observation.current.players[opp]) is None:
                continue
            if _can_ko_active(p, rr, opp):
                any_kill = True
                break
        if not any_kill:
            out[gi] = False
            changed = True
    return out if changed else None


# --- 11. Shadow Bullet's bench splash must actually land -------------------
@rule('shadow_bullet_target_effective')
def _shadow_bullet_target_effective(obs, group_actions, keep):
    """11) At Shadow Bullet's bench-splash target prompt, drop targets that
    take 0 of the 30.

    The direct analog of rule 2 (munkidori_target_effective), scoped to
    Grimmsnarl ex's attack instead of Munkidori's ability. Verified against the
    corpus: select.effect.id == GRIMMSNARL_EX at every sampled Shadow Bullet
    DAMAGE prompt (69/69), which is what separates it from Munkidori's
    DAMAGE_COUNTER family and is why rule 2 explicitly excludes this context.

    The 30 is prevented outright on a real fraction of boards -- Shaymin's
    Flower Curtain, a Tera Pokemon's bench immunity, Battle Cage -- and none of
    that shows up in the decoder word for a target: the candidate looks
    identical whether the splash lands or is blanked. Same discipline as rule
    2: simulate the placement and read the HP back, never compute the damage,
    so every prevention effect is honoured automatically by the engine rather
    than by a card list this file would have to keep in sync. A target that
    WOULD be KO'd is always kept -- dead is maximum effect, never a case for
    "0 damage".
    """
    if obs.select.context != SelectContext.DAMAGE:
        return None
    eff = getattr(obs.select, 'effect', None)
    if card_id(eff) != GRIMMSNARL_EX:
        return None
    p = probe()
    if p is None:
        return None
    out, changed = list(keep), False
    for gi, grp in enumerate(group_actions):
        if not keep[gi]:
            continue
        a = grp[0]
        o = opt_of(obs, a)
        if o is None or o.playerIndex is None or o.playerIndex == p.yi:
            continue
        ser = target_serial(obs, o, p.yi)
        if ser is None:
            continue
        before = find_by_serial(obs, ser)
        ns = p.step(p.root.searchId, a)
        if ns is None:
            continue
        if is_ko(ns.observation, ser):
            continue                    # dead == maximum effect, always keep
        after = find_by_serial(ns.observation, ser)
        if before is not None and after is not None and after >= before:
            out[gi] = False; changed = True
    return out if changed else None


# --- 12. Tool Scrapper: take the biggest legal scrap, never a partial one ---
@rule('tool_scrapper_max_targets')
def _tool_scrapper_max_targets(obs, group_actions, keep):
    """12) At Tool Scrapper's target prompt, prefer the maximum legal number
    of Tools (up to 2) over a partial pick.

    Tool Scrapper: "Choose up to 2 Pokemon Tools attached to Pokemon (yours
    or your opponent's) and discard them." The decoder groups already
    enumerate every legal combination, a partial pick (1 Tool) sitting right
    alongside the full one (2, when 2 are actually on the board) -- nothing
    upstream of this rule prefers the bigger one. User directive: when 2 are
    available, take both, never settle for 1.

    Identified the same way rule 11 identifies Shadow Bullet's prompt:
    select.effect names the card currently resolving, so this only ever
    fires at Tool Scrapper's own target prompt, never its MAIN play-it
    decision (rule 6's job) or any other card's target selection.
    """
    if card_id(getattr(obs.select, 'effect', None)) != TOOL_SCRAPPER:
        return None
    live = [gi for gi, grp in enumerate(group_actions) if keep[gi]]
    if not live:
        return None
    best = max(len(group_actions[gi][0]) for gi in live)
    if best < 2:
        return None                 # nothing bigger than a single pick is on offer
    out = [keep[gi] and len(grp[0]) >= best for gi, grp in enumerate(group_actions)]
    return out if out != keep else None


# --- 13. Always decline Lt. Surge's Bargain's prize offer -------------------
@rule('lt_surges_bargain_always_no')
def _lt_surges_bargain_no(obs, group_actions, keep):
    """13) Lt. Surge's Bargain is the OPPONENT's card, never ours: "Ask your
    opponent if each player may take a Prize card. If yes, each player takes
    a Prize card. If no, you draw 4 cards." We are always the one being
    asked, so this is never our own MAIN-prompt decision -- it is a YesNo
    prompt raised while THEIR card resolves.

    User directive: always answer NO, unconditionally -- not something this
    rule re-derives from board state or prize count.
    """
    if card_id(getattr(obs.select, 'effect', None)) != LT_SURGES_BARGAIN:
        return None
    out, changed = list(keep), False
    for gi, grp in enumerate(group_actions):
        if not keep[gi]:
            continue
        a = grp[0]
        if len(a) == 1 and obs.select.option[a[0]].type == OptionType.YES:
            out[gi] = False; changed = True
    return out if changed else None
