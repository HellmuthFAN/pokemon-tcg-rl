# -*- coding: utf-8 -*-
"""Parity gate: does this repo's src/ play EXACTLY like the shipped Kaggle bundle?

    PTCG_AGENT_DIR=<unzipped submission> PTCG_DATA_DIR=<dir with bc_models_v88/ and
    deployment_decks_v88.json> python -m ptcg_rl.tools.parity_check [opponent_slug] [games=2]

Plays real games. At every decision of our seat BOTH agents see the same observation:
  * the shipped one (submission main.py + bc_common_v88.py) makes the move that is played,
  * the repo one (ptcg_rl.agent -> encoding.layout + model) is asked the same question.
Python's `random` is re-seeded identically before each call (the heuristics' lethal
search samples hidden cards), so any difference is a code difference.
Checked per decision: encoder sparse input, decoder sparse input, move logits, chosen move.
Exit code 0 only if every check matched on every decision.
"""
import os, sys, io, json, random, collections, importlib.util
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
SUB = os.environ.get('PTCG_AGENT_DIR', 'submission')
DL = os.environ.get('PTCG_DATA_DIR', 'data')
OPP = sys.argv[1] if len(sys.argv) > 1 else 'dragapult_ex_main'
GAMES = int(sys.argv[2]) if len(sys.argv) > 2 else 2
sys.path.insert(0, SUB)                                   # cg engine + shipped modules
os.environ.setdefault('PTCG_WEIGHTS', os.path.join(SUB, 'grimmsnarl_v88.pth'))

spec = importlib.util.spec_from_file_location('shipped_main', os.path.join(SUB, 'main.py'))
A = importlib.util.module_from_spec(spec); spec.loader.exec_module(A)     # shipped
from ptcg_rl import agent as B                                            # this repo
import numpy as np, torch
from cg.game import battle_start, battle_select, battle_finish
from cg.api import to_observation_class as to_obs


def tap(mod, cap):
    """Record the sparse inputs and logits each agent computes."""
    C = mod.C
    ge, gd = C.get_encoder_input, C.get_decoder_input_new
    def enc(*a, **k):
        sv = ge(*a, **k); cap['enc'] = (list(sv.index), list(sv.value), list(sv.offset)); return sv
    def dec(*a, **k):
        sv, g = gd(*a, **k); cap['dec'] = (list(sv.index), list(sv.value), list(sv.offset)); cap['groups'] = g; return sv, g
    C.get_encoder_input, C.get_decoder_input_new = enc, dec
    real = mod._model
    class Wrap:
        def __call__(self, *t):
            v, p = real(*t); cap['logits'] = p[0].detach().clone(); cap['value'] = float(v.reshape(-1)[0]); return v, p
        def __getattr__(self, k): return getattr(real, k)
    mod._model = Wrap()


capA, capB = {}, {}
tap(A, capA); tap(B, capB)

decks = json.load(open(os.path.join(DL, 'deployment_decks_v88.json'), encoding='utf-8'))['decks']
OPP_DECK = [int(x) for x in decks[OPP]]
om = A.C.CrossplayModel(A.C.NEW_DECODER_SIZE)
om.load_state_dict(torch.load(os.path.join(DL, 'bc_models_v88', OPP + '.pth'), map_location='cpu'), strict=True); om.eval()
otr = {0: A.C.TurnMemory(), 1: A.C.TurnMemory()}; odtr = {0: A.C.DeckTracker(), 1: A.C.DeckTracker()}


def opp_move(oc):
    C = A.C; yi = oc.current.yourIndex; acts = C.enumerate_actions(oc); otr[yi].observe(oc)
    if len(acts) <= 1: mv = acts[0] if acts else []
    else:
        ds = odtr[yi].features(oc, collections.Counter(OPP_DECK))
        e = C.get_encoder_input(oc, OPP_DECK, hist=otr[yi].features(oc, C.card_table), deck_state=ds)
        dsv, g = C.get_decoder_input_new(oc, acts, OPP_DECK)
        with torch.inference_mode():
            _, p = om(*[torch.tensor(x, dtype=t) for x, t in ((e.index, torch.int32), (e.value, torch.float32),
                       (e.offset, torch.int32), (dsv.index, torch.int32), (dsv.value, torch.float32), (dsv.offset, torch.int32))])
        mv = g[int(p[0][:len(g)].argmax())][0]
    if mv:
        try: otr[yi].record_action(oc, mv, C._ATTACK_FEATS)
        except Exception: pass
    return mv


tot = collections.Counter(); worst = 0.0
for game in range(GAMES):
    A.agent({'select': None}); B.agent({'select': None})
    obs, st = battle_start(A.MY_DECK, OPP_DECK); assert st.errorPlayer < 0
    step = 0
    while obs['current']['result'] < 0 and step < 2000:
        oc = to_obs(obs)
        if oc.current.yourIndex == 0:
            capA.clear(); capB.clear()
            seed = 1000 * game + step
            random.seed(seed); mvA = A.agent(obs)
            random.seed(seed); mvB = B.agent(obs)
            tot['decisions'] += 1
            tot['move_equal'] += mvA == mvB
            if 'enc' in capA:
                tot['net_decisions'] += 1
                tot['enc_equal'] += capA['enc'][0] == capB['enc'][0] and capA['enc'][2] == capB['enc'][2] and \
                    np.allclose(capA['enc'][1], capB['enc'][1], atol=0, rtol=0)
                tot['dec_equal'] += capA['dec'] == capB['dec']
                d = float((capA['logits'] - capB['logits']).abs().max())
                worst = max(worst, d); tot['logits_equal'] += d == 0.0
            mv = mvA
        else:
            mv = opp_move(oc)
        obs = battle_select(mv); step += 1
    battle_finish()
    print(f'game {game + 1}: result {obs["current"]["result"]}  ({step} steps)')

ok = (tot['move_equal'] == tot['decisions'] and tot['enc_equal'] == tot['dec_equal'] == tot['logits_equal'] == tot['net_decisions'])
print(json.dumps(dict(tot)), f'max |logit diff| = {worst:.3g}')
print('PARITY', 'PASS' if ok else 'FAIL')
sys.exit(0 if ok else 1)
