# -*- coding: utf-8 -*-
"""One game: the final Kaggle submission (v88 ckpt8 + heuristics, its own agent())
vs a v88 BC opponent. Writes a replay JSON for visualizer.html.

    python play_heuristics_game.py [opponent_slug] [bot_seat 0|1] [seed]

The bot side is driven by the submission's main.py agent() exactly as Kaggle
calls it (deck request first, then the full obs dict incl. search_begin_input).
"""
import os, sys, json, collections, random, importlib.util, io, time

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
HERE = os.path.dirname(os.path.abspath(__file__))
SUB = os.environ.get('PTCG_AGENT_DIR', 'submission')   # unzipped Kaggle bundle
DL = os.environ.get('PTCG_DATA_DIR', 'data')            # bc_models_v88/ + deployment_decks_v88.json
sys.path.insert(0, SUB)
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'

OPP = sys.argv[1] if len(sys.argv) > 1 else 'dragapult_ex_main'
BOT_SEAT = int(sys.argv[2]) if len(sys.argv) > 2 else 0
SEED = int(sys.argv[3]) if len(sys.argv) > 3 else 1
random.seed(SEED)

# --- the submission agent, loaded as a module from its own folder ----------
spec = importlib.util.spec_from_file_location('sub_main', os.path.join(SUB, 'main.py'))
A = importlib.util.module_from_spec(spec)
spec.loader.exec_module(A)
C = A.C                                     # bc_common_v88, same module the agent uses
import torch
from cg.game import battle_start, battle_select, battle_finish, visualize_data
from cg.api import to_observation_class as to_obs

# --- opponent: v88 BC for OPP, piloting its own deployment deck ------------
decks = json.load(open(os.path.join(DL, 'deployment_decks_v88.json'), encoding='utf-8'))['decks']
OPP_DECK = [int(x) for x in decks[OPP]]
assert len(OPP_DECK) == 60
opp_ckpt = os.path.join(DL, 'bc_models_v88', OPP + '.pth')
om = C.CrossplayModel(C.NEW_DECODER_SIZE)
om.load_state_dict(torch.load(opp_ckpt, map_location='cpu'), strict=True)
om.eval()
otr = {0: C.TurnMemory(), 1: C.TurnMemory()}
odtr = {0: C.DeckTracker(), 1: C.DeckTracker()}
OPP_CTR = collections.Counter(OPP_DECK)
print(f'[opp] {OPP} BC <- {opp_ckpt}')


def opp_move(oc):
    yi = oc.current.yourIndex
    acts = C.enumerate_actions(oc)
    otr[yi].observe(oc)
    if len(acts) <= 1:
        mv = acts[0] if acts else []
    else:
        ds = odtr[yi].features(oc, OPP_CTR)
        enc = C.get_encoder_input(oc, OPP_DECK, hist=otr[yi].features(oc, C.card_table), deck_state=ds)
        dec, groups = C.get_decoder_input_new(oc, acts, OPP_DECK)
        with torch.inference_mode():
            _, pol = om(torch.tensor(enc.index, dtype=torch.int32), torch.tensor(enc.value, dtype=torch.float32),
                        torch.tensor(enc.offset, dtype=torch.int32), torch.tensor(dec.index, dtype=torch.int32),
                        torch.tensor(dec.value, dtype=torch.float32), torch.tensor(dec.offset, dtype=torch.int32))
        mv = groups[int(pol[0][:len(groups)].argmax())][0]
    if mv:
        try:
            otr[yi].record_action(oc, mv, C._ATTACK_FEATS)
        except Exception:
            pass
    return mv


# --- game -------------------------------------------------------------------
bot_deck = A.agent({'select': None})        # deck request, resets per-game state
decks_by_seat = [None, None]
decks_by_seat[BOT_SEAT] = bot_deck
decks_by_seat[1 - BOT_SEAT] = OPP_DECK
obs, st = battle_start(decks_by_seat[0], decks_by_seat[1])
assert st.errorPlayer < 0, f'battle_start failed: errorPlayer={st.errorPlayer}'

t0 = time.time(); n = {0: 0, 1: 0}; slow = 0.0
for step in range(2000):
    if obs['current']['result'] >= 0:
        break
    oc = to_obs(obs)
    yi = oc.current.yourIndex
    if yi == BOT_SEAT:
        t = time.time()
        mv = A.agent(obs)
        slow = max(slow, time.time() - t)
    else:
        mv = opp_move(oc)
    n[yi] += 1
    obs = battle_select(mv)

vis = json.loads(visualize_data())          # before battle_finish frees the context
res = obs['current']['result']
turn = obs['current']['turn']
prizes = [len(obs['current']['players'][k]['prize']) for k in range(2)]
battle_finish()

out = os.path.join(DL, f'heuristics_bot_vs_{OPP}_seat{BOT_SEAT}_visualizer.json')
json.dump(vis, open(out, 'w', encoding='utf-8'))
who = {BOT_SEAT: 'HEURISTICS BOT (grimmsnarl)', 1 - BOT_SEAT: f'{OPP} BC'}
print(f'result: {"DRAW" if res not in (0, 1) else who[res] + " wins"} | final turn {turn} | '
      f'prizes left seat0={prizes[0]} seat1={prizes[1]}')
print(f'decisions: bot={n[BOT_SEAT]} opp={n[1-BOT_SEAT]} | slowest bot move {slow:.2f}s | {time.time()-t0:.0f}s total')
print(f'replay -> {out}  ({len(vis)} frames)')
