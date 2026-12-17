# -*- coding: utf-8 -*-
"""Play one game with the FINAL submission (v88 ckpt + heuristics, its own agent())
and record what the network thought at every decision it made.

    python instrument_game.py <opponent_slug> <out_prefix> [bot_seat=0]

Writes <out_prefix>_visualizer.json (engine replay for the hosted viewer) and
<out_prefix>_brain.json (one record per network decision).

Nothing is re-implemented: the submission's agent() makes every move. We only
wrap three seams it calls through module attributes:
  C.get_decoder_input_new -> capture obs + legal move groups
  A._model                -> plain forward exactly as shipped (value, logits), then a
                             SECOND forward with grad + attention weights for the
                             value-head panels (its logits are checked against the
                             shipped pass, max|diff| < 1e-4)
  heuristics.apply        -> capture which groups the rules kept
"""
import os, sys, io, json, collections, importlib.util, time, random
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
HERE = os.path.dirname(os.path.abspath(__file__))
SUB = os.environ.get('PTCG_AGENT_DIR', 'submission')   # unzipped Kaggle bundle
DL = os.environ.get('PTCG_DATA_DIR', 'data')            # bc_models_v88/ + deployment_decks_v88.json
sys.path.insert(0, SUB)
OPP = sys.argv[1]; OUTP = sys.argv[2]; BOT_SEAT = int(sys.argv[3]) if len(sys.argv) > 3 else 0

spec = importlib.util.spec_from_file_location('sub_main', os.path.join(SUB, 'main.py'))
A = importlib.util.module_from_spec(spec); spec.loader.exec_module(A)
C = A.C; H = A.heuristics
import torch
from cg.game import battle_start, battle_select, battle_finish, visualize_data
from cg.api import to_observation_class as to_obs, OptionType, SelectContext
LABEL_ERR = []

W = C.num_words_encoder
REGIONS = (['My Bench'] * 8 + ['Opp. Bench'] * 8 + ['My Active', 'Opp. Active', 'My side summary',
           'Opp. summary', 'My hand', 'Deck tracker', 'Stadium', 'Turn info', 'Energy on board'])
assert len(REGIONS) == W == 25


def fix(s):
    try: return s.encode('latin-1').decode('cp1252')
    except Exception: return s


def cname(cid):
    c = C.card_table.get(cid); return fix(c.name) if c else f'card {cid}'


CTX = {1: 'to hand', 2: 'to bench', 3: 'to active', 4: 'discard', 5: 'attach', 6: 'switch'}


def label(obs, group):
    """Human label for one move group, from the engine's own tables."""
    act = group[0]
    yi = obs.current.yourIndex; ps = obs.current.players[yi]
    if len(act) == 0: return 'Pass'
    parts = []
    for i in act:
        o = obs.select.option[i]; t = o.type
        try:
            if t == OptionType.END: parts.append('End turn')
            elif t == OptionType.ATTACK:
                a = C.attack_table.get(o.attackId); parts.append('Attack: ' + (fix(a.name) if a else '?'))
            elif t == OptionType.PLAY: parts.append('Play ' + cname(ps.hand[o.index].id))
            elif t == OptionType.ATTACH:
                e = C.get_card(obs, o.area, o.index, yi); tg = C.get_card(obs, o.inPlayArea, o.inPlayIndex, yi)
                parts.append(f'Attach {cname(e.id)} to {cname(tg.id)}')
            elif t == OptionType.EVOLVE:
                e = C.get_card(obs, o.area, o.index, yi); tg = C.get_card(obs, o.inPlayArea, o.inPlayIndex, yi)
                parts.append(f'Evolve into {cname(e.id)} ({cname(tg.id)})')
            elif t == OptionType.ABILITY:
                k = C.get_card(obs, o.area, o.index, yi); cd = C.card_table.get(k.id)
                sk = (cd.skills or [None])[0] if cd else None
                parts.append(f'{cname(k.id)}: {fix(sk.name.strip()) if sk else "ability"}')
            elif t == OptionType.RETREAT: parts.append('Retreat ' + cname(ps.active[0].id))
            elif t == OptionType.YES: parts.append('Yes')
            elif t == OptionType.NO: parts.append('No')
            elif t == OptionType.NUMBER: parts.append(f'Choose {o.number}')
            elif t in (OptionType.CARD,):
                k = C.get_card(obs, o.area, o.index, o.playerIndex)
                ctx = SelectContext(int(obs.select.context)).name.replace('_', ' ').lower()
                loc = {4: ' [active]', 5: f' [bench {o.index + 1}]'}.get(int(o.area), '')
                who = '' if o.playerIndex == yi else 'their '
                parts.append(f'Pick {who}{cname(k.id) if k else "face-down card"}{loc} ({ctx})')
            elif t in (OptionType.TOOL_CARD,):
                k = C.get_card(obs, o.area, o.index, o.playerIndex); parts.append('Pick ' + cname(k.tools[o.toolIndex].id))
            elif t in (OptionType.ENERGY_CARD, OptionType.ENERGY):
                k = C.get_card(obs, o.area, o.index, o.playerIndex); parts.append('Pick ' + cname(k.energyCards[o.energyIndex].id))
            elif t == OptionType.SKILL: parts.append('Use ' + cname(o.cardId))
            else: parts.append(OptionType(int(t)).name.title())
        except Exception as ex:
            LABEL_ERR.append(repr(ex)); parts.append(OptionType(int(t)).name.title())
    if len(parts) > 1 and all(p.startswith('Pick ') for p in parts):
        return 'Pick ' + ' + '.join(p[5:].split(' (')[0] for p in parts)
    return ' / '.join(parts)


# ---- instrumented second pass ---------------------------------------------
_attn = {}
def _patch_attention(model):
    layers = model.base.encoder.layers
    for k, lay in enumerate(layers):
        sa = lay.self_attn
        orig = sa.forward
        def fwd(*a, _orig=orig, _k=k, **kw):
            kw['need_weights'] = True; kw['average_attn_weights'] = True
            out, w = _orig(*a, **kw)
            _attn[_k] = w.detach()
            return out, w
        sa._instr_fwd = fwd
    return layers


def instrumented(model, tensors):
    """grad + attention pass. Returns logits, value, attention row of the value
    token in the LAST encoder layer, and grad x input per encoder word."""
    layers = model.base.encoder.layers
    saved = [l.self_attn.forward for l in layers]
    for l in layers: l.self_attn.forward = l.self_attn._instr_fwd
    cap = {}
    def keep(m, i, o): o.retain_grad(); cap['x'] = o; return o
    h = model.base.encoder_bag.register_forward_hook(keep)
    try:
        # the agent calls the model inside torch.inference_mode(); step out of it
        # and clone the inputs so autograd can save them
        with torch.inference_mode(False), torch.enable_grad():
            tensors = [t.clone() for t in tensors]
            val, pol = model(*tensors)
            val.sum().backward()
            x = cap['x']                                   # (W, 128) for batch 1
            attr = (x * x.grad).sum(-1).detach().reshape(-1)[:W]
    finally:
        h.remove()
        for l, f in zip(layers, saved): l.self_attn.forward = f
        model.zero_grad(set_to_none=True)
    last = _attn[len(layers) - 1]                           # (batch, L, L)
    row = last[0, -1, :W]                                   # value token -> 25 board words
    return pol.detach(), val.detach(), row, attr


# ---- wrap the agent's seams -------------------------------------------------
REC = []; CUR = {}
real_model = A._model
_patch_attention(real_model)
real_dec = C.get_decoder_input_new
real_apply = H.apply


def dec_wrap(obs, actions, *a, **kw):
    sv, groups = real_dec(obs, actions, *a, **kw)
    CUR['obs'] = obs; CUR['groups'] = groups
    return sv, groups


class ModelWrap:
    def __call__(self, *tensors):
        val, pol = real_model(*tensors)                     # exactly as shipped
        CUR['val'] = float(val.reshape(-1)[0]); CUR['pol'] = pol
        ipol, ival, row, attr = instrumented(real_model, tensors)
        CUR['diff'] = float((ipol - pol).abs().max()); CUR['row'] = row; CUR['attr'] = attr
        return val, pol
    def __getattr__(self, k): return getattr(real_model, k)


def apply_wrap(obs, groups, scores=None, dtr=None):
    keep = real_apply(obs, groups, scores, dtr=dtr)
    CUR['keep'] = list(keep); return keep


C.get_decoder_input_new = dec_wrap
A._model = ModelWrap()
H.apply = apply_wrap

# ---- opponent: v88 BC piloting its own deployment deck ----------------------
decks = json.load(open(os.path.join(DL, 'deployment_decks_v88.json'), encoding='utf-8'))['decks']
OPP_DECK = [int(x) for x in decks[OPP]]
om = C.CrossplayModel(C.NEW_DECODER_SIZE)
om.load_state_dict(torch.load(os.path.join(DL, 'bc_models_v88', OPP + '.pth'), map_location='cpu'), strict=True)
om.eval()
otr = {0: C.TurnMemory(), 1: C.TurnMemory()}; odtr = {0: C.DeckTracker(), 1: C.DeckTracker()}
OPP_CTR = collections.Counter(OPP_DECK)


def opp_move(oc):
    yi = oc.current.yourIndex; acts = C.enumerate_actions(oc); otr[yi].observe(oc)
    if len(acts) <= 1: mv = acts[0] if acts else []
    else:
        ds = odtr[yi].features(oc, OPP_CTR)
        enc = C.get_encoder_input(oc, OPP_DECK, hist=otr[yi].features(oc, C.card_table), deck_state=ds)
        dec, groups = real_dec(oc, acts, OPP_DECK)
        with torch.inference_mode():
            _, pol = om(*[torch.tensor(x, dtype=t) for x, t in ((enc.index, torch.int32), (enc.value, torch.float32),
                         (enc.offset, torch.int32), (dec.index, torch.int32), (dec.value, torch.float32), (dec.offset, torch.int32))])
        mv = groups[int(pol[0][:len(groups)].argmax())][0]
    if mv:
        try: otr[yi].record_action(oc, mv, C._ATTACK_FEATS)
        except Exception: pass
    return mv


def board(cur, pi):
    p = cur['players'][pi]
    poke = lambda k: {'id': k['id'], 'name': cname(k['id']), 'hp': k['hp'], 'maxHp': k['maxHp'],
                      'energy': len(k.get('energyCards') or [])}
    return {'active': [poke(k) for k in p['active'] if k], 'bench': [poke(k) for k in p['bench'] if k],
            'prizes': len(p['prize']), 'hand': p['handCount'], 'deck': p['deckCount']}


bot_deck = A.agent({'select': None})
seat_decks = [None, None]; seat_decks[BOT_SEAT] = bot_deck; seat_decks[1 - BOT_SEAT] = OPP_DECK
obs, st = battle_start(seat_decks[0], seat_decks[1]); assert st.errorPlayer < 0
step = 0; nets = 0; agree = 0; worst = 0.0
while obs['current']['result'] < 0 and step < 2000:
    oc = to_obs(obs); yi = oc.current.yourIndex
    if yi == BOT_SEAT:
        CUR.clear()
        mv = A.agent(obs)
        if 'pol' in CUR and len(CUR['groups']) >= 2:
            groups = CUR['groups']; ng = len(groups)
            logits = CUR['pol'][0][:ng]
            probs = torch.softmax(logits, 0).tolist()
            argmax = int(torch.argmax(logits))
            played = next(i for i, g in enumerate(groups) if g[0] == mv)
            keep = CUR.get('keep') or [True] * ng
            net_pick_kept = keep[argmax]
            nets += 1; agree += (played == argmax); worst = max(worst, CUR['diff'])
            REC.append({'frame': step, 'turn': obs['current']['turn'], 'value': CUR['val'],
                        'moves': [{'label': label(CUR['obs'], g), 'p': probs[i], 'kept': bool(keep[i])}
                                  for i, g in enumerate(groups)],
                        'played': played, 'argmax': argmax,
                        'rule_override': bool(played != argmax),
                        'attn': [float(x) for x in CUR['row']], 'attr': [float(x) for x in CUR['attr']],
                        'logit_diff': CUR['diff'],
                        'board': {'me': board(obs['current'], BOT_SEAT), 'opp': board(obs['current'], 1 - BOT_SEAT)}})
    else:
        mv = opp_move(oc)
    obs = battle_select(mv); step += 1

vis = json.loads(visualize_data())
res = obs['current']['result']; turn = obs['current']['turn']
prizes = [len(obs['current']['players'][k]['prize']) for k in range(2)]
battle_finish()
json.dump(vis, open(OUTP + '_visualizer.json', 'w', encoding='utf-8'))
meta = {'opponent': OPP, 'bot_seat': BOT_SEAT, 'result': res, 'bot_won': res == BOT_SEAT, 'final_turn': turn,
        'prizes_left': {'bot': prizes[BOT_SEAT], 'opp': prizes[1 - BOT_SEAT]}, 'frames': len(vis),
        'net_decisions': nets, 'played_eq_argmax': agree, 'rule_overrides': nets - agree,
        'max_logit_diff_instrumented_vs_shipped': worst, 'regions': REGIONS}
json.dump({'meta': meta, 'decisions': REC}, open(OUTP + '_brain.json', 'w', encoding='utf-8'))
vals = [r['value'] for r in REC]
print(json.dumps({k: meta[k] for k in meta if k != 'regions'}))
print('label errors', len(LABEL_ERR), LABEL_ERR[:3]); print(f'value: start {vals[0]:+.2f} min {min(vals):+.2f} max {max(vals):+.2f} end {vals[-1]:+.2f}')
