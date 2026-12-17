# -*- coding: utf-8 -*-
"""Re-run the v85 ladder checkpoint over a real Kaggle episode and record what it
thought at every decision (BOT_BRAIN_GIF_PROMPT.md, step A).

    PYTHONHASHSEED=1234 python recompute_v85.py <bundle_dir> <episode.json> <seat> <out_prefix>

Writes <out_prefix>_brain.json and <out_prefix>_visualizer.json (the episode's own
visualize list, which is what visualizer (2).html posts to the hosted viewer).
Gate: recomputed argmax must equal the LOGGED move on 100% of network decisions.
"""
import os, sys, io, json, collections, importlib.util
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
BUNDLE, EP, SEAT, OUTP = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
assert os.environ.get('PYTHONHASHSEED') == '1234', 'set PYTHONHASHSEED=1234'
sys.path.insert(0, BUNDLE); os.chdir(BUNDLE)
spec = importlib.util.spec_from_file_location('main', os.path.join(BUNDLE, 'main.py'))
M = importlib.util.module_from_spec(spec); sys.modules['main'] = M; spec.loader.exec_module(M)
import torch
from cg.api import to_observation_class as to_obs, OptionType, SelectContext

W = M.num_words_encoder
REGIONS = (['My Bench'] * 8 + ['Opp. Bench'] * 8 + ['My Active', 'Opp. Active', 'My side summary',
           'Opp. summary', 'My hand', 'Deck tracker', 'Stadium', 'Turn info', 'Energy on board'])
assert W == len(REGIONS) == 25


def fix(s):
    try: return s.encode('latin-1').decode('cp1252')
    except Exception: return s
def cname(cid):
    c = M.card_table.get(cid); return fix(c.name) if c else f'card {cid}'


def label(obs, group):
    act = group[0]; yi = obs.current.yourIndex; ps = obs.current.players[yi]
    if len(act) == 0: return 'Pass'
    parts = []
    for i in act:
        o = obs.select.option[i]; t = o.type
        try:
            if t == OptionType.END: parts.append('End turn')
            elif t == OptionType.ATTACK:
                a = M.attack_table.get(o.attackId); parts.append('Attack: ' + (fix(a.name) if a else '?'))
            elif t == OptionType.PLAY: parts.append('Play ' + cname(ps.hand[o.index].id))
            elif t == OptionType.ATTACH:
                e = M.get_card(obs, o.area, o.index, yi); tg = M.get_card(obs, o.inPlayArea, o.inPlayIndex, yi)
                parts.append(f'Attach {cname(e.id)} to {cname(tg.id)}')
            elif t == OptionType.EVOLVE:
                e = M.get_card(obs, o.area, o.index, yi); tg = M.get_card(obs, o.inPlayArea, o.inPlayIndex, yi)
                parts.append(f'Evolve into {cname(e.id)} ({cname(tg.id)})')
            elif t == OptionType.ABILITY:
                k = M.get_card(obs, o.area, o.index, yi); cd = M.card_table.get(k.id)
                sk = (cd.skills or [None])[0] if cd else None
                parts.append(f'{cname(k.id)}: {fix(sk.name.strip()) if sk else "ability"}')
            elif t == OptionType.RETREAT: parts.append('Retreat ' + cname(ps.active[0].id))
            elif t == OptionType.YES: parts.append('Yes')
            elif t == OptionType.NO: parts.append('No')
            elif t == OptionType.NUMBER: parts.append(f'Choose {o.number}')
            elif t == OptionType.CARD:
                k = M.get_card(obs, o.area, o.index, o.playerIndex)
                ctx = SelectContext(int(obs.select.context)).name.replace('_', ' ').lower()
                loc = {4: ' [active]', 5: f' [bench {o.index + 1}]'}.get(int(o.area), '')
                who = '' if o.playerIndex == yi else 'their '
                parts.append(f'Pick {who}{cname(k.id) if k else "face-down card"}{loc} ({ctx})')
            elif t == OptionType.TOOL_CARD:
                k = M.get_card(obs, o.area, o.index, o.playerIndex); parts.append('Pick ' + cname(k.tools[o.toolIndex].id))
            elif t in (OptionType.ENERGY_CARD, OptionType.ENERGY):
                k = M.get_card(obs, o.area, o.index, o.playerIndex); parts.append('Pick ' + cname(k.energyCards[o.energyIndex].id))
            elif t == OptionType.SKILL: parts.append('Use ' + cname(o.cardId))
            else: parts.append(OptionType(int(t)).name.title())
        except Exception:
            parts.append(OptionType(int(t)).name.title())
    if len(parts) > 1 and all(p.startswith('Pick ') for p in parts):
        return 'Pick ' + ' + '.join(p[5:].split(' (')[0] for p in parts)
    return ' / '.join(parts)


model = M.model
_attn = {}
for k, lay in enumerate(model.base.encoder.layers):
    orig = lay.self_attn.forward
    def fwd(*a, _orig=orig, _k=k, **kw):
        kw['need_weights'] = True; kw['average_attn_weights'] = True
        out, w = _orig(*a, **kw); _attn[_k] = w.detach(); return out, w
    lay.self_attn._instr_fwd = fwd


def tensors(sv_enc, sv_dec):
    return [torch.tensor(sv_enc.index, dtype=torch.int32), torch.tensor(sv_enc.value, dtype=torch.float32),
            torch.tensor(sv_enc.offset, dtype=torch.int32), torch.tensor(sv_dec.index, dtype=torch.int32),
            torch.tensor(sv_dec.value, dtype=torch.float32), torch.tensor(sv_dec.offset, dtype=torch.int32)]


def instrumented(ts):
    layers = model.base.encoder.layers; saved = [l.self_attn.forward for l in layers]
    for l in layers: l.self_attn.forward = l.self_attn._instr_fwd
    cap = {}
    def keep(m, i, o): o.retain_grad(); cap['x'] = o; return o
    h = model.base.encoder_bag.register_forward_hook(keep)
    try:
        with torch.enable_grad():
            val, pol = model(*ts); val.sum().backward()
            x = cap['x']; attr = (x * x.grad).sum(-1).detach().reshape(-1)[:W]
    finally:
        h.remove()
        for l, f in zip(layers, saved): l.self_attn.forward = f
        model.zero_grad(set_to_none=True)
    return pol.detach(), _attn[len(layers) - 1][0, -1, :W], attr


ep = json.load(open(EP, encoding='utf-8')); st = ep['steps']; vis = st[0][0]['visualize']
tr, dtr = M.TurnMemory(), M.DeckTracker(); CTR = collections.Counter(M.PILOT_DECK)
REC = []; nets = agree = 0; worst = 0.0; vis_bad = 0
for i in range(len(st) - 1):
    a = st[i][SEAT]
    if a['status'] != 'ACTIVE' or not a['observation'].get('select'): continue
    od = a['observation']; logged = st[i + 1][SEAT]['action']
    obs = to_obs(od)
    tr.observe(obs)
    actions = M.enumerate_actions(obs)
    if len(actions) <= 1:
        if logged:
            try: tr.record_action(obs, logged, M._ATTACK_FEATS)
            except Exception: pass
        continue
    deck_state = dtr.features(obs, CTR)
    sv_dec, groups = M.get_decoder_input_new(obs, actions)
    sv_enc = M.get_encoder_input(obs, M.PILOT_DECK, hist=tr.features(obs, M.card_table), deck_state=deck_state)
    ts = tensors(sv_enc, sv_dec)
    with torch.inference_mode():
        val, pol = model(*ts)                                   # exactly as shipped
    ng = len(groups); logits = pol[0][:ng]
    ipol, row, attr = instrumented(tensors(sv_enc, sv_dec))
    worst = max(worst, float((ipol[0][:ng] - logits).abs().max()))
    argmax = int(logits.argmax())
    played = next((g for g, grp in enumerate(groups) if grp[0] == logged), None)
    nets += 1; agree += (groups[argmax][0] == logged)
    if logged:
        try: tr.record_action(obs, logged, M._ATTACK_FEATS)       # the LOGGED move, never our argmax
        except Exception: pass
    if vis[i]['current']['yourIndex'] != SEAT or vis[i]['current']['turn'] != od['current']['turn']: vis_bad += 1
    probs = torch.softmax(logits, 0).tolist()
    REC.append({'frame': i, 'turn': od['current']['turn'], 'value': float(val.reshape(-1)[0]),
                'moves': [{'label': label(obs, g), 'p': probs[k], 'kept': True} for k, g in enumerate(groups)],
                'played': played if played is not None else argmax, 'argmax': argmax, 'rule_override': False,
                'attn': [float(x) for x in row], 'attr': [float(x) for x in attr]})

rew = ep['rewards'][SEAT]
fin = st[-1][SEAT]['observation']['current']
pl = {'bot': len(fin['players'][SEAT]['prize']), 'opp': len(fin['players'][1 - SEAT]['prize'])} if fin else {}
meta = {'episode': ep['info'].get('EpisodeId'), 'seat': SEAT, 'reward': rew, 'bot_won': rew == 1,
        'final_turn': fin['turn'] if fin else None, 'prizes_left': pl, 'net_decisions': nets,
        'argmax_eq_logged': agree, 'max_logit_diff_instrumented_vs_shipped': worst,
        'vis_alignment_mismatches': vis_bad, 'regions': REGIONS}
json.dump({'meta': meta, 'decisions': REC}, open(OUTP + '_brain.json', 'w', encoding='utf-8'))
json.dump(vis, open(OUTP + '_visualizer.json', 'w', encoding='utf-8'))
print(json.dumps({k: v for k, v in meta.items() if k != 'regions'}))
v = [r['value'] for r in REC]; print(f'value: start {v[0]:+.2f} min {min(v):+.2f} max {max(v):+.2f} end {v[-1]:+.2f}')
