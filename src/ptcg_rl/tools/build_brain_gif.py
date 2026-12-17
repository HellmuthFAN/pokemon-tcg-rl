# -*- coding: utf-8 -*-
"""'Inside the bot's head' GIF: the hosted PTCG visualizer's board (left) beside
what the network computed at that decision (right).

    python build_brain_gif.py <brain.json> <visualizer.json> <out.gif> "<subtitle>" [frame_offset=1]

frame_offset: hosted-viewer timeline step for a decision = record['frame'] + offset.
Board images come from the real viewer (ptcgvis.heroz.jp), one screenshot per step.
"""
import sys, io, os, json, collections
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
from PIL import Image, ImageDraw, ImageFont

BRAIN, VIS, OUT, SUBTITLE = sys.argv[1:5]
OFFSET = int(sys.argv[5]) if len(sys.argv) > 5 else 1
D = json.load(open(BRAIN, encoding='utf-8')); META, DEC = D['meta'], D['decisions']
CACHE = os.path.splitext(OUT)[0] + '_boards'
os.makedirs(CACHE, exist_ok=True)
BOARD_CLIP = {'x': 372, 'y': 12, 'width': 794, 'height': 902}


# ---------- 1. one viewer screenshot per decision ---------------------------
def capture():
    need = [r.get('vis_frame', r['frame']) + OFFSET for r in DEC]
    todo = [s for s in need if not os.path.exists(f'{CACHE}/{s:04d}.png')]
    if not todo: return
    from playwright.sync_api import sync_playwright
    payload = open(VIS, encoding='utf-8').read()
    total = len(json.loads(payload)) if payload.lstrip()[0] == '[' else None
    with sync_playwright() as p:
        b = p.chromium.launch(channel='msedge', headless=True)
        pg = b.new_page(viewport={'width': 1920, 'height': 1000})
        pg.set_content('<form id="f" method="POST" action="https://ptcgvis.heroz.jp/Visualizer/Replay/0">'
                       '<input type="hidden" name="json" id="j"></form>')
        pg.evaluate('(t)=>{document.getElementById("j").value=t;document.getElementById("f").submit();}', payload)
        pg.wait_for_selector('#slide', timeout=60000)
        if total: pg.wait_for_function(f'()=>+document.getElementById("slide").max==={total}', timeout=60000)
        else: pg.wait_for_function('()=>+document.getElementById("slide").max!==100', timeout=60000)
        pg.wait_for_load_state('networkidle')
        pg.click('#slidebutton'); pg.wait_for_timeout(400)
        for k, s in enumerate(todo):
            pg.evaluate('(v)=>{const e=document.getElementById("slide");e.value=v;'
                        'e.dispatchEvent(new Event("input",{bubbles:true}));'
                        'e.dispatchEvent(new Event("change",{bubbles:true}));}', s)
            pg.wait_for_function(f'()=>+document.getElementById("slideindex").value==={s}')
            pg.wait_for_timeout(900)                      # let the canvas finish its move animation
            pg.screenshot(path=f'{CACHE}/{s:04d}.png', clip=BOARD_CLIP)
            if k % 20 == 0: print(f'  captured {k + 1}/{len(todo)}', flush=True)
        b.close()


capture()

# ---------- 2. render frames ------------------------------------------------
W, H = 1280, 720
BG = (15, 20, 32); PANEL = (24, 31, 47); LINE = (52, 63, 88); TXT = (228, 233, 242)
MUTED = (138, 150, 172); ACC = (86, 196, 255); GOOD = (82, 201, 120); BAD = (236, 88, 88)
GOLD = (246, 196, 72); PLAYC = (255, 214, 92)
FD = 'C:/Windows/Fonts/'
def fnt(s, b=False): return ImageFont.truetype(FD + ('segoeuib.ttf' if b else 'segoeui.ttf'), s)
f12, f13, f14, f15, f16 = fnt(12), fnt(13), fnt(14), fnt(15), fnt(16)
f13b, f14b, f15b, f16b, f18b, f26b, f40b = fnt(13, 1), fnt(14, 1), fnt(15, 1), fnt(16, 1), fnt(18, 1), fnt(26, 1), fnt(40, 1)

BX, BY, BH = 14, 70, 636                              # board area
bw = round(BOARD_CLIP['width'] * BH / BOARD_CLIP['height'])
RX = BX + bw + 18; RW = W - RX - 14                   # right column
VALS = [r['value'] for r in DEC]
REG = META['regions']


def trunc(d, s, f, w):
    if d.textlength(s, font=f) <= w: return s
    while s and d.textlength(s + '…', font=f) > w: s = s[:-1]
    return s + '…'


def value_panel(d, i):
    x0, y0, w, h = RX, 70, RW, 168
    d.rounded_rectangle([x0, y0, x0 + w, y0 + h], 10, fill=PANEL, outline=LINE)
    v = VALS[i]
    d.text((x0 + 12, y0 + 8), "Value head: 'how good is this position for us?'", font=f15b, fill=TXT)
    d.text((x0 + w - 12, y0 + 6), f'{v:+.2f}', font=f26b, fill=GOOD if v >= 0 else BAD, anchor='ra')
    px0, px1, py0, py1 = x0 + 34, x0 + w - 14, y0 + 44, y0 + h - 14
    lo, hi = -2.0, 2.0
    ys = lambda val: py1 - (max(lo, min(hi, val)) - lo) / (hi - lo) * (py1 - py0)
    xs = lambda k: px0 + k / max(1, len(VALS) - 1) * (px1 - px0)
    for g in (-1, 0, 1):
        d.line([px0, ys(g), px1, ys(g)], fill=(70, 82, 110) if g == 0 else (40, 48, 68), width=1)
        d.text((px0 - 6, ys(g)), f'{g:+d}', font=f12, fill=MUTED, anchor='rm')
    pts = [(xs(k), ys(val)) for k, val in enumerate(VALS)]
    d.line(pts, fill=(64, 74, 100), width=2)                       # whole game, dim
    if i > 0: d.line(pts[:i + 1], fill=ACC, width=3)                # played so far
    cx, cy = pts[i]
    d.ellipse([cx - 6, cy - 6, cx + 6, cy + 6], fill=GOLD, outline=(20, 20, 20))
    d.text((px1, py1 + 1), 'decisions →', font=f12, fill=MUTED, anchor='rb')


def policy_panel(d, r):
    x0, y0, w, h = RX, 248, RW, 232
    d.rounded_rectangle([x0, y0, x0 + w, y0 + h], 10, fill=PANEL, outline=LINE)
    d.text((x0 + 12, y0 + 8), "Policy head: 'which move?'", font=f15b, fill=TXT)
    d.text((x0 + w - 12, y0 + 11), f"{len(r['moves'])} legal options", font=f12, fill=MUTED, anchor='ra')
    agg = collections.OrderedDict()
    for gi, m in enumerate(r['moves']):
        a = agg.setdefault(m['label'], {'p': 0.0, 'n': 0, 'played': False, 'argmax': False, 'kept': True})
        a['p'] += m['p']; a['n'] += 1
        a['played'] |= gi == r['played']; a['argmax'] |= gi == r['argmax']; a['kept'] &= m['kept']
    rows = sorted(agg.items(), key=lambda kv: -kv[1]['p'])
    top = rows[:4]
    if not any(a['played'] for _, a in top):
        top = top[:3] + [next(kv for kv in rows if kv[1]['played'])]
    bx0, bx1 = x0 + 12, x0 + w - 70
    for k, (lab, a) in enumerate(top):
        yy = y0 + 40 + k * 47
        txt = lab + (f'  ×{a["n"]}' if a['n'] > 1 else '')
        col = PLAYC if a['played'] else TXT
        d.text((bx0, yy), trunc(d, txt, f14b if a['played'] else f14, bx1 - bx0 - 120), font=f14b if a['played'] else f14, fill=col)
        tag = ''
        if a['played']: tag = 'PLAYED (rule)' if r['rule_override'] else 'PLAYED'
        elif a['argmax'] and r['rule_override']: tag = 'net pick, ruled out'
        if tag:
            d.text((bx1, yy + 1), tag, font=f12, fill=PLAYC if a['played'] else BAD, anchor='ra')
        d.rounded_rectangle([bx0, yy + 21, bx1, yy + 35], 4, fill=(38, 46, 66))
        wbar = max(2, int((bx1 - bx0) * a['p']))
        d.rounded_rectangle([bx0, yy + 21, bx0 + wbar, yy + 35], 4,
                            fill=PLAYC if a['played'] else (ACC if a['kept'] else (120, 70, 70)))
        d.text((x0 + w - 12, yy + 17), f"{a['p'] * 100:.0f}%", font=f15b, fill=col, anchor='ra')


def attention_panel(d, r):
    x0, y0, w, h = RX, 490, RW, 216
    d.rounded_rectangle([x0, y0, x0 + w, y0 + h], 10, fill=PANEL, outline=LINE)
    d.text((x0 + 12, y0 + 8), 'Where the value head looks', font=f15b, fill=TXT)
    d.text((x0 + w - 12, y0 + 11), '■ raises value   ■ lowers value', font=f12, fill=MUTED, anchor='ra')
    d.text((x0 + w - 12 - d.textlength('■ raises value   ■ lowers value', font=f12), y0 + 11), '■', font=f12, fill=GOOD)
    d.text((x0 + w - 12 - d.textlength('■ lowers value', font=f12), y0 + 11), '■', font=f12, fill=BAD)
    att = collections.defaultdict(float); attr = collections.defaultdict(float)
    for k, reg in enumerate(REG):
        att[reg] += r['attn'][k]; attr[reg] += r['attr'][k]
    tot = sum(att.values()) or 1.0
    top = sorted(att.items(), key=lambda kv: -kv[1])[:6]
    mx = max(v for _, v in top) / tot
    for k, (reg, a) in enumerate(top):
        yy = y0 + 38 + k * 29
        d.text((x0 + 12, yy + 2), reg, font=f14, fill=TXT)
        bx0, bx1 = x0 + 150, x0 + w - 60
        d.rounded_rectangle([bx0, yy + 4, bx1, yy + 20], 4, fill=(38, 46, 66))
        d.rounded_rectangle([bx0, yy + 4, bx0 + max(3, int((bx1 - bx0) * (a / tot) / mx)), yy + 20], 4,
                            fill=GOOD if attr[reg] >= 0 else BAD)
        d.text((x0 + w - 12, yy + 2), f'{a / tot * 100:.0f}%', font=f14b, fill=TXT, anchor='ra')


def header(d, r, i):
    d.text((16, 10), "Inside the bot's head", font=f26b, fill=TXT)
    d.text((16, 44), SUBTITLE, font=f14, fill=MUTED)
    d.text((W - 16, 14), f"turn {r['turn']}   decision {i + 1}/{len(DEC)}", font=f18b, fill=GOLD, anchor='ra')


def frame(i, final=False):
    r = DEC[i]
    img = Image.new('RGB', (W, H), BG); d = ImageDraw.Draw(img)
    header(d, r, i)
    board = Image.open(f"{CACHE}/{r.get('vis_frame', r['frame']) + OFFSET:04d}.png").convert('RGB').resize((bw, BH), Image.LANCZOS)
    img.paste(board, (BX, BY)); d.rectangle([BX - 1, BY - 1, BX + bw, BY + BH], outline=LINE)
    for txt, yy in (('OPPONENT', BY + 8), ('OUR BOT', BY + BH - 30)):
        tw = d.textlength(txt, font=f13b)
        d.rounded_rectangle([BX + bw - tw - 26, yy, BX + bw - 8, yy + 22], 6, fill=(12, 16, 26))
        d.text((BX + bw - 17, yy + 11), txt, font=f13b, fill=GOLD if txt == 'OUR BOT' else MUTED, anchor='rm')
    value_panel(d, i); policy_panel(d, r); attention_panel(d, r)
    if final:
        ov = Image.new('RGBA', (W, H), (0, 0, 0, 0)); od = ImageDraw.Draw(ov)
        od.rectangle([0, 0, W, H], fill=(0, 0, 0, 120))
        od.rounded_rectangle([W // 2 - 300, H // 2 - 80, W // 2 + 300, H // 2 + 80], 18, fill=(12, 16, 26, 240),
                             outline=GOLD, width=4)
        img.paste(ov, (0, 0), ov); d = ImageDraw.Draw(img)
        won = META.get('bot_won')
        d.text((W // 2, H // 2 - 28), 'OUR BOT WINS' if won else 'GAME OVER', font=f40b,
               fill=GOOD if won else BAD, anchor='mm')
        pl = META.get('prizes_left', {})
        if pl:
            d.text((W // 2, H // 2 + 30), f"prizes taken {6 - pl['bot']}–{6 - pl['opp']}   ·   turn {META.get('final_turn', r['turn'])}",
                   font=f18b, fill=TXT, anchor='mm')
    return img


frames = [frame(i) for i in range(len(DEC))] + [frame(len(DEC) - 1, final=True)]
GW, GH = 1120, 630                                     # GIF size (spec); stills stay full-res
small = [f.resize((GW, GH), Image.LANCZOS) for f in frames]
# ONE palette for the whole GIF, built from a montage of sampled frames: with a
# shared palette the encoder only stores the rectangle that changed between
# frames (board and panels mostly stay put), which is what keeps the file small.
picks = small[:: max(1, len(small) // 16)][:16]
mont = Image.new('RGB', (GW * 4, GH * ((len(picks) + 3) // 4)))
for k, f in enumerate(picks): mont.paste(f, ((k % 4) * GW, (k // 4) * GH))
gpal = mont.quantize(colors=256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
pal = [f.quantize(palette=gpal, dither=Image.Dither.NONE) for f in small]
dur = [700] * len(DEC) + [3500]
pal[0].save(OUT, save_all=True, append_images=pal[1:], duration=dur, loop=0, disposal=1, optimize=True)
base = os.path.splitext(OUT)[0]
frames[len(DEC) // 2].save(base + '_still.png'); frames[-1].save(base + '_final.png')
print(f'{OUT}: {len(frames)} frames, {os.path.getsize(OUT) / 1e6:.1f} MB')
