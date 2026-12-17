# -*- coding: utf-8 -*-
"""Two explainer GIFs for the repo README.

  how_the_model_thinks.gif         board -> 25 words -> encoder -> [VALUE] -> decoder over legal moves
  opponent_attacks_to_hidden.gif   card text -> LLM schema -> engine lookahead -> slots on OUR Pokemon's word

    python explainer_gifs.py <brain.json> <decision_index> <out_dir>

Diagrams are schematic. Every NUMBER shown is real: the value, value-token attention
and move probabilities come from one recorded decision of the instrumented game;
the attack text / semantics slots / effective-damage readings come from the
bundle's own tables; the +12-point lookahead result is the measured 1,500-game h2h.
"""
import sys, io, os, json, math, collections
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
from PIL import Image, ImageDraw, ImageFont

BRAIN, DI, OUTD = sys.argv[1], int(sys.argv[2]), sys.argv[3]
D = json.load(open(BRAIN, encoding='utf-8')); R = D['decisions'][DI]; REG = D['meta']['regions']

W, H = 1120, 630
BG = (15, 20, 32); PANEL = (24, 31, 47); LINE = (52, 63, 88); TXT = (228, 233, 242); MUTED = (138, 150, 172)
ACC = (86, 196, 255); GOOD = (82, 201, 120); BAD = (236, 88, 88); GOLD = (246, 196, 72); VIO = (176, 132, 255)
MINE = (64, 196, 205); OPP = (240, 150, 70); NEU = (150, 160, 190)
FD = 'C:/Windows/Fonts/'
def F(s, b=False): return ImageFont.truetype(FD + ('segoeuib.ttf' if b else 'segoeui.ttf'), s)
f12, f13, f14, f15, f16, f18 = F(12), F(13), F(14), F(15), F(16), F(18)
f13b, f14b, f15b, f16b, f18b, f22b, f28b = F(13, 1), F(14, 1), F(15, 1), F(16, 1), F(18, 1), F(22, 1), F(28, 1)
mono = ImageFont.truetype(FD + 'consola.ttf', 15)


def base(title, step, total, sub=''):
    im = Image.new('RGB', (W, H), BG); d = ImageDraw.Draw(im)
    d.text((24, 16), title, font=f22b, fill=TXT)
    if sub: d.text((24, 48), sub, font=f14, fill=MUTED)
    for k in range(total):
        x = W - 24 - (total - k) * 22
        d.rounded_rectangle([x, 24, x + 16, 32], 4, fill=GOLD if k == step else (50, 58, 80))
    return im, d


def box(d, xy, label, col, filled=0.0, font=f13b, txtcol=None, r=8):
    x0, y0, x1, y1 = xy
    fill = tuple(int(BG[i] + (col[i] - BG[i]) * (0.18 + 0.55 * filled)) for i in range(3))
    d.rounded_rectangle(xy, r, fill=fill, outline=col, width=2)
    d.text(((x0 + x1) / 2, (y0 + y1) / 2), label, font=font, fill=txtcol or TXT, anchor='mm')


def arrow(d, a, b, col, w=2):
    d.line([a, b], fill=col, width=w)
    ang = math.atan2(b[1] - a[1], b[0] - a[0]); L = 9
    for s in (+0.45, -0.45):
        d.line([b, (b[0] - L * math.cos(ang + s), b[1] - L * math.sin(ang + s))], fill=col, width=w)


def wrap(d, text, f, width):
    out, cur = [], ''
    for w_ in text.split():
        t = (cur + ' ' + w_).strip()
        if d.textlength(t, font=f) <= width: cur = t
        else: out.append(cur); cur = w_
    if cur: out.append(cur)
    return out


def caption(d, text, y=560):
    lines = wrap(d, text, f16, W - 80)
    d.rounded_rectangle([24, y - 8, W - 24, y + 22 * len(lines) + 6], 10, fill=PANEL, outline=LINE)
    for k, ln in enumerate(lines): d.text((40, y + k * 22), ln, font=f16, fill=TXT)


# ---------- board-word layout shared by GIF A ---------------------------------
WORDS = ([(f'B{k+1}', MINE) for k in range(8)] + [(f'B{k+1}', OPP) for k in range(8)] +
         [('Active', MINE), ('Active', OPP), ('My side', MINE), ('Opp side', OPP), ('Hand', MINE),
          ('Deck trk', MINE), ('Stadium', NEU), ('Turn', NEU), ('Energy', NEU)])
def word_xy(k):
    if k < 8:  return (40 + k * 62, 330)                    # my bench row
    if k < 16: return (40 + (k - 8) * 62, 112)             # opp bench row
    extra = {16: (210, 260), 17: (210, 182), 18: (330, 260), 19: (330, 182), 20: (450, 260),
             21: (450, 182), 22: (90, 220), 23: (40, 410), 24: (160, 410)}
    return extra[k]
WBOX = (56, 34)
def wbox(k):
    x, y = word_xy(k); return (x, y, x + WBOX[0] + (24 if k >= 16 else 0), y + WBOX[1])
def wcenter(k):
    x0, y0, x1, y1 = wbox(k); return ((x0 + x1) / 2, (y0 + y1) / 2)
VAL_XY = (600, 230, 700, 270)


def draw_words(d, lit=25, glow=None):
    for k, (lab, col) in enumerate(WORDS):
        if k >= lit: continue
        box(d, wbox(k), lab, col, filled=1.0 if glow == k else 0.15, font=f12 if k < 16 else f13b)
    d.text((40, 92), "opponent's words", font=f13, fill=OPP); d.text((40, 370), 'our words', font=f13, fill=MINE)


# ================= GIF A: how the model thinks ===============================
def gif_a():
    frames, durs = [], []
    def push(im, ms): frames.append(im); durs.append(ms)
    TOT = 6
    T = 'How the bot thinks: one forward pass'
    # 1. board -> words
    for lit in list(range(0, 26, 3)) + [25]:
        im, d = base(T, 0, TOT, '1 · The board becomes 25 "words" (tokens)')
        draw_words(d, lit, glow=16 if lit >= 17 else None)
        if lit >= 17:
            d.rounded_rectangle([640, 92, 1096, 400], 12, fill=PANEL, outline=MINE, width=2)
            d.text((656, 104), 'Inside one word: "our Active"', font=f16b, fill=MINE)
            facts = ['card id  (Marnie\'s Grimmsnarl ex)', 'HP fraction, damage counters', 'attached energy & tools',
                     'static card facts: stage, ex, weakness, retreat', 'card + attack meanings (LLM table)',
                     'P_EFF_DMG · P_EFF_LETHAL  (what WE would do)', 'P_EFF_KOABLE  (their Active would KO us)',
                     'P_IN_SNIPE · P_IN_ABL_KO  (bench/ability threats)', 'history flags: evolved / attacked this turn']
            for j, t in enumerate(facts): d.text((668, 136 + j * 26), '+  ' + t, font=f14, fill=TXT)
            d.text((656, 372), '= sum of 128-d embedding rows  (27,000 feature rows)', font=f13b, fill=GOLD)
        caption(d, 'Every fact that is true about a board region switches on one row of a learned table; '
                   'the word is the SUM of those rows (EmbeddingBag). 8+8 bench slots, both Actives, both '
                   'sides\' summaries, our hand, a deck tracker, stadium, turn and energy.')
        push(im, 260 if lit < 25 else 2600)
    # 2. encoder self-attention (schematic)
    import random; rnd = random.Random(3)
    pairs = [(rnd.randrange(25), rnd.randrange(25)) for _ in range(60)]
    for t in range(6):
        im, d = base(T, 1, TOT, '2 · Encoder: every word reads every other word')
        for a, b in pairs[: (t + 1) * 10]:
            if a != b: d.line([wcenter(a), wcenter(b)], fill=(60, 80, 120), width=1)
        draw_words(d)
        d.rounded_rectangle([640, 120, 1096, 380], 12, fill=PANEL, outline=LINE)
        for j, t_ in enumerate(['2 transformer layers', '4 attention heads each', 'd_model = 128, FFN 256',
                                'Q, K, V = three linear reads', 'of the same hidden vector',
                                'residual + LayerNorm after each step']):
            d.text((660, 140 + j * 36), t_, font=f16b if j < 2 else f16, fill=TXT if j < 2 else MUTED)
        caption(d, 'Self-attention lets "our Active" look at "their Active", our hand, the deck tracker... '
                   'so each word ends up describing itself in context. (Lines are schematic.)')
        push(im, 380 if t < 5 else 2400)
    # 3. value token with REAL attention
    att = collections.defaultdict(float)
    for k, reg in enumerate(REG): att[k] = R['attn'][k]
    tot = sum(att.values()) or 1
    for t in range(7):
        im, d = base(T, 2, TOT, '3 · The [VALUE] token reads the board (one-way)')
        draw_words(d)
        frac = min(1.0, (t + 1) / 5)
        for k in range(25):
            a = att[k] / tot
            if a < 0.015: continue
            wpx = max(1, int(a * 40 * frac))
            d.line([((VAL_XY[0]), (VAL_XY[1] + VAL_XY[3]) / 2), wcenter(k)], fill=VIO, width=wpx)
        box(d, VAL_XY, '[VALUE]', VIO, filled=1.0, font=f15b)
        v = R['value']
        if t >= 3:
            d.rounded_rectangle([740, 206, 1096, 296], 12, fill=PANEL, outline=VIO, width=2)
            d.text((756, 216), 'value head:  2-layer MLP → 3·tanh(x/3)', font=f14, fill=MUTED)
            d.text((756, 244), f'V = {v:+.2f}', font=f28b, fill=GOOD if v >= 0 else BAD)
            d.text((900, 254), '"we are behind"' if v < 0 else '"we are ahead"', font=f15, fill=MUTED)
        caption(d, 'A learned extra word attends to the 25 board words (line width = its real attention at this '
                   'decision). The mask is one-way: board words can\'t see it, so the move-picking path is '
                   'bit-identical with or without the critic.')
        push(im, 300 if t < 6 else 2800)
    # 4. legal moves -> decoder words
    moves = sorted(R['moves'], key=lambda m: -m['p'])[:5]
    MY = [140 + k * 62 for k in range(len(moves))]
    def mbox(k): return (640, MY[k], 1096, MY[k] + 44)
    for t in range(len(moves) + 2):
        im, d = base(T, 3, TOT, '4 · Every legal move becomes a "move word"')
        draw_words(d)
        d.text((640, 108), f'legal moves at this decision (turn {R["turn"]})', font=f14b, fill=GOLD)
        for k in range(min(t, len(moves))):
            box(d, mbox(k), moves[k]['label'], GOLD, filled=0.15, font=f14b)
        caption(d, 'The engine lists the legal moves. Each one is encoded from its own facts (card, target, '
                   'attack id, attack meaning, lookahead deltas: 75,659 rows) and LayerNorm\'d so a move with '
                   'many facts doesn\'t shout louder than "End turn".')
        push(im, 420 if t < len(moves) + 1 else 2200)
    # 5. decoder: cross-attn to board, self-attn among moves
    for t in range(8):
        im, d = base(T, 4, TOT, '5 · Each move asks the board, then compares with the other moves')
        draw_words(d)
        for k in range(len(moves)):
            box(d, mbox(k), moves[k]['label'], GOLD, filled=0.15, font=f14b)
        if t >= 1:
            for k in range(len(moves)):
                for j in (16, 17, 19, 20, 8 + k % 8):
                    if (k + j + t) % 3 == 0: continue
                    d.line([(640, (MY[k] + MY[k] + 44) / 2), wcenter(j)], fill=(150, 120, 50), width=1)
        if t >= 4:
            for k in range(len(moves) - 1):
                y0 = MY[k] + 22; y1 = MY[k + 1] + 22
                d.arc([1080, y0, 1110, y1], 270, 90, fill=ACC, width=3)
        caption(d, 'Cross-attention: a move looks up the board words it cares about (gold, schematic). '
                   'Self-attention: moves look at each other ("what else could I do?", blue). '
                   '2 decoder layers. (In v79, zeroing decoder self-attention cost 36 points of win rate.)')
        push(im, 380 if t < 7 else 2400)
    # 6. scores -> probabilities -> rules -> move
    for t in range(9):
        im, d = base(T, 5, TOT, '6 · Scores → probabilities → rule check → move')
        frac = min(1.0, (t + 1) / 5)
        for k, m in enumerate(moves):
            y = 120 + k * 70
            played = R['moves'][R['played']]['label'] == m['label']
            d.text((60, y), m['label'], font=f16b if played else f16, fill=GOLD if played else TXT)
            d.rounded_rectangle([60, y + 28, 760, y + 50], 6, fill=(38, 46, 66))
            d.rounded_rectangle([60, y + 28, 60 + max(3, int(700 * m['p'] * frac)), y + 50], 6,
                                fill=GOLD if played else ACC)
            d.text((780, y + 26), f"{m['p'] * 100 * frac:.0f}%", font=f18b, fill=GOLD if played else TXT)
            if played and t >= 6:
                d.rounded_rectangle([860, y + 22, 1040, y + 54], 8, fill=(60, 50, 20), outline=GOLD, width=2)
                d.text((950, y + 38), 'PLAYED', font=f16b, fill=GOLD, anchor='mm')
        caption(d, 'Each move word → one score, bounded by 2.5·tanh(x/2.5) → softmax over the legal moves. '
                   'The final bot then runs hand-written heuristics that can veto a move (e.g. a found lethal '
                   'line) before taking the top one. Real probabilities from this decision.')
        push(im, 300 if t < 8 else 3200)
    return frames, durs


# ================= GIF B: opponent attacks -> our hidden vector ===============
def gif_b():
    frames, durs = [], []
    def push(im, ms): frames.append(im); durs.append(ms)
    TOT = 5; T = 'How an opponent\'s attack reaches our hidden vector'
    TEXT = ('Teal Mask Ogerpon ex — Myriad Leaf Shower  [G][G][G]  30+\n'
            '"This attack does 30 more damage for each Energy attached to both Active Pokémon."')
    # 1. card text
    for t in range(3):
        im, d = base(T, 0, TOT, '1 · Start: the card text the model cannot read')
        d.rounded_rectangle([60, 120, 1060, 250], 14, fill=(30, 50, 34), outline=GOOD, width=2)
        for j, ln in enumerate(TEXT.split('\n')):
            d.text((84, 140 + j * 40), ln, font=f18b if j == 0 else f18, fill=TXT)
        if t >= 1:
            d.text((84, 290), 'Problem: a network trained on card IDs sees "card #120" — it can\'t know the damage', font=f16, fill=MUTED)
            d.text((84, 318), 'depends on energy on BOTH Actives, or that it can one-shot our Grimmsnarl ex.', font=f16, fill=MUTED)
        caption(d, 'Teal Mask Ogerpon ex was one of our worst matchups (18% vs one Ogerpon list in August). Its damage scales with energy, so '
                   'the threat is invisible from the card ID alone.')
        push(im, 700 if t < 2 else 2600)
    # 2. LLM schema
    rows = [('slot 3', 'scales_per_energy', '1.0'), ('slot 9', 'scale_amount', '0.3   (= 30 / 100)'),
            ('slot 52', 'scope_both', '1.0   (both Actives count)')]
    for t in range(5):
        im, d = base(T, 1, TOT, '2 · An offline LLM pass fills a fixed schema, once')
        d.rounded_rectangle([60, 110, 520, 470], 12, fill=PANEL, outline=VIO, width=2)
        d.text((80, 124), 'attack_semantics_v3.json   ["120"]', font=f15b, fill=VIO)
        js = ['{', '  "3":  1.0,', '  "9":  0.3,', '  "52": 1.0,',
              '  "name": "Teal Mask Ogerpon ex ::', '           Myriad Leaf Shower",', '  "decks": 7246', '}']
        for j, ln in enumerate(js): d.text((84, 160 + j * 30), ln, font=mono, fill=TXT)
        arrow(d, (540, 290), (600, 290), VIO, 3)
        for j, (s, n, v) in enumerate(rows[: max(0, t - 1) + (1 if t >= 1 else 0)]):
            y = 150 + j * 90
            d.rounded_rectangle([620, y, 1060, y + 70], 10, fill=PANEL, outline=LINE)
            d.text((640, y + 10), f'{s}  ·  {n}', font=f16b, fill=TXT); d.text((640, y + 38), v, font=f16, fill=GOLD)
        caption(d, '134 named slots per attack (1,021 attacks: bench damage, scales per energy / hand / bench, '
                   'ignores effects, status, conditions…) and 103 per card (420 cards), filled once by an LLM, '
                   'cross-checked by regex and by hand, then committed. The model never sees text — only slot rows.')
        push(im, 650 if t < 4 else 2800)
    # 3. engine lookahead harvest
    for t in range(6):
        im, d = base(T, 2, TOT, '3 · The game engine measures what the attack really does')
        steps = ['search_begin(): private copy of the game', 'search_step(Myriad Leaf Shower)',
                 'read the HP change on the defender', 'repeat across thousands of real positions']
        for j, s in enumerate(steps[: t + 1 if t < 4 else 4]):
            y = 120 + j * 62
            box(d, (60, y, 520, y + 46), s, ACC, filled=0.25, font=f15b)
            if j: arrow(d, (290, y - 16), (290, y - 2), ACC, 2)
        if t >= 4:
            d.rounded_rectangle([580, 120, 1060, 420], 12, fill=PANEL, outline=GOOD, width=2)
            d.text((600, 134), 'effective_damage.json  (13,136 keys)', font=f15b, fill=GOOD)
            d.text((600, 170), 'key  96 : 120 : 648', font=mono, fill=TXT)
            d.text((600, 194), '(Ogerpon ex : Myriad Leaf Shower : Grimmsnarl ex)', font=f13, fill=MUTED)
            for j, (k, v) in enumerate([('readings', '1,190'), ('observed damage', '0 … 320'),
                                         ('fitted', '30 + 30 × (energy on both Actives)'),
                                         ('e.g. 3 + 2 energy', '→ 180 damage')]):
                d.text((600, 236 + j * 40), k, font=f15, fill=MUTED); d.text((790, 236 + j * 40), v, font=f15b, fill=TXT)
        caption(d, 'Lookahead plays the move in a throwaway copy of the game, so the number is measured, not '
                   'guessed. A fitted per-attack formula turns the readings into "what would it do on THIS board".')
        push(im, 600 if t < 5 else 3000)
    # 4. written into OUR pokemon's word; hidden vector as a sum of rows
    slots = [('card id: Marnie\'s Grimmsnarl ex', 0.0), ('HP / max HP, damage counters', 0.0), ('2× Basic {D} Energy', 0.0),
             ('P_EFF_KOABLE = 1  their Active would KO me', 1.0), ('P_EFF_MARGIN  (my dmg − their HP)', 1.0),
             ('P_IN_SNIPE  their bench damage on me', 1.0), ('P_EFF_KNOWN = 1  measured, not guessed', 1.0)]
    import random; rnd = random.Random(7)
    rowvec = [[rnd.uniform(-1, 1) for _ in range(64)] for _ in slots]
    for t in range(len(slots) + 3):
        im, d = base(T, 3, TOT, '4 · The threat is written into OUR Pokémon\'s word')
        n = min(t + 1, len(slots))
        for j in range(n):
            lab, hot = slots[j]; y = 110 + j * 46
            box(d, (60, y, 520, y + 36), lab, BAD if hot else MINE, filled=0.4 if hot else 0.1, font=f14b)
            for c in range(64):                                    # this fact's embedding row
                v = rowvec[j][c]; col = (int(80 + 150 * max(0, v)), 70, int(80 + 150 * max(0, -v)))
                d.rectangle([560 + c * 7, y + 8, 560 + c * 7 + 5, y + 28], fill=col)
        if t >= len(slots):
            y = 110 + len(slots) * 46 + 10
            d.text((560, y - 6), '=  sum  →  the hidden vector for "our Active"', font=f15b, fill=GOLD)
            for c in range(64):
                v = sum(rowvec[j][c] for j in range(len(slots))) / 2.5
                col = (int(80 + 150 * max(0, min(1, v))), 70, int(80 + 150 * max(0, min(1, -v))))
                d.rectangle([560 + c * 7, y + 20, 560 + c * 7 + 5, y + 44], fill=col)
        caption(d, 'Each true fact adds its learned 128-d row (64 cells drawn, illustrative values). The danger flags are just more rows '
                   'in the same sum — so attention, the critic and every move score can use them. Rule: LETHAL / '
                   'KOABLE are only claimed from measured readings, never from a text estimate.')
        push(im, 520 if t < len(slots) + 2 else 3000)
    # 5. measured effect
    for t in range(6):
        im, d = base(T, 4, TOT, '5 · Does the bot actually use it? Measured.')
        frac = min(1.0, (t + 1) / 4)
        for j, (lab, v, col) in enumerate([('same weights, lookahead ON', 62.3, GOOD),
                                            ('same weights, lookahead rows zeroed', 37.7, BAD)]):
            y = 160 + j * 110
            d.text((80, y), lab, font=f18b, fill=TXT)
            d.rounded_rectangle([80, y + 36, 980, y + 76], 8, fill=(38, 46, 66))
            d.rounded_rectangle([80, y + 36, 80 + int(900 * v / 100 * frac), y + 76], 8, fill=col)
            d.text((1000, y + 40), f'{v * frac:.1f}%', font=f22b, fill=col)
        d.text((80, 420), 'head-to-head, 1,500 games, argmax both sides, ±2.5 pp  →  the lookahead is worth ~12 points',
               font=f16b, fill=GOLD)
        caption(d, 'The flags cost ~1.6 ms per decision. Imitation accuracy barely moved when they were removed, '
                   'but win rate did — which is why we measure features by games won, not by accuracy.')
        push(im, 380 if t < 5 else 3400)
    return frames, durs


def save(frames, durs, path):
    pal = [f.quantize(colors=128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for f in frames]
    pal[0].save(path, save_all=True, append_images=pal[1:], duration=durs, loop=0, disposal=1, optimize=True)
    frames[len(frames) // 2].save(os.path.splitext(path)[0] + '_still.png')
    print(path, len(frames), 'frames', f'{os.path.getsize(path) / 1e6:.2f} MB', f'{sum(durs) / 1000:.0f}s')


os.makedirs(OUTD, exist_ok=True)
save(*gif_a(), os.path.join(OUTD, 'how_the_model_thinks.gif'))
save(*gif_b(), os.path.join(OUTD, 'opponent_attacks_to_hidden_vector.gif'))
