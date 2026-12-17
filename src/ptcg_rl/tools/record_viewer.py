# -*- coding: utf-8 -*-
"""Screen-record a replay playing in the hosted PTCG viewer (the page that
visualizer (2).html opens: POST json=<file> to ptcgvis.heroz.jp/Visualizer/Replay/0).

    python record_viewer.py replay.json out.mp4 [speed_radio_id=speed1]

Frames come from Chromium's screencast (every repaint, with timestamps), are
cropped to log + board + controls (the raw-JSON Observation panel on the far
right is dropped) and re-timed onto a constant 30 fps MP4.
"""
import sys, io, os, base64, time, shutil, bisect
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
from playwright.sync_api import sync_playwright
from PIL import Image
import numpy as np, imageio.v2 as imageio

REPLAY, OUT = sys.argv[1], sys.argv[2]
SPEED = sys.argv[3] if len(sys.argv) > 3 else 'speed1'
VW, VH = 1920, 1000
CROP = (0, 0, 1644, 990)          # x0, y0, x1, y1 -> log panel, board, slider/speed controls
FPS = 30
TMP = os.path.splitext(OUT)[0] + '_frames'
shutil.rmtree(TMP, ignore_errors=True); os.makedirs(TMP)

payload = open(REPLAY, encoding='utf-8').read()
frames = []                       # (timestamp, path)

with sync_playwright() as p:
    b = p.chromium.launch(channel='msedge', headless=True)
    pg = b.new_page(viewport={'width': VW, 'height': VH})
    cdp = pg.context.new_cdp_session(pg)

    def on_frame(ev):
        ts = ev['metadata'].get('timestamp') or time.time()
        path = os.path.join(TMP, f'{len(frames):06d}.jpg')
        with open(path, 'wb') as fh:
            fh.write(base64.b64decode(ev['data']))
        frames.append((ts, path))
        try:
            cdp.send('Page.screencastFrameAck', {'sessionId': ev['sessionId']})
        except Exception:
            pass
    cdp.on('Page.screencastFrame', on_frame)

    pg.set_content('<form id="f" method="POST" action="https://ptcgvis.heroz.jp/Visualizer/Replay/0">'
                   '<input type="hidden" name="json" id="j"></form>')
    pg.evaluate('(t)=>{document.getElementById("j").value=t;document.getElementById("f").submit();}', payload)
    pg.wait_for_selector('#slide', timeout=60000)
    pg.wait_for_load_state('networkidle', timeout=60000)
    pg.check('#' + SPEED)
    # The slider starts with a placeholder max of 100 and is only resized once the
    # replay is parsed -- take the true length from the replay file itself and
    # wait until the viewer agrees.
    import json as _json
    total = len(_json.loads(payload))
    pg.wait_for_function(f'()=>+document.getElementById("slide").max === {total}', timeout=60000)
    print(f'viewer loaded: {total} steps, speed {SPEED}', flush=True)

    cdp.send('Page.startScreencast', {'format': 'jpeg', 'quality': 92, 'maxWidth': VW,
                                      'maxHeight': VH, 'everyNthFrame': 1})
    t0 = time.time(); first_move = None; done_at = None; last = 0
    while True:
        pg.wait_for_timeout(250)
        idx = int(pg.evaluate('()=>document.getElementById("slideindex").value') or 1)
        now = time.time()
        if idx > 1 and first_move is None:
            first_move = now
        if idx != last and idx % 20 == 0:
            print(f'  step {idx}/{total}  t={now - t0:.0f}s', flush=True)
        last = idx
        if idx >= total and done_at is None:
            done_at = now
        if done_at and now - done_at > 6:          # hold the final board 6 s
            break
        if now - t0 > 1500:
            print('timeout'); break
    cdp.send('Page.stopScreencast')
    pg.wait_for_timeout(300)
    b.close()

print(f'captured {len(frames)} repaints in {time.time() - t0:.0f}s')
# Screencast timestamps are epoch seconds; trim the image-loading lull before the
# first step change down to 2 s, then resample to constant FPS.
ts = [f[0] for f in frames]
start = ts[0]
if first_move is not None:
    lull_end = ts[0] + (first_move - t0)
    start = max(ts[0], lull_end - 2.0)
end = ts[-1]
w = imageio.get_writer(OUT, fps=FPS, codec='libx264', quality=8, pixelformat='yuv420p',
                       macro_block_size=2)
n = 0; cache_i, cache_img = -1, None
t = start
while t <= end:
    i = max(0, bisect.bisect_right(ts, t) - 1)
    if i != cache_i:
        cache_img = np.asarray(Image.open(frames[i][1]).convert('RGB').crop(CROP))
        cache_i = i
    w.append_data(cache_img); n += 1
    t += 1.0 / FPS
w.close()
shutil.rmtree(TMP, ignore_errors=True)
print(f'{OUT}: {n} frames, {n / FPS:.0f}s at {FPS}fps, {CROP[2]-CROP[0]}x{CROP[3]-CROP[1]}')
