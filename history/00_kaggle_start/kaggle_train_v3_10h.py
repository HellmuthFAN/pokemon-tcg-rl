"""
═══════════════════════════════════════════════════════════════════════════════
 v3 TRAINING — 24h, REAL weighted decks + estimator + warm-start/RESUME
═══════════════════════════════════════════════════════════════════════════════
 Drop-in replacement for the sample notebook's `for counter in range(5): ...` loop.
 Requires the sample's definitions ABOVE this code:
   MyModel, model, optimizer, loss_fn_enc, loss_fn_dec, device, create_node,
   battle_start/battle_select/battle_finish, search_begin/search_step/search_end,
   to_observation_class, LearnInput, SEARCH_COUNT (we override it below), math.

 WHAT'S NEW vs v2
   1. Deck pool = the REAL decks from all_decks.json (output of CODE 1), so every
      deck already carries its true tools/tech (Hop's Choice Band, Boss's Orders,
      special energy...). No synthetic variants needed — the estimator fills hidden
      cards from a real list, so MCTS sees a realistic opponent.
   2. Decks are sampled WEIGHTED by real play-rate, blended with a uniform floor
      (so Hop's/Alakazam/Lucario dominate but the tail still gets reps).
   3. WARM-START / RESUME: on launch it loads the newest out/rr_model_*.pth, so a
      24h run survives Kaggle's 12h commit cap (just re-run the commit — it resumes)
      and any crash. First run with no checkpoint = trains from the current `model`.
   4. TRAIN_HOURS = 24, frequent checkpoints.

 RUN MODES
   * Kaggle: 24h exceeds the 12h commit cap. Commit once (runs ~12h, saves
     checkpoints), then commit AGAIN — it auto-resumes from the last checkpoint.
   * Laptop/cloud (no time limit): runs the full 24h in one go.
═══════════════════════════════════════════════════════════════════════════════
"""
import time, json, glob, random, collections, gc, os, math
import torch

TRAIN_HOURS      = 10.0      # fits ONE Kaggle commit (~12h cap) — no resume needed
GAMES_PER_ROUND  = 40
CHECKPOINT_EVERY = 3
N_POOL           = 9          # top-9 archetypes = ~96% of the real meta
UNIFORM_FLOOR    = 0.30       # weight = 0.70*playrate + 0.30*uniform
BATCH_SIZE       = 128
TRAIN_SEARCH     = 10         # LOW search in training (volume > depth). Play uses time-budget.
SEARCH_COUNT     = TRAIN_SEARCH

# ── the deck THIS agent will pilot at submission (MUST match main.py MY_DECK) ──
P_PILOT    = 0.60             # share of games the HERO side pilots PILOT_DECK
PILOT_DECK = [
    11,11,11,11, 20,20,20,20, 58,58,58,58, 344,344,344,344, 345,345,345,345,
    607, 1086,1086,1086,1086, 1121, 1122,1122,1122,1122, 1123,1123,1123,1123,
    1142,1142,1142,1142, 1147, 1152,1152,1152,1152, 1182,1182,1182,1182,
    1185,1185,1185,1185, 1194,1194, 1197,1197,1197,1197, 1204,1204, 1247,
]   # Crustle (Rock wall, ex-immune) — real top list from all_decks.json

os.makedirs("out", exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
# 1.  REAL decks from all_decks.json  (CODE 1 output) — weighted by play-rate
# ─────────────────────────────────────────────────────────────────────────────
_af = (glob.glob("/kaggle/input/**/all_decks.json", recursive=True)
       + glob.glob("/kaggle/working/all_decks.json")
       + glob.glob("all_decks.json"))
assert _af, "all_decks.json not found — attach CODE 1's output as an Input."
_raw = json.load(open(_af[0]))
print("loaded real decks from", _af[0])

# keep the most-played UNIQUE 60-card lists; take top N_POOL by games
_decks = sorted([(d["games"], d["deck"]) for d in _raw if len(d.get("deck", [])) == 60],
                key=lambda x: -x[0])[:N_POOL]
POOL_DECKS = [d for (_, d) in _decks]
POOL_GAMES = [g for (g, _) in _decks]

# force-include OUR pilot deck so the bot masters it even if it's below top-N
_pilot_sorted = sorted(PILOT_DECK)
PILOT_IDX = next((i for i, d in enumerate(POOL_DECKS) if sorted(d) == _pilot_sorted), None)
if PILOT_IDX is None:
    _pg = next((d["games"] for d in _raw if sorted(d.get("deck", [])) == _pilot_sorted), 50)
    POOL_DECKS.append(list(PILOT_DECK)); POOL_GAMES.append(_pg); PILOT_IDX = len(POOL_DECKS) - 1
    print(f"pilot deck FORCE-ADDED to pool at index {PILOT_IDX}")
else:
    print(f"pilot deck already in pool at index {PILOT_IDX}")

DECK_IDX   = list(range(len(POOL_DECKS)))
_tot = sum(POOL_GAMES)
_n   = len(POOL_DECKS)
WEIGHTS = [0.70 * (g / _tot) + 0.30 * (1.0 / _n) for g in POOL_GAMES]   # OPPONENT sampling: play-rate + floor
POOL_FLAT = [collections.Counter(d) for d in POOL_DECKS]

print(f"training pool = {_n} real decks (opponent-weighted), pilot={PILOT_IDX}, P_PILOT={P_PILOT}:")
for i in range(_n):
    tag = "  <-- PILOT" if i == PILOT_IDX else ""
    print(f"  deck{i}: {POOL_GAMES[i]:5d} games  weight={WEIGHTS[i]:.3f}{tag}")

def _pick_deck():
    return random.choices(DECK_IDX, weights=WEIGHTS, k=1)[0]

# ─────────────────────────────────────────────────────────────────────────────
# 2.  DECK ESTIMATOR  (belief over the real pool; tech is already in the lists)
# ─────────────────────────────────────────────────────────────────────────────
def _observed_opponent(obs, your_index):
    opp = obs.current.players[1 - your_index]
    seen = []
    for grp in (opp.active or []), (opp.bench or []):
        for p in grp:
            if p is None: continue
            seen.append(p.id)
            seen += [e.id for e in (p.energyCards or [])]
            seen += [t.id for t in (p.tools or [])]
    seen += [c.id for c in (opp.discard or [])]
    return seen

def _guess_deck_index(seen):
    sc = collections.Counter(seen)
    best_i, best = 0, -1e9
    for i, dc in enumerate(POOL_FLAT):
        match = sum(min(sc[c], dc.get(c, 0)) for c in sc)
        miss  = sum(max(0, sc[c] - dc.get(c, 0)) for c in sc)   # penalizer: shown-but-impossible
        s = match - 3 * miss
        if s > best: best, best_i = s, i
    return best_i

def _estimate_opponent_fill(obs, your_index):
    opp = obs.current.players[1 - your_index]
    seen = _observed_opponent(obs, your_index)
    guess = list(POOL_DECKS[_guess_deck_index(seen)])     # a REAL 60-card list (tech included)
    hidden = list(guess)
    for c in seen:
        if c in hidden: hidden.remove(c)
    random.shuffle(hidden)
    dC, hC, pC = opp.deckCount, opp.handCount, len(opp.prize)
    while len(hidden) < dC + hC + pC:
        hidden.append(1)                                  # rare fallback pad
    return hidden[:dC], hidden[dC:dC+hC], hidden[dC+hC:dC+hC+pC]

# ─────────────────────────────────────────────────────────────────────────────
# 3.  MCTS agent WITH estimation  (training depth = TRAIN_SEARCH)
# ─────────────────────────────────────────────────────────────────────────────
def mcts_agent_est(obs_dict, your_deck, model):
    obs = to_observation_class(obs_dict)
    your_index = obs.current.yourIndex
    state = obs.current
    active = state.players[1 - your_index].active

    try:
        opp_deck, opp_hand, opp_prize = _estimate_opponent_fill(obs, your_index)
    except Exception:
        opp_deck  = [1072] * state.players[1 - your_index].deckCount
        opp_hand  = [1]    * state.players[1 - your_index].handCount
        opp_prize = [1]    * len(state.players[1 - your_index].prize)

    search_state = search_begin(
        obs,
        your_deck=random.sample(your_deck, state.players[your_index].deckCount),
        your_prize=random.sample(your_deck, len(state.players[your_index].prize)),
        opponent_deck=opp_deck, opponent_prize=opp_prize, opponent_hand=opp_hand,
        opponent_active=[1072] if len(active) > 0 and active[0] is None else [])
    root, sample = create_node(None, search_state, your_index, your_deck, model)

    for _ in range(SEARCH_COUNT):
        current = root
        while True:
            value = -1e9
            c = 0.4 * math.sqrt(current.visit)
            for child in current.children:
                visit = 0
                if child.node is None:
                    v = current.total / current.visit
                else:
                    v = child.node.total / child.node.visit; visit = child.node.visit
                if current.state.observation.current.yourIndex != your_index: v = -v
                v += c * child.prob / (1 + visit)
                if value < v: value = v; next = child
            if next.node is None:
                ss = search_step(current.state.searchId, next.select)
                next.node, _ = create_node(current, ss, your_index, your_deck, model)
                break
            else:
                current = next.node
                if current.state.observation.current.result >= 0:
                    current.backprop(current.value); break

    max_child = None; max_visit = -1; min_value = 10
    for child in root.children:
        if child.node is not None:
            if max_visit < child.node.visit: max_child = child; max_visit = child.node.visit
            v = child.node.total / child.node.visit
            if min_value > v: min_value = v
    sample.value = root.total / root.visit
    for i in range(len(root.children)):
        child = root.children[i]
        v = sample.value
        if child.node is None: v = min_value - v - 0.03
        else: v = child.node.total / child.node.visit - v
        sample.policy[i] = max(-1.0, min(1.0, v))
    search_end()
    return (max_child.select, sample)

# ─────────────────────────────────────────────────────────────────────────────
# 4.  ONE weighted self-play game
# ─────────────────────────────────────────────────────────────────────────────
def play_one_game(model, sample_list):
    # hero side pilots OUR deck P_PILOT of the time (so the bot MASTERS piloting it);
    # opponent side is always meta-weighted (so it learns the real field). The shared
    # brain still learns to pilot the meta decks via the opponent seat.
    a = PILOT_IDX if random.random() < P_PILOT else _pick_deck()
    b = _pick_deck()
    side_decks = [POOL_DECKS[a], POOL_DECKS[b]]
    obs, start = battle_start(side_decks[0], side_decks[1])
    if start.errorPlayer >= 0:
        print(f"  ! deck error decks {a} vs {b} type={start.errorType}"); return
    samples = [[], []]
    while obs["current"]["result"] < 0:
        side = obs["current"]["yourIndex"]
        selected, sample = mcts_agent_est(obs, side_decks[side], model)
        samples[side].append(sample)
        obs = battle_select(selected)
    battle_finish()
    for i in range(2):
        LAMBDA = 0.9
        value = 1.0 if i == obs["current"]["result"] else -1.0
        for s in reversed(samples[i]):
            s.value = (value + s.value) * 0.5
            value = value * LAMBDA + s.value * (1.0 - LAMBDA)
            sample_list.append(s)

# ─────────────────────────────────────────────────────────────────────────────
# 5.  Batched Huber training step (identical to the sample)
# ─────────────────────────────────────────────────────────────────────────────
def train_on(sample_list):
    random.shuffle(sample_list)
    for i in range(len(sample_list) // BATCH_SIZE):
        input_enc = LearnInput(); input_dec = LearnInput()
        mask = []; label_enc = []; label_dec = []
        start = BATCH_SIZE * i
        for j in range(start, start + BATCH_SIZE):
            sample = sample_list[j]
            input_enc.add(sample.sv_enc); input_dec.add(sample.sv_dec)
            label_enc.append(sample.value); label_dec.extend(sample.policy)
            for _ in range(len(sample.policy)): mask.append(1.0)
            for _ in range(64 - len(sample.policy)):
                mask.append(0.0); label_dec.append(0.0); input_dec.offset.append(len(input_dec.index))
        mask_t  = torch.tensor(mask, dtype=torch.float32, device=device).view(BATCH_SIZE, -1)
        lab_enc = torch.tensor(label_enc, dtype=torch.float32, device=device).view(BATCH_SIZE, -1)
        lab_dec = torch.tensor(label_dec, dtype=torch.float32, device=device).view(BATCH_SIZE, -1)
        optimizer.zero_grad()
        out_enc, out_dec = model(
            torch.tensor(input_enc.index, dtype=torch.int32, device=device),
            torch.tensor(input_enc.value, dtype=torch.float32, device=device),
            torch.tensor(input_enc.offset, dtype=torch.int32, device=device),
            torch.tensor(input_dec.index, dtype=torch.int32, device=device),
            torch.tensor(input_dec.value, dtype=torch.float32, device=device),
            torch.tensor(input_dec.offset, dtype=torch.int32, device=device))
        loss_enc = loss_fn_enc(out_enc, lab_enc)
        loss_dec = (loss_fn_dec(out_dec, lab_dec) * mask_t).sum() / float(BATCH_SIZE)
        (loss_enc + loss_dec).backward(); optimizer.step()

# ─────────────────────────────────────────────────────────────────────────────
# 6.  WARM-START / RESUME  (survives the 12h Kaggle cap & crashes)
# ─────────────────────────────────────────────────────────────────────────────
_ckpts = sorted(glob.glob("out/rr_model_*.pth"), key=os.path.getmtime)
_start_round = 0
if _ckpts:
    model.load_state_dict(torch.load(_ckpts[-1], map_location=device))
    try: _start_round = int(_ckpts[-1].split("_")[-1].split(".")[0]) + 1
    except: pass
    print(f"RESUMING from {_ckpts[-1]}  (round {_start_round})")
else:
    print("fresh start (no checkpoint found) — training from current model weights")

# ─────────────────────────────────────────────────────────────────────────────
# 7.  THE 24-HOUR LOOP
# ─────────────────────────────────────────────────────────────────────────────
start_t = time.time(); deadline = start_t + TRAIN_HOURS * 3600
rnd = _start_round
print(f"\nv3 weighted self-play, target {TRAIN_HOURS}h, SEARCH_COUNT={SEARCH_COUNT}, pool={_n} ...")
while time.time() < deadline:
    model.eval()
    sample_list = []
    with torch.inference_mode():
        for _ in range(GAMES_PER_ROUND):
            if time.time() >= deadline: break
            play_one_game(model, sample_list)
    if len(sample_list) >= BATCH_SIZE:
        model.train(); train_on(sample_list)
    if rnd % CHECKPOINT_EVERY == 0:
        torch.save(model.state_dict(), f"out/rr_model_{rnd}.pth")
        torch.save(model.state_dict(), "out/rr_model_final.pth")   # always keep a 'final'
        print(f"[{(time.time()-start_t)/60:6.0f} min] round {rnd:5d}  samples={len(sample_list)}", flush=True)
    rnd += 1
    gc.collect()

torch.save(model.state_dict(), "out/rr_model_final.pth")
print(f"DONE — reached round {rnd}. Final: out/rr_model_final.pth")
