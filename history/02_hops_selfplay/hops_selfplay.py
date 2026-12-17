"""
═══════════════════════════════════════════════════════════════════════════════
 hops_selfplay.py — HOP'S SNORLAX MIRROR SELF-PLAY (exploration + anti-overtrain fix)
 ── module name matches what hops_bench.py / hops_log_size_probe.py /
    hops_bench_idle.py already import as `hops_selfplay` — drop-in replacement. ──
═══════════════════════════════════════════════════════════════════════════════
 Same matchup, same reward (terminal win=+1/loss=-1, TD(lambda=0.9) backward,
 unchanged), same known_deck_fill() exact-opponent reconstruction as v1.

 WHAT CHANGED FROM v1, AND WHY (exploration):
   v1's self-play structurally reconfirmed whatever the network already
   believed rather than exploring:
     1. SEARCH_COUNT was only 10 sims/move.
     2. The policy prior used exp(policy*10.0) — already near one-hot before
        search starts.
     3. No Dirichlet noise at the root.
     4. Move selection was pure greedy argmax-by-visit-count.
   Fixed here: SEARCH_COUNT raised (env TRAIN_SEARCH, default 30), POLICY_TEMP
   softened (env, default 5.0), Dirichlet noise mixed into ROOT priors only
   (env DIRICHLET_EPS/DIRICHLET_ALPHA), and move selection samples
   visit_count^(1/T) for early turns (env MOVE_TEMPERATURE, TEMP_CUTOFF_TURN)
   before going greedy late-game.

 WHAT'S NEW (anti-overtraining, requested explicitly):
   v1 had NO signal for "is self-play actually improving anything" — it just
   ran for TRAIN_HOURS and saved whatever was running when the clock ran out.
   hops_bc_train.py already does this right for the BC stage (team-held-out
   val split, early stop on val-loss plateau, entropy-floor guard against
   policy collapse). This file ports the same philosophy to self-play:
     - evaluate_vs_random(): every EVAL_EVERY rounds, play EVAL_GAMES games
       against a uniformly-random opponent and report win rate. This is the
       frozen, model-independent yardstick mirror self-play can't give you
       (two improving copies of itself will always hover near 50% against
       each other regardless of actual skill level).
     - Only checkpoints that BEAT the best-so-far eval win rate are saved as
       out/rr_model_best.pth — "final" is whatever the clock stopped on,
       "best" is whatever actually measured better. Submit "best", not "final".
     - root_entropy tracking: average normalized entropy of the ROOT's prior
       distribution (post Dirichlet-noise) is computed every move and reported
       per round. If it collapses below ENTROPY_FLOOR, self-play is at risk of
       the same "always picks the same line" failure BC's entropy floor
       guards against, except now happening to the live model mid-RL instead
       of in the offline BC step -- printed as a warning so you notice it
       happening, training does not auto-abort (self-play is not supposed to
       fully stop, unlike the offline BC fit).

 This is a TRAINING script. The submission/inference agent is intentionally
 untouched elsewhere -- at deployment time you want pure greedy, zero-noise
 behavior, which is NOT what this file does (this file is for generating
 self-play training data, not for playing the actual competition).
═══════════════════════════════════════════════════════════════════════════════
"""
import os, sys, json, time, math, random, collections, glob, gzip
if os.environ.get("HOPS_FORCE_CPU") == "1":
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import torch
import numpy as np
import multiprocessing, queue

for _p in (glob.glob('/kaggle/input/**/cg-lib', recursive=True)
           + glob.glob('/kaggle_simulations/**/cg-lib', recursive=True)
           + ["_cgtest"]
           + glob.glob('**/cg-lib', recursive=True)):
    if _p and _p not in sys.path:
        sys.path.insert(0, _p)
from cg.api import (
    AreaType, OptionType, SelectContext, all_attack, all_card_data,
    search_begin, search_end, search_step, to_observation_class,
)
from cg.game import battle_start, battle_select, battle_finish

def _find(filename, required=True):
    cands = ([filename]
             + glob.glob(f'/kaggle/input/**/{filename}', recursive=True)
             + glob.glob(f'/kaggle/working/**/{filename}', recursive=True)
             + glob.glob(f'**/{filename}', recursive=True))
    for c in cands:
        if os.path.exists(c): return c
    if required:
        raise FileNotFoundError(f"{filename} not found; searched {cands[:6]}")
    return None

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device:", device)

TRAIN_HOURS      = float(os.environ.get("TRAIN_HOURS", 10.0))
GAMES_PER_ROUND  = int(os.environ.get("GAMES_PER_ROUND", 40))
CHECKPOINT_EVERY = int(os.environ.get("CHECKPOINT_EVERY", 3))
BATCH_SIZE       = 128

# ── exploration knobs ─────────────────────────────────────────────────────────
TRAIN_SEARCH      = int(os.environ.get("TRAIN_SEARCH", 30))      # was hardcoded 10
SEARCH_COUNT      = TRAIN_SEARCH
POLICY_TEMP       = float(os.environ.get("POLICY_TEMP", 5.0))    # was hardcoded 10.0
DIRICHLET_EPS     = float(os.environ.get("DIRICHLET_EPS", 0.25))
DIRICHLET_ALPHA   = float(os.environ.get("DIRICHLET_ALPHA", 0.3))
TEMP_CUTOFF_TURN  = int(os.environ.get("TEMP_CUTOFF_TURN", 16))
MOVE_TEMPERATURE  = float(os.environ.get("MOVE_TEMPERATURE", 1.0))

# ── prize-shaping reward knobs (potential-based; event reward = Φ(s') − Φ(s)) ──
PRIZE_ALPHA0      = float(os.environ.get("PRIZE_ALPHA0", 0.3))       # value of the FULL 6-prize swing; per prize = alpha/6. set 0 to disable
PRIZE_ANNEAL_FRAC = float(os.environ.get("PRIZE_ANNEAL_FRAC", 0.7))  # alpha decays 0.3 -> 0 over this fraction of TRAIN_HOURS, then pure win/loss
TD_LAMBDA         = float(os.environ.get("TD_LAMBDA", 0.8))          # backward TD(lambda); 0.8 to let the dense prize signal bite locally

# ── training-wise exploration decay (layers ON TOP of within-game temperature) ─
EXPLORE_FLOOR     = float(os.environ.get("EXPLORE_FLOOR", 0.4))      # exploration scales 1.0 -> this floor over training; NEVER 0

# ── anti-overtraining knobs ───────────────────────────────────────────────────
EVAL_EVERY        = int(os.environ.get("EVAL_EVERY", 5))         # rounds between eval-vs-random checks
EVAL_GAMES        = int(os.environ.get("EVAL_GAMES", 20))
ENTROPY_FLOOR     = float(os.environ.get("ENTROPY_FLOOR", 0.15))  # same threshold concept as hops_bc_train.py

NUM_WORKERS      = int(os.environ.get("NUM_WORKERS", min(3, max(1, (os.cpu_count() or 4) - 1))))
RELOAD_EVERY     = int(os.environ.get("RELOAD_EVERY", 5))

LOG_GAMES = os.environ.get("LOG_GAMES", "1") == "1"

os.makedirs("out", exist_ok=True)

PILOT_DECK = json.load(open(_find("hops_pilot_deck.json")))
assert len(PILOT_DECK) == 60
POOL_DECKS = [PILOT_DECK]

all_card   = all_card_data()
card_table = {c.cardId: c for c in all_card}
card_count = max(all_card, key=lambda c: c.cardId).cardId + 1
attack_count = max(all_attack(), key=lambda a: a.attackId).attackId + 1
num_words_encoder    = 24
encoder_size         = 22000
decoder_main_feature = 8
decoder_attack_offset = 14
decoder_card_offset   = decoder_attack_offset + attack_count
decoder_size = decoder_card_offset + (1 + decoder_main_feature + SelectContext.RECOVER_SPECIAL_CONDITION) * card_count

class SparseVector:
    def __init__(self):
        self.index = []; self.value = []; self.offset = []; self.pos = 0
    def add(self, index, value):
        value = float(value)
        if value != 0.0:
            self.index.append(self.pos + index); self.value.append(value)
    def add_pos(self, pos): self.pos += pos
    def add_single(self, value):
        value = float(value)
        if value != 0.0:
            self.index.append(self.pos); self.value.append(value)
        self.pos += 1
    def word_start(self): self.offset.append(len(self.index))

def add_card(sv, card):
    if card is not None: sv.add(card.id, 1)
    sv.add_pos(card_count)

def add_cards(sv, cards, value):
    if cards is not None:
        for card in cards: sv.add(card.id, value)
    sv.add_pos(card_count)

def add_pokemon(sv, poke):
    if poke is None:
        sv.add_single(1); sv.add_pos(1 + 3 * card_count)
    else:
        sv.add_single(0); sv.add_single(poke.hp / 400)
        add_card(sv, poke); add_cards(sv, poke.tools, 1.0); add_cards(sv, poke.energyCards, 0.5)

def add_player(sv, ps):
    sv.add_single(ps.deckCount / 60); sv.add_single(len(ps.discard) / 60)
    sv.add_single(ps.handCount / 8); sv.add_single(len(ps.bench) / 5)
    sv.add(len(ps.prize), 1); sv.add_pos(7)
    sv.add_single(ps.poisoned); sv.add_single(ps.burned); sv.add_single(ps.asleep)
    sv.add_single(ps.paralyzed); sv.add_single(ps.confused)
    add_cards(sv, ps.discard, 0.25)

def get_encoder_input(obs, your_deck):
    your_index = obs.current.yourIndex
    state = obs.current
    sv = SparseVector()
    for i in range(2):
        ps = state.players[i ^ your_index]
        for j in range(8):
            sv.word_start(); pos = sv.pos
            if j < len(ps.bench): add_pokemon(sv, ps.bench[j])
            else: add_pokemon(sv, None)
            if j != 7: sv.pos = pos
    for i in range(2):
        ps = state.players[i ^ your_index]
        sv.word_start()
        if 0 < len(ps.active): add_pokemon(sv, ps.active[0])
        else: add_pokemon(sv, None)
    for i in range(2):
        ps = state.players[i ^ your_index]
        sv.word_start(); add_player(sv, ps)
    sv.word_start(); add_cards(sv, state.players[your_index].hand, 0.25)
    sv.word_start()
    for id in your_deck: sv.add(id, 0.25)
    sv.add_pos(card_count)
    sv.word_start(); add_cards(sv, state.stadium, 1.0)
    sv.word_start(); sv.add_single(1); sv.add_single(state.turn / 10); sv.add_single(state.firstPlayer == your_index)
    return sv

def get_card(obs, area, index, player_index):
    ps = obs.current.players[player_index]
    match area:
        case AreaType.DECK: return obs.select.deck[index]
        case AreaType.HAND: return ps.hand[index]
        case AreaType.DISCARD: return ps.discard[index]
        case AreaType.ACTIVE: return ps.active[index]
        case AreaType.BENCH: return ps.bench[index]
        case AreaType.PRIZE: return ps.prize[index]
        case AreaType.STADIUM: return obs.current.stadium[index]
        case AreaType.LOOKING: return obs.current.looking[index]
        case _: return None

def decoder_main(sv, feature_index, card):
    if card is not None:
        sv.add(decoder_card_offset + feature_index * card_count + card.id, 1)

def decoder_card_id(sv, context, card_id):
    sv.add(decoder_card_offset + (decoder_main_feature + context) * card_count + card_id, 1)

def decoder_card(sv, context, card):
    if card is not None: decoder_card_id(sv, context, card.id)

def get_decoder_input(obs, actions):
    sv = SparseVector()
    your_index = obs.current.yourIndex
    ps = obs.current.players[your_index]
    context = obs.select.context
    for action in actions:
        sv.word_start()
        if len(action) == 0:
            sv.add(0, 1); continue
        for i in action:
            o = obs.select.option[i]
            match o.type:
                case OptionType.END: sv.add(1, 1)
                case OptionType.YES: sv.add(2, 1)
                case OptionType.NO: sv.add(3, 1)
                case OptionType.SPECIAL_CONDITION: sv.add(4 + o.specialConditionType, 1)
                case OptionType.NUMBER: sv.add(9 + min(o.number, 4), 1)
                case OptionType.ATTACK: sv.add(decoder_attack_offset + o.attackId, 1)
                case OptionType.PLAY: decoder_main(sv, 0, ps.hand[o.index])
                case OptionType.ATTACH:
                    decoder_main(sv, 1, get_card(obs, o.area, o.index, your_index))
                    decoder_main(sv, 2, get_card(obs, o.inPlayArea, o.inPlayIndex, your_index))
                case OptionType.EVOLVE:
                    decoder_main(sv, 3, get_card(obs, o.area, o.index, your_index))
                    decoder_main(sv, 4, get_card(obs, o.inPlayArea, o.inPlayIndex, your_index))
                case OptionType.ABILITY: decoder_main(sv, 5, get_card(obs, o.area, o.index, your_index))
                case OptionType.DISCARD: decoder_main(sv, 6, get_card(obs, o.area, o.index, your_index))
                case OptionType.RETREAT: decoder_main(sv, 7, ps.active[0])
                case OptionType.CARD: decoder_card(sv, context, get_card(obs, o.area, o.index, o.playerIndex))
                case OptionType.TOOL_CARD:
                    card = get_card(obs, o.area, o.index, o.playerIndex)
                    decoder_card(sv, context, card.tools[o.toolIndex])
                case OptionType.ENERGY_CARD | OptionType.ENERGY:
                    card = get_card(obs, o.area, o.index, o.playerIndex)
                    decoder_card(sv, context, card.energyCards[o.energyIndex])
                case OptionType.SKILL: decoder_card_id(sv, context, o.cardId)
    return sv

class DecoderLayer(torch.nn.Module):
    def __init__(self, d_model, num_heads, d_feedforward):
        super().__init__()
        self.attention = torch.nn.MultiheadAttention(d_model, num_heads)
        self.fc1 = torch.nn.Linear(d_model, d_feedforward)
        self.fc2 = torch.nn.Linear(d_feedforward, d_model)
        self.norm1 = torch.nn.LayerNorm(d_model)
        self.norm2 = torch.nn.LayerNorm(d_model)
    def forward(self, x, encoder_out):
        y, _ = self.attention(x, encoder_out, encoder_out, need_weights=False)
        res = self.norm1(x + y)
        y = torch.nn.functional.relu(self.fc1(res))
        y = self.fc2(y)
        return self.norm2(res + y)

class MyModel(torch.nn.Module):
    def __init__(self, d_model, num_heads, d_feedforward, num_layers_encoder, num_layers_decoder):
        super().__init__()
        self.d_model = d_model
        self.encoder_bag = torch.nn.EmbeddingBag(encoder_size, d_model, mode="sum")
        enc = torch.nn.TransformerEncoderLayer(d_model, num_heads, d_feedforward, 0)
        self.encoder = torch.nn.TransformerEncoder(enc, num_layers_encoder, enable_nested_tensor=False)
        self.encoder_fc = torch.nn.Linear(d_model, 1)
        self.decoder_bag = torch.nn.EmbeddingBag(decoder_size, d_model, mode="sum")
        self.decoder = torch.nn.ModuleList(DecoderLayer(d_model, num_heads, d_feedforward) for _ in range(num_layers_decoder))
        self.decoder_fc = torch.nn.Linear(d_model, 1)
    def forward(self, ie, ve, oe, idc, vdc, odc):
        v = self.encoder_bag(ie, oe, ve).reshape(-1, num_words_encoder, self.d_model).transpose(0, 1)
        batch = v.size(1)
        enc = self.encoder(v)
        value = torch.tanh(self.encoder_fc(enc).mean(0))
        p = self.decoder_bag(idc, odc, vdc).reshape(batch, -1, self.d_model).transpose(0, 1)
        for layer in self.decoder:
            p = layer(p, enc)
        p = torch.tanh(self.decoder_fc(p).transpose(0, 1).view(batch, -1))
        return value, p

def eval_nn(sv_enc, sv_dec, model):
    dev = next(model.parameters()).device
    value, policy = model(
        torch.tensor(sv_enc.index, dtype=torch.int32, device=dev),
        torch.tensor(sv_enc.value, dtype=torch.float32, device=dev),
        torch.tensor(sv_enc.offset, dtype=torch.int32, device=dev),
        torch.tensor(sv_dec.index, dtype=torch.int32, device=dev),
        torch.tensor(sv_dec.value, dtype=torch.float32, device=dev),
        torch.tensor(sv_dec.offset, dtype=torch.int32, device=dev))
    return value.tolist()[0][0], policy.tolist()[0]

class Sample:
    def __init__(self, sv_enc, sv_dec, value, policy, root_entropy=None):
        self.sv_enc = sv_enc; self.sv_dec = sv_dec; self.value = value; self.policy = policy
        self.root_entropy = root_entropy   # set only on root samples, for monitoring
        self.phi = 0.0                     # Φ(s): prize-lead potential at this state (set in play_one_game)
class Child:
    def __init__(self, select, prob): self.node = None; self.select = select; self.prob = prob
class Node:
    def __init__(self, parent, state):
        self.value = -2.0; self.total = 0.0; self.visit = 0
        self.parent = parent; self.children = []; self.state = state
    def backprop(self, value):
        self.total += value; self.visit += 1
        if self.parent is not None: self.parent.backprop(value)

def create_node(parent, search_state, your_index, your_deck, model, is_root=False, dirichlet_eps=0.0):
    node = Node(parent, search_state)
    obs = search_state.observation; state = obs.current
    if state.result >= 0:
        node.value = 0 if state.result == 2 else (1 if state.result == your_index else -1)
        node.backprop(node.value); return node, None
    actions = []; indices = list(range(obs.select.maxCount))
    for _ in range(64):
        actions.append(indices.copy())
        for i in range(len(indices)):
            idx = len(indices) - i - 1
            if indices[idx] < len(obs.select.option) - i - 1:
                indices[idx] += 1
                for j in range(idx + 1, len(indices)): indices[j] = indices[j - 1] + 1
                break
        else: break
    sv_enc = get_encoder_input(obs, your_deck); sv_dec = get_decoder_input(obs, actions)
    value, policy = eval_nn(sv_enc, sv_dec, model)
    v = value if state.yourIndex == your_index else -value
    node.value = v; node.backprop(v)
    s = 0.0
    for i in range(len(policy)):
        p = math.exp(policy[i] * POLICY_TEMP); node.children.append(Child(actions[i], p)); s += p
    for c in node.children: c.prob /= s

    root_entropy = None
    if is_root and len(node.children) > 1 and dirichlet_eps > 0:
        # Dirichlet noise mixed into ROOT priors only -- never on internal expansions
        noise = np.random.dirichlet([DIRICHLET_ALPHA] * len(node.children))
        for c, n in zip(node.children, noise):
            c.prob = (1 - dirichlet_eps) * c.prob + dirichlet_eps * float(n)
        # monitoring only: normalized entropy of the (noised) root prior, for overtraining detection
        probs = np.array([c.prob for c in node.children])
        ent = -(probs * np.log(np.clip(probs, 1e-9, None))).sum()
        root_entropy = float(ent / math.log(len(node.children)))

    sample = Sample(sv_enc, sv_dec, v, [0.0] * len(policy), root_entropy=root_entropy)
    return node, sample

def known_deck_fill(obs, your_index):
    opp = obs.current.players[1 - your_index]
    dC, hC, pC = opp.deckCount, opp.handCount, len(opp.prize)
    seen = []
    for grp in ((opp.active or []), (opp.bench or [])):
        for p in grp:
            if p is None: continue
            seen.append(p.id)
            seen += [e.id for e in (p.energyCards or [])]
            seen += [t.id for t in (p.tools or [])]
    seen += [c.id for c in (opp.discard or [])]
    hidden = list(PILOT_DECK)
    for c in seen:
        if c in hidden: hidden.remove(c)
    random.shuffle(hidden)
    while len(hidden) < dC + hC + pC:
        hidden.append(1)
    return hidden[:dC], hidden[dC:dC + hC], hidden[dC + hC:dC + hC + pC]

def mcts_agent_known(obs_dict, your_deck, model, explore_f=1.0, noisy=True):
    obs = to_observation_class(obs_dict)
    your_index = obs.current.yourIndex
    state = obs.current
    active = state.players[1 - your_index].active

    opp_deck, opp_hand, opp_prize = known_deck_fill(obs, your_index)

    search_state = search_begin(
        obs,
        your_deck=random.sample(your_deck, state.players[your_index].deckCount),
        your_prize=random.sample(your_deck, len(state.players[your_index].prize)),
        opponent_deck=opp_deck, opponent_prize=opp_prize, opponent_hand=opp_hand,
        opponent_active=[1072] if len(active) > 0 and active[0] is None else [])
    root, sample = create_node(None, search_state, your_index, your_deck, model, is_root=True,
                               dirichlet_eps=(DIRICHLET_EPS * explore_f if noisy else 0.0))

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
                if value < v: value = v; next_child = child
            if next_child.node is None:
                ss = search_step(current.state.searchId, next_child.select)
                next_child.node, _ = create_node(current, ss, your_index, your_deck, model)  # is_root=False
                break
            else:
                current = next_child.node
                if current.state.observation.current.result >= 0:
                    current.backprop(current.value); break

    # temperature-sampled move selection during self-play
    visits = np.array([child.node.visit if child.node is not None else 0 for child in root.children], dtype=np.float64)
    turn = state.turn
    temperature = (MOVE_TEMPERATURE * explore_f) if (noisy and turn <= TEMP_CUTOFF_TURN) else 0.0

    if temperature > 0.01 and visits.sum() > 0:
        probs = visits ** (1.0 / temperature)
        probs = probs / probs.sum()
        max_child = root.children[int(np.random.choice(len(root.children), p=probs))]
    elif visits.sum() > 0:
        max_child = root.children[int(np.argmax(visits))]
    else:
        max_child = root.children[0]

    min_value = 10
    for child in root.children:
        if child.node is not None:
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

# ═════════════════════════════════════════════════════════════════════════════
# EVAL HARNESS (anti-overtraining) — frozen, model-independent yardstick
# ═════════════════════════════════════════════════════════════════════════════
def random_agent(obs_dict):
    obs = to_observation_class(obs_dict)
    n, k = len(obs.select.option), obs.select.maxCount
    return random.sample(range(n), min(k, n)) if n > 0 else []

def evaluate_vs_random(model, n_games=EVAL_GAMES):
    wins = 0; losses = 0; draws = 0
    with torch.inference_mode():
        for i in range(n_games):
            obs, start = battle_start(PILOT_DECK, PILOT_DECK)
            if start.errorPlayer >= 0:
                continue
            your_index = i % 2   # alternate sides so the deck/turn-order isn't a confound
            while obs["current"]["result"] < 0:
                if obs["current"]["yourIndex"] == your_index:
                    selected, _ = mcts_agent_known(obs, PILOT_DECK, model, explore_f=0.0, noisy=False)  # greedy yardstick
                else:
                    selected = random_agent(obs)
                obs = battle_select(selected)
            battle_finish()
            result = obs["current"]["result"]
            if result == 2: draws += 1
            elif result == your_index: wins += 1
            else: losses += 1
    total = wins + losses + draws
    win_rate = wins / total if total > 0 else 0.0
    return win_rate, wins, losses, draws

# ═════════════════════════════════════════════════════════════════════════════
def _save_game_log(game_id, steps, rewards):
    os.makedirs("out/logs", exist_ok=True)
    episode = {"info": {"TeamNames": ["hops-snorlax-A", "hops-snorlax-B"]},
               "rewards": rewards, "steps": steps}
    tag = game_id if game_id is not None else f"u{os.getpid()}_{random.randint(0, 999999)}"
    path = f"out/logs/game_{tag}.json.gz"
    tmp = path + ".tmp"
    with gzip.open(tmp, "wt", encoding="utf-8") as f:
        json.dump(episode, f)
    os.replace(tmp, path)

def play_one_game(model, sample_list, game_id=None, entropy_list=None, prize_alpha=0.0, explore_f=1.0):
    obs, start = battle_start(PILOT_DECK, PILOT_DECK)
    if start.errorPlayer >= 0:
        print(f"  ! deck error type={start.errorType}"); return
    samples = [[], []]
    steps = [] if LOG_GAMES else None
    while obs["current"]["result"] < 0:
        side = obs["current"]["yourIndex"]
        selected, sample = mcts_agent_known(obs, PILOT_DECK, model, explore_f=explore_f)
        my_rem  = len(obs["current"]["players"][side]["prize"])
        opp_rem = len(obs["current"]["players"][1 - side]["prize"])
        sample.phi = prize_alpha * (opp_rem - my_rem) / 6.0   # Φ(s): prize lead from this player's view
        samples[side].append(sample)
        if entropy_list is not None and sample.root_entropy is not None:
            entropy_list.append(sample.root_entropy)
        if LOG_GAMES:
            pair = [None, None]
            pair[side]     = {"observation": obs, "action": selected, "status": "ACTIVE", "reward": None}
            pair[1 - side] = {"observation": None, "action": [], "status": "INACTIVE", "reward": None}
            steps.append(pair)
        obs = battle_select(selected)
    battle_finish()
    if LOG_GAMES:
        result = obs["current"]["result"]
        log_rewards = [0.0, 0.0] if result == 2 else [1.0 if i == result else -1.0 for i in range(2)]
        steps.append([
            {"observation": obs, "action": [], "status": "DONE", "reward": log_rewards[0]},
            {"observation": obs, "action": [], "status": "DONE", "reward": log_rewards[1]},
        ])
        _save_game_log(game_id, steps, log_rewards)
    final_rem = [len(obs["current"]["players"][k]["prize"]) for k in range(2)]
    res = obs["current"]["result"]
    for i in range(2):
        LAMBDA = TD_LAMBDA
        value = 0.0 if res == 2 else (1.0 if i == res else -1.0)          # terminal win/loss (draw -> 0)
        phi_next = prize_alpha * (final_rem[1 - i] - final_rem[i]) / 6.0   # Φ at the terminal state, player i view
        for s in reversed(samples[i]):
            value += (phi_next - s.phi)             # potential-based prize reward  F = Φ(s') − Φ(s)
            s.value = (value + s.value) * 0.5
            s.value = max(-1.0, min(1.0, s.value))  # keep target inside tanh's range
            value = value * LAMBDA + s.value * (1.0 - LAMBDA)
            phi_next = s.phi
            sample_list.append(s)

class LearnInput:
    def __init__(self): self.index = []; self.value = []; self.offset = []
    def add(self, sv):
        base = len(self.index)
        self.index.extend(sv.index); self.value.extend(sv.value)
        self.offset.extend(o + base for o in sv.offset)

loss_fn_enc = torch.nn.HuberLoss(delta=0.2)
loss_fn_dec = torch.nn.HuberLoss(reduction="none", delta=0.1)

def train_on(model, optimizer, sample_list):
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

def _save_checkpoint(model, path):
    tmp = path + ".tmp"
    torch.save(model.state_dict(), tmp)
    os.replace(tmp, path)

model = MyModel(128, 2, 256, 1, 1).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)

_ckpts = sorted(glob.glob("out/rr_model_*.pth"), key=os.path.getmtime)
_bc_ckpt = _find("rr_model_bc_hops.pth", required=False)
if _ckpts:
    model.load_state_dict(torch.load(_ckpts[-1], map_location=device))
    print("warm-started from (self-play checkpoint):", _ckpts[-1])
elif _bc_ckpt:
    model.load_state_dict(torch.load(_bc_ckpt, map_location=device))
    print("warm-started from BC head-start:", _bc_ckpt)
else:
    print("no checkpoint found — training from random init")

def _worker_main(worker_id, sample_queue, stop_event, game_counter, shared_alpha, shared_explore):
    random.seed(os.getpid())
    np.random.seed(os.getpid() % (2**31 - 1))
    last_mtime = max((os.path.getmtime(p) for p in glob.glob("out/rr_model_*.pth")), default=0.0)
    games_since_reload = 0
    games_played = 0
    while not stop_event.is_set():
        with game_counter.get_lock():
            game_counter.value += 1
            game_id = game_counter.value
        sample_list = []
        play_one_game(model, sample_list, game_id=game_id,
                      prize_alpha=shared_alpha.value, explore_f=shared_explore.value)
        sample_queue.put(sample_list)
        games_played += 1
        games_since_reload += 1
        if games_since_reload >= RELOAD_EVERY:
            games_since_reload = 0
            ckpts = sorted(glob.glob("out/rr_model_*.pth"), key=os.path.getmtime)
            if ckpts and os.path.getmtime(ckpts[-1]) > last_mtime:
                try:
                    model.load_state_dict(torch.load(ckpts[-1], map_location=device))
                    last_mtime = os.path.getmtime(ckpts[-1])
                except Exception as e:
                    print(f"  [worker {worker_id}] reload failed (will retry): {e}", flush=True)
    print(f"  [worker {worker_id}] stopping after {games_played} games", flush=True)

def _run_eval_and_checkpoint(model, round_i, best_win_rate):
    win_rate, w, l, d = evaluate_vs_random(model, n_games=EVAL_GAMES)
    print(f"  [eval] round {round_i}: vs random_agent over {EVAL_GAMES} games -> "
          f"win_rate={win_rate:.2%} (w={w} l={l} d={d})", flush=True)
    if win_rate > best_win_rate:
        _save_checkpoint(model, "out/rr_model_best.pth")
        print(f"  [eval] new best (was {best_win_rate:.2%}) -> saved out/rr_model_best.pth", flush=True)
        return win_rate
    return best_win_rate

if __name__ == "__main__":
    print(f"NUM_WORKERS={NUM_WORKERS}  (cpu_count={os.cpu_count()})")
    print(f"SEARCH_COUNT={SEARCH_COUNT}  POLICY_TEMP={POLICY_TEMP}  "
          f"DIRICHLET(eps={DIRICHLET_EPS},alpha={DIRICHLET_ALPHA})  "
          f"MOVE_TEMPERATURE={MOVE_TEMPERATURE} (turns<= {TEMP_CUTOFF_TURN})  "
          f"EVAL_EVERY={EVAL_EVERY} EVAL_GAMES={EVAL_GAMES} ENTROPY_FLOOR={ENTROPY_FLOOR}")
    print(f"PRIZE_ALPHA0={PRIZE_ALPHA0} (anneal over {PRIZE_ANNEAL_FRAC} of run)  TD_LAMBDA={TD_LAMBDA}  "
          f"EXPLORE_FLOOR={EXPLORE_FLOOR}  -> "
          f"{'PRIZE SHAPING ON' if PRIZE_ALPHA0 > 0 else 'PRIZE SHAPING OFF (set PRIZE_ALPHA0=0.3, TD_LAMBDA=0.8 to enable)'}")
    best_win_rate = -1.0
    if NUM_WORKERS <= 1:
        print("NUM_WORKERS<=1 -- running the simple single-process loop (no multiprocessing).")
        start_time = time.time()
        round_i = 0
        game_id = 0
        while time.time() - start_time < TRAIN_HOURS * 3600:
            round_i += 1
            frac = min(1.0, (time.time() - start_time) / (TRAIN_HOURS * 3600))
            prize_alpha = PRIZE_ALPHA0 * max(0.0, 1.0 - frac / PRIZE_ANNEAL_FRAC)
            explore_f   = max(EXPLORE_FLOOR, 1.0 - frac)
            sample_list = []
            entropy_list = []
            for g in range(GAMES_PER_ROUND):
                game_id += 1
                play_one_game(model, sample_list, game_id=game_id, entropy_list=entropy_list,
                              prize_alpha=prize_alpha, explore_f=explore_f)
            train_on(model, optimizer, sample_list)
            elapsed = (time.time() - start_time) / 3600
            avg_entropy = sum(entropy_list) / len(entropy_list) if entropy_list else float("nan")
            print(f"round {round_i}: {len(sample_list)} samples, {elapsed:.2f}h elapsed, "
                  f"avg_root_entropy={avg_entropy:.3f}, prize_alpha={prize_alpha:.3f}, "
                  f"explore_f={explore_f:.2f}", flush=True)
            if avg_entropy < ENTROPY_FLOOR:
                print(f"  ! WARNING: avg_root_entropy {avg_entropy:.3f} < floor {ENTROPY_FLOOR} "
                      f"-- self-play may be collapsing onto a single line. Consider raising "
                      f"DIRICHLET_EPS / MOVE_TEMPERATURE or lowering POLICY_TEMP further.", flush=True)
            if round_i % CHECKPOINT_EVERY == 0:
                path = f"out/rr_model_{round_i}.pth"
                _save_checkpoint(model, path)
                print("checkpoint saved:", path)
            if round_i % EVAL_EVERY == 0:
                best_win_rate = _run_eval_and_checkpoint(model, round_i, best_win_rate)
    else:
        ctx = multiprocessing.get_context("spawn")
        sample_queue = ctx.Queue()
        stop_event = ctx.Event()
        game_counter = ctx.Value('l', 0)
        shared_alpha   = ctx.Value('d', PRIZE_ALPHA0)   # current prize_alpha, written by main each round
        shared_explore = ctx.Value('d', 1.0)            # current exploration factor, written by main each round
        workers = []
        for wid in range(NUM_WORKERS):
            os.environ["HOPS_FORCE_CPU"] = "1"
            p = ctx.Process(target=_worker_main, args=(wid, sample_queue, stop_event, game_counter, shared_alpha, shared_explore), daemon=True)
            p.start()
            workers.append(p)
        os.environ.pop("HOPS_FORCE_CPU", None)
        print(f"spawned {len(workers)} CPU actor processes")

        start_time = time.time()
        round_i = 0
        buffer = []
        games_collected = 0
        try:
            while time.time() - start_time < TRAIN_HOURS * 3600:
                try:
                    game_samples = sample_queue.get(timeout=5.0)
                except queue.Empty:
                    continue
                buffer.extend(game_samples)
                games_collected += 1
                if games_collected >= GAMES_PER_ROUND:
                    round_i += 1
                    frac = min(1.0, (time.time() - start_time) / (TRAIN_HOURS * 3600))
                    shared_alpha.value   = PRIZE_ALPHA0 * max(0.0, 1.0 - frac / PRIZE_ANNEAL_FRAC)
                    shared_explore.value = max(EXPLORE_FLOOR, 1.0 - frac)
                    entropy_list = [s.root_entropy for s in buffer if s.root_entropy is not None]
                    train_on(model, optimizer, buffer)
                    elapsed = (time.time() - start_time) / 3600
                    avg_entropy = sum(entropy_list) / len(entropy_list) if entropy_list else float("nan")
                    print(f"round {round_i}: {len(buffer)} samples from {games_collected} games, "
                          f"{elapsed:.2f}h elapsed, avg_root_entropy={avg_entropy:.3f}, "
                          f"prize_alpha={shared_alpha.value:.3f}, explore_f={shared_explore.value:.2f}", flush=True)
                    if avg_entropy < ENTROPY_FLOOR:
                        print(f"  ! WARNING: avg_root_entropy {avg_entropy:.3f} < floor {ENTROPY_FLOOR} "
                              f"-- self-play may be collapsing onto a single line.", flush=True)
                    buffer = []; games_collected = 0
                    if round_i % CHECKPOINT_EVERY == 0:
                        path = f"out/rr_model_{round_i}.pth"
                        _save_checkpoint(model, path)
                        print("checkpoint saved:", path)
                    if round_i % EVAL_EVERY == 0:
                        best_win_rate = _run_eval_and_checkpoint(model, round_i, best_win_rate)
        finally:
            stop_event.set()
            for p in workers:
                p.join(timeout=30)
                if p.is_alive():
                    p.terminate()

    _save_checkpoint(model, "out/rr_model_final.pth")
    print(f"done. final checkpoint: out/rr_model_final.pth  "
          f"(best eval checkpoint, if any beat random_agent: out/rr_model_best.pth)")
