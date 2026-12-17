#### [← Back to README](../README.md) &nbsp;·&nbsp; [Glossary →](glossary.md)

<br>

# Hand and deck belief

Pokémon TCG is a hidden-information game: we don't see the opponent's hand, either deck's order, or our own
prize cards. Three approaches were tried, and one shipped.

## 1. GRU deck completer (June, retired)

[`src/ptcg_rl/belief/deck_completer.py`](../src/ptcg_rl/belief/deck_completer.py). A GRU reads the sequence of
opponent cards revealed so far and predicts (Head A) which cards are in their deck and (Head B) the deck's
composition. It was used to **sample opponent hands and decks** for MCTS determinization in the June
AlphaZero-style bot, where each search tree needs one concrete guess of the hidden state.

It was retired with the move to a search-free policy: a policy network evaluates one observation, with no
tree to fill. Its open-set weakness also mattered: a ladder full of decks it never trained on.

## 2. Archetype-first belief (July, design only)

A teammate's design: first infer *which archetype* the opponent is playing from high-diagnosticity cards
(an archetype matrix of 134 archetypes, 1,267 cards with a Bayesian information-gain score), then forecast
their next cards from that archetype's skeleton list. It was specified but not implemented before the
project's focus moved to the league.

## 3. What shipped: the deck tracker (v81 →)

The final model tracks the hidden information it *can* deduce about its own side, as word 21 of the encoder:

- **what is left in our deck**: the 60-card list minus every card seen in hand, play or discard;
- **which cards must be prized**: once the deck has been searched, any missing card is face-down in the
  prizes (the deduced prize multiset is reset at every game start);

Adding this token was the single best BC-trained bot change of the project: **58.6%** against v75 and 58.2%
against v80 over 1,500 games each.

The opponent's hand stays unmodelled. Inside the engine's search the opponent's hand is filled with
placeholders that are invisible to our encoder, so the lookahead features describe what their **board** can
do (attacks, abilities, bench damage), not what their hand might add.
