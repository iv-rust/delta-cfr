# search.rs

Monte Carlo tree search guided by the network, in the style of AlphaZero. It looks ahead from one position and counts how often each move was worth exploring. The most visited move is the one to play, unless a win has been proven.

```flow TB One simulation
root[start at the root] -> pick[pick the edge with the best score]
pick -> new{what is there?}
new -> pick : seen before
new ==> net[ask the network\nvalue + move priors] : new position
new --> over[use the known result]:::amber : finished, proven or repeated
net ==> back[back up the value\nalong the path]
over -> back
back --> prove[settle parents\nwhose result is now certain]:::green
```

An edge's score is `mean value + exploration * prior * sqrt(parent visits) / (1 + visits)`. The first part prefers moves that have worked. The second prefers moves the network likes that have had few visits.

> [!INVARIANT]
> Values travel up the tree as **player 0's** value. `seen_by` turns them into the mover's view only where an edge is updated. Do not replace this with a minus sign at every level: in checkers, a multiple jump gives the same player two turns in a row.

## Design choices

**Proven results.** A finished game has a certain value. `prove` passes that certainty to the parent when one move wins, or when every move is settled. A proven win is always played, a proven loss is avoided while anything else is left, and neither uses the network's opinion again. Averaging alone would need many visits to notice a short forced win.

**Discount.** Every step up the tree multiplies the value by `discount`. With 0.99, a win in 10 moves is worth more than the same win in 40, so the search makes progress instead of keeping a won position won. Draws stay at 0. Use 1.0 to switch it off.

**Repetition.** If the game returns a `repetition_key`, a position that already happened counts as a draw. The tree checks both its own path and `history`, the positions really played. One repeat is enough inside the tree, although a real draw needs three, because repeating once gains nothing.

> [!NOTE]
> The last two came from watching games against other engines. The first version drew by repetition when it was ahead by 5 pieces to 2, because every move looked equally winning. With only the search changed, the same network went from 50% to 81% against Simple Checkers at depth 3 (40 games each).

**Tree reuse.** `advance` keeps the part of the tree below the move that was played, so its visits count towards the next search. It copies those nodes to a new list, which frees the rest. A child that was scored as a repetition is rebuilt, because the real game goes on from it.

**Unvisited moves count as a draw.** Many engines give them a little less than their parent's value, to search narrower. That was tried here with a penalty of 0.2. In Connect Four training, all three setups that used it did worse than the two without it, so it was removed.

## Who uses it

`Searcher::visit` runs one simulation on many trees and sends all their new positions to the network as one batch. Each self-play worker searches its games this way.

`SearchPlayer` plays one game. It keeps its tree and history, so it must be told every move, including the opponent's:

```seq One turn
participant g as Game
participant p as SearchPlayer
g -> p: think(limit)
p --> g: move
g -> p: play(own move)
g -> p: play(opponent's move)
```

`SearchStrategy` wraps it for the evaluations. It starts from nothing at every move, so it cannot see repetitions of earlier moves.

## Limits

- `G::Info` must be the same type as `G::State`. This is how the compiler rejects games with hidden cards, where this search would be wrong.
- A game with a `Chance` turn compiles, but panics when search reaches one.
- One `SearchPlayer` uses one thread.
- A position reached by two different move orders is searched twice.

Start with `descend` and `back_up` in [search.rs](src:crates/delta-cfr/src/search.rs).
