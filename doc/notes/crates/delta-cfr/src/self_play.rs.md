# self_play.rs

Trains the value and move network on its own games. Search usually plays better than the network alone, so the network learns to predict what search found, which makes the next search better.

```seq One step
participant w as Workers
participant s as Search
participant n as Network
participant m as Memory
loop until every game ends
  w -> s: this worker's unfinished games
  s -> n: new positions, one batch per round
  n --> s: value + move priors
  s --> w: visit counts, play a move
end
w -> m: positions, visit shares, final results
m -> n: train for `steps` batches
```

Each position becomes one `Example`:

| Slot | Target |
|---|---|
| 0 | final result for the player to move, times `discount` for every turn until the end |
| 1 + move | share of the search visits that move received |

`Match::finish` fills in slot 0 when the game ends.

## Design choices

**Workers.** The games are split between `workers`, and each one runs its own searches on one thread. Walking the trees costs about as much as the network, so batching only the network left most cores idle. More games per worker gives larger batches. More workers than cores evens out the load, because some games last longer.

**Variety.** Without it, every game would be the same. There are three sources: up to `random_moves` random moves before the game starts, noise in the root priors, and picking the first `sampled_moves` turns in proportion to visits. The random moves are not learned from.

**Forced moves are skipped.** With one legal move there is nothing to search and nothing to learn, so the move is played at once and no example is stored.

**Repeating ends the game.** The first repeated position is a draw. This keeps the memory from filling up with endgames that go nowhere.

**One training run.** The model, optimizer state and schedule carry on from step to step. Set `network.steps` to `steps` x the number of iterations you plan, so that the learning rate falls over the whole run. After that many steps it stays at the floor.

**Memory** keeps the most recent examples and drops the oldest. Deep CFR's memory instead keeps an even sample of all time, because it needs the average.

**No gate.** A new network always replaces the old one, even if it plays worse. A test match every step would cost more than it saves here.

> [!NOTE]
> The same options and seed give the same games, on any number of threads. Changing `workers` changes the games, because each worker has its own random numbers.

The code is in [self_play.rs](src:crates/delta-cfr/src/self_play.rs).
