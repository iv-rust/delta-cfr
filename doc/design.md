# Capabilities and design choices

What this project can do, and why it is built this way. Pictures of the same things:

- [doc/images/capabilities.png](src:doc/images/capabilities.png): the parts and how they connect
- [doc/images/network.png](src:doc/images/network.png): the network
- [doc/images/self-play.png](src:doc/images/self-play.png): the training loop and the search
- [doc/images/strength.png](src:doc/images/strength.png): checkers ratings

They are drawn by [draw.py](src:doc/images/draw.py), which needs macOS.

## What it can do

| Task | Use | Tried on |
|---|---|---|
| Solve a small game exactly | `Cfr` | Kuhn, Leduc |
| Learn a game with hidden cards | `DeepCfr` | Kuhn, Leduc |
| Learn a game where everything is visible | `SelfPlay` | checkers, Connect Four |
| Play a real game with a move or time limit | `SearchPlayer` | checkers |
| Look only a few moves ahead in a big game | `DepthLimited`, or `depth` in `DeepCfrOptions` | Kuhn, Connect Four |
| Measure progress | `Exploitability`, `FaceOff`, `Goals`, `Subgames` | all four games |
| Rate players from match results | `rating::elo` | checkers |
| Train or predict on the CPU or GPU | `Cpu`, `Gpu` | Apple M4 only |
| Play against other checkers programs | the `checkers` example | GuiNN Checkers, Simple Checkers |

What it cannot do:

- games with more than two players, or where both can win
- search in games with hidden cards or dice
- Deep CFR without perfect recall
- resume a stopped training run exactly, because only the weights are saved

## The network

| Choice | Why | Cost |
|---|---|---|
| Table rows for yes-or-no facts | reading a row is much cheaper than multiplying by a mostly-zero input | the encoder must turn a position into row numbers |
| Multiplier row chosen by the cluster | lets one network behave differently in, say, openings and endgames | the benefit has **not been measured** against a plain network |
| Value and moves from one body | both need the same knowledge of the position, and one pass gives both | the two goals share capacity; `value_weight` sets the balance |
| Position always seen from the mover's side | both players use the same weights, so every game teaches both sides | encoders must turn the board around |

## Training by self-play

| Choice | Why |
|---|---|
| Learn from search, not from human games | needs only the rules, so it works for a new game |
| Count proven wins exactly | short forced wins do not depend on the network's opinion |
| Sooner wins count more (1% a turn) | otherwise all winning moves look equal and it never finishes the game |
| A repeated position is a draw | otherwise it repeats while winning |
| Skip forced moves | nothing to decide, so searching them wastes time |
| Many games per thread | gives the network a batch, while each core walks its own trees |

Details are in the notes on [search](notes/crates/delta-cfr/src/search.rs.md) and [self-play](notes/crates/delta-cfr/src/self_play.rs.md).

## Tried and removed

Scoring unvisited moves slightly below a draw is common in strong engines. In a small Connect Four test (average score against the starting network after 6 steps, 4 seeds) it did harm:

| Version | Score |
|---|---|
| before these changes | 0.55 |
| all new search features, with the penalty | 0.26 |
| the same without the penalty | 0.61 |

Four seeds is a small sample, so read this as a reason not to use it here, not as a general result.

## Backends

- **Separate crates behind features.** A CPU build does not download or compile `wgpu`.
- **The CPU is the reference.** GPU tests compare its predictions and training with the CPU.
- **Gradients are written by hand.** The network has one fixed shape, so this avoids a machine learning framework. Tests compare them with numeric slopes.
- **Accelerate on macOS.** The matrix products use Apple's library, which adds no crate dependency. Other systems use portable loops, which are slower.
- **Fixed chunks.** The batch is split the same way on any number of threads, so the same seed gives the same weights on one machine.

## Measuring strength

- **Named opponents at fixed settings.** A rating means nothing without them, so results name the engine and its limit.
- **Varied openings, each played from both sides.** Programs like these play almost the same game every time from the start position. Swapping sides cancels an unfair opening.
- **Ranges, not only ratings.** The 95% range resamples opening pairs, because the two games of a pair are linked.
- **Perfect play is a draw.** Checkers was [solved in 2007](https://www.science.org/doi/10.1126/science.1144079) by the Chinook team. This does not make strength easy to measure: the proof covers the start position, and its full data is far too large to check every move against. Two strong programs mostly draw, so ratings bunch up near the top.
- **Engines stay outside the repository.** GuiNN's licence is CC BY-NC-SA, which does not fit MIT or Apache, and no licence was found for Simple Checkers. [build.sh](src:tools/engines/build.sh) downloads both.
