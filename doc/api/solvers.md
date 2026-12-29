# Solvers

## Cfr

```rust
pub fn new(game: &G) -> Cfr<G>
pub fn step(&mut self)
pub fn average_policy(&self) -> Policy<G::Info>
```

Exact tabular CFR, used as the reference. One `step` walks the full tree once per player. All iterations count equally in the average. See [cfr.rs](src:crates/delta-cfr/src/cfr.rs).

## DeepCfr

```rust
pub fn new(game: &G, encoder: &E, device: &W::Device, options: DeepCfrOptions) -> Result<Self, ConfigError>
pub fn step(&mut self) -> Result<(), ConfigError>
pub fn strategy_model(&mut self) -> Result<GameModel<W>, ConfigError>
pub fn average_policy(&mut self) -> Result<Policy<G::Info>, ConfigError>
```

`W` picks the backend: `DeepCfr::<_, _, Cpu>::new(...)`. Call `step` at least once before the others. `strategy_model` trains a new strategy network each time it is called. `average_policy` does that too, then lists every information set, so use it only for small games. See the [Deep CFR note](../notes/crates/delta-cfr/src/deep.rs.md).

`DeepCfrOptions` has two `TrainOptions`. `regret` must use the `Regret` output and `strategy` must use `Softmax`. `traversals` is per player per iteration, `depth` is described below, and `memory` is the number of examples kept in each of the three memories.

### Games too large to walk

With `depth: None`, each traversal tries every action at every one of the player's decisions, all the way to the end. That suits small poker games only. For games such as Connect Four, chess or Go, set `depth: Some(n)`. Each traversal then picks one position from a game of self-play, tries every action for the player's next `n` decisions, and estimates the rest.

By default the estimate is one playout with the current policies. To use your own instead:

```rust
pub fn with_leaf(self, leaf: &dyn Fn(&G::State) -> f32) -> Self
```

`leaf` returns the value for **player 0**, on the same scale as the payoffs. It is only used when `depth` is set.

> [!WARNING]
> Every game must end, because playouts and self-play run until it does. Chess and Go need a move limit or a repetition rule in `turn`.

## SelfPlay

```rust
pub fn new(game: &G, encoder: &E, device: &W::Device, options: SelfPlayOptions) -> Result<Self, ConfigError>
pub fn step(&mut self)
pub fn evaluate(&self, evaluation: &dyn Evaluation<G>) -> Score
pub fn strategy(&self) -> SearchStrategy<G, E, W>
pub fn model(&self) -> &GameModel<W>
```

AlphaZero-style training for games where both players see everything, such as checkers, Connect Four, chess and Go. Use `DeepCfr` for games with hidden cards. See the [self-play note](../notes/crates/delta-cfr/src/self_play.rs.md).

| Option | Meaning |
|---|---|
| `network` | must use the `PolicyValue` output; `network.steps` is the length of the whole run, for the learning rate schedule |
| `search` | `simulations` per move, `exploration` (1.5 in the examples), and `discount` per turn (0.99 for checkers, 1.0 for none) |
| `games` | games per iteration |
| `workers` | how many groups the games are split into, each on its own thread; about twice the number of cores works well |
| `steps` | training batches per iteration |
| `random_moves` | each game starts after 0 to this many random moves |
| `sampled_moves` | how many opening turns are picked at random by visit share |
| `memory` | how many recent positions are kept |

## SearchPlayer

```rust
pub enum Limit { Simulations(u32), Time(Duration) }

pub fn new(game: &G, encoder: &E, model: &GameModel<W>, exploration: f32, discount: f32) -> Self
pub fn start(&mut self, state: G::State)
pub fn think(&mut self, limit: Limit) -> G::Action
pub fn play(&mut self, action: G::Action)
```

Plays one real game with a trained model. Call `start` for a position other than the root, `think` to get a move, and `play` for **every** move, your own and the opponent's. It keeps the useful part of its tree between moves and avoids repeating positions. Use the `discount` the model was trained with.

## SearchStrategy

```rust
pub struct SearchStrategy<'a, G, E, W> { game, encoder, model, options: SearchOptions }
```

The same search as a `Strategy`, for the evaluations below. It always plays the same way from the same position, and starts a new tree every move. See the [search note](../notes/crates/delta-cfr/src/search.rs.md).

## Evaluations

```rust
pub trait Evaluation<G: Hidden> {
    fn score(&self, game: &G, strategy: &dyn Strategy<G>) -> Score;
}
deep.evaluate(&evaluation)?   // Score { mean, error }
```

Swap the evaluation to change how progress is measured. Implement the trait to add your own. `error` is the standard error over the samples. `evaluate` trains a new strategy network each time. See [evaluate.rs](src:crates/delta-cfr/src/evaluate.rs).

| Evaluation | Measures | Better | Needs |
|---|---|---|---|
| `Exploitability` | what a perfect opponent wins | lower | a game small enough to walk |
| `FaceOff` | average payoff against `opponent`, swapping seats every game, after `random_moves` random opening moves | higher | any game that ends |
| `Goals` | how often `reached` is true after `moves` moves from each `start` | higher | positions with a known goal |
| `Subgames` | exploitability over the next `depth` moves from each `start` | lower | a small `depth`, and a `leaf` value |

`Strategy` is anything that can play. A `Policy` table is one, and an empty table plays at random. `NetStrategy` wraps a trained model, so an older version can be the opponent. `SearchStrategy` is one too.

> [!NOTE]
> When both sides are a `SearchStrategy`, set `random_moves` above 0. Otherwise the same two games are repeated, and `error` means nothing.

> [!WARNING]
> `Subgames` assumes that both players know the exact start state. In a game with hidden cards that is only true at the root, so other starts give a responder information it should not have.

## Elo

```rust
pub struct Sample { players: [usize; 2], games: f64, points: f64 }   // points for players[0]
pub fn elo(players: usize, samples: &[Sample], seed: u64) -> Vec<Elo>  // Elo { rating, low, high }
```

Turns match results into ratings, with player 0 fixed at 0. Players do not all have to meet: ratings carry over through shared opponents. `low` to `high` is a 95% range, found by refitting on resampled results. When two games share an opening, pass them as **one** sample, because their results are linked and the range would otherwise be too narrow. See [rating.rs](src:crates/delta-cfr/src/rating.rs).

Each pair that met also gets one imaginary draw. That keeps a perfect score from becoming an infinite rating, but it also means that a rating based on only wins is a lower limit.

## DepthLimited

```rust
pub struct DepthLimited<'a, G> { game, root, depth, leaf }
```

A game that starts at `root` and stops after `depth` moves with the `leaf` value. It implements `Game` and `Hidden`, so `Cfr::new(&subgame)` solves it directly. See [subgame.rs](src:crates/delta-cfr/src/subgame.rs).

## Measures

```rust
pub fn exploitability(game: &G, policy: &Policy<G::Info>) -> f64
pub fn expected_value(game: &G, policy: &Policy<G::Info>) -> f64
```

`exploitability` is the average that a perfect opponent wins per hand over both seats, in antes. 0 is a Nash equilibrium. OpenSpiel's *NashConv* is twice this number. `expected_value` is player 0's winnings when both sides use the policy. Information sets missing from the policy play uniformly.

## Games

`checkers::{Checkers, CheckersEncoder}` is American checkers, trained by the `checkers` example. See the [checkers note](../notes/crates/delta-cfr/src/checkers.rs.md).

`connect4::{Connect4, Connect4Encoder}` is the example of a game too large for tabular CFR.

`kuhn::{Kuhn, KuhnEncoder}` and `leduc::{Leduc, LeducEncoder}`. Leduc uses 6 cards, raises of 2 then 4, and at most 2 raises per round. Suits are left out of `Info` because they never matter, which leaves 288 information sets.
