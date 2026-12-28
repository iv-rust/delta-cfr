# Solvers

## Cfr

```rust
pub fn new(game: &G) -> Cfr<G>
pub fn step(&mut self)
pub fn average_policy(&self) -> Policy<G::Info>
```

Exact tabular CFR, used as the reference. One `step` walks the full tree once per player. All iterations count equally in the average. See [cfr.rs](src:crates/deep-poker/src/cfr.rs).

## DeepCfr

```rust
pub fn new(game: &G, encoder: &E, device: &W::Device, options: DeepCfrOptions) -> Result<Self, ConfigError>
pub fn step(&mut self) -> Result<(), ConfigError>
pub fn strategy_model(&mut self) -> Result<GameModel<W>, ConfigError>
pub fn average_policy(&mut self) -> Result<Policy<G::Info>, ConfigError>
```

`W` picks the backend: `DeepCfr::<_, _, Cpu>::new(...)`. Call `step` at least once before the other two. `strategy_model` trains a new strategy network each time it is called. `average_policy` does that too, then lists every information set, so use it only for small games. See the [Deep CFR note](../notes/crates/deep-poker/src/deep.rs.md).

`DeepCfrOptions` has two `TrainOptions`. `regret` must use the `Regret` output and `strategy` must use `Softmax`. `traversals` is per player per iteration, and `memory` is the number of examples kept in each of the three memories.

## Measures

```rust
pub fn exploitability(game: &G, policy: &Policy<G::Info>) -> f64
pub fn expected_value(game: &G, policy: &Policy<G::Info>) -> f64
```

`exploitability` is the average that a perfect opponent wins per hand over both seats, in antes. 0 is a Nash equilibrium. OpenSpiel's *NashConv* is twice this number. `expected_value` is player 0's winnings when both sides use the policy. Information sets missing from the policy play uniformly.

## Games

`kuhn::{Kuhn, KuhnEncoder}` and `leduc::{Leduc, LeducEncoder}`. Leduc uses 6 cards, raises of 2 then 4, and at most 2 raises per round. Suits are left out of `Info` because they never matter, which leaves 288 information sets.
