# Games and encoders

## Game

```rust
pub trait Game {
    type Action: Copy + PartialEq;
    type Actions: ActionSet<Action = Self::Action>;
    type State: Clone;
    fn root(&self) -> Self::State;
    fn turn(&self, state: &Self::State) -> Turn;
    fn legal(&self, state: &Self::State) -> Self::Actions;
    fn act(&self, state: &Self::State, action: Self::Action) -> Self::State;
    fn repetition_key(&self, state: &Self::State) -> Option<u128> { None }
}
```

A two-player game tree. `turn` says who moves: `Player(0 | 1)`, `Chance`, or `Over(payoffs)`. See [lib.rs](src:crates/game-core/src/lib.rs).

`repetition_key` is optional. Return a value that is equal only for equal positions, and `SelfPlay` and `SearchPlayer` will count a repeated position as a draw. Leave out move counters from the key, or nothing will ever repeat. Without a key, a game such as checkers or chess drifts into endless shuffling. The other solvers ignore it.

> [!INVARIANT]
> Every solver assumes that payoffs sum to zero, and that a `Chance` state picks **uniformly** from `legal`. The trait does not enforce either. To make an outcome twice as likely, list two distinct actions for it, as Leduc does by dealing suited cards.

## Hidden

```rust
pub trait Hidden: Game {
    type Info: Clone + Eq + Hash;
    fn info(&self, state: &Self::State) -> Self::Info;
}
```

`info` is what the player to move can see. States with equal `Info` must have the same mover and the same legal actions in the same order. Players must also have perfect recall, so `Info` has to include their own past moves.

## Encoder

```rust
pub trait Encoder {
    type Info;
    type Action;
    fn tables(&self) -> &[u32];
    fn numbers(&self) -> usize;
    fn actions(&self) -> usize;
    fn slot(&self, action: &Self::Action) -> usize;
    fn encode(&self, info: &Self::Info, out: &mut Encoding);
}
```

Turns an `Info` into network input. See [encoder.rs](src:crates/game-core/src/encoder.rs).

- `tables`: the number of rows in each base table. **Table 0 is the card cluster table**, and it also selects the multiplier row.
- `numbers`: how many `u8` delta numbers `encode` writes. The network sees each one divided by 255.
- `actions` and `slot`: the number of network outputs, and the output each action uses.
- `encode`: appends to an empty `Encoding`. It must write exactly one row from table 0, and any number from the others. [`Batch::push`](src:crates/game-core/src/batch.rs) panics if it does not.
