# Models and options

## TrainOptions

[options.rs](src:crates/game-core/src/options.rs) holds every network and training setting. `validate()` rejects bad values, and `GameModel::new` and `Shape::new` both call it.

- `layers` counts **blocks**. The diagram's "layer 1+2, 3+4, 5+6" is `layers: 3`.
- `cluster_options` decides which parts of the diagram exist:

| Value | Base tables | `U * delta` | Multiplier table |
|---|---|---|---|
| `None` | yes | no | no |
| `Buckets { count }` | yes, table 0 must have `count` rows | no | no |
| `BaseDelta { form: Shared, .. }` | yes | yes | no |
| `BaseDelta { form: Gated, .. }` | yes | yes | yes |

For `BaseDelta`, `bases` must equal the size of table 0 and `delta` must equal `Encoder::numbers()`. Otherwise you get `ConfigError::Mismatch`.

- `output`: `Regret` trains with squared error and plays in proportion to positive scores. `Softmax { cutoff }` trains with cross-entropy, and the cutoff only drops rare actions when playing. `PolicyValue { value_weight }` has two parts that share the whole network except the last matrix:

| Slot | Output | Target | Loss |
|---|---|---|---|
| 0 | value, through `tanh` | result for the player to move, -1 to 1 | squared error times `value_weight` |
| 1 onwards | move, softmax over legal moves | shares that add up to 1 | cross-entropy |

`Shape::new` adds slot 0 itself, so `Encoder::actions()` still counts only moves. When you build a `Batch` by hand, put `true` at the front of the legal mask.

> [!WARNING]
> Payoffs must be between -1 and 1 for `PolicyValue`, because `tanh` cannot go beyond that. Nothing checks this. Scale larger payoffs first.

## Shape

```rust
pub fn new<E: Encoder>(options: &TrainOptions, encoder: &E) -> Result<Shape, ConfigError>
pub fn initial_weights(&self, seed: u64) -> Vec<f32>
```

The sizes of every matrix. `Layout` and `Matrices` are both derived from it: see the [layout note](../notes/crates/game-core/src/layout.rs.md).

## GameModel

```rust
pub fn initial(options, shape, device) -> Result<Self, ConfigError>
pub fn new(options, shape, device, weights: &[f32]) -> Result<Self, ConfigError>
pub fn load_from_file(options, shape, device, path) -> io::Result<Self>
pub fn save_to_file(&self, path) -> io::Result<()>
pub fn train(&mut self, batch: &Batch)
pub fn loss(&self, batch: &Batch) -> f32
pub fn policies(&self, batch: &Batch) -> Vec<Vec<f32>>
pub fn predictions(&self, batch: &Batch) -> Vec<Prediction>   // value and policy
```

[model.rs](src:crates/game-core/src/model.rs). One `train` call is one optimizer step at the scheduled learning rate. `policies` returns one probability per action slot, with illegal slots at 0. `predictions` is for `PolicyValue` models only and panics otherwise. Its `policy` has no value slot, so it is indexed by `Encoder::slot`.

> [!WARNING]
> A saved file is only the weights, as little-endian `f32`. It has no header, so a file from a different shape with the same weight count loads without an error. Optimizer state is not saved, so training cannot resume exactly.
