# API

Four crates. A program normally depends only on `delta-cfr`, which re-exports the rest.

| Page | Crate | What it gives you |
|---|---|---|
| [Games and encoders](games.md) | `game-core` | the traits a new game implements |
| [Models and options](models.md) | `game-core` | network options, weight shapes, `GameModel` |
| [Backends](backends.md) | `backend-cpu`, `backend-gpu` | `Cpu`, `Gpu`, and the trait a new backend implements |
| [Solvers](solvers.md) | `delta-cfr` | tabular CFR, Deep CFR, exploitability, self-play with search, evaluations, ratings, and the games |

## Features of `delta-cfr`

| Feature | Default | Adds |
|---|---|---|
| `cpu` | yes | `delta_cfr::Cpu` |
| `gpu` | no | `delta_cfr::{Gpu, GpuDevice, GpuError}`, and the `wgpu` dependency |

## Command line

```
cargo run --release --example poker --features gpu -- <kuhn|leduc> [cpu|gpu] [iterations] [seed]
```

`connect4` uses depth-limited Deep CFR and takes the number of iterations, 20 by default. `checkers` uses self-play with search and has three commands, explained in [its note](../notes/crates/delta-cfr/examples/checkers/README.md):

```
cargo run --release --example connect4 -- [iterations]
cargo run --release --example checkers -- train <size> <folder> <iterations>
cargo run --release --example checkers -- match <results file> <openings> <threads> <player> <player>...
cargo run --release --example checkers -- rate <results file>
```

For `poker`, the defaults are `cpu`, 100 iterations and seed 0. Leave out `--features gpu` for a CPU-only build. The source is [poker.rs](src:crates/delta-cfr/examples/poker.rs).
