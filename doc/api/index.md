# API

Four crates. A program normally depends only on `delta-cfr`, which re-exports the rest.

| Page | Crate | What it gives you |
|---|---|---|
| [Games and encoders](games.md) | `game-core` | the traits a new game implements |
| [Models and options](models.md) | `game-core` | network options, weight shapes, `GameModel` |
| [Backends](backends.md) | `backend-cpu`, `backend-gpu` | `Cpu`, `Gpu`, and the trait a new backend implements |
| [Solvers](solvers.md) | `delta-cfr` | tabular CFR, Deep CFR, exploitability, evaluations, Kuhn, Leduc, Connect Four |

## Features of `delta-cfr`

| Feature | Default | Adds |
|---|---|---|
| `cpu` | yes | `delta_cfr::Cpu` |
| `gpu` | no | `delta_cfr::{Gpu, GpuDevice, GpuError}`, and the `wgpu` dependency |

## Command line

```
cargo run --release --example poker --features gpu -- <kuhn|leduc> [cpu|gpu] [iterations] [seed]
```

The second example trains on Connect Four and prints three evaluations. Its argument is the number of iterations, 20 by default:

```
cargo run --release --example connect4 -- [iterations]
```

For `poker`, the defaults are `cpu`, 100 iterations and seed 0. Leave out `--features gpu` for a CPU-only build. The source is [poker.rs](src:crates/delta-cfr/examples/poker.rs).
