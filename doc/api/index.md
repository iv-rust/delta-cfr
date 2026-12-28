# API

Four crates. A program normally depends only on `deep-poker`, which re-exports the rest.

| Page | Crate | What it gives you |
|---|---|---|
| [Games and encoders](games.md) | `game-core` | the traits a new game implements |
| [Models and options](models.md) | `game-core` | network options, weight shapes, `GameModel` |
| [Backends](backends.md) | `backend-cpu`, `backend-gpu` | `Cpu`, `Gpu`, and the trait a new backend implements |
| [Solvers](solvers.md) | `deep-poker` | tabular CFR, Deep CFR, exploitability, Kuhn, Leduc |

## Features of `deep-poker`

| Feature | Default | Adds |
|---|---|---|
| `cpu` | yes | `deep_poker::Cpu` |
| `gpu` | no | `deep_poker::{Gpu, GpuDevice, GpuError}`, and the `wgpu` dependency |

## Command line

```
cargo run --release --example poker --features gpu -- <kuhn|leduc> [cpu|gpu] [iterations] [seed]
```

The defaults are `cpu`, 100 iterations and seed 0. Leave out `--features gpu` for a CPU-only build. The source is [poker.rs](src:crates/deep-poker/examples/poker.rs).
