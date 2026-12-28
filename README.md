# deep-poker

Deep CFR for two-player poker games in Rust, with CPU and GPU training backends. It includes Kuhn and Leduc poker, exact tabular CFR to compare against, and an exploitability measure.

This is an experimental project, and the API may change.

## Try it

```
cargo run --release --example poker -- kuhn
cargo run --release --example poker --features gpu -- leduc gpu 100
```

The arguments are `<kuhn|leduc> [cpu|gpu] [iterations] [seed]`.

## Use it in a project

```toml
[dependencies]
deep-poker = { git = "https://github.com/iv-rust/deep-poker" }
```

| Feature | Default | Adds |
|---|---|---|
| `cpu` | yes | `deep_poker::Cpu`, multithreaded with rayon |
| `gpu` | no | `deep_poker::Gpu`, compute shaders through wgpu |

```rust
use deep_poker::cfr::Cfr;
use deep_poker::exploit::exploitability;
use deep_poker::kuhn::Kuhn;

fn main() {
    let mut cfr = Cfr::new(&Kuhn);
    (0..1000).for_each(|_| cfr.step());
    println!("{}", exploitability(&Kuhn, &cfr.average_policy()));
}
```

To solve your own game with Deep CFR, implement `Game`, `Hidden` and `Encoder` from `deep_poker::core`, then pass it to `deep_poker::deep::DeepCfr`. The [example](crates/deep-poker/examples/poker.rs) shows a full setup, and [kuhn.rs](crates/deep-poker/src/kuhn.rs) is a small game to copy from.

## The network

The input is a sum of learned table rows plus a learned matrix times a few numbers that describe the hand. It then goes through residual blocks. In the last block, a multiplier table scales the activations according to the hand's card cluster.

## Results

Exploitability in antes per hand after 100 iterations. Lower is better, and 0 is perfect play.

| Game | Uniform play | Tabular CFR | Deep CFR |
|---|---|---|---|
| Kuhn | 0.4583 | 0.0082 | 0.0086 to 0.0131 (3 seeds) |
| Leduc | 2.3736 | 0.0957 | 0.1208 to 0.1337 (4 runs) |

Tabular CFR is the better choice for games this small. The network design has not been compared with a plain Deep CFR network.

## Limits

- Games must have two players, zero-sum payoffs and perfect recall.
- `exploitability` and `average_policy` walk the whole game tree, so they only suit small games.
- The GPU backend has only been tested on an Apple M4. There it is slower than the CPU below a network width of about 256.
- Saved models hold only the weights, not the optimizer state.

More detail is in [doc/](doc/index.md). Its diagrams are written for the margin reader, so GitHub shows them as text.

## License

Licensed under either the [Apache License 2.0](LICENSE-APACHE) or the [MIT license](LICENSE-MIT), at your option.
