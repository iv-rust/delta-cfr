# delta-cfr

Deep CFR for two-player games in Rust, with CPU and GPU training backends. It includes Kuhn poker, Leduc poker and Connect Four, exact tabular CFR to compare against, and several ways to measure progress.

This is an experimental project, and the API may change.

## Try it

```
cargo run --release --example poker -- kuhn
cargo run --release --example poker --features gpu -- leduc gpu 100
cargo run --release --example connect4
```

The `poker` arguments are `<kuhn|leduc> [cpu|gpu] [iterations] [seed]`.

## Use it in a project

```toml
[dependencies]
delta-cfr = { git = "https://github.com/iv-rust/delta-cfr" }
```

| Feature | Default | Adds |
|---|---|---|
| `cpu` | yes | `delta_cfr::Cpu`, multithreaded with rayon |
| `gpu` | no | `delta_cfr::Gpu`, compute shaders through wgpu |

```rust
use delta_cfr::cfr::Cfr;
use delta_cfr::exploit::exploitability;
use delta_cfr::kuhn::Kuhn;

fn main() {
    let mut cfr = Cfr::new(&Kuhn);
    (0..1000).for_each(|_| cfr.step());
    println!("{}", exploitability(&Kuhn, &cfr.average_policy()));
}
```

To solve your own game with Deep CFR, implement `Game`, `Hidden` and `Encoder` from `delta_cfr::core`, then pass it to `delta_cfr::deep::DeepCfr`. The [example](crates/delta-cfr/examples/poker.rs) shows a full setup, and [kuhn.rs](crates/delta-cfr/src/kuhn.rs) is a small game to copy from.

## Large games

Tabular CFR and exact exploitability cannot handle games like chess or Go. Set `depth: Some(n)` in `DeepCfrOptions` to look only `n` decisions ahead, with a playout or your own leaf value after that. Then choose how to measure progress with `deep.evaluate(...)`:

- `FaceOff`: average result against an opponent
- `Goals`: how often a goal is reached from given positions
- `Subgames`: exploitability over the next few moves
- `Exploitability`: exact, for small games

The [Connect Four example](crates/delta-cfr/examples/connect4.rs) uses the first three.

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
- `Exploitability` and `average_policy` walk the whole game tree, so they only suit small games.
- Depth-limited training is approximate, and has only been tried on Kuhn and Connect Four.
- The GPU backend has only been tested on an Apple M4. There it is slower than the CPU below a network width of about 256.
- Saved models hold only the weights, not the optimizer state.

More detail is in [doc/](doc/index.md). Its diagrams are written for the margin reader, so GitHub shows them as text.

## License

Licensed under either the [Apache License 2.0](LICENSE-APACHE) or the [MIT license](LICENSE-MIT), at your option.
