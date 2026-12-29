# delta-cfr

Neural networks that learn two-player games in Rust, with CPU and GPU training backends:

- **Deep CFR** for games with hidden cards. Includes Kuhn and Leduc poker, and exact tabular CFR to compare against.
- **Self-play with tree search**, in the style of AlphaZero, for games where both players see everything. Includes checkers and Connect Four.

This is an experimental project, and the API may change.

## Try it

```
cargo run --release --example poker -- kuhn
cargo run --release --example poker --features gpu -- leduc gpu 100
cargo run --release --example checkers -- train 128x4 weights 20
cargo run --release --example connect4
```

The `poker` arguments are `<kuhn|leduc> [cpu|gpu] [iterations] [seed]`. The `checkers` example also plays matches and rates players; run it without arguments to see how.

![What delta-cfr can do](doc/images/capabilities.png)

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

For games like checkers, chess or Go, use `delta_cfr::self_play::SelfPlay`. One network predicts who will win and which moves are worth trying, and tree search uses both. The [checkers example](crates/delta-cfr/examples/checkers/train.rs) shows a full setup, and `SearchPlayer` plays a game with the result.

![The training loop](doc/images/self-play.png)

For large games with hidden cards, set `depth: Some(n)` in `DeepCfrOptions` to look only `n` decisions ahead, with a playout or your own leaf value after that.

Either way, choose how to measure progress with `evaluate(...)`:

- `FaceOff`: average result against an opponent
- `Goals`: how often a goal is reached from given positions
- `Subgames`: exploitability over the next few moves
- `Exploitability`: exact, for small games

The [Connect Four example](crates/delta-cfr/examples/connect4.rs) uses the first three.

## Checkers strength

The included network, `networks/checkers-128x4.bin`, learned only from its own games in 51 minutes on an Apple M4. With a limit of 0.3 seconds a move for each side, over 80 games per opponent, it scored:

- 75% against Simple Checkers
- 31% against GuiNN Checkers, a stronger engine that also uses neural networks

![Checkers ratings](doc/images/strength.png)

The ratings only compare these players and are not human ratings. GuiNN ran without its opening book and x86 vector code. To repeat the matches, build the engines and use the player names the script prints. You need `git`, `python3` and `clang++`, and it has only been tried on macOS:

```
tools/engines/build.sh engines
cargo run --release --example checkers -- match results.tsv 40 4 \
    net=net:128x4:networks/checkers-128x4.bin:t300 "simple=engine:t300:$PWD/engines/simple"
```

## The network

The input is a sum of learned table rows plus a learned matrix times a few numbers that describe the position. It then goes through residual blocks. In the last block, a multiplier table scales the activations according to the cluster: the card group in poker, or the number of pieces left in checkers.

![The network](doc/images/network.png)

## Poker results

Exploitability in antes per hand after 100 iterations. Lower is better, and 0 is perfect play.

| Game | Uniform play | Tabular CFR | Deep CFR |
|---|---|---|---|
| Kuhn | 0.4583 | 0.0082 | 0.0086 to 0.0131 (3 seeds) |
| Leduc | 2.3736 | 0.0957 | 0.1208 to 0.1337 (4 runs) |

Tabular CFR is the better choice for games this small. The network design has not been compared with a plain Deep CFR network.

## Limits

- Games must have two players, zero-sum payoffs and perfect recall.
- `Exploitability` and `average_policy` walk the whole game tree, so they only suit small games.
- `SelfPlay` needs payoffs between -1 and 1, no chance events, and games that always end.
- Depth-limited training is approximate, and has only been tried on Kuhn and Connect Four.
- The GPU backend has only been tested on an Apple M4. There it is 4 to 6 times slower than the CPU, which uses Apple's Accelerate library. On other systems the CPU uses slower portable loops.
- Saved models hold only the weights, not the optimizer state.

[Capabilities and design choices](doc/design.md) explains why it is built this way. More detail is in [doc/](doc/index.md). Its diagrams are written for the margin reader, so GitHub shows them as text.

## License

Licensed under either the [Apache License 2.0](LICENSE-APACHE) or the [MIT license](LICENSE-MIT), at your option.
