# delta-cfr

Learns to play two-player games, using the network from the design diagram. There are two ways to train it:

| | Deep CFR | Self-play with search |
|---|---|---|
| For | games with hidden cards, such as poker | games where both players see everything, such as checkers |
| Network learns | regrets, then the average strategy | who is winning, and which moves to try |
| When playing | uses the strategy network directly | searches ahead, guided by the network |
| Code | [`DeepCfr`](notes/crates/delta-cfr/src/deep.rs.md) | [`SelfPlay`](notes/crates/delta-cfr/src/self_play.rs.md), [search](notes/crates/delta-cfr/src/search.rs.md) |

On Kuhn and Leduc poker, Deep CFR is compared with exact tabular CFR, because the distance from perfect play can be measured there.

```flow LR How the crates fit together
group delta-cfr
  games[Kuhn, Leduc\n+ encoders]
  boards[Checkers, Connect4\n+ encoders]
  deep[DeepCfr]
  self[SelfPlay + search]
  cfr[Cfr]
  exploit[evaluations]
end
group game-core
  model[GameModel]
  shape[Shape, Layout, Batch]
end
cpu[backend-cpu]:::green
gpu[backend-gpu]:::green
games ==> deep
games -> cfr
boards ==> self
self ==> model
self ==> exploit
deep ==> model
model -> cpu : feature cpu
model --> gpu : feature gpu
cpu -> shape
gpu -> shape
deep ==> exploit
cfr -> exploit
```

For everything it can do and why it is built this way, see [capabilities and design choices](design.md).

## From the diagram to the code

| Diagram | Code |
|---|---|
| Base Table 1..N | `Encoder::tables`; an information set lists its row in each |
| Delta fn | `Encoder::encode` writes `numbers`, scaled to 0..1 |
| `U` (learned matrix) | `Matrices::delta` |
| Layer 1+2, 3+4, 5+6 | `layers: 3`, one `Block` each |
| Bend | `ActivationOptions::ReLU` |
| Multiplier Table, `a * mult[id]` | `Matrices::mult`, last block only; `id` is the row used in table 0 |

Two things were added that the diagram does not show: a bias on each multiply, and a final `scores = x * W_out + b` with one score per action. Self-play adds one more score in front, which predicts who wins.

## Checkers results

The network in `networks/checkers-128x4.bin` learned only from its own games, in 51 minutes on an Apple M4 (150 iterations). With a limit of 0.3 seconds a move for each side, 80 games per opponent:

| Opponent | Score | Elo of the opponent |
|---|---|---|
| Simple Checkers, 0.3 s | 75% | 609 [534, 681] |
| GuiNN Checkers, depth 9 | 59% | 674 [626, 741] |
| GuiNN Checkers, 0.3 s | 31% | 894 [828, 972] |

The network's own rating is **760, with a 95% range of 696 to 835**. The scale starts at Simple Checkers looking one move ahead, which is 0. Random play is about -911. All players are in [strength.png](src:doc/images/strength.png), and every result is in [checkers.tsv](src:doc/results/checkers.tsv).

So it is stronger than Simple Checkers and clearly weaker than GuiNN. Of 40 openings against GuiNN, each played from both sides, it came out ahead in 1 and behind in 25.

> [!WARNING]
> These ratings only compare these players. They cannot be read as human ratings. GuiNN also ran without its opening book and x86 vector code, so its normal version should be stronger. Both engines sometimes move early: in a 40-move test they used 0.23 of their 0.3 seconds on average, which may help this project a little. How the matches work is in [the example's note](notes/crates/delta-cfr/examples/checkers/README.md).

## Poker results

Exploitability in antes per hand, after 100 iterations. Lower is better, and 0 is perfect play.

| Game | Uniform play | CFR | Deep CFR | Deep CFR runs |
|---|---|---|---|---|
| Kuhn | 0.4583 | 0.0082 | 0.0086 to 0.0131 | 3 seeds, CPU |
| Leduc | 2.3736 | 0.0957 | 0.1208 to 0.1337 | 2 seeds on CPU, 2 on GPU |

On Leduc, Deep CFR is well ahead from iteration 5 to 20. CFR catches up by about iteration 50 and is ahead at 100. Deep CFR has approximation and sampling error, while tabular CFR is exact and keeps improving.

> [!NOTE]
> Compare iterations with care. By iteration 100 on Leduc, Deep CFR had visited about 2.3 times as many nodes as CFR, and it also trains networks. For games this small, CFR is the better choice. Deep CFR is for games whose tables do not fit in memory.

## CPU or GPU

Time for one training step on an Apple M4, with 3 blocks and a middle layer twice the width:

| Width | Batch | CPU | GPU |
|---|---|---|---|
| 64 | 512 | 0.45 ms | 2.6 ms |
| 64 | 4096 | 3.6 ms | 22 ms |
| 256 | 512 | 6.4 ms | 31 ms |
| 256 | 4096 | 39 ms | 225 ms |
| 512 | 4096 | 191 ms | 888 ms |

On this Mac, use the CPU. It uses Apple's Accelerate library, while the GPU kernels are simple and not tuned. On other systems the CPU uses plain loops, which took 1024 ms instead of 191 ms for the last row here, so a GPU may be worth trying there. That has not been measured.

## Where to start reading

1. [Example program](src:crates/delta-cfr/examples/poker.rs), for how it is used.
2. [Weight layout](notes/crates/game-core/src/layout.rs.md), which everything else relies on.
3. [CPU pass](notes/crates/backend-cpu/src/pass.rs.md), the diagram as code.
4. [Search](notes/crates/delta-cfr/src/search.rs.md), then [self-play](notes/crates/delta-cfr/src/self_play.rs.md) and [checkers](notes/crates/delta-cfr/src/checkers.rs.md).
5. [Deep CFR](notes/crates/delta-cfr/src/deep.rs.md), the training loop for poker.
6. [GPU backend](notes/crates/backend-gpu/README.md) and [exploitability](notes/crates/delta-cfr/src/exploit.rs.md), when you need them.

The public surface is in the [API pages](api/index.md).
