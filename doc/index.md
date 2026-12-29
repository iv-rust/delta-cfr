# delta-cfr

Learns to play two-player poker with Deep CFR, using the network from the design diagram. It is compared with exact tabular CFR on Kuhn and Leduc poker, where the distance from perfect play can be measured. For games too large for that, both training and evaluation can be [limited in depth](api/solvers.md).

```flow LR How the crates fit together
group delta-cfr
  games[Kuhn, Leduc, Connect4\n+ encoders]
  deep[DeepCfr]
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
deep ==> model
model -> cpu : feature cpu
model --> gpu : feature gpu
cpu -> shape
gpu -> shape
deep ==> exploit
cfr -> exploit
```

## From the diagram to the code

| Diagram | Code |
|---|---|
| Base Table 1..N | `Encoder::tables`; an information set lists its row in each |
| Delta fn | `Encoder::encode` writes `numbers`, scaled to 0..1 |
| `U` (learned matrix) | `Matrices::delta` |
| Layer 1+2, 3+4, 5+6 | `layers: 3`, one `Block` each |
| Bend | `ActivationOptions::ReLU` |
| Multiplier Table, `a * mult[id]` | `Matrices::mult`, last block only; `id` is the row used in table 0 |

Two things were added that the diagram does not show: a bias on each multiply, and a final `scores = x * W_out + b` with one score per action.

## Results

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
| 64 | 512 | 1.3 ms | 2.0 ms |
| 64 | 4096 | 9.1 ms | 16.6 ms |
| 256 | 512 | 24 ms | 22 ms |
| 256 | 4096 | 196 ms | 167 ms |
| 512 | 4096 | 1024 ms | 684 ms |

Use the CPU for Kuhn and Leduc. The GPU kernels are simple and not tuned.

## Where to start reading

1. [Example program](src:crates/delta-cfr/examples/poker.rs), for how it is used.
2. [Weight layout](notes/crates/game-core/src/layout.rs.md), which everything else relies on.
3. [CPU pass](notes/crates/backend-cpu/src/pass.rs.md), the diagram as code.
4. [Deep CFR](notes/crates/delta-cfr/src/deep.rs.md), the training loop.
5. [GPU backend](notes/crates/backend-gpu/README.md) and [exploitability](notes/crates/delta-cfr/src/exploit.rs.md), when you need them.

The public surface is in the [API pages](api/index.md).
