# GPU backend

Does the same maths as the CPU backend in wgpu compute shaders. The tests train both on the same batches and compare the weights.

```flow LR One training step
batch[Batch] -> index[Index\nu32 lookups]
batch -> cells[Cells\noffsets into acts]
index -> plan[Plan\nlist of dispatches]
cells -> plan
plan ==> submit[submit\none compute pass]
submit ==> gpu[(GPU buffers)]
gpu --> read[read scores] : predict only
```

- [plan.rs](src:crates/backend-gpu/src/plan.rs) decides what to run. It lists `Dispatch`es, each a kernel with its `Params` and size.
- [kernels.wgsl](src:crates/backend-gpu/src/kernels.wgsl) holds the kernels.
- [lib.rs](src:crates/backend-gpu/src/lib.rs) owns the buffers and submits the plan.
- [device.rs](src:crates/backend-gpu/src/device.rs) does the wgpu setup and readback.

## Buffers

| Binding | Name | Holds |
|---|---|---|
| 0 | `p` | the current dispatch's `Params`, chosen by a dynamic offset |
| 1 | `weights` | the [flat weight array](../game-core/src/layout.rs.md) |
| 2 | `grads` | gradients, then the clip scale, then one partial sum per 256 weights |
| 3 | `acts` | inputs, every activation, and their gradients |
| 4 | `index` | row lookups, clusters and legal masks |
| 5 | `moments` | momentum, then variance |

`acts` is one buffer, and `Cells` says where each part starts. `numbers`, `targets` and `weights` come first because the CPU uploads those three in a single write.

> [!INVARIANT]
> `Params` in plan.rs and `Params` in kernels.wgsl must have the same fields in the same order. The fields `a` to `h` mean something different in each kernel, and floats travel as raw bits. The order of `ENTRY_POINTS` must match the `Kernel` enum, and `kind` numbers follow the order of `ActivationOptions`. In `score_gradient`, `kind` is the output type instead: 0 for `Regret`, 1 for `Softmax`, 2 for `PolicyValue`.

## Table gradients without atomics

Many samples can share a table row, so adding their gradients in parallel would race. `Index` therefore also stores the reverse lookup, from each row to the samples that use it. One GPU thread then owns each output cell and sums only its own samples.

Table 0 has exactly one row per sample and its rows are numbered from 0. That lets the multiplier gradient reuse the same lookup.

> [!WARNING]
> `Update` handles at most 65,535 × 256 weights (about 16.7 million) on a GPU with the usual limit of 65,535 workgroups. Beyond that, `submit` panics with the kernel's name.

`train` does not wait for the GPU, except every 64 steps. Without that wait, queued uploads would keep using more memory.
