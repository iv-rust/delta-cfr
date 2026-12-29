# pass.rs

Runs the network from the diagram forward and backward for a slice of a batch. It is also the reference the GPU is tested against.

```flow TB Forward pass
rows[(Base rows)] -> x0[x]
delta[U * delta] -> x0
x0 -> up[h = x * W_up + b]
up -> act[a = activation of h]
act -> mult[a = a * mult of cluster]:::amber : last block only
mult -> down[f = a * W_down + b]
down -> add[x = x + f]
x0 -> add : skip
add --> up : next block
add ==> out[scores = x * W_out + b]
```

`gradient` runs the same steps in reverse. `dx` is the gradient of the loss with respect to `x`, and it is updated in place from the last block to the first.

> [!INVARIANT]
> In `block_back`, the `down` gradient must be computed before `dense_back` adds to `dx`. Because of the skip connection, `dx` serves as the gradient for both the block's output and its input.

The multiplier gradient needs the activation **before** multiplication. Only `hidden` and the multiplied `active` are kept, so it is recomputed from `hidden`.

`Cpu::gradient` in [lib.rs](src:crates/backend-cpu/src/lib.rs) splits the batch into fixed chunks of 64 and adds the results in chunk order. Float addition depends on order, so this is what makes results the same on any number of threads.

## The matrix products

Almost all the time goes into three matrix products, one for each direction: `forward`, `back` and `gradient`. There are two versions with the same contract:

| File | Used on | How |
|---|---|---|
| [accelerate.rs](src:crates/backend-cpu/src/accelerate.rs) | macOS | Apple's Accelerate library, which uses the CPU's matrix unit |
| [portable.rs](src:crates/backend-cpu/src/portable.rs) | everywhere else | plain loops that skip zero inputs |

A test compares the two on random matrices, so both are checked on a Mac.

> [!WARNING]
> Accelerate may add in a different order for a different number of samples. The same position can therefore get a slightly different score, around the sixth digit, in a batch of another size. Results are still the same from run to run.
