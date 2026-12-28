# layout.rs

All weights live in one flat `f32` array. This file decides where each matrix sits in it. Both backends and saved files rely on this order.

```flow LR Order of the weight array
tables[tables\nrows x width] -> delta[delta U\nnumbers x width]
delta -> mult[mult\nclusters x middle]
mult -> blocks[blocks\nup, down, up, down...]
blocks -> out[out\nwidth+1 x actions]
```

`delta` is empty without `BaseDelta`, and `mult` is empty unless the form is `Gated`. In each block, `up` is `(width+1) x middle` and `down` is `(middle+1) x width`. Rows are stored one after another.

There are three views of the same data:

- `Shape` holds the sizes. It comes from the options and the encoder.
- `Layout` holds a `Span` (start and length) for each section.
- `Matrices` holds a `Matrix` (start, rows, cols) for each individual matrix. This is what the backends use.

> [!INVARIANT]
> In `up`, `down` and `out`, the **last row is the bias**. It acts as a weight for an extra input that is always 1. `U` and the tables have no bias row.

Because the base tables are adjacent, they act as one tall matrix. A `Batch` stores global row numbers (`table start + idx`), so backends never need to know which table a row came from.

## Starting values

The multiplier starts at 1, so it changes nothing until training moves it. The output matrix starts at 0, so a new model treats all actions equally. `down` is scaled by `1/sqrt(blocks)`, which keeps `x` from growing as blocks are added.
