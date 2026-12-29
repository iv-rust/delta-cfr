# Backends

```rust
pub trait WeightManager: Sized {
    type Device;
    fn upload(device: &Self::Device, options: &TrainOptions, shape: &Shape, weights: &[f32]) -> Self;
    fn download(&self) -> Vec<f32>;
    fn predict(&self, batch: &Batch) -> Vec<f32>;
    fn train(&mut self, batch: &Batch, rate: f32);
}
```

A backend owns the weights and the optimizer state. `predict` returns raw scores, `batch.len() * actions` long. The code that turns scores into a policy or a loss is shared, in [output.rs](src:crates/game-core/src/output.rs). Each backend computes the gradient of that loss itself.

| Type | Device | Notes |
|---|---|---|
| `Cpu` | `()` | multithreaded with rayon, and trains to the same weights for any thread count; uses Apple's Accelerate on macOS |
| `Gpu` | `GpuDevice::new()?` | wgpu compute shaders; tested on Metal only |

`GpuDevice::new` returns `GpuError` when there is no usable GPU. Later GPU failures, such as a lost device, panic.

How they work: [CPU pass](../notes/crates/backend-cpu/src/pass.rs.md), [GPU backend](../notes/crates/backend-gpu/README.md).
