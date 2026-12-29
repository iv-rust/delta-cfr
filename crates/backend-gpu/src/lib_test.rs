use super::*;
use backend_cpu::Cpu;
use game_core::batch::Example;
use game_core::encoder::{Encoding, Feature};
use game_core::options::{ActivationOptions, OptimizerOptions, OutputOptions};
use game_core::rng::Rng;

//
//
//
//
// Helpers

fn shape(numbers: u32, mult_rows: u32) -> Shape {
    Shape {
        table_rows: vec![3, 4],
        numbers,
        mult_rows,
        blocks: 3,
        actions: 3,
        width: 12,
        middle: 20,
    }
}

fn batch(shape: &Shape, count: usize, seed: u64) -> Batch<'_> {
    let mut rng = Rng::new(seed);
    let mut batch = Batch::new(shape);
    for _ in 0..count {
        let mut feature = |table, rows| Feature {
            table,
            idx: rng.below(rows) as u32,
        };
        let rows = vec![feature(0, 3), feature(1, 4), feature(1, 4)];
        let share = rng.unit();
        batch.push_example(&Example {
            encoding: Encoding {
                rows,
                numbers: (0..shape.numbers).map(|_| rng.below(256) as u8).collect(),
            },
            legal: vec![true, rng.unit() < 0.5, true],
            targets: vec![share, 0.0, 1.0 - share],
            weight: 0.1 + rng.unit(),
        });
    }
    batch
}

fn largest_gap(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    let gaps = a.iter().zip(b).map(|(x, y)| (x - y).abs());
    gaps.fold(0.0, |most, gap| if gap <= most { most } else { gap })
}

struct Pair {
    cpu: Cpu,
    gpu: Gpu,
}

impl Pair {
    fn new(options: &TrainOptions, shape: &Shape) -> Self {
        let device = GpuDevice::new().expect("these tests need a GPU");
        let weights = shape.initial_weights(5);
        Self {
            cpu: Cpu::upload(&(), options, shape, &weights),
            gpu: Gpu::upload(&device, options, shape, &weights),
        }
    }

    fn train(&mut self, shape: &Shape, steps: u64, rate: f32) {
        for seed in 0..steps {
            let batch = batch(shape, 90 + seed as usize, seed);
            self.cpu.train(&batch, rate);
            self.gpu.train(&batch, rate);
        }
    }

    fn require_close(&self, shape: &Shape, limit: f32, name: &str) {
        let weights = largest_gap(&self.cpu.download(), &self.gpu.download());
        assert!(weights < limit, "{name}: weights differ by {weights}");
        let batch = batch(shape, 200, 99);
        let scores = largest_gap(&self.cpu.predict(&batch), &self.gpu.predict(&batch));
        assert!(scores < 10.0 * limit, "{name}: scores differ by {scores}");
    }
}

//
//
//
//
// Agreement with the CPU

#[test]
fn gradient_steps_match_the_cpu() {
    use ActivationOptions::{GELU, ReLU, Sigmoid, Tanh};
    for activation in [ReLU, Tanh, Sigmoid, GELU] {
        for output in [
            OutputOptions::Regret,
            OutputOptions::Softmax { cutoff: 0.0 },
            OutputOptions::PolicyValue { value_weight: 1.7 },
        ] {
            for (numbers, mult_rows) in [(0, 0), (2, 0), (2, 3)] {
                let shape = shape(numbers, mult_rows);
                let options = TrainOptions {
                    activation,
                    output,
                    optimizer: OptimizerOptions::Sgd,
                    clip: None,
                    ..Default::default()
                };
                let mut pair = Pair::new(&options, &shape);
                pair.train(&shape, 5, 0.05);
                let name = format!("{activation:?} {output:?} {numbers} {mult_rows}");
                pair.require_close(&shape, 1e-4, &name);
            }
        }
    }
}

#[test]
fn optimizers_and_clipping_match_the_cpu() {
    let momentum = OptimizerOptions::Momentum { beta: 0.9 };
    let adam = OptimizerOptions::Adam {
        beta1: 0.9,
        beta2: 0.99,
        epsilon: 1e-4,
        decay: 0.01,
    };
    for optimizer in [OptimizerOptions::Sgd, momentum, adam] {
        for clip in [None, Some(0.05), Some(1e6)] {
            let shape = shape(2, 3);
            let options = TrainOptions {
                optimizer,
                clip,
                output: OutputOptions::Regret,
                ..Default::default()
            };
            let mut pair = Pair::new(&options, &shape);
            pair.train(&shape, 10, 0.01);
            pair.require_close(&shape, 2e-3, &format!("{optimizer:?} {clip:?}"));
        }
    }
}
