use super::*;
use game_core::batch::Example;
use game_core::encoder::{Encoding, Feature};
use game_core::layout::Layout;
use game_core::options::{ActivationOptions, OutputOptions};
use game_core::rng::Rng;

//
//
//
//
// Helpers

fn shape() -> Shape {
    Shape {
        table_rows: vec![3, 4],
        numbers: 2,
        mult_rows: 3,
        blocks: 2,
        actions: 3,
        width: 5,
        middle: 6,
    }
}

fn options(activation: ActivationOptions, output: OutputOptions) -> TrainOptions {
    TrainOptions {
        activation,
        output,
        ..Default::default()
    }
}

fn examples(count: usize) -> Vec<Example> {
    let mut rng = Rng::new(3);
    let feature = |table, idx: usize| Feature {
        table,
        idx: idx as u32,
    };
    let example = |i: usize| {
        let share = rng.unit();
        Example {
            encoding: Encoding {
                rows: vec![feature(0, i % 3), feature(1, i % 4), feature(1, i % 2)],
                numbers: vec![(i * 40 % 256) as u8, 255],
            },
            legal: vec![true, i % 2 == 0, true],
            targets: vec![share, 0.0, 1.0 - share],
            weight: 1.0 + rng.unit(),
        }
    };
    (0..count).map(example).collect()
}

fn batch<'a>(shape: &'a Shape, examples: &[Example]) -> Batch<'a> {
    let mut batch = Batch::new(shape);
    examples.iter().for_each(|e| batch.push_example(e));
    batch
}

fn split_move_targets(batch: &mut Batch) {
    let legal = batch.legal.chunks_exact(3);
    for (targets, legal) in batch.targets.chunks_exact_mut(3).zip(legal) {
        targets[1] = if legal[1] { 0.3 } else { 0.0 };
        targets[2] = 1.0 - targets[1];
    }
}

//
//
//
//
// Gradient

#[test]
fn gradient_matches_finite_differences() {
    use ActivationOptions::{GELU, ReLU, Sigmoid, Tanh};
    let shape = shape();
    let weights = shape.initial_weights(7);
    let examples = examples(6);
    for activation in [ReLU, Tanh, Sigmoid, GELU] {
        for output in [
            OutputOptions::Regret,
            OutputOptions::Softmax { cutoff: 0.0 },
            OutputOptions::PolicyValue { value_weight: 1.7 },
        ] {
            let mut batch = batch(&shape, &examples);
            if output.value_slots() == 1 {
                split_move_targets(&mut batch);
            }
            let options = options(activation, output);
            let mut cpu = Cpu::upload(&(), &options, &shape, &weights);
            for (w, noise) in cpu.weights[Matrices::new(&shape).out.range()]
                .iter_mut()
                .zip([0.3, -0.7, 0.5].iter().cycle())
            {
                *w = *noise;
            }
            let start = cpu.weights.clone();
            let grads = cpu.gradient(&batch);
            let mut loss_at = |i: usize, value: f32| {
                cpu.weights[i] = value;
                let loss = output.loss(&batch, &cpu.predict(&batch));
                cpu.weights[i] = start[i];
                loss
            };
            for i in 0..Layout::new(&shape).len() {
                let step = 2e-3;
                let rise = loss_at(i, start[i] + step) - loss_at(i, start[i] - step);
                let slope = rise / (2.0 * step);
                assert!(
                    (slope - grads[i]).abs() < 2e-3 + 0.02 * slope.abs(),
                    "{activation:?} {output:?} weight {i}: {slope} vs {}",
                    grads[i]
                );
            }
        }
    }
}

//
//
//
//
// Training

#[test]
fn every_optimizer_memorizes_examples() {
    let shape = shape();
    let examples = examples(6);
    let batch = batch(&shape, &examples);
    let momentum = OptimizerOptions::Momentum { beta: 0.9 };
    for (optimizer, rate) in [
        (OptimizerOptions::Sgd, 0.05),
        (momentum, 0.01),
        (OptimizerOptions::adam(), 0.01),
    ] {
        let mut options = options(ActivationOptions::ReLU, OutputOptions::Regret);
        options.optimizer = optimizer;
        let mut cpu = Cpu::upload(&(), &options, &shape, &shape.initial_weights(7));
        (0..3000).for_each(|_| cpu.train(&batch, rate));
        let loss = options.output.loss(&batch, &cpu.predict(&batch));
        assert!(loss < 1e-3, "{optimizer:?} stopped at {loss}");
    }
}

#[test]
fn chunks_do_not_change_predictions() {
    let shape = shape();
    let examples = examples(150);
    let options = options(ActivationOptions::ReLU, OutputOptions::Regret);
    let mut cpu = Cpu::upload(&(), &options, &shape, &shape.initial_weights(7));
    let all = batch(&shape, &examples);
    (0..5).for_each(|_| cpu.train(&all, 0.01));
    let single: Vec<f32> = examples
        .iter()
        .flat_map(|e| cpu.predict(&batch(&shape, std::slice::from_ref(e))))
        .collect();
    let together = cpu.predict(&all);
    assert_eq!(together.len(), single.len());
    // sums may round differently for another number of samples
    let gaps = together.iter().zip(&single).map(|(a, b)| (a - b).abs());
    assert!(gaps.fold(0.0, f32::max) < 1e-5);
}
