#[cfg(target_os = "macos")]
mod accelerate;
mod math;
mod pass;
#[cfg(any(test, not(target_os = "macos")))]
mod portable;

use game_core::batch::Batch;
use game_core::layout::{Matrices, Shape};
use game_core::model::WeightManager;
use game_core::options::{OptimizerOptions, TrainOptions};
use pass::{Network, Pass};
use rayon::prelude::*;
use std::ops::Range;

const CHUNK: usize = 64;

//
//
//
//
// Cpu

pub struct Cpu {
    options: TrainOptions,
    shape: Shape,
    matrices: Matrices,
    weights: Vec<f32>,
    momentum: Vec<f32>,
    variance: Vec<f32>,
    step: i32,
}

impl WeightManager for Cpu {
    type Device = ();

    fn upload(_: &(), options: &TrainOptions, shape: &Shape, weights: &[f32]) -> Self {
        Self {
            options: options.clone(),
            shape: shape.clone(),
            matrices: Matrices::new(shape),
            weights: weights.to_vec(),
            momentum: vec![0.0; weights.len()],
            variance: vec![0.0; weights.len()],
            step: 0,
        }
    }

    fn download(&self) -> Vec<f32> {
        self.weights.clone()
    }

    fn predict(&self, batch: &Batch) -> Vec<f32> {
        let net = self.network(batch);
        let scores = chunks(batch.len()).map(|range| Pass::new(&net, range).forward());
        scores.collect::<Vec<_>>().concat()
    }

    fn train(&mut self, batch: &Batch, rate: f32) {
        let mut grads = self.gradient(batch);
        if let Some(clip) = self.options.clip {
            let norm = grads.iter().map(|g| g * g).sum::<f32>().sqrt();
            let scale = clip / norm.max(clip);
            grads.iter_mut().for_each(|g| *g *= scale);
        }
        self.update(&grads, rate);
    }
}

impl Cpu {
    fn network<'a>(&'a self, batch: &'a Batch) -> Network<'a> {
        Network {
            options: &self.options,
            shape: &self.shape,
            matrices: &self.matrices,
            weights: &self.weights,
            batch,
        }
    }

    fn gradient(&self, batch: &Batch) -> Vec<f32> {
        let net = self.network(batch);
        let total_weight = batch.total_weight();
        let parts: Vec<Vec<f32>> = chunks(batch.len())
            .map(|range| Pass::new(&net, range).gradient(total_weight))
            .collect();
        let mut parts = parts.into_iter();
        let mut grads = parts.next().expect("empty batch");
        for part in parts {
            math::add_scaled(&mut grads, 1.0, &part);
        }
        grads
    }

    fn update(&mut self, grads: &[f32], rate: f32) {
        self.step += 1;
        match self.options.optimizer {
            OptimizerOptions::Sgd => math::add_scaled(&mut self.weights, -rate, grads),
            OptimizerOptions::Momentum { beta } => {
                for (m, g) in self.momentum.iter_mut().zip(grads) {
                    *m = beta * *m + g;
                }
                math::add_scaled(&mut self.weights, -rate, &self.momentum);
            }
            OptimizerOptions::Adam {
                beta1,
                beta2,
                epsilon,
                decay,
            } => {
                let first = 1.0 / (1.0 - beta1.powi(self.step));
                let second = 1.0 / (1.0 - beta2.powi(self.step));
                let moments = self.momentum.iter_mut().zip(&mut self.variance);
                for ((w, g), (m, v)) in self.weights.iter_mut().zip(grads).zip(moments) {
                    *m = beta1 * *m + (1.0 - beta1) * g;
                    *v = beta2 * *v + (1.0 - beta2) * g * g;
                    let change = *m * first / ((*v * second).sqrt() + epsilon);
                    *w -= rate * (change + decay * *w);
                }
            }
        }
    }
}

fn chunks(samples: usize) -> impl IndexedParallelIterator<Item = Range<usize>> {
    let count = samples.div_ceil(CHUNK);
    (0..count)
        .into_par_iter()
        .map(move |i| i * CHUNK..samples.min((i + 1) * CHUNK))
}

//
//
//
//
// Tests

#[cfg(test)]
#[path = "lib_test.rs"]
mod tests;
