use crate::math::{activate, add_scaled, dense, dense_back, dense_gradient, slope};
use game_core::batch::Batch;
use game_core::layout::{Matrices, Shape};
use game_core::options::{ActivationOptions, OutputOptions, TrainOptions};
use game_core::output::softmax;
use std::ops::Range;

//
//
//
//
// Network

pub struct Network<'a> {
    pub options: &'a TrainOptions,
    pub shape: &'a Shape,
    pub matrices: &'a Matrices,
    pub weights: &'a [f32],
    pub batch: &'a Batch<'a>,
}

struct BlockTrace {
    input: Vec<f32>,
    hidden: Vec<f32>,
    active: Vec<f32>,
}

//
//
//
//
// Pass

pub struct Pass<'a> {
    net: &'a Network<'a>,
    samples: Range<usize>,
    blocks: Vec<BlockTrace>,
    x: Vec<f32>,
}

impl<'a> Pass<'a> {
    pub fn new(net: &'a Network<'a>, samples: Range<usize>) -> Self {
        let width = net.shape.width as usize;
        Self {
            net,
            x: vec![0.0; samples.len() * width],
            samples,
            blocks: vec![],
        }
    }

    pub fn forward(&mut self) -> Vec<f32> {
        self.embed();
        for k in 0..self.net.matrices.blocks.len() {
            self.block(k);
        }
        let out = &self.net.matrices.out;
        let mut scores = vec![0.0; self.samples.len() * out.cols];
        dense(self.net.weights, out, &self.x, &mut scores);
        scores
    }

    pub fn gradient(&mut self, total_weight: f32) -> Vec<f32> {
        let scores = self.forward();
        let d_scores = self.score_gradient(&scores, total_weight);
        let mut grads = vec![0.0; self.net.weights.len()];
        let out = &self.net.matrices.out;
        dense_gradient(&mut grads, out, &self.x, &d_scores);
        let mut dx = vec![0.0; self.x.len()];
        dense_back(self.net.weights, out, &d_scores, &mut dx);
        for k in (0..self.blocks.len()).rev() {
            self.block_back(k, &mut dx, &mut grads);
        }
        self.embed_back(&dx, &mut grads);
        grads
    }

    fn is_last(&self, k: usize) -> bool {
        k + 1 == self.net.matrices.blocks.len()
    }

    fn numbers(&self, sample: usize) -> &'a [f32] {
        let count = self.net.shape.numbers as usize;
        &self.net.batch.numbers[sample * count..(sample + 1) * count]
    }

    fn embed(&mut self) {
        let (net, samples) = (self.net, self.samples.clone());
        let width = net.shape.width as usize;
        for (i, sample) in samples.enumerate() {
            let x = &mut self.x[i * width..(i + 1) * width];
            for row in net.batch.rows_of(sample) {
                let row = net.matrices.base.row(*row as usize);
                add_scaled(x, 1.0, &net.weights[row]);
            }
        }
        if let Some(delta) = &net.matrices.delta {
            for (i, sample) in self.samples.clone().enumerate() {
                for (d, number) in self.numbers(sample).iter().enumerate() {
                    let x = &mut self.x[i * width..(i + 1) * width];
                    add_scaled(x, *number, &net.weights[delta.row(d)]);
                }
            }
        }
    }

    fn block(&mut self, k: usize) {
        let net = self.net;
        let block = &net.matrices.blocks[k];
        let mut hidden = vec![0.0; self.samples.len() * block.up.cols];
        dense(net.weights, &block.up, &self.x, &mut hidden);
        let kind = net.options.activation;
        let mut active = match kind {
            // on its own so that the compiler can vectorize it
            ActivationOptions::ReLU => hidden.iter().map(|h| h.max(0.0)).collect(),
            _ => hidden
                .iter()
                .map(|h| activate(kind, *h))
                .collect::<Vec<_>>(),
        };
        if self.is_last(k) {
            self.multiply(&mut active);
        }
        let input = self.x.clone();
        dense(net.weights, &block.down, &active, &mut self.x);
        self.blocks.push(BlockTrace {
            input,
            hidden,
            active,
        });
    }

    fn multiply(&self, values: &mut [f32]) {
        let Some(mult) = &self.net.matrices.mult else {
            return;
        };
        let clusters = &self.net.batch.clusters[self.samples.clone()];
        for (row, cluster) in values.chunks_exact_mut(mult.cols).zip(clusters) {
            let factors = &self.net.weights[mult.row(*cluster as usize)];
            row.iter_mut().zip(factors).for_each(|(v, m)| *v *= m);
        }
    }

    fn block_back(&self, k: usize, dx: &mut [f32], grads: &mut [f32]) {
        let net = self.net;
        let (block, trace) = (&net.matrices.blocks[k], &self.blocks[k]);
        let kind = net.options.activation;
        dense_gradient(grads, &block.down, &trace.active, dx);
        let mut d_hidden = vec![0.0; trace.active.len()];
        dense_back(net.weights, &block.down, dx, &mut d_hidden);
        if self.is_last(k) {
            self.multiplier_gradient(&trace.hidden, &d_hidden, grads);
            self.multiply(&mut d_hidden);
        }
        for (d, h) in d_hidden.iter_mut().zip(&trace.hidden) {
            *d *= slope(kind, *h);
        }
        dense_gradient(grads, &block.up, &trace.input, &d_hidden);
        dense_back(net.weights, &block.up, &d_hidden, dx);
    }

    fn multiplier_gradient(&self, hidden: &[f32], d_active: &[f32], grads: &mut [f32]) {
        let Some(mult) = &self.net.matrices.mult else {
            return;
        };
        let kind = self.net.options.activation;
        let clusters = &self.net.batch.clusters[self.samples.clone()];
        let rows = hidden.chunks_exact(mult.cols);
        let rows = rows.zip(d_active.chunks_exact(mult.cols));
        for ((hidden, d_active), cluster) in rows.zip(clusters) {
            let grads = &mut grads[mult.row(*cluster as usize)];
            for ((g, h), d) in grads.iter_mut().zip(hidden).zip(d_active) {
                *g += d * activate(kind, *h);
            }
        }
    }

    fn embed_back(&self, dx: &[f32], grads: &mut [f32]) {
        let matrices = self.net.matrices;
        let rows = dx.chunks_exact(self.net.shape.width as usize);
        for (dx, sample) in rows.zip(self.samples.clone()) {
            for row in self.net.batch.rows_of(sample) {
                add_scaled(&mut grads[matrices.base.row(*row as usize)], 1.0, dx);
            }
            if let Some(delta) = &matrices.delta {
                for (d, number) in self.numbers(sample).iter().enumerate() {
                    add_scaled(&mut grads[delta.row(d)], *number, dx);
                }
            }
        }
    }

    fn score_gradient(&self, scores: &[f32], total_weight: f32) -> Vec<f32> {
        let (batch, actions) = (self.net.batch, self.net.shape.actions as usize);
        let mut out = Vec::with_capacity(scores.len());
        for (scores, sample) in scores.chunks_exact(actions).zip(self.samples.clone()) {
            let range = sample * actions..(sample + 1) * actions;
            let (legal, targets) = (&batch.legal[range.clone()], &batch.targets[range]);
            let output = self.net.options.output;
            let predicted = match output {
                OutputOptions::Regret => scores.to_vec(),
                OutputOptions::Softmax { .. } => softmax(scores, legal),
                OutputOptions::PolicyValue { .. } => output.policy(scores, legal),
            };
            let scale = batch.weights[sample] / total_weight;
            let start = out.len();
            out.extend((0..actions).map(|a| {
                let error = scale * (predicted[a] - targets[a]);
                if legal[a] { error } else { 0.0 }
            }));
            if let OutputOptions::PolicyValue { value_weight } = output {
                let value = scores[0].tanh();
                let slope = 1.0 - value * value;
                out[start] = scale * value_weight * (value - targets[0]) * slope;
            }
        }
        out
    }
}
