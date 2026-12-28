use game_core::layout::Matrix;
use game_core::options::ActivationOptions;
use std::f32::consts::FRAC_2_PI;

const LANES: usize = 8;

//
//
//
//
// Vectors

pub fn add_scaled(out: &mut [f32], scale: f32, values: &[f32]) {
    for (o, v) in out.iter_mut().zip(values) {
        *o += scale * v;
    }
}

pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut lanes = [0.0; LANES];
    let (a_chunks, b_chunks) = (a.chunks_exact(LANES), b.chunks_exact(LANES));
    let rest = a_chunks.remainder().iter().zip(b_chunks.remainder());
    let tail: f32 = rest.map(|(x, y)| x * y).sum();
    for (x, y) in a_chunks.zip(b_chunks) {
        for i in 0..LANES {
            lanes[i] += x[i] * y[i];
        }
    }
    lanes.iter().sum::<f32>() + tail
}

//
//
//
//
// Dense

pub fn dense(weights: &[f32], matrix: &Matrix, input: &[f32], out: &mut [f32]) {
    let inputs = matrix.rows - 1;
    let samples = input.chunks_exact(inputs);
    for (x, y) in samples.zip(out.chunks_exact_mut(matrix.cols)) {
        add_scaled(y, 1.0, &weights[matrix.row(inputs)]);
        for (i, value) in x.iter().enumerate().filter(|(_, v)| **v != 0.0) {
            add_scaled(y, *value, &weights[matrix.row(i)]);
        }
    }
}

pub fn dense_back(weights: &[f32], matrix: &Matrix, d_out: &[f32], d_in: &mut [f32]) {
    let samples = d_in.chunks_exact_mut(matrix.rows - 1);
    for (dx, dy) in samples.zip(d_out.chunks_exact(matrix.cols)) {
        for (i, d) in dx.iter_mut().enumerate() {
            *d += dot(&weights[matrix.row(i)], dy);
        }
    }
}

pub fn dense_gradient(grads: &mut [f32], matrix: &Matrix, input: &[f32], d_out: &[f32]) {
    let inputs = matrix.rows - 1;
    let samples = input.chunks_exact(inputs);
    for (x, dy) in samples.zip(d_out.chunks_exact(matrix.cols)) {
        add_scaled(&mut grads[matrix.row(inputs)], 1.0, dy);
        for (i, value) in x.iter().enumerate().filter(|(_, v)| **v != 0.0) {
            add_scaled(&mut grads[matrix.row(i)], *value, dy);
        }
    }
}

//
//
//
//
// Activation

// GELU uses the tanh approximation, Hendrycks & Gimpel 2016
const GELU_CUBIC: f32 = 0.044715;

pub fn activate(kind: ActivationOptions, x: f32) -> f32 {
    match kind {
        ActivationOptions::ReLU => x.max(0.0),
        ActivationOptions::Tanh => x.tanh(),
        ActivationOptions::Sigmoid => 1.0 / (1.0 + (-x).exp()),
        ActivationOptions::GELU => {
            let inner = FRAC_2_PI.sqrt() * (x + GELU_CUBIC * x * x * x);
            0.5 * x * (1.0 + inner.tanh())
        }
    }
}

pub fn slope(kind: ActivationOptions, x: f32) -> f32 {
    match kind {
        ActivationOptions::ReLU => (x > 0.0) as u8 as f32,
        ActivationOptions::Tanh => 1.0 - x.tanh().powi(2),
        ActivationOptions::Sigmoid => {
            let y = activate(kind, x);
            y * (1.0 - y)
        }
        ActivationOptions::GELU => {
            let scale = FRAC_2_PI.sqrt();
            let bend = (scale * (x + GELU_CUBIC * x * x * x)).tanh();
            let inner_slope = scale * (1.0 + 3.0 * GELU_CUBIC * x * x);
            0.5 * (1.0 + bend) + 0.5 * x * (1.0 - bend * bend) * inner_slope
        }
    }
}
