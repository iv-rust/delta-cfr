#[cfg(target_os = "macos")]
use crate::accelerate as product;
#[cfg(not(target_os = "macos"))]
use crate::portable as product;
use game_core::layout::Matrix;
use game_core::options::ActivationOptions;
use std::f32::consts::FRAC_2_PI;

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

//
//
//
//
// Dense

pub fn dense(weights: &[f32], matrix: &Matrix, input: &[f32], out: &mut [f32]) {
    let inputs = matrix.rows - 1;
    for y in out.chunks_exact_mut(matrix.cols) {
        add_scaled(y, 1.0, &weights[matrix.row(inputs)]);
    }
    let weights = &weights[matrix.without_bias()];
    let sizes = [input.len() / inputs, inputs, matrix.cols];
    product::forward(sizes, input, weights, out);
}

pub fn dense_back(weights: &[f32], matrix: &Matrix, d_out: &[f32], d_in: &mut [f32]) {
    let inputs = matrix.rows - 1;
    let sizes = [d_in.len() / inputs, inputs, matrix.cols];
    product::back(sizes, d_out, &weights[matrix.without_bias()], d_in);
}

pub fn dense_gradient(grads: &mut [f32], matrix: &Matrix, input: &[f32], d_out: &[f32]) {
    let inputs = matrix.rows - 1;
    for dy in d_out.chunks_exact(matrix.cols) {
        add_scaled(&mut grads[matrix.row(inputs)], 1.0, dy);
    }
    let sizes = [input.len() / inputs, inputs, matrix.cols];
    product::gradient(sizes, input, d_out, &mut grads[matrix.without_bias()]);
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
