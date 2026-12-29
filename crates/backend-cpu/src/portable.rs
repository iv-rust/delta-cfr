use crate::math::add_scaled;

const LANES: usize = 8;

// Each product takes [samples, inputs, outputs]. Matrices are stored row by row

// out += input * weights
pub fn forward([_, inputs, outputs]: [usize; 3], input: &[f32], weights: &[f32], out: &mut [f32]) {
    let samples = input.chunks_exact(inputs);
    for (x, y) in samples.zip(out.chunks_exact_mut(outputs)) {
        let rows = x.iter().zip(weights.chunks_exact(outputs));
        for (value, row) in rows.filter(|(value, _)| **value != 0.0) {
            add_scaled(y, *value, row);
        }
    }
}

// d_in += d_out * transposed weights
pub fn back([_, inputs, outputs]: [usize; 3], d_out: &[f32], weights: &[f32], d_in: &mut [f32]) {
    let samples = d_in.chunks_exact_mut(inputs);
    for (dx, dy) in samples.zip(d_out.chunks_exact(outputs)) {
        for (d, row) in dx.iter_mut().zip(weights.chunks_exact(outputs)) {
            *d += dot(row, dy);
        }
    }
}

// grads += transposed input * d_out
pub fn gradient([_, inputs, outputs]: [usize; 3], input: &[f32], d_out: &[f32], grads: &mut [f32]) {
    let samples = input.chunks_exact(inputs);
    for (x, dy) in samples.zip(d_out.chunks_exact(outputs)) {
        let rows = x.iter().zip(grads.chunks_exact_mut(outputs));
        for (value, row) in rows.filter(|(value, _)| **value != 0.0) {
            add_scaled(row, *value, dy);
        }
    }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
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
