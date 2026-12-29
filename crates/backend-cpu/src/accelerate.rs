use std::ffi::c_int;

// CBLAS enum values, from cblas.h
const ROW_MAJOR: c_int = 101;
const PLAIN: c_int = 111;
const TRANSPOSED: c_int = 112;

#[link(name = "Accelerate", kind = "framework")]
unsafe extern "C" {
    fn cblas_sgemm(
        order: c_int,
        transpose_a: c_int,
        transpose_b: c_int,
        rows: c_int,
        cols: c_int,
        inner: c_int,
        alpha: f32,
        a: *const f32,
        a_stride: c_int,
        b: *const f32,
        b_stride: c_int,
        beta: f32,
        c: *mut f32,
        c_stride: c_int,
    );
}

//
//
//
//
// Product

struct Operand<'a> {
    values: &'a [f32],
    stride: usize,
    transpose: c_int,
}

// out += a * b, where out is rows x cols
fn add_product(a: Operand, b: Operand, [rows, inner, cols]: [usize; 3], out: &mut [f32]) {
    assert_eq!(a.values.len(), rows * inner);
    assert_eq!(b.values.len(), inner * cols);
    assert_eq!(out.len(), rows * cols);
    // SAFETY: the lengths above cover every element the call reads or writes, `out` is
    // borrowed mutably so nothing else aliases it, and no pointer is kept after the call
    unsafe {
        cblas_sgemm(
            ROW_MAJOR,
            a.transpose,
            b.transpose,
            rows as c_int,
            cols as c_int,
            inner as c_int,
            1.0,
            a.values.as_ptr(),
            a.stride as c_int,
            b.values.as_ptr(),
            b.stride as c_int,
            1.0,
            out.as_mut_ptr(),
            cols as c_int,
        );
    }
}

fn plain(values: &[f32], stride: usize) -> Operand<'_> {
    Operand {
        values,
        stride,
        transpose: PLAIN,
    }
}

fn transposed(values: &[f32], stride: usize) -> Operand<'_> {
    Operand {
        values,
        stride,
        transpose: TRANSPOSED,
    }
}

//
//
//
//
// Layer products

// Same contract as portable.rs

pub fn forward(sizes: [usize; 3], input: &[f32], weights: &[f32], out: &mut [f32]) {
    let [_, inputs, outputs] = sizes;
    add_product(plain(input, inputs), plain(weights, outputs), sizes, out);
}

pub fn back(
    [samples, inputs, outputs]: [usize; 3],
    d_out: &[f32],
    weights: &[f32],
    d_in: &mut [f32],
) {
    let sizes = [samples, outputs, inputs];
    add_product(
        plain(d_out, outputs),
        transposed(weights, outputs),
        sizes,
        d_in,
    );
}

pub fn gradient(
    [samples, inputs, outputs]: [usize; 3],
    input: &[f32],
    d_out: &[f32],
    grads: &mut [f32],
) {
    let sizes = [inputs, samples, outputs];
    add_product(
        transposed(input, inputs),
        plain(d_out, outputs),
        sizes,
        grads,
    );
}

//
//
//
//
// Tests

#[cfg(test)]
#[path = "accelerate_test.rs"]
mod tests;
