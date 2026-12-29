use super::*;
use crate::portable;
use game_core::rng::Rng;

type Product = fn([usize; 3], &[f32], &[f32], &mut [f32]);

#[test]
fn accelerate_matches_the_portable_loops() {
    let mut rng = Rng::new(1);
    for sizes in [[1, 1, 1], [1, 128, 256], [7, 33, 5], [64, 128, 256]] {
        let [samples, inputs, outputs] = sizes;
        let mut random = |len: usize| (0..len).map(|_| rng.normal()).collect::<Vec<f32>>();
        let input = random(samples * inputs);
        let weights = random(inputs * outputs);
        let d_out = random(samples * outputs);
        let cases: [(Product, Product, _, _, _); 3] = [
            (
                forward,
                portable::forward,
                &input,
                &weights,
                samples * outputs,
            ),
            (back, portable::back, &d_out, &weights, samples * inputs),
            (
                gradient,
                portable::gradient,
                &input,
                &d_out,
                inputs * outputs,
            ),
        ];
        for (fast, slow, a, b, len) in cases {
            // a non-zero start checks that the product is added, not stored
            let (mut x, mut y) = (vec![1.0; len], vec![1.0; len]);
            fast(sizes, a, b, &mut x);
            slow(sizes, a, b, &mut y);
            let worst = x.iter().zip(&y).map(|(x, y)| (x - y).abs());
            assert!(worst.fold(0.0, f32::max) < 1e-3, "{sizes:?}");
        }
    }
}
