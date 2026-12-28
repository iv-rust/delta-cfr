use super::*;
use crate::encoder::Encoding;
use crate::options::MiddleSizeOptions;

struct Fake;

impl Encoder for Fake {
    type Info = ();
    type Action = ();

    fn tables(&self) -> &[u32] {
        &[3, 5]
    }
    fn numbers(&self) -> usize {
        2
    }
    fn actions(&self) -> usize {
        4
    }
    fn slot(&self, _: &()) -> usize {
        0
    }
    fn encode(&self, _: &(), _: &mut Encoding) {}
}

fn options(bases: u32, delta: u32) -> TrainOptions {
    TrainOptions {
        width: 8,
        layers: 3,
        middle_size: MiddleSizeOptions::Set(16),
        cluster_options: ClusterOptions::BaseDelta {
            bases,
            delta,
            form: DeltaForm::Gated,
        },
        ..Default::default()
    }
}

#[test]
fn matrices_fill_the_buffer_without_gaps() {
    let shape = Shape::new(&options(3, 2), &Fake).unwrap();
    let matrices = Matrices::new(&shape);
    let mut parts = vec![
        matrices.base,
        matrices.delta.unwrap(),
        matrices.mult.unwrap(),
    ];
    parts.extend(matrices.blocks.iter().flat_map(|b| [b.up, b.down]));
    parts.push(matrices.out);
    let mut end = 0;
    for part in parts {
        assert_eq!(part.start, end);
        end = part.range().end;
    }
    let blocks = 3 * (9 * 16 + 17 * 8);
    assert_eq!(end, 8 * 8 + 2 * 8 + 3 * 16 + blocks + 9 * 4);
    assert_eq!(end, Layout::new(&shape).len());
    assert_eq!(end as f64, shape.weight_count());
}

#[test]
fn multiplier_starts_at_one() {
    let shape = Shape::new(&options(3, 2), &Fake).unwrap();
    let weights = shape.initial_weights(1);
    let mult = &weights[Matrices::new(&shape).mult.unwrap().range()];
    assert!(mult.iter().all(|w| *w == 1.0));
}

#[test]
fn cluster_options_must_match_the_encoder() {
    let error = |bases, delta| Shape::new(&options(bases, delta), &Fake).unwrap_err();
    assert_eq!(error(4, 2), ConfigError::Mismatch("bases"));
    assert_eq!(error(3, 1), ConfigError::Mismatch("delta"));
}
