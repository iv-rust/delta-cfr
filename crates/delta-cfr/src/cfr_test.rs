use super::*;
use crate::exploit::{expected_value, exploitability};
use crate::kuhn::Kuhn;
use crate::leduc::Leduc;

fn solve<G: Hidden>(game: &G, steps: usize) -> [f64; 2] {
    let mut cfr = Cfr::new(game);
    (0..steps).for_each(|_| cfr.step());
    let policy = cfr.average_policy();
    [exploitability(game, &policy), expected_value(game, &policy)]
}

#[test]
fn kuhn_converges_to_the_known_value() {
    let [exploitability, value] = solve(&Kuhn, 5000);
    assert!(exploitability < 0.005, "{exploitability}");
    assert!((value + 1.0 / 18.0).abs() < 0.005, "{value}");
}

#[test]
fn leduc_converges_to_the_known_value() {
    let [exploitability, value] = solve(&Leduc, 500);
    assert!(exploitability < 0.05, "{exploitability}");
    assert!((value + 0.0856).abs() < 0.02, "{value}");
}
