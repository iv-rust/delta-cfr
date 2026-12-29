use super::*;

const SOFTMAX: OutputOptions = OutputOptions::Softmax { cutoff: 0.1 };

#[test]
fn regret_policy_follows_positive_scores() {
    let policy = OutputOptions::Regret.policy(&[3.0, -1.0, 1.0, 9.0], &[true, true, true, false]);
    assert_eq!(policy, [0.75, 0.0, 0.25, 0.0]);
}

#[test]
fn regret_policy_falls_back_to_the_best_legal_score() {
    let policy = OutputOptions::Regret.policy(&[-3.0, -1.0, 5.0], &[true, true, false]);
    assert_eq!(policy, [0.0, 1.0, 0.0]);
}

#[test]
fn softmax_drops_illegal_and_rare_actions() {
    let policy = SOFTMAX.policy(&[0.0, 0.0, -9.0, 50.0], &[true, true, true, false]);
    assert_eq!(policy, [0.5, 0.5, 0.0, 0.0]);
}

#[test]
fn cutoff_never_removes_every_action() {
    let policy = SOFTMAX.policy(&[0.0; 20], &[true; 20]);
    assert!(policy.iter().all(|p| (p - 0.05).abs() < 1e-6));
}

#[test]
fn the_value_slot_stays_out_of_the_policy() {
    let output = OutputOptions::PolicyValue { value_weight: 1.0 };
    let policy = output.policy(&[50.0, 1.0, 1.0, 9.0], &[true, true, true, false]);
    assert_eq!(policy, [0.0, 0.5, 0.5, 0.0]);
}
