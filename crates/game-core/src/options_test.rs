use super::*;

#[test]
fn cosine_warms_up_then_falls_to_the_floor() {
    let schedule = ScheduleOptions::Cosine {
        warmup: 10,
        floor: 0.1,
    };
    assert!((schedule.factor(0, 110) - 0.1).abs() < 1e-6);
    assert!((schedule.factor(10, 110) - 1.0).abs() < 1e-6);
    assert!((schedule.factor(60, 110) - 0.55).abs() < 1e-6);
    assert!((schedule.factor(500, 110) - 0.1).abs() < 1e-6);
}
