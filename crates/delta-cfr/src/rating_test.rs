use super::*;

fn games(players: [usize; 2], wins: usize, draws: usize, losses: usize) -> Vec<Sample> {
    let all = [(wins, 1.0), (draws, 0.5), (losses, 0.0)];
    all.iter()
        .flat_map(|(count, points)| {
            let sample = Sample {
                players,
                games: 1.0,
                points: *points,
            };
            vec![sample; *count]
        })
        .collect()
}

#[test]
fn two_players_match_the_elo_formula() {
    let ratings = elo(2, &games([0, 1], 1000, 2000, 7000), 1);
    let expected = 400.0 * (0.8f64 / 0.2).log10();
    assert!((ratings[1].rating - expected).abs() < 0.5, "{ratings:?}");
    assert!(ratings[1].low < expected && expected < ratings[1].high);
    assert_eq!(ratings[0].rating, 0.0);
}

#[test]
fn ratings_add_up_through_a_common_opponent() {
    let mut results = games([1, 0], 7500, 0, 2500);
    results.extend(games([2, 1], 7500, 0, 2500));
    let ratings = elo(3, &results, 1);
    assert!((ratings[2].rating - 2.0 * ratings[1].rating).abs() < 1.0);
}

#[test]
fn a_perfect_score_stays_finite() {
    let ratings = elo(2, &games([1, 0], 50, 0, 0), 1);
    assert!(ratings[1].rating > 400.0 && ratings[1].high.is_finite());
}
