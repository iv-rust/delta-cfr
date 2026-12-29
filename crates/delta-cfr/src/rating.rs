use game_core::rng::Rng;

const ROUNDS: u32 = 2000;
const RESAMPLES: usize = 200;
const PRIOR_GAMES: f64 = 1.0;
const ELO_PER_NAT: f64 = 400.0 / std::f64::consts::LN_10;

//
//
//
//
// Elo

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sample {
    pub players: [usize; 2],
    pub games: f64,
    pub points: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Elo {
    pub rating: f64,
    pub low: f64,
    pub high: f64,
}

// Player 0 is fixed at zero. The range covers 95% of ratings refitted on resampled results
pub fn elo(players: usize, samples: &[Sample], seed: u64) -> Vec<Elo> {
    let ratings = fit(players, samples);
    let mut rng = Rng::new(seed);
    let mut spread = vec![vec![]; players];
    for _ in 0..RESAMPLES {
        let pick = |_| samples[rng.below(samples.len())];
        let resampled: Vec<Sample> = samples.iter().map(pick).collect();
        let refitted = fit(players, &resampled);
        spread
            .iter_mut()
            .zip(refitted)
            .for_each(|(all, one)| all.push(one));
    }
    let range = |(rating, mut all): (f64, Vec<f64>)| {
        all.sort_by(f64::total_cmp);
        Elo {
            rating,
            low: all[RESAMPLES / 40],
            high: all[RESAMPLES - 1 - RESAMPLES / 40],
        }
    };
    ratings.into_iter().zip(spread).map(range).collect()
}

//
//
//
//
// Fit

// Bradley-Terry by minorization-maximization, Hunter 2004. A draw is half a point
fn fit(players: usize, samples: &[Sample]) -> Vec<f64> {
    let mut points = vec![vec![0.0; players]; players];
    for sample in samples {
        let [a, b] = sample.players;
        points[a][b] += sample.points;
        points[b][a] += sample.games - sample.points;
    }
    // one drawn game per pair that met keeps a perfect score finite
    for a in 0..players {
        for b in 0..a {
            if points[a][b] + points[b][a] > 0.0 {
                points[a][b] += PRIOR_GAMES / 2.0;
                points[b][a] += PRIOR_GAMES / 2.0;
            }
        }
    }
    let mut strength = vec![1.0; players];
    for _ in 0..ROUNDS {
        for a in 0..players {
            let won: f64 = points[a].iter().sum();
            let expected = |b: usize| (points[a][b] + points[b][a]) / (strength[a] + strength[b]);
            let total: f64 = (0..players).filter(|b| *b != a).map(expected).sum();
            if total > 0.0 {
                strength[a] = won / total;
            }
        }
    }
    let rating = |s: &f64| ELO_PER_NAT * (s / strength[0]).ln();
    strength.iter().map(rating).collect()
}

//
//
//
//
// Tests

#[cfg(test)]
#[path = "rating_test.rs"]
mod tests;
