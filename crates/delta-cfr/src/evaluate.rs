use crate::deep::encode;
use crate::exploit::exploitability;
use crate::shared::{Policy, actions, info_sets};
use crate::subgame::DepthLimited;
use game_core::batch::Batch;
use game_core::encoder::Encoder;
use game_core::model::{GameModel, WeightManager};
use game_core::rng::Rng;
use game_core::{Hidden, Turn};

//
//
//
//
// Strategy

pub trait Strategy<G: Hidden> {
    fn policy(&self, info: &G::Info, actions: &[G::Action]) -> Vec<f64>;
}

impl<G: Hidden> Strategy<G> for Policy<G::Info> {
    fn policy(&self, info: &G::Info, actions: &[G::Action]) -> Vec<f64> {
        let uniform = || vec![1.0 / actions.len() as f64; actions.len()];
        self.get(info).cloned().unwrap_or_else(uniform)
    }
}

pub struct NetStrategy<'a, E, W: WeightManager> {
    pub encoder: &'a E,
    pub model: GameModel<W>,
}

impl<G, E, W> Strategy<G> for NetStrategy<'_, E, W>
where
    G: Hidden,
    E: Encoder<Info = G::Info, Action = G::Action>,
    W: WeightManager,
{
    fn policy(&self, info: &G::Info, actions: &[G::Action]) -> Vec<f64> {
        let mut batch = Batch::new(self.model.shape());
        let (encoding, legal) = encode(self.encoder, info, actions);
        batch.push(&encoding, &legal);
        let slots = self.model.policies(&batch).remove(0);
        let chances = actions.iter().map(|a| slots[self.encoder.slot(a)] as f64);
        chances.collect()
    }
}

//
//
//
//
// Evaluation

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Score {
    pub mean: f64,
    pub error: f64,
}

impl Score {
    fn of(samples: &[f64]) -> Self {
        assert!(!samples.is_empty(), "nothing to evaluate");
        let count = samples.len() as f64;
        let mean = samples.iter().sum::<f64>() / count;
        let squares: f64 = samples.iter().map(|s| (s - mean).powi(2)).sum();
        let error = (squares / (count - 1.0).max(1.0) / count).sqrt();
        Self { mean, error }
    }
}

pub trait Evaluation<G: Hidden> {
    fn score(&self, game: &G, strategy: &dyn Strategy<G>) -> Score;
}

//
//
//
//
// Exploitability

pub struct Exploitability;

impl<G: Hidden> Evaluation<G> for Exploitability {
    fn score(&self, game: &G, strategy: &dyn Strategy<G>) -> Score {
        let sets = info_sets(game).into_iter();
        let policy = sets.map(|set| {
            let chances = strategy.policy(&set.info, &set.actions);
            (set.info, chances)
        });
        Score {
            mean: exploitability(game, &policy.collect()),
            error: 0.0,
        }
    }
}

//
//
//
//
// Face-off

pub struct FaceOff<'a, G: Hidden> {
    pub opponent: &'a dyn Strategy<G>,
    pub games: u32,
    pub random_moves: u32,
    pub seed: u64,
}

impl<G: Hidden> Evaluation<G> for FaceOff<'_, G> {
    fn score(&self, game: &G, strategy: &dyn Strategy<G>) -> Score {
        let mut rng = Rng::new(self.seed);
        let mut play = |i: u32| {
            let seat = i as usize % 2;
            let mut seats = [self.opponent; 2];
            seats[seat] = strategy;
            let random = Policy::new();
            let opening = [&random as &dyn Strategy<G>; 2];
            let start = play_out(game, game.root(), opening, self.random_moves, &mut rng);
            let end = play_out(game, start, seats, u32::MAX, &mut rng);
            match game.turn(&end) {
                Turn::Over(payoffs) => payoffs[seat] as f64,
                _ => unreachable!("the game has not ended"),
            }
        };
        Score::of(&(0..self.games).map(&mut play).collect::<Vec<_>>())
    }
}

fn play_out<G: Hidden>(
    game: &G,
    mut state: G::State,
    seats: [&dyn Strategy<G>; 2],
    moves: u32,
    rng: &mut Rng,
) -> G::State {
    let mut played = 0;
    loop {
        let options = actions(game, &state);
        let pick = match game.turn(&state) {
            Turn::Over(_) => return state,
            Turn::Chance => rng.below(options.len()),
            Turn::Player(_) if played == moves => return state,
            Turn::Player(mover) => {
                played += 1;
                let chances = seats[mover as usize].policy(&game.info(&state), &options);
                rng.pick(&chances.iter().map(|p| *p as f32).collect::<Vec<_>>())
            }
        };
        state = game.act(&state, options[pick]);
    }
}

//
//
//
//
// Goals

pub struct Goal<G: Hidden> {
    pub start: G::State,
    pub moves: u32,
    pub reached: fn(&G, &G::State) -> bool,
}

pub struct Goals<'a, G: Hidden> {
    pub goals: Vec<Goal<G>>,
    pub opponent: &'a dyn Strategy<G>,
    pub tries: u32,
    pub seed: u64,
}

impl<G: Hidden> Evaluation<G> for Goals<'_, G> {
    fn score(&self, game: &G, strategy: &dyn Strategy<G>) -> Score {
        let mut rng = Rng::new(self.seed);
        let mut samples = vec![];
        for goal in &self.goals {
            let Turn::Player(mover) = game.turn(&goal.start) else {
                panic!("a goal must start at a player's turn");
            };
            let mut seats = [self.opponent; 2];
            seats[mover as usize] = strategy;
            for _ in 0..self.tries {
                let end = play_out(game, goal.start.clone(), seats, goal.moves, &mut rng);
                samples.push((goal.reached)(game, &end) as u8 as f64);
            }
        }
        Score::of(&samples)
    }
}

//
//
//
//
// Subgames

pub struct Subgames<'a, G: Hidden> {
    pub starts: Vec<G::State>,
    pub depth: u32,
    pub leaf: &'a dyn Fn(&G::State) -> f32,
}

struct Undepthed<'a, G: Hidden>(&'a dyn Strategy<G>);

impl<'a, G: Hidden> Strategy<DepthLimited<'a, G>> for Undepthed<'_, G> {
    fn policy(&self, (info, _): &(G::Info, u32), actions: &[G::Action]) -> Vec<f64> {
        self.0.policy(info, actions)
    }
}

impl<G: Hidden> Evaluation<G> for Subgames<'_, G> {
    fn score(&self, game: &G, strategy: &dyn Strategy<G>) -> Score {
        let samples = self.starts.iter().map(|start| {
            let subgame = DepthLimited {
                game,
                root: start.clone(),
                depth: self.depth,
                leaf: self.leaf,
            };
            Exploitability.score(&subgame, &Undepthed(strategy)).mean
        });
        Score::of(&samples.collect::<Vec<_>>())
    }
}

//
//
//
//
// Tests

#[cfg(test)]
#[path = "evaluate_test.rs"]
mod tests;
