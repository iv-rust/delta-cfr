use crate::deep::encode;
use crate::evaluate::{Evaluation, Score};
use crate::search::{SearchOptions, SearchStrategy, Searcher, Tree, with_value_slot};
use crate::shared::actions;
use game_core::batch::{Batch, Example};
use game_core::encoder::Encoder;
use game_core::layout::Shape;
use game_core::model::{GameModel, WeightManager};
use game_core::options::{ConfigError, OutputOptions, TrainOptions};
use game_core::rng::Rng;
use game_core::{Game, Hidden, Player, Turn};
use rayon::prelude::*;
use std::collections::VecDeque;

//
//
//
//
// Options

#[derive(Clone, Debug, PartialEq)]
pub struct SelfPlayOptions {
    pub network: TrainOptions,
    pub search: SearchOptions,
    pub games: u32,
    pub workers: u32,
    pub random_moves: u32,
    pub sampled_moves: u32,
    pub steps: u32,
    pub memory: usize,
    pub seed: u64,
}

impl SelfPlayOptions {
    fn validate(&self) -> Result<(), ConfigError> {
        if self.games == 0 {
            return Err(ConfigError::Zero("games"));
        }
        if self.workers == 0 {
            return Err(ConfigError::Zero("workers"));
        }
        if self.steps == 0 {
            return Err(ConfigError::Zero("steps"));
        }
        if self.memory == 0 {
            return Err(ConfigError::Zero("memory"));
        }
        if !matches!(self.network.output, OutputOptions::PolicyValue { .. }) {
            return Err(ConfigError::Mismatch("network output"));
        }
        self.search.validate()
    }
}

//
//
//
//
// Match

struct Match<'a, G: Game> {
    tree: Tree<'a, G>,
    turn: u32,
    examples: Vec<(Player, u32, Example)>,
}

impl<G: Game> Match<'_, G> {
    fn finish(self, payoffs: [f32; 2], discount: f32) -> impl Iterator<Item = Example> {
        let last = self.turn;
        let examples = self.examples.into_iter();
        examples.map(move |(mover, turn, mut example)| {
            let distance = discount.powi((last - turn) as i32);
            example.targets[0] = distance * payoffs[mover as usize];
            example
        })
    }
}

//
//
//
//
// Worker

struct Worker<'a, G, E, W: WeightManager> {
    game: &'a G,
    searcher: Searcher<'a, E, W>,
    options: &'a SelfPlayOptions,
    rng: Rng,
    finished: Vec<Example>,
}

impl<'a, G, E, W> Worker<'a, G, E, W>
where
    G: Hidden<Info = <G as Game>::State>,
    E: Encoder<Info = G::Info, Action = G::Action>,
    W: WeightManager,
{
    fn play(mut self, games: u32) -> Vec<Example> {
        let mut matches: Vec<_> = (0..games).map(|_| self.start()).collect();
        while !matches.is_empty() {
            matches = matches
                .into_iter()
                .filter_map(|played| self.skip_forced(played))
                .collect();
            let (mut trees, rest): (Vec<_>, Vec<_>) = matches
                .into_iter()
                .map(|m| (m.tree, (m.turn, m.examples)))
                .unzip();
            self.searcher.open(&mut trees, Some(&mut self.rng));
            for _ in 0..self.options.search.simulations {
                self.searcher.visit(trees.iter_mut());
            }
            let searched = trees.into_iter().zip(rest);
            matches = searched
                .map(|(tree, (turn, examples))| {
                    self.advance(Match {
                        tree,
                        turn,
                        examples,
                    })
                })
                .collect();
        }
        self.finished
    }

    fn start(&mut self) -> Match<'a, G> {
        let mut state = self.game.root();
        for _ in 0..self.rng.below(self.options.random_moves as usize + 1) {
            let options = actions(self.game, &state);
            let next = self
                .game
                .act(&state, options[self.rng.below(options.len())]);
            if let Turn::Over(_) = self.game.turn(&next) {
                break;
            }
            state = next;
        }
        Match {
            tree: Tree::new(self.game, state, self.options.search.discount),
            turn: 0,
            examples: vec![],
        }
    }

    fn skip_forced(&mut self, mut played: Match<'a, G>) -> Option<Match<'a, G>> {
        loop {
            let result = match self.game.turn(played.tree.state()) {
                Turn::Over(payoffs) => Some(payoffs),
                _ => played.tree.has_repeated().then_some([0.0; 2]),
            };
            if let Some(payoffs) = result {
                let discount = self.options.search.discount;
                self.finished.extend(played.finish(payoffs, discount));
                return None;
            }
            let options = actions(self.game, played.tree.state());
            let [only] = options[..] else {
                return Some(played);
            };
            played.tree = played.tree.advance(only);
            played.turn += 1;
        }
    }

    fn advance(&mut self, mut played: Match<'a, G>) -> Match<'a, G> {
        let state = played.tree.state();
        let Turn::Player(mover) = self.game.turn(state) else {
            unreachable!("finished matches are removed first");
        };
        let visits = played.tree.visits();
        let options: Vec<G::Action> = visits.iter().map(|(action, _)| *action).collect();
        let total: u32 = visits.iter().map(|(_, count)| count).sum();
        let shares: Vec<f32> = visits
            .iter()
            .map(|(_, count)| *count as f32 / total as f32)
            .collect();
        let encoder = self.searcher.encoder;
        let (encoding, moves) = encode(encoder, state, &options);
        let mut targets = vec![0.0; 1 + moves.len()];
        for (action, share) in options.iter().zip(&shares) {
            targets[1 + encoder.slot(action)] = *share;
        }
        let example = Example {
            encoding,
            legal: with_value_slot(moves),
            targets,
            weight: 1.0,
        };
        played.examples.push((mover, played.turn, example));
        let action = if played.turn < self.options.sampled_moves {
            options[self.rng.pick(&shares)]
        } else {
            played.tree.best_action()
        };
        played.tree = played.tree.advance(action);
        played.turn += 1;
        played
    }
}

//
//
//
//
// Self-play

pub struct SelfPlay<'a, G, E, W: WeightManager> {
    game: &'a G,
    encoder: &'a E,
    options: SelfPlayOptions,
    model: GameModel<W>,
    memory: VecDeque<Example>,
    rng: Rng,
}

impl<'a, G, E, W> SelfPlay<'a, G, E, W>
where
    G: Hidden<Info = <G as Game>::State> + Sync,
    E: Encoder<Info = G::Info, Action = G::Action> + Sync,
    W: WeightManager + Sync,
{
    pub fn new(
        game: &'a G,
        encoder: &'a E,
        device: &'a W::Device,
        options: SelfPlayOptions,
    ) -> Result<Self, ConfigError> {
        options.validate()?;
        let shape = Shape::new(&options.network, encoder)?;
        Ok(Self {
            game,
            encoder,
            model: GameModel::initial(options.network.clone(), shape, device)?,
            memory: VecDeque::new(),
            rng: Rng::new(options.seed),
            options,
        })
    }

    pub fn step(&mut self) {
        self.play();
        self.learn();
    }

    pub fn model(&self) -> &GameModel<W> {
        &self.model
    }

    pub fn strategy(&self) -> SearchStrategy<'_, G, E, W> {
        SearchStrategy {
            game: self.game,
            encoder: self.encoder,
            model: &self.model,
            options: self.options.search,
        }
    }

    pub fn evaluate(&self, evaluation: &dyn Evaluation<G>) -> Score {
        evaluation.score(self.game, &self.strategy())
    }

    fn play(&mut self) {
        let workers = self.options.workers;
        let share = |i: u32| (self.options.games + i) / workers;
        let jobs: Vec<(u32, Rng)> = (0..workers)
            .map(|i| (share(i), Rng::new(self.rng.next_u64())))
            .collect();
        let finished: Vec<Vec<Example>> = jobs
            .into_par_iter()
            .map(|(games, rng)| self.worker(rng).play(games))
            .collect();
        self.memory.extend(finished.into_iter().flatten());
        let excess = self.memory.len().saturating_sub(self.options.memory);
        self.memory.drain(..excess);
    }

    fn worker(&self, rng: Rng) -> Worker<'_, G, E, W> {
        Worker {
            game: self.game,
            searcher: Searcher {
                encoder: self.encoder,
                model: &self.model,
                exploration: self.options.search.exploration,
            },
            options: &self.options,
            rng,
            finished: vec![],
        }
    }

    fn learn(&mut self) {
        let shape = self.model.shape().clone();
        for _ in 0..self.options.steps {
            let mut batch = Batch::new(&shape);
            for _ in 0..self.options.network.batch_size {
                batch.push_example(&self.memory[self.rng.below(self.memory.len())]);
            }
            self.model.train(&batch);
        }
    }
}
