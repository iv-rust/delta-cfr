use crate::shared::{Policy, actions, info_sets};
use game_core::batch::{Batch, Example};
use game_core::encoder::{Encoder, Encoding};
use game_core::layout::Shape;
use game_core::model::{GameModel, WeightManager};
use game_core::options::{ConfigError, OutputOptions, TrainOptions};
use game_core::rng::Rng;
use game_core::{Hidden, Player, Turn};
use std::collections::HashMap;

//
//
//
//
// Options

#[derive(Clone, Debug, PartialEq)]
pub struct DeepCfrOptions {
    pub regret: TrainOptions,
    pub strategy: TrainOptions,
    pub traversals: u32,
    pub memory: usize,
    pub seed: u64,
}

impl DeepCfrOptions {
    fn validate(&self) -> Result<(), ConfigError> {
        if self.traversals == 0 {
            return Err(ConfigError::Zero("traversals"));
        }
        if self.memory == 0 {
            return Err(ConfigError::Zero("memory"));
        }
        if self.regret.output != OutputOptions::Regret {
            return Err(ConfigError::Mismatch("regret output"));
        }
        if self.strategy.output == OutputOptions::Regret {
            return Err(ConfigError::Mismatch("strategy output"));
        }
        Ok(())
    }
}

//
//
//
//
// Memory

struct Memory {
    examples: Vec<Example>,
    capacity: usize,
    seen: usize,
}

impl Memory {
    fn new(capacity: usize) -> Self {
        Self {
            examples: vec![],
            capacity,
            seen: 0,
        }
    }

    fn push(&mut self, example: Example, rng: &mut Rng) {
        self.seen += 1;
        if self.examples.len() < self.capacity {
            return self.examples.push(example);
        }
        let slot = rng.below(self.seen);
        if slot < self.capacity {
            self.examples[slot] = example;
        }
    }

    fn target_scale(&self) -> f32 {
        let squares = |e: &Example| e.targets.iter().map(|t| t * t).sum::<f32>();
        let total: f32 = self.examples.iter().map(squares).sum();
        let count = self.examples.len() * self.examples[0].targets.len();
        (total / count as f32).sqrt().max(f32::MIN_POSITIVE)
    }
}

//
//
//
//
// Regret player

struct RegretPlayer<I, W: WeightManager> {
    memory: Memory,
    model: Option<GameModel<W>>,
    policies: HashMap<I, Vec<f32>>,
}

//
//
//
//
// Deep CFR

pub struct DeepCfr<'a, G, E, W>
where
    G: Hidden,
    E: Encoder<Info = G::Info, Action = G::Action>,
    W: WeightManager,
{
    game: &'a G,
    encoder: &'a E,
    device: &'a W::Device,
    options: DeepCfrOptions,
    players: [RegretPlayer<G::Info, W>; 2],
    strategy: Memory,
    rng: Rng,
    iteration: u32,
    pub visited: u64,
}

impl<'a, G, E, W> DeepCfr<'a, G, E, W>
where
    G: Hidden,
    E: Encoder<Info = G::Info, Action = G::Action>,
    W: WeightManager,
{
    pub fn new(
        game: &'a G,
        encoder: &'a E,
        device: &'a W::Device,
        options: DeepCfrOptions,
    ) -> Result<Self, ConfigError> {
        options.validate()?;
        Shape::new(&options.regret, encoder)?;
        Shape::new(&options.strategy, encoder)?;
        let player = |_| RegretPlayer {
            memory: Memory::new(options.memory),
            model: None,
            policies: HashMap::new(),
        };
        Ok(Self {
            game,
            encoder,
            device,
            players: [0, 1].map(player),
            strategy: Memory::new(options.memory),
            rng: Rng::new(options.seed),
            iteration: 0,
            visited: 0,
            options,
        })
    }

    pub fn step(&mut self) -> Result<(), ConfigError> {
        self.iteration += 1;
        for player in [0, 1] {
            for _ in 0..self.options.traversals {
                self.visit(&self.game.root(), player);
            }
            self.learn_regrets(player)?;
        }
        Ok(())
    }

    pub fn strategy_model(&mut self) -> Result<GameModel<W>, ConfigError> {
        let seed = self.rng.next_u64();
        self.fit(&self.options.strategy, &self.strategy, 1.0, seed)
    }

    pub fn average_policy(&mut self) -> Result<Policy<G::Info>, ConfigError> {
        let model = self.strategy_model()?;
        let sets = info_sets(self.game);
        let mut batch = Batch::new(model.shape());
        for set in &sets {
            let (encoding, legal) = self.encode(&set.info, &set.actions);
            batch.push(&encoding, &legal);
        }
        let policies = model.policies(&batch).into_iter().zip(sets);
        let by_action = policies.map(|(slots, set)| {
            let chances = set.actions.iter().map(|a| slots[self.encoder.slot(a)]);
            (set.info, chances.map(f64::from).collect())
        });
        Ok(by_action.collect())
    }

    fn encode(&self, info: &G::Info, actions: &[G::Action]) -> (Encoding, Vec<bool>) {
        let mut encoding = Encoding::default();
        self.encoder.encode(info, &mut encoding);
        let mut legal = vec![false; self.encoder.actions()];
        actions
            .iter()
            .for_each(|a| legal[self.encoder.slot(a)] = true);
        (encoding, legal)
    }

    //
    //
    //
    //
    // Traversal

    fn visit(&mut self, state: &G::State, player: Player) -> f32 {
        self.visited += 1;
        let mover = match self.game.turn(state) {
            Turn::Over(payoffs) => return payoffs[player as usize],
            Turn::Chance => None,
            Turn::Player(mover) => Some(mover),
        };
        let options = actions(self.game, state);
        let Some(mover) = mover else {
            let action = options[self.rng.below(options.len())];
            return self.visit(&self.game.act(state, action), player);
        };
        let info = self.game.info(state);
        let (encoding, legal) = self.encode(&info, &options);
        let policy = self.policy(mover, info, &encoding, &legal);
        if mover == player {
            return self.visit_own(state, &options, player, encoding, legal, &policy);
        }
        let slot = self.rng.pick(&policy);
        let action = options.into_iter().find(|a| self.encoder.slot(a) == slot);
        self.remember_strategy(encoding, legal, policy);
        let next = self
            .game
            .act(state, action.expect("picked an illegal action"));
        self.visit(&next, player)
    }

    fn visit_own(
        &mut self,
        state: &G::State,
        options: &[G::Action],
        player: Player,
        encoding: Encoding,
        legal: Vec<bool>,
        policy: &[f32],
    ) -> f32 {
        let mut values = vec![0.0; policy.len()];
        for action in options {
            values[self.encoder.slot(action)] = self.visit(&self.game.act(state, *action), player);
        }
        let value: f32 = values.iter().zip(policy).map(|(v, p)| v * p).sum();
        let regret = |(v, ok): (&f32, &bool)| if *ok { v - value } else { 0.0 };
        let example = Example {
            targets: values.iter().zip(&legal).map(regret).collect(),
            encoding,
            legal,
            weight: self.iteration as f32,
        };
        let memory = &mut self.players[player as usize].memory;
        memory.push(example, &mut self.rng);
        value
    }

    fn remember_strategy(&mut self, encoding: Encoding, legal: Vec<bool>, policy: Vec<f32>) {
        let example = Example {
            encoding,
            legal,
            targets: policy,
            weight: self.iteration as f32,
        };
        self.strategy.push(example, &mut self.rng);
    }

    fn policy(
        &mut self,
        mover: Player,
        info: G::Info,
        encoding: &Encoding,
        legal: &[bool],
    ) -> Vec<f32> {
        let player = &mut self.players[mover as usize];
        if let Some(policy) = player.policies.get(&info) {
            return policy.clone();
        }
        let policy = match &player.model {
            None => {
                let share = 1.0 / legal.iter().filter(|ok| **ok).count() as f32;
                legal.iter().map(|ok| share * *ok as u8 as f32).collect()
            }
            Some(model) => {
                let mut batch = Batch::new(model.shape());
                batch.push(encoding, legal);
                model.policies(&batch).remove(0)
            }
        };
        player.policies.insert(info, policy.clone());
        policy
    }

    //
    //
    //
    //
    // Training

    fn learn_regrets(&mut self, player: Player) -> Result<(), ConfigError> {
        let seed = self.rng.next_u64();
        let memory = &self.players[player as usize].memory;
        if memory.examples.is_empty() {
            return Ok(());
        }
        let scale = 1.0 / memory.target_scale();
        let model = self.fit(&self.options.regret, memory, scale, seed)?;
        let learner = &mut self.players[player as usize];
        learner.policies.clear();
        learner.model = Some(model);
        Ok(())
    }

    fn fit(
        &self,
        options: &TrainOptions,
        memory: &Memory,
        scale: f32,
        seed: u64,
    ) -> Result<GameModel<W>, ConfigError> {
        let shape = Shape::new(options, self.encoder)?;
        let mut rng = Rng::new(seed ^ options.seed);
        let options = TrainOptions {
            seed: rng.next_u64(),
            ..options.clone()
        };
        let mut model = GameModel::initial(options.clone(), shape.clone(), self.device)?;
        for _ in 0..options.steps {
            let mut batch = Batch::new(&shape);
            for _ in 0..options.batch_size {
                batch.push_example(&memory.examples[rng.below(memory.examples.len())]);
            }
            batch.targets.iter_mut().for_each(|t| *t *= scale);
            model.train(&batch);
        }
        Ok(model)
    }
}
