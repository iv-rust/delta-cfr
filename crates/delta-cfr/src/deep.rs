use crate::evaluate::{Evaluation, NetStrategy, Score};
use crate::shared::{Policy, actions, info_sets};
use game_core::batch::{Batch, Example};
use game_core::encoder::{Encoder, Encoding};
use game_core::layout::Shape;
use game_core::model::{GameModel, WeightManager};
use game_core::options::{ConfigError, OutputOptions, TrainOptions};
use game_core::rng::Rng;
use game_core::{Hidden, Player, Turn};
use std::collections::HashMap;

const EXPLORE: f32 = 0.25;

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
    pub depth: Option<u32>,
    pub memory: usize,
    pub seed: u64,
}

impl DeepCfrOptions {
    fn validate(&self) -> Result<(), ConfigError> {
        if self.traversals == 0 {
            return Err(ConfigError::Zero("traversals"));
        }
        if self.depth == Some(0) {
            return Err(ConfigError::Zero("depth"));
        }
        if self.memory == 0 {
            return Err(ConfigError::Zero("memory"));
        }
        if self.regret.output != OutputOptions::Regret {
            return Err(ConfigError::Mismatch("regret output"));
        }
        if !matches!(self.strategy.output, OutputOptions::Softmax { .. }) {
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
// Decision

struct Decision<A> {
    options: Vec<A>,
    encoding: Encoding,
    legal: Vec<bool>,
    policy: Vec<f32>,
}

pub(crate) fn encode<E: Encoder>(
    encoder: &E,
    info: &E::Info,
    actions: &[E::Action],
) -> (Encoding, Vec<bool>) {
    let mut encoding = Encoding::default();
    encoder.encode(info, &mut encoding);
    let mut legal = vec![false; encoder.actions()];
    actions.iter().for_each(|a| legal[encoder.slot(a)] = true);
    (encoding, legal)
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
    leaf: Option<&'a dyn Fn(&G::State) -> f32>,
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
            leaf: None,
            options,
        })
    }

    pub fn with_leaf(mut self, leaf: &'a dyn Fn(&G::State) -> f32) -> Self {
        self.leaf = Some(leaf);
        self
    }

    pub fn step(&mut self) -> Result<(), ConfigError> {
        self.iteration += 1;
        for player in [0, 1] {
            for _ in 0..self.options.traversals {
                match self.options.depth {
                    None => {
                        self.visit(&self.game.root(), player, u32::MAX);
                    }
                    Some(depth) => {
                        if let Some(start) = self.walk(player) {
                            self.visit(&start, player, depth);
                        }
                    }
                }
            }
            self.learn_regrets(player)?;
        }
        Ok(())
    }

    pub fn strategy_model(&mut self) -> Result<GameModel<W>, ConfigError> {
        let seed = self.rng.next_u64();
        self.fit(&self.options.strategy, &self.strategy, 1.0, seed)
    }

    pub fn evaluate(&mut self, evaluation: &dyn Evaluation<G>) -> Result<Score, ConfigError> {
        let strategy = NetStrategy {
            encoder: self.encoder,
            model: self.strategy_model()?,
        };
        Ok(evaluation.score(self.game, &strategy))
    }

    pub fn average_policy(&mut self) -> Result<Policy<G::Info>, ConfigError> {
        let model = self.strategy_model()?;
        let sets = info_sets(self.game);
        let mut batch = Batch::new(model.shape());
        for set in &sets {
            let (encoding, legal) = encode(self.encoder, &set.info, &set.actions);
            batch.push(&encoding, &legal);
        }
        let policies = model.policies(&batch).into_iter().zip(sets);
        let by_action = policies.map(|(slots, set)| {
            let chances = set.actions.iter().map(|a| slots[self.encoder.slot(a)]);
            (set.info, chances.map(f64::from).collect())
        });
        Ok(by_action.collect())
    }

    //
    //
    //
    //
    // Traversal

    fn visit(&mut self, state: &G::State, player: Player, depth: u32) -> f32 {
        self.visited += 1;
        let mover = match self.game.turn(state) {
            Turn::Over(payoffs) => return payoffs[player as usize],
            Turn::Chance => {
                let next = self.chance(state);
                return self.visit(&next, player, depth);
            }
            Turn::Player(mover) => mover,
        };
        if mover == player && depth == 0 {
            return self.leaf_value(state, player);
        }
        let decision = self.decide(state, mover);
        if mover == player {
            return self.visit_own(state, decision, player, depth - 1);
        }
        let next = self.sample(state, &decision);
        self.remember_strategy(decision);
        self.visit(&next, player, depth)
    }

    fn visit_own(
        &mut self,
        state: &G::State,
        decision: Decision<G::Action>,
        player: Player,
        depth: u32,
    ) -> f32 {
        let policy = &decision.policy;
        let mut values = vec![0.0; policy.len()];
        for action in &decision.options {
            let next = self.game.act(state, *action);
            values[self.encoder.slot(action)] = self.visit(&next, player, depth);
        }
        let value: f32 = values.iter().zip(policy).map(|(v, p)| v * p).sum();
        let regret = |(v, ok): (&f32, &bool)| if *ok { v - value } else { 0.0 };
        let example = Example {
            targets: values.iter().zip(&decision.legal).map(regret).collect(),
            encoding: decision.encoding,
            legal: decision.legal,
            weight: self.iteration as f32,
        };
        let memory = &mut self.players[player as usize].memory;
        memory.push(example, &mut self.rng);
        value
    }

    fn walk(&mut self, player: Player) -> Option<G::State> {
        let mut state = self.game.root();
        let mut start = None;
        let mut seen = 0;
        loop {
            self.visited += 1;
            state = match self.game.turn(&state) {
                Turn::Over(_) => return start,
                Turn::Chance => self.chance(&state),
                Turn::Player(mover) if mover == player => {
                    seen += 1;
                    if self.rng.below(seen) == 0 {
                        start = Some(state.clone());
                    }
                    if self.rng.unit() < EXPLORE {
                        self.chance(&state)
                    } else {
                        let decision = self.decide(&state, mover);
                        self.sample(&state, &decision)
                    }
                }
                Turn::Player(mover) => {
                    let decision = self.decide(&state, mover);
                    let next = self.sample(&state, &decision);
                    self.remember_strategy(decision);
                    next
                }
            };
        }
    }

    fn leaf_value(&mut self, state: &G::State, player: Player) -> f32 {
        if let Some(leaf) = self.leaf {
            let value = leaf(state);
            return if player == 0 { value } else { -value };
        }
        let mut state = state.clone();
        loop {
            self.visited += 1;
            state = match self.game.turn(&state) {
                Turn::Over(payoffs) => return payoffs[player as usize],
                Turn::Chance => self.chance(&state),
                Turn::Player(mover) => {
                    let decision = self.decide(&state, mover);
                    self.sample(&state, &decision)
                }
            };
        }
    }

    fn chance(&mut self, state: &G::State) -> G::State {
        let options = actions(self.game, state);
        self.game.act(state, options[self.rng.below(options.len())])
    }

    fn sample(&mut self, state: &G::State, decision: &Decision<G::Action>) -> G::State {
        let slot = self.rng.pick(&decision.policy);
        let mut options = decision.options.iter();
        let action = options.find(|a| self.encoder.slot(a) == slot);
        self.game
            .act(state, *action.expect("picked an illegal action"))
    }

    fn decide(&mut self, state: &G::State, mover: Player) -> Decision<G::Action> {
        let info = self.game.info(state);
        let options = actions(self.game, state);
        let (encoding, legal) = encode(self.encoder, &info, &options);
        Decision {
            policy: self.policy(mover, info, &encoding, &legal),
            options,
            encoding,
            legal,
        }
    }

    fn remember_strategy(&mut self, decision: Decision<G::Action>) {
        let example = Example {
            encoding: decision.encoding,
            legal: decision.legal,
            targets: decision.policy,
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
