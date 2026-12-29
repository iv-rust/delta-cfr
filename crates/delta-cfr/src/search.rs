use crate::deep::encode;
use crate::evaluate::Strategy;
use crate::shared::actions;
use game_core::batch::Batch;
use game_core::encoder::Encoder;
use game_core::model::{GameModel, Prediction, WeightManager};
use game_core::options::ConfigError;
use game_core::rng::Rng;
use game_core::{Game, Hidden, Player, Turn};
use std::time::{Duration, Instant};
use std::{iter, mem, slice};

const NOISE: f32 = 0.25;
const PROOF_BONUS: f32 = 1000.0;

//
//
//
//
// Options

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SearchOptions {
    pub simulations: u32,
    pub exploration: f32,
    pub discount: f32,
}

impl SearchOptions {
    pub(crate) fn validate(&self) -> Result<(), ConfigError> {
        if self.simulations == 0 {
            return Err(ConfigError::Zero("simulations"));
        }
        if !(self.exploration > 0.0 && self.exploration.is_finite()) {
            return Err(ConfigError::OutOfRange("exploration"));
        }
        if !(self.discount > 0.0 && self.discount <= 1.0) {
            return Err(ConfigError::OutOfRange("discount"));
        }
        Ok(())
    }
}

//
//
//
//
// Node

struct Edge<A> {
    action: A,
    prior: f32,
    visits: u32,
    total: f32,
    child: Option<usize>,
}

struct Node<G: Game> {
    state: G::State,
    turn: Turn,
    proven: Option<f32>,
    edges: Vec<Edge<G::Action>>,
}

impl<G: Game> Node<G> {
    fn new(game: &G, state: G::State) -> Self {
        let turn = game.turn(&state);
        Self {
            proven: match turn {
                Turn::Over(payoffs) => Some(payoffs[0]),
                _ => None,
            },
            turn,
            state,
            edges: vec![],
        }
    }

    fn mover(&self) -> Player {
        let Turn::Player(mover) = self.turn else {
            unreachable!("only a player's turn has moves");
        };
        mover
    }
}

fn seen_by(player: Player, first_player_value: f32) -> f32 {
    if player == 0 {
        first_player_value
    } else {
        -first_player_value
    }
}

//
//
//
//
// Tree

pub(crate) struct Tree<'a, G: Game> {
    game: &'a G,
    nodes: Vec<Node<G>>,
    path: Vec<(usize, usize)>,
    leaf: usize,
    history: Vec<u128>,
    discount: f32,
}

impl<'a, G: Game> Tree<'a, G> {
    pub(crate) fn new(game: &'a G, state: G::State, discount: f32) -> Self {
        Self {
            nodes: vec![Node::new(game, state)],
            game,
            path: vec![],
            leaf: 0,
            history: vec![],
            discount,
        }
    }

    pub(crate) fn state(&self) -> &G::State {
        &self.nodes[0].state
    }

    pub(crate) fn visits(&self) -> Vec<(G::Action, u32)> {
        let edges = self.nodes[0].edges.iter();
        edges.map(|e| (e.action, e.visits)).collect()
    }

    pub(crate) fn best_action(&self) -> G::Action {
        let root = &self.nodes[0];
        let best = root.edges.iter().max_by(|a, b| {
            let outcomes = self.outcome(root, a).total_cmp(&self.outcome(root, b));
            outcomes.then(a.visits.cmp(&b.visits))
        });
        best.expect("no legal action").action
    }

    pub(crate) fn advance(mut self, action: G::Action) -> Self {
        self.history.extend(self.game.repetition_key(self.state()));
        let state = self.game.act(self.state(), action);
        let edge = self.nodes[0].edges.iter().find(|e| e.action == action);
        // a repetition is over inside the tree, but the real game may go on from it
        let is_kept =
            |child: &usize| !self.is_repeated(&state, &[]) && !self.nodes[*child].edges.is_empty();
        let Some(start) = edge.and_then(|e| e.child).filter(is_kept) else {
            return Self {
                nodes: vec![Node::new(self.game, state)],
                ..self
            };
        };
        let mut old: Vec<Option<Node<G>>> = self.nodes.drain(..).map(Some).collect();
        let mut keep = |index: usize| old[index].take().expect("a node has one parent");
        self.nodes.push(keep(start));
        let mut next = 0;
        while next < self.nodes.len() {
            for i in 0..self.nodes[next].edges.len() {
                if let Some(child) = self.nodes[next].edges[i].child {
                    self.nodes[next].edges[i].child = Some(self.nodes.len());
                    self.nodes.push(keep(child));
                }
            }
            next += 1;
        }
        self
    }

    pub(crate) fn has_repeated(&self) -> bool {
        self.is_repeated(self.state(), &[])
    }

    fn is_repeated(&self, state: &G::State, path: &[(usize, usize)]) -> bool {
        let Some(key) = self.game.repetition_key(state) else {
            return false;
        };
        let is_same = |(node, _): &(usize, usize)| {
            self.game.repetition_key(&self.nodes[*node].state) == Some(key)
        };
        path.iter().any(is_same) || self.history.contains(&key)
    }

    // Above 1 for a proven win of the mover, below -1 for a proven loss, sooner is further from 0
    fn outcome(&self, node: &Node<G>, edge: &Edge<G::Action>) -> f32 {
        let proven = edge.child.and_then(|child| self.nodes[child].proven);
        let value = proven.map_or(0.0, |value| seen_by(node.mover(), value));
        match value {
            0.0 => 0.0,
            value => value + value.signum(),
        }
    }

    fn best_edge(&self, node: &Node<G>, exploration: f32) -> usize {
        let visits: u32 = node.edges.iter().map(|e| e.visits).sum();
        let scale = exploration * (visits.max(1) as f32).sqrt();
        let score = |edge: &Edge<G::Action>| {
            let mean = edge.total / edge.visits.max(1) as f32;
            let proof = PROOF_BONUS * self.outcome(node, edge);
            proof + mean + scale * edge.prior / (1 + edge.visits) as f32
        };
        let scores = node.edges.iter().map(score).enumerate();
        let best = scores.max_by(|a, b| a.1.total_cmp(&b.1));
        best.expect("no legal action").0
    }

    fn descend(&mut self, exploration: f32) -> bool {
        self.path.clear();
        self.leaf = 0;
        loop {
            let node = &self.nodes[self.leaf];
            if let (Some(value), false) = (node.proven, self.path.is_empty()) {
                self.back_up(value);
                return false;
            }
            match node.turn {
                Turn::Over(_) => return false,
                Turn::Chance => panic!("search does not support chance"),
                Turn::Player(_) if node.edges.is_empty() => return true,
                Turn::Player(_) => {}
            }
            let choice = self.best_edge(node, exploration);
            self.path.push((self.leaf, choice));
            self.leaf = self.follow(self.leaf, choice);
        }
    }

    fn follow(&mut self, node: usize, choice: usize) -> usize {
        let edge = &self.nodes[node].edges[choice];
        if let Some(child) = edge.child {
            return child;
        }
        let state = self.game.act(&self.nodes[node].state, edge.action);
        let child = self.nodes.len();
        let is_repeated = self.is_repeated(&state, &self.path);
        self.nodes.push(Node::new(self.game, state));
        if is_repeated {
            self.nodes[child].turn = Turn::Over([0.0; 2]);
            self.nodes[child].proven = Some(0.0);
        }
        self.nodes[node].edges[choice].child = Some(child);
        child
    }

    fn expand<E: Encoder<Action = G::Action>>(&mut self, encoder: &E, prediction: &Prediction) {
        let node = &mut self.nodes[self.leaf];
        let options = actions(self.game, &node.state).into_iter();
        node.edges = options
            .map(|action| Edge {
                prior: prediction.policy[encoder.slot(&action)],
                action,
                visits: 0,
                total: 0.0,
                child: None,
            })
            .collect();
        let value = seen_by(node.mover(), prediction.value);
        self.back_up(value);
    }

    fn back_up(&mut self, mut first_player_value: f32) {
        for i in (0..self.path.len()).rev() {
            first_player_value *= self.discount;
            let (index, choice) = self.path[i];
            let node = &mut self.nodes[index];
            let value = seen_by(node.mover(), first_player_value);
            let edge = &mut node.edges[choice];
            edge.visits += 1;
            edge.total += value;
            if edge.child.is_some_and(|c| self.nodes[c].proven.is_some()) {
                self.nodes[index].proven = self.prove(&self.nodes[index]);
            }
        }
    }

    fn prove(&self, node: &Node<G>) -> Option<f32> {
        let mover = node.mover();
        let value = |edge: &Edge<G::Action>| {
            let proven = self.nodes[edge.child?].proven?;
            Some(seen_by(mover, proven))
        };
        let values: Vec<Option<f32>> = node.edges.iter().map(value).collect();
        let best = values.iter().flatten().copied().fold(-1.0, f32::max);
        let is_settled = best > 0.0 || values.iter().all(Option::is_some);
        is_settled.then(|| self.discount * seen_by(mover, best))
    }

    // Normalized exponentials are a flat Dirichlet sample
    fn add_noise(&mut self, rng: &mut Rng) {
        let edges = &mut self.nodes[0].edges;
        let noise: Vec<f32> = edges.iter().map(|_| -(1.0 - rng.unit()).ln()).collect();
        let total = noise.iter().sum::<f32>().max(f32::MIN_POSITIVE);
        for (edge, noise) in edges.iter_mut().zip(noise) {
            edge.prior = (1.0 - NOISE) * edge.prior + NOISE * noise / total;
        }
    }
}

//
//
//
//
// Searcher

pub(crate) struct Searcher<'a, E, W: WeightManager> {
    pub encoder: &'a E,
    pub model: &'a GameModel<W>,
    pub exploration: f32,
}

impl<E, W: WeightManager> Searcher<'_, E, W> {
    pub(crate) fn open<G>(&self, trees: &mut [Tree<G>], mut noise: Option<&mut Rng>)
    where
        G: Hidden<Info = <G as Game>::State>,
        E: Encoder<Info = G::Info, Action = G::Action>,
    {
        let is_new = |tree: &&mut Tree<G>| tree.nodes[0].edges.is_empty();
        self.visit(trees.iter_mut().filter(is_new));
        if let Some(rng) = noise.as_deref_mut() {
            trees.iter_mut().for_each(|tree| tree.add_noise(rng));
        }
    }

    pub(crate) fn visit<'t, 'g: 't, G>(&self, trees: impl Iterator<Item = &'t mut Tree<'g, G>>)
    where
        G: Hidden<Info = <G as Game>::State> + 'g,
        E: Encoder<Info = G::Info, Action = G::Action>,
    {
        let mut batch = Batch::new(self.model.shape());
        let mut waiting = vec![];
        for tree in trees {
            if tree.descend(self.exploration) {
                let state = &tree.nodes[tree.leaf].state;
                let (encoding, moves) = encode(self.encoder, state, &actions(tree.game, state));
                batch.push(&encoding, &with_value_slot(moves));
                waiting.push(tree);
            }
        }
        for (tree, prediction) in waiting.into_iter().zip(self.model.predictions(&batch)) {
            tree.expand(self.encoder, &prediction);
        }
    }
}

pub(crate) fn with_value_slot(moves: Vec<bool>) -> Vec<bool> {
    let mut legal = vec![true];
    legal.extend(moves);
    legal
}

//
//
//
//
// Search player

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Limit {
    Simulations(u32),
    Time(Duration),
}

pub struct SearchPlayer<'a, G: Game, E, W: WeightManager> {
    searcher: Searcher<'a, E, W>,
    tree: Tree<'a, G>,
}

impl<'a, G, E, W> SearchPlayer<'a, G, E, W>
where
    G: Hidden<Info = <G as Game>::State>,
    E: Encoder<Info = G::Info, Action = G::Action>,
    W: WeightManager,
{
    pub fn new(
        game: &'a G,
        encoder: &'a E,
        model: &'a GameModel<W>,
        exploration: f32,
        discount: f32,
    ) -> Self {
        Self {
            searcher: Searcher {
                encoder,
                model,
                exploration,
            },
            tree: Tree::new(game, game.root(), discount),
        }
    }

    pub fn start(&mut self, state: G::State) {
        self.tree = Tree::new(self.tree.game, state, self.tree.discount);
    }

    pub fn think(&mut self, limit: Limit) -> G::Action {
        let options = actions(self.tree.game, self.tree.state());
        if let [only] = options[..] {
            return only;
        }
        let start = Instant::now();
        self.searcher.open(slice::from_mut(&mut self.tree), None);
        let mut done = 0;
        while match limit {
            Limit::Simulations(count) => done < count,
            Limit::Time(time) => start.elapsed() < time,
        } {
            self.searcher.visit(iter::once(&mut self.tree));
            done += 1;
        }
        self.tree.best_action()
    }

    pub fn play(&mut self, action: G::Action) {
        let empty = Tree::new(
            self.tree.game,
            self.tree.state().clone(),
            self.tree.discount,
        );
        self.tree = mem::replace(&mut self.tree, empty).advance(action);
    }
}

//
//
//
//
// Search strategy

pub struct SearchStrategy<'a, G, E, W: WeightManager> {
    pub game: &'a G,
    pub encoder: &'a E,
    pub model: &'a GameModel<W>,
    pub options: SearchOptions,
}

impl<G, E, W> Strategy<G> for SearchStrategy<'_, G, E, W>
where
    G: Hidden<Info = <G as Game>::State>,
    E: Encoder<Info = G::Info, Action = G::Action>,
    W: WeightManager,
{
    fn policy(&self, info: &G::Info, actions: &[G::Action]) -> Vec<f64> {
        let (exploration, discount) = (self.options.exploration, self.options.discount);
        let mut player =
            SearchPlayer::new(self.game, self.encoder, self.model, exploration, discount);
        player.start(info.clone());
        let best = player.think(Limit::Simulations(self.options.simulations));
        actions.iter().map(|a| (*a == best) as u8 as f64).collect()
    }
}

//
//
//
//
// Tests

#[cfg(test)]
#[path = "search_test.rs"]
mod tests;
