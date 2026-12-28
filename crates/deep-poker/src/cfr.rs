use crate::shared::{Policy, actions, info_sets};
use game_core::{Hidden, Player, Turn};
use std::collections::HashMap;

//
//
//
//
// Node

struct Node {
    regret: Vec<f64>,
    total: Vec<f64>,
    current: Vec<f64>,
}

impl Node {
    fn new(actions: usize) -> Self {
        Self {
            regret: vec![0.0; actions],
            total: vec![0.0; actions],
            current: vec![1.0 / actions as f64; actions],
        }
    }

    fn refresh(&mut self) {
        let positive = self.regret.iter().map(|r| r.max(0.0)).collect();
        self.current = normalized(positive);
    }
}

fn normalized(values: Vec<f64>) -> Vec<f64> {
    let total: f64 = values.iter().sum();
    if total <= 0.0 {
        return vec![1.0 / values.len() as f64; values.len()];
    }
    values.iter().map(|v| v / total).collect()
}

//
//
//
//
// Cfr

pub struct Cfr<'a, G: Hidden> {
    game: &'a G,
    nodes: HashMap<G::Info, Node>,
    pub visited: u64,
}

impl<'a, G: Hidden> Cfr<'a, G> {
    pub fn new(game: &'a G) -> Self {
        let sets = info_sets(game).into_iter();
        Self {
            game,
            nodes: sets
                .map(|set| (set.info, Node::new(set.actions.len())))
                .collect(),
            visited: 0,
        }
    }

    pub fn step(&mut self) {
        for player in [0, 1] {
            self.visit(&self.game.root(), player, 1.0, 1.0);
            self.nodes.values_mut().for_each(Node::refresh);
        }
    }

    pub fn average_policy(&self) -> Policy<G::Info> {
        let nodes = self.nodes.iter();
        nodes
            .map(|(info, node)| (info.clone(), normalized(node.total.clone())))
            .collect()
    }

    fn visit(&mut self, state: &G::State, player: Player, own: f64, others: f64) -> f64 {
        self.visited += 1;
        let mover = match self.game.turn(state) {
            Turn::Over(payoffs) => return payoffs[player as usize] as f64,
            Turn::Chance => None,
            Turn::Player(mover) => Some(mover),
        };
        let options = actions(self.game, state);
        if mover == Some(player) {
            return self.visit_own(state, &options, player, own, others);
        }
        let weights = match mover {
            None => vec![1.0 / options.len() as f64; options.len()],
            Some(_) => self.nodes[&self.game.info(state)].current.clone(),
        };
        let mut value = 0.0;
        for (action, weight) in options.into_iter().zip(weights) {
            let next = self.game.act(state, action);
            value += weight * self.visit(&next, player, own, others * weight);
        }
        value
    }

    fn visit_own(
        &mut self,
        state: &G::State,
        options: &[G::Action],
        player: Player,
        own: f64,
        others: f64,
    ) -> f64 {
        let info = self.game.info(state);
        let current = self.nodes[&info].current.clone();
        let mut values = vec![];
        for (action, chance) in options.iter().zip(&current) {
            let next = self.game.act(state, *action);
            values.push(self.visit(&next, player, own * chance, others));
        }
        let value: f64 = values.iter().zip(&current).map(|(v, p)| v * p).sum();
        let node = self.nodes.get_mut(&info).expect("known information set");
        for i in 0..values.len() {
            node.regret[i] += others * (values[i] - value);
            node.total[i] += own * current[i];
        }
        value
    }
}

//
//
//
//
// Tests

#[cfg(test)]
#[path = "cfr_test.rs"]
mod tests;
