use game_core::{ActionSet, Game, Hidden, Player, Turn};
use std::collections::{HashMap, HashSet};

pub type Policy<I> = HashMap<I, Vec<f64>>;

//
//
//
//
// Actions

pub struct Moves<A>(pub Vec<A>);

impl<A: Copy> ActionSet for Moves<A> {
    type Action = A;

    fn len(&self) -> usize {
        self.0.len()
    }

    fn get(&self, index: usize) -> A {
        self.0[index]
    }
}

pub fn actions<G: Game>(game: &G, state: &G::State) -> Vec<G::Action> {
    let legal = game.legal(state);
    (0..legal.len()).map(|i| legal.get(i)).collect()
}

//
//
//
//
// Information sets

pub struct InfoSet<G: Hidden> {
    pub info: G::Info,
    pub player: Player,
    pub actions: Vec<G::Action>,
}

pub fn info_sets<G: Hidden>(game: &G) -> Vec<InfoSet<G>> {
    let mut found = HashSet::new();
    let mut order = vec![];
    let mut open = vec![game.root()];
    while let Some(state) = open.pop() {
        let player = match game.turn(&state) {
            Turn::Over(_) => continue,
            Turn::Chance => None,
            Turn::Player(player) => Some(player),
        };
        let actions = actions(game, &state);
        open.extend(actions.iter().map(|a| game.act(&state, *a)));
        if let Some(player) = player {
            let info = game.info(&state);
            if found.insert(info.clone()) {
                order.push(InfoSet {
                    info,
                    player,
                    actions,
                });
            }
        }
    }
    order
}
