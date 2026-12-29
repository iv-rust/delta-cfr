use std::hash::Hash;
pub mod batch;
pub mod encoder;
pub mod layout;
pub mod model;
pub mod options;
pub mod output;
pub mod rng;
pub type Player = u32;

pub enum Turn {
    Player(Player),
    Chance,
    Over([f32; 2]),
}

pub trait ActionSet {
    type Action;
    fn len(&self) -> usize;
    fn get(&self, index: usize) -> Self::Action;
}

pub trait Game {
    type Action: Copy + PartialEq;
    type Actions: ActionSet<Action = Self::Action>;
    type State: Clone;

    fn root(&self) -> Self::State;
    fn turn(&self, state: &Self::State) -> Turn;
    fn legal(&self, state: &Self::State) -> Self::Actions;
    fn act(&self, state: &Self::State, action: Self::Action) -> Self::State;

    // Equal keys mean a repeated position, which search and self-play score as a draw
    fn repetition_key(&self, _: &Self::State) -> Option<u128> {
        None
    }
}

pub trait Hidden: Game {
    type Info: Clone + Eq + Hash;
    fn info(&self, state: &Self::State) -> Self::Info;
}

#[cfg(test)]
#[path = "lib_test.rs"]
mod tests;
