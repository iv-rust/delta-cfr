use crate::shared::Moves;
use KuhnAction::{Bet, Deal, Pass};
use game_core::encoder::{Encoder, Encoding, Feature};
use game_core::{Game, Hidden, Turn};

const CARDS: u8 = 3;

//
//
//
//
// Game

pub struct Kuhn;

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum KuhnAction {
    Deal(u8),
    Pass,
    Bet,
}

#[derive(Clone, Debug)]
pub struct KuhnState {
    cards: Vec<u8>,
    moves: Vec<KuhnAction>,
}

#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct KuhnInfo {
    pub card: u8,
    pub moves: Vec<KuhnAction>,
}

impl Game for Kuhn {
    type Action = KuhnAction;
    type Actions = Moves<KuhnAction>;
    type State = KuhnState;

    fn root(&self) -> KuhnState {
        KuhnState {
            cards: vec![],
            moves: vec![],
        }
    }

    fn turn(&self, state: &KuhnState) -> Turn {
        if state.cards.len() < 2 {
            return Turn::Chance;
        }
        let showdown = if state.cards[0] > state.cards[1] {
            1.0
        } else {
            -1.0
        };
        let won = match state.moves[..] {
            [Pass, Pass] => showdown,
            [Bet, Pass] => 1.0,
            [Pass, Bet, Pass] => -1.0,
            [Bet, Bet] | [Pass, Bet, Bet] => 2.0 * showdown,
            _ => return Turn::Player(state.moves.len() as u32 % 2),
        };
        Turn::Over([won, -won])
    }

    fn legal(&self, state: &KuhnState) -> Moves<KuhnAction> {
        if state.cards.len() == 2 {
            return Moves(vec![Pass, Bet]);
        }
        let left = (0..CARDS).filter(|card| !state.cards.contains(card));
        Moves(left.map(Deal).collect())
    }

    fn act(&self, state: &KuhnState, action: KuhnAction) -> KuhnState {
        let mut next = state.clone();
        match action {
            Deal(card) => next.cards.push(card),
            _ => next.moves.push(action),
        }
        next
    }
}

impl Hidden for Kuhn {
    type Info = KuhnInfo;

    fn info(&self, state: &KuhnState) -> KuhnInfo {
        KuhnInfo {
            card: state.cards[state.moves.len() % 2],
            moves: state.moves.clone(),
        }
    }
}

//
//
//
//
// Encoder

pub struct KuhnEncoder;

impl Encoder for KuhnEncoder {
    type Info = KuhnInfo;
    type Action = KuhnAction;

    fn tables(&self) -> &[u32] {
        &[CARDS as u32, 4]
    }

    fn numbers(&self) -> usize {
        2
    }

    fn actions(&self) -> usize {
        2
    }

    fn slot(&self, action: &KuhnAction) -> usize {
        (*action == Bet) as usize
    }

    fn encode(&self, info: &KuhnInfo, out: &mut Encoding) {
        let history = match info.moves[..] {
            [] => 0,
            [Pass] => 1,
            [Bet] => 2,
            _ => 3,
        };
        let facing_bet = info.moves.last() == Some(&Bet);
        out.rows.extend([
            Feature {
                table: 0,
                idx: info.card as u32,
            },
            Feature {
                table: 1,
                idx: history,
            },
        ]);
        out.numbers
            .extend([info.card * (255 / (CARDS - 1)), 255 * facing_bet as u8]);
    }
}
