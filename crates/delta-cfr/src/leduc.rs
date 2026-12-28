use crate::shared::Moves;
use LeducAction::{Call, Deal, Fold, Raise};
use game_core::encoder::{Encoder, Encoding, Feature};
use game_core::{Game, Hidden, Turn};

const RANKS: u8 = 3;
const SUITS: u8 = 2;
const RAISE_SIZE: [u8; 2] = [2, 4];
const MAX_RAISES: usize = 2;
const MOST_PAID: u8 = 13;
const MOVES_PER_ROUND: usize = 4;

//
//
//
//
// Game

pub struct Leduc;

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum LeducAction {
    Deal(u8),
    Fold,
    Call,
    Raise,
}

#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct Betting {
    pub rounds: [Vec<LeducAction>; 2],
    pub paid: [u8; 2],
}

#[derive(Clone, Debug)]
pub struct LeducState {
    cards: Vec<u8>,
    betting: Betting,
}

#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct LeducInfo {
    pub rank: u8,
    pub board: Option<u8>,
    pub betting: Betting,
}

impl Betting {
    fn mover(&self, round: usize) -> usize {
        self.rounds[round].len() % 2
    }

    fn is_closed(&self, round: usize) -> bool {
        self.rounds[round].len() > 1 && self.rounds[round].last() == Some(&Call)
    }

    fn folder(&self) -> Option<usize> {
        let folded = |round: &Vec<LeducAction>| round.last() == Some(&Fold);
        let round = self.rounds.iter().find(|round| folded(round))?;
        Some((round.len() - 1) % 2)
    }

    fn raises(&self, round: usize) -> usize {
        self.rounds[round].iter().filter(|a| **a == Raise).count()
    }

    fn owed(&self, player: usize) -> u8 {
        self.paid[1 - player].saturating_sub(self.paid[player])
    }

    fn push(&mut self, round: usize, action: LeducAction) {
        let player = self.mover(round);
        let raise = if action == Raise {
            RAISE_SIZE[round]
        } else {
            0
        };
        if action != Fold {
            self.paid[player] += self.owed(player) + raise;
        }
        self.rounds[round].push(action);
    }
}

impl LeducState {
    fn round(&self) -> usize {
        (self.cards.len() == 3) as usize
    }

    fn rank(&self, card: usize) -> u8 {
        self.cards[card] / SUITS
    }

    fn strength(&self, player: usize) -> u8 {
        let rank = self.rank(player);
        if rank == self.rank(2) {
            rank + RANKS
        } else {
            rank
        }
    }

    fn payoffs(&self, winner: usize) -> [f32; 2] {
        let won = self.betting.paid[1 - winner] as f32;
        if winner == 0 {
            [won, -won]
        } else {
            [-won, won]
        }
    }
}

impl Game for Leduc {
    type Action = LeducAction;
    type Actions = Moves<LeducAction>;
    type State = LeducState;

    fn root(&self) -> LeducState {
        LeducState {
            cards: vec![],
            betting: Betting {
                rounds: [vec![], vec![]],
                paid: [1, 1],
            },
        }
    }

    fn turn(&self, state: &LeducState) -> Turn {
        if state.cards.len() < 2 {
            return Turn::Chance;
        }
        if let Some(folder) = state.betting.folder() {
            return Turn::Over(state.payoffs(1 - folder));
        }
        let round = state.round();
        if !state.betting.is_closed(round) {
            return Turn::Player(state.betting.mover(round) as u32);
        }
        if round == 0 {
            return Turn::Chance;
        }
        let strengths = [state.strength(0), state.strength(1)];
        if strengths[0] == strengths[1] {
            return Turn::Over([0.0, 0.0]);
        }
        Turn::Over(state.payoffs((strengths[1] > strengths[0]) as usize))
    }

    fn legal(&self, state: &LeducState) -> Moves<LeducAction> {
        let round = state.round();
        if state.cards.len() < 2 || (round == 0 && state.betting.is_closed(0)) {
            let left = (0..RANKS * SUITS).filter(|card| !state.cards.contains(card));
            return Moves(left.map(Deal).collect());
        }
        let mut moves = vec![Call];
        if state.betting.owed(state.betting.mover(round)) > 0 {
            moves.insert(0, Fold);
        }
        if state.betting.raises(round) < MAX_RAISES {
            moves.push(Raise);
        }
        Moves(moves)
    }

    fn act(&self, state: &LeducState, action: LeducAction) -> LeducState {
        let mut next = state.clone();
        match action {
            Deal(card) => next.cards.push(card),
            _ => next.betting.push(state.round(), action),
        }
        next
    }
}

impl Hidden for Leduc {
    type Info = LeducInfo;

    fn info(&self, state: &LeducState) -> LeducInfo {
        LeducInfo {
            rank: state.rank(state.betting.mover(state.round())),
            board: (state.round() == 1).then(|| state.rank(2)),
            betting: state.betting.clone(),
        }
    }
}

//
//
//
//
// Encoder

const CLUSTERS: u32 = RANKS as u32 * (RANKS as u32 + 1);
const HISTORY_ROWS: u32 = 2 * 2 * MOVES_PER_ROUND as u32;

pub struct LeducEncoder;

impl Encoder for LeducEncoder {
    type Info = LeducInfo;
    type Action = LeducAction;

    fn tables(&self) -> &[u32] {
        &[CLUSTERS, HISTORY_ROWS]
    }

    fn numbers(&self) -> usize {
        3
    }

    fn actions(&self) -> usize {
        3
    }

    fn slot(&self, action: &LeducAction) -> usize {
        match action {
            Fold => 0,
            Call => 1,
            Raise => 2,
            Deal(_) => unreachable!("chance actions have no slot"),
        }
    }

    fn encode(&self, info: &LeducInfo, out: &mut Encoding) {
        let board = info.board.map_or(0, |rank| rank as u32 + 1);
        out.rows.push(Feature {
            table: 0,
            idx: board * RANKS as u32 + info.rank as u32,
        });
        for (round, moves) in info.betting.rounds.iter().enumerate() {
            for (i, action) in moves.iter().enumerate() {
                let place = round * MOVES_PER_ROUND + i;
                out.rows.push(Feature {
                    table: 1,
                    idx: (2 * place + (*action == Raise) as usize) as u32,
                });
            }
        }
        let player = info.betting.mover(info.board.is_some() as usize);
        let strength = if info.board == Some(info.rank) {
            RANKS
        } else {
            info.rank
        };
        let scale = 255 / MOST_PAID;
        out.numbers.extend([
            strength * (255 / RANKS),
            info.betting.paid[player] * scale,
            info.betting.owed(player) * scale,
        ]);
    }
}
