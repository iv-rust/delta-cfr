use crate::shared::Moves;
use game_core::encoder::{Encoder, Encoding, Feature};
use game_core::{Game, Hidden, Player, Turn};

const SQUARES: u8 = 32;
const ROW: u8 = 4;
const LAST_ROW: u32 = 0xF000_0000;
const DRAW_PLIES: u8 = 80;
const DIRECTIONS: u8 = 4;
const OFF_BOARD: u8 = u8::MAX;

//
//
//
//
// Move

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct CheckersMove {
    pub from: u8,
    pub direction: u8,
}

// Squares count from the mover's side, four per row, so directions 0 and 1 are forward
const fn neighbor(square: u8, direction: u8) -> u8 {
    let (row, column) = (square / ROW, 2 * (square % ROW) + square / ROW % 2);
    // stepping off the low edge wraps to 255, which the bounds check also refuses
    let row = if direction < 2 {
        row + 1
    } else {
        row.wrapping_sub(1)
    };
    let column = if direction % 2 == 0 {
        column.wrapping_sub(1)
    } else {
        column + 1
    };
    if row < 8 && column < 8 {
        row * ROW + column / 2
    } else {
        OFF_BOARD
    }
}

const NEIGHBORS: [[u8; DIRECTIONS as usize]; SQUARES as usize] = {
    let mut table = [[OFF_BOARD; DIRECTIONS as usize]; SQUARES as usize];
    let mut i = 0;
    while i < SQUARES * DIRECTIONS {
        let (square, direction) = (i / DIRECTIONS, i % DIRECTIONS);
        table[square as usize][direction as usize] = neighbor(square, direction);
        i += 1;
    }
    table
};

fn bit(square: u8) -> u32 {
    1 << square
}

//
//
//
//
// State

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct CheckersState {
    pub own: u32,
    pub other: u32,
    pub kings: u32,
    pub player: Player,
    pub jumping: Option<u8>,
    pub quiet: u8,
}

impl CheckersState {
    fn landing(&self, from: u8, direction: u8) -> Option<u8> {
        if direction >= 2 && self.kings & bit(from) == 0 {
            return None;
        }
        let to = NEIGHBORS[from as usize][direction as usize];
        (to != OFF_BOARD).then_some(to)
    }

    fn step(&self, from: u8, direction: u8) -> Option<u8> {
        self.landing(from, direction)?;
        self.free_neighbor(from, direction)
    }

    fn free_neighbor(&self, square: u8, direction: u8) -> Option<u8> {
        let to = NEIGHBORS[square as usize][direction as usize];
        (to != OFF_BOARD && (self.own | self.other) & bit(to) == 0).then_some(to)
    }

    fn jump(&self, from: u8, direction: u8) -> Option<(u8, u8)> {
        let over = self.landing(from, direction)?;
        if self.other & bit(over) == 0 {
            return None;
        }
        let to = self.free_neighbor(over, direction)?;
        Some((over, to))
    }

    fn moves(&self) -> Vec<CheckersMove> {
        let movers = self.jumping.map_or(self.own, bit);
        let jumps = self.collect(movers, |from, direction| {
            self.jump(from, direction).is_some()
        });
        if !jumps.is_empty() || self.jumping.is_some() {
            return jumps;
        }
        self.collect(movers, |from, direction| {
            self.step(from, direction).is_some()
        })
    }

    fn collect(&self, mut movers: u32, is_legal: impl Fn(u8, u8) -> bool) -> Vec<CheckersMove> {
        let mut moves = vec![];
        while movers != 0 {
            let from = movers.trailing_zeros() as u8;
            movers &= movers - 1;
            for direction in 0..DIRECTIONS {
                if is_legal(from, direction) {
                    moves.push(CheckersMove { from, direction });
                }
            }
        }
        moves
    }

    fn place(&mut self, from: u8, to: u8) -> bool {
        let was_king = self.kings & bit(from) != 0;
        let crowned = !was_king && bit(to) & LAST_ROW != 0;
        self.own = self.own & !bit(from) | bit(to);
        self.kings &= !bit(from);
        if was_king || crowned {
            self.kings |= bit(to);
        }
        crowned
    }

    fn pass_turn(&self) -> Self {
        Self {
            own: self.other.reverse_bits(),
            other: self.own.reverse_bits(),
            kings: self.kings.reverse_bits(),
            player: 1 - self.player,
            jumping: None,
            quiet: self.quiet,
        }
    }
}

//
//
//
//
// Game

pub struct Checkers;

impl Game for Checkers {
    type Action = CheckersMove;
    type Actions = Moves<CheckersMove>;
    type State = CheckersState;

    fn root(&self) -> CheckersState {
        CheckersState {
            own: 0x0000_0FFF,
            other: 0xFFF0_0000,
            kings: 0,
            player: 0,
            jumping: None,
            quiet: 0,
        }
    }

    fn turn(&self, state: &CheckersState) -> Turn {
        if state.moves().is_empty() {
            let lost = [[-1.0, 1.0], [1.0, -1.0]];
            return Turn::Over(lost[state.player as usize]);
        }
        if state.quiet >= DRAW_PLIES {
            return Turn::Over([0.0, 0.0]);
        }
        Turn::Player(state.player)
    }

    fn legal(&self, state: &CheckersState) -> Moves<CheckersMove> {
        Moves(state.moves())
    }

    fn act(&self, state: &CheckersState, action: CheckersMove) -> CheckersState {
        let CheckersMove { from, direction } = action;
        let mut next = *state;
        if let Some((over, to)) = state.jump(from, direction) {
            next.other &= !bit(over);
            next.kings &= !bit(over);
            next.quiet = 0;
            next.jumping = Some(to);
            let crowned = next.place(from, to);
            if !crowned && !next.moves().is_empty() {
                return next;
            }
            return next.pass_turn();
        }
        let to = state.step(from, direction).expect("illegal move");
        let is_man = state.kings & bit(from) == 0;
        next.quiet = if is_man { 0 } else { state.quiet + 1 };
        next.place(from, to);
        next.pass_turn()
    }

    fn repetition_key(&self, state: &CheckersState) -> Option<u128> {
        let parts = [state.own, state.other, state.kings, state.player];
        let join = |key, part: &u32| key << 32 | *part as u128;
        (state.jumping.is_none()).then(|| parts.iter().fold(0, join))
    }
}

impl Hidden for Checkers {
    type Info = CheckersState;

    fn info(&self, state: &CheckersState) -> CheckersState {
        *state
    }
}

//
//
//
//
// Encoder

const PIECES: u32 = 24;
const PIECE_KINDS: u32 = 4;

pub struct CheckersEncoder;

impl Encoder for CheckersEncoder {
    type Info = CheckersState;
    type Action = CheckersMove;

    fn tables(&self) -> &[u32] {
        &[PIECES + 1, PIECE_KINDS * SQUARES as u32, SQUARES as u32]
    }

    fn numbers(&self) -> usize {
        5
    }

    fn actions(&self) -> usize {
        SQUARES as usize * DIRECTIONS as usize
    }

    fn slot(&self, action: &CheckersMove) -> usize {
        action.from as usize * DIRECTIONS as usize + action.direction as usize
    }

    fn encode(&self, info: &CheckersState, out: &mut Encoding) {
        let kinds = [
            info.own & !info.kings,
            info.own & info.kings,
            info.other & !info.kings,
            info.other & info.kings,
        ];
        out.rows.push(Feature {
            table: 0,
            idx: (info.own | info.other).count_ones(),
        });
        for (kind, pieces) in (0..).zip(kinds) {
            let squares = (0..SQUARES).filter(|square| pieces & bit(*square) != 0);
            out.rows.extend(squares.map(|square| Feature {
                table: 1,
                idx: kind * SQUARES as u32 + square as u32,
            }));
            out.numbers.push(pieces.count_ones() as u8 * 20);
        }
        out.rows.extend(info.jumping.map(|square| Feature {
            table: 2,
            idx: square as u32,
        }));
        out.numbers.push(info.quiet * 3);
    }
}

//
//
//
//
// Tests

#[cfg(test)]
#[path = "checkers_test.rs"]
mod tests;
