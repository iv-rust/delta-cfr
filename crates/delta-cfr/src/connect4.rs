use crate::shared::Moves;
use game_core::encoder::{Encoder, Encoding, Feature};
use game_core::{Game, Hidden, Turn};

const COLUMNS: u32 = 7;
const ROWS: u32 = 6;
const CELLS: u32 = COLUMNS * ROWS;
// One spare bit above each column stops lines from wrapping into the next column
const STRIDE: u32 = ROWS + 1;

//
//
//
//
// Game

pub struct Connect4;

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct Board {
    pub mover: u64,
    pub other: u64,
}

impl Board {
    pub fn after(columns: &[u32]) -> Self {
        let play = |board: Self, column: &u32| {
            assert!(board.has_room(*column), "column {column} is not playable");
            board.drop(*column)
        };
        columns.iter().fold(Self::default(), play)
    }

    fn pieces(&self) -> u32 {
        (self.mover | self.other).count_ones()
    }

    fn has_room(&self, column: u32) -> bool {
        let top = 1 << (column * STRIDE + ROWS - 1);
        column < COLUMNS && (self.mover | self.other) & top == 0
    }

    fn drop(&self, column: u32) -> Self {
        let taken = self.mover | self.other;
        let bottom = 1 << (column * STRIDE);
        let column_cells = ((1 << ROWS) - 1) << (column * STRIDE);
        let cell = (taken + bottom) & column_cells & !taken;
        Self {
            mover: self.other,
            other: self.mover | cell,
        }
    }

    fn other_won(&self) -> bool {
        [1, STRIDE - 1, STRIDE, STRIDE + 1].iter().any(|shift| {
            let pairs = self.other & (self.other >> shift);
            pairs & (pairs >> (2 * shift)) != 0
        })
    }
}

impl Game for Connect4 {
    type Action = u32;
    type Actions = Moves<u32>;
    type State = Board;

    fn root(&self) -> Board {
        Board::default()
    }

    fn turn(&self, state: &Board) -> Turn {
        let mover = state.pieces() % 2;
        if state.other_won() {
            return Turn::Over(if mover == 1 { [1.0, -1.0] } else { [-1.0, 1.0] });
        }
        if state.pieces() == CELLS {
            return Turn::Over([0.0, 0.0]);
        }
        Turn::Player(mover)
    }

    fn legal(&self, state: &Board) -> Moves<u32> {
        Moves((0..COLUMNS).filter(|c| state.has_room(*c)).collect())
    }

    fn act(&self, state: &Board, action: u32) -> Board {
        state.drop(action)
    }
}

impl Hidden for Connect4 {
    type Info = Board;

    fn info(&self, state: &Board) -> Board {
        *state
    }
}

//
//
//
//
// Encoder

pub struct Connect4Encoder;

impl Encoder for Connect4Encoder {
    type Info = Board;
    type Action = u32;

    fn tables(&self) -> &[u32] {
        &[CELLS, 2 * COLUMNS * STRIDE]
    }

    fn numbers(&self) -> usize {
        0
    }

    fn actions(&self) -> usize {
        COLUMNS as usize
    }

    fn slot(&self, action: &u32) -> usize {
        *action as usize
    }

    fn encode(&self, info: &Board, out: &mut Encoding) {
        out.rows.push(Feature {
            table: 0,
            idx: info.pieces(),
        });
        for (side, pieces) in [(0, info.mover), (1, info.other)] {
            let cells = (0..COLUMNS * STRIDE).filter(|cell| pieces >> cell & 1 == 1);
            out.rows.extend(cells.map(|cell| Feature {
                table: 1,
                idx: side * COLUMNS * STRIDE + cell,
            }));
        }
    }
}
