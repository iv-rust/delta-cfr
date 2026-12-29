use super::*;
use crate::cfr::Cfr;
use crate::connect4::{Board, Connect4};
use crate::kuhn::Kuhn;
use crate::leduc::Leduc;
use game_core::Game;

struct Always(u32);

impl Strategy<Connect4> for Always {
    fn policy(&self, _: &Board, actions: &[u32]) -> Vec<f64> {
        actions
            .iter()
            .map(|a| (*a == self.0) as u8 as f64)
            .collect()
    }
}

fn won(game: &Connect4, state: &Board) -> bool {
    matches!(game.turn(state), Turn::Over([won, _]) if won != 0.0)
}

fn goals<'a>(opponent: &'a Policy<Board>) -> Goals<'a, Connect4> {
    Goals {
        goals: vec![Goal {
            start: Board::after(&[3, 0, 3, 0, 3, 0]),
            moves: 1,
            reached: won,
        }],
        opponent,
        tries: 7000,
        seed: 1,
    }
}

#[test]
fn connect4_has_the_known_position_counts() {
    fn count(state: &Board, depth: u32) -> u64 {
        if depth == 0 {
            return 1;
        }
        if !matches!(Connect4.turn(state), Turn::Player(_)) {
            return 0;
        }
        let next = actions(&Connect4, state).into_iter();
        next.map(|a| count(&Connect4.act(state, a), depth - 1))
            .sum()
    }
    assert_eq!(count(&Board::default(), 6), 7u64.pow(6));
    assert_eq!(count(&Board::default(), 8), 5_673_234);
}

#[test]
fn connect4_finds_lines_in_every_direction() {
    for line in [
        vec![3, 0, 3, 0, 3, 0, 3],
        vec![0, 0, 1, 1, 2, 2, 3],
        vec![0, 1, 1, 2, 2, 3, 2, 3, 3, 6, 3],
        vec![6, 5, 5, 4, 4, 3, 4, 3, 3, 0, 3],
    ] {
        let before = Board::after(&line[..line.len() - 1]);
        assert!(matches!(Connect4.turn(&before), Turn::Player(0)));
        let end = Connect4.turn(&Board::after(&line));
        assert!(matches!(end, Turn::Over([1.0, -1.0])), "{line:?}");
    }
    let wrapped = Board::after(&[0, 1, 0, 1, 0, 1, 1, 0, 0, 0]);
    assert!(matches!(Connect4.turn(&wrapped), Turn::Player(0)));
}

#[test]
fn goals_measure_how_often_the_move_is_found() {
    let uniform = Policy::new();
    let goals = goals(&uniform);
    assert_eq!(goals.score(&Connect4, &Always(3)).mean, 1.0);
    assert_eq!(goals.score(&Connect4, &Always(5)).mean, 0.0);
    let score = goals.score(&Connect4, &uniform);
    assert!((score.mean - 1.0 / 7.0).abs() < 4.0 * score.error);
}

#[test]
fn face_off_agrees_with_exact_values() {
    let mut cfr = Cfr::new(&Kuhn);
    (0..1000).for_each(|_| cfr.step());
    let solved = cfr.average_policy();
    let uniform = Policy::new();
    let face_off = |opponent| FaceOff {
        opponent,
        games: 40_000,
        random_moves: 0,
        seed: 1,
    };
    let even = face_off(&solved).score(&Kuhn, &solved);
    assert!(even.mean.abs() < 4.0 * even.error, "{even:?}");
    let ahead = face_off(&uniform).score(&Kuhn, &solved);
    assert!(ahead.mean > 4.0 * ahead.error, "{ahead:?}");
}

#[test]
fn subgames_see_a_missed_win() {
    let subgames = Subgames {
        starts: vec![Board::after(&[3, 0, 3, 0, 3, 0])],
        depth: 1,
        leaf: &|_| 0.0,
    };
    assert_eq!(subgames.score(&Connect4, &Always(3)).mean, 0.0);
    assert_eq!(subgames.score(&Connect4, &Always(5)).mean, 0.5);
}

#[test]
fn a_deep_enough_subgame_is_the_whole_game() {
    let whole = Subgames {
        starts: vec![Leduc.root()],
        depth: 8,
        leaf: &|_| panic!("reached a leaf"),
    };
    let uniform = Policy::new();
    let exact = Exploitability.score(&Leduc, &uniform).mean;
    assert!((whole.score(&Leduc, &uniform).mean - exact).abs() < 1e-9);
}
