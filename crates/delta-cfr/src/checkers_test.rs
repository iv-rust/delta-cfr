use super::*;

fn state(own: &[u8], other: &[u8], kings: &[u8]) -> CheckersState {
    let bits = |squares: &[u8]| squares.iter().fold(0, |all, square| all | bit(*square));
    CheckersState {
        own: bits(own),
        other: bits(other),
        kings: bits(kings),
        ..Checkers.root()
    }
}

fn count(state: &CheckersState, turns: u32) -> u64 {
    let moves = state.moves().into_iter();
    moves
        .map(|m| {
            let next = Checkers.act(state, m);
            let left = turns - (next.player != state.player) as u32;
            if left == 0 { 1 } else { count(&next, left) }
        })
        .sum()
}

// Published move counts for English draughts, where a multiple jump is one move
#[test]
fn move_counts_match_the_published_values() {
    let counts = [7, 49, 302, 1469, 7361, 36768, 179740, 845931];
    for (turns, expected) in (1..).zip(counts) {
        assert_eq!(count(&Checkers.root(), turns), expected, "{turns} turns");
    }
}

#[test]
fn a_multiple_jump_keeps_the_turn() {
    let start = state(&[0], &[4, 13, 31], &[]);
    let first = start.moves();
    assert_eq!(first.len(), 1, "a jump must be taken");
    let middle = Checkers.act(&start, first[0]);
    assert_eq!((middle.player, middle.jumping), (0, Some(9)));
    let end = Checkers.act(&middle, middle.moves()[0]);
    assert_eq!((end.player, end.own.count_ones()), (1, 1));
}

#[test]
fn a_man_is_crowned_and_stops() {
    let start = state(&[20], &[24, 25], &[]);
    let end = Checkers.act(&start, start.moves()[0]);
    assert_eq!((end.player, end.kings.count_ones()), (1, 1));
}

#[test]
fn a_player_without_moves_loses() {
    let blocked = state(&[], &[31], &[]);
    assert!(matches!(Checkers.turn(&blocked), Turn::Over([-1.0, 1.0])));
}

#[test]
fn quiet_king_moves_end_in_a_draw() {
    let mut position = state(&[0], &[31], &[0, 31]);
    position.quiet = DRAW_PLIES - 1;
    assert!(matches!(Checkers.turn(&position), Turn::Player(0)));
    let next = Checkers.act(&position, position.moves()[0]);
    assert!(matches!(Checkers.turn(&next), Turn::Over([0.0, 0.0])));
}
