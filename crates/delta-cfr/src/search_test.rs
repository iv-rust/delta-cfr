use super::*;
use crate::checkers::{Checkers, CheckersEncoder, CheckersMove, CheckersState};
use crate::connect4::{Board, Connect4, Connect4Encoder};
use backend_cpu::Cpu;
use game_core::layout::Shape;
use game_core::options::{OutputOptions, TrainOptions};

const OPTIONS: SearchOptions = SearchOptions {
    simulations: 400,
    exploration: 1.5,
    discount: 1.0,
};

fn untrained<E: Encoder>(encoder: &E) -> GameModel<Cpu> {
    let options = TrainOptions {
        width: 16,
        output: OutputOptions::PolicyValue { value_weight: 1.0 },
        ..Default::default()
    };
    let shape = Shape::new(&options, encoder).unwrap();
    GameModel::initial(options, shape, &()).unwrap()
}

fn chosen<G, E>(game: &G, encoder: &E, state: &G::State) -> G::Action
where
    G: Hidden<Info = <G as Game>::State>,
    E: Encoder<Info = G::Info, Action = G::Action>,
{
    let strategy = SearchStrategy {
        game,
        encoder,
        model: &untrained(encoder),
        options: OPTIONS,
    };
    let options = actions(game, state);
    let policy = strategy.policy(state, &options);
    options[policy.iter().position(|p| *p == 1.0).unwrap()]
}

#[test]
fn search_wins_and_blocks_for_both_players() {
    for (columns, best) in [
        (vec![3, 0, 3, 0, 3, 0], 3),
        (vec![6, 3, 0, 3, 1, 3, 6], 3),
        (vec![3, 0, 3, 0, 3], 3),
        (vec![0, 3, 1, 3, 6, 3], 3),
    ] {
        let board = Board::after(&columns);
        let column = chosen(&Connect4, &Connect4Encoder, &board);
        assert_eq!(column, best, "after {columns:?}");
    }
}

#[test]
fn search_keeps_the_sign_when_a_player_moves_twice() {
    let bits = |squares: &[u8]| squares.iter().fold(0u32, |all, s| all | 1 << s);
    for player in [0, 1] {
        let state = CheckersState {
            own: bits(&[1, 11]),
            other: bits(&[5, 14]),
            player,
            ..Checkers.root()
        };
        assert_eq!(actions(&Checkers, &state).len(), 2);
        let first = chosen(&Checkers, &CheckersEncoder, &state);
        let middle = Checkers.act(&state, first);
        assert_eq!((middle.player, middle.jumping), (player, Some(10)));
        let end = Checkers.act(&middle, chosen(&Checkers, &CheckersEncoder, &middle));
        let Turn::Over(payoffs) = Checkers.turn(&end) else {
            panic!("the double jump takes every piece");
        };
        assert_eq!(payoffs[player as usize], 1.0);
    }
}

#[test]
fn a_kept_tree_holds_the_same_position_and_visits() {
    let model = untrained(&Connect4Encoder);
    let mut player = SearchPlayer::new(&Connect4, &Connect4Encoder, &model, 1.5, 1.0);
    let column = player.think(Limit::Simulations(300));
    let visits = |tree: &Tree<Connect4>| tree.visits().iter().map(|(_, n)| n).sum::<u32>();
    let edges = player.tree.visits();
    let (_, chosen) = edges.iter().find(|(a, _)| *a == column).unwrap();
    player.play(column);
    // the first visit to a position expands it without visiting a move below it
    assert_eq!(visits(&player.tree), chosen - 1);
    assert!(*player.tree.state() == Board::after(&[column]));
    player.think(Limit::Simulations(100));
    assert_eq!(visits(&player.tree), chosen - 1 + 100);
}

#[test]
fn a_forced_win_is_proven() {
    let model = untrained(&Connect4Encoder);
    // both ends of the row 2-3-4 are open, so the player to move has already lost
    let lost = Board::after(&[2, 2, 3, 3, 4]);
    let mut player = SearchPlayer::new(&Connect4, &Connect4Encoder, &model, 1.5, 1.0);
    player.start(lost);
    player.think(Limit::Simulations(3000));
    assert_eq!(player.tree.nodes[0].proven, Some(1.0));
}

#[test]
fn a_repeated_position_is_a_draw() {
    let kings = CheckersState {
        own: 1 << 0,
        other: 1 << 31,
        kings: 1 << 0 | 1 << 31,
        ..Checkers.root()
    };
    let first = |state: &CheckersState| actions(&Checkers, state)[0];
    let mut tree = Tree::new(&Checkers, kings, 1.0);
    // each king steps out and back
    for _ in 0..2 {
        let out = first(tree.state());
        tree = tree.advance(out);
    }
    assert!(!tree.has_repeated());
    let start = Checkers.repetition_key(&kings);
    for _ in 0..2 {
        let is_home = |m: &CheckersMove| {
            let next = Checkers.act(tree.state(), *m);
            next.other == 1 << 31
        };
        let back = actions(&Checkers, tree.state()).into_iter().find(is_home);
        tree = tree.advance(back.unwrap());
    }
    assert_eq!(Checkers.repetition_key(tree.state()), start);
    assert!(tree.has_repeated());
}

#[test]
fn a_discount_prefers_the_sooner_win() {
    let model = untrained(&Connect4Encoder);
    let mut player = SearchPlayer::new(&Connect4, &Connect4Encoder, &model, 1.5, 0.9);
    // three in a row with one end open wins at once
    player.start(Board::after(&[3, 0, 4, 0, 5, 1]));
    let column = player.think(Limit::Simulations(400));
    assert!([2, 6].contains(&column));
    assert_eq!(player.tree.nodes[0].proven, Some(0.9));
}
