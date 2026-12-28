use super::*;
use std::collections::HashMap;

//
//
//
//
// Helpers

const FIRST: Player = 0;
const SECOND: Player = 1;

struct Moves<A>(Vec<A>);

impl<A: Copy> ActionSet for Moves<A> {
    type Action = A;

    fn len(&self) -> usize {
        self.0.len()
    }

    fn get(&self, index: usize) -> A {
        self.0[index]
    }
}

fn mover(turns_taken: usize) -> Player {
    if turns_taken % 2 == 0 { FIRST } else { SECOND }
}

fn actions<G: Game>(game: &G, state: &G::State) -> Vec<G::Action> {
    let legal = game.legal(state);
    (0..legal.len()).map(|i| legal.get(i)).collect()
}

fn play<G: Game>(game: &G, moves: &[G::Action]) -> G::State {
    moves
        .iter()
        .fold(game.root(), |state, action| game.act(&state, *action))
}

fn payoffs<G: Game>(game: &G, moves: &[G::Action]) -> [f32; 2] {
    match game.turn(&play(game, moves)) {
        Turn::Over(payoffs) => payoffs,
        _ => panic!("the game is not over"),
    }
}

fn random_value<G: Game>(game: &G, state: &G::State) -> f32 {
    if let Turn::Over(payoffs) = game.turn(state) {
        return payoffs[0];
    }
    let options = actions(game, state);
    let share = 1.0 / options.len() as f32;
    options
        .into_iter()
        .map(|a| share * random_value(game, &game.act(state, a)))
        .sum()
}

fn best_value<G: Game>(game: &G, state: &G::State) -> f32 {
    let values = |pick: fn(f32, f32) -> f32| {
        let options = actions(game, state).into_iter();
        options
            .map(|a| best_value(game, &game.act(state, a)))
            .reduce(pick)
            .unwrap()
    };
    match game.turn(state) {
        Turn::Over(payoffs) => payoffs[0],
        Turn::Player(FIRST) => values(f32::max),
        Turn::Player(_) => values(f32::min),
        Turn::Chance => panic!("best_value only supports games without chance"),
    }
}

//
//
//
//
// Tree check

struct TreeCheck<'a, G> {
    game: &'a G,
    endings: usize,
}

impl<'a, G: Game> TreeCheck<'a, G> {
    fn endings(game: &'a G) -> usize {
        let mut check = Self { game, endings: 0 };
        check.visit(&game.root());
        check.endings
    }

    fn visit(&mut self, state: &G::State) {
        if let Turn::Over(payoffs) = self.game.turn(state) {
            return self.finish(payoffs);
        }
        let options = actions(self.game, state);
        self.require_usable(&options);
        for action in options {
            self.visit(&self.game.act(state, action));
        }
    }

    fn finish(&mut self, payoffs: [f32; 2]) {
        assert_eq!(payoffs[0] + payoffs[1], 0.0, "payoffs are not zero-sum");
        self.endings += 1;
    }

    fn require_usable(&self, options: &[G::Action]) {
        assert!(
            !options.is_empty(),
            "an unfinished state has no legal actions"
        );
        for (i, action) in options.iter().enumerate() {
            assert!(
                !options[..i].contains(action),
                "a legal action is listed twice"
            );
        }
    }
}

//
//
//
//
// Info check

struct InfoCheck<'a, G: Hidden> {
    game: &'a G,
    seen: HashMap<G::Info, (Player, Vec<G::Action>)>,
}

impl<'a, G: Hidden> InfoCheck<'a, G> {
    fn distinct(game: &'a G) -> usize {
        let mut check = Self {
            game,
            seen: HashMap::new(),
        };
        check.visit(&game.root());
        check.seen.len()
    }

    fn visit(&mut self, state: &G::State) {
        match self.game.turn(state) {
            Turn::Over(_) => return,
            Turn::Player(player) => self.compare(state, player),
            Turn::Chance => {}
        }
        for action in actions(self.game, state) {
            self.visit(&self.game.act(state, action));
        }
    }

    fn compare(&mut self, state: &G::State, player: Player) {
        let options = actions(self.game, state);
        let entry = self.seen.entry(self.game.info(state));
        let (owner, known) = entry.or_insert_with(|| (player, options.clone()));
        assert!(*owner == player, "two players share the same info");
        assert!(*known == options, "legal actions reveal hidden state");
    }
}

//
//
//
//
// Tic-tac-toe

const LINES: [[usize; 3]; 8] = [
    [0, 1, 2],
    [3, 4, 5],
    [6, 7, 8],
    [0, 3, 6],
    [1, 4, 7],
    [2, 5, 8],
    [0, 4, 8],
    [2, 4, 6],
];

struct TicTacToe;

#[derive(Clone, PartialEq, Debug)]
struct Board {
    cells: [Option<Player>; 9],
    played: usize,
}

impl Board {
    fn winner(&self) -> Option<Player> {
        LINES.iter().find_map(|line| {
            let owner = self.cells[line[0]]?;
            line.iter()
                .all(|i| self.cells[*i] == Some(owner))
                .then_some(owner)
        })
    }
}

impl Game for TicTacToe {
    type Action = usize;
    type Actions = Moves<usize>;
    type State = Board;

    fn root(&self) -> Board {
        Board {
            cells: [None; 9],
            played: 0,
        }
    }

    fn turn(&self, state: &Board) -> Turn {
        match state.winner() {
            Some(FIRST) => Turn::Over([1.0, -1.0]),
            Some(_) => Turn::Over([-1.0, 1.0]),
            None if state.played == 9 => Turn::Over([0.0, 0.0]),
            None => Turn::Player(mover(state.played)),
        }
    }

    fn legal(&self, state: &Board) -> Moves<usize> {
        Moves((0..9).filter(|i| state.cells[*i].is_none()).collect())
    }

    fn act(&self, state: &Board, action: usize) -> Board {
        let mut next = state.clone();
        next.cells[action] = Some(mover(state.played));
        next.played += 1;
        next
    }
}

#[test]
fn tic_tac_toe_has_every_known_ending() {
    assert_eq!(TreeCheck::endings(&TicTacToe), 255_168);
}

#[test]
fn tic_tac_toe_is_a_draw_with_best_play() {
    assert_eq!(best_value(&TicTacToe, &TicTacToe.root()), 0.0);
}

#[test]
fn tic_tac_toe_ends_on_a_completed_line() {
    assert_eq!(payoffs(&TicTacToe, &[0, 3, 1, 4, 2]), [1.0, -1.0]);
    assert_eq!(payoffs(&TicTacToe, &[0, 3, 1, 4, 8, 5]), [-1.0, 1.0]);
}

#[test]
fn tic_tac_toe_removes_taken_cells() {
    let state = play(&TicTacToe, &[4, 0]);
    assert_eq!(actions(&TicTacToe, &state), [1, 2, 3, 5, 6, 7, 8]);
}

#[test]
fn tic_tac_toe_act_keeps_the_old_state() {
    let before = play(&TicTacToe, &[4]);
    let copy = before.clone();
    let after = TicTacToe.act(&before, 0);
    assert_eq!(before, copy);
    assert_ne!(before, after);
}

//
//
//
//
// Rock paper scissors

struct RockPaperScissors;

#[derive(Clone, Copy, PartialEq, Debug)]
enum Throw {
    Rock,
    Paper,
    Scissors,
}

impl Throw {
    fn beats(self, other: Throw) -> bool {
        use Throw::{Paper, Rock, Scissors};
        matches!(
            (self, other),
            (Rock, Scissors) | (Paper, Rock) | (Scissors, Paper)
        )
    }
}

impl Game for RockPaperScissors {
    type Action = Throw;
    type Actions = Moves<Throw>;
    type State = Vec<Throw>;

    fn root(&self) -> Vec<Throw> {
        vec![]
    }

    fn turn(&self, state: &Vec<Throw>) -> Turn {
        match state[..] {
            [a, b] if a.beats(b) => Turn::Over([1.0, -1.0]),
            [a, b] if b.beats(a) => Turn::Over([-1.0, 1.0]),
            [_, _] => Turn::Over([0.0, 0.0]),
            _ => Turn::Player(mover(state.len())),
        }
    }

    fn legal(&self, _: &Vec<Throw>) -> Moves<Throw> {
        Moves(vec![Throw::Rock, Throw::Paper, Throw::Scissors])
    }

    fn act(&self, state: &Vec<Throw>, action: Throw) -> Vec<Throw> {
        let mut next = state.clone();
        next.push(action);
        next
    }
}

impl Hidden for RockPaperScissors {
    type Info = usize;

    fn info(&self, state: &Vec<Throw>) -> usize {
        state.len()
    }
}

#[test]
fn rock_paper_scissors_has_one_info_per_player() {
    assert_eq!(TreeCheck::endings(&RockPaperScissors), 9);
    assert_eq!(InfoCheck::distinct(&RockPaperScissors), 2);
}

#[test]
fn rock_paper_scissors_pays_the_winner() {
    use Throw::{Paper, Rock, Scissors};
    assert_eq!(payoffs(&RockPaperScissors, &[Rock, Scissors]), [1.0, -1.0]);
    assert_eq!(payoffs(&RockPaperScissors, &[Rock, Paper]), [-1.0, 1.0]);
    assert_eq!(payoffs(&RockPaperScissors, &[Paper, Paper]), [0.0, 0.0]);
}

#[test]
fn rock_paper_scissors_hides_the_first_throw() {
    let rock = play(&RockPaperScissors, &[Throw::Rock]);
    let paper = play(&RockPaperScissors, &[Throw::Paper]);
    assert_ne!(rock, paper);
    assert_eq!(
        RockPaperScissors.info(&rock),
        RockPaperScissors.info(&paper)
    );
}

//
//
//
//
// Kuhn poker

const JACK: u8 = 0;
const QUEEN: u8 = 1;
const KING: u8 = 2;

struct Kuhn;

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
enum KuhnAction {
    Deal(u8),
    Pass,
    Bet,
}

use KuhnAction::{Bet, Deal, Pass};

#[derive(Clone)]
struct Hand {
    cards: Vec<u8>,
    moves: Vec<KuhnAction>,
}

impl Game for Kuhn {
    type Action = KuhnAction;
    type Actions = Moves<KuhnAction>;
    type State = Hand;

    fn root(&self) -> Hand {
        Hand {
            cards: vec![],
            moves: vec![],
        }
    }

    fn turn(&self, state: &Hand) -> Turn {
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
            _ => return Turn::Player(mover(state.moves.len())),
        };
        Turn::Over([won, -won])
    }

    fn legal(&self, state: &Hand) -> Moves<KuhnAction> {
        if state.cards.len() < 2 {
            let deck = [JACK, QUEEN, KING].into_iter();
            return Moves(
                deck.filter(|c| !state.cards.contains(c))
                    .map(Deal)
                    .collect(),
            );
        }
        Moves(vec![Pass, Bet])
    }

    fn act(&self, state: &Hand, action: KuhnAction) -> Hand {
        let mut next = state.clone();
        match action {
            Deal(card) => next.cards.push(card),
            _ => next.moves.push(action),
        }
        next
    }
}

impl Hidden for Kuhn {
    type Info = (u8, Vec<KuhnAction>);

    fn info(&self, state: &Hand) -> Self::Info {
        (state.cards[state.moves.len() % 2], state.moves.clone())
    }
}

#[test]
fn kuhn_has_the_known_tree_size() {
    assert_eq!(TreeCheck::endings(&Kuhn), 30);
    assert_eq!(InfoCheck::distinct(&Kuhn), 12);
}

#[test]
fn kuhn_deals_two_different_cards() {
    assert!(matches!(Kuhn.turn(&Kuhn.root()), Turn::Chance));
    let state = play(&Kuhn, &[Deal(QUEEN)]);
    assert_eq!(actions(&Kuhn, &state), [Deal(JACK), Deal(KING)]);
}

#[test]
fn kuhn_pays_folds_and_showdowns() {
    let hand = |moves: &[KuhnAction]| payoffs(&Kuhn, &[&[Deal(JACK), Deal(KING)], moves].concat());
    assert_eq!(hand(&[Pass, Pass]), [-1.0, 1.0]);
    assert_eq!(hand(&[Bet, Pass]), [1.0, -1.0]);
    assert_eq!(hand(&[Bet, Bet]), [-2.0, 2.0]);
    assert_eq!(hand(&[Pass, Bet, Pass]), [-1.0, 1.0]);
}

#[test]
fn kuhn_info_shows_only_your_own_card() {
    let first = |own, other| Kuhn.info(&play(&Kuhn, &[Deal(own), Deal(other)]));
    assert_eq!(first(QUEEN, JACK), first(QUEEN, KING));
    assert_ne!(first(QUEEN, JACK), first(KING, JACK));

    let second = |own, other| Kuhn.info(&play(&Kuhn, &[Deal(other), Deal(own), Pass]));
    assert_eq!(second(QUEEN, JACK), second(QUEEN, KING));
    assert_ne!(second(QUEEN, JACK), second(KING, JACK));
}

#[test]
fn kuhn_random_play_favours_the_first_player() {
    let value = random_value(&Kuhn, &Kuhn.root());
    assert!((value - 0.125).abs() < 1e-5);
}
