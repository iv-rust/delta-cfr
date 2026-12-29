use delta_cfr::checkers::{Checkers, CheckersMove, CheckersState};
use delta_cfr::core::Game;
use delta_cfr::shared::actions;
use std::io::{self, BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

//
//
//
//
// Board

// Squares seen from player 0's side for both players, which is how engines number them
fn board(state: &CheckersState) -> [u32; 3] {
    let CheckersState {
        own, other, kings, ..
    } = *state;
    match state.player {
        0 => [own, other, kings],
        _ => [other, own, kings].map(u32::reverse_bits),
    }
}

fn path_to(state: &CheckersState, target: [u32; 3]) -> Option<Vec<CheckersMove>> {
    actions(&Checkers, state).into_iter().find_map(|action| {
        let next = Checkers.act(state, action);
        if next.player != state.player {
            return (board(&next) == target).then(|| vec![action]);
        }
        let mut path = path_to(&next, target)?;
        path.insert(0, action);
        Some(path)
    })
}

//
//
//
//
// Engine

pub struct Engine {
    process: Child,
    input: ChildStdin,
    output: BufReader<ChildStdout>,
    limit: String,
    planned: Vec<CheckersMove>,
}

impl Engine {
    pub fn launch(limit: &str, command: &str) -> io::Result<Self> {
        let mut words = command.split_whitespace();
        let program = words.next().ok_or(io::ErrorKind::InvalidInput)?;
        let mut process = Command::new(program)
            .args(words)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()?;
        Ok(Self {
            input: process.stdin.take().expect("stdin is piped"),
            output: BufReader::new(process.stdout.take().expect("stdout is piped")),
            process,
            limit: limit.to_string(),
            planned: vec![],
        })
    }

    pub fn start(&mut self) -> io::Result<()> {
        self.planned.clear();
        writeln!(self.input, "new")
    }

    pub fn think(&mut self, state: &CheckersState) -> io::Result<CheckersMove> {
        if self.planned.is_empty() {
            self.planned = self.ask(state)?;
        }
        Ok(self.planned.remove(0))
    }

    fn ask(&mut self, state: &CheckersState) -> io::Result<Vec<CheckersMove>> {
        let [black, white, kings] = board(state);
        let (player, limit) = (state.player, &self.limit);
        writeln!(self.input, "{black:x} {white:x} {kings:x} {player} {limit}")?;
        let mut line = String::new();
        self.output.read_line(&mut line)?;
        let bad = || io::Error::other(format!("engine answered {line:?} to {state:?}"));
        let words = line.split_whitespace().take(3);
        let boards: Result<Vec<u32>, _> = words.map(|w| u32::from_str_radix(w, 16)).collect();
        let target = boards
            .ok()
            .and_then(|b| b.try_into().ok())
            .ok_or_else(bad)?;
        path_to(state, target).ok_or_else(bad)
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        let _ = self.process.kill();
        let _ = self.process.wait();
    }
}
