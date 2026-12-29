use crate::engine::Engine;
use crate::{DISCOUNT, EXPLORATION, network};
use delta_cfr::Cpu;
use delta_cfr::checkers::{Checkers, CheckersEncoder, CheckersMove, CheckersState};
use delta_cfr::core::layout::Shape;
use delta_cfr::core::model::GameModel;
use delta_cfr::core::rng::Rng;
use delta_cfr::core::{Game, Turn};
use delta_cfr::rating::{Sample, elo};
use delta_cfr::search::{Limit, SearchPlayer};
use delta_cfr::shared::actions;
use std::collections::{HashMap, HashSet};
use std::error::Error;
use std::fs::{self, OpenOptions};
use std::io::{self, Write};
use std::sync::Mutex;
use std::thread;
use std::time::Duration;

const OPENING_TURNS: u32 = 3;
const REPEATS: u32 = 3;

//
//
//
//
// Entrant

enum Kind {
    Random,
    Net { model: GameModel<Cpu>, limit: Limit },
    Engine { limit: String, command: String },
}

struct Entrant {
    name: String,
    kind: Kind,
}

impl Entrant {
    fn parse(text: &str) -> Result<Self, Box<dyn Error>> {
        let (name, kind) = text.split_once('=').ok_or("a player is name=kind")?;
        let kind = match kind.splitn(4, ':').collect::<Vec<_>>()[..] {
            ["random"] => Kind::Random,
            ["net", size, file, limit] => {
                let network = network(size)?;
                let shape = Shape::new(&network, &CheckersEncoder);
                let shape = shape.map_err(|error| format!("bad options: {error:?}"))?;
                Kind::Net {
                    model: GameModel::load_from_file(network, shape, &(), file)?,
                    limit: match limit.split_at_checked(1) {
                        Some(("s", count)) => Limit::Simulations(count.parse()?),
                        Some(("t", time)) => Limit::Time(Duration::from_millis(time.parse()?)),
                        _ => return Err(format!("bad network limit: {limit}").into()),
                    },
                }
            }
            ["engine", limit, ref command @ ..] => Kind::Engine {
                limit: limit.to_string(),
                command: command.join(":"),
            },
            _ => return Err(format!("bad player: {text}").into()),
        };
        Ok(Self {
            name: name.to_string(),
            kind,
        })
    }

    fn sit(&self, seed: u64) -> io::Result<Seat<'_>> {
        Ok(match &self.kind {
            Kind::Random => Seat::Random(Rng::new(seed)),
            Kind::Net { model, limit } => {
                let player =
                    SearchPlayer::new(&Checkers, &CheckersEncoder, model, EXPLORATION, DISCOUNT);
                Seat::Net(player, *limit)
            }
            Kind::Engine { limit, command } => Seat::Engine(Engine::launch(limit, command)?),
        })
    }
}

//
//
//
//
// Seat

enum Seat<'a> {
    Random(Rng),
    Net(SearchPlayer<'a, Checkers, CheckersEncoder, Cpu>, Limit),
    Engine(Engine),
}

impl Seat<'_> {
    fn start(&mut self, state: &CheckersState) -> io::Result<()> {
        match self {
            Self::Random(_) => {}
            Self::Net(player, _) => player.start(*state),
            Self::Engine(engine) => engine.start()?,
        }
        Ok(())
    }

    fn think(&mut self, state: &CheckersState) -> io::Result<CheckersMove> {
        Ok(match self {
            Self::Random(rng) => {
                let options = actions(&Checkers, state);
                options[rng.below(options.len())]
            }
            Self::Net(player, limit) => player.think(*limit),
            Self::Engine(engine) => engine.think(state)?,
        })
    }

    fn watch(&mut self, action: CheckersMove) {
        if let Self::Net(player, _) = self {
            player.play(action);
        }
    }
}

//
//
//
//
// Game

fn openings() -> Vec<CheckersState> {
    let mut states = vec![Checkers.root()];
    for _ in 0..OPENING_TURNS {
        let mut seen = HashSet::new();
        states = states.iter().flat_map(turns).collect();
        states.retain(|state| seen.insert(*state));
    }
    let mut rng = Rng::new(0);
    for i in (1..states.len()).rev() {
        states.swap(i, rng.below(i + 1));
    }
    states
}

fn turns(state: &CheckersState) -> Vec<CheckersState> {
    let next = |action| {
        let next = Checkers.act(state, action);
        if next.player == state.player {
            turns(&next)
        } else {
            vec![next]
        }
    };
    let options = actions(&Checkers, state).into_iter();
    options.flat_map(next).collect()
}

fn play(seats: &mut [&mut Seat; 2], mut state: CheckersState) -> io::Result<[f32; 2]> {
    let mut seen = HashMap::new();
    for seat in seats.iter_mut() {
        seat.start(&state)?;
    }
    loop {
        let mover = match Checkers.turn(&state) {
            Turn::Over(payoffs) => return Ok(payoffs),
            Turn::Chance => unreachable!("checkers has no chance"),
            Turn::Player(mover) => mover,
        };
        let position = CheckersState { quiet: 0, ..state };
        let count = seen.entry(position).or_insert(0);
        *count += 1;
        if *count == REPEATS {
            return Ok([0.0, 0.0]);
        }
        let action = seats[mover as usize].think(&state)?;
        for seat in seats.iter_mut() {
            seat.watch(action);
        }
        state = Checkers.act(&state, action);
    }
}

// Points for the first player over two games with sides swapped, each worth 0 to 1
fn play_pair<'a>(
    first: &mut Seat<'a>,
    second: &mut Seat<'a>,
    opening: CheckersState,
) -> io::Result<f32> {
    let [with_black, _] = play(&mut [first, second], opening)?;
    let [_, with_white] = play(&mut [second, first], opening)?;
    Ok(1.0 + (with_black + with_white) / 2.0)
}

//
//
//
//
// Results

struct Line {
    names: [String; 2],
    opening: usize,
    points: f64,
}

fn read(file: &str) -> Result<Vec<Line>, Box<dyn Error>> {
    let text = match fs::read_to_string(file) {
        Err(error) if error.kind() == io::ErrorKind::NotFound => String::new(),
        text => text?,
    };
    let line = |line: &str| {
        let [first, second, opening, points] = line.split('\t').collect::<Vec<_>>()[..] else {
            return Err(format!("bad result: {line}").into());
        };
        Ok(Line {
            names: [first.to_string(), second.to_string()],
            opening: opening.parse()?,
            points: points.parse()?,
        })
    };
    text.lines().map(line).collect()
}

pub fn run(file: &str, count: usize, threads: u64, players: &[&str]) -> Result<(), Box<dyn Error>> {
    let entrants = players.iter().map(|text| Entrant::parse(text));
    let entrants = entrants.collect::<Result<Vec<_>, _>>()?;
    let openings = openings();
    if count > openings.len() {
        return Err(format!("there are only {} openings", openings.len()).into());
    }
    let done = read(file)?;
    let output = OpenOptions::new().create(true).append(true).open(file)?;
    let first = &entrants[0];
    for second in &entrants[1..] {
        let is_done = |opening: &usize| {
            let names = [&first.name, &second.name];
            done.iter()
                .any(|line| line.names.each_ref() == names && line.opening == *opening)
        };
        let left: Vec<usize> = (0..count).filter(|i| !is_done(i)).rev().collect();
        let left = Mutex::new(left);
        let work = |thread: u64| -> io::Result<()> {
            let (mut a, mut b) = (first.sit(2 * thread)?, second.sit(2 * thread + 1)?);
            loop {
                let Some(i) = left.lock().expect("a game failed").pop() else {
                    return Ok(());
                };
                let points = play_pair(&mut a, &mut b, openings[i])?;
                let line = format!("{}\t{}\t{i}\t{points}\n", first.name, second.name);
                (&output).write_all(line.as_bytes())?;
            }
        };
        thread::scope(|scope| {
            let work = &work;
            let running: Vec<_> = (0..threads).map(|t| scope.spawn(move || work(t))).collect();
            let results = running
                .into_iter()
                .map(|t| t.join().expect("a game failed"));
            results.collect::<io::Result<Vec<()>>>()
        })?;
    }
    rate(file)
}

pub fn rate(file: &str) -> Result<(), Box<dyn Error>> {
    let lines = read(file)?;
    let mut names: Vec<&String> = vec![];
    for name in lines.iter().flat_map(|line| &line.names) {
        if !names.contains(&name) {
            names.push(name);
        }
    }
    let index = |name: &String| names.iter().position(|n| *n == name).expect("listed above");
    let mut pairs: Vec<([usize; 2], [u32; 5])> = vec![];
    let mut samples = vec![];
    for line in &lines {
        let players = line.names.each_ref().map(index);
        samples.push(Sample {
            players,
            games: 2.0,
            points: line.points,
        });
        let known = pairs.iter().position(|(pair, _)| *pair == players);
        let at = known.unwrap_or_else(|| {
            pairs.push((players, [0; 5]));
            pairs.len() - 1
        });
        pairs[at].1[(line.points * 2.0) as usize] += 1;
    }
    println!("pairs of games by points for the first player: 0, 0.5, 1, 1.5, 2\n");
    for ([a, b], counts) in pairs {
        let games = 2 * counts.iter().sum::<u32>();
        let halves = (0..).zip(counts).map(|(half, count)| half * count);
        let share = halves.sum::<u32>() as f64 / games as f64 / 2.0;
        println!(
            "{:14} {:14} {games:4} games  {:5.1}%  {counts:?}",
            names[a],
            names[b],
            100.0 * share
        );
    }
    let ratings = elo(names.len(), &samples, 0);
    let mut table: Vec<_> = names.iter().zip(ratings).collect();
    table.sort_by(|a, b| b.1.rating.total_cmp(&a.1.rating));
    println!("\nElo, {} = 0, with a 95% range", names[0]);
    for (name, elo) in table {
        println!(
            "{name:14} {:6.0}  [{:.0}, {:.0}]",
            elo.rating, elo.low, elo.high
        );
    }
    Ok(())
}
