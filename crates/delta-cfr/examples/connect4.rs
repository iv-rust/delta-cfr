use delta_cfr::connect4::{Board, Connect4, Connect4Encoder};
use delta_cfr::core::options::{MiddleSizeOptions, OutputOptions, ScheduleOptions, TrainOptions};
use delta_cfr::core::{Game, Turn};
use delta_cfr::deep::{DeepCfr, DeepCfrOptions};
use delta_cfr::evaluate::{Evaluation, FaceOff, Goal, Goals, Subgames};
use delta_cfr::shared::Policy;
use std::error::Error;
use std::time::Instant;

fn network(output: OutputOptions, steps: u32) -> TrainOptions {
    TrainOptions {
        width: 64,
        layers: 3,
        middle_size: MiddleSizeOptions::Mult(2),
        output,
        schedule: ScheduleOptions::Cosine {
            warmup: 20,
            floor: 0.02,
        },
        learning_rate: 0.003,
        batch_size: 512,
        steps,
        ..Default::default()
    }
}

fn is_won(game: &Connect4, state: &Board) -> bool {
    matches!(game.turn(state), Turn::Over([value, _]) if value != 0.0)
}

fn main() -> Result<(), Box<dyn Error>> {
    let iterations = std::env::args().nth(1).map_or(Ok(20), |n| n.parse())?;
    let options = DeepCfrOptions {
        regret: network(OutputOptions::Regret, 400),
        strategy: network(OutputOptions::Softmax { cutoff: 0.01 }, 1000),
        traversals: 1000,
        depth: Some(1),
        memory: 1_000_000,
        seed: 0,
    };

    let random = Policy::new();
    let wins = [
        [3, 0, 3, 0, 3, 0],
        [0, 0, 1, 1, 2, 2],
        [4, 4, 5, 5, 6, 6],
        [6, 1, 6, 1, 6, 2],
    ];
    let evaluations: [(&str, &dyn Evaluation<Connect4>); 3] = [
        (
            "face-off",
            &FaceOff {
                opponent: &random,
                games: 400,
                random_moves: 0,
                seed: 1,
            },
        ),
        (
            "goals",
            &Goals {
                goals: wins
                    .map(|moves| Goal {
                        start: Board::after(&moves),
                        moves: 1,
                        reached: is_won,
                    })
                    .into(),
                opponent: &random,
                tries: 100,
                seed: 1,
            },
        ),
        (
            "subgames",
            &Subgames {
                starts: wins.map(|moves| Board::after(&moves[..5])).into(),
                depth: 4,
                leaf: &|_| 0.0,
            },
        ),
    ];

    println!("face-off: average result against random play, from -1 to 1");
    println!("goals:    how often a win in one move is played");
    println!("subgames: exploitability over the next 4 moves, lower is better\n");
    let start = Instant::now();
    let mut deep = DeepCfr::<_, _, delta_cfr::Cpu>::new(&Connect4, &Connect4Encoder, &(), options)
        .map_err(|error| format!("bad options: {error:?}"))?;
    for iteration in 0..=iterations {
        if iteration > 0 {
            deep.step().map_err(|error| format!("{error:?}"))?;
        }
        if iteration % 5 != 0 && iteration != iterations {
            continue;
        }
        print!("iteration {iteration:3}");
        for (name, evaluation) in &evaluations {
            let score = if iteration == 0 {
                evaluation.score(&Connect4, &random)
            } else {
                deep.evaluate(*evaluation)
                    .map_err(|error| format!("{error:?}"))?
            };
            print!(" | {name} {:6.3} ± {:.3}", score.mean, score.error);
        }
        println!(" | {:.0}s", start.elapsed().as_secs_f64());
    }
    Ok(())
}
