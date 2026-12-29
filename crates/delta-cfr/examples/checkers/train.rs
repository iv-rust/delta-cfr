use crate::{DISCOUNT, EXPLORATION};
use delta_cfr::Cpu;
use delta_cfr::checkers::{Checkers, CheckersEncoder};
use delta_cfr::core::options::{ScheduleOptions, TrainOptions};
use delta_cfr::search::SearchOptions;
use delta_cfr::self_play::{SelfPlay, SelfPlayOptions};
use std::error::Error;
use std::fs;
use std::path::Path;
use std::time::Instant;

const STEPS: u32 = 300;
const SAVE_EVERY: u32 = 20;

fn options(network: TrainOptions, iterations: u32) -> SelfPlayOptions {
    SelfPlayOptions {
        network: TrainOptions {
            schedule: ScheduleOptions::Cosine {
                warmup: 100,
                floor: 0.02,
            },
            learning_rate: 0.002,
            batch_size: 1024,
            steps: iterations * STEPS,
            ..network
        },
        search: SearchOptions {
            simulations: 200,
            exploration: EXPLORATION,
            discount: DISCOUNT,
        },
        games: 1000,
        workers: 20,
        random_moves: 6,
        sampled_moves: 20,
        steps: STEPS,
        memory: 1_000_000,
        seed: 0,
    }
}

pub fn run(network: TrainOptions, folder: &str, iterations: u32) -> Result<(), Box<dyn Error>> {
    fs::create_dir_all(folder)?;
    let mut trainer = SelfPlay::<_, _, Cpu>::new(
        &Checkers,
        &CheckersEncoder,
        &(),
        options(network, iterations),
    )
    .map_err(|error| format!("bad options: {error:?}"))?;
    let start = Instant::now();
    for iteration in 1..=iterations {
        trainer.step();
        if iteration % SAVE_EVERY == 0 || iteration == iterations {
            let file = Path::new(folder).join(format!("{iteration:04}.bin"));
            trainer.model().save_to_file(&file)?;
            let seconds = start.elapsed().as_secs();
            println!("iteration {iteration:4} | {seconds}s | {}", file.display());
        }
    }
    Ok(())
}
