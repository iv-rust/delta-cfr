mod arena;
mod engine;
mod train;

use delta_cfr::checkers::CheckersEncoder;
use delta_cfr::core::encoder::Encoder;
use delta_cfr::core::options::{
    ClusterOptions, DeltaForm, MiddleSizeOptions, OutputOptions, TrainOptions,
};
use std::error::Error;

const USAGE: &str = "checkers train <size> <folder> <iterations>
checkers match <results file> <openings> <threads> <player> <player>...
checkers rate <results file>

players, each with its own name:
  name=random
  name=net:<size>:<weights file>:<limit>
  name=engine:<limit>:<command>
size: width x blocks, such as 128x4
limits: d9 (depth, engines only), s800 (simulations, networks only), t1000 (milliseconds a move)";

const EXPLORATION: f32 = 1.5;
const DISCOUNT: f32 = 0.99;

fn network(size: &str) -> Result<TrainOptions, Box<dyn Error>> {
    let (width, layers) = size.split_once('x').ok_or("a size is width x blocks")?;
    Ok(TrainOptions {
        width: width.parse()?,
        layers: layers.parse()?,
        middle_size: MiddleSizeOptions::Mult(2),
        cluster_options: ClusterOptions::BaseDelta {
            bases: CheckersEncoder.tables()[0],
            delta: CheckersEncoder.numbers() as u32,
            form: DeltaForm::Gated,
        },
        output: OutputOptions::PolicyValue { value_weight: 1.0 },
        ..Default::default()
    })
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    match args[..] {
        ["train", size, folder, iterations] => {
            train::run(network(size)?, folder, iterations.parse()?)
        }
        ["match", file, openings, threads, ref players @ ..] if players.len() > 1 => {
            arena::run(file, openings.parse()?, threads.parse()?, players)
        }
        ["rate", file] => arena::rate(file),
        _ => Err(USAGE.into()),
    }
}
