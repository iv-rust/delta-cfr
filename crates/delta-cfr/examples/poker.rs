use delta_cfr::cfr::Cfr;
use delta_cfr::core::Hidden;
use delta_cfr::core::encoder::Encoder;
use delta_cfr::core::model::WeightManager;
use delta_cfr::core::options::{
    ClusterOptions, ConfigError, DeltaForm, MiddleSizeOptions, OutputOptions, ScheduleOptions,
    TrainOptions,
};
use delta_cfr::deep::{DeepCfr, DeepCfrOptions};
use delta_cfr::exploit::{expected_value, exploitability};
use delta_cfr::kuhn::{Kuhn, KuhnEncoder};
use delta_cfr::leduc::{Leduc, LeducEncoder};
use std::error::Error;
use std::time::Instant;

const USAGE: &str = "usage: poker <kuhn|leduc> [cpu|gpu] [iterations] [seed]";
const CHECKPOINTS: [u32; 10] = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000];

//
//
//
//
// Settings

struct Settings {
    width: u32,
    batch: u32,
    regret_steps: u32,
    strategy_steps: u32,
    traversals: u32,
}

const KUHN: Settings = Settings {
    width: 16,
    batch: 256,
    regret_steps: 200,
    strategy_steps: 1000,
    traversals: 200,
};

const LEDUC: Settings = Settings {
    width: 64,
    batch: 512,
    regret_steps: 300,
    strategy_steps: 2000,
    traversals: 1000,
};

impl Settings {
    fn options<E: Encoder>(&self, encoder: &E, seed: u64) -> DeepCfrOptions {
        let network = |output, steps| TrainOptions {
            width: self.width,
            layers: 3,
            middle_size: MiddleSizeOptions::Mult(2),
            cluster_options: ClusterOptions::BaseDelta {
                bases: encoder.tables()[0],
                delta: encoder.numbers() as u32,
                form: DeltaForm::Gated,
            },
            output,
            schedule: ScheduleOptions::Cosine {
                warmup: 20,
                floor: 0.02,
            },
            learning_rate: 0.003,
            batch_size: self.batch,
            steps,
            ..Default::default()
        };
        let softmax = OutputOptions::Softmax { cutoff: 0.005 };
        DeepCfrOptions {
            regret: network(OutputOptions::Regret, self.regret_steps),
            strategy: network(softmax, self.strategy_steps),
            traversals: self.traversals,
            depth: None,
            memory: 1_000_000,
            seed,
        }
    }
}

//
//
//
//
// Comparison

struct Comparison<'a, G, E> {
    game: &'a G,
    encoder: &'a E,
    options: DeepCfrOptions,
    iterations: u32,
}

impl<G, E> Comparison<'_, G, E>
where
    G: Hidden,
    E: Encoder<Info = G::Info, Action = G::Action>,
{
    fn run<W: WeightManager>(&self, device: &W::Device) -> Result<(), ConfigError> {
        let mut cfr = Cfr::new(self.game);
        let mut deep =
            DeepCfr::<_, _, W>::new(self.game, self.encoder, device, self.options.clone())?;
        println!("          |           CFR           |              Deep CFR");
        println!("iteration | exploitability    nodes | exploitability    nodes    value  seconds");
        let mut seconds = 0.0;
        for iteration in 1..=self.iterations {
            cfr.step();
            let start = Instant::now();
            deep.step()?;
            seconds += start.elapsed().as_secs_f64();
            if CHECKPOINTS.contains(&iteration) || iteration == self.iterations {
                let tabular = exploitability(self.game, &cfr.average_policy());
                let policy = deep.average_policy()?;
                println!(
                    "{iteration:9} | {tabular:14.5} {:8} | {:14.5} {:8} {:8.4} {seconds:8.1}",
                    cfr.visited,
                    exploitability(self.game, &policy),
                    deep.visited,
                    expected_value(self.game, &policy),
                );
            }
        }
        Ok(())
    }

    fn run_on(&self, backend: &str) -> Result<(), Box<dyn Error>> {
        let result = match backend {
            #[cfg(feature = "cpu")]
            "cpu" => self.run::<delta_cfr::Cpu>(&()),
            #[cfg(feature = "gpu")]
            "gpu" => {
                let device =
                    delta_cfr::GpuDevice::new().map_err(|error| format!("no GPU: {error:?}"))?;
                println!("running on {}", device.name());
                self.run::<delta_cfr::Gpu>(&device)
            }
            _ => return Err(format!("backend `{backend}` is not enabled\n{USAGE}").into()),
        };
        result.map_err(|error| format!("bad options: {error:?}").into())
    }
}

//
//
//
//
// Main

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let game = args.first().ok_or(USAGE)?;
    let backend = args.get(1).map_or("cpu", String::as_str);
    let iterations = args.get(2).map_or(Ok(100), |text| text.parse())?;
    let seed = args.get(3).map_or(Ok(0), |text| text.parse())?;
    match game.as_str() {
        "kuhn" => Comparison {
            game: &Kuhn,
            encoder: &KuhnEncoder,
            options: KUHN.options(&KuhnEncoder, seed),
            iterations,
        }
        .run_on(backend),
        "leduc" => Comparison {
            game: &Leduc,
            encoder: &LeducEncoder,
            options: LEDUC.options(&LeducEncoder, seed),
            iterations,
        }
        .run_on(backend),
        _ => Err(USAGE.into()),
    }
}
