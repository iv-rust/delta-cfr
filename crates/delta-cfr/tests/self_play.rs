#![cfg(feature = "cpu")]

use delta_cfr::Cpu;
use delta_cfr::connect4::{Connect4, Connect4Encoder};
use delta_cfr::core::layout::Shape;
use delta_cfr::core::model::GameModel;
use delta_cfr::core::options::{ConfigError, OutputOptions, TrainOptions};
use delta_cfr::evaluate::FaceOff;
use delta_cfr::search::{SearchOptions, SearchStrategy};
use delta_cfr::self_play::{SelfPlay, SelfPlayOptions};

fn options() -> SelfPlayOptions {
    SelfPlayOptions {
        network: TrainOptions {
            width: 32,
            output: OutputOptions::PolicyValue { value_weight: 1.0 },
            learning_rate: 0.003,
            batch_size: 256,
            steps: 800,
            ..Default::default()
        },
        search: SearchOptions {
            simulations: 30,
            exploration: 1.5,
            discount: 1.0,
        },
        games: 100,
        workers: 4,
        random_moves: 2,
        sampled_moves: 10,
        steps: 200,
        memory: 20_000,
        seed: 1,
    }
}

#[test]
fn self_play_beats_the_network_it_started_from() {
    let options = options();
    let shape = Shape::new(&options.network, &Connect4Encoder).unwrap();
    let untrained = GameModel::<Cpu>::initial(options.network.clone(), shape, &()).unwrap();
    let mut trainer =
        SelfPlay::<_, _, Cpu>::new(&Connect4, &Connect4Encoder, &(), options).unwrap();
    (0..4).for_each(|_| trainer.step());
    let score = trainer.evaluate(&FaceOff {
        opponent: &SearchStrategy {
            model: &untrained,
            ..trainer.strategy()
        },
        games: 100,
        random_moves: 4,
        seed: 1,
    });
    assert!(score.mean > 4.0 * score.error, "{score:?}");
}

#[test]
fn bad_options_are_refused() {
    let refused = |change: fn(&mut SelfPlayOptions)| {
        let mut options = options();
        change(&mut options);
        SelfPlay::<_, _, Cpu>::new(&Connect4, &Connect4Encoder, &(), options).err()
    };
    let output = refused(|o| o.network.output = OutputOptions::Regret);
    assert_eq!(output, Some(ConfigError::Mismatch("network output")));
    let simulations = refused(|o| o.search.simulations = 0);
    assert_eq!(simulations, Some(ConfigError::Zero("simulations")));
}

#[test]
fn the_number_of_threads_does_not_change_training() {
    let weights = |threads: usize| {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads);
        pool.build().unwrap().install(|| {
            let mut options = options();
            options.steps = 50;
            let mut trainer =
                SelfPlay::<_, _, Cpu>::new(&Connect4, &Connect4Encoder, &(), options).unwrap();
            (0..2).for_each(|_| trainer.step());
            trainer.model().weights()
        })
    };
    assert!(weights(1) == weights(7));
}
