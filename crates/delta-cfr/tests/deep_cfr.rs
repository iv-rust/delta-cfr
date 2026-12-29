use delta_cfr::connect4::{Board, Connect4, Connect4Encoder};
use delta_cfr::core::layout::Shape;
use delta_cfr::core::model::{GameModel, WeightManager};
use delta_cfr::core::options::{
    ClusterOptions, ConfigError, DeltaForm, OutputOptions, TrainOptions,
};
use delta_cfr::deep::{DeepCfr, DeepCfrOptions};
use delta_cfr::evaluate::{Exploitability, Goal, Goals};
use delta_cfr::exploit::{expected_value, exploitability};
use delta_cfr::kuhn::{Kuhn, KuhnEncoder};
use delta_cfr::shared::Policy;

//
//
//
//
// Helpers

fn network(output: OutputOptions, steps: u32) -> TrainOptions {
    TrainOptions {
        width: 16,
        layers: 3,
        cluster_options: ClusterOptions::BaseDelta {
            bases: 3,
            delta: 2,
            form: DeltaForm::Gated,
        },
        output,
        learning_rate: 0.003,
        batch_size: 128,
        steps,
        ..Default::default()
    }
}

fn network4(output: OutputOptions, steps: u32) -> TrainOptions {
    TrainOptions {
        cluster_options: ClusterOptions::None,
        ..network(output, steps)
    }
}

fn options() -> DeepCfrOptions {
    DeepCfrOptions {
        regret: network(OutputOptions::Regret, 150),
        strategy: network(OutputOptions::Softmax { cutoff: 0.0 }, 800),
        traversals: 200,
        depth: None,
        memory: 100_000,
        seed: 1,
    }
}

fn solves_kuhn<W: WeightManager>(device: &W::Device) {
    let mut deep = DeepCfr::<_, _, W>::new(&Kuhn, &KuhnEncoder, device, options()).unwrap();
    (0..20).for_each(|_| deep.step().unwrap());
    let policy = deep.average_policy().unwrap();
    let exploitability = exploitability(&Kuhn, &policy);
    assert!(exploitability < 0.1, "exploitability {exploitability}");
    let value = expected_value(&Kuhn, &policy);
    assert!((value + 1.0 / 18.0).abs() < 0.05, "value {value}");
}

//
//
//
//
// Solving

#[cfg(feature = "cpu")]
#[test]
fn deep_cfr_solves_kuhn_on_the_cpu() {
    solves_kuhn::<delta_cfr::Cpu>(&());
}

#[cfg(feature = "gpu")]
#[test]
fn deep_cfr_solves_kuhn_on_the_gpu() {
    solves_kuhn::<delta_cfr::Gpu>(&delta_cfr::GpuDevice::new().unwrap());
}

//
//
//
//
// Files and options

#[cfg(feature = "cpu")]
#[test]
fn saved_models_load_back_and_wrong_shapes_are_refused() {
    let options = network(OutputOptions::Regret, 10);
    let shape = Shape::new(&options, &KuhnEncoder).unwrap();
    let path = std::env::temp_dir().join(format!("delta-cfr-{}.bin", std::process::id()));
    let model = GameModel::<delta_cfr::Cpu>::initial(options.clone(), shape.clone(), &()).unwrap();
    model.save_to_file(&path).unwrap();

    let load = |shape| {
        GameModel::<delta_cfr::Cpu>::load_from_file(options.clone(), shape, &(), &path)
            .map(|loaded| loaded.weights())
    };
    let loaded = load(shape.clone());
    let refused = load(Shape {
        actions: 5,
        ..shape
    });
    std::fs::remove_file(&path).unwrap();
    assert_eq!(loaded.unwrap(), model.weights());
    assert!(refused.is_err());
}

#[cfg(feature = "cpu")]
#[test]
fn swapped_outputs_are_refused() {
    let mut options = options();
    std::mem::swap(&mut options.regret, &mut options.strategy);
    let result = DeepCfr::<_, _, delta_cfr::Cpu>::new(&Kuhn, &KuhnEncoder, &(), options);
    assert!(matches!(result.err(), Some(ConfigError::Mismatch(_))));
}

//
//
//
//
// Depth limit

#[cfg(feature = "cpu")]
#[test]
fn depth_limited_training_still_solves_kuhn() {
    let options = DeepCfrOptions {
        depth: Some(1),
        traversals: 1000,
        ..options()
    };
    let mut deep = DeepCfr::<_, _, delta_cfr::Cpu>::new(&Kuhn, &KuhnEncoder, &(), options).unwrap();
    (0..20).for_each(|_| deep.step().unwrap());
    let score = deep.evaluate(&Exploitability).unwrap();
    assert!(score.mean < 0.12, "exploitability {}", score.mean);
}

#[cfg(feature = "cpu")]
#[test]
fn a_leaf_value_replaces_playouts() {
    let options = DeepCfrOptions {
        regret: network4(OutputOptions::Regret, 100),
        strategy: network4(OutputOptions::Softmax { cutoff: 0.0 }, 300),
        depth: Some(1),
        traversals: 300,
        ..options()
    };
    let center = |state: &Board| {
        let pieces = (state.mover | state.other).count_ones();
        let [first, second] = if pieces % 2 == 0 {
            [state.mover, state.other]
        } else {
            [state.other, state.mover]
        };
        let count = |side: u64| (side >> 21 & 0x3f).count_ones() as f32;
        count(first) - count(second)
    };
    let mut deep = DeepCfr::<_, _, delta_cfr::Cpu>::new(&Connect4, &Connect4Encoder, &(), options)
        .unwrap()
        .with_leaf(&center);
    (0..3).for_each(|_| deep.step().unwrap());
    let plays_center = Goals {
        goals: vec![
            Goal {
                start: Board::default(),
                moves: 1,
                reached: |_, state: &Board| state.other == 1 << 21,
            },
            Goal {
                start: Board::after(&[0]),
                moves: 1,
                reached: |_, state: &Board| state.other == 1 << 21,
            },
        ],
        opponent: &Policy::new(),
        tries: 200,
        seed: 1,
    };
    let score = deep.evaluate(&plays_center).unwrap();
    assert!(score.mean > 0.5, "{score:?}");
}
