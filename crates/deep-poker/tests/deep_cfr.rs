use deep_poker::core::layout::Shape;
use deep_poker::core::model::{GameModel, WeightManager};
use deep_poker::core::options::{
    ClusterOptions, ConfigError, DeltaForm, OutputOptions, TrainOptions,
};
use deep_poker::deep::{DeepCfr, DeepCfrOptions};
use deep_poker::exploit::{expected_value, exploitability};
use deep_poker::kuhn::{Kuhn, KuhnEncoder};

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

fn options() -> DeepCfrOptions {
    DeepCfrOptions {
        regret: network(OutputOptions::Regret, 150),
        strategy: network(OutputOptions::Softmax { cutoff: 0.0 }, 800),
        traversals: 200,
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
    solves_kuhn::<deep_poker::Cpu>(&());
}

#[cfg(feature = "gpu")]
#[test]
fn deep_cfr_solves_kuhn_on_the_gpu() {
    solves_kuhn::<deep_poker::Gpu>(&deep_poker::GpuDevice::new().unwrap());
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
    let path = std::env::temp_dir().join(format!("deep-poker-{}.bin", std::process::id()));
    let model = GameModel::<deep_poker::Cpu>::initial(options.clone(), shape.clone(), &()).unwrap();
    model.save_to_file(&path).unwrap();

    let load = |shape| {
        GameModel::<deep_poker::Cpu>::load_from_file(options.clone(), shape, &(), &path)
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
    let result = DeepCfr::<_, _, deep_poker::Cpu>::new(&Kuhn, &KuhnEncoder, &(), options);
    assert!(matches!(result.err(), Some(ConfigError::Mismatch(_))));
}
