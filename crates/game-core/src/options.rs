use std::f32::consts::PI;
use std::ops::RangeInclusive;

//
//
//
//
// Train options

#[derive(Clone, Debug, PartialEq)]
pub struct TrainOptions {
    pub activation: ActivationOptions,
    pub width: u32,
    pub layers: u32,
    pub middle_size: MiddleSizeOptions,
    pub cluster_options: ClusterOptions,
    pub output: OutputOptions,
    pub optimizer: OptimizerOptions,
    pub schedule: ScheduleOptions,
    pub learning_rate: f32,
    pub clip: Option<f32>,
    pub batch_size: u32,
    pub steps: u32,
    pub seed: u64,
}

impl Default for TrainOptions {
    fn default() -> Self {
        Self {
            activation: ActivationOptions::ReLU,
            width: 64,
            layers: 2,
            middle_size: MiddleSizeOptions::Mult(2),
            cluster_options: ClusterOptions::None,
            output: OutputOptions::Softmax { cutoff: 0.0 },
            optimizer: OptimizerOptions::adam(),
            schedule: ScheduleOptions::Constant,
            learning_rate: 0.001,
            clip: Some(1.0),
            batch_size: 10_000,
            steps: 4_000,
            seed: 0,
        }
    }
}

impl TrainOptions {
    pub fn middle_width(&self) -> u32 {
        match self.middle_size {
            MiddleSizeOptions::Set(size) => size,
            MiddleSizeOptions::Mult(factor) => self.width.saturating_mul(factor),
        }
    }

    pub fn validate(&self) -> Result<(), ConfigError> {
        positive("width", self.width)?;
        positive("layers", self.layers)?;
        positive("middle_size", self.middle_width())?;
        positive("batch_size", self.batch_size)?;
        positive("steps", self.steps)?;
        within("learning_rate", self.learning_rate, f32::MIN_POSITIVE..=1.0)?;
        if let Some(clip) = self.clip {
            within("clip", clip, f32::MIN_POSITIVE..=f32::MAX)?;
        }
        self.cluster_options.validate(self.width)?;
        self.output.validate()?;
        self.optimizer.validate()?;
        self.schedule.validate(self.steps)
    }

    pub fn rate(&self, step: u32) -> f32 {
        self.learning_rate * self.schedule.factor(step, self.steps)
    }
}

//
//
//
//
// Network

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ActivationOptions {
    ReLU,
    Tanh,
    Sigmoid,
    GELU,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MiddleSizeOptions {
    Set(u32),
    Mult(u32),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum OutputOptions {
    Regret,
    Softmax { cutoff: f32 },
    PolicyValue { value_weight: f32 },
}

impl OutputOptions {
    fn validate(&self) -> Result<(), ConfigError> {
        match self {
            Self::Regret => Ok(()),
            Self::Softmax { cutoff } => within("cutoff", *cutoff, 0.0..=0.1),
            Self::PolicyValue { value_weight } => {
                within("value_weight", *value_weight, 0.0..=100.0)
            }
        }
    }

    pub fn value_slots(&self) -> usize {
        matches!(self, Self::PolicyValue { .. }) as usize
    }
}

//
//
//
//
// Clusters

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClusterOptions {
    None,
    Buckets {
        count: u32,
    },
    BaseDelta {
        bases: u32,
        delta: u32,
        form: DeltaForm,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeltaForm {
    Shared,
    Gated,
}

impl ClusterOptions {
    fn validate(&self, width: u32) -> Result<(), ConfigError> {
        match *self {
            Self::None => Ok(()),
            Self::Buckets { count } => positive("count", count),
            Self::BaseDelta { bases, delta, .. } => {
                positive("bases", bases)?;
                positive("delta", delta)?;
                if delta >= width {
                    return Err(ConfigError::OutOfRange("delta"));
                }
                Ok(())
            }
        }
    }

    pub(crate) fn matches(&self, clusters: u32, numbers: usize) -> Result<(), ConfigError> {
        match *self {
            Self::Buckets { count } if count != clusters => Err(ConfigError::Mismatch("count")),
            Self::BaseDelta { bases, .. } if bases != clusters => {
                Err(ConfigError::Mismatch("bases"))
            }
            Self::BaseDelta { delta, .. } if delta as usize != numbers => {
                Err(ConfigError::Mismatch("delta"))
            }
            _ => Ok(()),
        }
    }
}

//
//
//
//
// Optimizer

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum OptimizerOptions {
    Sgd,
    Momentum {
        beta: f32,
    },
    Adam {
        beta1: f32,
        beta2: f32,
        epsilon: f32,
        decay: f32,
    },
}

impl OptimizerOptions {
    pub fn adam() -> Self {
        Self::Adam {
            beta1: 0.9,
            beta2: 0.999,
            epsilon: 1e-8,
            decay: 0.0,
        }
    }

    fn validate(&self) -> Result<(), ConfigError> {
        let below_one = 0.0..=1.0 - f32::EPSILON;
        match *self {
            Self::Sgd => Ok(()),
            Self::Momentum { beta } => within("beta", beta, below_one),
            Self::Adam {
                beta1,
                beta2,
                epsilon,
                decay,
            } => {
                within("beta1", beta1, below_one.clone())?;
                within("beta2", beta2, below_one)?;
                within("epsilon", epsilon, f32::MIN_POSITIVE..=1.0)?;
                within("decay", decay, 0.0..=1.0)
            }
        }
    }
}

//
//
//
//
// Schedule

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ScheduleOptions {
    Constant,
    Cosine { warmup: u32, floor: f32 },
}

impl ScheduleOptions {
    fn validate(&self, steps: u32) -> Result<(), ConfigError> {
        match *self {
            Self::Constant => Ok(()),
            Self::Cosine { warmup, .. } if warmup >= steps => {
                Err(ConfigError::OutOfRange("warmup"))
            }
            Self::Cosine { floor, .. } => within("floor", floor, 0.0..=1.0),
        }
    }

    fn factor(&self, step: u32, steps: u32) -> f32 {
        match *self {
            Self::Constant => 1.0,
            Self::Cosine { warmup, .. } if step < warmup => (step + 1) as f32 / warmup as f32,
            Self::Cosine { warmup, floor } => {
                let done = (step - warmup) as f32 / (steps - warmup) as f32;
                let wave = 0.5 * (1.0 + (PI * done.min(1.0)).cos());
                floor + (1.0 - floor) * wave
            }
        }
    }
}

//
//
//
//
// Validation

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConfigError {
    Zero(&'static str),
    OutOfRange(&'static str),
    Mismatch(&'static str),
}

fn positive(name: &'static str, value: u32) -> Result<(), ConfigError> {
    if value == 0 {
        return Err(ConfigError::Zero(name));
    }
    Ok(())
}

fn within(name: &'static str, value: f32, range: RangeInclusive<f32>) -> Result<(), ConfigError> {
    if !range.contains(&value) {
        return Err(ConfigError::OutOfRange(name));
    }
    Ok(())
}

//
//
//
//
// Tests

#[cfg(test)]
#[path = "options_test.rs"]
mod tests;
