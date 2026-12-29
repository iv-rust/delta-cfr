use crate::batch::Batch;
use crate::layout::{Layout, Shape};
use crate::options::{ConfigError, TrainOptions};
use crate::output::softmax;
use std::path::Path;
use std::{fs, io};

//
//
//
//
// Weight manager

pub trait WeightManager: Sized {
    type Device;

    fn upload(
        device: &Self::Device,
        options: &TrainOptions,
        shape: &Shape,
        weights: &[f32],
    ) -> Self;
    fn download(&self) -> Vec<f32>;
    fn predict(&self, batch: &Batch) -> Vec<f32>;
    fn train(&mut self, batch: &Batch, rate: f32);
}

//
//
//
//
// Prediction

#[derive(Clone, Debug, PartialEq)]
pub struct Prediction {
    pub value: f32,
    pub policy: Vec<f32>,
}

//
//
//
//
// Game model

pub struct GameModel<W: WeightManager> {
    options: TrainOptions,
    shape: Shape,
    weights: W,
    step: u32,
}

impl<W: WeightManager> GameModel<W> {
    pub fn new(
        options: TrainOptions,
        shape: Shape,
        device: &W::Device,
        weights: &[f32],
    ) -> Result<Self, ConfigError> {
        options.validate()?;
        if weights.len() != Layout::new(&shape).len() {
            return Err(ConfigError::Mismatch("weights"));
        }
        Ok(Self {
            weights: W::upload(device, &options, &shape, weights),
            options,
            shape,
            step: 0,
        })
    }

    pub fn initial(
        options: TrainOptions,
        shape: Shape,
        device: &W::Device,
    ) -> Result<Self, ConfigError> {
        let weights = shape.initial_weights(options.seed);
        Self::new(options, shape, device, &weights)
    }

    pub fn load_from_file(
        options: TrainOptions,
        shape: Shape,
        device: &W::Device,
        path: impl AsRef<Path>,
    ) -> io::Result<Self> {
        let bytes = fs::read(path)?;
        if bytes.len() % 4 != 0 {
            return Err(io::ErrorKind::InvalidData.into());
        }
        let floats = bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]));
        Self::new(options, shape, device, &floats.collect::<Vec<f32>>())
            .map_err(|error| io::Error::new(io::ErrorKind::InvalidData, format!("{error:?}")))
    }

    pub fn save_to_file(&self, path: impl AsRef<Path>) -> io::Result<()> {
        let floats = self.weights.download();
        let bytes: Vec<u8> = floats.iter().flat_map(|w| w.to_le_bytes()).collect();
        fs::write(path, bytes)
    }

    pub fn shape(&self) -> &Shape {
        &self.shape
    }

    pub fn weights(&self) -> Vec<f32> {
        self.weights.download()
    }

    pub fn train(&mut self, batch: &Batch) {
        batch.require_targets();
        let rate = self.options.rate(self.step);
        self.weights.train(batch, rate);
        self.step += 1;
    }

    pub fn loss(&self, batch: &Batch) -> f32 {
        self.options
            .output
            .loss(batch, &self.weights.predict(batch))
    }

    pub fn predictions(&self, batch: &Batch) -> Vec<Prediction> {
        assert_eq!(self.options.output.value_slots(), 1, "no value output");
        if batch.is_empty() {
            return vec![];
        }
        let actions = self.shape.actions as usize;
        let scores = self.weights.predict(batch);
        scores
            .chunks_exact(actions)
            .zip(batch.legal.chunks_exact(actions))
            .map(|(scores, legal)| Prediction {
                value: scores[0].tanh(),
                policy: softmax(&scores[1..], &legal[1..]),
            })
            .collect()
    }

    pub fn policies(&self, batch: &Batch) -> Vec<Vec<f32>> {
        if batch.is_empty() {
            return vec![];
        }
        let actions = self.shape.actions as usize;
        let scores = self.weights.predict(batch);
        scores
            .chunks_exact(actions)
            .zip(batch.legal.chunks_exact(actions))
            .map(|(scores, legal)| self.options.output.policy(scores, legal))
            .collect()
    }
}
