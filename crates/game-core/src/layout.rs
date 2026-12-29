use crate::encoder::Encoder;
use crate::options::{ClusterOptions, ConfigError, DeltaForm, TrainOptions};
use crate::rng::Rng;
use std::ops::Range;

pub const CLUSTER_TABLE: usize = 0;

//
//
//
//
// Span

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Span {
    pub start: u32,
    pub len: u32,
}

impl Span {
    fn matrix(&self, cols: u32) -> Matrix {
        Matrix {
            start: self.start as usize,
            rows: (self.len / cols) as usize,
            cols: cols as usize,
        }
    }
}

//
//
//
//
// Shape

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Shape {
    pub table_rows: Vec<u32>,
    pub numbers: u32,
    pub mult_rows: u32,
    pub blocks: u32,
    pub actions: u32,
    pub width: u32,
    pub middle: u32,
}

impl Shape {
    pub fn new<E: Encoder>(options: &TrainOptions, encoder: &E) -> Result<Self, ConfigError> {
        options.validate()?;
        let table_rows = encoder.tables().to_vec();
        if table_rows.is_empty() || table_rows.contains(&0) {
            return Err(ConfigError::Zero("tables"));
        }
        if encoder.actions() == 0 {
            return Err(ConfigError::Zero("actions"));
        }
        let clusters = table_rows[CLUSTER_TABLE];
        options
            .cluster_options
            .matches(clusters, encoder.numbers())?;
        let (numbers, mult_rows) = match options.cluster_options {
            ClusterOptions::BaseDelta { delta, form, .. } => match form {
                DeltaForm::Shared => (delta, 0),
                DeltaForm::Gated => (delta, clusters),
            },
            _ => (0, 0),
        };
        let shape = Self {
            table_rows,
            numbers,
            mult_rows,
            blocks: options.layers,
            actions: (options.output.value_slots() + encoder.actions()) as u32,
            width: options.width,
            middle: options.middle_width(),
        };
        if shape.weight_count() > u32::MAX as f64 {
            return Err(ConfigError::OutOfRange("weights"));
        }
        Ok(shape)
    }

    fn weight_count(&self) -> f64 {
        let [width, middle] = [self.width as f64, self.middle as f64];
        let rows: f64 = self.table_rows.iter().map(|rows| *rows as f64).sum();
        (rows + self.numbers as f64) * width
            + self.mult_rows as f64 * middle
            + self.blocks as f64 * (2.0 * width * middle + width + middle)
            + (width + 1.0) * self.actions as f64
    }

    pub fn initial_weights(&self, seed: u64) -> Vec<f32> {
        let mut rng = Rng::new(seed);
        let matrices = Matrices::new(self);
        let mut weights = vec![0.0; Layout::new(self).len()];
        let mut fill = |range: Range<usize>, scale: f32| {
            weights[range]
                .iter_mut()
                .for_each(|w| *w = scale * rng.normal());
        };
        fill(matrices.base.range(), 1.0);
        if let Some(delta) = &matrices.delta {
            fill(delta.range(), 1.0);
        }
        let up_scale = (2.0 / self.width as f32).sqrt();
        let down_scale = (1.0 / (self.middle as f32 * self.blocks as f32)).sqrt();
        for block in &matrices.blocks {
            fill(block.up.without_bias(), up_scale);
            fill(block.down.without_bias(), down_scale);
        }
        if let Some(mult) = &matrices.mult {
            weights[mult.range()].fill(1.0);
        }
        weights
    }
}

//
//
//
//
// Layout

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Layout {
    pub tables: Vec<Span>,
    pub delta: Span,
    pub mult: Span,
    pub blocks: Span,
    pub out: Span,
}

impl Layout {
    pub fn new(shape: &Shape) -> Self {
        let (width, middle) = (shape.width, shape.middle);
        let mut end = 0;
        let mut span = |len: u32| {
            let start = end;
            end += len;
            Span { start, len }
        };
        let block = (width + 1) * middle + (middle + 1) * width;
        Self {
            tables: shape
                .table_rows
                .iter()
                .map(|rows| span(rows * width))
                .collect(),
            delta: span(shape.numbers * width),
            mult: span(shape.mult_rows * middle),
            blocks: span(shape.blocks * block),
            out: span((width + 1) * shape.actions),
        }
    }

    pub fn len(&self) -> usize {
        (self.out.start + self.out.len) as usize
    }
}

//
//
//
//
// Matrices

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Matrix {
    pub start: usize,
    pub rows: usize,
    pub cols: usize,
}

impl Matrix {
    pub fn range(&self) -> Range<usize> {
        self.start..self.start + self.rows * self.cols
    }

    pub fn row(&self, row: usize) -> Range<usize> {
        let start = self.start + row * self.cols;
        start..start + self.cols
    }

    pub fn without_bias(&self) -> Range<usize> {
        self.start..self.row(self.rows - 1).start
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Block {
    pub up: Matrix,
    pub down: Matrix,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Matrices {
    pub base: Matrix,
    pub delta: Option<Matrix>,
    pub mult: Option<Matrix>,
    pub blocks: Vec<Block>,
    pub out: Matrix,
}

impl Matrices {
    pub fn new(shape: &Shape) -> Self {
        let layout = Layout::new(shape);
        let (width, middle) = (shape.width as usize, shape.middle as usize);
        let base = Span {
            start: 0,
            len: layout.delta.start,
        };
        let size = (layout.blocks.len / shape.blocks) as usize;
        let block = |k: usize| {
            let up = Matrix {
                start: layout.blocks.start as usize + k * size,
                rows: width + 1,
                cols: middle,
            };
            let down = Matrix {
                start: up.range().end,
                rows: middle + 1,
                cols: width,
            };
            Block { up, down }
        };
        Self {
            base: base.matrix(shape.width),
            delta: (shape.numbers > 0).then(|| layout.delta.matrix(shape.width)),
            mult: (shape.mult_rows > 0).then(|| layout.mult.matrix(shape.middle)),
            blocks: (0..shape.blocks as usize).map(block).collect(),
            out: layout.out.matrix(shape.actions),
        }
    }
}

//
//
//
//
// Tests

#[cfg(test)]
#[path = "layout_test.rs"]
mod tests;
