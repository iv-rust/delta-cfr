use crate::device::Kernel;
use game_core::batch::Batch;
use game_core::layout::{Layout, Matrices, Matrix, Shape};
use game_core::options::{OptimizerOptions, OutputOptions, TrainOptions};

const NONE: u32 = u32::MAX;
const NORM_CHUNK: usize = 256;

//
//
//
//
// Params

// Field order must match `Params` in kernels.wgsl
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Params {
    samples: u32,
    rows: u32,
    cols: u32,
    matrix: u32,
    input: u32,
    output: u32,
    skip: u32,
    kind: u32,
    a: u32,
    b: u32,
    c: u32,
    d: u32,
    e: u32,
    f: u32,
    g: u32,
    h: u32,
}

pub struct Dispatch {
    pub kernel: Kernel,
    pub params: Params,
    pub groups: [u32; 2],
}

pub fn gradient_words(weights: usize) -> usize {
    weights + 1 + weights.div_ceil(NORM_CHUNK)
}

//
//
//
//
// Index

pub struct Index {
    pub words: Vec<u32>,
    sample_starts: u32,
    sample_rows: u32,
    row_starts: u32,
    row_samples: u32,
    clusters: u32,
    legal: u32,
}

impl Index {
    pub fn new(batch: &Batch, table_rows: usize) -> Self {
        let mut words = vec![];
        let mut add = |values: &mut dyn Iterator<Item = u32>| {
            let start = words.len() as u32;
            words.extend(values);
            start
        };
        let (starts, samples) = samples_by_row(batch, table_rows);
        let ends = batch.row_ends.iter().map(|end| *end as u32);
        Self {
            sample_starts: add(&mut std::iter::once(0).chain(ends)),
            sample_rows: add(&mut batch.rows.iter().copied()),
            row_starts: add(&mut starts.into_iter()),
            row_samples: add(&mut samples.into_iter()),
            clusters: add(&mut batch.clusters.iter().copied()),
            legal: add(&mut batch.legal.iter().map(|ok| *ok as u32)),
            words,
        }
    }
}

fn samples_by_row(batch: &Batch, table_rows: usize) -> (Vec<u32>, Vec<u32>) {
    let mut starts = vec![0; table_rows + 1];
    batch.rows.iter().for_each(|r| starts[*r as usize + 1] += 1);
    for i in 0..table_rows {
        starts[i + 1] += starts[i];
    }
    let mut next = starts.clone();
    let mut samples = vec![0; batch.rows.len()];
    for sample in 0..batch.len() {
        for row in batch.rows_of(sample) {
            let slot = &mut next[*row as usize];
            samples[*slot as usize] = sample as u32;
            *slot += 1;
        }
    }
    (starts, samples)
}

//
//
//
//
// Activations

struct BlockCells {
    input: u32,
    hidden: u32,
    active: u32,
}

pub struct Cells {
    numbers: u32,
    targets: u32,
    weights: u32,
    blocks: Vec<BlockCells>,
    last: u32,
    pub scores: u32,
    d_scores: u32,
    d_x: u32,
    d_active: u32,
    d_hidden: u32,
    pub total: usize,
}

impl Cells {
    pub fn new(shape: &Shape, samples: usize) -> Self {
        let mut total = 0;
        let mut add = |per_sample: u32| {
            let start = total;
            total += per_sample as usize * samples;
            start as u32
        };
        let cells = Self {
            numbers: add(shape.numbers),
            targets: add(shape.actions),
            weights: add(1),
            blocks: (0..shape.blocks)
                .map(|_| BlockCells {
                    input: add(shape.width),
                    hidden: add(shape.middle),
                    active: add(shape.middle),
                })
                .collect(),
            last: add(shape.width),
            scores: add(shape.actions),
            d_scores: add(shape.actions),
            d_x: add(shape.width),
            d_active: add(shape.middle),
            d_hidden: add(shape.middle),
            total: 0,
        };
        assert!(total <= u32::MAX as usize, "batch too large for the GPU");
        Self { total, ..cells }
    }

    pub fn inputs(&self, batch: &Batch) -> Vec<f32> {
        let mut values = batch.numbers.clone();
        if !batch.targets.is_empty() {
            let total = batch.total_weight();
            values.extend(&batch.targets);
            values.extend(batch.weights.iter().map(|w| w / total));
        }
        values
    }
}

//
//
//
//
// Plan

pub struct Plan<'a> {
    pub options: &'a TrainOptions,
    pub shape: &'a Shape,
    pub matrices: &'a Matrices,
    pub cells: &'a Cells,
    pub index: &'a Index,
    pub samples: u32,
    pub steps: Vec<Dispatch>,
}

impl Plan<'_> {
    pub fn forward(&mut self) {
        let (matrices, cells) = (self.matrices, self.cells);
        let first = &cells.blocks[0];
        let embed = Params {
            matrix: matrices.base.start as u32,
            cols: self.shape.width,
            input: cells.numbers,
            output: first.input,
            a: self.index.sample_starts,
            b: self.index.sample_rows,
            c: matrices.delta.map_or(0, |delta| delta.start as u32),
            d: self.shape.numbers,
            ..self.params()
        };
        self.over_samples(Kernel::Embed, embed, self.shape.width);
        for (k, block) in cells.blocks.iter().enumerate() {
            let next = cells.blocks.get(k + 1).map_or(cells.last, |b| b.input);
            let weights = &matrices.blocks[k];
            self.dense(&weights.up, block.input, block.hidden, NONE);
            let activation = Params {
                input: block.hidden,
                output: block.active,
                ..self.activation(k)
            };
            self.over_samples(Kernel::Activation, activation, self.shape.middle);
            self.dense(&weights.down, block.active, next, block.input);
        }
        self.dense(&matrices.out, cells.last, cells.scores, NONE);
    }

    pub fn backward(&mut self) {
        let (matrices, cells) = (self.matrices, self.cells);
        let (kind, value_weight) = match self.options.output {
            OutputOptions::Regret => (0, 0.0),
            OutputOptions::Softmax { .. } => (1, 0.0),
            OutputOptions::PolicyValue { value_weight } => (2, value_weight),
        };
        let loss = Params {
            cols: self.shape.actions,
            input: cells.scores,
            output: cells.d_scores,
            kind,
            b: self.index.legal,
            c: cells.targets,
            d: cells.weights,
            e: value_weight.to_bits(),
            ..self.params()
        };
        self.add(Kernel::ScoreGradient, loss, [self.samples.div_ceil(64), 1]);
        self.dense_gradient(&matrices.out, cells.last, cells.d_scores, true);
        self.dense_back(&matrices.out, cells.d_scores, cells.d_x, NONE);
        for k in (0..cells.blocks.len()).rev() {
            self.block_back(k);
        }
        self.table_gradient(&matrices.base, cells.d_x, NONE);
        if let Some(delta) = &matrices.delta {
            self.dense_gradient(delta, cells.numbers, cells.d_x, false);
        }
    }

    fn block_back(&mut self, k: usize) {
        let (weights, cells) = (&self.matrices.blocks[k], self.cells);
        let block = &cells.blocks[k];
        self.dense_gradient(&weights.down, block.active, cells.d_x, true);
        self.dense_back(&weights.down, cells.d_x, cells.d_active, NONE);
        if let Some(mult) = self.multiplier(k) {
            self.table_gradient(&mult, cells.d_active, block.hidden);
        }
        let activation = Params {
            input: cells.d_active,
            output: cells.d_hidden,
            c: block.hidden,
            ..self.activation(k)
        };
        self.over_samples(Kernel::ActivationBack, activation, self.shape.middle);
        self.dense_gradient(&weights.up, block.input, cells.d_hidden, true);
        self.dense_back(&weights.up, cells.d_hidden, cells.d_x, cells.d_x);
    }

    pub fn update(&mut self, step: i32, rate: f32) {
        let total = Layout::new(self.shape).len();
        let rows = total as u32;
        if let Some(clip) = self.options.clip {
            let params = Params {
                rows,
                a: clip.to_bits(),
                ..self.params()
            };
            let chunks = total.div_ceil(NORM_CHUNK * 64) as u32;
            self.add(Kernel::NormChunks, params, [chunks, 1]);
            self.add(Kernel::ClipScale, params, [1, 1]);
        }
        let mut params = Params {
            rows,
            a: rate.to_bits(),
            b: self.options.clip.is_some() as u32,
            ..self.params()
        };
        match self.options.optimizer {
            OptimizerOptions::Sgd => params.kind = 0,
            OptimizerOptions::Momentum { beta } => {
                params.kind = 1;
                params.c = beta.to_bits();
            }
            OptimizerOptions::Adam {
                beta1,
                beta2,
                epsilon,
                decay,
            } => {
                params.kind = 2;
                params.c = beta1.to_bits();
                params.d = beta2.to_bits();
                params.e = epsilon.to_bits();
                params.f = decay.to_bits();
                params.g = (1.0 / (1.0 - beta1.powi(step))).to_bits();
                params.h = (1.0 / (1.0 - beta2.powi(step))).to_bits();
            }
        }
        self.add(Kernel::Update, params, [rows.div_ceil(256), 1]);
    }

    fn params(&self) -> Params {
        Params {
            samples: self.samples,
            skip: NONE,
            ..Default::default()
        }
    }

    fn multiplier(&self, k: usize) -> Option<Matrix> {
        let last = k + 1 == self.matrices.blocks.len();
        self.matrices.mult.filter(|_| last)
    }

    fn activation(&self, k: usize) -> Params {
        Params {
            cols: self.shape.middle,
            kind: self.options.activation as u32,
            a: self.multiplier(k).map_or(NONE, |mult| mult.start as u32),
            b: self.index.clusters,
            ..self.params()
        }
    }

    fn matrix(&self, matrix: &Matrix) -> Params {
        Params {
            matrix: matrix.start as u32,
            rows: matrix.rows as u32,
            cols: matrix.cols as u32,
            ..self.params()
        }
    }

    fn dense(&mut self, matrix: &Matrix, input: u32, output: u32, skip: u32) {
        let params = Params {
            input,
            output,
            skip,
            ..self.matrix(matrix)
        };
        self.over_samples(Kernel::Dense, params, params.cols);
    }

    fn dense_back(&mut self, matrix: &Matrix, input: u32, output: u32, skip: u32) {
        let params = Params {
            input,
            output,
            skip,
            ..self.matrix(matrix)
        };
        self.over_samples(Kernel::DenseBack, params, params.rows - 1);
    }

    fn dense_gradient(&mut self, matrix: &Matrix, input: u32, d_out: u32, biased: bool) {
        let params = Params {
            input,
            output: d_out,
            a: biased as u32,
            ..self.matrix(matrix)
        };
        self.over_matrix(Kernel::DenseGradient, params);
    }

    fn table_gradient(&mut self, matrix: &Matrix, input: u32, hidden: u32) {
        let params = Params {
            input,
            kind: self.options.activation as u32,
            a: self.index.row_starts,
            b: self.index.row_samples,
            c: hidden,
            ..self.matrix(matrix)
        };
        self.over_matrix(Kernel::TableGradient, params);
    }

    fn over_samples(&mut self, kernel: Kernel, params: Params, cols: u32) {
        let groups = [cols.div_ceil(8), self.samples.div_ceil(8)];
        self.add(kernel, params, groups);
    }

    fn over_matrix(&mut self, kernel: Kernel, params: Params) {
        let groups = [params.cols.div_ceil(8), params.rows.div_ceil(8)];
        self.add(kernel, params, groups);
    }

    fn add(&mut self, kernel: Kernel, params: Params, groups: [u32; 2]) {
        self.steps.push(Dispatch {
            kernel,
            params,
            groups,
        });
    }
}
