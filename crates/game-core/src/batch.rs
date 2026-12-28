use crate::encoder::Encoding;
use crate::layout::{CLUSTER_TABLE, Shape};

//
//
//
//
// Example

#[derive(Clone, Debug, PartialEq)]
pub struct Example {
    pub encoding: Encoding,
    pub legal: Vec<bool>,
    pub targets: Vec<f32>,
    pub weight: f32,
}

//
//
//
//
// Batch

#[derive(Clone, Debug)]
pub struct Batch<'a> {
    shape: &'a Shape,
    pub row_ends: Vec<usize>,
    pub rows: Vec<u32>,
    pub clusters: Vec<u32>,
    pub numbers: Vec<f32>,
    pub legal: Vec<bool>,
    pub targets: Vec<f32>,
    pub weights: Vec<f32>,
}

impl<'a> Batch<'a> {
    pub fn new(shape: &'a Shape) -> Self {
        Self {
            shape,
            row_ends: vec![],
            rows: vec![],
            clusters: vec![],
            numbers: vec![],
            legal: vec![],
            targets: vec![],
            weights: vec![],
        }
    }

    pub fn len(&self) -> usize {
        self.row_ends.len()
    }

    pub fn is_empty(&self) -> bool {
        self.row_ends.is_empty()
    }

    pub fn rows_of(&self, sample: usize) -> &[u32] {
        let start = if sample == 0 {
            0
        } else {
            self.row_ends[sample - 1]
        };
        &self.rows[start..self.row_ends[sample]]
    }

    pub fn push(&mut self, encoding: &Encoding, legal: &[bool]) {
        assert_eq!(
            legal.len(),
            self.shape.actions as usize,
            "wrong legal mask length"
        );
        assert!(legal.contains(&true), "no legal action");
        let mut cluster = None;
        for feature in &encoding.rows {
            let (table, sizes) = (feature.table as usize, &self.shape.table_rows);
            assert!(
                feature.idx < sizes[table],
                "feature index outside its table"
            );
            if table == CLUSTER_TABLE {
                assert!(cluster.is_none(), "more than one cluster row");
                cluster = Some(feature.idx);
            }
            self.rows
                .push(sizes[..table].iter().sum::<u32>() + feature.idx);
        }
        self.clusters.push(cluster.expect("no cluster row"));
        if self.shape.numbers > 0 {
            let numbers = self.shape.numbers as usize;
            assert_eq!(encoding.numbers.len(), numbers, "wrong number count");
            let scaled = encoding.numbers.iter().map(|n| *n as f32 / 255.0);
            self.numbers.extend(scaled);
        }
        self.legal.extend_from_slice(legal);
        self.row_ends.push(self.rows.len());
    }

    pub fn push_example(&mut self, example: &Example) {
        assert_eq!(
            example.targets.len(),
            self.shape.actions as usize,
            "wrong target length"
        );
        self.push(&example.encoding, &example.legal);
        self.targets.extend_from_slice(&example.targets);
        self.weights.push(example.weight);
    }

    pub fn require_targets(&self) {
        assert!(!self.is_empty(), "empty training batch");
        assert_eq!(self.weights.len(), self.len(), "examples without targets");
        assert!(self.total_weight() > 0.0, "batch has no weight");
    }

    pub fn total_weight(&self) -> f32 {
        self.weights.iter().sum()
    }
}
