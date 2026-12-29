use crate::batch::Batch;
use crate::options::OutputOptions;

//
//
//
//
// Policy

impl OutputOptions {
    pub fn policy(&self, scores: &[f32], legal: &[bool]) -> Vec<f32> {
        match *self {
            Self::Regret => regret_policy(scores, legal),
            Self::Softmax { cutoff } => {
                let mut policy = softmax(scores, legal);
                let highest = policy.iter().copied().fold(0.0, f32::max);
                let floor = cutoff.min(highest);
                policy
                    .iter_mut()
                    .filter(|p| **p < floor)
                    .for_each(|p| *p = 0.0);
                normalize(&mut policy);
                policy
            }
            Self::PolicyValue { .. } => {
                let mut policy = vec![0.0];
                policy.extend(softmax(&scores[1..], &legal[1..]));
                policy
            }
        }
    }

    pub fn loss(&self, batch: &Batch, scores: &[f32]) -> f32 {
        batch.require_targets();
        let actions = scores.len() / batch.len();
        let losses = (0..batch.len()).map(|i| {
            let range = i * actions..(i + 1) * actions;
            let (scores, targets) = (&scores[range.clone()], &batch.targets[range.clone()]);
            batch.weights[i] * self.sample_loss(scores, targets, &batch.legal[range])
        });
        losses.sum::<f32>() / batch.total_weight()
    }

    fn sample_loss(&self, scores: &[f32], targets: &[f32], legal: &[bool]) -> f32 {
        let policy = match self {
            Self::Regret => vec![],
            Self::Softmax { .. } => softmax(scores, legal),
            Self::PolicyValue { .. } => self.policy(scores, legal),
        };
        let cross_entropy = |i: usize| -targets[i] * policy[i].max(f32::MIN_POSITIVE).ln();
        let action_loss = |i: usize| match self {
            Self::Regret => 0.5 * (scores[i] - targets[i]).powi(2),
            Self::PolicyValue { value_weight } if i == 0 => {
                value_weight * 0.5 * (scores[0].tanh() - targets[0]).powi(2)
            }
            _ => cross_entropy(i),
        };
        (0..scores.len())
            .filter(|i| legal[*i])
            .map(action_loss)
            .sum()
    }
}

pub fn softmax(scores: &[f32], legal: &[bool]) -> Vec<f32> {
    let slots: Vec<usize> = (0..scores.len()).filter(|i| legal[*i]).collect();
    let highest = slots.iter().map(|i| scores[*i]).fold(f32::MIN, f32::max);
    let mut policy = vec![0.0; scores.len()];
    for i in slots {
        policy[i] = (scores[i] - highest).exp();
    }
    normalize(&mut policy);
    policy
}

fn regret_policy(scores: &[f32], legal: &[bool]) -> Vec<f32> {
    let mut policy: Vec<f32> = scores
        .iter()
        .zip(legal)
        .map(|(s, ok)| if *ok { s.max(0.0) } else { 0.0 })
        .collect();
    if policy.iter().all(|p| *p == 0.0) {
        let best = (0..scores.len())
            .filter(|i| legal[*i])
            .max_by(|a, b| scores[*a].total_cmp(&scores[*b]))
            .expect("no legal action");
        policy[best] = 1.0;
    }
    normalize(&mut policy);
    policy
}

fn normalize(policy: &mut [f32]) {
    let total: f32 = policy.iter().sum();
    policy.iter_mut().for_each(|p| *p /= total);
}

//
//
//
//
// Tests

#[cfg(test)]
#[path = "output_test.rs"]
mod tests;
