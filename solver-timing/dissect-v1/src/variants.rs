//! The parts of last round's `variants.rs` and `rule.rs` that `dissect` needs.

use crate::min_degree::{Policy, Variable};

#[derive(Clone)]
pub struct MergedFill;

impl Policy for MergedFill {
    const COUNT_JOINED: bool = true;

    fn merge_first(&self) -> bool {
        true
    }

    fn bucket(&self, v: &Variable) -> usize {
        let fill = (pairs(v.degree) - v.joined as f64).max(0.0);
        let score = if v.weight == 1 {
            fill // the common case, and roots are slow
        } else {
            let root = (v.weight as f64).sqrt();
            fill / (root * root.sqrt())
        };
        // Eighths, so that dividing by the weight does not create false ties.
        logarithmic((score * 8.0) as u64)
    }
}

/// Buckets for scores too large to have one each: exact below 32, then 32 per
/// doubling. Never puts a larger score in a lower bucket.
pub fn logarithmic(score: u64) -> usize {
    const BITS: u32 = 5;
    if score < 1 << BITS {
        return score as usize;
    }
    let shift = score.ilog2() - BITS;
    ((shift as usize) << BITS) + (score >> shift) as usize
}

pub fn pairs(k: usize) -> f64 {
    (k * k.saturating_sub(1) / 2) as f64
}
