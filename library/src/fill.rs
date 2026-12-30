//! Approximate minimum fill.

use crate::min_degree::{Policy, Variable};

/// Lowest `new fill / weight^(3/4)` first.
///
/// Plain fill (power 0) ignores that a heavy variable spreads its fill over many
/// eliminations; fill per vertex (power 1) favours heavy variables so much that
/// it keeps working next to the last pivot. It needs `merge_first`: otherwise
/// weights jump the first time a variable is touched, which has the same effect.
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

/// Pairs among `k` things.
pub fn pairs(k: usize) -> f64 {
    let k = k as u64; // `usize` may have 32 bits
    (k * k.saturating_sub(1) / 2) as f64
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn logarithmic_buckets_never_go_down() {
        let mut last = 0;
        for score in 0..100_000 {
            let b = logarithmic(score);
            assert!(b == last || b == last + 1, "gap or drop at {score}");
            last = b;
        }
        assert!(logarithmic(u64::MAX) < 2000);
    }
}
