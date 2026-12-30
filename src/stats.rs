//! Statistics that separate a real gain from a lucky one.

use crate::rng::Rng;
use std::collections::BTreeMap;

pub fn geomean(ratios: impl IntoIterator<Item = f64>) -> f64 {
    let (sum, count) = ratios
        .into_iter()
        .fold((0.0, 0usize), |(s, c), r| (s + r.ln(), c + 1));
    (sum / count as f64).exp()
}

pub fn mean_sd(values: &[f64]) -> (f64, f64) {
    let n = values.len() as f64;
    let mean = values.iter().sum::<f64>() / n;
    let ss: f64 = values.iter().map(|v| (v - mean).powi(2)).sum();
    (mean, (ss / (n - 1.0).max(1.0)).sqrt())
}

/// Expected best (smallest) of `k` runs drawn without replacement from
/// `samples`. Averages over every possible draw, so it does not depend on
/// which seeds happened to come first.
pub fn expected_best_of(samples: &[f64], k: usize) -> f64 {
    let n = samples.len();
    assert!((1..=n).contains(&k));
    let mut sorted = samples.to_vec();
    sorted.sort_by(f64::total_cmp);
    // `reach` is the chance that the best run is sorted[i] or worse.
    let mut reach = 1.0;
    let mut expected = 0.0;
    for (i, value) in sorted.iter().enumerate().take(n - k + 1) {
        let hit = k as f64 / (n - i) as f64;
        expected += reach * hit * value;
        reach *= 1.0 - hit;
    }
    expected
}

/// 95% interval for a geometric mean, resampling whole families because
/// matrices from one family are not independent evidence.
pub fn family_bootstrap(ratios: &[(&str, f64)]) -> (f64, f64) {
    const ROUNDS: usize = 4000;
    let mut families: BTreeMap<&str, (f64, f64)> = BTreeMap::new();
    for &(family, ratio) in ratios {
        let f = families.entry(family).or_default();
        f.0 += ratio.ln();
        f.1 += 1.0;
    }
    let families: Vec<(f64, f64)> = families.into_values().collect();
    let mut rng = Rng::new(1);
    let mut means: Vec<f64> = (0..ROUNDS)
        .map(|_| {
            let (sum, count) = (0..families.len())
                .map(|_| families[rng.below(families.len())])
                .fold((0.0, 0.0), |a, f| (a.0 + f.0, a.1 + f.1));
            f64::exp(sum / count)
        })
        .collect();
    means.sort_by(f64::total_cmp);
    (means[ROUNDS / 40], means[ROUNDS - 1 - ROUNDS / 40])
}
