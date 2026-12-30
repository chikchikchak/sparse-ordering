//! Scores a list of rules and says which pass, without fooling ourselves.
//!
//! The pass mark was fixed before the first search. The best of many rules is
//! partly the luckiest, so its own score is too optimistic. The number to
//! believe is the cross-validated one: split the families in two, choose the
//! best rule using one half, score it on the other, and average over many splits.

use crate::dataset::Matrix;
use crate::min_degree::{Options, order};
use crate::orderings::{Amd, Ordering};
use crate::rng::{Rng, random_perm};
use crate::rule::Rule;
use crate::stats::{family_bootstrap, geomean};
use crate::symbolic::{Score, score};
use anyhow::{Result, ensure};
use rayon::prelude::*;
use std::collections::BTreeSet;
use std::path::Path;

/// Average work relative to AMD, on original and on shuffled matrices alike.
pub const MAX_WORK: f64 = 0.95;
/// Work relative to AMD on the worst matrix.
pub const MAX_WORST: f64 = 1.5;

/// A matrix, and a shuffle seed (0 = original numbering).
type Job = (usize, u64);
/// Work and size relative to AMD.
type Ratios = (f64, f64);

/// One rule's results. The first index is the matrix.
struct Trial {
    rule: Rule,
    /// Work and size relative to AMD, original numbering.
    flops: Vec<f64>,
    nnz: Vec<f64>,
    /// The same on shuffled copies, averaged over the shuffles.
    shuffled_flops: Vec<f64>,
}

impl Trial {
    fn worst(&self) -> f64 {
        let all = self.flops.iter().chain(&self.shuffled_flops);
        all.copied().fold(0.0, f64::max)
    }

    /// Average work over the chosen matrices, both numberings counted equally.
    /// Infinite if one of them is too much worse than AMD.
    fn objective(&self, chosen: &[usize]) -> f64 {
        let both = || {
            chosen
                .iter()
                .flat_map(|&m| [self.flops[m], self.shuffled_flops[m]])
        };
        match both().any(|r| r > MAX_WORST) {
            true => f64::INFINITY,
            false => geomean(both()),
        }
    }

    fn passes(&self) -> bool {
        geomean(self.flops.iter().copied()) <= MAX_WORK
            && geomean(self.shuffled_flops.iter().copied()) <= MAX_WORK
            && self.worst() <= MAX_WORST
    }
}

pub fn run(matrices: &[Matrix], rules: &[Rule], seeds: usize, out: &Path) -> Result<()> {
    ensure!(seeds >= 1, "the pass mark needs at least one shuffle");
    ensure!(!rules.is_empty(), "no rules to try");
    let mut trials = evaluate(matrices, rules, seeds)?;
    let everything: Vec<usize> = (0..matrices.len()).collect();
    // Rules that fail on some matrix go last, but still in order of average.
    trials.sort_by(|a, b| {
        let key = |t: &Trial| (t.objective(&everything), geomean(t.flops.iter().copied()));
        key(a).partial_cmp(&key(b)).expect("ratios are never NaN")
    });
    write_csv(matrices, &trials, out)?;

    println!(
        "{} rules, {} matrices, {seeds} shuffles; relative to AMD, lower is better\n\
         pass: work <= {MAX_WORK} on both numberings, no matrix above {MAX_WORST}\n",
        rules.len(),
        matrices.len()
    );
    println!(
        "{:>7}{:>17}{:>10}{:>8}{:>8}       rule",
        "work", "95%", "shuffled", "nnz(L)", "worst"
    );
    for t in trials.iter().take(25) {
        let with_family: Vec<(&str, f64)> = (matrices.iter().zip(&t.flops))
            .map(|(m, &r)| (m.entry.family.as_str(), r))
            .collect();
        let (low, high) = family_bootstrap(&with_family);
        println!(
            "{:>7.3}   [{low:.3}, {high:.3}]{:>10.3}{:>8.3}{:>8.2}  {}  {}",
            geomean(t.flops.iter().copied()),
            geomean(t.shuffled_flops.iter().copied()),
            geomean(t.nnz.iter().copied()),
            t.worst(),
            if t.passes() { "pass" } else { "    " },
            t.rule
        );
    }
    let passing = trials.iter().filter(|t| t.passes()).count();
    println!("\n{passing} of {} rules pass", trials.len());
    if trials.len() > 1 {
        cross_validate(matrices, &trials);
    }
    Ok(())
}

fn evaluate(matrices: &[Matrix], rules: &[Rule], seeds: usize) -> Result<Vec<Trial>> {
    let mut jobs: Vec<(usize, u64)> = (0..matrices.len())
        .flat_map(|m| (0..=seeds as u64).map(move |s| (m, s)))
        .collect();
    jobs.sort_by_key(|&(m, _)| std::cmp::Reverse(matrices[m].entry.ref_amd_lnz));
    let one = |&(m, seed): &(usize, u64)| -> Result<(Job, Vec<Ratios>)> {
        let original = &matrices[m].graph;
        let shuffled = (seed > 0).then(|| original.relabel(&random_perm(original.n(), seed)));
        let g = shuffled.as_ref().unwrap_or(original);
        let amd = score(g, &Amd.order(g)?);
        let ratio = |s: Score| {
            let flops = s.flops as f64 / amd.flops as f64;
            (flops, s.nnz_l as f64 / amd.nnz_l as f64)
        };
        let ratios = (rules.par_iter())
            .map(|rule| ratio(score(g, &order(g, rule, &Options::default()))))
            .collect();
        Ok(((m, seed), ratios))
    };
    // The limit is the shared cache, not the cores: more threads are slower.
    let threads = std::thread::available_parallelism().map_or(1, |t| t.get().div_ceil(2));
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()?;
    let mut results: Vec<_> = pool.install(|| {
        jobs.par_iter()
            .with_max_len(1)
            .map(one)
            .collect::<Result<_>>()
    })?;
    results.sort_by_key(|r| r.0);

    let per_matrix: Vec<_> = results.chunks(seeds + 1).collect();
    Ok((rules.iter().enumerate())
        .map(|(i, &rule)| Trial {
            rule,
            flops: per_matrix.iter().map(|runs| runs[0].1[i].0).collect(),
            nnz: per_matrix.iter().map(|runs| runs[0].1[i].1).collect(),
            shuffled_flops: (per_matrix.iter())
                .map(|runs| geomean(runs[1..].iter().map(|r| r.1[i].0)))
                .collect(),
        })
        .collect())
}

fn cross_validate(matrices: &[Matrix], trials: &[Trial]) {
    const SPLITS: usize = 500;
    let families: BTreeSet<&str> = matrices.iter().map(|m| m.entry.family.as_str()).collect();
    let mut families: Vec<&str> = families.into_iter().collect();
    let mut rng = Rng::new(17);
    let mut scores = Vec::new();
    let mut in_sample = Vec::new();
    let mut nothing_safe = 0;
    let mut broke = 0;
    let mut picks = vec![0usize; trials.len()];
    for _ in 0..SPLITS {
        rng.shuffle(&mut families);
        let half: BTreeSet<&str> = families[..families.len() / 2].iter().copied().collect();
        let (choose, test): (Vec<usize>, Vec<usize>) =
            (0..matrices.len()).partition(|&m| half.contains(matrices[m].entry.family.as_str()));
        let (best, value) = (trials.iter().map(|t| t.objective(&choose)).enumerate())
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .expect("there is at least one rule");
        if value.is_infinite() {
            nothing_safe += 1;
            continue;
        }
        picks[best] += 1;
        in_sample.push(value);
        let t = &trials[best];
        scores.push(geomean(
            test.iter().flat_map(|&m| [t.flops[m], t.shuffled_flops[m]]),
        ));
        broke += usize::from(t.objective(&test).is_infinite());
    }
    if scores.is_empty() {
        println!("cross-validation: no rule was ever safe on half of the families");
        return;
    }
    let runs = scores.len();
    println!(
        "\nCross-validation over {SPLITS} splits: chosen on half the families, scored on the rest\n\
         work {:.3} on families not used to choose (looked like {:.3} on those used)\n\
         a matrix above {MAX_WORST} among the unseen ones in {:.0}% of splits",
        geomean(scores.iter().copied()),
        geomean(in_sample.iter().copied()),
        100.0 * broke as f64 / runs as f64
    );
    if nothing_safe > 0 {
        println!("no safe rule to choose in {nothing_safe} splits, left out");
    }
    let mut order: Vec<usize> = (0..trials.len()).filter(|&i| picks[i] > 0).collect();
    order.sort_by_key(|&i| std::cmp::Reverse(picks[i]));
    println!("chosen most often:");
    for &i in order.iter().take(5) {
        println!(
            "{:>5.0}%  {}",
            100.0 * picks[i] as f64 / runs as f64,
            trials[i].rule
        );
    }
}

fn write_csv(matrices: &[Matrix], trials: &[Trial], path: &Path) -> Result<()> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let mut w = csv::Writer::from_path(path)?;
    w.write_record([
        "rule",
        "matrix",
        "family",
        "flops",
        "nnz_l",
        "shuffled_flops",
    ])?;
    for t in trials {
        for (i, m) in matrices.iter().enumerate() {
            let number = |x: f64| format!("{x:.5}");
            w.write_record([
                t.rule.to_string(),
                m.entry.id(),
                m.entry.family.clone(),
                number(t.flops[i]),
                number(t.nnz[i]),
                number(t.shuffled_flops[i]),
            ])?;
        }
    }
    w.flush()?;
    Ok(())
}
