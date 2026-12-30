//! Quick comparison of AMD variants: quality only, in parallel.
//!
//! Each variant is compared with stock AMD twice: on the matrices as they come,
//! and on randomly renumbered copies, where both start from the same copy. A
//! better rule should win both ways. One that wins only on the original
//! numbering may owe it to a lucky match with these particular files.

use crate::dataset::Matrix;
use crate::orderings::{Amd, Ordering};
use crate::rng::random_perm;
use crate::stats::{family_bootstrap, geomean};
use crate::symbolic::{Score, score};
use crate::variants::Variant;
use anyhow::Result;
use rayon::prelude::*;
use std::fmt::Write as _;

pub fn run(matrices: &[Matrix], variants: &[Variant], seeds: usize) -> Result<String> {
    // Biggest first, so that no core is left finishing a large one alone.
    let mut jobs: Vec<(usize, u64)> = (0..matrices.len())
        .flat_map(|m| (0..=seeds as u64).map(move |s| (m, s)))
        .collect();
    jobs.sort_by_key(|&(m, _)| std::cmp::Reverse(matrices[m].entry.ref_amd_lnz));

    // For each matrix and seed (0 = as is): stock, then every variant.
    // The limit is the shared cache, not the cores: more threads are slower.
    let threads = std::thread::available_parallelism().map_or(1, |t| t.get().div_ceil(2));
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()?;
    let one = |&(m, seed): &(usize, u64)| -> Result<((usize, u64), Vec<Score>)> {
        let original = &matrices[m].graph;
        let shuffled = (seed > 0).then(|| original.relabel(&random_perm(original.n(), seed)));
        let g = shuffled.as_ref().unwrap_or(original);
        let mut scores = vec![score(g, &Amd.order(g)?)];
        for v in variants {
            scores.push(score(g, &v.order(g)?));
        }
        Ok(((m, seed), scores))
    };
    let mut results: Vec<_> = pool.install(|| {
        jobs.par_iter()
            .with_max_len(1)
            .map(one)
            .collect::<Result<_>>()
    })?;
    results.sort_by_key(|r| r.0);

    let mut out = String::new();
    let _ = writeln!(
        out,
        "{} matrices; ratios to stock AMD on the same input, lower is better\n\
         [95% interval over families], number of matrices improved\n",
        matrices.len()
    );
    for (title, shuffled) in [("original numbering", false), ("shuffled", true)] {
        if shuffled && seeds == 0 {
            continue;
        }
        let heading = if shuffled {
            format!("{title}, mean of {seeds}")
        } else {
            title.to_string()
        };
        let _ = writeln!(out, "{heading:<26}{:>28}{:>34}", "nnz(L)", "flops");
        for (i, v) in variants.iter().enumerate() {
            let _ = write!(out, "{:<18}", v.name());
            let mut worst = (0.0, String::new());
            for metric in [|s: &Score| s.nnz_l as f64, |s: &Score| s.flops as f64] {
                let ratios: Vec<(&str, f64)> = (results.chunks(seeds + 1).zip(matrices))
                    .map(|(runs, matrix)| {
                        let runs = if shuffled { &runs[1..] } else { &runs[..1] };
                        let ratio =
                            geomean(runs.iter().map(|r| metric(&r.1[i + 1]) / metric(&r.1[0])));
                        (matrix.entry.family.as_str(), ratio)
                    })
                    .collect();
                let (low, high) = family_bootstrap(&ratios);
                let wins = ratios.iter().filter(|r| r.1 < 1.0).count();
                let _ = write!(
                    out,
                    "{:>10.3} [{low:.3}, {high:.3}] {wins:>3} better",
                    geomean(ratios.iter().map(|r| r.1))
                );
                // Ends up holding the flops, the metric that comes last.
                worst = (ratios.iter().zip(matrices))
                    .map(|(r, m)| (r.1, m.entry.id()))
                    .fold((0.0, String::new()), |a, b| if b.0 > a.0 { b } else { a });
            }
            let _ = writeln!(out, "   worst {:.2} ({})", worst.0, worst.1);
        }
        let _ = writeln!(out);
    }
    Ok(out)
}
