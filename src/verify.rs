//! Checks the scorer and the data before any number is trusted.

use crate::dataset::{Dataset, Matrix, Split};
use crate::graph::Graph;
use crate::min_degree::Options;
use crate::orderings::{Amd, Metis, Natural, Ordering, shuffled_amd, suitesparse_amd};
use crate::rng::random_perm;
use crate::symbolic::{Score, column_counts, column_counts_by_rows, score, score_from_counts};
use anyhow::{Result, ensure};
use rayon::prelude::*;
use std::collections::HashMap;

pub fn run(data: &Dataset) -> Result<()> {
    let all = data.load_all()?;
    println!(
        "ok    {} matrices match their checksums and manifest sizes",
        all.len()
    );

    let twins = lookalikes(&all);
    ensure!(
        twins.is_empty(),
        "same structure listed twice:\n  {}",
        twins.join("\n  ")
    );
    println!("ok    no two matrices have the same degree structure");

    // From here on only dev matrices are ordered or scored.
    let dev: Vec<&Matrix> = all.iter().filter(|m| m.entry.split == Split::Dev).collect();

    let checks: Vec<Vec<String>> = dev
        .par_iter()
        .map(|m| compare_counters(m))
        .collect::<Result<_>>()?;
    let bad: Vec<String> = checks.into_iter().flatten().collect();
    ensure!(
        bad.is_empty(),
        "the two counting methods disagree:\n  {}",
        bad.join("\n  ")
    );
    println!(
        "ok    both counting methods agree on {} matrices x 3 orders",
        dev.len()
    );

    compare_with_suitesparse(&dev)?;
    compare_engines(&dev)
}

/// The policy-driven engine must return the reference's permutation, not just
/// an equally good one, on every matrix and on shuffled copies.
fn compare_engines(dev: &[&Matrix]) -> Result<()> {
    const SHUFFLES: u64 = 3;
    let jobs: Vec<(&Matrix, u64)> = (dev.iter())
        .flat_map(|&m| (0..=SHUFFLES).map(move |seed| (m, seed)))
        .collect();
    let bad: Vec<String> = (jobs.par_iter())
        .map(|&(m, seed)| {
            let shuffled = (seed > 0).then(|| m.graph.relabel(&random_perm(m.graph.n(), seed)));
            let g = shuffled.as_ref().unwrap_or(&m.graph);
            let same = Amd.order(g)? == suitesparse_amd(g, &Options::default())?;
            Ok((!same).then(|| format!("{} with shuffle {seed}", m.entry.id())))
        })
        .collect::<Result<Vec<_>>>()?
        .into_iter()
        .flatten()
        .collect();
    ensure!(
        bad.is_empty(),
        "the swappable AMD differs from SuiteSparse AMD:\n  {}",
        bad.join("\n  ")
    );
    println!(
        "ok    the swappable AMD returns SuiteSparse's exact permutation on {} matrices x {} numberings",
        dev.len(),
        SHUFFLES + 1
    );
    Ok(())
}

fn compare_counters(m: &Matrix) -> Result<Vec<String>> {
    let g = &m.graph;
    // The slow counter visits all of L, so skip the natural order when that is huge.
    let natural = Natural.order(g)?;
    let third = if score(g, &natural).nnz_l < 200_000_000 {
        natural
    } else {
        shuffled_amd(g, 1)?
    };
    let mut bad = Vec::new();
    for (name, perm) in [
        ("amd", Amd.order(g)?),
        ("metis", Metis.order(g)?),
        ("third", third),
    ] {
        if column_counts(g, &perm) != column_counts_by_rows(g, &perm) {
            bad.push(format!("{} with {name}", m.entry.id()));
        }
    }
    Ok(bad)
}

/// SuiteSparse publishes nnz(L) and flops for its own AMD on every matrix.
fn compare_with_suitesparse(dev: &[&Matrix]) -> Result<()> {
    let scores: Vec<Score> = (dev.par_iter())
        .map(|m| {
            Ok(score_from_counts(
                &m.graph,
                &column_counts(&m.graph, &Amd.order(&m.graph)?),
            ))
        })
        .collect::<Result<_>>()?;
    let mut exact = 0;
    let mut worst: f64 = 0.0;
    for (m, s) in dev.iter().zip(&scores) {
        let e = &m.entry;
        if (s.nnz_l, s.flops) == (e.ref_amd_lnz, e.ref_amd_flops) {
            exact += 1;
            continue;
        }
        let off = s.nnz_l as f64 / e.ref_amd_lnz as f64 - 1.0;
        worst = worst.max(off.abs());
        println!(
            "      {:<32} nnz(L) {:>11} vs published {:>11} ({:+.2}%), flops {:+.2}%",
            e.id(),
            s.nnz_l,
            e.ref_amd_lnz,
            100.0 * off,
            100.0 * (s.flops as f64 / e.ref_amd_flops as f64 - 1.0)
        );
    }
    println!(
        "{}  AMD matches SuiteSparse's published nnz(L) and flops exactly on {exact} of {} matrices \
         (worst nnz(L) difference {:.2}%)",
        if exact == dev.len() { "ok  " } else { "note" },
        dev.len(),
        100.0 * worst
    );
    Ok(())
}

/// Pairs with equal size and equal sorted degree sequence.
fn lookalikes(all: &[Matrix]) -> Vec<String> {
    let degrees = |g: &Graph| {
        let mut d: Vec<usize> = (0..g.n()).map(|v| g.neighbours(v).len()).collect();
        d.sort_unstable();
        d
    };
    let mut seen: HashMap<Vec<usize>, String> = HashMap::new();
    let mut found = Vec::new();
    for m in all {
        let id = m.entry.id();
        if let Some(other) = seen.insert(degrees(&m.graph), id.clone()) {
            found.push(format!("{other} and {id}"));
        }
    }
    found
}
