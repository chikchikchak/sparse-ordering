//! Experiments on closing the gap to METIS: quality and time side by side, by
//! problem size.

use crate::dataset::Matrix;
use crate::dissect;
use crate::dissect::Settings;
use crate::graph::{Graph, Perm};
use crate::orderings::{self, Amd, Ordering};
use crate::rng::random_perm;
use crate::stats::geomean;
use crate::symbolic::score;
use anyhow::{Context, Result, bail};
use rayon::prelude::*;
use std::time::Instant;

pub type Method = Box<dyn Fn(&Graph) -> Result<Perm> + Sync>;

/// Any name that `orderings::named` knows, or `cut` with any settings to change, such
/// as `cut:smallest=500:slack=0.2`. `cut:threads` runs in parallel.
fn method(name: &str) -> Result<Method> {
    let mut parts = name.split(':');
    if parts.next() != Some("cut") {
        let o = orderings::named(name)?;
        return Ok(Box::new(move |g| o.order(g)));
    }
    let mut set = Settings::default();
    let mut parallel = false;
    for part in parts {
        let (key, value) = part.split_once('=').unwrap_or((part, "1"));
        let number: f64 = value
            .parse()
            .with_context(|| format!("bad number in {part}"))?;
        match key {
            "smallest" => set.smallest = number as i64,
            "flat" => set.flat = number as usize,
            "group" => set.group = number,
            "tries" => set.tries = number as usize,
            "passes" => set.passes = number as usize,
            "patience" => set.patience = number as usize,
            "skew" => set.skew = number,
            "slack" => set.slack = number,
            "threads" => parallel = true,
            _ => bail!("unknown setting {key}"),
        }
    }
    Ok(Box::new(move |g| Ok(dissect::order(g, &set, parallel))))
}

/// One ordering of one matrix, or its ratios to AMD.
#[derive(Clone, Copy)]
struct Run {
    flops: f64,
    /// Seconds to compute the ordering.
    order: f64,
    /// Seconds for a whole solve, partly estimated.
    total: f64,
}

/// Seconds for everything after ordering, with faer and one thread: a fit to the
/// `solver-timing` results of 101 matrices. Between orderings of the same matrix
/// it is off by about 10%.
fn solve_seconds(g: &Graph, flops: f64) -> f64 {
    let (n, nnz) = (g.n() as f64, (g.adj().len() + g.n()) as f64);
    5.7e-12 * flops + 2.2e-9 * (flops * flops * n).cbrt() + 1.1e-7 * n + 1.4e-8 * nnz
}

/// AMD, and then the named methods.
pub fn methods(names: &[String]) -> Result<Vec<Method>> {
    let mut methods: Vec<Method> = vec![Box::new(|g| Amd.order(g))];
    for name in names {
        methods.push(method(name)?);
    }
    Ok(methods)
}

/// Runs each method on each matrix, as is and in `seeds` other numberings, and averages over those.
pub fn run(
    matrices: &[Matrix],
    names: &[String],
    methods: &[Method],
    repeats: usize,
    seeds: u64,
) -> Result<()> {
    let mut chosen: Vec<&Matrix> = matrices.iter().collect();
    chosen.sort_by_key(|m| std::cmp::Reverse(m.entry.ref_amd_flops));
    let one = |m: &Matrix, seed: u64| -> Result<Vec<Run>> {
        let relabelled = (seed > 0).then(|| m.graph.relabel(&random_perm(m.graph.n(), seed)));
        let g = relabelled.as_ref().unwrap_or(&m.graph);
        let start = Run {
            flops: 0.0,
            order: f64::INFINITY,
            total: 0.0,
        };
        let mut result = vec![start; methods.len()];
        let begin = Instant::now();
        // Take turns, so that a slow spell of the machine hits all alike, and
        // leave out the first round if timing.
        for round in 0..=repeats {
            for (f, best) in methods.iter().zip(&mut result) {
                let clock = Instant::now();
                let perm = f(g)?;
                let took = clock.elapsed().as_secs_f64();
                if round == 0 {
                    best.flops = score(g, &perm).flops as f64;
                }
                if round > 0 || repeats == 0 {
                    best.order = best.order.min(took);
                }
            }
            // Slow ones are less noisy.
            if round >= 2 && begin.elapsed().as_secs_f64() > 1.0 {
                break;
            }
        }
        for run in &mut result {
            run.total = run.order + solve_seconds(g, run.flops);
        }
        Ok(result)
    };
    let jobs: Vec<(usize, u64)> = (0..chosen.len())
        .flat_map(|m| (0..=seeds).map(move |s| (m, s)))
        .collect();
    let runs: Vec<_> = if repeats > 0 {
        jobs.iter()
            .map(|&(m, s)| one(chosen[m], s))
            .collect::<Result<_>>()?
    } else {
        // Quality only. Half the cores: the limit is the shared cache.
        let pool = rayon::ThreadPoolBuilder::new().num_threads(6).build()?;
        pool.install(|| {
            (jobs.par_iter().with_max_len(1))
                .map(|&(m, s)| one(chosen[m], s))
                .collect::<Result<_>>()
        })?
    };
    // The runs of one matrix; the first is the numbering it came in.
    let runs: Vec<&[Vec<Run>]> = runs.chunks(seeds as usize + 1).collect();
    // Method `k` relative to AMD, averaged.
    let mean = |k: usize, runs: &[&[Vec<Run>]]| {
        let of = |f: fn(&Run) -> f64| {
            geomean((runs.iter().copied().flatten()).map(|r| f(&r[k]) / f(&r[0])))
        };
        Run {
            flops: of(|x| x.flops),
            order: of(|x| x.order),
            total: of(|x| x.total),
        }
    };

    println!("relative to AMD: flops / ordering time / estimated time of a whole solve\n");
    for (i, n) in names.iter().enumerate() {
        println!("  [{i}] {n}");
    }
    print!("\n{:<32}{:>9}{:>8}", "", "AMD", "ms");
    for i in 0..names.len() {
        print!("{:>18}", format!("[{i}]"));
    }
    println!();
    for (m, runs) in chosen.iter().zip(&runs) {
        let amd = runs[0][0];
        print!(
            "{:<32}{:>9.1e}{:>8.1}",
            m.entry.id(),
            amd.flops,
            amd.order * 1e3
        );
        for k in 1..=names.len() {
            let r = mean(k, &[runs]);
            print!("{:>7.2} {:>5.1} {:>4.2}", r.flops, r.order, r.total);
        }
        println!();
    }
    for (title, low, high) in [
        ("large", 5e9, f64::MAX),
        ("medium", 1e8, 5e9),
        ("small", 0.0, 1e8),
        ("all", 0.0, f64::MAX),
    ] {
        let some = runs.iter().filter(|r| (low..high).contains(&r[0][0].flops));
        let some: Vec<_> = some.copied().collect();
        if some.is_empty() {
            continue;
        }
        for (what, numberings) in [("as is", 0..1), ("shuffled", 1..seeds as usize + 1)] {
            if numberings.is_empty() {
                continue;
            }
            let part: Vec<_> = some.iter().map(|r| &r[numberings.clone()]).collect();
            print!("{:<49}", format!("{title} ({}), {what}", some.len()));
            for k in 1..=names.len() {
                let r = mean(k, &part);
                print!("{:>7.3} {:>4.1} {:>5.3}", r.flops, r.order, r.total);
            }
            println!();
        }
    }
    Ok(())
}
