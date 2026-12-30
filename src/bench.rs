//! Runs every ordering on a split and reports quality against AMD, against
//! lucky AMD, and against lucky AMD given the same amount of time.

use crate::dataset::{Matrix, Split};
use crate::orderings::{Amd, Ordering, contenders, shuffled_amd};
use crate::stats::{expected_best_of, family_bootstrap, geomean, mean_sd};
use crate::symbolic::{Score, score};
use crate::variants::Variant;
use anyhow::{Result, ensure};
use rayon::prelude::*;
use std::collections::BTreeSet;
use std::fmt::Write as _;
use std::fs;
use std::path::Path;
use std::time::Instant;

/// One ordering on one matrix.
struct Run {
    score: Score,
    /// Fastest of a few repeats; ordering only, scoring excluded.
    seconds: f64,
}

struct Row<'a> {
    matrix: &'a Matrix,
    amd: Run,
    /// One score per shuffle seed.
    shuffled: Vec<Score>,
    /// What one best-of-k attempt costs: shuffle, order and score.
    shuffled_seconds: f64,
    /// Same order as [`contenders`].
    others: Vec<Run>,
}

#[derive(Clone, Copy)]
enum Metric {
    Fill,
    Flops,
}

impl Metric {
    fn of(self, s: &Score) -> f64 {
        match self {
            Metric::Fill => s.nnz_l as f64,
            Metric::Flops => s.flops as f64,
        }
    }
}

pub fn run(
    matrices: &[Matrix],
    extra: Vec<Variant>,
    split: Split,
    seeds: usize,
    out: &Path,
) -> Result<()> {
    ensure!(seeds >= 2, "need at least 2 shuffles to measure luck");
    let mut methods = contenders();
    methods.extend(extra.into_iter().map(|v| Box::new(v) as Box<dyn Ordering>));
    let rows = measure(matrices, &methods, seeds)?;
    let names: Vec<&str> = methods.iter().map(|m| m.name()).collect();
    let report = render(&rows, &names, split);
    print!("{report}");
    fs::create_dir_all(out)?;
    fs::write(out.join(format!("{}-report.txt", split.name())), &report)?;
    write_csv(
        &rows,
        &names,
        &out.join(format!("{}-scores.csv", split.name())),
    )?;
    println!("\nwritten to {}", out.display());
    Ok(())
}

fn measure<'a>(
    matrices: &'a [Matrix],
    methods: &[Box<dyn Ordering>],
    seeds: usize,
) -> Result<Vec<Row<'a>>> {
    // Quality does not depend on load, so score shuffles on all cores.
    let jobs: Vec<(usize, u64)> = (0..matrices.len())
        .flat_map(|m| (1..=seeds as u64).map(move |s| (m, s)))
        .collect();
    let shuffled: Vec<Score> = (jobs.par_iter())
        .map(|&(m, seed)| {
            let g = &matrices[m].graph;
            Ok(score(g, &shuffled_amd(g, seed)?))
        })
        .collect::<Result<_>>()?;

    // Times do depend on load, so everything timed runs alone.
    (matrices.iter().zip(shuffled.chunks(seeds)))
        .map(|(matrix, shuffled)| {
            let g = &matrix.graph;
            let timed = |method: &dyn Ordering| -> Result<Run> {
                let (perm, seconds) = fastest(|| method.order(g))?;
                Ok(Run {
                    score: score(g, &perm),
                    seconds,
                })
            };
            let (again, shuffled_seconds) = fastest(|| {
                let perm = shuffled_amd(g, 1)?;
                let s = score(g, &perm);
                Ok((perm, s))
            })?;
            ensure!(
                again.1 == shuffled[0],
                "{}: AMD is not deterministic",
                matrix.entry.id()
            );
            Ok(Row {
                matrix,
                amd: timed(&Amd)?,
                shuffled: shuffled.to_vec(),
                shuffled_seconds,
                others: methods
                    .iter()
                    .map(|m| timed(m.as_ref()))
                    .collect::<Result<_>>()?,
            })
        })
        .collect()
}

/// Repeats up to 5 times or 0.15 s; keeps the fastest and insists that all
/// repeats return the same thing.
fn fastest<T: PartialEq>(mut job: impl FnMut() -> Result<T>) -> Result<(T, f64)> {
    let mut best = f64::INFINITY;
    let mut total = 0.0;
    let mut first: Option<T> = None;
    for _ in 0..5 {
        let start = Instant::now();
        let value = job()?;
        let took = start.elapsed().as_secs_f64();
        best = best.min(took);
        total += took;
        match &first {
            None => first = Some(value),
            Some(v) => ensure!(*v == value, "an ordering gave two different results"),
        }
        if total > 0.15 {
            break;
        }
    }
    Ok((first.expect("ran at least once"), best))
}

/// Expected result of running AMD once as is, then on `extra` shuffles, and
/// keeping the best. The unshuffled run must be included: real matrices arrive
/// in a meaningful order and AMD does better on it than on a shuffled one, so
/// shuffles alone would be too easy to beat.
fn lucky_amd(row: &Row, metric: Metric, extra: usize) -> f64 {
    let plain = metric.of(&row.amd.score);
    if extra == 0 {
        return plain;
    }
    let samples: Vec<f64> = row
        .shuffled
        .iter()
        .map(|s| metric.of(s).min(plain))
        .collect();
    expected_best_of(&samples, extra)
}

/// How many shuffles fit in `seconds` after the plain AMD run.
fn extra_shuffles(row: &Row, seconds: f64) -> usize {
    let spare = (seconds - row.amd.seconds).max(0.0);
    (spare / row.shuffled_seconds) as usize
}

fn render(rows: &[Row], names: &[&str], split: Split) -> String {
    let seeds = rows[0].shuffled.len();
    let mut out = String::new();
    let families: BTreeSet<&str> = rows
        .iter()
        .map(|r| r.matrix.entry.family.as_str())
        .collect();
    let _ = writeln!(
        out,
        "{} split: {} matrices from {} families, {seeds} AMD shuffles each\n",
        split.name(),
        rows.len(),
        families.len()
    );

    // Per matrix.
    let _ = write!(
        out,
        "{:<32}{:>8}{:>9}{:>11}{:>8}{:>8}{:>8}{:>9}",
        "nnz(L) relative to AMD", "n", "nnz(A)", "AMD nnz(L)", "shuffle", "+-sd%", "best", "AMD ms"
    );
    for name in names {
        let _ = write!(out, "{name:>9}");
    }
    let _ = writeln!(out);
    for r in rows {
        let base = r.amd.score.nnz_l as f64;
        let ratios: Vec<f64> = r.shuffled.iter().map(|s| s.nnz_l as f64 / base).collect();
        let (mean, sd) = mean_sd(&ratios);
        let _ = write!(
            out,
            "{:<32}{:>8}{:>9}{:>11}{mean:>8.3}{:>8.2}{:>8.3}{:>9.2}",
            r.matrix.entry.id(),
            r.matrix.graph.n(),
            r.matrix.entry.nnz,
            r.amd.score.nnz_l,
            100.0 * sd / mean,
            ratios.iter().copied().fold(f64::INFINITY, f64::min),
            1e3 * r.amd.seconds
        );
        for o in &r.others {
            let _ = write!(out, "{:>9.3}", o.score.nnz_l as f64 / base);
        }
        let _ = writeln!(out);
    }

    // Overall. Every ratio: geometric mean over matrices, lower is better.
    let _ = writeln!(
        out,
        "\nGeometric means relative to AMD (lower is better), 95% interval over families\n\n\
         {:<28}{:>8}{:>18}{:>8}{:>18}{:>9}",
        "", "nnz(L)", "95%", "flops", "95%", "time"
    );
    let mut line =
        |label: &str, value: &dyn Fn(&Row, Metric) -> f64, time: &dyn Fn(&Row) -> f64| {
            let _ = write!(out, "{label:<28}");
            for metric in [Metric::Fill, Metric::Flops] {
                let ratios: Vec<(&str, f64)> = (rows.iter())
                    .map(|r| {
                        (
                            r.matrix.entry.family.as_str(),
                            value(r, metric) / metric.of(&r.amd.score),
                        )
                    })
                    .collect();
                let (low, high) = family_bootstrap(&ratios);
                let interval = format!("{low:.3}..{high:.3}");
                let _ = write!(
                    out,
                    "{:>8.3}{interval:>18}",
                    geomean(ratios.iter().map(|r| r.1))
                );
            }
            let _ = writeln!(
                out,
                "{:>8.2}x",
                geomean(rows.iter().map(|r| time(r) / r.amd.seconds))
            );
        };
    line("amd", &|r, m| m.of(&r.amd.score), &|r| r.amd.seconds);
    line(
        "amd on shuffled input",
        &|r, m| mean_sd(&r.shuffled.iter().map(|s| m.of(s)).collect::<Vec<_>>()).0,
        &|r| r.shuffled_seconds,
    );
    for k in [1, 2, 4, 8, 16, 32, 64].into_iter().filter(|&k| k <= seeds) {
        line(
            &format!("best of amd + {k} shuffles"),
            &|r, m| lucky_amd(r, m, k),
            &|r| r.amd.seconds + k as f64 * r.shuffled_seconds,
        );
    }
    for (i, name) in names.iter().enumerate() {
        line(name, &|r, m| m.of(&r.others[i].score), &|r| {
            r.others[i].seconds
        });
    }

    // The luck-controlled comparison.
    let _ = writeln!(
        out,
        "\nRelative to the best of AMD and as many shuffles as fit in the same time\n(below 1 = better than luck)\n"
    );
    for (i, name) in names.iter().enumerate().filter(|(_, n)| **n != "natural") {
        for (label, metric) in [("nnz(L)", Metric::Fill), ("flops", Metric::Flops)] {
            let ratios: Vec<(&str, f64)> = (rows.iter())
                .map(|r| {
                    let o = &r.others[i];
                    let luck = lucky_amd(r, metric, extra_shuffles(r, o.seconds).min(seeds));
                    (r.matrix.entry.family.as_str(), metric.of(&o.score) / luck)
                })
                .collect();
            let wins = ratios.iter().filter(|r| r.1 < 1.0).count();
            let (low, high) = family_bootstrap(&ratios);
            let _ = writeln!(
                out,
                "{name:<18}{label:<8}{:>8.3}   95% {low:.3}..{high:.3}   better on {wins} of {}",
                geomean(ratios.iter().map(|r| r.1)),
                rows.len()
            );
        }
        let capped = rows
            .iter()
            .filter(|r| extra_shuffles(r, r.others[i].seconds) > seeds);
        let _ = writeln!(
            out,
            "{:<18}had time for more than {seeds} shuffles on {} matrices (capped there)",
            "",
            capped.count()
        );
    }

    // How far the headline number moves by luck alone.
    let _ = writeln!(
        out,
        "\nNoise floor: the whole-benchmark score of plain AMD, one shuffle seed at a time\n"
    );
    for (label, metric) in [("nnz(L)", Metric::Fill), ("flops", Metric::Flops)] {
        let per_seed: Vec<f64> = (0..seeds)
            .map(|s| {
                geomean(
                    rows.iter()
                        .map(|r| metric.of(&r.shuffled[s]) / metric.of(&r.amd.score)),
                )
            })
            .collect();
        let (mean, sd) = mean_sd(&per_seed);
        let low = per_seed.iter().copied().fold(f64::INFINITY, f64::min);
        let high = per_seed.iter().copied().fold(0.0, f64::max);
        let _ = writeln!(
            out,
            "{label:<8}{mean:.4} +- {sd:.4}   range {low:.4}..{high:.4}"
        );
    }
    out
}

fn write_csv(rows: &[Row], names: &[&str], path: &Path) -> Result<()> {
    let mut w = csv::Writer::from_path(path)?;
    w.write_record([
        "matrix", "family", "category", "ordering", "seed", "nnz_l", "fill_in", "flops", "seconds",
    ])?;
    for r in rows {
        let e = &r.matrix.entry;
        let mut put = |ordering: &str, seed: String, s: &Score, seconds: String| {
            w.write_record([
                &e.id(),
                &e.family,
                &e.category,
                ordering,
                &seed,
                &s.nnz_l.to_string(),
                &s.fill_in.to_string(),
                &s.flops.to_string(),
                &seconds,
            ])
        };
        let secs = |s: f64| format!("{s:.6}");
        put("amd", String::new(), &r.amd.score, secs(r.amd.seconds))?;
        for (i, s) in r.shuffled.iter().enumerate() {
            // Only the first shuffle is timed.
            let time = if i == 0 {
                secs(r.shuffled_seconds)
            } else {
                String::new()
            };
            put("amd-shuffled", (i + 1).to_string(), s, time)?;
        }
        for (name, o) in names.iter().zip(&r.others) {
            put(name, String::new(), &o.score, secs(o.seconds))?;
        }
    }
    w.flush()?;
    Ok(())
}
