//! Does less factorisation work mean less time? Solves `A x = b` with faer's
//! sparse Cholesky, giving it a different ordering each time.
//!
//! The collection is loaded as patterns only, so the values are made up: -1 off
//! the diagonal and `degree + 1` on it, which is positive definite. Cholesky
//! does not pivot, so the time depends on the pattern, not on the values.

use anyhow::{Context, Result, ensure};
use clap::Parser;
use faer::dyn_stack::{MemBuffer, MemStack};
use faer::perm::PermRef;
use faer::sparse::linalg::cholesky::{SymmetricOrdering, factorize_symbolic_cholesky};
use faer::sparse::{SparseColMat, SymbolicSparseColMat};
use faer::{Conj, Mat, Par, Side};
use ordbench::dataset::{Dataset, Split};
use ordbench::graph::{Graph, Perm};
use ordbench::orderings::{Amd, Metis, Ordering, named};
use ordbench::stats::{family_bootstrap, geomean};
use ordbench::symbolic::score;
use std::path::PathBuf;
use std::time::Instant;

/// Times sparse Cholesky with several orderings.
#[derive(Parser)]
struct Cli {
    #[arg(long, default_value = "data")]
    data: PathBuf,
    /// 1 runs sequentially.
    #[arg(long, default_value_t = 1)]
    threads: usize,
    /// Orderings to run besides AMD and METIS; `dissect-v1` is the first version
    /// of `dissect`.
    #[arg(long, value_delimiter = ',', default_value = "merged-fill,dissect")]
    with: Vec<String>,
    #[arg(long, value_enum, default_value = "dev")]
    split: Split,
    /// Required for a hidden split; the reason is logged.
    #[arg(long, value_name = "REASON")]
    unlock_holdout: Option<String>,
    /// Only these matrices, by name.
    #[arg(long, value_delimiter = ',')]
    only: Vec<String>,
    /// Leave these out, by name.
    #[arg(long, value_delimiter = ',')]
    skip: Vec<String>,
    /// Where to write every measurement; the thread count is added to the name.
    #[arg(long, default_value = "results")]
    out: PathBuf,
}

/// Seconds for each phase: ordering, symbolic, numeric, solve.
type Phases = [f64; 4];

struct Problem {
    /// Lower triangle.
    a: SparseColMat<u32, f64>,
    b: Mat<f64>,
}

impl Problem {
    fn new(graph: &Graph) -> Self {
        let n = graph.n();
        let mut starts = vec![0u32];
        let mut rows = Vec::with_capacity(n + graph.edges());
        let mut values = Vec::with_capacity(n + graph.edges());
        for v in 0..n {
            rows.push(v as u32);
            values.push(graph.neighbours(v).len() as f64 + 1.0);
            for &u in graph.neighbours(v).iter().filter(|&&u| u as usize > v) {
                rows.push(u as u32);
                values.push(-1.0);
            }
            starts.push(rows.len() as u32);
        }
        let pattern = SymbolicSparseColMat::new_checked(n, n, starts, None, rows);
        Problem {
            a: SparseColMat::new(pattern, values),
            b: Mat::from_fn(n, 1, |i, _| 1.0 + (i % 7) as f64),
        }
    }

    /// Largest error of `A x = b`, relative to the numbers that were added up
    /// (backward error). Comparing with `b` alone would blame the solver for the
    /// rounding in rows with thousands of entries.
    fn residual(&self, graph: &Graph, x: &Mat<f64>) -> f64 {
        (0..graph.n())
            .map(|v| {
                let list = graph.neighbours(v);
                let near = || list.iter().map(|&u| x[(u as usize, 0)]);
                let own = (list.len() as f64 + 1.0) * x[(v, 0)];
                let b = self.b[(v, 0)];
                let size = own.abs() + near().map(f64::abs).sum::<f64>() + b;
                (own - near().sum::<f64>() - b).abs() / size
            })
            .fold(0.0, f64::max)
    }

    /// One complete solve, timed.
    fn solve(&self, graph: &Graph, ordering: &dyn Ordering, par: Par) -> Result<Phases> {
        let clock = Instant::now();
        let order = ordering.order(graph)?;
        let ordered = clock.elapsed().as_secs_f64();

        let unsigned = |list: &[i32]| -> Vec<u32> { list.iter().map(|&v| v as u32).collect() };
        let (forward, inverse) = (unsigned(order.order()), unsigned(&order.inverse()));
        let clock = Instant::now();
        let symbolic = factorize_symbolic_cholesky(
            self.a.symbolic(),
            Side::Lower,
            SymmetricOrdering::Custom(PermRef::new_checked(&forward, &inverse, graph.n())),
            Default::default(),
        )
        .map_err(|e| anyhow::anyhow!("symbolic: {e:?}"))?;
        let analysed = clock.elapsed().as_secs_f64();

        // Written to beforehand, so that page faults are not part of the timing.
        let mut values = vec![1.0; symbolic.len_val()];
        let need = symbolic.factorize_numeric_llt_scratch::<f64>(par, Default::default());
        let mut memory = MemBuffer::new(need);
        let clock = Instant::now();
        let llt = symbolic
            .factorize_numeric_llt(
                &mut values,
                self.a.as_ref(),
                Side::Lower,
                Default::default(),
                par,
                MemStack::new(&mut memory),
                Default::default(),
            )
            .map_err(|e| anyhow::anyhow!("numeric: {e:?}"))?;
        let factored = clock.elapsed().as_secs_f64();

        let mut x = self.b.clone();
        let mut memory = MemBuffer::new(symbolic.solve_in_place_scratch::<f64>(1, par));
        let clock = Instant::now();
        llt.solve_in_place_with_conj(Conj::No, x.as_mut(), par, MemStack::new(&mut memory));
        let solved = clock.elapsed().as_secs_f64();

        let residual = self.residual(graph, &x);
        ensure!(residual < 1e-12, "wrong solution: residual {residual:.1e}");
        Ok([ordered, analysed, factored, solved])
    }
}

struct DissectV1;

impl Ordering for DissectV1 {
    fn name(&self) -> &'static str {
        "dissect-v1"
    }

    fn order(&self, graph: &Graph) -> Result<Perm> {
        let settings = dissect_v1::separator::Settings::default();
        Ok(dissect_v1::dissect::order(graph, &settings, false))
    }
}

struct Row {
    id: String,
    family: String,
    /// One per ordering: exact work, and the fastest time of each phase.
    runs: Vec<(u64, Phases)>,
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let par = match cli.threads {
        0 | 1 => Par::Seq,
        t => Par::rayon(t),
    };
    let mut orderings: Vec<Box<dyn Ordering>> = vec![Box::new(Amd)];
    for name in &cli.with {
        if name == DissectV1.name() {
            orderings.push(Box::new(DissectV1));
        } else {
            orderings.push(named(name)?);
        }
    }
    orderings.push(Box::new(Metis));

    let mut matrices = Dataset::open(&cli.data)?.load(cli.split, cli.unlock_holdout.as_deref())?;
    if !cli.only.is_empty() {
        matrices.retain(|m| cli.only.contains(&m.entry.name));
    }
    matrices.retain(|m| !cli.skip.contains(&m.entry.name));
    ensure!(!matrices.is_empty(), "no such matrix");

    let mut rows = Vec::new();
    for m in &matrices {
        let g = &m.graph;
        let problem = Problem::new(g);
        let mut best = vec![[f64::INFINITY; 4]; orderings.len()];
        // Take turns, so that a slow moment of the machine hits all orderings.
        let clock = Instant::now();
        for round in 0..7 {
            for (o, best) in orderings.iter().zip(&mut best) {
                let phases = problem
                    .solve(g, o.as_ref(), par)
                    .with_context(|| format!("{} with {}", m.entry.id(), o.name()))?;
                for (b, p) in best.iter_mut().zip(phases) {
                    *b = b.min(p);
                }
            }
            // At least twice, unless one round alone takes half a minute.
            let spent = clock.elapsed().as_secs_f64();
            if spent > 30.0 || (round >= 1 && spent > 1.5) {
                break;
            }
        }
        let work = orderings.iter().map(|o| Ok(score(g, &o.order(g)?).flops));
        let work: Vec<u64> = work.collect::<Result<_>>()?;
        rows.push(Row {
            id: m.entry.id(),
            family: m.entry.family.clone(),
            runs: work.into_iter().zip(best).collect(),
        });
    }

    let names: Vec<&str> = orderings.iter().map(|o| o.name()).collect();
    write_csv(&cli, &names, &rows)?;
    println!(
        "faer sparse Cholesky, {} thread(s), {} matrices",
        cli.threads.max(1),
        rows.len()
    );
    println!("Relative to AMD, lower is better; total = order + analyse + factorise + solve\n");
    let groups: [(&str, u64, u64); 4] = [
        ("all", 0, u64::MAX),
        ("small: AMD work below 1e8", 0, 100_000_000),
        ("medium", 100_000_000, 5_000_000_000),
        ("large: above 5e9", 5_000_000_000, u64::MAX),
    ];
    for (title, low, high) in groups {
        let part: Vec<&Row> = rows
            .iter()
            .filter(|r| (low..high).contains(&r.runs[0].0))
            .collect();
        if !part.is_empty() {
            summarise(title, &names, &part);
        }
    }
    Ok(())
}

fn summarise(title: &str, names: &[&str], rows: &[&Row]) {
    println!("{title} ({} matrices)", rows.len());
    println!(
        "{:<20}{:>7}{:>11}{:>18}{:>8}{:>18}{:>8}{:>14}",
        "", "work", "factorise", "95%", "total", "95%", "worst", "sum of totals"
    );
    let total = |p: &Phases| p.iter().sum::<f64>();
    for (i, name) in names.iter().enumerate() {
        let ratio = |f: &dyn Fn(&(u64, Phases)) -> f64| -> Vec<(&str, f64)> {
            rows.iter()
                .map(|r| (r.family.as_str(), f(&r.runs[i]) / f(&r.runs[0])))
                .collect()
        };
        let mean = |r: &[(&str, f64)]| geomean(r.iter().map(|x| x.1));
        let interval = |r: &[(&str, f64)]| {
            let (low, high) = family_bootstrap(r);
            format!("{low:.2}..{high:.2}")
        };
        let work = ratio(&|r| r.0 as f64);
        let factor = ratio(&|r| r.1[2]);
        let all = ratio(&|r| total(&r.1));
        println!(
            "{name:<20}{:>7.2}{:>11.2}{:>18}{:>8.2}{:>18}{:>8.2}{:>13.2}s",
            mean(&work),
            mean(&factor),
            interval(&factor),
            mean(&all),
            interval(&all),
            all.iter().map(|r| r.1).fold(0.0, f64::max),
            rows.iter().map(|r| total(&r.runs[i].1)).sum::<f64>()
        );
    }
    println!();
}

fn write_csv(cli: &Cli, names: &[&str], rows: &[Row]) -> Result<()> {
    std::fs::create_dir_all(&cli.out)?;
    let path = cli
        .out
        .join(format!("solver-{}-threads.csv", cli.threads.max(1)));
    let mut w = csv::Writer::from_path(path)?;
    w.write_record([
        "matrix",
        "family",
        "ordering",
        "flops",
        "order_s",
        "symbolic_s",
        "numeric_s",
        "solve_s",
    ])?;
    for r in rows {
        for (name, (work, phases)) in names.iter().zip(&r.runs) {
            let mut record = vec![
                r.id.clone(),
                r.family.clone(),
                name.to_string(),
                work.to_string(),
            ];
            record.extend(phases.iter().map(|s| format!("{s:.6}")));
            w.write_record(&record)?;
        }
    }
    w.flush()?;
    Ok(())
}
