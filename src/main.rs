use anyhow::{Context, Result, ensure};
use clap::{Parser, Subcommand};
use ordbench::dataset::{Dataset, Split};
use ordbench::rule::Rule;
use ordbench::{bench, explain, gap, search, trial, variants, verify};
use std::path::PathBuf;

/// Exact fill-in benchmark for sparse matrix orderings.
#[derive(Parser)]
struct Cli {
    /// Directory holding manifest.csv and the downloaded matrices.
    #[arg(long, global = true, default_value = "data")]
    data: PathBuf,
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Download the matrices listed in the manifest.
    Fetch,
    /// Check the data and the scorer, including against SuiteSparse's numbers.
    Verify,
    /// Compare variants of AMD quickly: dev matrices, quality only, no timing.
    Try {
        /// Names from src/variants.rs; all of them if none are given.
        names: Vec<String>,
        /// Shuffled copies of each matrix to test on, besides the original.
        #[arg(long, default_value_t = 4)]
        seeds: usize,
    },
    /// Show how a variant works through one dev matrix, next to AMD.
    Explain {
        /// Matrix name, such as trdheim.
        matrix: String,
        /// Variant from src/variants.rs.
        variant: String,
    },
    /// Score many tunable rules (see src/rule.rs) against the pass mark.
    Search {
        /// Text file with one rule per line, such as `joined=0.9 per=1`.
        rules: PathBuf,
        #[arg(long, default_value_t = 2)]
        seeds: usize,
        /// Where to write the result of every rule on every matrix.
        #[arg(long, default_value = "results/search.csv")]
        out: PathBuf,
    },
    /// Compare methods with AMD by problem size: work and ordering time.
    Gap {
        /// `metis`, a name from variants.rs, or `cut` with settings to change, such
        /// as `cut:smallest=500:tries=1`.
        names: Vec<String>,
        /// Leave out matrices AMD needs fewer flops for.
        #[arg(long, default_value_t = 1e8)]
        least: f64,
        /// Leave out matrices AMD needs more flops for.
        #[arg(long, default_value_t = f64::INFINITY)]
        most: f64,
        /// Leave these out, by name.
        #[arg(long, value_delimiter = ',')]
        skip: Vec<String>,
        /// Timing repeats; the fastest counts. 0: quality only, in parallel, and
        /// the times mean nothing.
        #[arg(long, default_value_t = 0)]
        repeats: usize,
        /// Also average over this many other numberings of each matrix.
        #[arg(long, default_value_t = 0)]
        seeds: u64,
        #[arg(long, value_enum, default_value = "dev")]
        split: Split,
        /// Required for a hidden split; the reason is logged.
        #[arg(long, value_name = "REASON")]
        unlock_holdout: Option<String>,
    },
    /// Score all orderings and compare them with AMD.
    Bench {
        /// Also run this variant from src/variants.rs. Can be repeated.
        #[arg(long = "with", value_name = "VARIANT")]
        with: Vec<String>,
        #[arg(long, value_enum, default_value = "dev")]
        split: Split,
        /// Shuffled AMD runs per matrix.
        #[arg(long, default_value_t = 32)]
        seeds: usize,
        /// Required for a hidden split; the reason is logged.
        #[arg(long, value_name = "REASON")]
        unlock_holdout: Option<String>,
        /// Where to write the report and the raw scores.
        #[arg(long, default_value = "results")]
        out: PathBuf,
    },
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let data = Dataset::open(&cli.data)?;
    match cli.command {
        Command::Fetch => data.fetch(),
        Command::Verify => verify::run(&data),
        Command::Try { names, seeds } => {
            let variants = variants::select(&names)?;
            let report = trial::run(&data.load(Split::Dev, None)?, &variants, seeds)?;
            print!("{report}");
            Ok(())
        }
        Command::Explain { matrix, variant } => {
            let variants = variants::select(&[variant])?;
            let mut matrices = data.load(Split::Dev, None)?;
            matrices.retain(|m| m.entry.name == matrix);
            ensure!(!matrices.is_empty(), "no dev matrix is called {matrix:?}");
            explain::run(&matrices[0], &variants[0]);
            Ok(())
        }
        Command::Search { rules, seeds, out } => {
            let text = std::fs::read_to_string(&rules)
                .with_context(|| format!("cannot read {}", rules.display()))?;
            let rules = (text.lines().enumerate())
                .filter(|(_, line)| !line.trim_start().starts_with('#'))
                .map(|(i, line)| line.parse().with_context(|| format!("line {}", i + 1)))
                .collect::<Result<Vec<Rule>>>()?;
            search::run(&data.load(Split::Dev, None)?, &rules, seeds, &out)
        }
        Command::Gap {
            names,
            least,
            most,
            skip,
            repeats,
            seeds,
            split,
            unlock_holdout,
        } => {
            // Reject a mistyped name before unlocking anything.
            let methods = gap::methods(&names)?;
            let mut matrices = data.load(split, unlock_holdout.as_deref())?;
            matrices.retain(|m| {
                (least..most).contains(&(m.entry.ref_amd_flops as f64))
                    && !skip.contains(&m.entry.name)
            });
            gap::run(&matrices, &names, &methods, repeats, seeds)
        }
        Command::Bench {
            with,
            split,
            seeds,
            unlock_holdout,
            out,
        } => {
            // Reject a mistyped name before unlocking anything.
            let extra = match with.is_empty() {
                true => Vec::new(),
                false => variants::select(&with)?,
            };
            let matrices = data.load(split, unlock_holdout.as_deref())?;
            bench::run(&matrices, extra, split, seeds, &out)?;
            if !with.is_empty() {
                // One look at the holdout should answer everything, so also
                // compare on shuffled copies.
                let report = trial::run(&matrices, &variants::select(&with)?, 4)?;
                std::fs::write(out.join(format!("{}-shuffled.txt", split.name())), &report)?;
                print!("\n{report}");
            }
            Ok(())
        }
    }
}
