//! Reads the sparsity pattern of a Matrix Market coordinate file. Values are
//! ignored, so explicitly stored zeros count as entries.

use crate::graph::Graph;
use anyhow::{Context, Result, bail, ensure};
use std::io::BufRead;

pub struct Parsed {
    pub graph: Graph,
    /// Number of entry lines in the file.
    pub stored: usize,
}

pub fn read(reader: impl BufRead) -> Result<Parsed> {
    let mut lines = reader.lines();
    let header = lines.next().context("empty file")??.to_ascii_lowercase();
    let words: Vec<&str> = header.split_whitespace().collect();
    match words.as_slice() {
        ["%%matrixmarket", "matrix", "coordinate", _, _] => {}
        _ => bail!("unsupported Matrix Market header: {header:?}"),
    }

    let mut size = None;
    let mut entries = Vec::new();
    for line in lines {
        let line = line?;
        let line = line.trim();
        if line.is_empty() || line.starts_with('%') {
            continue;
        }
        let mut fields = line.split_ascii_whitespace();
        let mut number = |what: &str| -> Result<usize> {
            fields
                .next()
                .and_then(|w| w.parse().ok())
                .with_context(|| format!("bad {what} in line {line:?}"))
        };
        let (a, b) = (number("row")?, number("column")?);
        match size {
            None => {
                ensure!(a == b, "matrix is {a}x{b}, not square");
                ensure!(a <= i32::MAX as usize, "matrix too large");
                let count = number("entry count")?;
                entries.reserve(count.min(1 << 24));
                size = Some((a, count));
            }
            Some((n, _)) => {
                ensure!(
                    (1..=n).contains(&a) && (1..=n).contains(&b),
                    "entry ({a}, {b}) is outside a {n}x{n} matrix"
                );
                entries.push((a as u32 - 1, b as u32 - 1));
            }
        }
    }
    let (n, count) = size.context("missing size line")?;
    ensure!(
        entries.len() == count,
        "size line promises {count} entries, found {}",
        entries.len()
    );
    Ok(Parsed {
        graph: Graph::from_entries(n, &entries)?,
        stored: count,
    })
}
