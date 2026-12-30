//! The matrix collection: manifest, download, checksums and the hidden split.

use crate::graph::Graph;
use crate::matrix_market;
use anyhow::{Context, Result, bail, ensure};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs;
use std::io::{BufReader, Write};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

const BASE_URL: &str = "https://sparse.tamu.edu/MM";
const MAX_DOWNLOAD: u64 = 200 << 20;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, clap::ValueEnum)]
#[serde(rename_all = "lowercase")]
pub enum Split {
    /// Look at these as much as you like.
    Dev,
    /// Hidden test set: only for confirming a finished algorithm. Used for
    /// `merged-fill`.
    Holdout,
    /// Second hidden test set, for `dissect`.
    Fresh,
    /// Third hidden test set, for `auto`.
    Final,
    /// The first three together: used up as hidden sets, so free for development.
    /// Not a value in the manifest.
    Known,
}

impl Split {
    pub fn name(self) -> &'static str {
        match self {
            Split::Dev => "dev",
            Split::Holdout => "holdout",
            Split::Fresh => "fresh",
            Split::Final => "final",
            Split::Known => "known",
        }
    }
}

#[derive(Clone, Debug, Deserialize)]
pub struct Entry {
    pub split: Split,
    pub group: String,
    pub name: String,
    pub family: String,
    pub category: String,
    pub n: usize,
    /// Nonzeros of the full (both triangles) matrix.
    pub nnz: usize,
    /// `nnz(L)` and flops that SuiteSparse itself publishes for AMD.
    pub ref_amd_lnz: u64,
    pub ref_amd_flops: u64,
}

impl Entry {
    pub fn id(&self) -> String {
        format!("{}/{}", self.group, self.name)
    }
}

pub struct Matrix {
    pub entry: Entry,
    pub graph: Graph,
}

#[derive(Serialize, Deserialize)]
struct Checksum {
    id: String,
    sha256: String,
}

pub struct Dataset {
    dir: PathBuf,
    pub entries: Vec<Entry>,
}

impl Dataset {
    pub fn open(dir: &Path) -> Result<Self> {
        let path = dir.join("manifest.csv");
        let entries = csv::Reader::from_path(&path)
            .with_context(|| format!("cannot open {}", path.display()))?
            .deserialize()
            .collect::<Result<Vec<Entry>, _>>()?;
        Ok(Dataset {
            dir: dir.to_owned(),
            entries,
        })
    }

    fn archive(&self, entry: &Entry) -> PathBuf {
        let file = format!("{}__{}.tar.gz", entry.group, entry.name);
        self.dir.join("raw").join(file)
    }

    fn checksums(&self) -> Result<BTreeMap<String, String>> {
        let path = self.dir.join("checksums.csv");
        if !path.exists() {
            return Ok(BTreeMap::new());
        }
        csv::Reader::from_path(path)?
            .deserialize()
            .map(|row| row.map(|c: Checksum| (c.id, c.sha256)).map_err(Into::into))
            .collect()
    }

    /// Downloads whatever is missing. Known checksums are enforced; unknown
    /// ones are recorded so that later downloads must match.
    pub fn fetch(&self) -> Result<()> {
        fs::create_dir_all(self.dir.join("raw"))?;
        let known = self.checksums()?;
        let missing: Vec<&Entry> = (self.entries.iter())
            .filter(|e| !self.archive(e).exists())
            .collect();
        println!(
            "{} of {} matrices to download",
            missing.len(),
            self.entries.len()
        );
        // Few connections: this is a free academic service.
        let pool = rayon::ThreadPoolBuilder::new().num_threads(4).build()?;
        let results: Vec<Result<()>> = pool.install(|| {
            (missing.par_iter())
                .map(|e| {
                    self.download(e, known.get(&e.id()))
                        .with_context(|| format!("downloading {}", e.id()))
                })
                .collect()
        });
        let failed = results.iter().filter_map(|r| r.as_ref().err());
        let failures: Vec<String> = failed.map(|e| format!("{e:#}")).collect();

        let mut all = known;
        for e in &self.entries {
            let path = self.archive(e);
            if path.exists() && !all.contains_key(&e.id()) {
                all.insert(e.id(), sha256(&fs::read(path)?));
            }
        }
        let mut out = csv::Writer::from_path(self.dir.join("checksums.csv"))?;
        for (id, sha256) in all {
            out.serialize(Checksum { id, sha256 })?;
        }
        out.flush()?;
        ensure!(failures.is_empty(), "failed:\n  {}", failures.join("\n  "));
        Ok(())
    }

    fn download(&self, entry: &Entry, expected: Option<&String>) -> Result<()> {
        let url = format!("{BASE_URL}/{}/{}.tar.gz", entry.group, entry.name);
        let bytes = ureq::get(&url)
            .call()?
            .body_mut()
            .with_config()
            .limit(MAX_DOWNLOAD)
            .read_to_vec()?;
        if let Some(expected) = expected {
            ensure!(sha256(&bytes) == *expected, "checksum mismatch");
        }
        parse_archive(entry, &bytes)?;
        // Rename last, so an interrupted run never leaves a partial archive.
        let path = self.archive(entry);
        let partial = path.with_extension("partial");
        fs::write(&partial, &bytes)?;
        fs::rename(&partial, &path)?;
        println!("  {} ({:.1} MB)", entry.id(), bytes.len() as f64 / 1e6);
        Ok(())
    }

    /// Loads one split. A hidden split needs a stated reason, which is logged.
    pub fn load(&self, split: Split, unlock: Option<&str>) -> Result<Vec<Matrix>> {
        if !matches!(split, Split::Dev | Split::Known) {
            let reason = unlock.map(str::trim).filter(|r| !r.is_empty());
            let Some(reason) = reason else {
                bail!(
                    "the {} set is locked: every look at it makes it less hidden.\n\
                     Pass --unlock-holdout \"<reason>\" to use it; the reason is logged.",
                    split.name()
                );
            };
            self.log_unlock(split, reason)?;
        }
        self.load_where(|e| match split {
            Split::Known => e.split != Split::Final,
            _ => e.split == split,
        })
    }

    /// Loads both splits, for integrity checks that score nothing.
    pub(crate) fn load_all(&self) -> Result<Vec<Matrix>> {
        self.load_where(|_| true)
    }

    fn load_where(&self, keep: impl Fn(&Entry) -> bool) -> Result<Vec<Matrix>> {
        let known = self.checksums()?;
        let wanted: Vec<&Entry> = self.entries.iter().filter(|e| keep(e)).collect();
        (wanted.par_iter())
            .map(|&entry| {
                let id = entry.id();
                let bytes = fs::read(self.archive(entry))
                    .with_context(|| format!("{id} is missing; run `ordbench fetch` first"))?;
                let expected = known.get(&id);
                ensure!(
                    expected == Some(&sha256(&bytes)),
                    "{id}: file does not match data/checksums.csv"
                );
                let graph = parse_archive(entry, &bytes).context(id)?;
                Ok(Matrix {
                    entry: entry.clone(),
                    graph,
                })
            })
            .collect()
    }

    fn log_unlock(&self, split: Split, reason: &str) -> Result<()> {
        let now = SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs();
        let mut log = fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(self.dir.join("holdout_log.txt"))?;
        writeln!(log, "unix={now} split={} reason={reason:?}", split.name())?;
        Ok(())
    }
}

fn sha256(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    digest.iter().map(|b| format!("{b:02x}")).collect()
}

/// Reads `<name>/<name>.mtx` straight out of the archive; nothing is unpacked
/// to disk. Checks the result against the manifest.
fn parse_archive(entry: &Entry, bytes: &[u8]) -> Result<Graph> {
    let wanted = format!("{0}/{0}.mtx", entry.name);
    let mut archive = tar::Archive::new(flate2::read::GzDecoder::new(bytes));
    for file in archive.entries()? {
        let file = file?;
        if file.path()?.to_string_lossy() != wanted {
            continue;
        }
        let parsed = matrix_market::read(BufReader::with_capacity(1 << 20, file))?;
        let graph = parsed.graph;
        ensure!(
            graph.n() == entry.n,
            "expected n={}, found {}",
            entry.n,
            graph.n()
        );
        // The manifest counts the diagonal too, and may not list all of it.
        let off_diagonal = 2 * graph.edges();
        ensure!(
            (off_diagonal..=off_diagonal + graph.n()).contains(&entry.nnz),
            "expected {} nonzeros, found {off_diagonal} off the diagonal ({} stored)",
            entry.nnz,
            parsed.stored
        );
        return Ok(graph);
    }
    bail!("archive has no {wanted}")
}
