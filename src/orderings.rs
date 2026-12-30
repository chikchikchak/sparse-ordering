//! The orderings being compared. To add one, implement [`Ordering`] and list it
//! in [`contenders`].

use crate::graph::{Graph, Perm};
use crate::min_degree::{self, Options, Stock};
use crate::rng::random_perm;
use crate::{scotch, variants};
use anyhow::{Result, ensure};
use std::sync::Mutex;

pub trait Ordering: Sync {
    fn name(&self) -> &'static str;

    /// Must be deterministic: same graph, same result.
    fn order(&self, graph: &Graph) -> Result<Perm>;
}

/// Everything that is reported next to the AMD baselines.
pub fn contenders() -> Vec<Box<dyn Ordering>> {
    vec![Box::new(Natural), Box::new(Metis)]
}

/// `metis`, `scotch` and its relatives, or a name from variants.rs.
pub fn named(name: &str) -> Result<Box<dyn Ordering>> {
    if name == Metis.name() {
        return Ok(Box::new(Metis));
    }
    if let Some(scotch) = scotch::named(name)? {
        return Ok(Box::new(scotch));
    }
    let variant = variants::select(&[name.to_string()])?.remove(0);
    Ok(Box::new(variant))
}

/// The order the matrix came in. A sanity check, not a competitor.
pub struct Natural;

impl Ordering for Natural {
    fn name(&self) -> &'static str {
        "natural"
    }

    fn order(&self, graph: &Graph) -> Result<Perm> {
        Ok(Perm::identity(graph.n()))
    }
}

/// AMD with SuiteSparse's default settings: the reference every ratio is
/// relative to. Runs on our own engine, so that a variant's time differs from
/// this one only because of what the variant does. `ordbench verify` checks that
/// the result is SuiteSparse's, vertex for vertex.
pub struct Amd;

impl Ordering for Amd {
    fn name(&self) -> &'static str {
        "amd"
    }

    fn order(&self, graph: &Graph) -> Result<Perm> {
        Ok(min_degree::order(graph, &Stock, &Options::default()))
    }
}

/// The `amd` crate, an independent port of SuiteSparse's C code. Only used to
/// check [`Amd`].
pub fn suitesparse_amd(graph: &Graph, options: &Options) -> Result<Perm> {
    let control = amd::Control {
        dense: options.dense,
        aggressive: options.aggressive,
    };
    let (order, _, _) = amd::order(graph.n() as i32, graph.xadj(), graph.adj(), &control)
        .map_err(|status| anyhow::anyhow!("AMD failed: {status:?}"))?;
    Ok(Perm::new(order)?)
}

/// AMD after randomly renumbering the matrix. Same algorithm, different
/// tie-breaks: the spread over seeds is how much of any "gain" is luck.
pub fn shuffled_amd(graph: &Graph, seed: u64) -> Result<Perm> {
    let shuffle = random_perm(graph.n(), seed);
    let inner = Amd.order(&graph.relabel(&shuffle))?;
    Ok(shuffle.then(&inner))
}

/// Nested dissection from the original C METIS 5, default options.
pub struct Metis;

/// METIS draws from C `rand()`, which is process-wide on some platforms, so
/// concurrent calls could change each other's results.
static METIS_LOCK: Mutex<()> = Mutex::new(());

/// Runs `call` while no other thread is in METIS.
fn with_metis<T>(call: impl FnOnce() -> T) -> T {
    let _guard = METIS_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    call()
}

impl Ordering for Metis {
    fn name(&self) -> &'static str {
        "metis"
    }

    fn order(&self, graph: &Graph) -> Result<Perm> {
        if graph.edges() == 0 {
            return Ok(Perm::identity(graph.n()));
        }
        // METIS takes mutable pointers, so give it its own copy.
        let mut n = graph.n() as i32;
        let mut xadj = graph.xadj().to_vec();
        let mut adj = graph.adj().to_vec();
        let mut perm = vec![0i32; graph.n()];
        let mut iperm = vec![0i32; graph.n()];
        let status = with_metis(|| {
            // SAFETY: `xadj` has n+1 offsets into `adj`, a loop-free symmetric
            // adjacency structure (a `Graph` invariant); both outputs hold n
            // values; null weights and options mean "defaults".
            unsafe {
                metis_sys::METIS_NodeND(
                    &mut n,
                    xadj.as_mut_ptr(),
                    adj.as_mut_ptr(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    perm.as_mut_ptr(),
                    iperm.as_mut_ptr(),
                )
            }
        });
        ensure!(
            status == metis_sys::rstatus_et_METIS_OK,
            "METIS failed with status {status}"
        );
        // Row k of the reordered matrix is row perm[k] of the original.
        Ok(Perm::new(perm)?)
    }
}
