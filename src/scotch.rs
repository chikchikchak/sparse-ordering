//! The original C library Scotch, for comparison. It is loaded when it is first
//! asked for, so that nobody needs it to build or run anything else. The variable
//! `SCOTCH_LIBRARY` holds the path of its shared library (`libscotch.dll`,
//! `libscotch.so`), version 7 with 32-bit integers. See README.md for building it.

use crate::graph::{Graph, Perm};
use crate::orderings::Ordering;
use anyhow::{Context, Result, ensure};
use libloading::{Library, Symbol};
use std::ffi::{CString, c_char, c_int};
use std::ptr::{null, null_mut};
use std::sync::OnceLock;

/// Scotch with one of its ordering strategies.
pub struct Scotch {
    name: &'static str,
    strategy: Strategy,
    threads: c_int,
}

#[derive(Clone, Copy)]
enum Strategy {
    /// What `SCOTCH_graphOrder` does if given no strategy. Cuts every graph twice
    /// and keeps the better separator.
    Quality,
    /// `SCOTCH_STRATSPEED`: one cut each.
    Speed,
    /// Not a preset. The presets aim at large blocks: they let pieces have more fill
    /// to get those, and order separators by bandwidth. Here both use Scotch's
    /// minimum fill without that. With so many cuts per graph.
    Fill { cuts: usize },
}

/// `scotch`, or that with `-speed`, `-fill` or `-fill-speed`. With `-threads` after
/// that it uses all cores.
pub fn named(name: &str) -> Result<Option<Scotch>> {
    let all = std::thread::available_parallelism().map_or(1, |n| n.get() as c_int);
    use Strategy::*;
    let (name, strategy, threads) = match name {
        "scotch" => ("scotch", Quality, 1),
        "scotch-speed" => ("scotch-speed", Speed, 1),
        "scotch-fill" => ("scotch-fill", Fill { cuts: 2 }, 1),
        "scotch-fill-speed" => ("scotch-fill-speed", Fill { cuts: 1 }, 1),
        "scotch-threads" => ("scotch-threads", Quality, all),
        "scotch-speed-threads" => ("scotch-speed-threads", Speed, all),
        "scotch-fill-speed-threads" => ("scotch-fill-speed-threads", Fill { cuts: 1 }, all),
        _ => return Ok(None),
    };
    library()?; // complain now rather than in the middle of a run
    Ok(Some(Scotch {
        name,
        strategy,
        threads,
    }))
}

fn library() -> Result<&'static Library> {
    static LIBRARY: OnceLock<Result<Library, String>> = OnceLock::new();
    let loaded = LIBRARY.get_or_init(|| {
        let path = std::env::var_os("SCOTCH_LIBRARY")
            .ok_or("set SCOTCH_LIBRARY to the path of Scotch's shared library")?;
        // Windows wants a full path with backslashes.
        let path = std::path::absolute(path).map_err(|e| e.to_string())?;
        // SAFETY: the user asks for this library; loading Scotch runs no code of
        // its own that could interfere with ours.
        let library = unsafe { open(path.as_os_str()) }
            .map_err(|e| format!("cannot load {}: {e:?}", path.display()))?;
        // SAFETY: the signature of `SCOTCH_numSizeof` in scotch.h.
        let size = unsafe {
            let f: Symbol<unsafe extern "C" fn() -> c_int> = library
                .get(b"SCOTCH_numSizeof")
                .map_err(|e| e.to_string())?;
            f()
        };
        match size {
            4 => Ok(library),
            _ => Err(format!("this Scotch has {size}-byte integers, not 4")),
        }
    });
    loaded.as_ref().map_err(|e| anyhow::anyhow!("{e}"))
}

#[cfg(windows)]
unsafe fn open(path: &std::ffi::OsStr) -> Result<Library, libloading::Error> {
    use libloading::os::windows;
    // Finds the libraries that it needs itself next to it.
    let flags = windows::LOAD_WITH_ALTERED_SEARCH_PATH;
    // SAFETY: passed on to the caller.
    unsafe { windows::Library::load_with_flags(path, flags) }.map(Library::from)
}

#[cfg(not(windows))]
unsafe fn open(path: &std::ffi::OsStr) -> Result<Library, libloading::Error> {
    // SAFETY: passed on to the caller.
    unsafe { Library::new(path) }
}

/// Room for any of Scotch's opaque structures; the largest that is used here takes
/// 12 doubles.
type Opaque = [f64; 64];

/// Zero is success for all functions that return a number.
fn check(status: c_int, what: &str) -> Result<()> {
    ensure!(status == 0, "Scotch: {what} failed with status {status}");
    Ok(())
}

/// As `SCOTCH_stratGraphOrderBuild` puts it together, with another `ole` and `ose`.
fn fill_strategy(cuts: usize) -> String {
    let cut = "m{rat=0.7,vert=100,low=h{pass=10},\
               asc=b{width=3,bnd=f{bal=0.2},org=(|h{pass=10})f{bal=0.2}}}";
    let cuts = vec![cut; cuts].join("|");
    let fill = "f{cmin=0,cmax=100000,frat=0.0}";
    let nested = format!("n{{sep=/(vert>240)?{cuts};,ole={fill},ose={fill}}}");
    format!("c{{rat=0.7,cpr={nested},unc={nested}}}")
}

impl Ordering for Scotch {
    fn name(&self) -> &'static str {
        self.name
    }

    fn order(&self, graph: &Graph) -> Result<Perm> {
        type Init = unsafe extern "C" fn(*mut Opaque) -> c_int;
        type Exit = unsafe extern "C" fn(*mut Opaque);
        type Spawn = unsafe extern "C" fn(*mut Opaque, c_int, *const c_int) -> c_int;
        type Bind = unsafe extern "C" fn(*mut Opaque, *const Opaque, *mut Opaque) -> c_int;
        type Preset = unsafe extern "C" fn(*mut Opaque, i32, i32, f64) -> c_int;
        type Parse = unsafe extern "C" fn(*mut Opaque, *const c_char) -> c_int;
        type Build = unsafe extern "C" fn(
            *mut Opaque,
            i32,
            i32,
            *const i32,
            *const i32,
            *const i32,
            *const i32,
            i32,
            *const i32,
            *const i32,
        ) -> c_int;
        type Order = unsafe extern "C" fn(
            *mut Opaque,
            *mut Opaque,
            *mut i32,
            *mut i32,
            *mut i32,
            *mut i32,
            *mut i32,
        ) -> c_int;

        let n = graph.n();
        if graph.edges() == 0 {
            return Ok(Perm::identity(n));
        }
        let library = library()?;
        macro_rules! function {
            ($name:literal, $type:ty) => {{
                // SAFETY: the types repeat the declarations in scotch.h, with
                // pointers to its opaque structures as pointers to `Opaque`.
                let f: Symbol<$type> = unsafe { library.get($name.as_bytes()) }
                    .with_context(|| format!("Scotch has no {}", $name))?;
                f
            }};
        }
        let context_init = function!("SCOTCH_contextInit", Init);
        let context_exit = function!("SCOTCH_contextExit", Exit);
        let clone_random = function!("SCOTCH_contextRandomClone", Init);
        let spawn = function!("SCOTCH_contextThreadSpawn", Spawn);
        let bind = function!("SCOTCH_contextBindGraph", Bind);
        let graph_init = function!("SCOTCH_graphInit", Init);
        let graph_exit = function!("SCOTCH_graphExit", Exit);
        let build = function!("SCOTCH_graphBuild", Build);
        let strategy_init = function!("SCOTCH_stratInit", Init);
        let strategy_exit = function!("SCOTCH_stratExit", Exit);
        let preset = function!("SCOTCH_stratGraphOrderBuild", Preset);
        let parse = function!("SCOTCH_stratGraphOrder", Parse);
        let order = function!("SCOTCH_graphOrder", Order);

        let mut context: Opaque = [0.0; 64];
        let mut own: Opaque = [0.0; 64];
        let mut bound: Opaque = [0.0; 64];
        let mut strategy: Opaque = [0.0; 64];
        let mut result = vec![0i32; n];
        let text = match self.strategy {
            Strategy::Fill { cuts } => CString::new(fill_strategy(cuts))?,
            _ => CString::default(),
        };
        let entries = graph.adj().len() as i32;
        // SAFETY: calls in the order that Scotch's manual asks for, each structure
        // initialised before use. The graph arrays have n + 1 offsets into a
        // loop-free symmetric adjacency structure (a `Graph` invariant), are only
        // read, and outlive the graph; null means "not given" for all others.
        // `result` has room for the n numbers of the inverse permutation. A failure
        // leaks the structures, which ends the run anyway.
        unsafe {
            check(context_init(&mut context), "contextInit")?;
            // Its own copy of the untouched random numbers: the same result each
            // time, also for calls at the same time.
            check(clone_random(&mut context), "contextRandomClone")?;
            check(spawn(&mut context, self.threads, null()), "threads")?;
            check(graph_init(&mut own), "graphInit")?;
            let (xadj, adj) = (graph.xadj().as_ptr(), graph.adj().as_ptr());
            let status = build(
                &mut own,
                0,
                n as i32,
                xadj,
                null(),
                null(),
                null(),
                entries,
                adj,
                null(),
            );
            check(status, "graphBuild")?;
            check(graph_init(&mut bound), "graphInit")?;
            check(bind(&mut context, &own, &mut bound), "contextBindGraph")?;
            check(strategy_init(&mut strategy), "stratInit")?;
            let status = match self.strategy {
                Strategy::Quality => preset(&mut strategy, QUALITY, 0, BALANCE),
                Strategy::Speed => preset(&mut strategy, SPEED, 0, BALANCE),
                Strategy::Fill { .. } => parse(&mut strategy, text.as_ptr()),
            };
            check(status, "strategy")?;
            let none = null_mut();
            let out = result.as_mut_ptr();
            let status = order(&mut bound, &mut strategy, none, out, none, none, none);
            check(status, "graphOrder")?;
            strategy_exit(&mut strategy);
            graph_exit(&mut bound);
            graph_exit(&mut own);
            context_exit(&mut context);
        }
        // `peritab[k]` is the original number of row k.
        Ok(Perm::new(result)?)
    }
}

/// `SCOTCH_STRATQUALITY`, `SCOTCH_STRATSPEED`, and the imbalance that
/// `SCOTCH_graphOrder` uses if given no strategy.
const QUALITY: i32 = 1;
const SPEED: i32 = 2;
const BALANCE: f64 = 0.2;
