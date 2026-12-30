//! Variations on AMD, each changing one decision of [`Policy`].
//!
//! [`MergedFill`] is the current candidate for replacing AMD. The others are
//! simple, mostly well-known ideas that show how each decision is replaced and
//! how much it matters. To try
//! your own: write a `Policy`, add a line to [`variants`], and run
//! `ordbench try <name>`.

use crate::graph::{Graph, Perm};
use crate::min_degree::{
    End, MergedFill, Options, Pivot, Policy, Update, Variable, logarithmic, order, trace,
};
use crate::orderings::Ordering;
use crate::rule::pairs;
use anyhow::{Context, Result};
use sparse_ordering::Method;

type OnGraph<T> = Box<dyn Fn(&Graph) -> T + Sync + Send>;

pub struct Variant {
    name: &'static str,
    pub about: &'static str,
    run: OnGraph<Perm>,
    trace: OnGraph<Vec<Pivot>>,
}

impl Variant {
    /// Something that does not run on our engine, so it cannot be traced.
    fn external(name: &'static str, about: &'static str, run: fn(&Graph) -> Perm) -> Self {
        Variant {
            name,
            about,
            run: Box::new(run),
            trace: Box::new(|_| Vec::new()),
        }
    }

    fn new(
        name: &'static str,
        about: &'static str,
        policy: impl Policy + Clone + Send + 'static,
    ) -> Self {
        Variant {
            name,
            about,
            run: {
                let policy = policy.clone();
                Box::new(move |g| order(g, &policy, &Options::default()))
            },
            trace: Box::new(move |g| trace(g, &policy)),
        }
    }
}

impl Variant {
    pub fn trace(&self, graph: &Graph) -> Vec<Pivot> {
        (self.trace)(graph)
    }
}

impl Ordering for Variant {
    fn name(&self) -> &'static str {
        self.name
    }

    fn order(&self, graph: &Graph) -> Result<Perm> {
        Ok((self.run)(graph))
    }
}

pub fn variants() -> Vec<Variant> {
    vec![
        Variant::new(
            "merged-fill",
            "merge first, then new fill / weight^0.75",
            MergedFill,
        ),
        Variant::external(
            "auto",
            "AMD, merged-fill or dissect, whichever suits the matrix",
            |g| Method::Auto.order(g),
        ),
        Variant::external(
            "auto-threads",
            "the same ordering, computed with all cores",
            |g| Method::Auto.order_parallel(g),
        ),
        Variant::external(
            "dissect",
            "nested dissection, with merged-fill in the pieces",
            |g| Method::Dissection.order(g),
        ),
        Variant::external(
            "dissect-threads",
            "the same ordering, computed with all cores",
            |g| Method::Dissection.order_parallel(g),
        ),
        Variant::new(
            "mumps-fill",
            "new fill / (weight + 1), as in MUMPS",
            MumpsFill { merge: false },
        ),
        Variant::new(
            "mumps-fill-merged",
            "the same, but merge first",
            MumpsFill { merge: true },
        ),
        Variant::external(
            "feral-amf",
            "an independent implementation of MUMPS's rule",
            feral_amf,
        ),
        Variant::new("start-reverse", "start: last row first", StartReverse),
        Variant::new(
            "start-cm",
            "start: Cuthill-McKee, a breadth-first order",
            StartCm,
        ),
        Variant::new("start-rcm", "start: reverse Cuthill-McKee", StartRcm),
        Variant::new(
            "ties-oldest",
            "ties: least recently touched first",
            TiesOldest,
        ),
        Variant::new(
            "ties-heavy",
            "ties: most merged vertices first, among 16",
            TiesHeavy,
        ),
        Variant::new(
            "degree-forget",
            "degree: ignore the previous estimate",
            DegreeForget,
        ),
        Variant::new(
            "score-fill",
            "score: estimated new fill instead of degree",
            ScoreFill,
        ),
        Variant::new(
            "score-mean-fill",
            "score: estimated new fill per vertex",
            ScoreMeanFill,
        ),
    ]
}

/// The named variants, or all of them if no names are given.
pub fn select(names: &[String]) -> Result<Vec<Variant>> {
    let mut all = variants();
    if names.is_empty() {
        return Ok(all);
    }
    (names.iter())
        .map(|name| {
            let at = all.iter().position(|v| v.name == name);
            let known: Vec<&str> = variants().iter().map(|v| v.name).collect();
            let at = at.with_context(|| {
                format!(
                    "no variant {name:?} (or named twice); known: {}",
                    known.join(", ")
                )
            })?;
            Ok(all.remove(at))
        })
        .collect()
}

/// The score of MUMPS's approximate minimum fill (`MUMPS_HAMF4`, Amestoy, in use
/// since 2000 at the latest) on this engine: the same new fill as [`MergedFill`],
/// divided by `weight + 1`.
#[derive(Clone)]
struct MumpsFill {
    merge: bool,
}

impl Policy for MumpsFill {
    const COUNT_JOINED: bool = true;

    fn merge_first(&self) -> bool {
        self.merge
    }

    fn bucket(&self, v: &Variable) -> usize {
        let fill = (pairs(v.degree) - v.joined as f64).max(0.0);
        // Sixteenths: with weight 1 this gives the same buckets as MergedFill.
        logarithmic((fill * 16.0 / (v.weight as f64 + 1.0)) as u64)
    }
}

#[derive(Clone)]
struct StartReverse;

impl Policy for StartReverse {
    fn start(&self, graph: &Graph) -> Option<Perm> {
        Some(reversed(Perm::identity(graph.n())))
    }
}

#[derive(Clone)]
struct StartCm;

impl Policy for StartCm {
    fn start(&self, graph: &Graph) -> Option<Perm> {
        Some(cuthill_mckee(graph))
    }
}

#[derive(Clone)]
struct StartRcm;

impl Policy for StartRcm {
    fn start(&self, graph: &Graph) -> Option<Perm> {
        Some(reversed(cuthill_mckee(graph)))
    }
}

#[derive(Clone)]
struct TiesOldest;

impl Policy for TiesOldest {
    fn end(&self, _: &Variable) -> End {
        End::Back
    }
}

#[derive(Clone)]
struct TiesHeavy;

impl Policy for TiesHeavy {
    const LOOKAHEAD: usize = 16;

    fn tie_break(&self, v: &Variable) -> u64 {
        u64::MAX - v.weight as u64
    }
}

#[derive(Clone)]
struct DegreeForget;

impl Policy for DegreeForget {
    fn degree(&self, u: &Update) -> usize {
        (u.in_elements + u.in_variables + u.clique - u.weight).min(u.remaining - u.weight)
    }
}

/// Eliminating a variable joins its `degree` neighbours into a clique. Those in
/// its newest element are joined already, so only the other pairs are new
/// (Rothberg & Eisenstat 1998).
fn new_fill(v: &Variable) -> u64 {
    let pairs = |k: usize| (k * k.saturating_sub(1) / 2) as u64;
    pairs(v.degree) - pairs(v.clique.saturating_sub(v.weight).min(v.degree))
}

#[derive(Clone)]
struct ScoreFill;

impl Policy for ScoreFill {
    fn bucket(&self, v: &Variable) -> usize {
        logarithmic(new_fill(v))
    }
}

#[derive(Clone)]
struct ScoreMeanFill;

impl Policy for ScoreMeanFill {
    fn bucket(&self, v: &Variable) -> usize {
        logarithmic(new_fill(v) / v.weight as u64)
    }
}

/// The `feral-amf` crate, a clean-room version of `MUMPS_HAMF4`.
fn feral_amf(graph: &Graph) -> Perm {
    let pattern = feral_amf::CscPattern::new(graph.n(), graph.xadj(), graph.adj());
    let order = feral_amf::amf_order(&pattern.expect("a graph is a valid pattern"));
    Perm::new(order.expect("ordering failed")).expect("feral-amf returned no permutation")
}

pub fn reversed(perm: Perm) -> Perm {
    let order = perm.order().iter().rev().copied().collect();
    Perm::new(order).expect("reversing keeps a permutation")
}

/// Breadth-first order from a vertex at the edge of each connected component,
/// visiting neighbours by increasing degree.
pub fn cuthill_mckee(graph: &Graph) -> Perm {
    let n = graph.n();
    let degree = |v: i32| graph.neighbours(v as usize).len();
    let mut order: Vec<i32> = Vec::with_capacity(n);
    let mut seen = vec![false; n];

    // Appends the component of `root` and returns where its last level begins.
    let sweep = |root: i32, order: &mut Vec<i32>, seen: &mut [bool]| -> (usize, usize) {
        let mut level = order.len();
        let mut depth = 0;
        order.push(root);
        seen[root as usize] = true;
        loop {
            let end = order.len();
            for at in level..end {
                let first = order.len();
                for &u in graph.neighbours(order[at] as usize) {
                    if !std::mem::replace(&mut seen[u as usize], true) {
                        order.push(u);
                    }
                }
                order[first..].sort_by_key(|&u| degree(u));
            }
            if order.len() == end {
                return (level, depth);
            }
            level = end;
            depth += 1;
        }
    };

    for v in 0..n as i32 {
        if seen[v as usize] {
            continue;
        }
        // Walk to the far side repeatedly until that stops making it deeper.
        let begin = order.len();
        let mut depth = None;
        let mut root = v;
        loop {
            let (last_level, new_depth) = sweep(root, &mut order, &mut seen);
            if depth.is_some_and(|d| new_depth <= d) {
                break;
            }
            depth = Some(new_depth);
            let far = order[last_level..]
                .iter()
                .copied()
                .min_by_key(|&u| degree(u));
            root = far.expect("a level is never empty");
            for u in order.drain(begin..) {
                seen[u as usize] = false;
            }
        }
    }
    Perm::new(order).expect("every vertex is visited once")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::random_perm;

    #[test]
    fn cuthill_mckee_unscrambles_a_path_and_a_grid() {
        let bandwidth = |g: &Graph, p: &Perm| {
            let g = g.relabel(p);
            (0..g.n())
                .flat_map(|v| g.neighbours(v).iter().map(move |&u| v.abs_diff(u as usize)))
                .max()
        };
        let path: Vec<_> = (1..500).map(|v| (v - 1, v)).collect();
        let path = Graph::from_entries(500, &path).unwrap();
        let mut grid = Vec::new();
        for v in 0..400u32 {
            if v % 20 != 19 {
                grid.push((v, v + 1));
            }
            if v < 380 {
                grid.push((v, v + 20));
            }
        }
        let grid = Graph::from_entries(400, &grid).unwrap();
        for seed in 0..10 {
            let path = path.relabel(&random_perm(500, seed));
            assert_eq!(bandwidth(&path, &cuthill_mckee(&path)), Some(1));
            let grid = grid.relabel(&random_perm(400, seed));
            assert!(bandwidth(&grid, &cuthill_mckee(&grid)).unwrap() <= 21);
        }
        // Several components, some of them single vertices.
        let pieces = Graph::from_entries(7, &[(0, 1), (3, 4), (4, 5)]).unwrap();
        assert_eq!(cuthill_mckee(&pieces).len(), 7);
        assert_eq!(
            cuthill_mckee(&Graph::from_entries(0, &[]).unwrap()).len(),
            0
        );
    }

    #[test]
    fn variants_can_be_selected_by_name() {
        let pick =
            |names: &[&str]| select(&names.iter().map(|s| s.to_string()).collect::<Vec<_>>());
        assert_eq!(pick(&[]).unwrap().len(), variants().len());
        assert_eq!(
            pick(&["start-rcm", "ties-heavy"]).unwrap()[0].name(),
            "start-rcm"
        );
        assert!(pick(&["nonsense"]).is_err());
    }
}
