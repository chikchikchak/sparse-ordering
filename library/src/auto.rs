//! Picks the ordering method by itself.
//!
//! Dissection pays if factorising is expensive, but takes twice as long as
//! minimum degree. How expensive it will be shows only while ordering. So:
//!
//! 1. A matrix with little in it: AMD.
//! 2. A graph that is clearly wide, judged by one breadth-first search:
//!    dissection. Wide graphs have large separators, and so large dense blocks.
//! 3. Anything else: `merged-fill`.
//!
//! AMD and `merged-fill` keep count of the work that their order will cause. If
//! that passes a limit they stop, and dissection takes over.
//!
//! The constants were fitted to total solve times with one thread and faer.

use crate::dissect;
use crate::dissect::Settings;
use crate::fill::MergedFill;
use crate::min_degree::{Options, Stock, order_within};
use crate::{Graph, Perm};

/// Orders `g`. `parallel` lets dissection use rayon's threads; the result is the
/// same.
pub fn order(g: &Graph, parallel: bool) -> Perm {
    let n = g.n() as f64;
    let options = Options::default();
    let row = g.adj().len() as f64 / n.max(1.0) + 1.0;
    let limit = (3e4 * n).max(3e9);
    let cheap = if n * row * row.sqrt() < 1.2e6 {
        order_within(g, &Stock, &options, limit)
    } else if is_wide(widest_level(g) as f64, n, row) {
        None
    } else {
        order_within(g, &MergedFill, &options, limit)
    };
    cheap.unwrap_or_else(|| dissect::order(g, &Settings::default(), parallel))
}

/// `row`: average entries per row. Without `powf`, whose last digit depends on the
/// platform.
fn is_wide(width: f64, n: f64, row: f64) -> bool {
    // Three-dimensional shapes are at most about this wide. What is wider has
    // long rows that reach everywhere, and says nothing about separators.
    let sensible = width * width * width < 1000.0 * n * n; // width < 10 n^(2/3)
    sensible && width * row * row.sqrt() > 2.1e5
}

/// Size of the largest set of vertices at the same distance from the first one.
/// Separate components count as one behind the other.
fn widest_level(g: &Graph) -> usize {
    let n = g.n();
    let mut reached: Vec<i32> = Vec::with_capacity(n);
    let mut seen = vec![false; n];
    let (mut widest, mut begin, mut root) = (0, 0, 0);
    while reached.len() < n {
        while seen[root] {
            root += 1;
        }
        seen[root] = true;
        reached.push(root as i32);
        while begin < reached.len() {
            let end = reached.len();
            widest = widest.max(end - begin);
            for k in begin..end {
                for &u in g.neighbours(reached[k] as usize) {
                    if !std::mem::replace(&mut seen[u as usize], true) {
                        reached.push(u);
                    }
                }
            }
            begin = end;
        }
    }
    widest
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn width_of_simple_graphs() {
        let graph = |n: usize, edges: &[(u32, u32)]| Graph::from_entries(n, edges).unwrap();
        let path: Vec<_> = (1..50).map(|v| (v - 1, v)).collect();
        let star: Vec<_> = (1..50).map(|v| (0, v)).collect();
        assert_eq!(widest_level(&graph(0, &[])), 0);
        assert_eq!(widest_level(&graph(7, &[])), 1);
        assert_eq!(widest_level(&graph(50, &path)), 1);
        assert_eq!(widest_level(&graph(50, &star)), 49);
        assert_eq!(widest_level(&graph(100, &star)), 49);
    }
}
