//! Merging rows with identical neighbours before ordering (Ashcraft 1995).

use crate::graph::{Graph, Perm, twins};
use crate::separator::Weighted;

/// A graph with every group of identical vertices merged into one, and nearly
/// full rows set aside.
pub struct Merged {
    pub graph: Weighted,
    /// For each original vertex its number in `graph`, or [`DENSE`].
    map: Vec<i32>,
}

/// In place of a vertex number, for rows set aside.
const DENSE: i32 = -1;

impl Merged {
    pub fn new(g: &Graph) -> Self {
        // AMD's default limit on the length of a row.
        let dense = ((10.0 * (g.n() as f64).sqrt()) as usize).max(16);
        let n = g.n();
        let mut map = twins(g.xadj(), g.adj(), dense);
        let mut keep = Vec::new();
        let mut weight = Vec::new();
        for v in 0..n {
            let first = map[v] as usize;
            if g.neighbours(v).len() > dense {
                map[v] = DENSE;
            } else if first == v {
                map[v] = keep.len() as i32;
                keep.push(v);
                weight.push(1);
            } else {
                map[v] = map[first];
                weight[map[v] as usize] += 1;
            }
        }
        let (xadj, adj) = if keep.len() == n {
            (g.xadj().to_vec(), g.adj().to_vec())
        } else {
            between(g, &keep, &map)
        };
        let graph = Weighted {
            xadj,
            adj,
            edge: Vec::new(),
            weight,
        };
        Merged { graph, map }
    }

    /// Turns an order of the merged graph into one of the original, with the rows
    /// that were set aside at the end.
    pub fn expand(&self, order: &[i32]) -> Perm {
        let mut place = vec![0i32; self.graph.n()];
        let mut next = 0;
        for &c in order {
            place[c as usize] = next;
            next += self.graph.weight[c as usize];
        }
        let mut perm = vec![0i32; self.map.len()];
        for (v, &c) in self.map.iter().enumerate() {
            let at = match c {
                DENSE => &mut next,
                _ => &mut place[c as usize],
            };
            perm[*at as usize] = v as i32;
            *at += 1;
        }
        Perm::new(perm).expect("every vertex was ordered once")
    }
}

/// The adjacency lists of the groups with the first members `keep`.
fn between(g: &Graph, keep: &[usize], map: &[i32]) -> (Vec<i32>, Vec<i32>) {
    let mut xadj = Vec::with_capacity(keep.len() + 1);
    xadj.push(0);
    let mut adj = Vec::with_capacity(g.adj().len());
    let mut seen = vec![-1i32; keep.len()];
    for (id, &v) in keep.iter().enumerate() {
        seen[id] = id as i32;
        for &u in g.neighbours(v) {
            let c = map[u as usize];
            if c != DENSE && seen[c as usize] != id as i32 {
                seen[c as usize] = id as i32;
                adj.push(c);
            }
        }
        xadj.push(adj.len() as i32);
    }
    (xadj, adj)
}
