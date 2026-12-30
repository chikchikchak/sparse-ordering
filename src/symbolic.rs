//! The scorer: exactly how large is the Cholesky factor for a given order?
//!
//! Three independent methods give per-column counts of `L`:
//!
//! * [`column_counts`]: Gilbert, Ng & Peyton (1994), near-linear in the size of
//!   `A`. This is the one the benchmark uses.
//! * [`column_counts_by_rows`]: walks every row subtree, linear in the size of `L`.
//! * [`column_counts_by_elimination`]: plays the elimination game literally.
//!   Shares no code or theory with the others; only usable on small graphs.
//!
//! The tests and `ordbench verify` require them to agree.

use crate::graph::{Graph, Perm};
use std::collections::BTreeSet;

const NONE: i32 = -1;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Score {
    /// Nonzeros in `L`, diagonal included.
    pub nnz_l: u64,
    /// Entries of `L` that are zero in `A`.
    pub fill_in: u64,
    /// Factorisation work, as the sum of squared column counts (the convention
    /// SuiteSparse uses).
    pub flops: u64,
}

pub fn score(graph: &Graph, perm: &Perm) -> Score {
    score_from_counts(graph, &column_counts(graph, perm))
}

pub fn score_from_counts(graph: &Graph, counts: &[u32]) -> Score {
    let nnz_l: u64 = counts.iter().map(|&c| u64::from(c)).sum();
    Score {
        nnz_l,
        fill_in: nnz_l - (graph.n() + graph.edges()) as u64,
        flops: counts.iter().map(|&c| u64::from(c) * u64::from(c)).sum(),
    }
}

/// Elimination tree of the permuted matrix (Liu's algorithm, path compression).
fn elimination_tree(graph: &Graph, perm: &Perm, inv: &[i32]) -> Vec<i32> {
    let n = graph.n();
    let mut parent = vec![NONE; n];
    let mut ancestor = vec![NONE; n];
    for k in 0..n {
        for &u in graph.neighbours(perm.order()[k] as usize) {
            let mut i = inv[u as usize];
            while i != NONE && (i as usize) < k {
                let next = ancestor[i as usize];
                ancestor[i as usize] = k as i32;
                if next == NONE {
                    parent[i as usize] = k as i32;
                }
                i = next;
            }
        }
    }
    parent
}

fn postorder(parent: &[i32]) -> Vec<i32> {
    let n = parent.len();
    let mut first_child = vec![NONE; n];
    let mut sibling = vec![NONE; n];
    for v in (0..n).rev() {
        if parent[v] != NONE {
            sibling[v] = first_child[parent[v] as usize];
            first_child[parent[v] as usize] = v as i32;
        }
    }
    let mut post = Vec::with_capacity(n);
    let mut stack = Vec::new();
    for root in (0..n).filter(|&v| parent[v] == NONE) {
        stack.push(root as i32);
        while let Some(&v) = stack.last() {
            let child = first_child[v as usize];
            if child == NONE {
                post.push(v);
                stack.pop();
            } else {
                first_child[v as usize] = sibling[child as usize];
                stack.push(child);
            }
        }
    }
    post
}

/// Column counts of `L`, diagonal included, indexed by elimination step.
pub fn column_counts(graph: &Graph, perm: &Perm) -> Vec<u32> {
    assert_eq!(graph.n(), perm.len());
    let n = graph.n();
    let inv = perm.inverse();
    let parent = elimination_tree(graph, perm, &inv);
    let post = postorder(&parent);

    // first[j]: postorder number of the first descendant of j.
    let mut first = vec![NONE; n];
    let mut count = vec![0i64; n];
    for (k, &leaf) in post.iter().enumerate() {
        let mut j = leaf;
        count[j as usize] = i64::from(first[j as usize] == NONE);
        while j != NONE && first[j as usize] == NONE {
            first[j as usize] = k as i32;
            j = parent[j as usize];
        }
    }

    let mut max_first = vec![NONE; n];
    let mut prev_leaf = vec![NONE; n];
    let mut ancestor: Vec<i32> = (0..n as i32).collect();
    for &j in &post {
        let ju = j as usize;
        if parent[ju] != NONE {
            count[parent[ju] as usize] -= 1;
        }
        for &u in graph.neighbours(perm.order()[ju] as usize) {
            let i = inv[u as usize] as usize;
            // Only when j is a leaf of the row subtree of i does it add entries.
            if i <= ju || first[ju] <= max_first[i] {
                continue;
            }
            max_first[i] = first[ju];
            count[ju] += 1;
            let prev = std::mem::replace(&mut prev_leaf[i], j);
            if prev != NONE {
                // The path shared with the previous leaf was counted twice.
                let mut root = prev;
                while root != ancestor[root as usize] {
                    root = ancestor[root as usize];
                }
                let mut s = prev;
                while s != root {
                    s = std::mem::replace(&mut ancestor[s as usize], root);
                }
                count[root as usize] -= 1;
            }
        }
        if parent[ju] != NONE {
            ancestor[ju] = parent[ju];
        }
    }
    for j in 0..n {
        if parent[j] != NONE {
            count[parent[j] as usize] += count[j];
        }
    }
    count
        .into_iter()
        .map(|c| u32::try_from(c).expect("column counts are positive"))
        .collect()
}

/// Same result as [`column_counts`] by visiting every entry of `L`.
pub fn column_counts_by_rows(graph: &Graph, perm: &Perm) -> Vec<u32> {
    let n = graph.n();
    let inv = perm.inverse();
    let parent = elimination_tree(graph, perm, &inv);
    let mut counts = vec![1u32; n];
    let mut mark = vec![NONE; n];
    for k in 0..n {
        mark[k] = k as i32;
        for &u in graph.neighbours(perm.order()[k] as usize) {
            let mut i = inv[u as usize];
            while (i as usize) < k && mark[i as usize] != k as i32 {
                mark[i as usize] = k as i32;
                counts[i as usize] += 1;
                i = parent[i as usize];
            }
        }
    }
    counts
}

/// Same result again, by eliminating vertices one at a time and actually
/// joining their remaining neighbours into a clique.
pub fn column_counts_by_elimination(graph: &Graph, perm: &Perm) -> Vec<u32> {
    let mut alive: Vec<BTreeSet<usize>> = (0..graph.n())
        .map(|v| graph.neighbours(v).iter().map(|&u| u as usize).collect())
        .collect();
    perm.order()
        .iter()
        .map(|&v| {
            let v = v as usize;
            let clique = std::mem::take(&mut alive[v]);
            for &a in &clique {
                alive[a].remove(&v);
                alive[a].extend(clique.iter().copied().filter(|&b| b != a));
            }
            clique.len() as u32 + 1
        })
        .collect()
}
