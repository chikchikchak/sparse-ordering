//! Whole orderings. What needs only one module is tested there.

mod amd;
mod dissect;
mod graph;

use crate::Graph;
use crate::rng::Rng;

fn graph(n: usize, edges: &[(u32, u32)]) -> Graph {
    Graph::from_entries(n, edges).unwrap()
}

fn random_edges(rng: &mut Rng, n: usize, count: usize) -> Vec<(u32, u32)> {
    (0..count)
        .map(|_| (rng.below(n) as u32, rng.below(n) as u32))
        .collect()
}

fn grid(width: usize, height: usize) -> Graph {
    let at = |r: usize, c: usize| (r * width + c) as u32;
    let mut edges = Vec::new();
    for r in 0..height {
        for c in 0..width {
            if r + 1 < height {
                edges.push((at(r, c), at(r + 1, c)));
            }
            if c + 1 < width {
                edges.push((at(r, c), at(r, c + 1)));
            }
        }
    }
    graph(width * height, &edges)
}
