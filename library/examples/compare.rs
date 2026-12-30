//! Compares the methods on a cube-shaped grid: `cargo run --release --example compare`

use sparse_ordering::{Error, Graph, Method, Perm};
use std::time::Instant;

fn main() -> Result<(), Error> {
    let side = 40;
    let graph = cube(side)?;
    println!("{side}x{side}x{side} grid, {} rows", graph.n());
    println!("{:<14}{:>14}{:>12}", "", "nonzeros", "ms");
    let natural = Perm::identity(graph.n());
    println!(
        "{:<14}{:>14}",
        "as it came",
        factor_nonzeros(&graph, &natural)
    );
    use Method::*;
    for method in [Amd, MinimumFill, Dissection, Auto] {
        let clock = Instant::now();
        let perm = method.order(&graph);
        let ms = clock.elapsed().as_secs_f64() * 1e3;
        let name = format!("{method:?}");
        println!("{name:<14}{:>14}{ms:>12.1}", factor_nonzeros(&graph, &perm));
    }
    Ok(())
}

/// Every point of a cube, joined to its six neighbours.
fn cube(side: u32) -> Result<Graph, Error> {
    let mut entries = Vec::new();
    for v in 0..side.pow(3) {
        let (x, y, z) = (v % side, v / side % side, v / side / side);
        for (at, step) in [(x, 1), (y, side), (z, side * side)] {
            if at + 1 < side {
                entries.push((v + step, v));
            }
        }
    }
    Graph::from_entries(side.pow(3) as usize, &entries)
}

/// Nonzeros of the Cholesky factor, counted row by row along the elimination tree.
fn factor_nonzeros(graph: &Graph, perm: &Perm) -> usize {
    let step = perm.inverse();
    let n = graph.n();
    let mut parent = vec![usize::MAX; n];
    let mut seen = vec![usize::MAX; n];
    let mut count = n;
    for (k, &v) in perm.order().iter().enumerate() {
        seen[k] = k;
        for &u in graph.neighbours(v as usize) {
            let mut j = step[u as usize] as usize;
            while j < k && seen[j] != k {
                if parent[j] == usize::MAX {
                    parent[j] = k;
                }
                seen[j] = k;
                count += 1;
                j = parent[j];
            }
        }
    }
    count
}
