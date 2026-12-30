//! With default policies the engine must be SuiteSparse AMD, vertex for vertex.

use super::random_edges;
use crate::min_degree::{MergedFill, Options, Stock, order, order_weighted};
use crate::rng::{Rng, random_perm};
use crate::{Graph, Perm};

const SETTINGS: [(f64, bool); 5] = [
    (10.0, true),
    (10.0, false),
    (1.0, true), // sets many rows aside as dense
    (0.0, false),
    (-1.0, true),
];

/// An independent port of SuiteSparse's C code.
fn suitesparse_amd(graph: &Graph, options: &Options) -> Perm {
    let control = amd::Control {
        dense: options.dense,
        aggressive: options.aggressive,
    };
    let (order, _, _) = amd::order(graph.n() as i32, graph.xadj(), graph.adj(), &control).unwrap();
    Perm::new(order).unwrap()
}

fn check(g: &Graph, what: &str) {
    for (dense, aggressive) in SETTINGS {
        let options = Options { dense, aggressive };
        assert!(
            order(g, &Stock, &options) == suitesparse_amd(g, &options),
            "{what}: differs with {options:?}"
        );
    }
}

#[test]
fn identical_on_small_random_graphs() {
    let mut rng = Rng::new(11);
    for round in 0..3000 {
        // At least 3: with -1 the reference computes n - 2.
        let n = 3 + rng.below(60);
        let count = rng.below(n * 5);
        let edges = random_edges(&mut rng, n, count);
        check(
            &Graph::from_entries(n, &edges).unwrap(),
            &format!("round {round}"),
        );
    }
}

#[test]
fn identical_with_hubs_cliques_and_twins() {
    let mut rng = Rng::new(12);
    for round in 0..200 {
        let n = 200 + rng.below(600);
        let mut edges = random_edges(&mut rng, n, n);
        for _ in 0..rng.below(4) {
            let hub = rng.below(n) as u32;
            edges.extend((0..n as u32).filter(|v| v % 2 == 0).map(|v| (hub, v)));
        }
        for _ in 0..rng.below(10) {
            let (first, size) = (rng.below(n - 20), 2 + rng.below(18));
            for a in first..first + size {
                edges.extend((first..a).map(|b| (a as u32, b as u32)));
            }
        }
        // Vertices with exactly the same neighbours as another one.
        for _ in 0..rng.below(50) {
            let (a, b) = (rng.below(n) as u32, rng.below(n) as u32);
            let copies: Vec<_> = (edges.iter())
                .filter(|e| e.0 == a || e.1 == a)
                .map(|e| (b, e.0 + e.1 - a))
                .collect();
            edges.extend(copies);
        }
        check(
            &Graph::from_entries(n, &edges).unwrap(),
            &format!("round {round}"),
        );
    }
}

#[test]
fn identical_on_a_grid_in_any_numbering() {
    let side = 70u32;
    let mut edges = Vec::new();
    for r in 0..side {
        for c in 0..side {
            let v = r * side + c;
            if c + 1 < side {
                edges.push((v, v + 1));
            }
            if r + 1 < side {
                edges.push((v, v + side));
            }
        }
    }
    let grid = Graph::from_entries((side * side) as usize, &edges).unwrap();
    check(&grid, "natural");
    for seed in 0..20 {
        check(&grid.relabel(&random_perm(grid.n(), seed)), "shuffled");
    }
}

/// Vertices without neighbours used to be counted twice when ordering in stages,
/// so that it stopped before the last ones.
#[test]
fn stages_with_isolated_vertices_are_finished() {
    // 0 is the centre of a star with the leaves 1 to 9; 10 to 24 are alone.
    let mut xadj = vec![0, 9];
    let mut adj: Vec<i32> = (1..10).collect();
    for leaf in 1..25 {
        if leaf < 10 {
            adj.push(0);
        }
        xadj.push(adj.len() as i32);
    }
    let mut stage = [1; 25];
    stage[1] = 0;
    let order = order_weighted(&xadj, &adj, &[1; 25], &stage, &MergedFill);
    let mut sorted = order.clone();
    sorted.sort_unstable();
    assert!(sorted.into_iter().eq(0..25));
    // Two or more leaves after the centre would get joined to each other.
    let centre = order.iter().position(|&v| v == 0).unwrap();
    let after = order[centre..].iter().filter(|v| (1..10).contains(*v));
    assert!(after.count() <= 1, "{order:?}");
}
