//! The scorer against brute force and against answers known on paper.

use ordbench::graph::{Graph, Perm};
use ordbench::orderings::{Amd, Metis, Natural, Ordering, shuffled_amd};
use ordbench::rng::{Rng, random_perm};
use ordbench::symbolic::{
    column_counts, column_counts_by_elimination, column_counts_by_rows, score,
};

fn graph(n: usize, edges: &[(u32, u32)]) -> Graph {
    Graph::from_entries(n, edges).unwrap()
}

fn random_graph(rng: &mut Rng, n: usize, edges: usize) -> Graph {
    let edges: Vec<(u32, u32)> = (0..edges)
        .map(|_| (rng.below(n) as u32, rng.below(n) as u32))
        .collect();
    graph(n, &edges)
}

fn grid(side: usize) -> Graph {
    let at = |r: usize, c: usize| (r * side + c) as u32;
    let mut edges = Vec::new();
    for r in 0..side {
        for c in 0..side {
            if r + 1 < side {
                edges.push((at(r, c), at(r + 1, c)));
            }
            if c + 1 < side {
                edges.push((at(r, c), at(r, c + 1)));
            }
        }
    }
    graph(side * side, &edges)
}

#[test]
fn all_three_counters_agree_on_random_graphs() {
    let mut rng = Rng::new(7);
    for round in 0..4000 {
        let n = 1 + rng.below(40);
        // From empty and disconnected up to dense.
        let edges = rng.below(n * 4);
        let g = random_graph(&mut rng, n, edges);
        let p = random_perm(n, round);
        let truth = column_counts_by_elimination(&g, &p);
        assert_eq!(column_counts(&g, &p), truth, "round {round}");
        assert_eq!(column_counts_by_rows(&g, &p), truth, "round {round}");
    }
}

#[test]
fn counters_agree_on_real_orderings_of_larger_graphs() {
    let mut rng = Rng::new(8);
    let random = random_graph(&mut rng, 400, 900);
    for g in [grid(20), random] {
        for p in [
            Natural.order(&g).unwrap(),
            Amd.order(&g).unwrap(),
            Metis.order(&g).unwrap(),
            shuffled_amd(&g, 3).unwrap(),
        ] {
            let truth = column_counts_by_elimination(&g, &p);
            assert_eq!(column_counts(&g, &p), truth);
            assert_eq!(column_counts_by_rows(&g, &p), truth);
        }
    }
}

#[test]
fn known_answers() {
    let n = 50u32;
    let path: Vec<_> = (1..n).map(|v| (v - 1, v)).collect();
    let g = graph(n as usize, &path);
    let s = score(&g, &Perm::identity(50));
    assert_eq!((s.nnz_l, s.fill_in, s.flops), (99, 0, 49 * 4 + 1));

    // A star eliminated centre first fills in completely; leaves first, not at all.
    let star: Vec<_> = (1..n).map(|v| (0, v)).collect();
    let g = graph(n as usize, &star);
    let s = score(&g, &Perm::identity(50));
    assert_eq!((s.nnz_l, s.fill_in), (50 * 51 / 2, 49 * 48 / 2));
    let leaves_first = Perm::new((0..50).rev().collect()).unwrap();
    assert_eq!(score(&g, &leaves_first).fill_in, 0);

    // Any order of a cycle adds exactly n-3 edges.
    let cycle: Vec<_> = (0..n).map(|v| (v, (v + 1) % n)).collect();
    let g = graph(n as usize, &cycle);
    for seed in 0..20 {
        assert_eq!(score(&g, &random_perm(50, seed)).fill_in, 47);
    }

    // A banded grid order: every column but the last few reaches one row down.
    let s = score(&grid(10), &Perm::identity(100));
    assert!(s.nnz_l > 900 && s.nnz_l <= 100 * 11);
}

#[test]
fn trees_have_no_fill_under_amd() {
    let mut rng = Rng::new(9);
    for _ in 0..50 {
        let n = 200;
        let edges: Vec<_> = (1..n).map(|v| (v as u32, rng.below(v) as u32)).collect();
        let g = graph(n, &edges);
        assert_eq!(score(&g, &Amd.order(&g).unwrap()).fill_in, 0);
    }
}

#[test]
fn relabelling_does_not_change_the_score() {
    let mut rng = Rng::new(10);
    let g = random_graph(&mut rng, 300, 700);
    let shuffle = random_perm(300, 1);
    let relabelled = g.relabel(&shuffle);
    let inner = random_perm(300, 2);
    assert_eq!(score(&relabelled, &inner), score(&g, &shuffle.then(&inner)));

    // `relabel` must equal building the renumbered graph from scratch.
    let inv = shuffle.inverse();
    let edges: Vec<(u32, u32)> = (0..300)
        .flat_map(|v| g.neighbours(v).iter().map(move |&u| (v, u as usize)))
        .map(|(v, u)| (inv[v] as u32, inv[u] as u32))
        .collect();
    assert_eq!(relabelled, graph(300, &edges));
}

#[test]
fn fake_permutations_are_rejected() {
    assert!(Perm::new(vec![0, 1, 1]).is_err());
    assert!(Perm::new(vec![0, 1, 3]).is_err());
    assert!(Perm::new(vec![0, -1, 1]).is_err());
    assert!(Perm::new(vec![2, 0, 1]).is_ok());
}

#[test]
fn degenerate_graphs() {
    for g in [
        graph(0, &[]),
        graph(1, &[]),
        graph(5, &[]),
        graph(5, &[(2, 2)]),
    ] {
        for p in [Amd.order(&g).unwrap(), Metis.order(&g).unwrap()] {
            let s = score(&g, &p);
            assert_eq!((s.nnz_l, s.fill_in), (g.n() as u64, 0));
        }
    }
}
