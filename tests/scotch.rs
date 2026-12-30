//! Needs Scotch: `SCOTCH_LIBRARY=<path> cargo test --test scotch -- --ignored`

use ordbench::graph::Graph;
use ordbench::orderings::named;
use ordbench::rng::{Rng, random_perm};
use ordbench::symbolic::score;

const NAMES: [&str; 4] = ["scotch", "scotch-speed", "scotch-fill", "scotch-fill-speed"];

#[test]
#[ignore = "needs the Scotch library"]
fn sensible_on_a_grid() {
    let side = 150u32;
    let mut edges = Vec::new();
    for v in 0..side * side {
        if v % side + 1 < side {
            edges.push((v, v + 1));
        }
        if v / side + 1 < side {
            edges.push((v, v + side));
        }
    }
    let g = Graph::from_entries((side * side) as usize, &edges).unwrap();
    let g = g.relabel(&random_perm(g.n(), 1));
    let flops = |name: &str| score(&g, &named(name).unwrap().order(&g).unwrap()).flops as f64;
    let metis = flops("metis");
    for name in NAMES.into_iter().chain(["scotch-threads"]) {
        // The inverse permutation by mistake would be worse by a factor of 1000.
        let ratio = flops(name) / metis;
        assert!((0.8..1.4).contains(&ratio), "{name}: {ratio} of METIS");
    }
}

/// Also when called from several threads at once.
#[test]
#[ignore = "needs the Scotch library"]
fn repeatable() {
    let mut rng = Rng::new(41);
    for _ in 0..20 {
        let n = 1 + rng.below(5000);
        let count = rng.below(n * 4);
        let edges: Vec<_> = (0..count)
            .map(|_| (rng.below(n) as u32, rng.below(n) as u32))
            .collect();
        let g = Graph::from_entries(n, &edges).unwrap();
        for name in NAMES {
            let run = || named(name).unwrap().order(&g).unwrap();
            let first = run();
            std::thread::scope(|s| {
                let again: Vec<_> = (0..4).map(|_| s.spawn(run)).collect();
                for other in again {
                    assert!(other.join().unwrap() == first, "{name} differs");
                }
            });
        }
    }
}
