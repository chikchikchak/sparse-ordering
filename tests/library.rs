//! The library's orderings, judged by the exact scorer and against METIS. That they
//! are valid is tested in the library.

use ordbench::dissect::{self, Settings};
use ordbench::graph::Graph;
use ordbench::min_degree::{Options, Stock, order, order_within};
use ordbench::orderings::{Metis, Ordering};
use ordbench::rng::{Rng, random_perm};
use ordbench::symbolic::score;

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
    Graph::from_entries(width * height, &edges).unwrap()
}

#[test]
fn about_as_good_as_metis_on_grids() {
    for g in [grid(150, 150), grid(40, 600)] {
        for seed in 0..3 {
            let g = g.relabel(&random_perm(g.n(), seed));
            let ours = score(&g, &dissect::order(&g, &Settings::default(), false)).flops as f64;
            let metis = score(&g, &Metis.order(&g).unwrap()).flops as f64;
            assert!(ours < 1.15 * metis, "{} of METIS", ours / metis);
        }
    }
}

#[test]
fn a_limit_stops_expensive_orders_only() {
    let mut rng = Rng::new(14);
    let options = Options::default();
    for _ in 0..200 {
        let n = 50 + rng.below(500);
        let count = rng.below(n * 5);
        let g = Graph::from_entries(n, &random_edges(&mut rng, n, count)).unwrap();
        let free = order(&g, &Stock, &options);
        let flops = score(&g, &free).flops as f64;
        assert!(order_within(&g, &Stock, &options, f64::INFINITY).unwrap() == free);
        // The running count uses bounds, so it can be too high but not by much.
        assert!(order_within(&g, &Stock, &options, 1.5 * flops + 100.0).unwrap() == free);
        if g.edges() > 0 {
            assert!(order_within(&g, &Stock, &options, 0.5 * flops - n as f64).is_none());
        }
    }
}
