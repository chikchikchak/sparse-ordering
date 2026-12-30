use super::{graph, grid, random_edges};
use crate::dissect::{self, Settings};
use crate::min_degree::{MergedFill, Options, Piece, Stock, order, order_piece};
use crate::rng::Rng;
use crate::separator::{Levels, SEPARATOR, Scratch, Weighted, bisect};
use crate::{Graph, Method};
use std::collections::BTreeSet;

/// Settings that also cut tiny graphs, so that small tests reach all the code.
fn eager() -> Settings {
    Settings {
        smallest: 3,
        flat: 20,
        ..Settings::default()
    }
}

/// `dissect::order` panics if a vertex is missing or doubled, so running it is
/// most of the test.
fn check(g: &Graph, what: &str) {
    for set in [Settings::default(), eager()] {
        let perm = dissect::order(g, &set, false);
        assert_eq!(perm.len(), g.n(), "{what}");
        assert!(
            perm == dissect::order(g, &set, true),
            "{what}: threads change the result with {set:?}"
        );
    }
    let perm = Method::Auto.order(g);
    assert_eq!(perm.len(), g.n(), "{what}");
    assert!(
        perm == Method::Auto.order_parallel(g),
        "{what}: threads change auto"
    );
}

fn weighted(g: &Graph, rng: &mut Rng) -> Weighted {
    Weighted {
        xadj: g.xadj().to_vec(),
        adj: g.adj().to_vec(),
        edge: Vec::new(),
        weight: (0..g.n()).map(|_| 1 + rng.below(4) as i32).collect(),
    }
}

/// Cuts, checks the cut, and does the same for both halves.
fn check_cuts(levels: &mut Levels, set: &Settings, scratch: &mut Scratch, rng: &mut Rng) -> usize {
    if levels.graph().n() < 8 {
        return 0;
    }
    let part = bisect(levels, set, scratch, rng);
    let g = levels.graph();
    assert_eq!(part.len(), g.n());
    for v in 0..g.n() {
        for &u in g.neighbours(v) {
            let ends = (part[v], part[u as usize]);
            assert!(
                ends.0 == ends.1 || ends.0 == SEPARATOR || ends.1 == SEPARATOR,
                "an edge joins the two sides"
            );
        }
    }
    let side = |s: u8| -> Vec<i32> {
        (0..part.len() as i32)
            .filter(|&v| part[v as usize] == s)
            .collect()
    };
    let (left, right) = (side(0), side(1));
    if left.is_empty() || right.is_empty() {
        return 0;
    }
    let mut cuts = 1;
    for half in [left, right] {
        let mut sub = levels.restrict(&half, set, scratch);
        // The half must be exactly the part of the graph between its vertices.
        for (k, &v) in half.iter().enumerate() {
            let expected: BTreeSet<i32> = (levels.graph().neighbours(v as usize).iter())
                .copied()
                .filter(|&u| part[u as usize] == part[v as usize])
                .collect();
            let found = sub.graph().neighbours(k).iter();
            let found: BTreeSet<i32> = found.map(|&u| half[u as usize]).collect();
            assert_eq!(found, expected);
            assert_eq!(sub.graph().weight[k], levels.graph().weight[v as usize]);
        }
        cuts += check_cuts(&mut sub, set, scratch, rng);
    }
    cuts
}

#[test]
fn separators_leave_no_edge_between_the_sides() {
    let mut rng = Rng::new(21);
    let mut scratch = Scratch::default();
    let mut cuts = 0;
    for round in 0..300 {
        let g = match round % 3 {
            0 => grid(2 + rng.below(40), 2 + rng.below(40)),
            _ => {
                let n = 8 + rng.below(1000);
                let count = rng.below(n * 4);
                graph(n, &random_edges(&mut rng, n, count))
            }
        };
        let set = Settings {
            slack: [0.02, 0.1, 0.5][round % 3],
            passes: 1 + round % 4,
            ..eager()
        };
        let mut levels = Levels::new(weighted(&g, &mut rng));
        cuts += check_cuts(&mut levels, &set, &mut scratch, &mut rng);
    }
    assert!(cuts > 5000, "only {cuts} cuts were made");
}

#[test]
fn a_grid_is_cut_near_the_middle_with_a_short_line() {
    let (width, height) = (60, 100);
    let g = grid(width, height);
    let mut levels = Levels::new(Weighted {
        xadj: g.xadj().to_vec(),
        adj: g.adj().to_vec(),
        edge: Vec::new(),
        weight: vec![1; g.n()],
    });
    let set = Settings::default();
    let part = bisect(&mut levels, &set, &mut Scratch::default(), &mut Rng::new(1));
    let count = |s: u8| part.iter().filter(|&&p| p == s).count();
    assert!(count(SEPARATOR) <= width * 5 / 4, "{}", count(SEPARATOR));
    let heavy = count(0).max(count(1)) as f64;
    assert!(heavy <= (1.0 + set.slack) * g.n() as f64 / 2.0 + 1.0);
}

#[test]
fn awkward_graphs() {
    let complete =
        |n: u32| -> Vec<(u32, u32)> { (0..n).flat_map(|a| (0..a).map(move |b| (a, b))).collect() };
    check(&graph(0, &[]), "nothing");
    check(&graph(1, &[]), "one vertex");
    check(&graph(2, &[(0, 1)]), "one edge");
    check(&graph(3, &[(0, 1)]), "an edge and a vertex");
    check(&graph(5000, &[]), "no edges");
    check(&graph(300, &complete(300)), "complete");
    for n in [500, 5000] {
        let star: Vec<_> = (1..n).map(|v| (0, v)).collect();
        check(&graph(n as usize, &star), "star");
        let path: Vec<_> = (1..n).map(|v| (v - 1, v)).collect();
        check(&graph(n as usize, &path), "path");
        // Every vertex next to the same few: K(3, n).
        let few: Vec<_> = (3..n).flat_map(|v| (0..3).map(move |h| (h, v))).collect();
        check(&graph(n as usize, &few), "hubs");
        // Stars whose centres form a path.
        let trees: Vec<_> = (0..n)
            .flat_map(|v| match v % 50 {
                0 if v + 50 < n => Some((v, v + 50)),
                0 => None,
                _ => Some((v, v - v % 50)),
            })
            .collect();
        check(&graph(n as usize, &trees), "caterpillar");
    }
    // Many separate grids and loose vertices.
    let tile = grid(20, 20);
    let mut edges = Vec::new();
    for copy in 0..20u32 {
        for v in 0..400 {
            let near = tile.neighbours(v).iter();
            edges.extend(near.map(|&u| (copy * 450 + v as u32, copy * 450 + u as u32)));
        }
    }
    check(&graph(20 * 450, &edges), "separate grids");
}

#[test]
fn random_graphs() {
    let mut rng = Rng::new(22);
    for round in 0..400 {
        let n = 1 + rng.below(if round % 10 == 0 { 6000 } else { 200 });
        let count = rng.below(n * 4);
        let mut edges = random_edges(&mut rng, n, count);
        // Long rows, to be set aside as dense.
        for _ in 0..rng.below(3) {
            let hub = rng.below(n) as u32;
            edges.extend((0..n as u32).step_by(2).map(|v| (hub, v)));
        }
        check(&graph(n, &edges), &format!("round {round}"));
    }
}

/// Eliminating a piece must leave exactly the cliques it reports.
#[test]
fn pieces_report_the_fill_they_leave_in_the_border() {
    let mut rng = Rng::new(23);
    for round in 0..500 {
        let n = 2 + rng.below(60);
        let border = 1 + rng.below(n - 1);
        let count = rng.below(n * 4);
        let mut edges: Vec<(u32, u32)> = random_edges(&mut rng, n, count)
            .into_iter()
            .filter(|&(a, b)| (a.min(b) as usize) < border)
            .collect();
        edges.extend((border..n).map(|v| (rng.below(border) as u32, v as u32)));
        let g = graph(n, &edges);
        let piece = Piece {
            xadj: g.xadj().to_vec(),
            adj: g.adj().to_vec(),
            weight: vec![1; n],
            border,
        };
        let (order, cliques) = order_piece(&piece, &MergedFill);
        let mut sorted = order.clone();
        sorted.sort_unstable();
        assert!(sorted.into_iter().eq(0..border as i32), "round {round}");

        // By hand: join all neighbours of each vertex, then remove it.
        let mut near: Vec<BTreeSet<i32>> = (0..n)
            .map(|v| g.neighbours(v).iter().copied().collect())
            .collect();
        for v in order {
            let list = std::mem::take(&mut near[v as usize]);
            for &a in &list {
                near[a as usize].remove(&v);
                near[a as usize].extend(list.iter().copied().filter(|&b| b != a));
            }
        }
        let mut reported = vec![BTreeSet::new(); n];
        for clique in &cliques {
            for &a in clique {
                reported[a as usize].extend(clique.iter().copied().filter(|&b| b != a));
            }
        }
        assert_eq!(reported[border..], near[border..], "round {round}");
    }
}

/// Each of the three ways, told apart by the order that comes out.
#[test]
fn auto_picks_by_size_and_shape() {
    let options = Options::default();
    let cube = |side: u32| {
        let at = |x: u32, y: u32, z: u32| (x * side + y) * side + z;
        let mut edges = Vec::new();
        for x in 0..side {
            for y in 0..side {
                for z in 1..side {
                    edges.push((at(x, y, z - 1), at(x, y, z)));
                    edges.push((at(x, z - 1, y), at(x, z, y)));
                    edges.push((at(z - 1, x, y), at(z, x, y)));
                }
            }
        }
        graph((side * side * side) as usize, &edges)
    };
    let small = grid(50, 50);
    assert!(Method::Auto.order(&small) == order(&small, &Stock, &options));
    let flat = grid(500, 500);
    assert!(Method::Auto.order(&flat) == order(&flat, &MergedFill, &options));
    // Not wide enough to tell beforehand, but far too expensive.
    let solid = cube(45);
    let dissected = dissect::order(&solid, &Settings::default(), false);
    assert!(Method::Auto.order(&solid) == dissected);
}

/// Nonsense settings may cost quality, never validity.
#[test]
fn any_settings_give_a_permutation() {
    let g = grid(40, 40);
    let odd = [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 0.0, -3.0, 1e300];
    for number in odd {
        for whole in [0, 1, usize::MAX] {
            let set = Settings {
                smallest: if whole == 1 { i64::MIN } else { whole as i64 },
                flat: whole,
                group: number,
                tries: whole.min(3),
                passes: whole,
                patience: whole.min(1000),
                skew: number,
                slack: number,
            };
            assert_eq!(dissect::order(&g, &set, false).len(), g.n(), "{set:?}");
            let huge = Settings {
                smallest: i64::MAX,
                ..set
            };
            assert_eq!(dissect::order(&g, &huge, false).len(), g.n());
        }
    }
}
