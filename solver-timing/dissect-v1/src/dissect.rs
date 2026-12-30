//! Nested dissection on top, minimum degree below.
//!
//! 1. Merge rows with identical neighbours, and set nearly full rows aside.
//! 2. Cut the graph in two with a small separator, and the halves again, down to
//!    pieces of a few hundred rows.
//! 3. Order each piece with minimum degree. The separators around it are taken
//!    into account but not eliminated ("halo", Pellegrini, Roman & Amestoy 2000).
//! 4. Order all separators together, again with minimum degree ("multisection",
//!    Ashcraft & Liu 1998), starting from what the pieces leave behind.

use crate::graph::{Graph, Perm};
use crate::min_degree::{Piece, order_piece, order_weighted};
use crate::rng::Rng;
use crate::separator::{Levels, Scratch, Settings, Weighted, bisect};
use crate::variants::MergedFill;
use rayon::prelude::*;

/// Orders `g`. With `parallel`, uses rayon's threads; the result is the same.
pub fn order(g: &Graph, set: &Settings, parallel: bool) -> Perm {
    let (small, map) = compress(g, dense_limit(g.n()));
    let ids = (0..small.n() as i32).collect();
    let mut levels = Levels::new(small);
    let cuts = dissect(&mut levels, ids, 1, set, parallel, &mut Scratch::default());
    let small = levels.graph();
    let order = order_cuts(small, &cuts, parallel);

    // Back to the original vertices, dense ones last.
    let mut place = vec![0i32; small.n()];
    let mut next = 0;
    for &c in &order {
        place[c as usize] = next;
        next += small.weight[c as usize];
    }
    let mut perm = vec![0i32; g.n()];
    for (v, &c) in map.iter().enumerate() {
        let at = match c {
            DENSE => &mut next,
            _ => &mut place[c as usize],
        };
        perm[*at as usize] = v as i32;
        *at += 1;
    }
    Perm::new(perm).expect("every vertex is in one piece or separator")
}

/// AMD's default limit on the length of a row.
fn dense_limit(n: usize) -> usize {
    ((10.0 * (n as f64).sqrt()) as usize).max(16)
}

/// In place of a vertex number, for rows left out of the compressed graph.
const DENSE: i32 = -1;

/// Merges vertices with identical neighbours (Ashcraft 1995). Returns the
/// smaller graph and, for each vertex, its number there, or [`DENSE`] for rows
/// with more than `dense` entries.
fn compress(g: &Graph, dense: usize) -> (Weighted, Vec<i32>) {
    const NEW: i32 = -2;
    let n = g.n();
    // Equal sets have equal sums, which rules out nearly all other pairs.
    let sum: Vec<i64> = (0..n)
        .map(|v| v as i64 + g.neighbours(v).iter().map(|&u| i64::from(u)).sum::<i64>())
        .collect();
    let mut map = vec![NEW; n];
    let mut keep = Vec::new();
    let mut weight = Vec::new();
    for v in 0..n {
        let list = g.neighbours(v);
        if list.len() > dense {
            map[v] = DENSE;
        }
        if map[v] != NEW {
            continue;
        }
        let id = keep.len() as i32;
        map[v] = id;
        let mut merged = 1;
        // Such vertices are neighbours of each other, and lists are sorted.
        for &u in &list[list.partition_point(|&u| (u as usize) < v)..] {
            let other = u as usize;
            if sum[other] != sum[v] || map[other] != NEW {
                continue;
            }
            let others = g.neighbours(other);
            let same = others.len() == list.len()
                && (list.iter().filter(|&&x| x != u))
                    .eq(others.iter().filter(|&&x| x as usize != v));
            if same {
                map[other] = id;
                merged += 1;
            }
        }
        keep.push(v);
        weight.push(merged);
    }
    let mut xadj = vec![0i32];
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
    let small = Weighted {
        xadj,
        adj,
        edge: Vec::new(),
        weight,
    };
    (small, map)
}

/// The result of dissection. No edge joins two pieces.
struct Cuts {
    pieces: Vec<Vec<i32>>,
    separators: Vec<i32>,
}

/// Forking off work for a smaller graph than this does not pay.
const WORTH_FORKING: usize = 2000;

/// Dissects a graph, a part of the whole graph with the numbers `ids` there. `seed`
/// has to differ from one part to the next.
fn dissect(
    levels: &mut Levels,
    ids: Vec<i32>,
    seed: u64,
    set: &Settings,
    parallel: bool,
    scratch: &mut Scratch,
) -> Cuts {
    let whole = |ids: Vec<i32>| Cuts {
        pieces: vec![ids],
        separators: Vec::new(),
    };
    let n = levels.graph().n();
    if levels.graph().total() < 2 * set.smallest || n < 4 {
        return whole(ids);
    }
    let part = bisect(levels, set, scratch, &mut Rng::new(seed));
    let mut lists = [Vec::new(), Vec::new(), Vec::new()];
    for (v, &p) in part.iter().enumerate() {
        lists[p as usize].push(v as i32);
    }
    let [left, right, middle] = lists;
    if left.is_empty() || right.is_empty() {
        return whole(ids);
    }
    let levels = &*levels;
    let above = |list: &[i32]| -> Vec<i32> { list.iter().map(|&v| ids[v as usize]).collect() };
    let half = |list: &[i32], seed: u64, scratch: &mut Scratch| {
        let mut sub = levels.restrict(list, set, scratch);
        let cuts = dissect(&mut sub, above(list), seed, set, parallel, scratch);
        scratch.recycle(sub);
        cuts
    };
    let (mut cuts, more) = if parallel && n >= WORTH_FORKING {
        rayon::join(
            || half(&left, 2 * seed, scratch),
            || half(&right, 2 * seed + 1, &mut Scratch::default()),
        )
    } else {
        (
            half(&left, 2 * seed, scratch),
            half(&right, 2 * seed + 1, scratch),
        )
    };
    cuts.pieces.extend(more.pieces);
    cuts.separators.extend(more.separators);
    cuts.separators.extend(above(&middle));
    cuts
}

/// Orders the pieces one by one, then all separators together.
fn order_cuts(g: &Weighted, cuts: &Cuts, parallel: bool) -> Vec<i32> {
    // `local` is scratch: all -1 between uses.
    let one = |local: &mut Vec<i32>, inside: &Vec<i32>| {
        let (piece, ids) = with_border(g, inside, local);
        let (order, cliques) = order_piece(&piece, &MergedFill);
        let above = |list: &[i32]| -> Vec<i32> { list.iter().map(|&v| ids[v as usize]).collect() };
        let cliques: Vec<Vec<i32>> = cliques.iter().map(|c| above(c)).collect();
        (above(&order), cliques)
    };
    let scratch = || vec![-1i32; g.n()];
    let done: Vec<(Vec<i32>, Vec<Vec<i32>>)> = if parallel {
        cuts.pieces.par_iter().map_init(scratch, one).collect()
    } else {
        let mut local = scratch();
        cuts.pieces.iter().map(|p| one(&mut local, p)).collect()
    };
    let mut order = Vec::with_capacity(g.n());
    let mut cliques = Vec::new();
    for (inside, left) in done {
        order.extend(inside);
        cliques.extend(left);
    }
    order.extend(order_separators(g, &cuts.separators, &cliques));
    order
}

/// A piece with its border, and the number in `g` of each of its vertices.
fn with_border(g: &Weighted, inside: &[i32], local: &mut [i32]) -> (Piece, Vec<i32>) {
    let mut ids = inside.to_vec();
    for (k, &v) in inside.iter().enumerate() {
        local[v as usize] = k as i32;
    }
    let mut piece = Piece {
        border: inside.len(),
        ..Default::default()
    };
    piece.xadj.push(0);
    for &v in inside {
        for &u in g.neighbours(v as usize) {
            let u = u as usize;
            if local[u] < 0 {
                local[u] = ids.len() as i32;
                ids.push(u as i32);
            }
            piece.adj.push(local[u]);
        }
        piece.xadj.push(piece.adj.len() as i32);
    }
    let border = 0..piece.border as i32;
    for &v in &ids[piece.border..] {
        let near = g.neighbours(v as usize).iter().map(|&u| local[u as usize]);
        piece.adj.extend(near.filter(|u| border.contains(u)));
        piece.xadj.push(piece.adj.len() as i32);
    }
    piece.weight = ids.iter().map(|&v| g.weight[v as usize]).collect();
    for &v in &ids {
        local[v as usize] = -1;
    }
    (piece, ids)
}

/// Orders the separators, given the cliques that eliminating the pieces made.
fn order_separators(g: &Weighted, separators: &[i32], cliques: &[Vec<i32>]) -> Vec<i32> {
    if separators.is_empty() {
        return Vec::new();
    }
    let count = separators.len();
    let mut local = vec![-1i32; g.n()];
    for (k, &v) in separators.iter().enumerate() {
        local[v as usize] = k as i32;
    }
    // A clique is an extra vertex joined to all its members, eliminated first.
    let mut lists: Vec<Vec<i32>> = (separators.iter())
        .map(|&v| {
            let near = g.neighbours(v as usize).iter().map(|&u| local[u as usize]);
            near.filter(|&u| u >= 0).collect()
        })
        .collect();
    for clique in cliques.iter().filter(|c| c.len() > 1) {
        let id = lists.len() as i32;
        let list: Vec<i32> = clique.iter().map(|&v| local[v as usize]).collect();
        for &v in &list {
            lists[v as usize].push(id);
        }
        lists.push(list);
    }
    let mut xadj = vec![0i32];
    for list in &lists {
        xadj.push(xadj[xadj.len() - 1] + list.len() as i32);
    }
    let mut weight: Vec<i32> = separators.iter().map(|&v| g.weight[v as usize]).collect();
    weight.resize(lists.len(), 1);
    let mut stage = vec![1u16; count];
    stage.resize(lists.len(), 0);
    let order = order_weighted(&xadj, &lists.concat(), &weight, &stage, &MergedFill);
    (order.into_iter())
        .filter(|&v| (v as usize) < count)
        .map(|v| separators[v as usize])
        .collect()
}
