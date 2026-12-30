use super::random_edges;
use crate::rng::{Rng, random_perm};
use crate::{Error, Graph, Method, Perm};
use std::collections::BTreeSet;

/// Every way of writing down the same matrix gives the same graph.
#[test]
fn all_input_forms_agree() {
    let mut rng = Rng::new(31);
    for _ in 0..500 {
        let n = 1 + rng.below(40);
        let count = rng.below(n * 5);
        let entries = random_edges(&mut rng, n, count);
        let mut lists = vec![BTreeSet::new(); n];
        for &(i, j) in entries.iter().filter(|e| e.0 != e.1) {
            lists[i as usize].insert(j as i32);
            lists[j as usize].insert(i as i32);
        }
        let g = Graph::from_entries(n, &entries).unwrap();
        for (v, list) in lists.iter().enumerate() {
            assert!(g.neighbours(v).iter().eq(list));
        }
        assert_eq!(g.edges() * 2, g.adj().len());

        // As they came: unsorted, one-sided, with duplicates and diagonal entries.
        assert_eq!(csc(n, &entries), g);
        let of = |keep: fn(i32, i32) -> bool| -> Vec<(u32, u32)> {
            let all = |v: i32| lists[v as usize].iter().map(move |&u| (u, v));
            (0..n as i32)
                .flat_map(|v| std::iter::once((v, v)).chain(all(v)))
                .filter(|&(i, j)| keep(i, j))
                .map(|(i, j)| (i as u32, j as u32))
                .collect()
        };
        for form in [
            of(|_, _| true),
            of(|i, j| i != j),
            of(|i, j| i >= j),
            of(|i, j| i < j),
        ] {
            assert_eq!(csc(n, &form), g);
        }
    }
}

fn csc(n: usize, entries: &[(u32, u32)]) -> Graph {
    let mut col_ptr = vec![0u64];
    let mut row_idx = Vec::new();
    for v in 0..n as u32 {
        row_idx.extend(entries.iter().filter(|e| e.1 == v).map(|e| u64::from(e.0)));
        col_ptr.push(row_idx.len() as u64);
    }
    Graph::from_csc(n, &col_ptr, &row_idx).unwrap()
}

#[test]
fn bad_input_is_refused() {
    let read = |n, p: &[i32], i: &[i32]| Graph::from_csc(n, p, i).unwrap_err();
    assert_eq!(read(2, &[0, 1], &[0]), Error::BadPointers);
    assert_eq!(read(2, &[1, 1, 1], &[0]), Error::BadPointers);
    assert_eq!(read(2, &[0, 2, 1], &[0]), Error::BadPointers);
    assert_eq!(read(2, &[0, 1, 1], &[0, 1]), Error::BadPointers);
    assert_eq!(read(2, &[0, -1, 0], &[]), Error::BadPointers);
    assert_eq!(
        read(2, &[0, 1, 2], &[0, 2]),
        Error::OutOfRange { position: 1 }
    );
    assert_eq!(
        read(2, &[0, 1, 2], &[-1, 0]),
        Error::OutOfRange { position: 0 }
    );
    assert_eq!(read(usize::MAX, &[0], &[]), Error::TooLarge);
    let far = Graph::from_csc(2, &[0u64, 1, 1], &[1 << 33]).unwrap_err();
    assert_eq!(far, Error::OutOfRange { position: 0 });
    let outside = Graph::from_entries(3, &[(0, 1), (3, 0)]).unwrap_err();
    assert_eq!(outside, Error::OutOfRange { position: 1 });

    assert!(Perm::new(vec![2, 0, 1]).is_ok());
    for (bad, position) in [(vec![0, 0], 1), (vec![0, 2], 1), (vec![-1, 0], 0)] {
        assert_eq!(Perm::new(bad), Err(Error::NotAPermutation { position }));
    }
}

#[test]
fn permutations_translate_back() {
    let mut rng = Rng::new(32);
    let g = Graph::from_entries(300, &random_edges(&mut rng, 300, 900)).unwrap();
    let (p, q) = (random_perm(300, 1), random_perm(300, 2));
    assert_eq!(g.relabel(&p).relabel(&q), g.relabel(&p.then(&q)));
    let (forward, inverse) = p.to_arrays::<u32>();
    assert!((0..300).all(|k| inverse[forward[k] as usize] == k as u32));
}

#[test]
fn every_method_takes_every_matrix() {
    use Method::*;
    let mut rng = Rng::new(33);
    for round in 0..200 {
        let n = rng.below(if round % 20 == 0 { 5000 } else { 100 });
        let count = if n == 0 { 0 } else { rng.below(n * 6) };
        let g = Graph::from_entries(n, &random_edges(&mut rng, n, count)).unwrap();
        for method in [Auto, Amd, MinimumFill, Dissection] {
            let perm = method.order(&g);
            // Permutations are checked when they are made.
            assert_eq!(perm.len(), n);
            assert_eq!(perm, method.order_parallel(&g));
        }
    }
}
