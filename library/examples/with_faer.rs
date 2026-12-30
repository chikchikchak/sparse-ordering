//! Solves a system with faer, in our order: `cargo run --release --example with_faer`

use faer::dyn_stack::{MemBuffer, MemStack};
use faer::perm::PermRef;
use faer::sparse::linalg::cholesky::{SymmetricOrdering, factorize_symbolic_cholesky};
use faer::sparse::{SparseColMat, Triplet};
use faer::{Conj, Mat, Par, Side};
use sparse_ordering::{Graph, Method};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // The Laplace equation on a square grid, lower triangle.
    let side = 200;
    let n = side * side;
    let mut entries = Vec::new();
    for v in 0..n {
        entries.push(Triplet::new(v, v, 4.0));
        if v % side + 1 < side {
            entries.push(Triplet::new(v + 1, v, -1.0));
        }
        if v + side < n {
            entries.push(Triplet::new(v + side, v, -1.0));
        }
    }
    let a = SparseColMat::<usize, f64>::try_new_from_triplets(n, n, &entries)
        .map_err(|e| format!("{e:?}"))?;

    // This is all there is to it.
    let graph = Graph::from_csc(n, a.symbolic().col_ptr(), a.symbolic().row_idx())?;
    let (forward, inverse) = Method::Auto.order(&graph).to_arrays::<usize>();
    let ordering = SymmetricOrdering::Custom(PermRef::new_checked(&forward, &inverse, n));

    let symbolic =
        factorize_symbolic_cholesky(a.symbolic(), Side::Lower, ordering, Default::default())
            .map_err(|e| format!("{e:?}"))?;
    println!("{} nonzeros in the factor", symbolic.len_val());
    let mut values = vec![0.0; symbolic.len_val()];
    let need = symbolic.factorize_numeric_llt_scratch::<f64>(Par::Seq, Default::default());
    let llt = symbolic
        .factorize_numeric_llt(
            &mut values,
            a.as_ref(),
            Side::Lower,
            Default::default(),
            Par::Seq,
            MemStack::new(&mut MemBuffer::new(need)),
            Default::default(),
        )
        .map_err(|e| format!("{e:?}"))?;

    let b = Mat::<f64>::from_fn(n, 1, |i, _| (i % 7) as f64);
    let mut x = b.clone();
    let need = symbolic.solve_in_place_scratch::<f64>(1, Par::Seq);
    let mut memory = MemBuffer::new(need);
    llt.solve_in_place_with_conj(Conj::No, x.as_mut(), Par::Seq, MemStack::new(&mut memory));

    let mut error = -b;
    for e in &entries {
        error[(e.row, 0)] += e.val * x[(e.col, 0)];
        if e.row != e.col {
            error[(e.col, 0)] += e.val * x[(e.row, 0)];
        }
    }
    println!("largest error of A x = b: {:.1e}", error.norm_max());
    assert!(error.norm_max() < 1e-9);
    Ok(())
}
