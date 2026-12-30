# sparse-ordering

Fill-reducing orderings for sparse symmetric matrices, in safe Rust.

When a sparse symmetric matrix is factorised (Cholesky, LDLᵀ), the order in which its
rows are eliminated decides how many new nonzeros appear, and with them the memory and
time that it takes. This crate computes good orders from the pattern of the matrix.

```rust
use sparse_ordering::{Graph, Method};

// The matrix in compressed column (or row) form: in full, or one triangle.
let graph = Graph::from_csc(n, &col_ptr, &row_idx)?;
let perm = Method::Auto.order(&graph);

// For the solver, in the index type that it uses.
let (forward, inverse) = perm.to_arrays::<usize>();
```

Row `k` of the reordered matrix is row `forward[k]` of the original. `inverse` is the
opposite: row `v` is eliminated at step `inverse[v]`.

## Which method

| Method | Fill | Time to compute | For |
|---|---|---|---|
| `Auto` | | | matrices that you do not know: picks one of the others |
| `Amd` | that of SuiteSparse AMD: the same order, row for row | 1 | small ones |
| `MinimumFill` | less | about 1.2 to 1.5 | medium ones |
| `Dissection` | about that of METIS | about 2 to 3 | large ones, where factorising takes seconds |

`Auto` aims for the shortest total time of ordering, factorising once and solving once.
If you factorise the same pattern many times, `Dissection` is the better choice from
medium size on.

`order_parallel` gives the same order as `order`, using rayon's threads for dissection.
It pays on large matrices only.

## Good to know

- The result is always a permutation. Only the input can be wrong, and then
  `Graph::from_csc` says so.
- The same input gives the same order on every machine, with any number of threads.
- Values play no part. A solver that pivots may have to deviate from the order.
- A matrix that is not symmetric is ordered as `A + Aᵀ`.
- Size: up to 2²⁹ nonzeros (half a billion), both triangles counted.
- Without the feature `rayon`, which is on by default, there are no dependencies.
- Needs Rust 1.88.

## Examples

```
cargo run --release --example compare      # the methods on a 40x40x40 grid
cargo run --release --example with_faer    # solves a system with faer
```

To change how it decides, see the module `min_degree` (AMD with its decisions as a trait)
and `dissect::Settings`.

## Where it comes from

None of the methods is new. `Amd` follows SuiteSparse AMD (Amestoy, Davis and Duff);
`MinimumFill` is close to the rule in MUMPS; `Dissection` combines methods from METIS,
Scotch and the literature. How they compare, and the sources, are in the README of the
[repository](https://github.com/chikchikchak/sparse-ordering), which also holds the
benchmark that this crate was developed with.

## License

MIT, see `LICENSE-MIT`. The part that follows SuiteSparse AMD (`src/min_degree.rs`) is
under the BSD-3-Clause license of the original, see `LICENSE-AMD`. Anyone who passes the
library on has to keep both files with it.
