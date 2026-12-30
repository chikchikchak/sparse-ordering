//! Fill-reducing orderings for sparse symmetric matrices.
//!
//! When a sparse symmetric matrix is factorised (Cholesky, LDL^T), the order in
//! which its rows are eliminated decides how many new nonzeros appear, and with
//! them the memory and time that the factorisation takes. This crate computes good
//! orders from the pattern of the matrix; values play no part.
//!
//! ```
//! use sparse_ordering::{Graph, Method};
//!
//! // The lower triangle of a 5 by 5 matrix, in compressed column form.
//! let col_ptr = [0, 5, 6, 7, 8, 9];
//! let row_idx = [0, 1, 2, 3, 4, 1, 2, 3, 4];
//!
//! let graph = Graph::from_csc(5, &col_ptr, &row_idx)?;
//! let perm = Method::Auto.order(&graph);
//!
//! // Row 0 is connected to all others: eliminating it first would fill the matrix.
//! assert!(perm.order()[0] != 0);
//!
//! // For the solver, in the index type that it uses.
//! let (forward, inverse): (Vec<usize>, Vec<usize>) = perm.to_arrays();
//! assert!((0..5).all(|k| inverse[forward[k]] == k));
//! # Ok::<(), sparse_ordering::Error>(())
//! ```
//!
//! # Which method
//!
//! [`Method::Auto`] if you do not know your matrices. If you know that they are
//! large, so that factorising takes seconds, [`Method::Dissection`].
//!
//! # Guarantees
//!
//! * The result is a permutation, whatever the matrix.
//! * The same input gives the same order, on every machine and with any number of
//!   threads.
//! * No unsafe code.
//!
//! # Your own rules
//!
//! [`min_degree`] is AMD with its decisions pulled out into a trait,
//! [`Policy`](min_degree::Policy). [`dissect`] has the settings of nested
//! dissection.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

mod auto;
pub mod dissect;
mod error;
mod fill;
mod graph;
mod index;
mod merged;
pub mod min_degree;
mod parallel;
mod rng;
mod separator;
#[cfg(test)]
mod tests;

pub use error::Error;
pub use graph::{Graph, Perm};
pub use index::Index;

use min_degree::{MergedFill, Options, Stock};

/// How to compute an order.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Method {
    /// Picks one of the others by the size and shape of the matrix, aiming for the
    /// shortest total time of ordering, factorising once and solving once.
    #[default]
    Auto,
    /// Approximate minimum degree: the same order as SuiteSparse AMD with its
    /// default settings. The fastest to compute.
    Amd,
    /// Approximate minimum fill, after merging rows with identical neighbours. Less
    /// fill than AMD, for about 1.2 to 1.5 times its time.
    MinimumFill,
    /// Nested dissection. The least fill on large matrices, for 2 to 3 times the
    /// time of AMD. Worth it if factorising takes much longer than ordering.
    Dissection,
}

impl Method {
    /// Computes an order on the calling thread.
    pub fn order(self, graph: &Graph) -> Perm {
        self.run(graph, false)
    }

    /// The same order, computed with the threads of the current rayon pool where
    /// that helps: only dissection does, also when `Auto` picks it.
    ///
    /// Without the feature `rayon` this is [`order`](Self::order).
    pub fn order_parallel(self, graph: &Graph) -> Perm {
        self.run(graph, true)
    }

    fn run(self, graph: &Graph, parallel: bool) -> Perm {
        match self {
            Method::Auto => auto::order(graph, parallel),
            Method::Amd => min_degree::order(graph, &Stock, &Options::default()),
            Method::MinimumFill => min_degree::order(graph, &MergedFill, &Options::default()),
            Method::Dissection => dissect::order(graph, &dissect::Settings::default(), parallel),
        }
    }
}
