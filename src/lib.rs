//! Exact fill-in benchmark for sparse symmetric elimination orderings.
//!
//! The pipeline is: [`dataset`] loads a matrix as a [`graph::Graph`], an
//! [`orderings::Ordering`] turns it into a [`graph::Perm`], and
//! [`symbolic::score`] counts exactly what that order costs.
//!
//! The orderings of our own are in the crate `sparse-ordering`, in `library/`.

pub mod bench;
pub mod dataset;
pub mod explain;
pub mod gap;
pub mod matrix_market;
pub mod orderings;
pub mod rng;
pub mod rule;
pub mod scotch;
pub mod search;
pub mod stats;
pub mod symbolic;
pub mod trial;
pub mod variants;
pub mod verify;

pub use sparse_ordering::{dissect, min_degree};

pub mod graph {
    pub use sparse_ordering::{Graph, Perm};
}
