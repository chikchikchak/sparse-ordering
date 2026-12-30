//! `dissect` as it was tested on the "fresh" matrices, kept unchanged so that
//! later versions can be timed against it. Only its unit tests were taken out. Do not improve this copy.

#![allow(dead_code, clippy::all)]

pub mod dissect;

pub mod min_degree;
use ordbench::{graph, rng}; // unchanged since
pub mod separator;
mod variants;
