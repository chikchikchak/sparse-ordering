use std::fmt;

/// What can be wrong with the input. Ordering itself cannot fail.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Error {
    /// The matrix has too many rows or entries for 32-bit indices, see
    /// [`Graph::MAX_ENTRIES`](crate::Graph::MAX_ENTRIES).
    TooLarge,
    /// The column pointers do not have `n + 1` entries, do not begin with 0, go
    /// down, or do not end at the number of row indices.
    BadPointers,
    /// An entry lies outside the matrix, or has a negative index.
    OutOfRange {
        /// Where it is among the row indices or entries.
        position: usize,
    },
    /// The numbers are not each of `0..n` once.
    NotAPermutation {
        /// The first one that is out of range or was there before.
        position: usize,
    },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match self {
            Error::TooLarge => f.write_str("matrix too large for 32-bit indices"),
            Error::BadPointers => f.write_str("the column pointers are not valid"),
            Error::OutOfRange { position } => {
                write!(f, "entry {position} is outside the matrix")
            }
            Error::NotAPermutation { position } => write!(
                f,
                "not a permutation: the number at position {position} is repeated or out of range"
            ),
        }
    }
}

impl std::error::Error for Error {}
