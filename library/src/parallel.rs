//! What dissection needs of rayon, and the same without it.

#[cfg(feature = "rayon")]
use rayon::prelude::*;

/// Runs both, at the same time if `parallel`.
#[cfg(feature = "rayon")]
pub fn join<A: Send, B: Send>(
    parallel: bool,
    a: impl FnOnce() -> A + Send,
    b: impl FnOnce() -> B + Send,
) -> (A, B) {
    if parallel {
        rayon::join(a, b)
    } else {
        (a(), b())
    }
}

#[cfg(not(feature = "rayon"))]
pub fn join<A, B>(_: bool, a: impl FnOnce() -> A, b: impl FnOnce() -> B) -> (A, B) {
    (a(), b())
}

/// Applies `f` to each item, with scratch memory made by `init`.
#[cfg(feature = "rayon")]
pub fn map<S, T: Sync, U: Send>(
    parallel: bool,
    items: &[T],
    init: impl Fn() -> S + Sync + Send,
    f: impl Fn(&mut S, &T) -> U + Sync + Send,
) -> Vec<U> {
    if parallel {
        items.par_iter().map_init(init, f).collect()
    } else {
        let mut scratch = init();
        items.iter().map(|item| f(&mut scratch, item)).collect()
    }
}

#[cfg(not(feature = "rayon"))]
pub fn map<S, T, U>(
    _: bool,
    items: &[T],
    init: impl Fn() -> S,
    f: impl Fn(&mut S, &T) -> U,
) -> Vec<U> {
    let mut scratch = init();
    items.iter().map(|item| f(&mut scratch, item)).collect()
}
