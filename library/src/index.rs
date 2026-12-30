/// Integers that can index rows: `i32`, `i64`, `isize`, `u32`, `u64`, `usize`.
pub trait Index: Copy + private::Sealed {
    /// `None` if negative or too large.
    #[doc(hidden)]
    fn to_usize(self) -> Option<usize>;
    /// Only for numbers of vertices, which fit all these types.
    #[doc(hidden)]
    fn from_vertex(v: i32) -> Self;
}

mod private {
    pub trait Sealed {}
}

macro_rules! index {
    ($($t:ty)*) => {$(
        impl private::Sealed for $t {}
        impl Index for $t {
            fn to_usize(self) -> Option<usize> {
                usize::try_from(self).ok()
            }
            fn from_vertex(v: i32) -> Self {
                v as $t
            }
        }
    )*};
}

index!(i32 i64 isize u32 u64 usize);
