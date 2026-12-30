//! Adjacency structure of a symmetric sparse matrix, and permutations of it.

use crate::{Error, Index};

/// The pattern of a symmetric matrix without its diagonal, as a graph: vertex `v`
/// is row and column `v`, and each nonzero off the diagonal is an edge.
///
/// Lists of neighbours are sorted, without duplicates, and contain both
/// directions of every edge.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Graph {
    xadj: Vec<i32>,
    adj: Vec<i32>,
}

impl Graph {
    /// Most entries that the two triangles together may have without the diagonal.
    /// Keeps all sums of list lengths within 32 bits.
    pub const MAX_ENTRIES: usize = i32::MAX as usize / 4;

    /// Reads the pattern of an `n` by `n` matrix in compressed column form, or
    /// compressed row form, which comes to the same here.
    ///
    /// Row indices of column `j` are `row_idx[col_ptr[j]..col_ptr[j + 1]]`. They
    /// need not be sorted. The matrix can be given in full or as one triangle; if
    /// it is not symmetric this takes the pattern of `A + A^T`. Diagonal entries
    /// and duplicates are ignored. Takes linear time.
    ///
    /// ```
    /// use sparse_ordering::Graph;
    /// // 4 1 .
    /// // 1 4 2     the lower triangle, diagonal included
    /// // . 2 4
    /// let graph = Graph::from_csc(3, &[0, 2, 4, 5], &[0, 1, 1, 2, 2])?;
    /// assert_eq!(graph.neighbours(1), [0, 2]);
    /// # Ok::<(), sparse_ordering::Error>(())
    /// ```
    pub fn from_csc<I: Index>(n: usize, col_ptr: &[I], row_idx: &[I]) -> Result<Self, Error> {
        if n >= Self::MAX_ENTRIES {
            return Err(Error::TooLarge);
        }
        let start: Option<Vec<usize>> = col_ptr.iter().map(|p| p.to_usize()).collect();
        let start = start.ok_or(Error::BadPointers)?;
        let valid =
            start.len() == n + 1 && start[0] == 0 && start[n] == row_idx.len() && start.is_sorted();
        if !valid {
            return Err(Error::BadPointers);
        }
        let rows = (row_idx.iter().enumerate()).map(|(position, &i)| match i.to_usize() {
            Some(i) if i < n => Ok(i as i32),
            _ => Err(Error::OutOfRange { position }),
        });
        let rows = rows.collect::<Result<Vec<i32>, Error>>()?;
        Self::from_lists(&Lists { start, rows })
    }

    /// Reads the pattern of an `n` by `n` matrix as (row, column) pairs, in any
    /// order. As with [`from_csc`](Self::from_csc), one triangle is enough.
    pub fn from_entries(n: usize, entries: &[(u32, u32)]) -> Result<Self, Error> {
        if n >= Self::MAX_ENTRIES {
            return Err(Error::TooLarge);
        }
        let outside = |&(i, j): &(u32, u32)| i as usize >= n || j as usize >= n;
        if let Some(position) = entries.iter().position(outside) {
            return Err(Error::OutOfRange { position });
        }
        let mut start = vec![0usize; n + 1];
        for &(_, j) in entries {
            start[j as usize + 1] += 1;
        }
        for v in 0..n {
            start[v + 1] += start[v];
        }
        let mut next = start.clone();
        let mut rows = vec![0i32; entries.len()];
        for &(i, j) in entries {
            rows[next[j as usize]] = i as i32;
            next[j as usize] += 1;
        }
        Self::from_lists(&Lists { start, rows })
    }

    fn from_lists(a: &Lists) -> Result<Self, Error> {
        // Transposing sorts, too.
        let across = a.transpose();
        let symmetric = (0..a.n()).all(|v| {
            let list = a.list(v).iter().filter(|&&u| u as usize != v);
            list.eq(across.list(v))
        });
        let sorted = if symmetric {
            None
        } else {
            Some(across.transpose())
        };
        let mut xadj = Vec::with_capacity(a.n() + 1);
        let mut adj: Vec<i32> = Vec::with_capacity(match &sorted {
            None => across.rows.len(),
            Some(sorted) => across.rows.len() + sorted.rows.len(),
        });
        xadj.push(0);
        for v in 0..a.n() {
            let first = adj.len();
            let mut add = |u: i32| {
                if adj.len() == first || adj[adj.len() - 1] != u {
                    adj.push(u);
                }
            };
            let one = across.list(v);
            let two = sorted.as_ref().map_or(&[][..], |s| s.list(v));
            let (mut i, mut j) = (0, 0);
            while i < one.len() || j < two.len() {
                if j == two.len() || i < one.len() && one[i] <= two[j] {
                    add(one[i]);
                    i += 1;
                } else {
                    add(two[j]);
                    j += 1;
                }
            }
            if adj.len() > Self::MAX_ENTRIES {
                return Err(Error::TooLarge);
            }
            xadj.push(adj.len() as i32);
        }
        adj.shrink_to_fit();
        Ok(Graph { xadj, adj })
    }

    /// Number of vertices, i.e. rows.
    pub fn n(&self) -> usize {
        self.xadj.len() - 1
    }

    /// Number of edges, i.e. nonzeros strictly below the diagonal.
    pub fn edges(&self) -> usize {
        self.adj.len() / 2
    }

    /// The rows with a nonzero in column `v`, sorted, without `v` itself.
    pub fn neighbours(&self, v: usize) -> &[i32] {
        &self.adj[self.xadj[v] as usize..self.xadj[v + 1] as usize]
    }

    /// Where the list of each vertex begins in [`adj`](Self::adj), and the end of
    /// the last one.
    pub fn xadj(&self) -> &[i32] {
        &self.xadj
    }

    /// All lists of neighbours, one behind the other.
    pub fn adj(&self) -> &[i32] {
        &self.adj
    }

    /// The same graph renumbered so that new vertex `k` is old vertex
    /// `perm.order()[k]`. Linear time; lists come out sorted.
    pub fn relabel(&self, perm: &Perm) -> Graph {
        assert_eq!(self.n(), perm.len());
        let inv = perm.inverse();
        let mut xadj = Vec::with_capacity(self.n() + 1);
        xadj.push(0i32);
        let mut total = 0;
        for &old in perm.order() {
            total += self.neighbours(old as usize).len() as i32;
            xadj.push(total);
        }
        let mut next = xadj.clone();
        let mut adj = vec![0i32; self.adj.len()];
        for (new, &old) in perm.order().iter().enumerate() {
            for &u in self.neighbours(old as usize) {
                let slot = &mut next[inv[u as usize] as usize];
                adj[*slot as usize] = new as i32;
                *slot += 1;
            }
        }
        Graph { xadj, adj }
    }
}

/// The pattern of any square matrix, by column.
struct Lists {
    start: Vec<usize>,
    rows: Vec<i32>,
}

impl Lists {
    fn n(&self) -> usize {
        self.start.len() - 1
    }

    fn list(&self, v: usize) -> &[i32] {
        &self.rows[self.start[v]..self.start[v + 1]]
    }

    /// The transpose, with sorted lists and without the diagonal.
    fn transpose(&self) -> Lists {
        let n = self.n();
        let mut start = vec![0usize; n + 1];
        for v in 0..n {
            for &u in self.list(v) {
                start[u as usize + 1] += usize::from(u as usize != v);
            }
        }
        for v in 0..n {
            start[v + 1] += start[v];
        }
        let mut next = start.clone();
        let mut rows = vec![0i32; start[n]];
        for v in 0..n {
            for &u in self.list(v).iter().filter(|&&u| u as usize != v) {
                rows[next[u as usize]] = v as i32;
                next[u as usize] += 1;
            }
        }
        Lists { start, rows }
    }
}

/// An elimination order: `order()[k]` is the row eliminated at step `k`.
///
/// Always a genuine permutation of `0..len()`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Perm(Vec<i32>);

impl Perm {
    /// Checks that `order` holds each of `0..order.len()` once.
    pub fn new(order: Vec<i32>) -> Result<Self, Error> {
        let mut seen = vec![false; order.len()];
        for (position, &v) in order.iter().enumerate() {
            let slot = usize::try_from(v).ok().and_then(|v| seen.get_mut(v));
            if slot.is_none_or(|s| std::mem::replace(s, true)) {
                return Err(Error::NotAPermutation { position });
            }
        }
        Ok(Perm(order))
    }

    /// Leaves everything where it is.
    pub fn identity(n: usize) -> Self {
        Perm((0..n as i32).collect())
    }

    /// Number of rows.
    pub fn len(&self) -> usize {
        self.0.len()
    }

    /// Whether the matrix has no rows.
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// `order()[k]` is the row eliminated at step `k`: row `k` of the reordered
    /// matrix is row `order()[k]` of the original.
    pub fn order(&self) -> &[i32] {
        &self.0
    }

    /// `inverse()[v]` is the step at which row `v` is eliminated.
    pub fn inverse(&self) -> Vec<i32> {
        let mut inv = vec![0; self.0.len()];
        for (k, &v) in self.0.iter().enumerate() {
            inv[v as usize] = k as i32;
        }
        inv
    }

    /// [`order`](Self::order) and [`inverse`](Self::inverse) in the index type
    /// that your solver wants.
    pub fn to_arrays<I: Index>(&self) -> (Vec<I>, Vec<I>) {
        let convert = |list: &[i32]| list.iter().map(|&v| I::from_vertex(v)).collect();
        (convert(&self.0), convert(&self.inverse()))
    }

    /// Translates an order found on `graph.relabel(self)` back to `graph`.
    pub fn then(&self, inner: &Perm) -> Perm {
        assert_eq!(self.len(), inner.len());
        Perm(inner.0.iter().map(|&k| self.0[k as usize]).collect())
    }
}

/// For each vertex, the first one with the same neighbours, counting a vertex as
/// its own neighbour: often itself. Lists have to be sorted. Leaves alone those
/// with more than `longest` entries.
pub(crate) fn twins(xadj: &[i32], adj: &[i32], longest: usize) -> Vec<i32> {
    let n = xadj.len() - 1;
    let neighbours = |v: usize| &adj[xadj[v] as usize..xadj[v + 1] as usize];
    let mut first: Vec<i32> = (0..n as i32).collect();
    // Equal sets have equal sums, which rules out nearly all other pairs. Those
    // with sums that share a slot of the table are chained.
    let mut sum = vec![0u32; n];
    let mut next = vec![-1i32; n];
    let bits = n.max(2).ilog2() + 1;
    let mut table = vec![-1i32; 1 << bits];
    for v in 0..n {
        let list = neighbours(v);
        if list.len() > longest {
            continue;
        }
        let own = (list.iter()).fold(v as u32, |sum, &u| sum.wrapping_add(u as u32));
        sum[v] = own;
        let slot = &mut table[(own.wrapping_mul(0x9E37_79B9) >> (32 - bits)) as usize];
        let mut other = *slot;
        while other >= 0 {
            let o = other as usize;
            if sum[o] == own {
                let others = neighbours(o);
                let same = others.len() == list.len()
                    && (list.iter().filter(|&&x| x != other))
                        .eq(others.iter().filter(|&&x| x as usize != v));
                // Without an edge between them, equal lists are not enough.
                if same && list.binary_search(&other).is_ok() {
                    break;
                }
            }
            other = next[o];
        }
        if other >= 0 {
            first[v] = other;
        } else {
            next[v] = std::mem::replace(slot, v as i32);
        }
    }
    first
}
