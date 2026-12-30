//! Approximate minimum degree ordering with replaceable decisions.
//!
//! With the default [`Policy`] this returns exactly the permutation SuiteSparse
//! AMD returns (Amestoy, Davis & Duff 1996, 2004). The algorithm follows their
//! code, which is BSD-3-Clause; see `LICENSE-AMD`. Everything that affects only
//! the *quality* of the order is a method of [`Policy`]. Everything needed for
//! *correctness* is in the private engine: whatever a policy returns, the result
//! is a valid permutation.
//!
//! # The algorithm
//!
//! Eliminating a vertex joins its neighbours into a clique. Storing cliques edge
//! by edge would need as much memory as the factor itself, so the graph is kept
//! as a *quotient graph* with two kinds of node:
//!
//! * a **variable** is a vertex not yet eliminated, or several with identical
//!   neighbours, merged; its `weight` says how many;
//! * an **element** is an eliminated pivot, standing for the clique it left.
//!
//! Each variable lists its elements first, then the variables it is still
//! directly joined to. Each step picks the variable with the lowest score, turns
//! it into an element that absorbs all its older elements, and rescores the
//! variables of the new clique. Exact degrees are expensive, so they are
//! estimated from element sizes; that estimate is what makes AMD fast.

use crate::graph::{Graph, Perm, twins};

pub use crate::fill::{MergedFill, logarithmic};

const NONE: i32 = -1;

/// What is known about a variable when its degree has to be re-estimated,
/// because it belongs to the element that was just created.
///
/// Sizes count original vertices, not merged variables.
#[derive(Clone, Copy, Debug)]
pub struct Update {
    /// Vertices merged into this variable.
    pub weight: usize,
    /// The previous estimate.
    pub previous: usize,
    /// Sum over its older elements of the part outside the new element. Counts
    /// a vertex once per element it is in, hence an overestimate.
    pub in_elements: usize,
    /// Vertices joined to it directly, outside the new element.
    pub in_variables: usize,
    /// Size of the new element, this variable included.
    pub clique: usize,
    /// Vertices still to be eliminated, this variable included.
    pub remaining: usize,
}

impl Update {
    /// AMD's estimate: the smallest of three upper bounds on the degree.
    pub fn amd_degree(&self) -> usize {
        let outside = self.previous.min(self.in_elements + self.in_variables);
        (outside + self.clique - self.weight).min(self.remaining - self.weight)
    }
}

/// A variable waiting to be chosen as pivot.
#[derive(Clone, Copy, Debug)]
pub struct Variable {
    /// Its number in the graph being ordered (after [`Policy::start`]).
    pub id: usize,
    /// Vertices merged into this variable.
    pub weight: usize,
    /// Estimated number of neighbours outside the variable itself.
    pub degree: usize,
    /// Size of the newest element it belongs to, itself included; 0 before any.
    pub clique: usize,
    /// How many pairs of its neighbours share one of its elements, and so are
    /// joined already. A pair in several elements may be counted repeatedly.
    /// Always 0 unless [`Policy::COUNT_JOINED`] is set.
    pub joined: u64,
}

/// An end of a bucket of equal scores, see [`Policy::end`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum End {
    /// To be chosen first.
    Front,
    /// To be chosen last.
    Back,
}

/// The decisions that make one minimum-degree method differ from another. Every
/// default is what SuiteSparse AMD does, so a variant overrides only its idea.
pub trait Policy: Sync {
    /// How many variables of the best bucket to compare with [`Self::tie_break`].
    /// 1 takes the first one.
    const LOOKAHEAD: usize = 1;

    /// Whether to compute [`Variable::joined`], which costs a little time.
    const COUNT_JOINED: bool = false;

    /// **Merge first.** Whether to merge vertices with identical neighbours
    /// before the first elimination. AMD only notices them once it has touched
    /// them, so until then their `weight` is 1. That is harmless when scoring by
    /// degree, but a score that uses `weight` would be comparing unlike things.
    fn merge_first(&self) -> bool {
        false
    }

    /// **Starting order.** Renumbers the graph first. AMD breaks ties by
    /// position, so this changes the outcome. `None` keeps the given numbering.
    fn start(&self, _graph: &Graph) -> Option<Perm> {
        None
    }

    /// **Degree estimate** of a variable after an elimination.
    fn degree(&self, update: &Update) -> usize {
        update.amd_degree()
    }

    /// **Score**: the next pivot comes from the lowest non-empty bucket. Values
    /// from `n` up share the last bucket.
    fn bucket(&self, variable: &Variable) -> usize {
        variable.degree
    }

    /// **Ties**: which end of its bucket a variable joins. Pivots are taken from
    /// the front, so `Front` means "most recently touched first".
    fn end(&self, _variable: &Variable) -> End {
        End::Front
    }

    /// **Ties**: lowest wins, then the one nearest the front. Only used if
    /// `LOOKAHEAD > 1`.
    fn tie_break(&self, _variable: &Variable) -> u64 {
        0
    }
}

/// SuiteSparse AMD.
pub struct Stock;

impl Policy for Stock {}

/// SuiteSparse's two control parameters.
#[derive(Clone, Copy, Debug)]
pub struct Options {
    /// Rows with more than `dense * sqrt(n)` entries (and more than 16) are set
    /// aside and ordered last. Negative: only completely full rows.
    pub dense: f64,
    /// Also absorb elements that the new element happens to cover.
    pub aggressive: bool,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            dense: 10.0,
            aggressive: true,
        }
    }
}

/// Orders `graph` with `policy`.
pub fn order<P: Policy>(graph: &Graph, policy: &P, options: &Options) -> Perm {
    let run =
        |g: &Graph| Perm::new(Engine::new(g, policy, options, &[]).run()).expect("engine bug");
    match policy.start(graph) {
        None => run(graph),
        Some(start) => start.then(&run(&graph.relabel(&start))),
    }
}

/// Like [`order`], but gives up once the order so far causes more than about
/// `limit` flops, counted as the sum of the squared column lengths of the factor,
/// diagonal included. Ignores [`Policy::start`].
pub fn order_within<P: Policy>(
    graph: &Graph,
    policy: &P,
    options: &Options,
    limit: f64,
) -> Option<Perm> {
    let mut engine = Engine::new(graph, policy, options, &[]);
    let done = engine.eliminate_within(limit);
    done.then(|| Perm::new(engine.final_order()).expect("engine bug"))
}

/// Part of a larger graph: some vertices to order, followed by the *border*, the
/// vertices outside that they are joined to (so each has a neighbour inside).
/// Edges inside the border are left out.
#[derive(Default)]
pub(crate) struct Piece {
    pub xadj: Vec<i32>,
    pub adj: Vec<i32>,
    /// How many original vertices each one stands for.
    pub weight: Vec<i32>,
    /// Number of the first border vertex.
    pub border: usize,
}

/// Orders the inside of a piece. Border vertices count when scoring, as they
/// should, but are never eliminated. Also returns the cliques that this leaves
/// in the border.
pub(crate) fn order_piece<P: Policy>(piece: &Piece, policy: &P) -> (Vec<i32>, Vec<Vec<i32>>) {
    let options = Options {
        dense: f64::INFINITY, // the border has to stay complete
        aggressive: true,
    };
    let mut engine = Engine::start(
        &piece.xadj,
        &piece.adj,
        Some((&piece.weight, piece.border)),
        policy,
        &options,
        &[],
    );
    engine.eliminate_all();
    let cliques = engine.border_cliques();
    let mut order = engine.final_order();
    order.retain(|&v| (v as usize) < piece.border);
    (order, cliques)
}

/// Orders a graph whose vertices stand for several original ones each, in stages:
/// a vertex cannot be chosen as pivot before every vertex of a lower stage is
/// gone. It may still go early when that costs nothing, namely together with a
/// pivot it is indistinguishable from. Ignores [`Policy::start`].
pub(crate) fn order_weighted<P: Policy>(
    xadj: &[i32],
    adj: &[i32],
    weight: &[i32],
    stage: &[u16],
    policy: &P,
) -> Vec<i32> {
    let options = Options {
        dense: f64::INFINITY,
        aggressive: true,
    };
    let whole = Some((weight, weight.len()));
    Engine::start(xadj, adj, whole, policy, &options, stage).run()
}

/// One elimination, for looking into what a policy did.
#[derive(Clone, Copy, Debug)]
pub struct Pivot {
    /// What the policy knew when it chose this variable.
    pub chosen: Variable,
    /// Its true degree at that moment.
    pub true_degree: usize,
    /// Vertices eliminated in this step, including those that came along free.
    pub eliminated: usize,
}

/// Like [`order`] with default options, but returns the pivots in the sequence
/// they were eliminated. Isolated and dense vertices do not appear.
pub fn trace<P: Policy>(graph: &Graph, policy: &P) -> Vec<Pivot> {
    let start = policy.start(graph);
    let renumbered = start.as_ref().map(|s| graph.relabel(s));
    let graph = renumbered.as_ref().unwrap_or(graph);
    let mut engine = Engine::new(graph, policy, &Options::default(), &[]);
    let mut pivots = Vec::new();
    while engine.eliminated < engine.goal {
        let before = engine.eliminated;
        let pivot = engine.choose_pivot();
        let chosen = engine.variable(pivot);
        engine.build_element(pivot);
        let true_degree = engine.node[pivot].degree as usize;
        engine.absorb_pivot(pivot);
        pivots.push(Pivot {
            chosen,
            true_degree,
            eliminated: engine.eliminated - before,
        });
    }
    pivots
}

/// Enough for any logarithmic score, however small the graph.
const MIN_BUCKETS: usize = 2048;

/// A variable's place in the queue.
#[derive(Clone, Copy)]
struct Link {
    next: i32,
    prev: i32,
    /// `NONE` if it is not in the queue.
    bucket: i32,
}

impl Default for Link {
    fn default() -> Self {
        Link {
            next: NONE,
            prev: NONE,
            bucket: NONE,
        }
    }
}

/// Variables grouped by score, as doubly linked lists.
struct Queue {
    head: Vec<i32>,
    tail: Vec<i32>,
    links: Vec<Link>,
    /// One bit per bucket: whether it has anything in it. Scores can be spread
    /// widely, and this skips 64 empty buckets at a time.
    occupied: Vec<u64>,
    /// No bucket below this one has anything in it.
    lowest: usize,
    /// Number of variables in the queue.
    count: usize,
}

impl Queue {
    fn new(n: usize) -> Self {
        let buckets = n.max(MIN_BUCKETS);
        Queue {
            head: vec![NONE; buckets],
            tail: vec![NONE; buckets],
            links: vec![Link::default(); n],
            occupied: vec![0; buckets.div_ceil(64)],
            lowest: 0,
            count: 0,
        }
    }

    fn insert(&mut self, i: usize, bucket: usize, end: End) {
        let b = bucket.min(self.head.len() - 1);
        self.links[i].bucket = b as i32;
        self.count += 1;
        self.occupied[b / 64] |= 1 << (b % 64);
        self.lowest = self.lowest.min(b);
        let (before, after) = match end {
            End::Front => (NONE, self.head[b]),
            End::Back => (self.tail[b], NONE),
        };
        self.links[i].prev = before;
        self.links[i].next = after;
        self.link(b, before, i as i32, i as i32, after);
    }

    /// Does nothing if `i` is not in the queue.
    fn remove(&mut self, i: usize) {
        if self.links[i].bucket == NONE {
            return;
        }
        let (before, after) = (self.links[i].prev, self.links[i].next);
        let b = std::mem::replace(&mut self.links[i].bucket, NONE) as usize;
        self.count -= 1;
        self.link(b, before, after, before, after);
        if self.head[b] == NONE {
            self.occupied[b / 64] &= !(1 << (b % 64));
        }
    }

    /// Makes `first` follow `before`, and `last` precede `after`.
    fn link(&mut self, b: usize, before: i32, first: i32, last: i32, after: i32) {
        match before {
            NONE => self.head[b] = first,
            _ => self.links[before as usize].next = first,
        }
        match after {
            NONE => self.tail[b] = last,
            _ => self.links[after as usize].prev = last,
        }
    }

    /// First variable of the lowest non-empty bucket.
    fn best(&mut self) -> usize {
        if self.head[self.lowest] == NONE {
            let mut word = self.lowest / 64;
            while self.occupied[word] == 0 {
                word += 1;
            }
            self.lowest = word * 64 + self.occupied[word].trailing_zeros() as usize;
        }
        self.head[self.lowest] as usize
    }
}

/// What is needed together about a vertex, or about the element it became.
#[derive(Clone, Copy)]
struct Node {
    /// Where its list begins; `NONE` once it no longer has one.
    start: i32,
    len: i32,
    /// How many entries at the front of a variable's list are elements.
    elements: i32,
    /// Variables: estimated degree. Elements: current size.
    degree: i32,
    /// Variables: size of the newest element. Elements: pivots + size, at birth.
    clique: i32,
    /// Scratch mark, valid relative to `Engine::flag`: a value below `flag` is
    /// stale, and 0 permanently means "absorbed element".
    mark: i32,
    /// Results of `update_variables`, see [`Update`].
    in_elements: i32,
    in_variables: i32,
}

struct Engine<'a, P> {
    policy: &'a P,
    aggressive: bool,
    /// Number of nodes.
    n: usize,
    /// Sizes from here on count original vertices: all, those to be eliminated,
    /// and those eliminated so far.
    total: usize,
    goal: usize,
    eliminated: usize,
    /// Nodes from this one on are border: never eliminated, see [`Piece`].
    border: usize,

    /// All adjacency lists, back to back, with free space from `free` on.
    lists: Vec<i32>,
    free: usize,
    node: Vec<Node>,

    /// Vertices a node stands for. Negative while a variable is being processed
    /// as a member of the new element; 0 once it is merged into another node.
    weight: Vec<i32>,
    /// The node this one was absorbed into: in the end, the elimination tree.
    parent: Vec<i32>,

    queue: Queue,
    /// Earliest stage in which each variable may be a pivot; empty if there is
    /// only one stage.
    stage: Vec<u16>,
    current_stage: u16,
    /// The vertices by stage, from `waiting` on those of later stages.
    by_stage: Vec<i32>,
    waiting: usize,

    /// Marks below this are stale.
    flag: i32,
    /// `flag` is reset before passing this, so that it cannot overflow.
    flag_limit: i32,
    largest_element: i32,

    /// Part of [`Variable::joined`]; empty unless the policy wants it.
    joined: Vec<u64>,

    /// Hash table for finding variables with identical lists.
    hash_head: Vec<i32>,
    hash_next: Vec<i32>,
    hash: Vec<i32>,

    compactions: usize,
}

/// Stage of a vertex that has been eliminated.
const DONE: u16 = u16::MAX;

/// Vertices by stage, in their given order within each.
fn sorted_by_stage(stage: &[u16]) -> Vec<i32> {
    let mut order: Vec<i32> = (0..stage.len() as i32).collect();
    order.sort_by_key(|&v| stage[v as usize]);
    order
}

impl<'a, P: Policy> Engine<'a, P> {
    fn new(graph: &Graph, policy: &'a P, options: &Options, stage: &[u16]) -> Self {
        Self::start(graph.xadj(), graph.adj(), None, policy, options, stage)
    }

    /// `piece` holds the weights and the first border vertex.
    fn start(
        xadj: &[i32],
        adj: &[i32],
        piece: Option<(&[i32], usize)>,
        policy: &'a P,
        options: &Options,
        stage: &[u16],
    ) -> Self {
        let n = xadj.len() - 1;
        let entries = adj.len();
        let sum = |w: &[i32]| w.iter().map(|&w| w as usize).sum();
        let (total, goal, border) = match piece {
            None => (n, n, n),
            Some((w, border)) => (sum(w), sum(&w[..border]), border),
        };
        // Live lists never outgrow the input, and a new element has at most n
        // members, so this always suffices. The extra fifth saves compactions.
        let mut lists = Vec::with_capacity(entries + entries / 5 + n);
        lists.extend_from_slice(adj);
        lists.resize(entries + entries / 5 + n, 0);
        let node = (xadj.windows(2))
            .map(|x| {
                let list = &adj[x[0] as usize..x[1] as usize];
                Node {
                    start: x[0],
                    len: x[1] - x[0],
                    elements: 0,
                    degree: match piece {
                        None => x[1] - x[0],
                        Some((w, _)) => list.iter().map(|&u| w[u as usize]).sum(),
                    },
                    clique: 0,
                    mark: 1,
                    in_elements: 0,
                    in_variables: 0,
                }
            })
            .collect();
        let mut engine = Engine {
            policy,
            aggressive: options.aggressive,
            n,
            total,
            goal,
            eliminated: 0,
            border,
            lists,
            free: entries,
            node,
            weight: piece.map_or_else(|| vec![1; n], |p| p.0.to_vec()),
            parent: vec![NONE; n],
            queue: Queue::new(n),
            stage: stage.to_vec(),
            current_stage: stage.iter().copied().min().unwrap_or(0),
            by_stage: sorted_by_stage(stage),
            waiting: 0,
            flag: 2,
            flag_limit: i32::MAX - total as i32,
            largest_element: 0,
            joined: vec![0; if P::COUNT_JOINED { n } else { 0 }],
            hash_head: vec![NONE; n],
            hash_next: vec![NONE; n],
            hash: vec![0; n],
            compactions: 0,
        };
        let dense = if options.dense < 0.0 {
            n.saturating_sub(2)
        } else {
            (options.dense * (n as f64).sqrt()) as usize
        };
        let dense = dense.max(16).min(total);
        if policy.merge_first() && piece.is_none() {
            engine.merge_untouched(xadj, adj, dense);
        }
        engine.fill_queue(dense);
        engine
    }

    /// Merges vertices that have the same neighbours, themselves included.
    fn merge_untouched(&mut self, xadj: &[i32], adj: &[i32], dense: usize) {
        for (v, first) in twins(xadj, adj, dense).into_iter().enumerate() {
            if first as usize != v {
                self.absorb_variable(v, first as usize);
                self.weight[first as usize] += 1;
                self.node[first as usize].degree -= 1;
            }
        }
    }

    /// Queues every vertex, except isolated ones (eliminated at once) and dense
    /// ones (left out, ordered last).
    fn fill_queue(&mut self, dense: usize) {
        for i in 0..self.n {
            let degree = self.node[i].degree as usize;
            if self.weight[i] == 0 {
                continue; // merged into another one
            }
            if degree == 0 {
                self.node[i].clique = self.weight[i];
                self.node[i].mark = 0;
                self.node[i].start = NONE;
                self.eliminated += self.weight[i] as usize;
                if !self.stage.is_empty() {
                    self.stage[i] = DONE; // or it would be queued with its stage
                }
            } else if degree > dense {
                self.eliminated += self.weight[i] as usize;
                self.weight[i] = 0;
                self.node[i].start = NONE;
            } else {
                self.enqueue(i);
            }
        }
    }

    fn variable(&self, i: usize) -> Variable {
        Variable {
            id: i,
            weight: self.weight[i] as usize,
            degree: self.node[i].degree as usize,
            clique: self.node[i].clique as usize,
            joined: if P::COUNT_JOINED { self.joined[i] } else { 0 },
        }
    }

    fn enqueue(&mut self, i: usize) {
        if i >= self.border || !self.stage.is_empty() && self.stage[i] > self.current_stage {
            return;
        }
        let v = self.variable(i);
        let (bucket, end) = (self.policy.bucket(&v), self.policy.end(&v));
        self.queue.insert(i, bucket, end);
    }

    fn run(mut self) -> Vec<i32> {
        self.eliminate_all();
        self.final_order()
    }

    fn eliminate_all(&mut self) {
        self.eliminate_within(f64::INFINITY);
    }

    /// Returns whether it finished before the flops passed `limit`.
    fn eliminate_within(&mut self, limit: f64) -> bool {
        let mut flops = 0.0;
        while self.eliminated < self.goal {
            let pivot = self.choose_pivot();
            debug_assert!(self.eliminated + self.weight[pivot] as usize <= self.goal);
            self.build_element(pivot);
            self.absorb_pivot(pivot);
            // The columns get shorter by one each: count them as average ones.
            let columns = f64::from(self.weight[pivot]);
            let length = f64::from(self.node[pivot].degree) + columns / 2.0;
            flops += columns * length * length;
            if flops > limit {
                return false;
            }
        }
        true
    }

    /// Everything that follows from the new element existing.
    fn absorb_pivot(&mut self, pivot: usize) {
        self.measure_overlaps(pivot);
        self.update_variables(pivot);
        self.merge_identical(pivot);
        self.finish_element(pivot);
    }

    /// Moves on to the next stage that has any variables left.
    fn next_stage(&mut self) {
        let alive = |e: &Self, i: usize| e.weight[i] > 0 && e.stage[i] != DONE;
        while !alive(self, self.by_stage[self.waiting] as usize) {
            self.waiting += 1;
        }
        // Merging can have lowered a stage, so this may not be a step forward.
        let next = self.stage[self.by_stage[self.waiting] as usize];
        self.current_stage = self.current_stage.max(next);
        while let Some(&i) = self.by_stage.get(self.waiting) {
            let i = i as usize;
            if alive(self, i) {
                if self.stage[i] > self.current_stage {
                    break;
                }
                self.enqueue(i);
            }
            self.waiting += 1;
        }
    }

    fn choose_pivot(&mut self) -> usize {
        if self.queue.count == 0 {
            self.next_stage();
        }
        let mut best = self.queue.best();
        if P::LOOKAHEAD > 1 {
            let mut best_key = self.policy.tie_break(&self.variable(best));
            let mut i = self.queue.links[best].next;
            for _ in 1..P::LOOKAHEAD {
                if i == NONE {
                    break;
                }
                let key = self.policy.tie_break(&self.variable(i as usize));
                if key < best_key {
                    (best, best_key) = (i as usize, key);
                }
                i = self.queue.links[i as usize].next;
            }
        }
        self.queue.remove(best);
        best
    }

    /// Turns the pivot into an element: the union of its direct neighbours and
    /// of the members of all its elements, which are absorbed.
    fn build_element(&mut self, pivot: usize) {
        let elements = self.node[pivot].elements as usize;
        let variables = self.node[pivot].len as usize - elements;
        self.eliminated += self.weight[pivot] as usize;
        self.weight[pivot] = -self.weight[pivot];
        if !self.stage.is_empty() {
            self.stage[pivot] = DONE;
        }

        let mut size = 0;
        let begin;
        let mut end;
        if elements == 0 {
            // The union is a subset of the pivot's own list: overwrite it.
            begin = self.node[pivot].start as usize;
            end = begin;
            self.collect(begin, variables, &mut end, &mut size);
        } else {
            let first = self.node[pivot].start as usize;
            let members: usize = (first..first + elements)
                .map(|p| self.node[self.lists[p] as usize].len as usize)
                .sum();
            let room = (members + variables).min(self.total - self.eliminated);
            if self.free + room > self.lists.len() {
                self.compact();
            }
            let first = self.node[pivot].start as usize;
            begin = self.free;
            end = begin;
            for p in first..first + elements {
                let e = self.lists[p] as usize;
                self.collect(
                    self.node[e].start as usize,
                    self.node[e].len as usize,
                    &mut end,
                    &mut size,
                );
                self.absorb_element(e, pivot);
            }
            self.collect(first + elements, variables, &mut end, &mut size);
            self.free = end;
        }
        self.node[pivot].start = begin as i32;
        self.node[pivot].len = (end - begin) as i32;
        self.node[pivot].degree = size;
        self.node[pivot].clique = size - self.weight[pivot];
    }

    /// Appends to the new element, at `end`, the variables in a stretch of
    /// `lists` that are not in it yet, and takes them out of the queue.
    fn collect(&mut self, from: usize, count: usize, end: &mut usize, size: &mut i32) {
        for p in from..from + count {
            let i = self.lists[p];
            let weight = self.weight[i as usize];
            if weight > 0 {
                self.weight[i as usize] = -weight;
                *size += weight;
                self.lists[*end] = i;
                *end += 1;
                self.queue.remove(i as usize);
            }
        }
    }

    fn absorb_element(&mut self, e: usize, into: usize) {
        self.parent[e] = into as i32;
        self.node[e].mark = 0;
        self.node[e].start = NONE;
    }

    fn members(&self, element: usize) -> std::ops::Range<usize> {
        let begin = self.node[element].start as usize;
        begin..begin + self.node[element].len as usize
    }

    /// For every older element `e` that shares a variable with the new one, sets
    /// `mark[e] - flag` to the size of the part of `e` outside the new element.
    fn measure_overlaps(&mut self, pivot: usize) {
        self.refresh_flag();
        for m in self.members(pivot) {
            let i = self.lists[m] as usize;
            let weight = -self.weight[i];
            let first = self.node[i].start as usize;
            for p in first..first + self.node[i].elements as usize {
                let e = self.lists[p] as usize;
                let mark = self.node[e].mark;
                if mark >= self.flag {
                    self.node[e].mark = mark - weight;
                } else if mark != 0 {
                    self.node[e].mark = self.flag + self.node[e].degree - weight;
                }
            }
        }
    }

    /// Cleans up the list of each variable in the new element, puts the element
    /// in it, and adds up what lies outside. Variables with nothing outside are
    /// eliminated together with the pivot.
    fn update_variables(&mut self, pivot: usize) {
        for m in self.members(pivot) {
            let i = self.lists[m] as usize;
            let first = self.node[i].start as usize;
            let old_elements = first + self.node[i].elements as usize;
            let old_end = first + self.node[i].len as usize;
            let mut to = first;
            let mut hash = 0u32;

            let mut in_elements = 0;
            let mut joined = 0;
            for p in first..old_elements {
                let e = self.lists[p];
                let mark = self.node[e as usize].mark;
                if mark == 0 {
                    continue;
                }
                let outside = mark - self.flag;
                if outside == 0 && self.aggressive {
                    self.absorb_element(e as usize, pivot);
                    continue;
                }
                in_elements += outside;
                if P::COUNT_JOINED {
                    // Pairs in e that are not both in the new element.
                    let (out, all) = (outside as u64, self.node[e as usize].degree as u64);
                    joined += out * (out - out.min(1)) / 2 + out * (all - out);
                }
                self.lists[to] = e;
                to += 1;
                hash = hash.wrapping_add(e as u32);
            }
            let elements_end = to;

            let mut in_variables = 0;
            for p in old_elements..old_end {
                let j = self.lists[p];
                let weight = self.weight[j as usize];
                if weight > 0 {
                    in_variables += weight;
                    self.lists[to] = j;
                    to += 1;
                    hash = hash.wrapping_add(j as u32);
                }
            }

            if to == first && i < self.border {
                let weight = -self.weight[i];
                self.node[pivot].degree -= weight;
                self.weight[pivot] -= weight;
                self.eliminated += weight as usize;
                self.absorb_variable(i, pivot);
                continue;
            }

            // The new element goes first. There is room: the list has lost at
            // least the pivot itself or an element the pivot absorbed.
            self.lists[to] = self.lists[elements_end];
            self.lists[elements_end] = self.lists[first];
            self.lists[first] = pivot as i32;
            self.node[i].elements = (elements_end - first) as i32 + 1;
            self.node[i].len = (to - first) as i32 + 1;
            self.node[i].in_elements = in_elements;
            self.node[i].in_variables = in_variables;
            if P::COUNT_JOINED {
                self.joined[i] = joined;
            }

            let slot = (hash as usize + usize::from(i >= self.border)) % self.n;
            self.hash[i] = slot as i32;
            self.hash_next[i] = self.hash_head[slot];
            self.hash_head[slot] = i as i32;
        }
        self.largest_element = self.largest_element.max(self.node[pivot].degree);
        self.flag += self.largest_element;
        self.refresh_flag();
    }

    fn absorb_variable(&mut self, i: usize, into: usize) {
        if !self.stage.is_empty() && self.stage[into] != DONE {
            self.stage[into] = self.stage[into].min(self.stage[i]);
        }
        self.parent[i] = into as i32;
        self.weight[i] = 0;
        self.node[i].start = NONE;
    }

    /// Merges variables of the new element whose lists are identical: they will
    /// stay identical, so they can be handled as one from now on.
    fn merge_identical(&mut self, pivot: usize) {
        for m in self.members(pivot) {
            let member = self.lists[m] as usize;
            if self.weight[member] == 0 {
                continue;
            }
            // Take the whole hash bucket; later members will find it empty.
            let slot = self.hash[member] as usize;
            let mut i = std::mem::replace(&mut self.hash_head[slot], NONE);
            while i != NONE && self.hash_next[i as usize] != NONE {
                let keep = i as usize;
                // Every list starts with the new element: no need to compare it.
                for p in self.members(keep).skip(1) {
                    self.node[self.lists[p] as usize].mark = self.flag;
                }
                let mut last = keep;
                let mut j = self.hash_next[keep];
                while j != NONE {
                    let other = j as usize;
                    j = self.hash_next[other];
                    if self.same_list(keep, other) {
                        self.weight[keep] += self.weight[other];
                        self.absorb_variable(other, keep);
                        self.hash_next[last] = j;
                    } else {
                        last = other;
                    }
                }
                self.flag += 1;
                i = self.hash_next[keep];
            }
        }
    }

    /// Whether `other` has the list whose entries were just marked for `keep`.
    fn same_list(&self, keep: usize, other: usize) -> bool {
        self.node[keep].len == self.node[other].len
            && self.node[keep].elements == self.node[other].elements
            && (keep < self.border) == (other < self.border)
            && (self.members(other).skip(1))
                .all(|p| self.node[self.lists[p] as usize].mark == self.flag)
    }

    /// Rescores and requeues the surviving variables, and drops the others from
    /// the new element.
    fn finish_element(&mut self, pivot: usize) {
        let members = self.members(pivot);
        let at_end = members.end == self.free;
        let begin = members.start;
        let mut to = begin;
        for m in members {
            let i = self.lists[m] as usize;
            let weight = -self.weight[i];
            if weight == 0 {
                continue;
            }
            self.weight[i] = weight;
            self.lists[to] = i as i32;
            to += 1;
            if i >= self.border {
                continue; // never chosen, so its score does not matter
            }
            let degree = self.policy.degree(&Update {
                weight: weight as usize,
                previous: self.node[i].degree as usize,
                in_elements: self.node[i].in_elements as usize,
                in_variables: self.node[i].in_variables as usize,
                clique: self.node[pivot].degree as usize,
                remaining: self.total - self.eliminated,
            });
            self.node[i].degree = degree.min(self.total - 1) as i32;
            self.node[i].clique = self.node[pivot].degree;
            if P::COUNT_JOINED {
                // Leave out pairs involving i itself, add those in the new element.
                let inside = (self.node[i].clique - weight) as u64;
                self.joined[i] += inside * inside.saturating_sub(1) / 2;
                self.joined[i] -= weight as u64 * self.node[i].in_elements as u64;
            }
            self.enqueue(i);
        }
        self.weight[pivot] = -self.weight[pivot];
        self.node[pivot].len = (to - begin) as i32;
        if to == begin {
            self.node[pivot].start = NONE;
            self.node[pivot].mark = 0;
        }
        if at_end {
            self.free = to;
        }
    }

    fn refresh_flag(&mut self) {
        if self.flag >= self.flag_limit {
            for node in &mut self.node {
                node.mark = node.mark.min(1);
            }
            self.flag = 2;
        }
    }

    /// Closes the gaps between lists, keeping each list and their order intact.
    fn compact(&mut self) {
        self.compactions += 1;
        // Swap the first entry of each list with a negative tag naming its owner.
        for node in 0..self.n {
            if self.node[node].start != NONE {
                let first = self.node[node].start as usize;
                self.node[node].start = self.lists[first];
                self.lists[first] = -(node as i32) - 1;
            }
        }
        let mut from = 0;
        let mut to = 0;
        while from < self.free {
            let tag = self.lists[from];
            if tag >= 0 {
                from += 1;
                continue;
            }
            let node = (-(tag + 1)) as usize;
            let len = self.node[node].len as usize;
            self.lists[to] = self.node[node].start;
            self.lists.copy_within(from + 1..from + len, to + 1);
            self.node[node].start = to as i32;
            from += len;
            to += len;
        }
        self.free = to;
    }

    /// The elements left once everything but the border is gone, as lists of
    /// border vertices.
    fn border_cliques(&self) -> Vec<Vec<i32>> {
        // Border vertices merged into the same one, as linked lists.
        let mut next = vec![NONE; self.n];
        for v in (self.border..self.n).filter(|&v| self.weight[v] == 0) {
            let mut into = self.parent[v] as usize;
            while self.weight[into] == 0 {
                into = self.parent[into] as usize;
            }
            next[v] = std::mem::replace(&mut next[into], v as i32);
        }
        (0..self.border)
            .filter(|&e| self.node[e].start != NONE && self.weight[e] > 0)
            .map(|e| {
                let mut clique = Vec::new();
                for m in self.members(e) {
                    let mut v = self.lists[m];
                    if self.weight[v as usize] > 0 {
                        while v != NONE {
                            clique.push(v);
                            v = next[v as usize];
                        }
                    }
                }
                clique
            })
            .collect()
    }

    /// Reads the elimination order off the tree of absorbed nodes: children
    /// before parents, the child with the largest front last, merged variables
    /// next to the pivot they went with, dense rows at the very end.
    fn final_order(mut self) -> Vec<i32> {
        let n = self.n;
        let is_pivot = |weight: &[i32], v: usize| weight[v] > 0;

        // Point every merged variable directly at its pivot.
        for i in 0..n {
            if is_pivot(&self.weight, i) || self.parent[i] == NONE {
                continue;
            }
            let mut pivot = self.parent[i] as usize;
            while !is_pivot(&self.weight, pivot) {
                pivot = self.parent[pivot] as usize;
            }
            let mut j = i;
            while !is_pivot(&self.weight, j) {
                j = std::mem::replace(&mut self.parent[j], pivot as i32) as usize;
            }
        }

        let mut child = vec![NONE; n];
        let mut sibling = vec![NONE; n];
        for v in (0..n).rev().filter(|&v| is_pivot(&self.weight, v)) {
            if self.parent[v] != NONE {
                let parent = self.parent[v] as usize;
                sibling[v] = child[parent];
                child[parent] = v as i32;
            }
        }
        for first in &mut child {
            move_largest_last(first, &mut sibling, &self.node);
        }

        // Nodes per pivot. Not the same as its weight if nodes had weights.
        let mut nodes = vec![1i32; n];
        for v in (0..n).filter(|&v| !is_pivot(&self.weight, v)) {
            if self.parent[v] != NONE {
                nodes[self.parent[v] as usize] += 1;
            }
        }
        // `position[v]`: next free place among the vertices of pivot v.
        let mut position = vec![0i32; n];
        let mut placed = 0;
        let mut stack = Vec::new();
        for root in 0..n {
            if !is_pivot(&self.weight, root) || self.parent[root] != NONE {
                continue;
            }
            stack.push(root);
            while let Some(&v) = stack.last() {
                let next = child[v];
                if next != NONE {
                    child[v] = sibling[next as usize];
                    stack.push(next as usize);
                } else {
                    position[v] = placed;
                    placed += nodes[v];
                    stack.pop();
                }
            }
        }

        // Merged variables take the first places of their pivot's block, the
        // pivot itself the last.
        let mut order = vec![0i32; n];
        for v in (0..n).filter(|&v| !is_pivot(&self.weight, v)) {
            let place = match self.parent[v] {
                NONE => &mut placed,
                pivot => &mut position[pivot as usize],
            };
            order[*place as usize] = v as i32;
            *place += 1;
        }
        for v in (0..n).filter(|&v| is_pivot(&self.weight, v)) {
            order[position[v] as usize] = v as i32;
        }
        order
    }
}

/// Moves the last of the largest nodes in a sibling list to its end.
fn move_largest_last(first: &mut i32, sibling: &mut [i32], node: &[Node]) {
    let (mut largest, mut before_largest) = (NONE, NONE);
    let (mut v, mut last) = (*first, NONE);
    while v != NONE {
        if largest == NONE || node[v as usize].clique >= node[largest as usize].clique {
            (largest, before_largest) = (v, last);
        }
        last = v;
        v = sibling[v as usize];
    }
    if largest == last {
        return;
    }
    let after = std::mem::replace(&mut sibling[largest as usize], NONE);
    match before_largest {
        NONE => *first = after,
        before => sibling[before as usize] = after,
    }
    sibling[last as usize] = largest;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::{Rng, random_perm};

    fn random_graph(rng: &mut Rng, n: usize, edges: usize) -> Graph {
        let edges: Vec<(u32, u32)> = (0..edges)
            .map(|_| (rng.below(n) as u32, rng.below(n) as u32))
            .collect();
        Graph::from_entries(n, &edges).unwrap()
    }

    /// Running out of list space or of marker values must be invisible.
    #[test]
    fn compaction_and_flag_resets_do_not_change_the_result() {
        let mut rng = Rng::new(3);
        let options = Options::default();
        let mut compactions = 0;
        for _ in 0..300 {
            let n = 50 + rng.below(400);
            let edges = n * (1 + rng.below(6));
            let g = random_graph(&mut rng, n, edges);
            let expected = Engine::new(&g, &Stock, &options, &[]).run();

            let mut tight = Engine::new(&g, &Stock, &options, &[]);
            tight.lists.truncate(g.adj().len() + n); // the documented minimum
            tight.flag_limit = 3; // reset at every opportunity
            tight.eliminate_all();
            compactions += tight.compactions;
            assert_eq!(tight.final_order(), expected);
        }
        assert!(
            compactions > 100,
            "only {compactions} compactions exercised"
        );
    }

    /// Wild answers from a policy may cost quality, never validity.
    #[test]
    fn any_policy_gives_a_permutation() {
        struct Chaos;
        impl Policy for Chaos {
            const LOOKAHEAD: usize = 5;
            const COUNT_JOINED: bool = true;
            fn merge_first(&self) -> bool {
                true
            }
            fn start(&self, graph: &Graph) -> Option<Perm> {
                Some(random_perm(graph.n(), 4))
            }
            fn degree(&self, u: &Update) -> usize {
                u.previous
                    .wrapping_mul(0x9E37_79B9)
                    .wrapping_add(u.in_elements)
            }
            fn bucket(&self, v: &Variable) -> usize {
                v.degree.wrapping_mul(v.id ^ 0x55) ^ v.clique
            }
            fn end(&self, v: &Variable) -> End {
                if v.id % 3 == 0 { End::Back } else { End::Front }
            }
            fn tie_break(&self, v: &Variable) -> u64 {
                (v.id * 7919 % 101) as u64
            }
        }
        let mut rng = Rng::new(5);
        for _ in 0..500 {
            let n = 1 + rng.below(200);
            let edges = rng.below(n * 5);
            let g = random_graph(&mut rng, n, edges);
            // `order` panics unless the engine returns a permutation.
            assert_eq!(order(&g, &Chaos, &Options::default()).len(), n);
        }
    }

    /// Vertices with the same neighbours, in blocks, plus a random rest.
    fn blocky_graph(rng: &mut Rng, blocks: usize, size: usize, links: usize) -> Graph {
        let mut edges = Vec::new();
        for b in 0..blocks {
            for x in 0..size {
                edges.extend((0..x).map(|y| ((b * size + x) as u32, (b * size + y) as u32)));
            }
        }
        for _ in 0..links {
            let (a, b) = (rng.below(blocks), rng.below(blocks));
            for x in 0..size {
                edges.extend((0..size).map(|y| ((a * size + x) as u32, (b * size + y) as u32)));
            }
        }
        Graph::from_entries(blocks * size, &edges).unwrap()
    }

    struct Merging;
    impl Policy for Merging {
        const COUNT_JOINED: bool = true;
        fn merge_first(&self) -> bool {
            true
        }
    }

    #[test]
    fn merging_first_finds_all_identical_vertices() {
        let mut rng = Rng::new(6);
        for _ in 0..200 {
            let (blocks, size) = (2 + rng.below(30), 1 + rng.below(6));
            let links = rng.below(blocks * 3);
            let g = blocky_graph(&mut rng, blocks, size, links);
            let engine = Engine::new(&g, &Merging, &Options::default(), &[]);
            let closed = |v: usize| {
                let mut list = g.neighbours(v).to_vec();
                list.push(v as i32);
                list.sort_unstable();
                list
            };
            let distinct: std::collections::HashSet<_> = (0..g.n()).map(closed).collect();
            // Dense vertices are left alone, and have no weight.
            if (0..g.n()).all(|v| g.neighbours(v).len() <= 16) {
                let kept = engine.weight.iter().filter(|&&w| w > 0).count();
                assert_eq!(kept, distinct.len());
                for v in (0..g.n()).filter(|&v| engine.weight[v] > 0) {
                    let twins = (0..g.n()).filter(|&u| closed(u) == closed(v)).count();
                    assert_eq!(engine.weight[v] as usize, twins);
                    assert_eq!(engine.node[v].degree as usize, closed(v).len() - twins);
                }
            }
            assert_eq!(order(&g, &Merging, &Options::default()).len(), g.n());
        }
    }

    /// With at most two elements nothing is counted twice, so `joined` must be
    /// the literal number of joined pairs of vertices.
    #[test]
    fn joined_pairs_match_a_literal_count() {
        let mut rng = Rng::new(7);
        let mut checked = 0;
        for round in 0..300 {
            let g = if round % 2 == 0 {
                let n = 20 + rng.below(100);
                let edges = n * (1 + rng.below(3));
                random_graph(&mut rng, n, edges)
            } else {
                let blocks = 5 + rng.below(20);
                blocky_graph(&mut rng, blocks, 3, blocks * 2)
            };
            let mut e = Engine::new(&g, &Merging, &Options::default(), &[]);
            while e.eliminated < e.n {
                let pivot = e.choose_pivot();
                e.build_element(pivot);
                e.absorb_pivot(pivot);
                if e.node[pivot].len == 0 {
                    continue;
                }
                for m in e.members(pivot) {
                    let i = e.lists[m] as usize;
                    if e.node[i].elements > 2 {
                        continue;
                    }
                    let first = e.node[i].start as usize;
                    let sets: Vec<Vec<usize>> = (first..first + e.node[i].elements as usize)
                        .map(|p| {
                            e.members(e.lists[p] as usize)
                                .map(|q| e.lists[q] as usize)
                                .filter(|&v| v != i && e.weight[v] > 0)
                                .collect()
                        })
                        .collect();
                    let mut pairs = std::collections::HashSet::new();
                    for set in &sets {
                        for &a in set {
                            pairs.extend(set.iter().filter(|&&b| b <= a).map(|&b| (a, b)));
                        }
                    }
                    let literal: u64 = (pairs.iter())
                        .map(|&(a, b)| {
                            let (wa, wb) = (e.weight[a] as u64, e.weight[b] as u64);
                            if a == b { wa * (wa - 1) / 2 } else { wa * wb }
                        })
                        .sum();
                    assert_eq!(e.joined[i], literal, "round {round}, variable {i}");
                    checked += usize::from(sets.len() == 2);
                }
            }
        }
        assert!(checked > 2000, "only {checked} variables with two elements");
    }
}
