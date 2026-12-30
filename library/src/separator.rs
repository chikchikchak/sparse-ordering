//! Splits a graph in two: a small *separator* whose removal leaves two parts of
//! about equal size with no edge between them.
//!
//! Multilevel, as in METIS (Karypis & Kumar 1998): shrink the graph by merging
//! neighbours, cut the small graph, and undo the merging step by step while
//! improving the separator at each. The improvement step is METIS's one-sided
//! variant of Fiduccia & Mattheyses (1982).

use crate::rng::Rng;

/// Which part a vertex is in: 0, 1, or this.
pub const SEPARATOR: u8 = 2;

/// Graph with weights on vertices and edges.
#[derive(Clone, Default)]
pub struct Weighted {
    pub xadj: Vec<i32>,
    pub adj: Vec<i32>,
    /// Empty if all are 1.
    pub edge: Vec<i32>,
    pub weight: Vec<i32>,
}

impl Weighted {
    pub fn n(&self) -> usize {
        self.weight.len()
    }

    fn range(&self, v: usize) -> std::ops::Range<usize> {
        self.xadj[v] as usize..self.xadj[v + 1] as usize
    }

    pub fn neighbours(&self, v: usize) -> &[i32] {
        &self.adj[self.range(v)]
    }

    pub fn total(&self) -> i64 {
        self.weight.iter().map(|&w| i64::from(w)).sum()
    }
}

/// How to cut. The defaults were chosen on real matrices; the result is a valid
/// order with any others, too.
#[derive(Clone, Debug)]
pub struct Settings {
    /// Pieces are cut in two while both halves would weigh at least this.
    pub smallest: i64,
    /// Graphs up to this size are cut without shrinking them first.
    pub flat: usize,
    /// How many average vertices to merge into one per shrinking step.
    pub group: f64,
    /// First cuts to try; the best one is kept.
    pub tries: usize,
    /// Rounds of improvement at most, each towards both sides.
    pub passes: usize,
    /// How many moves without progress end a pass.
    pub patience: usize,
    /// Penalty for sides of unequal weight, as in
    /// `weight * (1 + skew * d^2)`, where `d` is their difference as a share of the
    /// whole.
    pub skew: f64,
    /// Hard limit: a side may weigh this much more than half.
    pub slack: f64,
}

impl Default for Settings {
    fn default() -> Self {
        Settings {
            smallest: 600,
            flat: 500,
            group: 4.0,
            tries: 2,
            passes: 1,
            patience: 150,
            skew: 1.5,
            slack: 0.4,
        }
    }
}

/// How bad a separator is, and then the weight of the heavier side.
type Cost = (i64, i64);

/// With sides that differ by a share `d` of the whole, a separator counts as
/// `1 + skew * d^2` times its weight: a smaller separator may cost some balance,
/// but not much. Beyond `limit` the penalty is prohibitive.
fn cost(own: i64, sides: [i64; 2], limit: i64, set: &Settings) -> Cost {
    let heavy = sides[0].max(sides[1]);
    let total = own + sides[0] + sides[1];
    let d = (sides[0] - sides[1]) as f64 / total as f64;
    // In hundredths.
    let soft = (own as f64 * 100.0 * (1.0 + set.skew * d * d)) as i64;
    (soft.saturating_add((heavy - limit).max(0) * 100_000), heavy)
}

fn side_limit(total: i64, set: &Settings) -> i64 {
    (((1.0 + set.slack) * total as f64 / 2.0) as i64).clamp(0, total)
}

/// Memory to use again from one cut to the next.
#[derive(Default)]
pub struct Scratch {
    pool: Pool,
    heap: Heap,
    /// Undo log: vertex and the part it was in.
    log: Vec<(i32, u8)>,
    pulled: Vec<i32>,
    near: Vec<i32>,
    /// All -1 between uses.
    local: Vec<i32>,
}

/// A graph and smaller and smaller versions of it.
pub struct Levels {
    /// The graph itself first.
    graphs: Vec<Weighted>,
    /// `maps[k]` gives each vertex of `graphs[k]` its number in `graphs[k + 1]`.
    maps: Vec<Vec<i32>>,
}

impl Levels {
    pub fn new(g: Weighted) -> Self {
        Levels {
            graphs: vec![g],
            maps: Vec::new(),
        }
    }

    pub fn graph(&self) -> &Weighted {
        &self.graphs[0]
    }

    /// Adds smaller versions until there is one of about [`SMALL`] vertices.
    fn complete(&mut self, set: &Settings, pool: &mut Pool) {
        if self.graph().n() <= set.flat {
            return;
        }
        let limit = (3 * self.graph().total() / (2 * SMALL as i64)).max(1) as i32;
        while let Some(last) = self.graphs.last().filter(|g| g.n() > SMALL) {
            let (coarse, map) = shrink(last, limit, set, pool);
            if coarse.n() as f64 > 0.95 * last.n() as f64 {
                pool.give_graph(coarse);
                pool.give(map);
                break;
            }
            self.graphs.push(coarse);
            self.maps.push(map);
        }
    }

    /// The same for the part of the graph between the vertices `ids`. The
    /// smaller versions are those of the whole, with only the groups that have a
    /// member in the part. A group that has lost members keeps all its edges, so
    /// there can be too many of them but never too few, and what separates the
    /// groups still separates the vertices.
    pub fn restrict(&self, ids: &[i32], set: &Settings, scratch: &mut Scratch) -> Levels {
        let Scratch { pool, local, .. } = scratch;
        if local.len() < self.graph().n() {
            local.resize(self.graph().n(), -1);
        }
        let first = subgraph(&self.graphs[0], ids, None, local, pool);
        let mut part = Levels::new(first);
        if ids.len() <= set.flat {
            return part;
        }
        let mut ids = {
            let mut copy = pool.take(ids.len());
            copy.extend_from_slice(ids);
            copy
        };
        for (map, g) in self.maps.iter().zip(&self.graphs[1..]) {
            let fine = part.graphs.last().expect("never empty");
            if fine.n() <= SMALL {
                break;
            }
            let mut new_map = pool.take(ids.len());
            let mut groups = pool.take(g.n());
            let mut weight = pool.take(g.n());
            for (k, &v) in ids.iter().enumerate() {
                let group = map[v as usize];
                let new = &mut local[group as usize];
                if *new < 0 {
                    *new = groups.len() as i32;
                    groups.push(group);
                    weight.push(0);
                }
                new_map.push(*new);
                weight[*new as usize] += fine.weight[k];
            }
            for &group in &groups {
                local[group as usize] = -1;
            }
            let coarse = subgraph(g, &groups, Some(weight), local, pool);
            part.graphs.push(coarse);
            part.maps.push(new_map);
            pool.give(std::mem::replace(&mut ids, groups));
        }
        pool.give(ids);
        part
    }
}

/// Puts every vertex in part 0, 1 or [`SEPARATOR`]. A part can come out empty.
pub fn bisect(
    levels: &mut Levels,
    set: &Settings,
    scratch: &mut Scratch,
    rng: &mut Rng,
) -> Vec<u8> {
    levels.complete(set, &mut scratch.pool);
    let (small, finer) = levels.graphs.split_last().expect("never empty");
    let mut best: Option<(Cost, Vec<u8>)> = None;
    for _ in 0..set.tries.max(1) {
        let mut part = sweep(small, set, rng);
        let cost = refine(small, &mut part, set, scratch);
        if best.as_ref().is_none_or(|b| cost < b.0) {
            best = Some((cost, part));
        }
    }
    let mut part = best.expect("at least one try").1;
    for (g, map) in finer.iter().zip(&levels.maps).rev() {
        part = map.iter().map(|&c| part[c as usize]).collect();
        refine(g, &mut part, set, scratch);
    }
    part
}

/// Shrinking stops at this many vertices.
const SMALL: usize = 100;

/// Merges groups of vertices joined by heavy edges, up to weight `limit`.
/// Returns the smaller graph and the number in it of each vertex.
fn shrink(g: &Weighted, limit: i32, set: &Settings, pool: &mut Pool) -> (Weighted, Vec<i32>) {
    let n = g.n();
    let average = g.total() as f64 / n as f64;
    let limit = limit.min((set.group * average).ceil() as i32).max(2);

    // In the given order, which tends to keep neighbours together, but low
    // degrees first: they have the fewest choices.
    let class = |v: usize| g.neighbours(v).len().isqrt().min(63);
    let mut starts = [0usize; 65];
    for v in 0..n {
        starts[class(v) + 1] += 1;
    }
    for k in 0..64 {
        starts[k + 1] += starts[k];
    }
    let mut order = pool.filled(n, 0);
    for v in 0..n {
        order[starts[class(v)]] = v as i32;
        starts[class(v)] += 1;
    }

    let mut map = pool.filled(n, -1);
    let mut size = pool.take(n);
    let mut left = pool.take(n);
    for &v in order.iter() {
        let v = v as usize;
        if map[v] >= 0 {
            continue;
        }
        let own = g.weight[v];
        // Heaviest edge, then lightest group.
        let mut best = (0, i32::MAX, -1i32);
        let mut consider = |u: i32, edge: i32| {
            if edge < best.0 {
                return false;
            }
            let group = map[u as usize];
            let weight = match group {
                -1 => g.weight[u as usize],
                group => size[group as usize],
            };
            let better = weight + own <= limit && (edge > best.0 || weight < best.1);
            if better {
                best = (edge, weight, u);
            }
            better && group < 0
        };
        if g.edge.is_empty() {
            let _ = g.neighbours(v).iter().any(|&u| consider(u, 1));
        } else {
            for p in g.range(v) {
                consider(g.adj[p], g.edge[p]);
            }
        }
        match best.2 {
            -1 => left.push(v as i32),
            u => {
                let u = u as usize;
                if map[u] < 0 {
                    map[u] = size.len() as i32;
                    size.push(g.weight[u]);
                }
                map[v] = map[u];
                size[map[u] as usize] += own;
            }
        }
    }
    // Vertices left over, such as the arms of a star, join others next to the
    // same neighbour.
    let many = left.len() > n / 10;
    let mut waiting = pool.filled(if many { n } else { 0 }, -1);
    for &v in left.iter() {
        let v = v as usize;
        if many {
            let heaviest = match g.edge.is_empty() {
                true => g.range(v).next(),
                false => g.range(v).max_by_key(|&p| g.edge[p]),
            };
            if let Some(hub) = heaviest.map(|p| g.adj[p] as usize) {
                let group = waiting[hub];
                if group >= 0 && size[group as usize] + g.weight[v] <= limit {
                    map[v] = group;
                    size[group as usize] += g.weight[v];
                    continue;
                }
                waiting[hub] = size.len() as i32;
            }
        }
        map[v] = size.len() as i32;
        size.push(g.weight[v]);
    }

    // Number the groups by their first vertex, to keep neighbours close in
    // memory, and chain their members.
    let count = size.len();
    let mut new = pool.filled(count, -1);
    let mut head = pool.take(count);
    let mut tail = pool.take(count);
    let mut next = pool.filled(n, -1);
    for (v, own) in map.iter_mut().enumerate() {
        let group = *own as usize;
        if new[group] < 0 {
            new[group] = head.len() as i32;
            head.push(v as i32);
            tail.push(v as i32);
        } else {
            let last = &mut tail[new[group] as usize];
            next[*last as usize] = v as i32;
            *last = v as i32;
        }
        *own = new[group];
    }
    let coarse = merge(g, &map, &head, &next, pool);
    for v in [order, size, left, waiting, new, head, tail, next] {
        pool.give(v);
    }
    (coarse, map)
}

/// Builds the graph of groups. The members of group `k` are `head[k]` and what
/// follows it in `next`.
fn merge(g: &Weighted, map: &[i32], head: &[i32], next: &[i32], pool: &mut Pool) -> Weighted {
    let count = head.len();
    // Room for every entry plus one per group for the entries inside it.
    let most = g.adj.len() + count;
    let mut coarse = Weighted {
        xadj: pool.take(count + 1),
        adj: pool.filled(most, 0),
        edge: pool.filled(most, 0),
        weight: pool.take(count),
    };
    coarse.xadj.push(0);
    let mut at = pool.filled(count, -1);
    let mut end = 0;
    for (id, &first) in head.iter().enumerate() {
        // The group itself comes first and is taken out again at the end. There
        // are no branches in the inner loop: they would be unpredictable.
        let begin = end;
        at[id] = begin as i32;
        coarse.adj[begin] = id as i32;
        end += 1;
        let mut add = |u: i32, edge: i32| {
            let c = map[u as usize];
            let slot = &mut at[c as usize];
            let new = *slot < begin as i32;
            let to = if new { end } else { *slot as usize };
            *slot = to as i32;
            coarse.adj[to] = c;
            let sum = &mut coarse.edge[to];
            *sum = if new { 0 } else { *sum } + edge;
            end += usize::from(new);
        };
        let mut weight = 0;
        let mut v = first;
        while v >= 0 {
            weight += g.weight[v as usize];
            let range = g.range(v as usize);
            if g.edge.is_empty() {
                g.adj[range].iter().for_each(|&u| add(u, 1));
            } else {
                let edges = &g.edge[range.clone()];
                (g.adj[range].iter().zip(edges)).for_each(|(&u, &e)| add(u, e));
            }
            v = next[v as usize];
        }
        end -= 1;
        // The next group starts at `end`, so nothing may still point there.
        at[coarse.adj[end] as usize] = -1;
        coarse.adj[begin] = coarse.adj[end];
        coarse.edge[begin] = coarse.edge[end];
        coarse.xadj.push(end as i32);
        coarse.weight.push(weight);
    }
    coarse.adj.truncate(end);
    coarse.edge.truncate(end);
    pool.give(at);
    coarse
}

/// The graph between the vertices `ids`, with new weights or the ones they have.
fn subgraph(
    g: &Weighted,
    ids: &[i32],
    weight: Option<Vec<i32>>,
    local: &mut [i32],
    pool: &mut Pool,
) -> Weighted {
    let mut most = 1;
    for (k, &v) in ids.iter().enumerate() {
        local[v as usize] = k as i32;
        most += g.neighbours(v as usize).len();
    }
    let weight = weight.unwrap_or_else(|| {
        let mut weight = pool.take(ids.len());
        weight.extend(ids.iter().map(|&v| g.weight[v as usize]));
        weight
    });
    let unit = g.edge.is_empty();
    let mut sub = Weighted {
        xadj: pool.take(ids.len() + 1),
        adj: pool.filled(most, 0),
        edge: if unit {
            Vec::new()
        } else {
            pool.filled(most, 0)
        },
        weight,
    };
    sub.xadj.push(0);
    let mut end = 0;
    for &v in ids {
        let range = g.range(v as usize);
        if unit {
            for &u in &g.adj[range] {
                let u = local[u as usize];
                sub.adj[end] = u;
                end += usize::from(u >= 0);
            }
        } else {
            for (&u, &edge) in g.adj[range.clone()].iter().zip(&g.edge[range]) {
                let u = local[u as usize];
                sub.adj[end] = u;
                sub.edge[end] = edge;
                end += usize::from(u >= 0);
            }
        }
        sub.xadj.push(end as i32);
    }
    sub.adj.truncate(end);
    sub.edge.truncate(end);
    for &v in ids {
        local[v as usize] = -1;
    }
    sub
}

impl Scratch {
    /// Hands back graphs that are no longer needed.
    pub fn recycle(&mut self, levels: Levels) {
        levels
            .graphs
            .into_iter()
            .for_each(|g| self.pool.give_graph(g));
        levels.maps.into_iter().for_each(|m| self.pool.give(m));
    }
}

/// A rough first cut: walks breadth-first from a vertex at the edge. Every level
/// of that separates what comes before from what comes after; takes the lightest
/// one that is balanced enough.
fn sweep(g: &Weighted, set: &Settings, rng: &mut Rng) -> Vec<u8> {
    let n = g.n();
    let mut order: Vec<i32> = Vec::with_capacity(n);
    let mut level = vec![-1i32; n];
    let mut walk = |from: usize, order: &mut Vec<i32>| {
        order.clear();
        level.fill(-1);
        let mut root = from;
        while order.len() < n {
            while level[root] >= 0 {
                root = (root + 1) % n;
            }
            let mut next = order.len();
            // Another component: goes on with the next level.
            level[root] = order.last().map_or(0, |&v| level[v as usize] + 1);
            order.push(root as i32);
            while next < order.len() {
                let v = order[next] as usize;
                next += 1;
                for &u in g.neighbours(v) {
                    if level[u as usize] < 0 {
                        level[u as usize] = level[v] + 1;
                        order.push(u);
                    }
                }
            }
        }
    };
    walk(rng.below(n), &mut order);
    let far = order[n - 1] as usize;
    walk(far, &mut order);

    let total = g.total();
    let limit = side_limit(total, set);
    let mut weights = vec![0i64; level[order[n - 1] as usize] as usize + 1];
    for v in 0..n {
        weights[level[v] as usize] += i64::from(g.weight[v]);
    }
    let mut before = 0;
    let mut best = ((i64::MAX, 0), 0);
    for (k, &own) in weights.iter().enumerate() {
        let sides = [before, total - before - own];
        best = best.min((cost(own, sides, limit, set), k as i32));
        before += own;
    }
    let cut = best.1;
    (level.iter())
        .map(|&l| match l == cut {
            true => SEPARATOR,
            false => u8::from(l > cut),
        })
        .collect()
}

/// Improves a separator by moving single vertices: one goes to a side, and its
/// neighbours on the other side take its place. All moves of a pass go to the
/// same side, so a vertex that has left cannot be pulled back in. A pass goes on
/// for a while when things get worse, and in the end returns to its best state.
fn refine(g: &Weighted, part: &mut [u8], set: &Settings, scratch: &mut Scratch) -> Cost {
    let weight = |v: i32| i64::from(g.weight[v as usize]);
    let mut members = Vec::new();
    let mut weights = [0i64; 3];
    for (v, &p) in part.iter().enumerate() {
        weights[p as usize] += i64::from(g.weight[v]);
        if p == SEPARATOR {
            members.push(v as i32);
        }
    }
    let [a, b, mut own] = weights;
    let mut sides = [a, b];
    let limit = side_limit(a + b + own, set);
    let mut result = cost(own, sides, limit, set);
    scratch.heap.fit(g.n());

    // To the lighter side first.
    let mut to = usize::from(sides[1] < sides[0]);
    let mut useless = 0;
    for _ in 0..set.passes.saturating_mul(2) {
        scratch.heap.clear();
        scratch.log.clear();
        for &v in &members {
            let gain = g.weight[v as usize] - pull(g, part, v as usize, 1 - to as u8);
            scratch.heap.push(gain, v);
        }
        let patience = (5 * members.len()).min(set.patience);
        let (mut best_at, mut best_size, mut idle) = (0, (own, sides), 0);
        let before = result;
        // `gain`: the weight the separator loses if `v` leaves.
        while let Some((gain, v)) = scratch.heap.pop() {
            if sides[to] + weight(v) > limit {
                break;
            }
            move_out(g, part, v, to as u8, gain, scratch);
            own -= i64::from(gain);
            sides[to] += weight(v);
            sides[1 - to] -= weight(v) - i64::from(gain);
            let now = cost(own, sides, limit, set);
            if now < result {
                result = now;
                (best_at, best_size, idle) = (scratch.log.len(), (own, sides), 0);
            } else {
                idle += 1;
                let hopeless = now.0 as f64 > 1.05 * result.0 as f64;
                if idle > 3 * patience || idle > patience && hopeless {
                    break;
                }
            }
        }
        (own, sides) = best_size;
        for &(v, p) in scratch.log[best_at..].iter().rev() {
            part[v as usize] = p;
        }
        members.retain(|&v| part[v as usize] == SEPARATOR);
        let pulled = scratch.log[..best_at].iter().filter(|l| l.1 != SEPARATOR);
        members.extend(
            pulled
                .map(|l| l.0)
                .filter(|&v| part[v as usize] == SEPARATOR),
        );

        useless = if result < before { 0 } else { useless + 1 };
        if useless == 2 {
            break;
        }
        to = 1 - to;
    }
    result
}

/// Weight of the neighbours of `v` in part `other`.
fn pull(g: &Weighted, part: &[u8], v: usize, other: u8) -> i32 {
    (g.neighbours(v).iter())
        .map(|&u| g.weight[u as usize] * i32::from(part[u as usize] == other))
        .sum()
}

fn move_out(g: &Weighted, part: &mut [u8], v: i32, to: u8, gain: i32, scratch: &mut Scratch) {
    let other = 1 - to;
    scratch.log.push((v, SEPARATOR));
    part[v as usize] = to;
    if gain == g.weight[v as usize] {
        return; // no neighbours on the other side
    }
    // The loops over all neighbours have no branches, because those would be
    // unpredictable: a list grows only if the entry was meant to stay.
    let list = g.neighbours(v as usize);
    let pulled = &mut scratch.pulled;
    pulled.resize(pulled.len().max(list.len()), 0);
    let mut count = 0;
    for &u in list {
        pulled[count] = u;
        count += usize::from(part[u as usize] == other);
    }
    for &u in &pulled[..count] {
        scratch.log.push((u, other));
        part[u as usize] = SEPARATOR;
        let own = g.weight[u as usize];
        let list = g.neighbours(u as usize);
        let near = &mut scratch.near;
        near.resize(near.len().max(list.len()), 0);
        let mut count = 0;
        let mut gain = own;
        for &x in list {
            let p = part[x as usize];
            gain -= g.weight[x as usize] * i32::from(p == other);
            near[count] = x;
            count += usize::from(p == SEPARATOR);
        }
        for &x in &near[..count] {
            scratch.heap.raise(x, own);
        }
        scratch.heap.push(gain, u);
    }
}

/// Largest key first; keys can be raised while waiting.
#[derive(Default)]
struct Heap {
    items: Vec<(i32, i32)>,
    /// Where each vertex is in `items`, or -1.
    place: Vec<i32>,
}

impl Heap {
    /// Makes room for vertices below `n`.
    fn fit(&mut self, n: usize) {
        if self.place.len() < n {
            self.place.resize(n, -1);
        }
    }

    fn clear(&mut self) {
        for &(_, v) in &self.items {
            self.place[v as usize] = -1;
        }
        self.items.clear();
    }

    fn push(&mut self, key: i32, v: i32) {
        self.items.push((key, v));
        self.up(self.items.len() - 1, (key, v));
    }

    /// Does nothing if `v` is not waiting.
    fn raise(&mut self, v: i32, by: i32) {
        let at = self.place[v as usize];
        if at >= 0 {
            let key = self.items[at as usize].0 + by;
            self.up(at as usize, (key, v));
        }
    }

    fn up(&mut self, mut at: usize, item: (i32, i32)) {
        while at > 0 {
            let parent = (at - 1) / 2;
            if self.items[parent].0 >= item.0 {
                break;
            }
            self.set(at, self.items[parent]);
            at = parent;
        }
        self.set(at, item);
    }

    fn set(&mut self, at: usize, item: (i32, i32)) {
        self.items[at] = item;
        self.place[item.1 as usize] = at as i32;
    }

    fn pop(&mut self) -> Option<(i32, i32)> {
        let last = self.items.pop()?;
        let Some(&top) = self.items.first() else {
            self.place[last.1 as usize] = -1;
            return Some(last);
        };
        self.place[top.1 as usize] = -1;
        let mut at = 0;
        loop {
            let mut child = 2 * at + 1;
            if child >= self.items.len() {
                break;
            }
            if child + 1 < self.items.len() && self.items[child + 1].0 > self.items[child].0 {
                child += 1;
            }
            if self.items[child].0 <= last.0 {
                break;
            }
            self.set(at, self.items[child]);
            at = child;
        }
        self.set(at, last);
        Some(top)
    }
}

/// Vectors to use again. Large ones are costly to allocate: the system hands
/// them out page by page, each cleared first.
#[derive(Default)]
struct Pool(Vec<Vec<i32>>);

impl Pool {
    /// An empty vector with room for `len`, if possible without allocating: the
    /// smallest that will do.
    fn take(&mut self, len: usize) -> Vec<i32> {
        let best = (0..self.0.len())
            .filter(|&i| self.0[i].capacity() >= len)
            .min_by_key(|&i| self.0[i].capacity());
        let mut v = match best {
            Some(i) => self.0.swap_remove(i),
            None => Vec::with_capacity(len),
        };
        v.clear();
        v
    }

    fn filled(&mut self, len: usize, value: i32) -> Vec<i32> {
        let mut v = self.take(len);
        v.resize(len, value);
        v
    }

    fn give(&mut self, v: Vec<i32>) {
        if v.capacity() > 0 {
            self.0.push(v);
        }
    }

    fn give_graph(&mut self, g: Weighted) {
        for v in [g.xadj, g.adj, g.edge, g.weight] {
            self.give(v);
        }
    }
}
