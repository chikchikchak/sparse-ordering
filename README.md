# ordbench

**To order your own matrices, use the library in [`library/`](library/README.md)**
(crate `sparse-ordering`). The rest is the benchmark that it was developed with.

Measures how good a sparse matrix ordering is, exactly.

When a sparse symmetric matrix is factorised, the order in which rows are
eliminated decides how many new nonzeros ("fill-in") appear, and so how much
memory and time the solver needs. This tool scores an ordering by counting those
nonzeros, compares it with the standard algorithm (AMD) and with METIS, and
checks whether an apparent improvement could just be luck.

## Use

```
cargo run --release -- fetch     # download 176 SuiteSparse matrices (1.1 GB)
cargo run --release -- verify    # check the data and the scorer
cargo run --release -- try       # compare variants of AMD, quality only
cargo run --release -- bench     # score everything with timings, about a minute
cargo test --workspace
```

`bench` writes `results/dev-report.txt` and `results/dev-scores.csv`. Run it on
an otherwise idle machine: the scores never change, but the times do.

## Which ordering to use

| Ordering | For | Compared with |
|---|---|---|
| `auto` | anything: it picks one of the other two, or AMD, by itself | see "`auto`" below |
| `dissect` | large matrices: AMD needs more than about 5e9 flops | fill of METIS at about a third of its ordering time |
| `merged-fill` | medium ones | less fill than AMD at 1.2x to 1.5x its time |

With several cores, `auto-threads` and `dissect-threads` give the same orderings
sooner. None of this is a new idea; see the "Prior work" parts below. In the library
they are `Method::Auto`, `Dissection` and `MinimumFill`.

## Try an idea

`library/src/min_degree.rs` is AMD with its decisions pulled out into a trait, `Policy`:

| Method | Decision | What AMD does |
|---|---|---|
| `start` | numbering to start from | keeps the given one |
| `merge_first` | merge identical rows before starting | no, only once it meets them |
| `degree` | estimate of a variable's degree | smallest of three upper bounds |
| `bucket` | score; lowest is eliminated first | the degree |
| `end`, `tie_break`, `LOOKAHEAD` | choice between equal scores | most recently touched |

Override one, add a line to `variants()` in `src/variants.rs`, and compare:

```
cargo run --release -- try my-idea --seeds 0    # a few seconds
cargo run --release -- try my-idea              # also on shuffled matrices
cargo run --release -- bench --with my-idea     # with timings, against METIS
```

To see why a variant does badly on a matrix, compare its pivots with AMD's:
`cargo run --release -- explain trdheim score-mean-fill`.

A policy cannot produce an invalid ordering, only a bad one. `src/variants.rs`
also has eight simple examples. They illustrate the decisions; the fill-based
scores follow Rothberg & Eisenstat (1998) and are not new.

`try` tests each idea on the matrices as they come and on shuffled copies. Trust
an idea that wins on both. And the more ideas you try, the likelier it is that
the best one is partly luck: that is what the hidden test set is for.

For something that is not a variation on AMD, implement `Ordering` in
`src/orderings.rs` and add it to `contenders()`.

## `merged-fill`

1. Merge rows with identical neighbours before starting.
2. Repeatedly eliminate the variable with the lowest
   `(new neighbour pairs it would join) / weight^0.75`, where pairs that already
   share *any* element do not count as new.

**This is not a new algorithm.** See "Prior work" below.

It was chosen with `ordbench search`, which reads rules from a file and applies
a pass mark fixed beforehand: at most 0.95x AMD's work on both original and
shuffled matrices, and no matrix above 1.5x. Time had to stay within 1.5x AMD's.

```
cargo run --release -- search searches/round1.txt
cargo run --release -- search searches/ablation.txt
```

Results relative to AMD (lower is better). The holdout was used once, on
2026-12-30, after the rule was frozen; it had no part in choosing it.

| | Pass mark | Dev (61) | Holdout (26) |
|---|---|---|---|
| flops, original numbering | 0.95 | 0.78 | 0.80 (95% 0.71 to 0.90) |
| flops, shuffled | 0.95 | 0.75 | 0.82 (95% 0.74 to 0.89) |
| flops, worst matrix | 1.5 | 1.18 | 1.34 |
| nnz(L), original numbering | - | 0.91 | 0.91 |
| ordering time | 1.5 | about 1.3 | 1.35 |
| for comparison: METIS flops | - | 0.72 | 0.63 |
| for comparison: METIS time | - | about 7 | 7.6 |

### Prior work

| Part | Already in |
|---|---|
| Merge identical rows first | Ashcraft 1995, *Compressed graphs and the minimum degree algorithm* |
| Score by new fill per vertex | Rothberg & Eisenstat 1998 (AMMF), about 25% fewer flops than AMD |
| Do not count pairs joined by *any* element | Ng & Raghavan 1999 (MMDF); MUMPS `MUMPS_HAMF4`, 2000 or earlier |

The MUMPS score is `(DEG*(DEG-1+2*DEGME) - WF) / (weight + 1)`. When its degree
bounds are not active, the numerator is exactly twice the new fill used here. So
the only difference in the score is `weight^0.75` instead of `weight + 1`, and
for groups of up to about 30 rows those are nearly proportional.

`mumps-fill-merged` is that score on this engine, with the merge. flops relative
to AMD on the dev matrices (original, shuffled):

| | original | shuffled |
|---|---|---|
| `merged-fill` | 0.78 | 0.75 |
| `mumps-fill-merged` | 0.79 | 0.76 |
| `mumps-fill` (no merge) | 0.85 | 0.82 |
| `feral-amf` crate (MUMPS's rule, independent code) | 0.86 | 0.82 |

The 1998 and 1999 papers were read through Davis, Rajamanickam & Sid-Lakhdar,
*A survey of direct methods for sparse linear systems* (section 8.4), not
in full. The MUMPS formula was read in its
source code.

### Real solve times

`solver-timing` factorises and solves with [faer](https://crates.io/crates/faer),
checking every solution. Time relative to AMD on the dev matrices; "total" is
ordering, analysis, factorisation and one solve.

| 1 thread | flops | factorise | total |
|---|---|---|---|
| `merged-fill`, all 61 | 0.78 | 0.86 | 0.96 (95% 0.91 to 1.00) |
| ... 33 small (AMD below 1e8 flops) | 0.91 | 0.94 | 1.06 |
| ... 18 medium | 0.69 | 0.83 | 0.93 |
| ... 10 large (above 5e9) | 0.58 | 0.68 | 0.73 (95% 0.63 to 0.81) |
| METIS, 10 large | 0.28 | 0.37 | 0.66 (95% 0.42 to 1.15) |

With 6 threads, `merged-fill` totals 0.98 on all 61 and 0.81 on the 10 large
ones. Full tables: `results/solver-*-threads.txt`.

```
cargo run --release -p solver-timing -- --threads 6
```

The collection is loaded as patterns, so the matrix values are made up (positive
definite). Laptops: run on mains power, and check that nothing else is busy.

## `dissect`

Nested dissection as in METIS, rebuilt for speed (`dissect.rs` and
`separator.rs` in `library/src/`):

1. Merge rows with identical neighbours.
2. Cut the graph in two with a small separator, and each half again, down to
   pieces of about a thousand rows. The shrunken versions of the graph that this
   needs are made once and handed down to the halves, not rebuilt for each cut.
3. Order each piece with `merged-fill`, taking the separators around it into
   account.
4. Order all separators together, again with `merged-fill`.

A separator is judged by `weight * (1 + 1.5 d^2)`, where `d` is the difference
between the sides as a share of the whole. So uneven halves are allowed if that
makes the separator smaller. On the dev matrices this mattered most for quality.

`dissect-threads` computes the same ordering with all cores.

### Final test

40 matrices that had not been used for anything, 24 of them large, tested on
2026-12-30 after the code was frozen. Pass mark, fixed beforehand:
`searches/gap-pass-mark.md`. "Large" means AMD needs more than 5e9 flops.

| | Pass mark | Dev | Fresh | |
|---|---|---|---|---|
| large: flops / METIS, as is | 1.05 | 0.95 | 1.01 | pass |
| large: flops / METIS, shuffled | 1.05 | 1.00 | 1.03 | pass |
| large: ordering time / AMD, 1 thread | 2.5 | 2.45 | **2.73** | **missed** |
| all: flops / AMD, on average | `merged-fill`: 0.78 | 0.64 | 0.50 | pass |
| all: flops / AMD, worst matrix, as is | 1.5 | 1.24 | **1.62** | **missed** |
| large: total solve time / AMD, 1 thread | METIS 0.85, `merged-fill` 0.79 | 0.45 | 0.57 | pass |

So by its own rules the test was not passed: two of the limits were missed, both
narrowly. The worst matrix is `Precima/analytics`, where METIS is at 2.70.

Large fresh matrices, relative to AMD, one thread:

| | flops | ordering time | total solve time | sum of solve times |
|---|---|---|---|---|
| AMD | 1.00 | 1.0 | 1.00 | 84.8 s |
| `merged-fill` | 0.67 | 1.5 | 0.79 | 59.7 s |
| `dissect` | 0.36 | 2.7 | 0.57 (95% 0.49 to 0.68) | 37.0 s |
| METIS | 0.35 | 8.2 | 0.85 (95% 0.69 to 1.11) | 56.9 s |

Compared with METIS directly, `dissect` takes 0.67x the total time (95% 0.60 to
0.75) and is faster on 21 of 24. On the 16 matrices from families with nothing in
the dev set it is 0.65x. On small matrices it does not pay: 1.39x AMD's total time.

With 6 solver threads, on the 10 large *dev* matrices: `dissect-threads` (all
cores) 0.56x AMD's total time, `dissect` 0.65x, METIS (one thread, it has no
other mode) 0.97x.

Full tables: `results/fresh/` and `results/gap-*.txt`. To compare again on dev:

```
cargo run --release -- gap dissect merged-fill metis --seeds 8
cargo run --release -- gap dissect merged-fill metis --least 5e9 --repeats 5
cargo run --release -p solver-timing -- --out results/gap
```

The solve time run was done twice. The first stopped at `gupta2`, in the AMD run,
because the accuracy check in `solver-timing` did not allow for rounding in very
long rows. The check was corrected; the ordering code was not touched.

An earlier version had been frozen on the strength of 2 shuffles per matrix. More
shuffles showed that it missed the quality limit, before any hidden matrix was
used. Two shuffles are too few.

### Prior work

| Part | Already in |
|---|---|
| Multilevel cuts, one-sided refinement | METIS: Karypis & Kumar 1998 |
| Merging identical rows | Ashcraft 1995 |
| Pieces ordered with their border ("halo") | Pellegrini, Roman & Amestoy 2000 |
| Separators ordered together ("multisection") | Ashcraft & Liu 1998 |
| Trading balance for a smaller separator | Ashcraft & Liu 1996, `weight * (1 + max/min)` |
| One shrunken graph for all cuts | Zarebavani et al. 2026 (arXiv 2602.00898), one level, triangle meshes only |

What a short search did not find elsewhere is handing a whole *hierarchy* of
shrunken graphs down to the halves, for general matrices. That is an engineering
step, and the search was not exhaustive: KaHIP, PORD, SPRAL and mt-metis were
not examined in source, nor timed; Scotch was timed, see below. Ost, Schulz & Strash 2020 (arXiv
2004.11315) report 6x over METIS on road networks, but little on meshes.

## `auto`

`library/src/auto.rs` chooses by total solve time, not by fill:

1. Very little in the matrix (`n * row^1.5 < 1.2e6`, with `row` entries per row):
   AMD, because nothing else earns back its extra time.
2. The graph is clearly wide, judged by one breadth-first search: `dissect`.
3. Otherwise `merged-fill`. It counts the work its order will cause, and AMD does the
   same. If that passes `max(3e9, 3e4 * n)` flops it stops, and `dissect` starts over.

### Final test

49 matrices that had not been used for anything (19 large, 15 medium, 15 small),
tested once on 2026-12-30 after the code was frozen. Pass mark, fixed beforehand:
`searches/auto-pass-mark.md`. "v1" is `dissect` as in its own final test above, kept in
`solver-timing/dissect-v1`. "Total" is the time to order, analyse, factorise and solve
once, with one thread.

| | Pass mark | Known | Final | |
|---|---|---|---|---|
| large: total / v1 | 0.95 | 0.98 | 0.99 | **missed** |
| medium: total / AMD | 0.95 | 0.94 | 0.98 | **missed** |
| small: total / AMD | 1.05 | 1.00 | 1.02 | pass |
| worst matrix: total / AMD | 1.25 | 1.27 | 1.45 | **missed** |
| large: flops / METIS | 1.05 | 1.03 | 1.01 | pass |

So the test was not passed: `auto` is a safe default, not a faster method. It gives up on
large matrices what the new `dissect` gained, because it often starts with
`merged-fill` and then has to start over.

Total time on the final set, relative to AMD:

| | large | medium | small | worst | sum of all 49 |
|---|---|---|---|---|---|
| AMD | 1.00 | 1.00 | 1.00 | 1.00 | 29.9 s |
| `auto` | 0.77 | 0.98 | 1.02 | 1.45 | 23.1 s |
| `dissect` | 0.74 | 1.10 | 1.38 | 1.83 | 22.4 s |
| `dissect` v1 | 0.77 | 1.14 | 1.45 | 1.97 | 23.4 s |
| `merged-fill` | 0.83 | 0.95 | 1.10 | 1.26 | 24.8 s |
| METIS | 1.22 | 2.28 | 3.05 | 5.06 | 36.8 s |

On the large ones `auto` takes 0.63x the total time of METIS and `dissect` 0.61x; both
are faster on all 19. The gain over AMD is smaller here than on the fresh set, where it
was 0.57x, probably because many of these are shells and other flat structures, on which
AMD does well.

Two known weak spots, left alone because fixing them would need yet another hidden set:
a small matrix with long rows can count as "wide" (`nasa2910`, 1.45x), and on some large
flat ones `merged-fill` was stopped although it was the better choice (`Hardesty1`: 1.31x
against 0.79x).

All but 3 of the 49 have relatives among the matrices used before. Before the test, a
unit test had found a bug (separator vertices without neighbours were counted twice);
it changed no flop count on the known matrices.

With 6 threads, on the 34 large and medium ones, `auto-threads` totals 0.92x and 0.98x
AMD, `dissect-threads` 0.88x and 0.93x, METIS 1.50x and 1.98x. These say little about
parallel solvers in general: faer itself gains almost nothing from 6 threads here (AMD
factorises 0.91x as long on large ones, 1.86x as long on medium ones).

With the rows shuffled, large, flops: `dissect` 0.97x METIS and `auto` 1.01x.

Full tables: `results/final/`. To time them again on any matrices:

```
cargo run --release -- gap auto dissect metis --split known --repeats 3
cargo run --release -p solver-timing -- --with auto,dissect,dissect-v1 --only nasasrb \
    --split final --unlock-holdout "why"
```

### Things that did not help

All tried on matrices used before, and dropped:

| Idea | Result |
|---|---|
| Decide by the size of the first cut instead of starting `merged-fill` | 1% faster on large, slower on small; always choosing right would gain 3% |
| Cut twice with different groups where the separator is expensive | 1% fewer flops, more time than that saves |
| More first cuts, more refinement, other piece sizes or balance | all within 3% |
| AMD's score instead of `merged-fill` inside the pieces | faster ordering, more fill, same total |
| Reordering the result for the solver (postorder) | no measurable gain |
| Whole-program optimisation in the compiler | within noise |

In fill, `dissect` is where METIS is, and none of these moved it further.

## Comparison with Scotch

Scotch 7.0.18, the other widely used library for this, built from source with GCC `-O3`.
The plan was fixed before timing anything (`searches/scotch-plan.md`), and our orderings
were not changed because of it. Besides Scotch's default and its fast preset, two
settings retuned for low fill, because the presets accept fill to get larger blocks.

Total time to order, analyse, factorise and solve once with faer, one thread, relative
to AMD, on the 49 `final` matrices:

| | large (19) | medium (15) | small (15) | large: flops | large: ordering time / `dissect` |
|---|---|---|---|---|---|
| `dissect` | 0.75 | 1.10 | 1.39 | 0.45 | 1 |
| `auto` | 0.77 | 0.98 | 1.03 | 0.47 | 1.1 |
| Scotch, best setting (`scotch-fill-speed`) | 1.14 | 1.95 | 2.62 | 0.54 | 2.4 |
| Scotch, fast preset | 1.15 | 1.97 | 2.77 | 0.55 | 2.4 |
| Scotch, default | 1.45 | 2.78 | 3.99 | 0.53 | 4.2 |
| METIS | 1.22 | 2.28 | 3.02 | 0.47 | 3.6 |

- Against Scotch's best setting, `dissect` takes 0.65x the total time on large matrices,
  both here and on the 30 known ones, and is faster on all 49. `auto` is faster on 48.
- Most of that is ordering time. Factorising alone takes 0.84x as long here, 0.94x on
  the known ones.
- With all cores (12 threads) for ordering, large, estimated totals relative to AMD:
  `dissect-threads` 0.64, Scotch's fast preset 0.82, its default 0.92.

What this does not show:

- One laptop, Windows, one solver. Scotch is made for solvers that work in large blocks
  on many cores, such as MUMPS and PaStiX, and might do better there than with faer.
- Different compilers: GCC for Scotch, MSVC for METIS, Rust for ours. Memory management
  on Windows is not the reason: letting Scotch reuse its memory made its ordering about
  5% faster, and the total 2%.
- Scotch does much more than this, such as mapping onto processors and distributed graphs.

The wrapper is right: on five matrices, Scotch's own programs `gord` and `gotst` report
exactly the nonzeros and flops that we count.

```
sh tools/build_scotch.sh            # prints what to set SCOTCH_LIBRARY to
cargo run --release -- gap dissect scotch scotch-fill-speed --split known --least 5e9
cargo test --test scotch -- --ignored
```

Full tables: `results/scotch/`.

## What is measured

- **nnz(L)**: entries in the factor, i.e. memory. Exact.
- **flops**: sum of squared column counts, i.e. factorisation work. Exact.
- **time**: single-threaded time to compute the ordering.

Ratios are relative to AMD, averaged with a geometric mean. Lower is better.

## Baselines

| Name | What it is |
|---|---|
| `amd` | AMD with SuiteSparse's default settings, on the engine above |
| `amd on shuffled input` | the same after randomly renumbering the matrix |
| `best of amd + k shuffles` | plain AMD plus k lucky draws, keeping the best |
| `metis` | nested dissection, the original C METIS 5, default settings |
| `natural` | the order the matrix came in; a sanity check |

AMD breaks ties by input order, so renumbering a matrix changes its result by a
few percent. An algorithm that takes 10x as long as AMD must therefore beat AMD
*with ten tries*. The "same time" table in the report makes that comparison, and
it is the one to trust.

## Hidden test sets

26 of the first 87 matrices are a holdout set. Related matrices (same collection, same
name stem, same size) always fall on the same side of the split. `bench` refuses
to touch the holdout without `--split holdout --unlock-holdout "<reason>"`, and
logs each use in `data/holdout_log.txt`. This guards against accidents, not
against someone determined: the files are on disk.

It has been used once, for `merged-fill`. Anything changed because of those
results needs fresh matrices for its own final test: these no longer count as
unseen.

The 40 matrices with split `fresh`, chosen by `tools/select_fresh.py`, were that
for `dissect`, and are used up too. They are larger (up to a million rows and 8
million nonzeros). No matrix is in two sets, but the first selection had taken
from every family in its size range, so 19 of the 40 have relatives in the dev
set.

The 49 matrices with split `final` were that for `auto`, and are used up as well.
`gap --split known` runs on the first three sets together.

## Why the numbers can be trusted

- Three separate counting methods, one of them literal brute force, agree on
  4,000 random graphs.
- The two that scale agree on all 61 dev matrices under three orders each.
- The AMD baseline returns the same permutation as an independent port of
  SuiteSparse's code, vertex for vertex: on every dev matrix in four numberings,
  and on thousands of synthetic graphs with five parameter settings.
- With AMD's order, nnz(L) and flops equal the values SuiteSparse publishes, on
  all 61 dev matrices.

## Limits

- Only matrices with a symmetric pattern, 2,000 to 200,000 rows and at most
  2 million nonzeros (fresh set: 1 million
  rows, 8 million nonzeros; final set: from 1,000 rows, up to 20 million nonzeros). Matrices where AMD causes almost no fill were left out.
- Fill and flops are proxies. Real time falls by less: see "Real solve times".
- 2D/3D meshes and structural problems make up about 60% of the set.

Matrices: [SuiteSparse Matrix Collection](https://sparse.tamu.edu). The selection
can be regenerated with `tools/select_matrices.py` and `tools/select_fresh.py`.

## License

The library in `library/` is under the MIT license, see `library/LICENSE-MIT`. Its AMD
engine follows SuiteSparse AMD, which is BSD-3-Clause: see `library/LICENSE-AMD`. That
file also covers the older copy of the engine in `solver-timing/dissect-v1/`. The rest of
the repository (the benchmark, its tools and results) has no license yet.
