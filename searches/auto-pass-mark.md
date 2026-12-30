# One ordering for every size: pass mark

Written on 2026-12-30, before any experiment of this round. The goal is `auto`: it
picks a method by itself, and is faster than `dissect` as tested in the last round
("v1") where that is used.

"Total" is ordering, analysis, factorisation and one solve with faer, one thread,
geometric mean over matrices. Sizes as before, by AMD's flops: small below 1e8,
medium up to 5e9, large above. `auto` passes if, on matrices not used for anything
before:

1. Large: total at most 0.95x that of `dissect` v1.
2. Medium: total at most 0.95x AMD.
3. Small: total at most 1.05x AMD.
4. No matrix has a total above 1.25x AMD.
5. Large: flops at most 1.05x METIS.

The holdout and fresh sets are used up as hidden sets. From here on they may be
used for development ("known": all 127). A new hidden set gets chosen by script
after the code is frozen, and run once.

## Frozen on 2026-12-30 17:01, before scoring any new matrix

    b03607da6f6e6605dd504056fd34295960fd126ed209ed9e957b9260677c8117  src/auto.rs
    ace82c75064d88ff4ad3fb827d811cc5fc6b38598a0365c21bcd4b50dc35b226  src/dissect.rs
    72a213cce7afd116dbe166f141a49a47d38cec18224365ad18e5150c231d5aea  src/separator.rs
    4859c682225a2397119eb06c44b8387a43e0241fbb4e4b4d85ac912a62da0a39  src/merged.rs
    0dd3aa04eb4f7633db7c0c49eff822db58f52f95efb053f51a862948d63688b7  src/min_degree.rs
    63fd1e51aa521de3a8883aeced668038d87e32e02ee033ec3088fc1177ad27af  src/graph.rs
    714be87b4f6d53b4cdb5e50124a36098fa3b1841e02a3a09751007345cba37ff  src/variants.rs

A first freeze, minutes earlier, was withdrawn after the new matrices were chosen but
before anything was run on them:

- A unit test found a bug. Vertices without neighbours were counted twice when ordering
  the separators, which could stop that a few vertices early. The fix changes no flop
  count (to two decimals) on the known matrices. v1 keeps the bug.
- The selection allowed 3 matrices per family over all sizes, which left 5 medium
  ones. It now allows 8 per family and size: 19 large, 15 medium, 15 small. Nearly all
  are relatives of matrices used before, though none is a near-copy.

On matrices already used: large 0.61x AMD where v1 has 0.62x (27 matrices), medium
0.94x with a worst case of 1.27x, small 1.00x with a worst case of 1.26x. So marks 1
and 4 will probably be missed; they stay as they are.

The test, once:

1. `ordbench fetch`. A matrix that cannot be downloaded or does not load is dropped
   and reported.
2. `solver-timing --split final --with dissect-v1,dissect,auto,merged-fill`, one
   thread, nothing else running. This decides marks 1 to 5.
3. For information only: the same with 6 threads and `auto-threads`, and
   `ordbench gap` with the rows shuffled.

## Result, 2026-12-30: 2 of 5 passed

All 49 matrices were downloaded and solved. One run, `results/final/solver-1.txt`.

| | Mark | Known | Final | |
|---|---|---|---|---|
| 1. Large: total / `dissect` v1 | 0.95 | 0.98 | 0.99 | **missed** |
| 2. Medium: total / AMD | 0.95 | 0.94 | 0.98 | **missed** |
| 3. Small: total / AMD | 1.05 | 1.00 | 1.02 | pass |
| 4. Worst matrix: total / AMD | 1.25 | 1.27 | 1.45 (`nasa2910`), 1.31 (`Hardesty1`) | **missed** |
| 5. Large: flops / METIS | 1.05 | 1.03 | 1.01 | pass |

The code was not changed afterwards.
