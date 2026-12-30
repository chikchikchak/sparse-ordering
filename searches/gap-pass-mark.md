# Closing the METIS gap: pass mark

Written on 2026-12-30, before any experiment. "Large" means AMD needs more than
5e9 flops (10 dev matrices), "medium" 1e8 to 5e9 (18), "small" the rest (33).

A candidate passes if, on the dev matrices, all of these hold:

1. **Quality.** Large: flops at most 1.05x METIS, on the original and on
   shuffled numberings (geometric mean).
2. **Speed.** Large: ordering takes at most 2.5x as long as AMD, one thread.
   (METIS: about 6x.)
3. **Safety.** All 61: flops no worse than `merged-fill` on average, and no
   matrix above 1.5x AMD.
4. **It matters.** Large: total solve time with one thread, ordering included,
   below both METIS and `merged-fill`.

The final test uses matrices that have not been used for anything yet, chosen by
a script. The old holdout was used for `merged-fill` and does not count.

## Amendment, before the final test

A first version was frozen after a check with 2 shuffles. With 8 shuffles it
turned out to miss criterion 1 on shuffled matrices (1.10x METIS), so it went back
to the dev set. What changed: a penalty on uneven halves together with a looser
hard limit (`skew`, `slack`), and giving up on a pass by cost instead of size. No
hidden matrix was involved.

## Final test: fixed before downloading the matrices

- Matrices: the 40 with split `fresh`, from `tools/select_fresh.py` (seed
  20261231): 24 large, 10 medium, 6 small.
- Code: separator.rs 9fc6af40, dissect.rs d286dd61, min_degree.rs f2bb0111,
  variants.rs 4cfcfe8a (first 8 digits of SHA-256), default settings.
- Runs, once each: quality of all 40 as is and with 4 shuffles; ordering time of
  the large ones; solve time with 1 thread. A run that crashes for a reason that
  has nothing to do with the ordering, such as memory, may be repeated.
- Verdict: the four criteria above, on these matrices, with "all 61" read as "all
  40". Each is reported as passed or failed. No changes to the code afterwards
  count for this test.
- Also reported, not part of the verdict: the matrices whose family has nothing
  in the dev set, separately.
