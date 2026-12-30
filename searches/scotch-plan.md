# Comparison with Scotch: plan

Written on 2026-12-30, before any timing of Scotch and with its fill known on five
matrices only (3elt, xenon1, G2_circuit, crystk03, cant).

- Scotch 7.0.18, built from the source release with GCC 15.2 `-O3`, 32-bit integers,
  threads compiled in but given one. The wrapper gives exactly the nonzeros and flops
  that Scotch's own `gord` and `gotst` report on those five matrices.
- Four settings, to compare with whichever suits Scotch best: its default (`scotch`),
  its fast preset (`scotch-speed`), and both retuned for low fill (`scotch-fill`,
  `scotch-fill-speed`), because the presets accept more fill to get larger blocks.
- Against `auto` and `dissect` as in the library. These are frozen: nothing about them
  gets changed because of this comparison.
- Main figure: total time with faer, one thread, on the 49 "final" matrices, by size.
  No one's settings were chosen on those. Then the same on the known ones up to 1.2e11
  flops, on which `dissect` was tuned, and Scotch was not.
- Also: flops as is and shuffled, and ordering time of large matrices with all cores.

## Result

See "Comparison with Scotch" in README.md. Matrices left out: the known ones above
1.2e11 flops, as planned. Library code after the runs: `powf` replaced by exact
arithmetic and one product widened to 64 bits; the orderings of the 127 known matrices
are identical before and after.
