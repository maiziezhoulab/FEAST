# Study 04. Controlled batch removal

Both Study 04 designs use FEAST-py 1.1.3. Study 04A uses section 151673 as the simulation reference and section 151508 for the deformation fit. Study 04B uses measured reference 151675 and query 151676, and loads the full-precision diagonal-affine fit from 04A. [04A configuration](config.yaml) · [04B configuration](real_slice_robustness/config.yaml)

Use the [current rerun launcher](../rerun/README.md) from `figure_reproduce/`. The GraphST integration runner is distinct from the clustering runner. The two configs declare the registered worker executables and GraphST `R_HOME`. Both dispatchers set the inherited `FEAST_VERSION` from the checked simulator import.

The launcher runs and scores both study designs.

Method stages reuse candidates that pass their existing provenance checks. Every 04A primary score uses the full paired support. For each affected condition, the sensitivity row excludes the query's zero-library spots and their exact reference pairs. GraphST uses PCA-20 in 04A and PCA-10 in 04B, with the alternate dimension scored on the same trained embedding. Each 04B condition has seeds 42, 43, and 44 for each fitted method plus a single uncorrected result.

The [registered STAMP retry](stamp_numerical_retry_v1.yaml) applies to the two same-slice α=1.50 stress tests when a Pyro variational parameter becomes non-finite after a finite loss plateau. The retry command reads the archived failure and the original training log, then runs the same worker at patience 10 for the eligible case.
