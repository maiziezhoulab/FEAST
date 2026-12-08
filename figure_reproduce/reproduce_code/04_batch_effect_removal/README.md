# Study 04. Controlled batch removal

The [04A input table](../../Zenodo/inputs/04_batch_effect_removal/input_files.csv) records the 151673 simulation reference and the 151508 deformation-fit section. The [04B input table](../../Zenodo/inputs/04_batch_effect_removal/real_slice_robustness/input_files.csv) records measured reference 151675 and query 151676. The 04B configuration loads the full-precision diagonal-affine fit from the fresh 04A simulation provenance.

Use the [current rerun launcher](../rerun/README.md) from the project root. The GraphST integration runner is distinct from the clustering runner. The two configs declare the registered worker executables and GraphST `R_HOME`. Both dispatchers set the inherited `FEAST_VERSION` from the checked simulator import.

The launcher runs both sets of stages and compares the new metrics with the retained study results.

Method stages reuse candidates that pass their existing provenance checks. Every 04A primary score uses the full paired support. For each affected condition, the sensitivity row excludes the query's zero-library spots and their exact reference pairs. GraphST uses PCA-20 in 04A and PCA-10 in 04B, with the alternate dimension scored on the same trained embedding. Each 04B condition has seeds 42, 43, and 44 for each fitted method plus a single uncorrected result.

The [registered STAMP retry](stamp_numerical_retry_v1.yaml) applies to the two same-slice α=1.50 stress tests when a Pyro variational parameter becomes non-finite after a finite loss plateau. The retry command reads the archived failure and the original training log, then runs the same worker at patience 10 for the eligible case.
