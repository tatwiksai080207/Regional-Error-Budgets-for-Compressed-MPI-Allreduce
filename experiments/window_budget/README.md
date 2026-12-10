# Window-budget experiments

The benchmark partitions each rank’s input into aligned 1 MiB windows. Each window has an absolute output-error allowance of 0.0001 times its cross-rank input range. The driver checks the result on every rank against an FP64 sum.

| Policy | Behavior |
| --- | --- |
| Global | Uses one field-wide range. |
| Tight | Uses the smallest regional allowance across the input. |
| Window | Runs one collective per window with that window’s allowance. |
| Merged | Groups adjacent windows while the largest allowance is at most twice the smallest. Each group uses its minimum allowance. |
| Adaptive | Samples input tiles and uses dynamic programming to choose contiguous groups. The timing includes planning and agreement. |

The benchmark also includes native MPI, hZCCL, and power-of-two scale controls. Raw logs preserve trial order, numerical checks, input offsets and allocation provenance. The [artifact guide](../../artifact/) describes how to regenerate the summaries. The PBS files preserve the launch settings and paths used for the published measurements.

- [Comparison driver](compare.c) and [adaptive planner](adaptive_plan.h)
- [Local codec accuracy](local_accuracy.csv) and [exhaustive partition search](local_oracle.csv)
- [Two- and four-rank timings](cluster_summary.csv) and [adaptive comparisons](adaptive_comparison.csv)
- [Matched scale and message-count controls](ATTRIBUTION.md)
- [Codec work, MPI wait, and trace replay](PROFILE.md)
