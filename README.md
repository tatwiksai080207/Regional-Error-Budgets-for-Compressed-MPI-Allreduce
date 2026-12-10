# Regional Error Budgets for Compressed MPI Allreduce

Tatwik · International Institute of Information Technology Bangalore

This repository contains the code and measurements for a study of regional error bounds in compressed MPI reductions. It includes a reduced-scale reproduction of the SC24 hZCCL baseline and a WaveCS extension that groups adjacent windows under a shared quantization scale.

## Results

- On a Nyx baryon slice, the field-wide policy met its own error bound, but 36.3% of outputs exceeded their regional allowances. Grouping adjacent windows satisfied all regional checks and used 15.0% fewer encoded input bytes than applying the tightest allowance throughout. [Codec measurements](experiments/window_budget/local_accuracy.csv)
- At 64 MiB per rank, grouped windows gave the lowest median latency on the two baryon slices in the reported comparison. A single tight scale led on both dark-matter slices. [Allocation-level measurements](experiments/window_budget/cluster_summary.csv)
- On three held-out pressure snapshots from one Hurricane Isabel simulation, the adaptive policy beat the fastest compliant fixed method in four of nine comparisons across three allocations. Its median latency penalty was 5.2%. [Held-out comparisons](experiments/window_budget/adaptive_comparison.csv)
- At pressure step 48, regional scales reduced explicit send volume by 3.9% at the same group boundaries and send count. Measured codec CPU work fell in all five profiles, while the complete reduction ranged from 0.74 ms faster to 2.13 ms slower. [Paired profiles](experiments/window_budget/step48_profile_contrasts.csv) · [Trace replays](experiments/window_budget/step48_network_replay.csv)

## Verify the measurements

From a fresh checkout, run the following command with Python 3.10 or newer. It regenerates the cluster summaries from the recorded trials and compares them with the published tables.

    python artifact/reproduce.py

## Reading and reproducing the study

| Material | Location |
| --- | --- |
| Two-page manuscript and figure generator | [Manuscript](paper/BT2024200_hZCCL_Regional_Scaling.pdf) · [Figure generator](paper/) |
| Five-minute talk | [Slides](presentation/regional-scaling.pptx) |
| Reproduction and verification | [Artifact guide](artifact/) |
| Accuracy policies, adaptive planner and benchmark | [Experiment source](experiments/window_budget/) |
| WaveCS codec and collective used in the benchmarks | [WaveCS source](src/wavecs/) |
| Raw cluster measurements | [Evidence logs](experiments/window_budget/evidence/) |

The fixed and adaptive policies use the same regional error checks against an FP64 reference. The benchmark includes range discovery and planning in end-to-end timings. The controlled profile precomputes ranges to isolate the scale change. CPU times sum work across threads and ranks. MPI wait includes peer readiness.

The hZCCL implementation is an external dependency. The archived SC24 release supplies the original comparison driver. The regional policies use WaveCS kernels preserved from the project’s Ganana source bundle. The datasets are available through SDRBench. [SC24 paper](https://doi.org/10.1109/SC41406.2024.00110) · [Archived hZCCL release](https://doi.org/10.5281/zenodo.13317639) · [SDRBench datasets](https://sdrbench.github.io/datasets.html)
