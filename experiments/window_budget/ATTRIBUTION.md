# WaveCS call and payload attribution

This experiment uses the same three SDRBench Hurricane Isabel pressure time steps as the adaptive holdout. It holds inputs, two hosts, one rank per host, ten OpenMP threads per rank, and the regional output contract constant. Each method has one warmup and 15 timed repetitions. The cyclic order balances every method across all five positions. Time is the maximum elapsed time over the two ranks in each repetition.

## Controls

1. **One Tight** uses one WaveCS invocation at the strictest regional allowance.
2. **Split Tight** uses the adaptive planner’s frozen group boundaries but keeps the same strict allowance. It estimates the cost of splitting the calls and resetting the pipeline without changing accuracy scales.
3. **Split Regional** uses those same boundaries and sets each group to its own strictest allowance. It measures the effect of precision selection while holding the group boundaries and send count fixed.
4. **Online** recomputes that partition in the timed region and must choose the same group boundaries. Its explicit byte and send counters must agree with Split Regional.
5. **MPI** uses the native FP32 sum. Public point-to-point wrappers do not expose MPI’s internal collective payload.

Prepare regional allowances before timing to make the controlled execution steps use the same budgets. The online-planning control includes sampling, cross-rank model agreement and dynamic programming. The earlier adaptive benchmark times the end-to-end method including the range scan. Check every result on both ranks against an FP64 sum. This ablation excludes cases with zero or nonfinite regional allowances, eliminating a fallback path from the measured WaveCS cases.

The wrappers count explicit application-level MPI_BYTE sends on both ranks. These bytes include WaveCS framing and omit internal MPI traffic or NIC/link overhead. The expected total is four sends per two-node wave. A 1 MiB group unit implies ceil(group MiB / 2) waves. The parser checks the modeled message count, stable bytes, matching frozen/online counters and consistent artifacts across allocations. Timing changes after changing the scale can reflect packing, decoding or overlap as well as network transfer.

## Reproduce

Use the public inputs and launch environment documented in [the adaptive experiment](README.md). Stage attribution.c and attribution.pbs beside compare.c and adaptive_plan.h in the cluster’s adaptive experiment directory. Build on Ganana’s compile host after sourcing the project environment, from that directory.

```bash
source ../../scripts/env.sh
export I_MPI_CC=gcc
wave=../../src/DirectHC-Wave
mpicc -DBUDGET_ADAPTIVE -DBUDGET_WINDOWS=32 -Wall -Wextra -O3 \
    -march=broadwell -fopenmp -std=gnu99 -I"$wave" attribution.c \
    "$wave/directhc_wave_coll.c" "$wave/directhc_wave_avx2.c" \
    -L../../install/zccl-baseline/lib -lZCCL -lm -o attribution
```

Submit via qsub adaptive/attribution.pbs from the experiment root. After each completed allocation, retrieve the output.log under runs/PBS_JOBID. Run summarize_attribution.py with the log paths as arguments.

## Results

Jobs 35565 and 35566 both ran on compute01 and compute04. Each policy passed every regional bound. All snapshots chose the 18 MiB split. On each snapshot, One Tight and Split Tight sent the same bytes in 64 messages across the two ranks. Regional scales preserved the 64 sends and cut bytes by 2.8%, 4.0% and 3.9% at pressure steps 01, 24 and 48. Relative to Split Tight, the split regional median changed by +18.6% and −8.4% at step 01, −1.4% and −25.7% at step 24, and +3.6% and +2.9% at step 48. These results expose a gap in a byte-based timing predictor. The measurements do not separate the effects of packing, decoding, scheduling and overlap.
