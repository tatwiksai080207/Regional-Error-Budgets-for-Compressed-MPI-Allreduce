# Reproduce the regional-budget results

From the repository root, use Python 3.10 or newer to validate the archived
jobs and regenerate their eight CSV tables. This path works offline and
requires only the Python standard library.

```sh
python artifact/reproduce.py
python artifact/reproduce.py --output reproduced-tables
```

The optional output directory must be new. The command applies the
experiment's original parsers to the fixed job manifest, checks the
expected row counts, and compares every CSV cell against the committed
tables. It writes regenerated tables only after verification. The two
profile pairs are validated separately because their launcher hashes
differ. Native execution is a separate path below.

## Environments and external inputs

The original timings used PBS and Intel MPI on Ganana with Broadwell
processors and OpenMP. The regional experiments used one rank per host,
ten OpenMP threads per rank, and two hosts except for the four-node
extension. A Linux machine with an x86-64 CPU supporting AVX2, FMA, BMI and
BMI2, GCC with OpenMP, and an MPI implementation can build the code. A
multi-host rerun needs two or four hosts assigned by its scheduler. Timings
depend on the MPI build, host placement and network.

- The WaveCS code under [src/wavecs](../src/wavecs) comes from the project's
  WaveCS Ganana return bundle. The following commands use those sources.
- The comparator requires the maintained ZCCL checkout at commit
  `558ff40f759592d7ee765887599283bcf9c828a4`. Build it according to its
  upstream instructions and provide the absolute directory containing
  `libZCCL` in `ZCCL_LIBDIR`. Use the same MPI implementation for both
  builds. The original build had a local adjustment to `configure.ac`.
  [Upstream ZCCL repository](https://github.com/ZCCLorg/zccl)
- The historical pilot also ran the separately distributed SC24 archive
  `hZCCL-Artifact.zip`, MD5 `18c385fc1610b903ecec1991e394e994`. The
  [Ganana build script](../experiments/window_budget/build.sh) shows the
  separate build of that benchmark. [SC24 release](https://zenodo.org/records/13317639)
- Fetch `baryon_density.f32` and `dark_matter_density.f32` from the 512³
  Nyx dataset, and `CLDHGH_1_1800_3600.f32` from the 1800×3600 CESM cloud
  dataset. [Nyx](https://huggingface.co/datasets/sdrbench/nyx/tree/main/512x512x512),
  [CESM cloud](https://huggingface.co/datasets/sdrbench/cesm-atm/tree/main/1800x3600)
- Fetch `Pf01.f32`, `Pf24.f32` and `Pf48.f32` from the Hurricane
  Isabel pressure folder. Each original file was 100,000,000 bytes. The
  archived adaptive logs record whole-file hashes for all three steps.
  [Hurricane Isabel pressure files](https://huggingface.co/datasets/sdrbench/hurricane-isabel/tree/main/Pf)

## Local codec and accuracy replay

Use Python with NumPy and GCC. Put the three named Nyx and CESM inputs in
`datasets/` under the repository root. The first 16 MiB of each is
sufficient. Compare the input slice hashes emitted by the checker with
[local_accuracy.csv](../experiments/window_budget/local_accuracy.csv).
The following commands build a Linux shared library and capture the
three result tables under `build/local/`.

```sh
mkdir -p build/local
gcc -O3 -mavx2 -mfma -mbmi -mbmi2 -std=gnu99 -fPIC -shared \
    src/wavecs/directhc_wave_avx2.c -lm -o build/local/codec.so
python experiments/window_budget/check_codec.py build/local/codec.so datasets \
    build/local/local_thresholds.csv > build/local/local_accuracy.csv
python experiments/window_budget/plan_oracle.py build/local/codec.so datasets \
    > build/local/local_oracle.csv
```

The original replay used Windows GCC and a DLL. Its command is in the
checker docstring. Use `src/wavecs/directhc_wave_avx2.c` as the source in this
checkout. The replay computes codec bytes and FP64-reference accuracy.
The oracle verifies its partitions against exhaustive enumeration.

## Build and rerun MPI experiments

Run from the repository root with the local MPI toolchain on PATH and
`ZCCL_LIBDIR` set as above. This example builds the full set of drivers.

```sh
bash artifact/build_mpi.sh
export OMP_NUM_THREADS=10 OMP_DYNAMIC=FALSE
mpirun -np 2 build/mpi/compare_8m datasets/baryon_density.f32 0
mpirun -np 2 build/mpi/adaptive_32m datasets/Pf48.f32 0
mpirun -np 2 build/mpi/adaptive_64m datasets/dark_matter_density.f32 384
for step in 01 24 48; do
    mpirun -np 2 build/mpi/attribution "datasets/Pf$step.f32"
    mpirun -np 2 build/mpi/profile_steps "datasets/Pf$step.f32"
done
mpirun -np 2 build/mpi/replay_steps datasets/Pf48.f32
```

Use the launcher's host-placement options to map one rank to each host
and give each rank ten CPU cores. The positional argument after the
input is the file offset in MiB. Each rank consumes its own contiguous
slice starting at that offset plus its rank times the payload size.
The PBS directives and launch commands in the experiment directory
record the original placement and run protocol. Adapt the launchers'
site paths and MPI environment when rerunning on another scheduler, and
retain the new logs with their scheduler job IDs.

- Use [the matched-experiment launchers](../experiments/window_budget)
  for the original field, offset and node matrix.
- Use [the attribution protocol](../experiments/window_budget/ATTRIBUTION.md)
  for the frozen boundaries and message counters.
- Use [the profiling protocol](../experiments/window_budget/PROFILE.md)
  for timer modes, the two host pairs and the replay procedure.
