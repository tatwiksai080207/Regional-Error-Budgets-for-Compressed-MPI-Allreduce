#ifndef NHPC_ADAPTIVE_PLAN_H
#define NHPC_ADAPTIVE_PLAN_H

/* Included after the benchmark's window dimensions are defined. */
#include "directhc_wave_avx2.h"

enum { SAMPLE_LEVELS = 6, SAMPLE_TILES = 2 };

/*
 * Price a window at six log-spaced allowances using two evenly spaced tiles.
 * Interpolate between measurements, then minimize estimated cost over all
 * contiguous partitions. Every executed group uses its exact minimum budget.
 *
 * Fixed model for this pilot: a 0.13 ms per-call startup charge, 0.04 ms per
 * 2 MiB of raw waves, and 0.85 ns per estimated critical-rank input byte.
 * These are heuristics, not fitted on the holdout. Timing includes planning.
 */
static void adaptive_plan(const float *input, const float *budget,
                          wcs_context_t *ctx, int *next) {
    double lower = INFINITY, upper = -INFINITY;
    for (int w = 0; w < WINDOWS; ++w) {
        if (budget[w] > 0) {
            double value = log((double)budget[w]);
            lower = fmin(lower, value);
            upper = fmax(upper, value);
        }
    }
    if (lower == upper || !isfinite(lower)) {
        for (int w = 0; w < WINDOWS; ++w) next[w] = WINDOWS;
        return;
    }

    const int tiles_per_window = WIDTH / WCS_SB_ELEMS;
    double log_step = (upper - lower) / (SAMPLE_LEVELS - 1);
    double cost[SAMPLE_LEVELS][WINDOWS];
    #pragma omp parallel for
    for (int w = 0; w < WINDOWS; ++w) {
        _Alignas(64) uint8_t encoded[32768];
        for (int k = 0; k < SAMPLE_LEVELS; ++k) {
            double delta;
            float phase, envelope;
            float eps = (float)exp(lower + k * log_step);
            wcs_calibrate_weyl(ctx->world_rank, ctx->world_size, eps, 0.20f,
                               &delta, &phase, &envelope);
            size_t bytes = 0;
            for (int sample = 0; sample < SAMPLE_TILES; ++sample) {
                int tile = (2 * sample + 1) * tiles_per_window / (2 * SAMPLE_TILES);
                bytes += wcs_cpr_superblock_avx2(input + w * WIDTH + tile * WCS_SB_ELEMS,
                                                encoded, delta, phase, envelope);
            }
            cost[k][w] = (double)bytes * tiles_per_window / SAMPLE_TILES;
        }
    }
    MPI_Allreduce(MPI_IN_PLACE, cost, SAMPLE_LEVELS * WINDOWS, MPI_DOUBLE, MPI_MAX,
                  MPI_COMM_WORLD);

    /* Prefix sums make scoring any candidate interval constant time. */
    double prefix[SAMPLE_LEVELS][WINDOWS + 1];
    for (int k = 0; k < SAMPLE_LEVELS; ++k) {
        prefix[k][0] = 0;
        for (int w = 0; w < WINDOWS; ++w)
            prefix[k][w+1] = prefix[k][w] + cost[k][w];
    }
    double best[WINDOWS + 1];
    best[WINDOWS] = 0;
    for (int start = WINDOWS - 1; start >= 0; --start) {
        double min_budget = INFINITY;
        best[start] = INFINITY;
        for (int end = start + 1; end <= WINDOWS; ++end) {
            min_budget = fmin(min_budget, budget[end - 1]);
            double ms;
            if (min_budget == 0) {
                ms = 0.13 + 0.00000085 * (end - start) * WIDTH * sizeof(float);
            } else {
                double level = (log(min_budget) - lower) / log_step;
                level = fmax(0, fmin(SAMPLE_LEVELS - 1, level));
                int k = (int)level;
                double bytes = prefix[k][end] - prefix[k][start];
                if (k + 1 < SAMPLE_LEVELS)
                    bytes += (level - k) * (prefix[k+1][end] - prefix[k+1][start] - bytes);
                int waves = (end - start + 1) / 2;
                ms = 0.13 + 0.04 * waves + 0.00000085 * bytes;
            }
            if (ms + best[end] < best[start]) {
                best[start] = ms + best[end];
                next[start] = end;
            }
        }
    }
}

#endif
