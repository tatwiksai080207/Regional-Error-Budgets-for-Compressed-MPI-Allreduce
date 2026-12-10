#define _POSIX_C_SOURCE 200809L
#include "directhc_wave_coll.h"
#include <float.h>
#include <math.h>
#include <omp.h>
#include <stdio.h>
#include <string.h>

extern int MPI_Allreduce_ZCCL_RI2_mt_oa_ho_record(const void *, void *, float,
    float, int, MPI_Aint, MPI_Datatype, MPI_Op, MPI_Comm);

/* One MiB per window. Each rank reads a disjoint contiguous region. */
#ifndef BUDGET_WINDOWS
#define BUDGET_WINDOWS 8
#endif
enum { WINDOWS = BUDGET_WINDOWS, WIDTH = 262144, COUNT = WINDOWS * WIDTH };
enum method { NATIVE, HZ, GLOBAL, TIGHT, WINDOW, MERGED, HZ_TIGHT, SPLIT_POW2, FUSED_POW2,
#ifdef BUDGET_ADAPTIVE
    ADAPTIVE,
#endif
    METHODS };
static const char *names[] = {"mpi", "hzccl", "global", "tight", "window", "merged",
    "hzccl_tight", "split_pow2", "fused_pow2"
#ifdef BUDGET_ADAPTIVE
    , "adaptive"
#endif
};
#ifdef BUDGET_ADAPTIVE
#include "adaptive_plan.h"
#endif

static float measure_ranges(const float *in, float *budget) {
    float extrema[2 * WINDOWS];
    #pragma omp parallel for
    for (int w = 0; w < WINDOWS; ++w) {
        float lo = FLT_MAX, hi = -FLT_MAX;
        for (int j = 0; j < WIDTH; ++j) {
            float v = in[w * WIDTH + j];
            lo = fminf(lo, v);
            hi = fmaxf(hi, v);
        }
        extrema[2*w] = -lo;
        extrema[2*w+1] = hi;
    }
    MPI_Allreduce(MPI_IN_PLACE, extrema, 2 * WINDOWS, MPI_FLOAT, MPI_MAX, MPI_COMM_WORLD);
    float lo = FLT_MAX, hi = -FLT_MAX;
    for (int w = 0; w < WINDOWS; ++w) {
        budget[w] = 1e-4f * (extrema[2*w+1] + extrema[2*w]);
        lo = fminf(lo, -extrema[2*w]);
        hi = fmaxf(hi, extrema[2*w+1]);
    }
    return 1e-4f * (hi - lo);
}

/* A power-of-two change of units commutes with summation. Two extra array
   passes trade memory traffic for one long, overlapped WaveCS invocation.
   Reserve exponent margin for the rank sum and reject inexact input scaling. */
static int fused_reduce(wcs_context_t *ctx, float *in, float *out, float *scaled, const float *limits) {
    float units[WINDOWS];
    int unsafe = 0;
    #pragma omp parallel for reduction(|:unsafe)
    for (int w = 0; w < WINDOWS; ++w) {
        int exponent = limits[w] > 0 && isfinite(limits[w]) ? ilogbf(limits[w]) : -128;
        if (exponent < -120 || exponent > 120) { unsafe = 1; continue; }
        float unit = scalbnf(1.0f, exponent);
        float factor = scalbnf(1.0f, -exponent);
        units[w] = unit;
        for (int i = w*WIDTH; i < (w+1)*WIDTH; ++i) {
            float v = in[i] * factor;
            scaled[i] = v;
            if (!isfinite(v) || v * unit != in[i] || fabsf(v) > 1e15f / ctx->world_size) unsafe = 1;
        }
    }
    MPI_Allreduce(MPI_IN_PLACE, &unsafe, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    if (unsafe) {
        MPI_Allreduce(in, out, COUNT, MPI_FLOAT, MPI_SUM, MPI_COMM_WORLD);
        return 0; /* report fallback distinctly */
    }
    if (wcs_allreduce_wavefront_ddio(ctx, scaled, out, COUNT, 1.0f, 0.20f, 128, 16, NULL))
        MPI_Abort(MPI_COMM_WORLD, 3);
    #pragma omp parallel for
    for (int w = 0; w < WINDOWS; ++w) {
        for (int i = w*WIDTH; i < (w+1)*WIDTH; ++i) out[i] *= units[w];
    }
    return 1;
}

static int reduce_fields(enum method m, wcs_context_t *ctx, float *in, float *out,
                         float *scaled, double *plan_ms) {
    *plan_ms = 0;
    if (m == NATIVE) {
        MPI_Allreduce(in, out, COUNT, MPI_FLOAT, MPI_SUM, MPI_COMM_WORLD);
        return 1;
    }
    float budget[WINDOWS];
    float global = measure_ranges(in, budget);
    if (m == FUSED_POW2) return fused_reduce(ctx, in, out, scaled, budget);
    if (m == HZ || m == HZ_TIGHT) {
        float eps = global;
        if (m == HZ_TIGHT)
            for (int w = 0; w < WINDOWS; ++w) eps = fminf(eps, budget[w]);
        if (eps <= 0) {
            MPI_Allreduce(in, out, COUNT, MPI_FLOAT, MPI_SUM, MPI_COMM_WORLD);
            return 0;
        }
        /* The upstream kernel expects an ABSOLUTE input error allowance. */
        MPI_Allreduce_ZCCL_RI2_mt_oa_ho_record(in, out, eps / ctx->world_size,
            0.08f, 36, COUNT, MPI_FLOAT, MPI_SUM, MPI_COMM_WORLD);
        return 1;
    }
    int calls = 0;
#ifdef BUDGET_ADAPTIVE
    int next[WINDOWS];
    if (m == ADAPTIVE) {
        double start = MPI_Wtime();
        adaptive_plan(in, budget, ctx, next);
        *plan_ms = 1000 * (MPI_Wtime() - start);
    }
#endif
    for (int first = 0; first < WINDOWS;) {
        int end = first + 1;
        float lo = budget[first], hi = lo;
#ifdef BUDGET_ADAPTIVE
        if (m == ADAPTIVE) {
            end = next[first];
            for (int w = first + 1; w < end; ++w) lo = fminf(lo, budget[w]);
        } else
#endif
        while (end < WINDOWS && m != WINDOW && m != SPLIT_POW2) {
            float next_lo = fminf(lo, budget[end]), next_hi = fmaxf(hi, budget[end]);
            if (m == MERGED && next_hi > 2.0f * next_lo) break;
            lo = next_lo;
            hi = next_hi;
            ++end;
        }
        float eps = m == GLOBAL ? global : lo;
        if (m == SPLIT_POW2 && eps > 0) eps = scalbnf(1.0f, ilogbf(eps));
        int n = WIDTH * (end - first);
        if (eps == 0) {
            MPI_Allreduce(in + first*WIDTH, out + first*WIDTH, n, MPI_FLOAT, MPI_SUM, MPI_COMM_WORLD);
        } else if (wcs_allreduce_wavefront_ddio(ctx, in + first*WIDTH, out + first*WIDTH,
                   n, eps, 0.20f, 128, 16, NULL)) {
            MPI_Abort(MPI_COMM_WORLD, 3);
        }
        first = end;
        ++calls;
    }
    return calls;
}

int main(int argc, char **argv) {
    int provided, rank, ranks;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);
    if ((argc != 2 && argc != 3) || provided < MPI_THREAD_FUNNELED) MPI_Abort(MPI_COMM_WORLD, 1);
    long offset_mib = 0;
    if (argc == 3) {
        char *end;
        offset_mib = strtol(argv[2], &end, 10);
        if (*end || offset_mib < 0 || offset_mib > 512) MPI_Abort(MPI_COMM_WORLD, 1);
    }
    FILE *f = fopen(argv[1], "rb");
    float *in = wcs_aligned_alloc(64, COUNT * sizeof(float));
    float *out = wcs_aligned_alloc(64, COUNT * sizeof(float));
    float *scaled = wcs_aligned_alloc(64, COUNT * sizeof(float));
    double *ref = malloc(COUNT * sizeof(double));
    if (!f || !in || !out || !ref || !scaled || fseek(f, offset_mib * 1048576L + (long)rank * COUNT * sizeof(float), SEEK_SET)
        || fread(in, sizeof(float), COUNT, f) != COUNT) MPI_Abort(MPI_COMM_WORLD, 2);
    fclose(f);
    for (int i = 0; i < COUNT; ++i) {
        if (!isfinite(in[i])) MPI_Abort(MPI_COMM_WORLD, 2);
        ref[i] = in[i];
    }
    MPI_Allreduce(MPI_IN_PLACE, ref, COUNT, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    wcs_context_t ctx;
    if (wcs_context_create(&ctx, MPI_COMM_WORLD, 256)) MPI_Abort(MPI_COMM_WORLD, 3);
    float budget[WINDOWS];
    float global = measure_ranges(in, budget);
    for (int rep = -1; rep < METHODS; ++rep) {
        for (int slot = 0; slot < METHODS; ++slot) {
            enum method m = (slot + (rep < 0 ? 0 : rep)) % METHODS;
            for (int i = 0; i < COUNT; ++i) out[i] = NAN;
            MPI_Barrier(MPI_COMM_WORLD);
            double start = MPI_Wtime();
            double plan_ms;
            int calls = reduce_fields(m, &ctx, in, out, scaled, &plan_ms);
            double ms = 1000 * (MPI_Wtime() - start);
            MPI_Allreduce(MPI_IN_PLACE, &ms, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
#ifdef BUDGET_ADAPTIVE
            if (m == ADAPTIVE)
                MPI_Allreduce(MPI_IN_PLACE, &plan_ms, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
#endif
            long bad[2] = {0,0};
            double worst = 0;
            for (int i = 0; i < COUNT; ++i) {
                double err = isfinite(out[i]) ? fabs(out[i] - ref[i]) : INFINITY;
                worst = fmax(worst, err);
                bad[0] += err > global;
                bad[1] += err > budget[i/WIDTH];
            }
            MPI_Allreduce(MPI_IN_PLACE, bad, 2, MPI_LONG, MPI_MAX, MPI_COMM_WORLD);
            MPI_Allreduce(MPI_IN_PLACE, &worst, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
            if (!rank && rep >= 0) {
                printf("ROW,%s,%d,%s,%d,%d,%.6f,%.9g,%ld,%ld,%.9g\n",
                    strrchr(argv[1], '/') ? strrchr(argv[1], '/')+1 : argv[1],
                    ranks, names[m], rep, calls, ms, global, bad[0], bad[1], worst);
#ifdef BUDGET_ADAPTIVE
                if (m == ADAPTIVE) printf("PLAN,%d,%.6f\n", rep, plan_ms);
#endif
                fflush(stdout);
            }
        }
    }
    wcs_context_destroy(&ctx);
    free(scaled); free(ref); free(out); free(in);
    MPI_Finalize();
    return 0;
}
