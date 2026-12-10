/* Reuse dataset budgets, validation constants and the frozen planner. */
#define main earlier_benchmark
#include "compare.c"
#undef main
#include "profile_probe.h"

static unsigned long long payload_bytes, sends;
int profiling;
profile_thread_t profile_threads[PROFILE_THREADS];

int MPI_Waitall(int count, MPI_Request requests[], MPI_Status statuses[]) {
    double start = profiling ? MPI_Wtime() : 0;
    int result = PMPI_Waitall(count, requests, statuses);
    if (profiling) profile_threads[0].ms[WAIT] += 1000 * (MPI_Wtime() - start);
    return result;
}

int MPI_Isend(const void *buf, int count, MPI_Datatype type, int dest, int tag,
              MPI_Comm comm, MPI_Request *request) {
    if (type == MPI_BYTE) {
        payload_bytes += (unsigned)count;
        ++sends;
    }
    return PMPI_Isend(buf, count, type, dest, tag, comm, request);
}

int MPI_Send(const void *buf, int count, MPI_Datatype type, int dest, int tag, MPI_Comm comm) {
    if (type == MPI_BYTE) {
        payload_bytes += (unsigned)count;
        ++sends;
    }
    return PMPI_Send(buf, count, type, dest, tag, comm);
}

enum { MPI_BASE, ONE_TIGHT, SPLIT_TIGHT, SPLIT_REGIONAL, ONLINE, POLICIES };
static const char *labels[] = {"mpi", "one_tight", "split_tight", "split_regional", "online"};

static void execute(int policy, const float *in, float *out, const float *budget,
                    const int *frozen, wcs_context_t *ctx) {
    if (policy == MPI_BASE) {
        MPI_Allreduce(in, out, COUNT, MPI_FLOAT, MPI_SUM, MPI_COMM_WORLD);
        return;
    }
    int live[WINDOWS];
    if (policy == ONLINE) {
        adaptive_plan(in, budget, ctx, live);
        for (int w = 0; w < WINDOWS; w = frozen[w])
            if (live[w] != frozen[w]) MPI_Abort(MPI_COMM_WORLD, 6);
    }
    const int *plan = policy == ONLINE ? live : frozen;
    float tight = budget[0];
    for (int w = 1; w < WINDOWS; ++w) tight = fminf(tight, budget[w]);
    for (int first = 0; first < WINDOWS;) {
        int end = policy == ONE_TIGHT ? WINDOWS : plan[first];
        if (end <= first || end > WINDOWS) MPI_Abort(MPI_COMM_WORLD, 4);
        float eps = tight;
        if (policy == SPLIT_REGIONAL || policy == ONLINE) {
            eps = budget[first];
            for (int w = first + 1; w < end; ++w) eps = fminf(eps, budget[w]);
        }
        if (eps == 0) {
            MPI_Allreduce(in + first*WIDTH, out + first*WIDTH, (end-first)*WIDTH,
                          MPI_FLOAT, MPI_SUM, MPI_COMM_WORLD);
        } else if (wcs_allreduce_wavefront_ddio(ctx, in + first*WIDTH, out + first*WIDTH,
                   (end-first)*WIDTH, eps, 0.20f, 128, 16, NULL)) {
            MPI_Abort(MPI_COMM_WORLD, 3);
        }
        first = end;
    }
}

int main(int argc, char **argv) {
    int provided, rank, nranks;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nranks);
    if (provided < MPI_THREAD_FUNNELED || nranks != 2 || argc != 2 ||
        omp_get_max_threads() > PROFILE_THREADS)
        MPI_Abort(MPI_COMM_WORLD, 1);
    float *in = wcs_aligned_alloc(64, COUNT * sizeof(float));
    float *out = wcs_aligned_alloc(64, COUNT * sizeof(float));
    double *ref = malloc(COUNT * sizeof(double));
    FILE *f = fopen(argv[1], "rb");
    if (!in || !out || !ref || !f || fseek(f, (long)rank * COUNT * sizeof(float), SEEK_SET) ||
        fread(in, sizeof(float), COUNT, f) != COUNT) MPI_Abort(MPI_COMM_WORLD, 2);
    fclose(f);
    for (int i = 0; i < COUNT; ++i) {
        if (!isfinite(in[i])) MPI_Abort(MPI_COMM_WORLD, 2);
        ref[i] = in[i];
    }
    MPI_Allreduce(MPI_IN_PLACE, ref, COUNT, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    wcs_context_t ctx;
    if (wcs_context_create(&ctx, MPI_COMM_WORLD, 256)) MPI_Abort(MPI_COMM_WORLD, 3);
    float budget[WINDOWS];
    measure_ranges(in, budget);
    for (int w = 0; w < WINDOWS; ++w)
        if (!(budget[w] > 0) || !isfinite(budget[w])) MPI_Abort(MPI_COMM_WORLD, 7);
    int frozen[WINDOWS];
    adaptive_plan(in, budget, &ctx, frozen);
    if (!rank) {
        printf("CUTS");
        for (int w = 0; w < WINDOWS;) {
            if (frozen[w] <= w || frozen[w] > WINDOWS) MPI_Abort(MPI_COMM_WORLD, 4);
            w = frozen[w];
            printf(",%d", w);
        }
        puts("");
    }
    const char *modes[] = {"tight_off", "regional_off", "tight_on", "regional_on"};
    for (int rep = -1; rep < 20; ++rep) {
        for (int slot = 0; slot < 4; ++slot) {
            int mode = (slot + (rep < 0 ? 0 : rep)) % 4;
            int policy = (mode % 2) ? SPLIT_REGIONAL : SPLIT_TIGHT;
            for (int i = 0; i < COUNT; ++i) out[i] = NAN;
            MPI_Barrier(MPI_COMM_WORLD);
            payload_bytes = sends = 0;
            memset(profile_threads, 0, sizeof(profile_threads));
            profiling = mode >= 2;
            double start = MPI_Wtime();
            execute(policy, in, out, budget, frozen, &ctx);
            double ms = (MPI_Wtime() - start) * 1000;
            profiling = 0;
            double totals[PROFILE_FIELDS] = {0};
            for (int t = 0; t < PROFILE_THREADS; ++t)
                for (int k = 0; k < PROFILE_FIELDS; ++k) totals[k] += profile_threads[t].ms[k];
            double metrics[2][PROFILE_FIELDS];
            MPI_Gather(totals, PROFILE_FIELDS, MPI_DOUBLE, metrics, PROFILE_FIELDS,
                       MPI_DOUBLE, 0, MPI_COMM_WORLD);
            unsigned long long counters[] = {payload_bytes, sends};
            if (policy != MPI_BASE && (!payload_bytes || !sends))
                MPI_Abort(MPI_COMM_WORLD, 5);
            MPI_Allreduce(MPI_IN_PLACE, counters, 2, MPI_UNSIGNED_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
            MPI_Allreduce(MPI_IN_PLACE, &ms, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
            unsigned long long bad = 0;
            for (int i = 0; i < COUNT; ++i)
                bad += !isfinite(out[i]) || fabs((double)out[i] - ref[i]) > budget[i/WIDTH];
            MPI_Allreduce(MPI_IN_PLACE, &bad, 1, MPI_UNSIGNED_LONG_LONG, MPI_MAX, MPI_COMM_WORLD);
            if (!rank && rep >= 0) {
                printf("PROFILE,%s,%d,%.6f,%llu,%llu,%llu", modes[mode], rep, ms,
                       counters[0], counters[1], bad);
                for (int r = 0; r < 2; ++r)
                    for (int k = 0; k < PROFILE_FIELDS; ++k) printf(",%.6f", metrics[r][k]);
                puts("");
            }
        }
    }
    wcs_context_destroy(&ctx);
    free(in); free(out); free(ref);
    MPI_Finalize();
    return 0;
}
