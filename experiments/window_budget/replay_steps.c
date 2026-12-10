/* Capture WaveCS's explicit send sizes, then replay them without codec work. */
#define main adaptive_main
#include "compare.c"
#undef main

enum { EXCHANGES = 32, TRIALS = 30 };
static int capture, position;
static int lengths[EXCHANGES];

int MPI_Isend(const void *buf, int count, MPI_Datatype type, int dest, int tag,
              MPI_Comm comm, MPI_Request *request) {
    if (capture) {
        if (position == EXCHANGES || type != MPI_BYTE) MPI_Abort(MPI_COMM_WORLD, 4);
        lengths[position++] = count;
    }
    return PMPI_Isend(buf, count, type, dest, tag, comm, request);
}

int main(int argc, char **argv) {
    int provided, rank, nranks;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nranks);
    if (provided < MPI_THREAD_FUNNELED || nranks != 2 || argc != 2)
        MPI_Abort(MPI_COMM_WORLD, 1);
    float *in = wcs_aligned_alloc(64, COUNT * sizeof(float));
    float *out = wcs_aligned_alloc(64, COUNT * sizeof(float));
    FILE *f = fopen(argv[1], "rb");
    if (!in || !out || !f || fseek(f, (long)rank * COUNT * sizeof(float), SEEK_SET) ||
        fread(in, sizeof(float), COUNT, f) != COUNT) MPI_Abort(MPI_COMM_WORLD, 2);
    fclose(f);
    wcs_context_t ctx;
    if (wcs_context_create(&ctx, MPI_COMM_WORLD, 256)) MPI_Abort(MPI_COMM_WORLD, 3);
    float budget[WINDOWS];
    measure_ranges(in, budget);
    float tight = budget[0];
    for (int w = 1; w < WINDOWS; ++w) tight = fminf(tight, budget[w]);
    int ends[WINDOWS];
    adaptive_plan(in, budget, &ctx, ends);
    if (ends[0] != 18 || ends[18] != WINDOWS || !(tight > 0))
        MPI_Abort(MPI_COMM_WORLD, 5);
    int trace[2][2][EXCHANGES], max_bytes = 0;
    for (int regional = 0; regional < 2; ++regional) {
        position = 0;
        capture = 1;
        for (int first = 0; first < WINDOWS; first = ends[first]) {
            int end = ends[first];
            float eps = regional ? budget[first] : tight;
            if (regional)
                for (int w = first + 1; w < end; ++w) eps = fminf(eps, budget[w]);
            if (wcs_allreduce_wavefront_ddio(&ctx, in + first*WIDTH, out + first*WIDTH,
                    (end-first)*WIDTH, eps, 0.20f, 128, 16, NULL))
                MPI_Abort(MPI_COMM_WORLD, 3);
        }
        capture = 0;
        if (position != EXCHANGES) MPI_Abort(MPI_COMM_WORLD, 4);
        MPI_Allgather(lengths, EXCHANGES, MPI_INT, trace[regional], EXCHANGES, MPI_INT,
                      MPI_COMM_WORLD);
        int bytes = 0;
        for (int r = 0; r < 2; ++r) {
            for (int i = 0; i < EXCHANGES; ++i) {
                int length = trace[regional][r][i];
                bytes += length;
                if (length > max_bytes) max_bytes = length;
            }
        }
        if (!rank) printf("TRACE,%d,%d,%d\n", regional, 2*EXCHANGES, bytes);
    }
    uint8_t *send = malloc(max_bytes);
    uint8_t *recv = malloc(max_bytes);
    if (!send || !recv) MPI_Abort(MPI_COMM_WORLD, 2);
    memset(send, rank, max_bytes);
    memset(recv, 0, max_bytes);
    for (int rep = -3; rep < TRIALS; ++rep) {
        for (int slot = 0; slot < 2; ++slot) {
            int regional = (slot + rep + 3) % 2;
            MPI_Barrier(MPI_COMM_WORLD);
            double start = MPI_Wtime();
            for (int i = 0; i < EXCHANGES; ++i) {
                MPI_Request req[2];
                MPI_Irecv(recv, max_bytes, MPI_BYTE, 1-rank, 0, MPI_COMM_WORLD, &req[0]);
                MPI_Isend(send, trace[regional][rank][i], MPI_BYTE, 1-rank, 0, MPI_COMM_WORLD, &req[1]);
                MPI_Waitall(2, req, MPI_STATUSES_IGNORE);
            }
            double ms = (MPI_Wtime() - start) * 1000;
            MPI_Allreduce(MPI_IN_PLACE, &ms, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
            if (!rank && rep >= 0) printf("REPLAY,%d,%d,%.6f\n", regional, rep, ms);
        }
    }
    wcs_context_destroy(&ctx);
    free(send); free(recv); free(in); free(out);
    MPI_Finalize();
    return 0;
}
