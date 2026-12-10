#ifndef DIRECTHC_WAVE_COLL_H
#define DIRECTHC_WAVE_COLL_H

#include "directhc_wave_avx2.h"
#include <mpi.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Per-call telemetry for exact (100.0% normalized) profiling and Roofline 2.0 */
typedef struct {
    double   total_ms;            /* End-to-end wall-clock collective latency */
    double   cpr_ms;              /* Compute-side CPR time (overlapped with progress) */
    double   dpr_ms;              /* Compute-side DPR time (overlapped with progress) */
    double   comm_hpr_ms;         /* Progress-core SHM + Log-RDMA + HPR time */
    size_t   raw_bytes;           /* Uncompressed bytes processed */
    size_t   comp_bytes_local;    /* Local compressed bytes emitted across all waves */
    uint32_t num_waves;           /* Total micro-chunk waves executed */
    int      inter_nodes;         /* P_nodes in inter-node communicator */
    int      local_ranks;         /* Ranks per physical node (1 or 2) */
} wcs_wave_stats_t;

/* Collective execution context (caches split communicators, SHM window, and DDIO pool) */
typedef struct {
    MPI_Comm        comm_world;
    MPI_Comm        comm_node;    /* Intra-node shared-memory communicator */
    MPI_Comm        comm_inter;   /* Inter-node leader communicator (node_rank == 0) */
    int             world_rank;
    int             world_size;
    int             node_rank;
    int             node_size;
    int             inter_rank;
    int             inter_size;

    /* Intra-node POSIX/MPI-3 zero-copy shared-memory reduction slab */
    MPI_Win         shm_win;
    uint8_t        *shm_base;     /* Base pointer on rank 0 of comm_node */
    uint8_t        *shm_peer[2];  /* Pointers to local rank 0 & rank 1 SHM slots */
    size_t          shm_slot_bytes;

    /* DDIO-resident double-buffered pool */
    wcs_ddio_pool_t pool;
    int             initialized;
} wcs_context_t;

/* Create and NUMA-first-touch a reusable WaveCS collective context.
 * micro_tiles: tiles per wave (default 256 -> 2 MiB raw floats -> ~256 KiB @ CR=8x).
 */
int wcs_context_create(
    wcs_context_t *ctx,
    MPI_Comm comm_world,
    size_t micro_tiles);

/* Free all MPI communicators, shared-memory windows, and DDIO buffers */
void wcs_context_destroy(wcs_context_t *ctx);

/* DDIO-Resident Wavefront Carry-Save Allreduce (MPI_SUM on float32).
 * Supports arbitrary N, arbitrary P (including odd P_nodes = 7 on Ganana),
 * 1 rank/node (10T) and 2 ranks/node hierarchical SHM-first (10T/rank).
 * stride_xy / stride_x: 3D grid tile strides for Theorem 3' anti-aliasing (0 => defaults).
 */
int wcs_allreduce_wavefront_ddio(
    wcs_context_t *ctx,
    const float   *sendbuf,
    float         *recvbuf,
    size_t         count,
    float          abs_eps,
    float          slack_alpha,
    size_t         stride_xy,
    size_t         stride_x,
    wcs_wave_stats_t *stats_out);

#ifdef __cplusplus
}
#endif

#endif /* DIRECTHC_WAVE_COLL_H */
