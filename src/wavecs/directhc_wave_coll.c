#define _POSIX_C_SOURCE 200809L
#include "directhc_wave_coll.h"
#include <immintrin.h>
#include <omp.h>
#include <stdio.h>
#include <string.h>

/* =========================================================================
 * Lightweight Cache-Line-Isolated Sense-Reversing Spin Barrier (9 Compute Cores)
 * ========================================================================= */
typedef struct __attribute__((aligned(64))) {
    volatile int count;
    volatile int sense;
    int          num_threads;
    uint8_t      pad[52];
} wcs_spin_barrier_t;

static inline void wcs_barrier_init(wcs_spin_barrier_t *bar, int nthreads) {
    bar->count       = 0;
    bar->sense       = 0;
    bar->num_threads = nthreads;
}

static inline void wcs_barrier_wait(wcs_spin_barrier_t *bar, int *local_sense) {
    int my_sense = !(*local_sense);
    *local_sense = my_sense;
    int arrived = __atomic_add_fetch(&bar->count, 1, __ATOMIC_ACQ_REL);
    if (arrived == bar->num_threads) {
        __atomic_store_n(&bar->count, 0, __ATOMIC_RELAXED);
        __atomic_store_n(&bar->sense, my_sense, __ATOMIC_RELEASE);
    } else {
        while (__atomic_load_n(&bar->sense, __ATOMIC_ACQUIRE) != my_sense) {
            _mm_pause();
        }
    }
}

/* =========================================================================
 * Context Lifecycle & NUMA First-Touch Allocation
 * ========================================================================= */

int wcs_context_create(
    wcs_context_t *ctx,
    MPI_Comm comm_world,
    size_t micro_tiles)
{
    memset(ctx, 0, sizeof(*ctx));
    ctx->comm_world = comm_world;
    MPI_Comm_rank(comm_world, &ctx->world_rank);
    MPI_Comm_size(comm_world, &ctx->world_size);

    /* Split intra-node shared-memory communicator */
    MPI_Comm_split_type(comm_world, MPI_COMM_TYPE_SHARED, ctx->world_rank,
                        MPI_INFO_NULL, &ctx->comm_node);
    MPI_Comm_rank(ctx->comm_node, &ctx->node_rank);
    MPI_Comm_size(ctx->comm_node, &ctx->node_size);

    /* Split inter-node communicator across node leaders (node_rank == 0) */
    int color = (ctx->node_rank == 0) ? 0 : MPI_UNDEFINED;
    MPI_Comm_split(comm_world, color, ctx->world_rank, &ctx->comm_inter);
    if (ctx->node_rank == 0) {
        MPI_Comm_rank(ctx->comm_inter, &ctx->inter_rank);
        MPI_Comm_size(ctx->comm_inter, &ctx->inter_size);
    } else {
        ctx->inter_rank = -1;
        ctx->inter_size = 0;
    }
    MPI_Bcast(&ctx->inter_size, 1, MPI_INT, 0, ctx->comm_node);

    size_t mt = (micro_tiles > 0U) ? micro_tiles : (size_t)WCS_DEFAULT_MICRO_TILES;
    ctx->pool.micro_tiles = mt;

    /* Compute virtual power-of-2 chunk count for Rabenseifner inter-node RS/AG */
    int p2 = 1;
    while ((p2 << 1) <= ctx->inter_size) p2 <<= 1;
    ctx->pool.num_chunks_cap = (uint32_t)p2;

    /* Safe slot capacity: header + aligned offset table + worst-case superblocks.
     * NOTE: Only the active compressed prefix (~256 KiB at CR=8x) is touched per wave,
     * keeping the hot resident working set well inside Broadwell's 2.5 MiB DDIO budget! */
    size_t off_bytes = wcs_align64(((size_t)p2 + 1U) * sizeof(uint32_t));
    size_t raw_wave_bytes = mt * WCS_SB_ELEMS * sizeof(float);
    /* Allow up to 2.2x raw size for worst-case RAW_I64 escape without ever truncating */
    size_t slot_cap = wcs_align64(sizeof(wcs_microchunk_hdr_t) + off_bytes
                                  + mt * wcs_max_superblock_bytes() + 4096U);
    if (slot_cap < raw_wave_bytes * 2U) slot_cap = wcs_align64(raw_wave_bytes * 2U);
    ctx->pool.slot_cap_bytes = slot_cap;

    for (int s = 0; s < 2; ++s) {
        ctx->pool.send_buf[s] = (uint8_t *)wcs_aligned_alloc(WCS_CACHELINE, slot_cap);
        ctx->pool.recv_buf[s] = (uint8_t *)wcs_aligned_alloc(WCS_CACHELINE, slot_cap);
        ctx->pool.acc_buf[s]  = (uint8_t *)wcs_aligned_alloc(WCS_CACHELINE, slot_cap);
        if (!ctx->pool.send_buf[s] || !ctx->pool.recv_buf[s] || !ctx->pool.acc_buf[s]) {
            wcs_context_destroy(ctx);
            return -1;
        }
    }
    ctx->pool.tmp_buf = (uint8_t *)wcs_aligned_alloc(WCS_CACHELINE, slot_cap);
    if (!ctx->pool.tmp_buf) {
        wcs_context_destroy(ctx);
        return -1;
    }

    /* NUMA First-Touch: fault pages onto the executing socket before any MPI transfer */
    #pragma omp parallel for schedule(static)
    for (size_t off = 0; off < slot_cap; off += 4096U) {
        ctx->pool.send_buf[0][off] = 0;
        ctx->pool.send_buf[1][off] = 0;
        ctx->pool.recv_buf[0][off] = 0;
        ctx->pool.recv_buf[1][off] = 0;
        ctx->pool.acc_buf[0][off]  = 0;
        ctx->pool.acc_buf[1][off]  = 0;
        ctx->pool.tmp_buf[off]     = 0;
    }

    /* Allocate MPI-3 Shared-Memory Window for Hierarchical Intra-Node SHM-First HPR */
    ctx->shm_slot_bytes = slot_cap;
    if (ctx->node_size > 1) {
        MPI_Aint local_sz = (MPI_Aint)slot_cap;
        void *local_ptr = NULL;
        MPI_Win_allocate_shared(local_sz, WCS_CACHELINE, MPI_INFO_NULL,
                                ctx->comm_node, &local_ptr, &ctx->shm_win);
        ctx->shm_base = (uint8_t *)local_ptr;
        memset(ctx->shm_base, 0, slot_cap);
        MPI_Win_fence(0, ctx->shm_win);

        for (int r = 0; r < 2 && r < ctx->node_size; ++r) {
            MPI_Aint qsz = 0;
            int qdisp = 0;
            void *qptr = NULL;
            MPI_Win_shared_query(ctx->shm_win, r, &qsz, &qdisp, &qptr);
            ctx->shm_peer[r] = (uint8_t *)qptr;
        }
    } else {
        ctx->shm_win = MPI_WIN_NULL;
    }

    ctx->pool.prod_seq = 0U;
    ctx->pool.cons_seq = 0U;
    ctx->initialized   = 1;
    return 0;
}

void wcs_context_destroy(wcs_context_t *ctx) {
    if (!ctx) return;
    if (ctx->node_size > 1 && ctx->shm_win != MPI_WIN_NULL) {
        MPI_Win_free(&ctx->shm_win);
        ctx->shm_win = MPI_WIN_NULL;
    }
    for (int s = 0; s < 2; ++s) {
        free(ctx->pool.send_buf[s]); ctx->pool.send_buf[s] = NULL;
        free(ctx->pool.recv_buf[s]); ctx->pool.recv_buf[s] = NULL;
        free(ctx->pool.acc_buf[s]);  ctx->pool.acc_buf[s]  = NULL;
    }
    free(ctx->pool.tmp_buf); ctx->pool.tmp_buf = NULL;
    if (ctx->comm_inter != MPI_COMM_NULL && ctx->node_rank == 0) {
        MPI_Comm_free(&ctx->comm_inter);
        ctx->comm_inter = MPI_COMM_NULL;
    }
    if (ctx->comm_node != MPI_COMM_NULL) {
        MPI_Comm_free(&ctx->comm_node);
        ctx->comm_node = MPI_COMM_NULL;
    }
    ctx->initialized = 0;
}

/* =========================================================================
 * Wave Buffer Layout Helpers (Header + Dynamic Chunk Offset Table + Payload)
 * Layout: [64B wcs_microchunk_hdr_t] [64B-aligned uint32_t offsets[num_chunks+1]] [superblocks...]
 * ========================================================================= */

static inline uint32_t *wcs_wave_offsets(uint8_t *buf) {
    return (uint32_t *)(buf + sizeof(wcs_microchunk_hdr_t));
}

static inline const uint32_t *wcs_wave_offsets_const(const uint8_t *buf) {
    return (const uint32_t *)(buf + sizeof(wcs_microchunk_hdr_t));
}

static inline uint8_t *wcs_wave_payload(uint8_t *buf, const wcs_microchunk_hdr_t *hdr) {
    return buf + sizeof(wcs_microchunk_hdr_t) + hdr->offset_table_bytes;
}

static inline const uint8_t *wcs_wave_payload_const(const uint8_t *buf, const wcs_microchunk_hdr_t *hdr) {
    return buf + sizeof(wcs_microchunk_hdr_t) + hdr->offset_table_bytes;
}

/* Count how many tiles in wave [tile_start, tile_start + wave_tiles) map to chunk c */
static inline uint32_t wcs_count_chunk_tiles(
    size_t tile_start, size_t wave_tiles, uint32_t chunk_id, const wcs_tile_plan_t *plan)
{
    uint32_t cnt = 0U;
    for (size_t k = 0; k < wave_tiles; ++k) {
        if (wcs_tile_to_chunk(tile_start + k, plan) == chunk_id) cnt++;
    }
    return cnt;
}

/* =========================================================================
 * Parallel Wave CPR & DPR (Executed across Compute Cores 0..num_compute-1)
 * ========================================================================= */

typedef struct {
    size_t   tile_indices[WCS_DEFAULT_MICRO_TILES * 4U]; /* Supports up to 8 MiB micro-chunks */
    uint32_t chunk_tile_start[256];
    uint32_t chunk_tile_count[256];
    uint32_t sb_bytes[WCS_DEFAULT_MICRO_TILES * 4U];
    uint32_t wave_tiles;
    uint32_t num_chunks;
    uint8_t *staging; /* Temporary per-tile slot buffer for lock-free parallel CPR */
} wcs_wave_plan_scratch_t;

static void wcs_build_wave_tile_order(
    size_t tile_start, size_t wave_tiles,
    const wcs_tile_plan_t *plan,
    wcs_wave_plan_scratch_t *ws)
{
    uint32_t C = plan->num_chunks;
    ws->wave_tiles = (uint32_t)wave_tiles;
    ws->num_chunks = C;

    for (uint32_t c = 0U; c < C; ++c) ws->chunk_tile_count[c] = 0U;
    for (size_t k = 0; k < wave_tiles; ++k) {
        uint32_t c = wcs_tile_to_chunk(tile_start + k, plan);
        ws->chunk_tile_count[c]++;
    }
    uint32_t running = 0U;
    for (uint32_t c = 0U; c < C; ++c) {
        ws->chunk_tile_start[c] = running;
        running += ws->chunk_tile_count[c];
    }
    uint32_t cursor[256];
    for (uint32_t c = 0U; c < C; ++c) cursor[c] = ws->chunk_tile_start[c];
    for (size_t k = 0; k < wave_tiles; ++k) {
        size_t m = tile_start + k;
        uint32_t c = wcs_tile_to_chunk(m, plan);
        ws->tile_indices[cursor[c]++] = m;
    }
}

/* Parallel CPR of one wave into dst_slot (contiguous per logical chunk c = 0..C-1) */
static size_t wcs_parallel_cpr_wave(
    const float *sendbuf,
    uint8_t *dst_slot,
    uint32_t wave_id,
    size_t tile_start,
    size_t wave_tiles,
    const wcs_tile_plan_t *plan,
    wcs_wave_plan_scratch_t *ws,
    double delta, float q_r, float env_hw, float abs_eps, float alpha,
    int tid, int num_compute,
    wcs_spin_barrier_t *bar, int *local_sense)
{
    const size_t stride_sb = wcs_max_superblock_bytes();
    if (tid == 0) {
        wcs_build_wave_tile_order(tile_start, wave_tiles, plan, ws);
    }
    if (num_compute > 1) wcs_barrier_wait(bar, local_sense);

    /* Phase 1: Parallel single-pass AVX2 CPR into thread-independent staging slots */
    for (uint32_t idx = (uint32_t)tid; idx < ws->wave_tiles; idx += (uint32_t)num_compute) {
        size_t m = ws->tile_indices[idx];
        uint8_t *tmp_out = ws->staging + (size_t)idx * stride_sb;
        size_t nb = wcs_cpr_superblock_avx2(sendbuf + m * WCS_SB_ELEMS, tmp_out, delta, q_r, env_hw);
        ws->sb_bytes[idx] = (uint32_t)nb;
    }
    if (num_compute > 1) wcs_barrier_wait(bar, local_sense);

    /* Phase 2: Compute chunk offsets and compact into DDIO-resident send_buf[slot] */
    uint32_t C = ws->num_chunks;
    size_t off_table_bytes = wcs_align64(((size_t)C + 1U) * sizeof(uint32_t));
    wcs_microchunk_hdr_t *hdr = (wcs_microchunk_hdr_t *)dst_slot;
    uint32_t *chunk_offs = wcs_wave_offsets(dst_slot);
    uint8_t  *payload    = dst_slot + sizeof(wcs_microchunk_hdr_t) + off_table_bytes;

    /* Prefix-sum per-tile byte offsets on thread 0 (wave_tiles <= 1024 -> < 0.5 us) */
    uint32_t total_payload = 0U;
    if (tid == 0) {
        uint32_t pos = 0U;
        for (uint32_t c = 0U; c < C; ++c) {
            chunk_offs[c] = pos;
            uint32_t s0 = ws->chunk_tile_start[c];
            uint32_t n0 = ws->chunk_tile_count[c];
            for (uint32_t j = 0U; j < n0; ++j) {
                pos += ws->sb_bytes[s0 + j];
            }
        }
        chunk_offs[C] = pos;
        total_payload = pos;

        hdr->magic              = WCS_MAGIC;
        hdr->wave_id            = wave_id;
        hdr->chunk_id           = 0U;
        hdr->num_chunks         = C;
        hdr->num_superblocks    = ws->wave_tiles;
        hdr->payload_bytes      = total_payload;
        hdr->offset_table_bytes = (uint32_t)off_table_bytes;
        hdr->num_ranks_contrib  = 1U;
        hdr->quant_delta        = delta;
        hdr->error_bound        = abs_eps;
        hdr->slack_alpha        = alpha;
    }
    if (num_compute > 1) wcs_barrier_wait(bar, local_sense);

    /* Compact chunks in parallel across compute cores */
    for (uint32_t c = (uint32_t)tid; c < C; c += (uint32_t)num_compute) {
        uint8_t *dst_c = payload + chunk_offs[c];
        uint32_t s0 = ws->chunk_tile_start[c];
        uint32_t n0 = ws->chunk_tile_count[c];
        for (uint32_t j = 0U; j < n0; ++j) {
            uint32_t idx = s0 + j;
            uint32_t nb  = ws->sb_bytes[idx];
            memcpy(dst_c, ws->staging + (size_t)idx * stride_sb, nb);
            dst_c += nb;
        }
    }
    if (num_compute > 1) wcs_barrier_wait(bar, local_sense);
    return (size_t)hdr->payload_bytes;
}

/* Parallel DPR of one fully reduced wave from src_slot directly into recvbuf (NT stores) */
static void wcs_parallel_dpr_wave(
    const uint8_t *src_slot,
    float *recvbuf,
    size_t tile_start,
    size_t wave_tiles,
    const wcs_tile_plan_t *plan,
    double delta,
    int tid, int num_compute)
{
    const wcs_microchunk_hdr_t *hdr = (const wcs_microchunk_hdr_t *)src_slot;
    const uint32_t *chunk_offs = wcs_wave_offsets_const(src_slot);
    const uint8_t  *payload    = wcs_wave_payload_const(src_slot, hdr);
    uint32_t C = hdr->num_chunks;

    /* Partition chunks across compute threads; if C < num_compute, split superblocks inside each chunk */
    if (C >= (uint32_t)num_compute) {
        for (uint32_t c = (uint32_t)tid; c < C; c += (uint32_t)num_compute) {
            const uint8_t *p = payload + chunk_offs[c];
            for (size_t k = 0; k < wave_tiles; ++k) {
                size_t m = tile_start + k;
                if (wcs_tile_to_chunk(m, plan) == c) {
                    const wcs_superblock_hdr_t *sbh = (const wcs_superblock_hdr_t *)p;
                    wcs_dpr_superblock_avx2(p, recvbuf + m * WCS_SB_ELEMS, delta, 1);
                    p += wcs_superblock_total_bytes(sbh);
                }
            }
        }
    } else {
        /* Walk chunk headers once to map each tile -> compressed pointer, then decompress in parallel */
        const uint8_t *tile_ptrs[WCS_DEFAULT_MICRO_TILES * 4U];
        size_t tile_ids[WCS_DEFAULT_MICRO_TILES * 4U];
        size_t pos = 0;
        for (uint32_t c = 0U; c < C; ++c) {
            const uint8_t *p = payload + chunk_offs[c];
            for (size_t k = 0; k < wave_tiles; ++k) {
                size_t m = tile_start + k;
                if (wcs_tile_to_chunk(m, plan) == c) {
                    const wcs_superblock_hdr_t *sbh = (const wcs_superblock_hdr_t *)p;
                    tile_ptrs[pos] = p;
                    tile_ids[pos]  = m;
                    pos++;
                    p += wcs_superblock_total_bytes(sbh);
                }
            }
        }
        for (size_t idx = (size_t)tid; idx < pos; idx += (size_t)num_compute) {
            wcs_dpr_superblock_avx2(tile_ptrs[idx], recvbuf + tile_ids[idx] * WCS_SB_ELEMS, delta, 1);
        }
    }
}

/* =========================================================================
 * Full-Wave HPR Merge Helper (Merges two full wave buffers chunk-by-chunk)
 * ========================================================================= */
static size_t wcs_hpr_full_wave(
    const uint8_t *bufA,
    const uint8_t *bufB,
    uint8_t       *bufOut,
    size_t tile_start, size_t wave_tiles,
    const wcs_tile_plan_t *plan)
{
    const wcs_microchunk_hdr_t *hdrA = (const wcs_microchunk_hdr_t *)bufA;
    const wcs_microchunk_hdr_t *hdrB = (const wcs_microchunk_hdr_t *)bufB;
    wcs_microchunk_hdr_t       *hdrO = (wcs_microchunk_hdr_t *)bufOut;

    *hdrO = *hdrA;
    hdrO->num_ranks_contrib = hdrA->num_ranks_contrib + hdrB->num_ranks_contrib;

    uint32_t C = hdrA->num_chunks;
    const uint32_t *offA = wcs_wave_offsets_const(bufA);
    const uint32_t *offB = wcs_wave_offsets_const(bufB);
    uint32_t       *offO = wcs_wave_offsets(bufOut);

    const uint8_t *payA = wcs_wave_payload_const(bufA, hdrA);
    const uint8_t *payB = wcs_wave_payload_const(bufB, hdrB);
    uint8_t       *payO = wcs_wave_payload(bufOut, hdrO);

    uint32_t pos = 0U;
    for (uint32_t c = 0U; c < C; ++c) {
        offO[c] = pos;
        uint32_t nsbs = wcs_count_chunk_tiles(tile_start, wave_tiles, c, plan);
        size_t nb = wcs_hpr_stream_avx2(payA + offA[c], payB + offB[c], payO + pos, nsbs);
        pos += (uint32_t)nb;
    }
    offO[C] = pos;
    hdrO->payload_bytes = pos;
    return sizeof(wcs_microchunk_hdr_t) + hdrO->offset_table_bytes + (size_t)pos;
}

/* =========================================================================
 * Tier 1 (Intra-Node SHM-First) & Tier 2 (Inter-Node Rabenseifner Log-RDMA)
 * Executed exclusively by Progress Core under MPI_THREAD_FUNNELED
 * ========================================================================= */

static void wcs_progress_wave_comm(
    wcs_context_t *ctx,
    int slot,
    uint32_t wave_id,
    size_t tile_start,
    size_t wave_tiles,
    const wcs_tile_plan_t *plan)
{
    uint8_t *send_b = ctx->pool.send_buf[slot];
    uint8_t *recv_b = ctx->pool.recv_buf[slot];
    uint8_t *acc_b  = ctx->pool.acc_buf[slot];
    uint8_t *tmp_b  = ctx->pool.tmp_buf;
    const size_t cap = ctx->pool.slot_cap_bytes;
    const int tag_base = (int)((wave_id & 0xFFU) << 5);

    const wcs_microchunk_hdr_t *shdr = (const wcs_microchunk_hdr_t *)send_b;
    size_t my_frame_bytes = sizeof(wcs_microchunk_hdr_t) + shdr->offset_table_bytes + shdr->payload_bytes;

    /* ---------------------------------------------------------------------
     * TIER 1: Hierarchical Intra-Node SHM-First Reduction (Socket 0 <-> 1)
     * Halves inter-node InfiniBand traffic when running 2 ranks/node!
     * --------------------------------------------------------------------- */
    if (ctx->node_size > 1) {
        memcpy(ctx->shm_base, send_b, my_frame_bytes);
        MPI_Win_fence(0, ctx->shm_win);

        if (ctx->node_rank == 0) {
            /* Node leader reduces all intra-node sockets via zero-copy SHM pointers */
            memcpy(acc_b, ctx->shm_peer[0], my_frame_bytes);
            for (int r = 1; r < ctx->node_size; ++r) {
                uint8_t *peer_ptr = NULL;
                if (r < 2) {
                    peer_ptr = ctx->shm_peer[r];
                } else {
                    MPI_Aint qsz = 0; int qdisp = 0; void *qp = NULL;
                    MPI_Win_shared_query(ctx->shm_win, r, &qsz, &qdisp, &qp);
                    peer_ptr = (uint8_t *)qp;
                }
                size_t merged = wcs_hpr_full_wave(acc_b, peer_ptr, tmp_b, tile_start, wave_tiles, plan);
                memcpy(acc_b, tmp_b, merged);
            }
        }
    } else {
        memcpy(acc_b, send_b, my_frame_bytes);
    }

    /* ---------------------------------------------------------------------
     * TIER 2: Inter-Node Rabenseifner Arbitrary-P Log-RDMA (on node leaders)
     * Supports ANY P_nodes >= 1 (including all 7 healthy Ganana nodes!)
     * --------------------------------------------------------------------- */
    if (ctx->node_rank == 0 && ctx->inter_size > 1) {
        int P_n = ctx->inter_size;
        int r_n = ctx->inter_rank;
        int p2  = 1;
        while ((p2 << 1) <= P_n) p2 <<= 1;
        int rem = P_n - p2;

        /* Step 0: Fold excess ranks (2i+1 -> 2i for i < rem) */
        int is_excess = (r_n < 2 * rem) && ((r_n & 1) == 1);
        int is_absorber = (r_n < 2 * rem) && ((r_n & 1) == 0);

        if (is_excess) {
            const wcs_microchunk_hdr_t *h = (const wcs_microchunk_hdr_t *)acc_b;
            int send_len = (int)(sizeof(wcs_microchunk_hdr_t) + h->offset_table_bytes + h->payload_bytes);
            MPI_Send(acc_b, send_len, MPI_BYTE, r_n - 1, tag_base + 0, ctx->comm_inter);
            MPI_Recv(acc_b, (int)cap, MPI_BYTE, r_n - 1, tag_base + 31, ctx->comm_inter, MPI_STATUS_IGNORE);
        } else {
            if (is_absorber) {
                MPI_Recv(recv_b, (int)cap, MPI_BYTE, r_n + 1, tag_base + 0, ctx->comm_inter, MPI_STATUS_IGNORE);
                size_t merged = wcs_hpr_full_wave(acc_b, recv_b, tmp_b, tile_start, wave_tiles, plan);
                memcpy(acc_b, tmp_b, merged);
            }

            /* Virtual rank in [0, p2-1] */
            int vrank = (r_n < 2 * rem) ? (r_n >> 1) : (r_n - rem);
            int log_p2 = 0;
            for (int t = p2; t > 1; t >>= 1) log_p2++;

            /* Step 1: log2(p2) Recursive-Halving Reduce-Scatter (Header-Piggybacked) */
            uint32_t lo = 0U, hi = (uint32_t)p2;
            for (int step = 0; step < log_p2; ++step) {
                int mask     = p2 >> (step + 1);
                int vpartner = vrank ^ mask;
                int real_p   = (vpartner < rem) ? (2 * vpartner) : (vpartner + rem);
                uint32_t mid = lo + ((hi - lo) >> 1);

                uint32_t send_lo, send_hi, keep_lo, keep_hi;
                if ((vrank & mask) == 0) {
                    keep_lo = lo;  keep_hi = mid;
                    send_lo = mid; send_hi = hi;
                } else {
                    send_lo = lo;  send_hi = mid;
                    keep_lo = mid; keep_hi = hi;
                }

                /* Pack outgoing half [send_lo, send_hi) into tmp_b with self-describing 64B header */
                const wcs_microchunk_hdr_t *ah = (const wcs_microchunk_hdr_t *)acc_b;
                const uint32_t *a_offs = wcs_wave_offsets_const(acc_b);
                const uint8_t  *a_pay  = wcs_wave_payload_const(acc_b, ah);

                uint32_t s_chunks = send_hi - send_lo;
                size_t s_off_bytes = wcs_align64(((size_t)s_chunks + 1U) * sizeof(uint32_t));
                uint32_t base_byte = a_offs[send_lo - ah->chunk_id];
                uint32_t end_byte  = a_offs[send_hi - ah->chunk_id];
                uint32_t s_pay_len = end_byte - base_byte;

                wcs_microchunk_hdr_t *th = (wcs_microchunk_hdr_t *)tmp_b;
                *th = *ah;
                th->chunk_id           = send_lo;
                th->num_chunks         = s_chunks;
                th->hop_round          = (uint32_t)step;
                th->offset_table_bytes = (uint32_t)s_off_bytes;
                th->payload_bytes      = s_pay_len;

                uint32_t *t_offs = wcs_wave_offsets(tmp_b);
                for (uint32_t i = 0U; i <= s_chunks; ++i) {
                    t_offs[i] = a_offs[(send_lo - ah->chunk_id) + i] - base_byte;
                }
                memcpy(wcs_wave_payload(tmp_b, th), a_pay + base_byte, s_pay_len);
                int send_bytes = (int)(sizeof(wcs_microchunk_hdr_t) + s_off_bytes + s_pay_len);

                /* Simultaneous non-blocking exchange (zero deadlock, zero size handshake) */
                MPI_Request reqs[2];
                MPI_Irecv(recv_b, (int)cap, MPI_BYTE, real_p, tag_base + 1 + step, ctx->comm_inter, &reqs[0]);
                MPI_Isend(tmp_b, send_bytes, MPI_BYTE, real_p, tag_base + 1 + step, ctx->comm_inter, &reqs[1]);
                MPI_Waitall(2, reqs, MPI_STATUSES_IGNORE);

                /* HPR merge kept local half [keep_lo, keep_hi) with received half in recv_b -> tmp_b */
                const wcs_microchunk_hdr_t *rh = (const wcs_microchunk_hdr_t *)recv_b;
                const uint32_t *r_offs = wcs_wave_offsets_const(recv_b);
                const uint8_t  *r_pay  = wcs_wave_payload_const(recv_b, rh);

                uint32_t k_chunks = keep_hi - keep_lo;
                size_t k_off_bytes = wcs_align64(((size_t)k_chunks + 1U) * sizeof(uint32_t));
                wcs_microchunk_hdr_t *oh = (wcs_microchunk_hdr_t *)tmp_b;
                *oh = *ah;
                oh->chunk_id           = keep_lo;
                oh->num_chunks         = k_chunks;
                oh->hop_round          = (uint32_t)step;
                oh->offset_table_bytes = (uint32_t)k_off_bytes;
                oh->num_ranks_contrib  = ah->num_ranks_contrib + rh->num_ranks_contrib;

                uint32_t *o_offs = wcs_wave_offsets(tmp_b);
                uint8_t  *o_pay  = wcs_wave_payload(tmp_b, oh);
                uint32_t out_pos = 0U;
                for (uint32_t i = 0U; i < k_chunks; ++i) {
                    uint32_t cid  = keep_lo + i;
                    uint32_t nsbs = wcs_count_chunk_tiles(tile_start, wave_tiles, cid, plan);
                    o_offs[i] = out_pos;
                    const uint8_t *p_loc = a_pay + a_offs[cid - ah->chunk_id];
                    const uint8_t *p_rem = r_pay + r_offs[i];
                    size_t nb = wcs_hpr_stream_avx2(p_loc, p_rem, o_pay + out_pos, nsbs);
                    out_pos += (uint32_t)nb;
                }
                o_offs[k_chunks] = out_pos;
                oh->payload_bytes = out_pos;

                size_t new_total = sizeof(wcs_microchunk_hdr_t) + k_off_bytes + (size_t)out_pos;
                memcpy(acc_b, tmp_b, new_total);
                lo = keep_lo;
                hi = keep_hi;
            }

            /* Step 2: log2(p2) Recursive-Doubling Allgather (Zero HPR!) */
            for (int step = log_p2 - 1; step >= 0; --step) {
                int mask     = p2 >> (step + 1);
                int vpartner = vrank ^ mask;
                int real_p   = (vpartner < rem) ? (2 * vpartner) : (vpartner + rem);

                const wcs_microchunk_hdr_t *ah = (const wcs_microchunk_hdr_t *)acc_b;
                int send_bytes = (int)(sizeof(wcs_microchunk_hdr_t) + ah->offset_table_bytes + ah->payload_bytes);

                MPI_Request reqs[2];
                MPI_Irecv(recv_b, (int)cap, MPI_BYTE, real_p, tag_base + 16 + step, ctx->comm_inter, &reqs[0]);
                MPI_Isend(acc_b, send_bytes, MPI_BYTE, real_p, tag_base + 16 + step, ctx->comm_inter, &reqs[1]);
                MPI_Waitall(2, reqs, MPI_STATUSES_IGNORE);

                /* Concatenate [lo_half | hi_half] into tmp_b in canonical chunk order */
                const wcs_microchunk_hdr_t *rh = (const wcs_microchunk_hdr_t *)recv_b;
                const uint8_t *first_b  = (ah->chunk_id < rh->chunk_id) ? acc_b  : recv_b;
                const uint8_t *second_b = (ah->chunk_id < rh->chunk_id) ? recv_b : acc_b;
                const wcs_microchunk_hdr_t *fh = (const wcs_microchunk_hdr_t *)first_b;
                const wcs_microchunk_hdr_t *sh = (const wcs_microchunk_hdr_t *)second_b;

                uint32_t tot_c = fh->num_chunks + sh->num_chunks;
                size_t o_off_bytes = wcs_align64(((size_t)tot_c + 1U) * sizeof(uint32_t));
                wcs_microchunk_hdr_t *oh = (wcs_microchunk_hdr_t *)tmp_b;
                *oh = *fh;
                oh->num_chunks         = tot_c;
                oh->offset_table_bytes = (uint32_t)o_off_bytes;
                oh->payload_bytes      = fh->payload_bytes + sh->payload_bytes;

                const uint32_t *f_offs = wcs_wave_offsets_const(first_b);
                const uint32_t *s_offs = wcs_wave_offsets_const(second_b);
                uint32_t       *o_offs = wcs_wave_offsets(tmp_b);

                for (uint32_t i = 0U; i < fh->num_chunks; ++i) o_offs[i] = f_offs[i];
                for (uint32_t i = 0U; i <= sh->num_chunks; ++i) {
                    o_offs[fh->num_chunks + i] = fh->payload_bytes + s_offs[i];
                }
                uint8_t *o_pay = wcs_wave_payload(tmp_b, oh);
                memcpy(o_pay, wcs_wave_payload_const(first_b, fh), fh->payload_bytes);
                memcpy(o_pay + fh->payload_bytes, wcs_wave_payload_const(second_b, sh), sh->payload_bytes);

                size_t new_total = sizeof(wcs_microchunk_hdr_t) + o_off_bytes + (size_t)oh->payload_bytes;
                memcpy(acc_b, tmp_b, new_total);
            }

            /* Step 3: Unfold final reduced compressed wave to excess ranks */
            if (is_absorber) {
                const wcs_microchunk_hdr_t *h = (const wcs_microchunk_hdr_t *)acc_b;
                int send_len = (int)(sizeof(wcs_microchunk_hdr_t) + h->offset_table_bytes + h->payload_bytes);
                MPI_Send(acc_b, send_len, MPI_BYTE, r_n + 1, tag_base + 31, ctx->comm_inter);
            }
        }
    }

    /* Broadcast reduced compressed wave back from node leader to local socket peer via SHM */
    if (ctx->node_size > 1) {
        if (ctx->node_rank == 0) {
            const wcs_microchunk_hdr_t *h = (const wcs_microchunk_hdr_t *)acc_b;
            size_t tot = sizeof(wcs_microchunk_hdr_t) + h->offset_table_bytes + h->payload_bytes;
            memcpy(ctx->shm_peer[0], acc_b, tot);
        }
        MPI_Win_fence(0, ctx->shm_win);
        if (ctx->node_rank != 0) {
            const wcs_microchunk_hdr_t *h = (const wcs_microchunk_hdr_t *)ctx->shm_peer[0];
            size_t tot = sizeof(wcs_microchunk_hdr_t) + h->offset_table_bytes + h->payload_bytes;
            memcpy(acc_b, ctx->shm_peer[0], tot);
        }
        MPI_Win_fence(0, ctx->shm_win);
    }
}

/* =========================================================================
 * Algorithm 4: 9+1 Core DDIO Wavefront Allreduce (MPI_THREAD_FUNNELED)
 * ========================================================================= */

int wcs_allreduce_wavefront_ddio(
    wcs_context_t *ctx,
    const float   *sendbuf,
    float         *recvbuf,
    size_t         count,
    float          abs_eps,
    float          slack_alpha,
    size_t         stride_xy,
    size_t         stride_x,
    wcs_wave_stats_t *stats_out)
{
    if (!ctx || !ctx->initialized || !sendbuf || !recvbuf) return -1;

    double t_start = MPI_Wtime();
    size_t total_tiles = count / WCS_SB_ELEMS;
    size_t tail_elems  = count % WCS_SB_ELEMS;

    /* Weyl-Hermite calibration across global world_size ranks */
    double delta = 0.0;
    float  q_r = 0.0f, env_hw = 0.0f;
    wcs_calibrate_weyl(ctx->world_rank, ctx->world_size, abs_eps, slack_alpha,
                       &delta, &q_r, &env_hw);

    /* 3D Anti-Aliased Bijective TileBalance over p2 inter-node virtual chunks */
    wcs_tile_plan_t plan;
    wcs_tile_plan_init(&plan, total_tiles, stride_xy, stride_x, ctx->pool.num_chunks_cap);

    const size_t mt = ctx->pool.micro_tiles;
    const size_t num_waves = (total_tiles + mt - 1U) / mt;

    /* Allocate temporary wave staging buffer (reused across waves, freed at end) */
    wcs_wave_plan_scratch_t *ws = (wcs_wave_plan_scratch_t *)calloc(1U, sizeof(*ws));
    ws->staging = (uint8_t *)wcs_aligned_alloc(WCS_CACHELINE, mt * wcs_max_superblock_bytes());
    if (!ws->staging) { free(ws); return -1; }

    ctx->pool.prod_seq = 0U;
    ctx->pool.cons_seq = 0U;

    double acc_cpr_s = 0.0, acc_dpr_s = 0.0, acc_comm_s = 0.0;
    size_t total_comp_bytes = 0U;

    int max_threads = omp_get_max_threads();
    if (total_tiles == 0U) {
        /* Only tail elements */
    } else if (max_threads < 2) {
        /* Single-threaded safe synchronous fallback (no deadlock when OMP_NUM_THREADS=1) */
        wcs_spin_barrier_t dummy_bar;
        int dummy_sense = 0;
        wcs_barrier_init(&dummy_bar, 1);
        for (size_t w = 0; w < num_waves; ++w) {
            size_t t0 = w * mt;
            size_t wt = (t0 + mt <= total_tiles) ? mt : (total_tiles - t0);
            int slot = (int)(w & 1U);

            double ts = MPI_Wtime();
            total_comp_bytes += wcs_parallel_cpr_wave(
                sendbuf, ctx->pool.send_buf[slot], (uint32_t)w, t0, wt,
                &plan, ws, delta, q_r, env_hw, abs_eps, slack_alpha,
                0, 1, &dummy_bar, &dummy_sense);
            acc_cpr_s += MPI_Wtime() - ts;

            ts = MPI_Wtime();
            wcs_progress_wave_comm(ctx, slot, (uint32_t)w, t0, wt, &plan);
            acc_comm_s += MPI_Wtime() - ts;

            ts = MPI_Wtime();
            wcs_parallel_dpr_wave(ctx->pool.acc_buf[slot], recvbuf, t0, wt, &plan, delta, 0, 1);
            _mm_sfence();
            acc_dpr_s += MPI_Wtime() - ts;
        }
    } else {
        /* Production Asymmetric (N-1)+1 Core DDIO Wavefront Pipeline (9+1 on Broadwell) */
        const int num_compute = max_threads - 1;
        const int progress_tid = 0; /* Thread 0 is master thread -> strict MPI_THREAD_FUNNELED! */
        wcs_spin_barrier_t compute_bar;
        wcs_barrier_init(&compute_bar, num_compute);

        #pragma omp parallel num_threads(max_threads)
        {
            int tid = omp_get_thread_num();

            if (tid == progress_tid) {
                /* === DEDICATED MASTER PROGRESS CORE (STRICT MPI_THREAD_FUNNELED) === */
                for (size_t w = 0; w < num_waves; ++w) {
                    while (__atomic_load_n(&ctx->pool.prod_seq, __ATOMIC_ACQUIRE) <= (uint32_t)w) {
                        _mm_pause();
                    }
                    size_t t0 = w * mt;
                    size_t wt = (t0 + mt <= total_tiles) ? mt : (total_tiles - t0);
                    int slot = (int)(w & 1U);

                    double ts = MPI_Wtime();
                    wcs_progress_wave_comm(ctx, slot, (uint32_t)w, t0, wt, &plan);
                    acc_comm_s += MPI_Wtime() - ts;

                    __atomic_store_n(&ctx->pool.cons_seq, (uint32_t)(w + 1U), __ATOMIC_RELEASE);
                }
            } else {
                /* === (N-1) AVX2 COMPUTE CORES (ctid = 0 .. num_compute-1) === */
                int ctid = tid - 1;
                int local_sense = 0;

                for (size_t w = 0; w <= num_waves; ++w) {
                    if (w < num_waves) {
                        int cpr_slot = (int)(w & 1U);
                        if (w >= 2U) {
                            while (__atomic_load_n(&ctx->pool.cons_seq, __ATOMIC_ACQUIRE) < (uint32_t)(w - 1U)) {
                                _mm_pause();
                            }
                        }
                        size_t t0 = w * mt;
                        size_t wt = (t0 + mt <= total_tiles) ? mt : (total_tiles - t0);

                        double ts = (ctid == 0) ? MPI_Wtime() : 0.0;
                        size_t cb = wcs_parallel_cpr_wave(
                            sendbuf, ctx->pool.send_buf[cpr_slot], (uint32_t)w, t0, wt,
                            &plan, ws, delta, q_r, env_hw, abs_eps, slack_alpha,
                            ctid, num_compute, &compute_bar, &local_sense);
                        if (ctid == 0) {
                            acc_cpr_s += MPI_Wtime() - ts;
                            total_comp_bytes += cb;
                            __atomic_store_n(&ctx->pool.prod_seq, (uint32_t)(w + 1U), __ATOMIC_RELEASE);
                        }
                    }

                    if (w > 0U) {
                        int dpr_slot = (int)((w - 1U) & 1U);
                        while (__atomic_load_n(&ctx->pool.cons_seq, __ATOMIC_ACQUIRE) < (uint32_t)w) {
                            _mm_pause();
                        }
                        size_t t0 = (w - 1U) * mt;
                        size_t wt = (t0 + mt <= total_tiles) ? mt : (total_tiles - t0);

                        double ts = (ctid == 0) ? MPI_Wtime() : 0.0;
                        wcs_parallel_dpr_wave(
                            ctx->pool.acc_buf[dpr_slot], recvbuf, t0, wt, &plan, delta,
                            ctid, num_compute);
                        wcs_barrier_wait(&compute_bar, &local_sense);
                        if (ctid == 0) {
                            acc_dpr_s += MPI_Wtime() - ts;
                        }
                    }
                }
                _mm_sfence();
            }
        }
    }

    /* Handle any non-2048-aligned trailing floats cleanly via exact MPI_Allreduce */
    if (tail_elems > 0U) {
        size_t offset = total_tiles * WCS_SB_ELEMS;
        MPI_Allreduce(sendbuf + offset, recvbuf + offset, (int)tail_elems,
                      MPI_FLOAT, MPI_SUM, ctx->comm_world);
    }

    double total_ms = (MPI_Wtime() - t_start) * 1e3;
    free(ws->staging);
    free(ws);

    if (stats_out) {
        stats_out->total_ms         = total_ms;
        stats_out->cpr_ms           = acc_cpr_s * 1e3;
        stats_out->dpr_ms           = acc_dpr_s * 1e3;
        stats_out->comm_hpr_ms      = acc_comm_s * 1e3;
        stats_out->raw_bytes        = count * sizeof(float);
        stats_out->comp_bytes_local = total_comp_bytes;
        stats_out->num_waves        = (uint32_t)num_waves;
        stats_out->inter_nodes      = ctx->inter_size;
        stats_out->local_ranks      = ctx->node_size;
    }
    return 0;
}
