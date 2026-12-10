#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#ifndef DIRECTHC_WAVE_FORMAT_H
#define DIRECTHC_WAVE_FORMAT_H

#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * WaveCS-DirectHC: DDIO-Resident Wavefront Carry-Save Modular Format
 * Target ISA: Intel Xeon E5-2630 v4 Broadwell (AVX2, FMA3, BMI1, BMI2)
 * ========================================================================= */

#define WCS_BLK_ELEMS          32U         /* Elementary SIMD block: 32 floats */
#define WCS_SB_BLOCKS          64U         /* 64 blocks per Superblock (1 uint64 mask) */
#define WCS_SB_ELEMS           2048U       /* 64 * 32 = 2,048 floats = 8 KiB raw */
#define WCS_DEFAULT_MICRO_TILES 256U       /* 256 tiles = 2 MiB raw (~256 KiB @ CR=8x) */
#define WCS_MAGIC              0x57435332U /* "WCS2" */
#define WCS_CACHELINE          64U

/* Safe float32 mantissa threshold: |X/delta| <= 2^22 preserves exact float32 ULP */
#define WCS_F32_SAFE_QMAX      4194304.0f
/* Carry-value magnitude safety limit for int16_t carries */
#define WCS_CARRY_I16_LIMIT    30000

/* 2-bit per-block Adaptive Tiered Carry-Save (AT-CS) codes */
typedef enum {
    WCS_TIER_ZERO  = 0,  /* Exact-Envelope Folded Zero: 0 payload bytes */
    WCS_TIER_CS4   = 1,  /* 4-bit offset-binary (bias +8): 16 bytes + sparse carries */
    WCS_TIER_CS8   = 2,  /* 8-bit two's-complement mod 256: 32 bytes + sparse carries */
    WCS_TIER_CS16  = 3   /* 16-bit two's-complement mod 65536: 64 bytes + sparse carries */
} wcs_tier_t;

/* Superblock flags */
#define WCS_SB_FLAG_NONE       0x0000U
#define WCS_SB_FLAG_RAW_I64    0x0001U     /* Lossless int64_t escape (2048 * 8B) for extreme spikes */

/* 4-byte Sparse Carry Entry (sorted ascending by block_lane_idx) */
typedef struct __attribute__((packed)) {
    uint16_t block_lane_idx;  /* bits [10:5] = block b (0..63), bits [4:0] = lane (0..31) */
    int16_t  carry_val;       /* Exact signed integer carry */
} wcs_carry_entry_t;

/* 32-byte Superblock Header (half cache line; zero per-block guard bytes) */
typedef struct __attribute__((aligned(32))) {
    int64_t  anchor_outlier;  /* 64-bit accumulated anchor prevents P-rank int32 wraparound */
    uint64_t tier_bit0;       /* LSB of 2-bit tier code for blocks 0..63 */
    uint64_t tier_bit1;       /* MSB of 2-bit tier code for blocks 0..63 */
    uint32_t dense_bytes;     /* Exact byte length of dense modular payload section */
    uint16_t carry_count;     /* Number of 4-byte wcs_carry_entry_t records following dense */
    uint16_t flags;           /* WCS_SB_FLAG_* */
} wcs_superblock_hdr_t;

/* 64-byte Self-Describing Micro-Chunk RDMA Frame Header (1 cache line) */
typedef struct __attribute__((aligned(64))) {
    uint32_t magic;               /* WCS_MAGIC */
    uint32_t wave_id;             /* Micro-chunk sequence index (0 .. num_waves - 1) */
    uint32_t chunk_id;            /* Starting logical chunk ID carried in this frame */
    uint32_t num_chunks;          /* Number of logical chunks packed in this frame */
    uint32_t num_superblocks;     /* Total macro-tiles in this sub-frame */
    uint32_t payload_bytes;       /* Exact compressed bytes following header + offset table */
    uint32_t offset_table_bytes;  /* 64-byte padded size of chunk_offsets[num_chunks+1] */
    uint32_t num_ranks_contrib;   /* Number of ranks accumulated into this frame */
    double   quant_delta;         /* Calibration step delta = 2*(1-alpha)*eps / P */
    float    error_bound;         /* User absolute error bound epsilon */
    float    slack_alpha;         /* Exact-Envelope ZeroFold slack fraction alpha */
    uint32_t hop_round;           /* Collective hop round index */
    uint8_t  reserved[12];        /* Pad to exact 64 bytes */
} wcs_microchunk_hdr_t;

/* Compile-time layout assertions (C11/GCC C99 extension via typedef array) */
typedef char wcs_assert_carry_size[(sizeof(wcs_carry_entry_t) == 4) ? 1 : -1];
typedef char wcs_assert_sbhdr_size[(sizeof(wcs_superblock_hdr_t) == 32) ? 1 : -1];
typedef char wcs_assert_mchdr_size[(sizeof(wcs_microchunk_hdr_t) == 64) ? 1 : -1];

/* 3D Stride-Decorrelated Bijective TileBalance Plan (Theorem 3') */
typedef struct {
    size_t   total_tiles;         /* Total 2,048-float macro-tiles in dataset */
    size_t   stride_xy;           /* Tiles per 2D xy-slice (e.g., 128 for 512x512x512) */
    size_t   stride_x;            /* Tiles per row-band (default 16) */
    uint32_t num_chunks;          /* Number of logical partitions (p2 in Rabenseifner) */
    uint32_t a1;                  /* Coprime z-slice rotation multiplier (gcd(a1, P) == 1) */
    uint32_t a2;                  /* Coprime y-band rotation multiplier (gcd(a2, P) == 1) */
} wcs_tile_plan_t;

/* Pre-registered, DDIO-resident double-buffered RDMA ring pool */
typedef struct __attribute__((aligned(64))) {
    uint8_t *send_buf[2];         /* 64B-aligned, NUMA first-touched on local socket */
    uint8_t *recv_buf[2];         /* Active ring sized <= 2.5 MiB Broadwell DDIO budget */
    uint8_t *acc_buf[2];          /* Accumulation / HPR destination slot */
    uint8_t *tmp_buf;             /* Scratch for multi-hop Reduce-Scatter ping-pong */
    size_t   slot_cap_bytes;      /* Capacity per buffer slot */
    size_t   micro_tiles;         /* Tiles per micro-chunk wave (default 256 = 2 MiB raw) */
    uint32_t num_chunks_cap;      /* Max logical chunks supported by offset table */

    /* Cache-line isolated lock-free SPSC progress counters (Compute <-> Progress Core) */
    volatile uint32_t prod_seq;
    uint8_t  pad0[60];
    volatile uint32_t cons_seq;
    uint8_t  pad1[60];
} wcs_ddio_pool_t;

/* Strict C99/POSIX 64-byte aligned allocator (CentOS 7 glibc 2.17 safe) */
static inline void *wcs_aligned_alloc(size_t alignment, size_t size) {
    void *ptr = NULL;
    size_t sz = (size == 0U) ? alignment : ((size + alignment - 1U) & ~(alignment - 1U));
    if (posix_memalign(&ptr, alignment, sz) != 0) return NULL;
    return ptr;
}

/* Worst-case superblock compressed size: 32B header + 2048 * 8B RAW_I64 escape */
static inline size_t wcs_max_superblock_bytes(void) {
    return sizeof(wcs_superblock_hdr_t) + (size_t)WCS_SB_ELEMS * sizeof(int64_t);
}

/* Helper: round up to 64-byte cache-line boundary */
static inline size_t wcs_align64(size_t n) {
    return (n + 63U) & ~(size_t)63U;
}

/* Helper: extract 2-bit tier code for block b in [0, 63] */
static inline uint32_t wcs_get_tier(uint64_t tbit0, uint64_t tbit1, uint32_t b) {
    return (uint32_t)(((tbit0 >> b) & 1ULL) | (((tbit1 >> b) & 1ULL) << 1));
}

/* Helper: dense byte length of a single 32-element block at tier t */
static inline size_t wcs_tier_dense_bytes(uint32_t tier) {
    static const size_t tbl[4] = { 0U, 16U, 32U, 64U };
    return tbl[tier & 3U];
}

/* Helper: greatest common divisor for choosing coprime 3D TileBalance multipliers */
static inline uint32_t wcs_gcd_u32(uint32_t a, uint32_t b) {
    while (b != 0U) {
        uint32_t t = a % b;
        a = b;
        b = t;
    }
    return a;
}

/* Initialize 3D Stride-Decorrelated Bijective TileBalance plan */
static inline void wcs_tile_plan_init(
    wcs_tile_plan_t *plan,
    size_t total_tiles,
    size_t stride_xy,
    size_t stride_x,
    uint32_t num_chunks)
{
    plan->total_tiles = total_tiles;
    plan->stride_xy   = (stride_xy > 0U) ? stride_xy : 128U;
    plan->stride_x    = (stride_x  > 0U) ? stride_x  : 16U;
    plan->num_chunks  = (num_chunks > 0U) ? num_chunks : 1U;

    /* Select smallest odd a1 >= 3 and a2 > a1 coprime to num_chunks */
    uint32_t a1 = 3U;
    if (plan->num_chunks > 1U) {
        while (wcs_gcd_u32(a1, plan->num_chunks) != 1U) { a1 += 2U; }
    }
    uint32_t a2 = a1 + 2U;
    if (plan->num_chunks > 1U) {
        while (wcs_gcd_u32(a2, plan->num_chunks) != 1U) { a2 += 2U; }
    }
    plan->a1 = a1;
    plan->a2 = a2;
}

/* Closed-form O(1) 3D Anti-Aliased Bijective Mapping (Theorem 3') */
static inline uint32_t wcs_tile_to_chunk(size_t m, const wcs_tile_plan_t *plan) {
    if (plan->num_chunks <= 1U) return 0U;
    size_t z_idx = m / plan->stride_xy;
    size_t y_idx = m / plan->stride_x;
    return (uint32_t)((m + (size_t)plan->a1 * z_idx + (size_t)plan->a2 * y_idx) % (size_t)plan->num_chunks);
}

/* Weyl-Hermite calibration parameters (Theorems 1' and 2') */
static inline void wcs_calibrate_weyl(
    int rank, int num_ranks, float eps, float alpha,
    double *out_delta, float *out_qr, float *out_env_hw)
{
    double P = (double)num_ranks;
    double a = (double)alpha;
    if (a < 0.0) a = 0.0;
    if (a > 0.49) a = 0.49;
    *out_delta  = (2.0 * (1.0 - a) * (double)eps) / P;
    *out_qr     = (float)((2.0 * (double)rank - (P - 1.0)) / (2.0 * P));
    /* Apply tiny 1e-5 relative guard to absorb FP32 ULP rounding in Exact-Envelope test */
    *out_env_hw = (float)(((double)eps / P) * (1.0 - 1.0e-5));
}

#ifdef __cplusplus
}
#endif

#endif /* DIRECTHC_WAVE_FORMAT_H */
