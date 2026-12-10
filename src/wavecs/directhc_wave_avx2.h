#ifndef DIRECTHC_WAVE_AVX2_H
#define DIRECTHC_WAVE_AVX2_H

#include "directhc_wave_format.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Single-pass L1-fused compression of one 2,048-float superblock */
size_t wcs_cpr_superblock_avx2(
    const float * __restrict__ src_tile,
    uint8_t     * __restrict__ dst_out,
    double delta,
    float  q_r,
    float  env_hw);

/* Single-pass AVX2 Hillis-Steele prefix-sum decompression of one superblock */
void wcs_dpr_superblock_avx2(
    const uint8_t * __restrict__ src_sb,
    float         * __restrict__ dst_tile,
    double delta,
    int    use_nt_store);

/* Branch-free 32-element CS8 Carry-Save Homomorphic Addition (Lemma 1a) */
void wcs_hpr_block_cs8_avx2(
    const uint8_t     * __restrict__ inA,
    const uint8_t     * __restrict__ inB,
    uint8_t           * __restrict__ outD,
    uint32_t           block_idx,
    wcs_carry_entry_t * __restrict__ carry_buf,
    uint16_t          * __restrict__ carry_cnt);

/* Branch-free 32-element CS4 Carry-Save Homomorphic Addition (Lemma 1b) */
void wcs_hpr_block_cs4_avx2(
    const uint8_t     * __restrict__ inA,
    const uint8_t     * __restrict__ inB,
    uint8_t           * __restrict__ outD,
    uint32_t           block_idx,
    wcs_carry_entry_t * __restrict__ carry_buf,
    uint16_t          * __restrict__ carry_cnt);

/* Branch-free 32-element CS16 Carry-Save Homomorphic Addition */
void wcs_hpr_block_cs16_avx2(
    const uint8_t     * __restrict__ inA,
    const uint8_t     * __restrict__ inB,
    uint8_t           * __restrict__ outD,
    uint32_t           block_idx,
    wcs_carry_entry_t * __restrict__ carry_buf,
    uint16_t          * __restrict__ carry_cnt);

/* Complete Superblock AT-CS Homomorphic Addition with Sparse Carry Merge & Lemma 3 Promotion */
size_t wcs_hpr_superblock_avx2(
    const uint8_t * __restrict__ sbA,
    const uint8_t * __restrict__ sbB,
    uint8_t       * __restrict__ sbOut,
    size_t        * __restrict__ out_bytesA,
    size_t        * __restrict__ out_bytesB);

/* Homomorphic addition of a stream of num_sbs packed superblocks */
size_t wcs_hpr_stream_avx2(
    const uint8_t * __restrict__ streamA,
    const uint8_t * __restrict__ streamB,
    uint8_t       * __restrict__ streamOut,
    uint32_t       num_sbs);

/* Exact byte length of one packed superblock */
static inline size_t wcs_superblock_total_bytes(const wcs_superblock_hdr_t *hdr) {
    if (hdr->flags & WCS_SB_FLAG_RAW_I64) {
        return sizeof(wcs_superblock_hdr_t) + (size_t)WCS_SB_ELEMS * sizeof(int64_t);
    }
    return sizeof(wcs_superblock_hdr_t)
         + (size_t)hdr->dense_bytes
         + (size_t)hdr->carry_count * sizeof(wcs_carry_entry_t);
}

#ifdef __cplusplus
}
#endif

#endif /* DIRECTHC_WAVE_AVX2_H */
