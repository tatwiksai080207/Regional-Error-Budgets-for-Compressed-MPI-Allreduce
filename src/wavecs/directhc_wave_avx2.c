#include "directhc_wave_avx2.h"
#include <immintrin.h>
#include <string.h>
#include <math.h>

/* =========================================================================
 * Internal Helpers: AVX2 Lorenzo Differencing & Hillis-Steele Prefix Scan
 * ========================================================================= */

static inline __m256i wcs_lorenzo_diff_epi32(__m256i prev_v, __m256i cur_v) {
    __m256i cross = _mm256_permute2x128_si256(prev_v, cur_v, 0x21);
    __m256i shf   = _mm256_alignr_epi8(cur_v, cross, 12);
    return _mm256_sub_epi32(cur_v, shf);
}

static inline __m256i wcs_avx2_scan8_epi32(__m256i v) {
    v = _mm256_add_epi32(v, _mm256_slli_si256(v, 4));
    v = _mm256_add_epi32(v, _mm256_slli_si256(v, 8));
    __m256i lo_sum = _mm256_permute2x128_si256(v, v, 0x08);
    lo_sum = _mm256_shuffle_epi32(lo_sum, 0xFF);
    return _mm256_add_epi32(v, lo_sum);
}

static inline int32_t wcs_hmax_epi32(__m256i v) {
    __m128i m128 = _mm_max_epi32(_mm256_castsi256_si128(v),
                                 _mm256_extracti128_si256(v, 1));
    m128 = _mm_max_epi32(m128, _mm_shuffle_epi32(m128, 0x4E));
    m128 = _mm_max_epi32(m128, _mm_shuffle_epi32(m128, 0xB1));
    return _mm_cvtsi128_si32(m128);
}

static inline float wcs_hmax_ps(__m256 v) {
    __m128 m128 = _mm_max_ps(_mm256_castps256_ps128(v),
                             _mm256_extractf128_ps(v, 1));
    m128 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
    m128 = _mm_max_ss(m128, _mm_shuffle_ps(m128, m128, 1));
    return _mm_cvtss_f32(m128);
}

/* Fallback RAW_I64 encoding for superblocks with extreme dynamic range (|X/delta| > 2^22) */
static size_t wcs_cpr_superblock_raw_i64(
    const float * __restrict__ src_tile,
    uint8_t     * __restrict__ dst_out,
    double delta,
    float  q_r)
{
    wcs_superblock_hdr_t *hdr = (wcs_superblock_hdr_t *)dst_out;
    int64_t *raw = (int64_t *)(dst_out + sizeof(wcs_superblock_hdr_t));
    const double inv_delta = 1.0 / delta;
    const double qr_d = (double)q_r;

    for (uint32_t i = 0; i < WCS_SB_ELEMS; ++i) {
        double scaled = (double)src_tile[i] * inv_delta + qr_d;
        raw[i] = (int64_t)llrint(scaled);
    }
    hdr->anchor_outlier = raw[0];
    hdr->tier_bit0      = 0ULL;
    hdr->tier_bit1      = 0ULL;
    hdr->dense_bytes    = (uint32_t)((size_t)WCS_SB_ELEMS * sizeof(int64_t));
    hdr->carry_count    = 0U;
    hdr->flags          = WCS_SB_FLAG_RAW_I64;
    return sizeof(wcs_superblock_hdr_t) + (size_t)WCS_SB_ELEMS * sizeof(int64_t);
}

/* Unpack any single compressed superblock into 2,048 exact int64_t quantized indices */
static void wcs_unpack_superblock_to_i64(
    const uint8_t * __restrict__ src_sb,
    int64_t       * __restrict__ q_out)
{
    const wcs_superblock_hdr_t *hdr = (const wcs_superblock_hdr_t *)src_sb;
    const uint8_t *dense_ptr = src_sb + sizeof(wcs_superblock_hdr_t);

    if (hdr->flags & WCS_SB_FLAG_RAW_I64) {
        memcpy(q_out, dense_ptr, (size_t)WCS_SB_ELEMS * sizeof(int64_t));
        return;
    }

    const wcs_carry_entry_t *carries = (const wcs_carry_entry_t *)(dense_ptr + hdr->dense_bytes);
    uint16_t c_idx = 0U, c_cnt = hdr->carry_count;
    int64_t q_curr = hdr->anchor_outlier;

    for (uint32_t b = 0U; b < WCS_SB_BLOCKS; ++b) {
        uint32_t tier = wcs_get_tier(hdr->tier_bit0, hdr->tier_bit1, b);
        int64_t *dst_b = q_out + (b << 5);

        if (tier == WCS_TIER_ZERO) {
            for (uint32_t j = 0U; j < 32U; ++j) dst_b[j] = q_curr;
            continue;
        }

        int64_t r[32];
        if (tier == WCS_TIER_CS4) {
            for (uint32_t k = 0U; k < 16U; ++k) {
                uint8_t packed = dense_ptr[k];
                r[2U * k + 0U] = (int64_t)((int32_t)(packed & 0x0FU) - 8);
                r[2U * k + 1U] = (int64_t)((int32_t)(packed >> 4)   - 8);
            }
            dense_ptr += 16U;
            while (c_idx < c_cnt && (uint32_t)(carries[c_idx].block_lane_idx >> 5) == b) {
                r[carries[c_idx].block_lane_idx & 31U] += ((int64_t)carries[c_idx].carry_val) << 4;
                c_idx++;
            }
        } else if (tier == WCS_TIER_CS8) {
            const int8_t *p8 = (const int8_t *)dense_ptr;
            for (uint32_t j = 0U; j < 32U; ++j) r[j] = (int64_t)p8[j];
            dense_ptr += 32U;
            while (c_idx < c_cnt && (uint32_t)(carries[c_idx].block_lane_idx >> 5) == b) {
                r[carries[c_idx].block_lane_idx & 31U] += ((int64_t)carries[c_idx].carry_val) << 8;
                c_idx++;
            }
        } else { /* WCS_TIER_CS16 */
            int16_t tmp16[32];
            memcpy(tmp16, dense_ptr, 64U);
            for (uint32_t j = 0U; j < 32U; ++j) r[j] = (int64_t)tmp16[j];
            dense_ptr += 64U;
            while (c_idx < c_cnt && (uint32_t)(carries[c_idx].block_lane_idx >> 5) == b) {
                r[carries[c_idx].block_lane_idx & 31U] += ((int64_t)carries[c_idx].carry_val) << 16;
                c_idx++;
            }
        }

        for (uint32_t j = 0U; j < 32U; ++j) {
            q_curr += r[j];
            dst_b[j] = q_curr;
        }
    }
}

/* =========================================================================
 * Algorithm 1: Single-Pass L1-Fused AVX2 CPR (Weyl-Hermite + Exact-Envelope)
 * ========================================================================= */
size_t wcs_cpr_superblock_avx2(
    const float * __restrict__ src_tile,
    uint8_t     * __restrict__ dst_out,
    double delta,
    float  q_r,
    float  env_hw)
{
    wcs_superblock_hdr_t *hdr = (wcs_superblock_hdr_t *)dst_out;
    uint8_t *dense_ptr = dst_out + sizeof(wcs_superblock_hdr_t);

    /* Stack-resident L1 carry buffer */
    wcs_carry_entry_t l1_carries[WCS_SB_ELEMS];
    uint16_t carry_cnt = 0U;

    const float inv_delta  = (float)(1.0 / delta);
    const __m256 v_invd    = _mm256_set1_ps(inv_delta);
    const __m256 v_qr      = _mm256_set1_ps(q_r);
    const __m256 v_absmask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m256 v_env_hw  = _mm256_set1_ps(env_hw);

    /* Quick precision check on anchor to ensure float32 quantization stays exact */
    double anchor_scaled = (double)src_tile[0] / delta + (double)q_r;
    if (__builtin_expect(fabs(anchor_scaled) > (double)WCS_F32_SAFE_QMAX, 0)) {
        return wcs_cpr_superblock_raw_i64(src_tile, dst_out, delta, q_r);
    }

    int32_t q_curr = _mm_cvtss_si32(_mm_set_ss(src_tile[0] * inv_delta + q_r));
    hdr->anchor_outlier = (int64_t)q_curr;
    uint64_t tbit0 = 0ULL, tbit1 = 0ULL;

    for (uint32_t b = 0U; b < WCS_SB_BLOCKS; ++b) {
        const float *xb = src_tile + (b << 5);
        __m256 x0 = _mm256_loadu_ps(xb +  0);
        __m256 x1 = _mm256_loadu_ps(xb +  8);
        __m256 x2 = _mm256_loadu_ps(xb + 16);
        __m256 x3 = _mm256_loadu_ps(xb + 24);

        /* Dynamic-range guard: fall back to lossless RAW_I64 if |X/delta| > 2^22 */
        __m256 amax = _mm256_max_ps(
            _mm256_max_ps(_mm256_and_ps(x0, v_absmask), _mm256_and_ps(x1, v_absmask)),
            _mm256_max_ps(_mm256_and_ps(x2, v_absmask), _mm256_and_ps(x3, v_absmask)));
        if (__builtin_expect(wcs_hmax_ps(amax) * inv_delta > WCS_F32_SAFE_QMAX, 0)) {
            return wcs_cpr_superblock_raw_i64(src_tile, dst_out, delta, q_r);
        }

        /* 1. Exact-Envelope ZeroFold check: |X_j - (q_curr - q_r)*delta| <= eps/P */
        __m256 v_mid = _mm256_set1_ps((float)(((double)q_curr - (double)q_r) * delta));
        __m256 o0 = _mm256_cmp_ps(_mm256_and_ps(_mm256_sub_ps(x0, v_mid), v_absmask), v_env_hw, _CMP_GT_OQ);
        __m256 o1 = _mm256_cmp_ps(_mm256_and_ps(_mm256_sub_ps(x1, v_mid), v_absmask), v_env_hw, _CMP_GT_OQ);
        __m256 o2 = _mm256_cmp_ps(_mm256_and_ps(_mm256_sub_ps(x2, v_mid), v_absmask), v_env_hw, _CMP_GT_OQ);
        __m256 o3 = _mm256_cmp_ps(_mm256_and_ps(_mm256_sub_ps(x3, v_mid), v_absmask), v_env_hw, _CMP_GT_OQ);
        __m256 o_any = _mm256_or_ps(_mm256_or_ps(o0, o1), _mm256_or_ps(o2, o3));

        if (_mm256_movemask_ps(o_any) == 0) {
            /* WCS_TIER_ZERO (00): 0 bytes emitted; q_curr unchanged */
            continue;
        }

        /* 2. Fused Weyl-Hermite Quantization (round-to-nearest-even) */
        __m256i q0 = _mm256_cvtps_epi32(_mm256_fmadd_ps(x0, v_invd, v_qr));
        __m256i q1 = _mm256_cvtps_epi32(_mm256_fmadd_ps(x1, v_invd, v_qr));
        __m256i q2 = _mm256_cvtps_epi32(_mm256_fmadd_ps(x2, v_invd, v_qr));
        __m256i q3 = _mm256_cvtps_epi32(_mm256_fmadd_ps(x3, v_invd, v_qr));

        /* 3. Fused AVX2 1D Lorenzo Differencing (telescopes cleanly from q_curr) */
        __m256i prev_tail = _mm256_set1_epi32(q_curr);
        __m256i r0 = wcs_lorenzo_diff_epi32(prev_tail, q0);
        __m256i r1 = wcs_lorenzo_diff_epi32(q0, q1);
        __m256i r2 = wcs_lorenzo_diff_epi32(q1, q2);
        __m256i r3 = wcs_lorenzo_diff_epi32(q2, q3);
        q_curr = _mm256_extract_epi32(q3, 7);

        /* 4. Horizontal Abs-Max for Tier Selection (CS4 / CS8 / CS16) */
        __m256i abs_v = _mm256_max_epi32(
            _mm256_max_epi32(_mm256_abs_epi32(r0), _mm256_abs_epi32(r1)),
            _mm256_max_epi32(_mm256_abs_epi32(r2), _mm256_abs_epi32(r3)));
        int32_t blk_max = wcs_hmax_epi32(abs_v);

        if (__builtin_expect(blk_max <= 7, 1)) {
            /* WCS_TIER_CS4 (01): 16 bytes offset-binary (bias +8), 0 carries */
            tbit0 |= (1ULL << b);
            /* Fix AVX2 lane-interleaved pack order cleanly */
            __m256i p01 = _mm256_packs_epi32(r0, r1); /* [r0_lo, r1_lo | r0_hi, r1_hi] */
            __m256i p23 = _mm256_packs_epi32(r2, r3); /* [r2_lo, r3_lo | r2_hi, r3_hi] */
            /* Un-interleave 64-bit lanes so bytes are in exact 0..31 linear order */
            p01 = _mm256_permute4x64_epi64(p01, 0xD8); /* [r0_lo, r0_hi | r1_lo, r1_hi] */
            p23 = _mm256_permute4x64_epi64(p23, 0xD8); /* [r2_lo, r2_hi | r3_lo, r3_hi] */
            __m256i b32 = _mm256_permute4x64_epi64(_mm256_packs_epi16(p01, p23), 0xD8);
            b32 = _mm256_add_epi8(b32, _mm256_set1_epi8(8));
            /* Pack pairs of 4-bit nibbles (even=low, odd=high) into 16 contiguous bytes */
            __m256i nib16 = _mm256_maddubs_epi16(b32, _mm256_set1_epi16(0x1001));
            __m128i lo = _mm256_castsi256_si128(nib16);
            __m128i hi = _mm256_extracti128_si256(nib16, 1);
            _mm_storeu_si128((__m128i *)dense_ptr, _mm_packus_epi16(lo, hi));
            dense_ptr += 16U;
        } else if (__builtin_expect(blk_max <= 127, 1)) {
            /* Fast Path WCS_TIER_CS8 (10): 32 signed bytes, 0 carries */
            tbit1 |= (1ULL << b);
            __m256i p01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(r0, r1), 0xD8);
            __m256i p23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(r2, r3), 0xD8);
            __m256i b32 = _mm256_permute4x64_epi64(_mm256_packs_epi16(p01, p23), 0xD8);
            _mm256_storeu_si256((__m256i *)dense_ptr, b32);
            dense_ptr += 32U;
        } else {
            /* Count outliers exceeding CS8 and CS16 for Lemma 3 rate-optimal choice */
            int32_t tmp[32] __attribute__((aligned(32)));
            _mm256_store_si256((__m256i *)(tmp +  0), r0);
            _mm256_store_si256((__m256i *)(tmp +  8), r1);
            _mm256_store_si256((__m256i *)(tmp + 16), r2);
            _mm256_store_si256((__m256i *)(tmp + 24), r3);

            uint32_t k8 = 0U, k16 = 0U;
            for (uint32_t j = 0U; j < 32U; ++j) {
                int32_t v = tmp[j];
                if (v < -128 || v > 127) k8++;
                if (v < -32768 || v > 32767) k16++;
            }

            /* Lemma 3: promote CS8 -> CS16 iff (k8 - k16 > 8) or carry exceeds int16 */
            int force_cs16 = (k8 > k16 + 8U) || (blk_max > WCS_CARRY_I16_LIMIT * 256);
            if (!force_cs16) {
                tbit1 |= (1ULL << b);
                int8_t *dst8 = (int8_t *)dense_ptr;
                for (uint32_t j = 0U; j < 32U; ++j) {
                    int32_t val = tmp[j];
                    int8_t  b8  = (int8_t)(val & 0xFF);
                    dst8[j] = b8;
                    int32_t cy = (val - (int32_t)b8) >> 8;
                    if (cy != 0) {
                        l1_carries[carry_cnt].block_lane_idx = (uint16_t)((b << 5) | j);
                        l1_carries[carry_cnt].carry_val      = (int16_t)cy;
                        carry_cnt++;
                    }
                }
                dense_ptr += 32U;
            } else {
                /* WCS_TIER_CS16 (11): 64 bytes + sparse int16 carries */
                tbit0 |= (1ULL << b);
                tbit1 |= (1ULL << b);
                int16_t dst16[32];
                for (uint32_t j = 0U; j < 32U; ++j) {
                    int32_t val = tmp[j];
                    int16_t b16 = (int16_t)(val & 0xFFFF);
                    dst16[j] = b16;
                    int32_t cy = (val - (int32_t)b16) >> 16;
                    if (cy != 0) {
                        if (cy < -WCS_CARRY_I16_LIMIT || cy > WCS_CARRY_I16_LIMIT) {
                            return wcs_cpr_superblock_raw_i64(src_tile, dst_out, delta, q_r);
                        }
                        l1_carries[carry_cnt].block_lane_idx = (uint16_t)((b << 5) | j);
                        l1_carries[carry_cnt].carry_val      = (int16_t)cy;
                        carry_cnt++;
                    }
                }
                memcpy(dense_ptr, dst16, 64U);
                dense_ptr += 64U;
            }
        }
    }

    hdr->tier_bit0   = tbit0;
    hdr->tier_bit1   = tbit1;
    hdr->dense_bytes = (uint32_t)(dense_ptr - (dst_out + sizeof(wcs_superblock_hdr_t)));
    hdr->carry_count = carry_cnt;
    hdr->flags       = WCS_SB_FLAG_NONE;

    if (carry_cnt > 0U) {
        size_t cbytes = (size_t)carry_cnt * sizeof(wcs_carry_entry_t);
        memcpy(dense_ptr, l1_carries, cbytes);
        dense_ptr += cbytes;
    }
    return (size_t)(dense_ptr - dst_out);
}

/* =========================================================================
 * Algorithm 2: Branch-Free AVX2 Carry-Save Block HPR Kernels (Lemma 1)
 * ========================================================================= */

void wcs_hpr_block_cs8_avx2(
    const uint8_t     * __restrict__ inA,
    const uint8_t     * __restrict__ inB,
    uint8_t           * __restrict__ outD,
    uint32_t           block_idx,
    wcs_carry_entry_t * __restrict__ carry_buf,
    uint16_t          * __restrict__ carry_cnt)
{
    __m256i va    = _mm256_loadu_si256((const __m256i *)inA);
    __m256i vb    = _mm256_loadu_si256((const __m256i *)inB);
    __m256i vwrap = _mm256_add_epi8(va, vb);
    __m256i vsat  = _mm256_adds_epi8(va, vb);
    _mm256_storeu_si256((__m256i *)outD, vwrap);

    __m256i veq   = _mm256_cmpeq_epi8(vwrap, vsat);
    uint32_t ovf_mask = ~((uint32_t)_mm256_movemask_epi8(veq));

    if (__builtin_expect(ovf_mask != 0U, 0)) {
        uint32_t neg_mask = (uint32_t)_mm256_movemask_epi8(vsat);
        uint16_t cnt = *carry_cnt;
        while (ovf_mask) {
            uint32_t lane = (uint32_t)__builtin_ctz(ovf_mask);
            ovf_mask &= (ovf_mask - 1U);
            carry_buf[cnt].block_lane_idx = (uint16_t)((block_idx << 5) | lane);
            carry_buf[cnt].carry_val      = (neg_mask & (1U << lane)) ? (int16_t)-1 : (int16_t)+1;
            cnt++;
        }
        *carry_cnt = cnt;
    }
}

void wcs_hpr_block_cs4_avx2(
    const uint8_t     * __restrict__ inA,
    const uint8_t     * __restrict__ inB,
    uint8_t           * __restrict__ outD,
    uint32_t           block_idx,
    wcs_carry_entry_t * __restrict__ carry_buf,
    uint16_t          * __restrict__ carry_cnt)
{
    __m128i a128 = _mm_loadu_si128((const __m128i *)inA);
    __m128i b128 = _mm_loadu_si128((const __m128i *)inB);
    __m128i m0f  = _mm_set1_epi8(0x0F);

    __m128i a_lo = _mm_and_si128(a128, m0f);
    __m128i a_hi = _mm_and_si128(_mm_srli_epi16(a128, 4), m0f);
    __m128i b_lo = _mm_and_si128(b128, m0f);
    __m128i b_hi = _mm_and_si128(_mm_srli_epi16(b128, 4), m0f);

    __m256i va = _mm256_inserti128_si256(_mm256_castsi128_si256(a_lo), a_hi, 1);
    __m256i vb = _mm256_inserti128_si256(_mm256_castsi128_si256(b_lo), b_hi, 1);

    /* Exact signed shifted sum t = u + v - 8 in [-8, +22] (fits int8_t with zero overflow) */
    __m256i vt   = _mm256_sub_epi8(_mm256_add_epi8(va, vb), _mm256_set1_epi8(8));
    __m256i vnib = _mm256_and_si256(vt, _mm256_set1_epi8(0x0F));
    __m128i r_lo = _mm256_castsi256_si128(vnib);
    __m128i r_hi = _mm_slli_epi16(_mm256_extracti128_si256(vnib, 1), 4);
    _mm_storeu_si128((__m128i *)outD, _mm_or_si128(r_lo, r_hi));

    uint32_t pos_m = (uint32_t)_mm256_movemask_epi8(_mm256_cmpgt_epi8(vt, _mm256_set1_epi8(15)));
    uint32_t neg_m = (uint32_t)_mm256_movemask_epi8(vt);
    uint32_t ovf_m = pos_m | neg_m;

    if (__builtin_expect(ovf_m != 0U, 0)) {
        /* Map interleaved lo/hi index back to sorted lane order 0..31 */
        uint32_t lane_ovf = 0U, lane_pos = 0U;
        uint32_t tmp_m = ovf_m;
        while (tmp_m) {
            uint32_t idx = (uint32_t)__builtin_ctz(tmp_m);
            tmp_m &= (tmp_m - 1U);
            uint32_t lane = (idx < 16U) ? (idx << 1) : (((idx - 16U) << 1) | 1U);
            lane_ovf |= (1U << lane);
            if (pos_m & (1U << idx)) lane_pos |= (1U << lane);
        }
        uint16_t cnt = *carry_cnt;
        while (lane_ovf) {
            uint32_t lane = (uint32_t)__builtin_ctz(lane_ovf);
            lane_ovf &= (lane_ovf - 1U);
            carry_buf[cnt].block_lane_idx = (uint16_t)((block_idx << 5) | lane);
            carry_buf[cnt].carry_val      = (lane_pos & (1U << lane)) ? (int16_t)+1 : (int16_t)-1;
            cnt++;
        }
        *carry_cnt = cnt;
    }
}

void wcs_hpr_block_cs16_avx2(
    const uint8_t     * __restrict__ inA,
    const uint8_t     * __restrict__ inB,
    uint8_t           * __restrict__ outD,
    uint32_t           block_idx,
    wcs_carry_entry_t * __restrict__ carry_buf,
    uint16_t          * __restrict__ carry_cnt)
{
    for (uint32_t half = 0U; half < 2U; ++half) {
        __m256i va    = _mm256_loadu_si256((const __m256i *)(inA + half * 32U));
        __m256i vb    = _mm256_loadu_si256((const __m256i *)(inB + half * 32U));
        __m256i vwrap = _mm256_add_epi16(va, vb);
        __m256i vsat  = _mm256_adds_epi16(va, vb);
        _mm256_storeu_si256((__m256i *)(outD + half * 32U), vwrap);

        __m256i veq = _mm256_cmpeq_epi16(vwrap, vsat);
        uint32_t ovf_bmask = ~((uint32_t)_mm256_movemask_epi8(veq));
        if (__builtin_expect(ovf_bmask != 0U, 0)) {
            uint32_t neg_bmask = (uint32_t)_mm256_movemask_epi8(vsat);
            uint16_t cnt = *carry_cnt;
            for (uint32_t j = 0U; j < 16U; ++j) {
                uint32_t hi_bit = 1U << (2U * j + 1U);
                if (ovf_bmask & hi_bit) {
                    uint32_t lane = half * 16U + j;
                    carry_buf[cnt].block_lane_idx = (uint16_t)((block_idx << 5) | lane);
                    carry_buf[cnt].carry_val      = (neg_bmask & hi_bit) ? (int16_t)-1 : (int16_t)+1;
                    cnt++;
                }
            }
            *carry_cnt = cnt;
        }
    }
}

/* Helper: unpack a single 32-element block + its carries into exact int32 residuals */
static inline void wcs_unpack_block_residuals(
    uint32_t tier,
    const uint8_t * __restrict__ dense,
    const wcs_carry_entry_t * __restrict__ carries,
    uint16_t * __restrict__ c_idx,
    uint16_t c_cnt,
    uint32_t block_idx,
    int32_t * __restrict__ r_out)
{
    if (tier == WCS_TIER_ZERO) {
        memset(r_out, 0, 32U * sizeof(int32_t));
        return;
    } else if (tier == WCS_TIER_CS4) {
        for (uint32_t k = 0U; k < 16U; ++k) {
            uint8_t p = dense[k];
            r_out[2U * k + 0U] = (int32_t)(p & 0x0FU) - 8;
            r_out[2U * k + 1U] = (int32_t)(p >> 4)   - 8;
        }
        while (*c_idx < c_cnt && (uint32_t)(carries[*c_idx].block_lane_idx >> 5) == block_idx) {
            r_out[carries[*c_idx].block_lane_idx & 31U] += ((int32_t)carries[*c_idx].carry_val) << 4;
            (*c_idx)++;
        }
    } else if (tier == WCS_TIER_CS8) {
        const int8_t *p8 = (const int8_t *)dense;
        for (uint32_t j = 0U; j < 32U; ++j) r_out[j] = (int32_t)p8[j];
        while (*c_idx < c_cnt && (uint32_t)(carries[*c_idx].block_lane_idx >> 5) == block_idx) {
            r_out[carries[*c_idx].block_lane_idx & 31U] += ((int32_t)carries[*c_idx].carry_val) << 8;
            (*c_idx)++;
        }
    } else {
        int16_t tmp16[32];
        memcpy(tmp16, dense, 64U);
        for (uint32_t j = 0U; j < 32U; ++j) r_out[j] = (int32_t)tmp16[j];
        while (*c_idx < c_cnt && (uint32_t)(carries[*c_idx].block_lane_idx >> 5) == block_idx) {
            r_out[carries[*c_idx].block_lane_idx & 31U] += ((int32_t)carries[*c_idx].carry_val) << 16;
            (*c_idx)++;
        }
    }
}

/* Helper: merge 3 sorted per-block carry slices into dst_carries (canceling sums == 0) */
static inline int wcs_merge_block_carries(
    const wcs_carry_entry_t *cA, uint16_t *iA, uint16_t nA,
    const wcs_carry_entry_t *cB, uint16_t *iB, uint16_t nB,
    const wcs_carry_entry_t *cN, uint16_t nN,
    uint32_t block_idx,
    wcs_carry_entry_t * __restrict__ dst,
    uint16_t * __restrict__ dst_cnt)
{
    int32_t acc[32];
    uint32_t active_mask = 0U;

    while (*iA < nA && (uint32_t)(cA[*iA].block_lane_idx >> 5) == block_idx) {
        uint32_t lane = cA[*iA].block_lane_idx & 31U;
        if (!(active_mask & (1U << lane))) { acc[lane] = 0; active_mask |= (1U << lane); }
        acc[lane] += (int32_t)cA[*iA].carry_val;
        (*iA)++;
    }
    while (*iB < nB && (uint32_t)(cB[*iB].block_lane_idx >> 5) == block_idx) {
        uint32_t lane = cB[*iB].block_lane_idx & 31U;
        if (!(active_mask & (1U << lane))) { acc[lane] = 0; active_mask |= (1U << lane); }
        acc[lane] += (int32_t)cB[*iB].carry_val;
        (*iB)++;
    }
    for (uint16_t k = 0U; k < nN; ++k) {
        uint32_t lane = cN[k].block_lane_idx & 31U;
        if (!(active_mask & (1U << lane))) { acc[lane] = 0; active_mask |= (1U << lane); }
        acc[lane] += (int32_t)cN[k].carry_val;
    }

    uint16_t out_n = 0U;
    uint16_t cnt = *dst_cnt;
    while (active_mask) {
        uint32_t lane = (uint32_t)__builtin_ctz(active_mask);
        active_mask &= (active_mask - 1U);
        int32_t v = acc[lane];
        if (v != 0) {
            if (v < -WCS_CARRY_I16_LIMIT || v > WCS_CARRY_I16_LIMIT) return -1;
            dst[cnt].block_lane_idx = (uint16_t)((block_idx << 5) | lane);
            dst[cnt].carry_val      = (int16_t)v;
            cnt++;
            out_n++;
        }
    }
    *dst_cnt = cnt;
    return (int)out_n;
}

/* Fallback RAW_I64 HPR for superblocks containing extreme dynamic range */
static size_t wcs_hpr_superblock_raw_i64(
    const uint8_t * __restrict__ sbA,
    const uint8_t * __restrict__ sbB,
    uint8_t       * __restrict__ sbOut)
{
    int64_t qA[WCS_SB_ELEMS], qB[WCS_SB_ELEMS];
    wcs_unpack_superblock_to_i64(sbA, qA);
    wcs_unpack_superblock_to_i64(sbB, qB);

    wcs_superblock_hdr_t *hdrO = (wcs_superblock_hdr_t *)sbOut;
    int64_t *dst = (int64_t *)(sbOut + sizeof(wcs_superblock_hdr_t));
    for (uint32_t i = 0U; i < WCS_SB_ELEMS; i += 4U) {
        __m256i va = _mm256_loadu_si256((const __m256i *)(qA + i));
        __m256i vb = _mm256_loadu_si256((const __m256i *)(qB + i));
        _mm256_storeu_si256((__m256i *)(dst + i), _mm256_add_epi64(va, vb));
    }
    hdrO->anchor_outlier = dst[0];
    hdrO->tier_bit0      = 0ULL;
    hdrO->tier_bit1      = 0ULL;
    hdrO->dense_bytes    = (uint32_t)((size_t)WCS_SB_ELEMS * sizeof(int64_t));
    hdrO->carry_count    = 0U;
    hdrO->flags          = WCS_SB_FLAG_RAW_I64;
    return sizeof(wcs_superblock_hdr_t) + (size_t)WCS_SB_ELEMS * sizeof(int64_t);
}

/* Complete Superblock AT-CS Homomorphic Addition (Lemma 2 + Lemma 3) */
size_t wcs_hpr_superblock_avx2(
    const uint8_t * __restrict__ sbA,
    const uint8_t * __restrict__ sbB,
    uint8_t       * __restrict__ sbOut,
    size_t        * __restrict__ out_bytesA,
    size_t        * __restrict__ out_bytesB)
{
    const wcs_superblock_hdr_t *hdrA = (const wcs_superblock_hdr_t *)sbA;
    const wcs_superblock_hdr_t *hdrB = (const wcs_superblock_hdr_t *)sbB;
    size_t bytesA = wcs_superblock_total_bytes(hdrA);
    size_t bytesB = wcs_superblock_total_bytes(hdrB);
    if (out_bytesA) *out_bytesA = bytesA;
    if (out_bytesB) *out_bytesB = bytesB;

    if (__builtin_expect((hdrA->flags | hdrB->flags) & WCS_SB_FLAG_RAW_I64, 0)) {
        return wcs_hpr_superblock_raw_i64(sbA, sbB, sbOut);
    }

    wcs_superblock_hdr_t *hdrO = (wcs_superblock_hdr_t *)sbOut;
    hdrO->anchor_outlier = hdrA->anchor_outlier + hdrB->anchor_outlier;

    uint64_t activeA = hdrA->tier_bit0 | hdrA->tier_bit1;
    uint64_t activeB = hdrB->tier_bit0 | hdrB->tier_bit1;

    /* 1-Cycle Superblock Zero-Skip Fast Path (64 blocks skipped in 1 cycle) */
    if (__builtin_expect((activeA | activeB) == 0ULL, 0)) {
        hdrO->tier_bit0   = 0ULL;
        hdrO->tier_bit1   = 0ULL;
        hdrO->dense_bytes = 0U;
        hdrO->carry_count = 0U;
        hdrO->flags       = WCS_SB_FLAG_NONE;
        return sizeof(wcs_superblock_hdr_t);
    }
    if (activeA == 0ULL) {
        /* Copy B directly with summed 64-bit anchor */
        memcpy(sbOut + sizeof(wcs_superblock_hdr_t),
               sbB   + sizeof(wcs_superblock_hdr_t),
               bytesB - sizeof(wcs_superblock_hdr_t));
        hdrO->tier_bit0   = hdrB->tier_bit0;
        hdrO->tier_bit1   = hdrB->tier_bit1;
        hdrO->dense_bytes = hdrB->dense_bytes;
        hdrO->carry_count = hdrB->carry_count;
        hdrO->flags       = WCS_SB_FLAG_NONE;
        return bytesB;
    }
    if (activeB == 0ULL) {
        memcpy(sbOut + sizeof(wcs_superblock_hdr_t),
               sbA   + sizeof(wcs_superblock_hdr_t),
               bytesA - sizeof(wcs_superblock_hdr_t));
        hdrO->tier_bit0   = hdrA->tier_bit0;
        hdrO->tier_bit1   = hdrA->tier_bit1;
        hdrO->dense_bytes = hdrA->dense_bytes;
        hdrO->carry_count = hdrA->carry_count;
        hdrO->flags       = WCS_SB_FLAG_NONE;
        return bytesA;
    }

    const uint8_t *pA = sbA + sizeof(wcs_superblock_hdr_t);
    const uint8_t *pB = sbB + sizeof(wcs_superblock_hdr_t);
    uint8_t       *pO = sbOut + sizeof(wcs_superblock_hdr_t);

    const wcs_carry_entry_t *cA = (const wcs_carry_entry_t *)(pA + hdrA->dense_bytes);
    const wcs_carry_entry_t *cB = (const wcs_carry_entry_t *)(pB + hdrB->dense_bytes);
    uint16_t iA = 0U, nA = hdrA->carry_count;
    uint16_t iB = 0U, nB = hdrB->carry_count;

    wcs_carry_entry_t l1_carries[WCS_SB_ELEMS];
    uint16_t cO_cnt = 0U;
    uint64_t tbit0 = 0ULL, tbit1 = 0ULL;

    uint64_t active_union = activeA | activeB;
    while (active_union) {
        uint32_t b = (uint32_t)__builtin_ctzll(active_union);
        active_union &= (active_union - 1ULL);

        uint32_t tA = wcs_get_tier(hdrA->tier_bit0, hdrA->tier_bit1, b);
        uint32_t tB = wcs_get_tier(hdrB->tier_bit0, hdrB->tier_bit1, b);
        size_t lenA = wcs_tier_dense_bytes(tA);
        size_t lenB = wcs_tier_dense_bytes(tB);

        if (tA == WCS_TIER_ZERO) {
            /* Copy B's dense block & carries directly */
            memcpy(pO, pB, lenB);
            pO += lenB; pB += lenB;
            if (tB & 1U) tbit0 |= (1ULL << b);
            if (tB & 2U) tbit1 |= (1ULL << b);
            while (iB < nB && (uint32_t)(cB[iB].block_lane_idx >> 5) == b) {
                l1_carries[cO_cnt++] = cB[iB++];
            }
        } else if (tB == WCS_TIER_ZERO) {
            memcpy(pO, pA, lenA);
            pO += lenA; pA += lenA;
            if (tA & 1U) tbit0 |= (1ULL << b);
            if (tA & 2U) tbit1 |= (1ULL << b);
            while (iA < nA && (uint32_t)(cA[iA].block_lane_idx >> 5) == b) {
                l1_carries[cO_cnt++] = cA[iA++];
            }
        } else if (tA == tB) {
            /* Same-Tier Branch-Free Direct Carry-Save Fast Path */
            wcs_carry_entry_t new_c[32];
            uint16_t new_cnt = 0U;
            uint16_t prev_cO = cO_cnt;

            if (tA == WCS_TIER_CS8) {
                wcs_hpr_block_cs8_avx2(pA, pB, pO, b, new_c, &new_cnt);
            } else if (tA == WCS_TIER_CS4) {
                wcs_hpr_block_cs4_avx2(pA, pB, pO, b, new_c, &new_cnt);
            } else {
                wcs_hpr_block_cs16_avx2(pA, pB, pO, b, new_c, &new_cnt);
            }

            uint16_t save_iA = iA, save_iB = iB;
            int merged_k = wcs_merge_block_carries(cA, &iA, nA, cB, &iB, nB,
                                                   new_c, new_cnt, b, l1_carries, &cO_cnt);
            if (__builtin_expect(merged_k < 0, 0)) {
                return wcs_hpr_superblock_raw_i64(sbA, sbB, sbOut);
            }

            /* Lemma 3 Rate-Optimal Promotion Check: CS4->CS8 if k > 4; CS8->CS16 if k > 8 */
            if (tA == WCS_TIER_CS4 && merged_k > 4) {
                int32_t rSum[32];
                int32_t rA[32], rB[32];
                wcs_unpack_block_residuals(tA, pA, cA, &save_iA, nA, b, rA);
                wcs_unpack_block_residuals(tB, pB, cB, &save_iB, nB, b, rB);
                cO_cnt = prev_cO;
                uint32_t k8 = 0U;
                for (uint32_t j = 0U; j < 32U; ++j) {
                    rSum[j] = rA[j] + rB[j];
                    if (rSum[j] < -128 || rSum[j] > 127) k8++;
                }
                if ((int)k8 + 4 < merged_k) {
                    /* Promote to CS8 */
                    tbit1 |= (1ULL << b);
                    int8_t *d8 = (int8_t *)pO;
                    for (uint32_t j = 0U; j < 32U; ++j) {
                        int8_t b8 = (int8_t)(rSum[j] & 0xFF);
                        d8[j] = b8;
                        int32_t cy = (rSum[j] - (int32_t)b8) >> 8;
                        if (cy != 0) {
                            l1_carries[cO_cnt].block_lane_idx = (uint16_t)((b << 5) | j);
                            l1_carries[cO_cnt].carry_val      = (int16_t)cy;
                            cO_cnt++;
                        }
                    }
                    pO += 32U; pA += 16U; pB += 16U;
                    continue;
                } else {
                    /* Keep CS4 (re-commit merged carries) */
                    iA = save_iA; iB = save_iB;
                    /* Re-run merge cleanly */
                    uint16_t tmpA = iA, tmpB = iB;
                    /* Actually save_iA/save_iB were advanced by unpack; restore to before unpack */
                    /* Simpler: we already computed rSum, re-pack CS4 directly */
                    for (uint32_t k = 0U; k < 16U; ++k) {
                        int32_t v0 = rSum[2U * k + 0U];
                        int32_t v1 = rSum[2U * k + 1U];
                        uint32_t u0 = (uint32_t)((v0 + 8) & 0x0F);
                        uint32_t u1 = (uint32_t)((v1 + 8) & 0x0F);
                        pO[k] = (uint8_t)(u0 | (u1 << 4));
                        int32_t cy0 = (v0 - ((int32_t)u0 - 8)) >> 4;
                        int32_t cy1 = (v1 - ((int32_t)u1 - 8)) >> 4;
                        if (cy0 != 0) {
                            l1_carries[cO_cnt].block_lane_idx = (uint16_t)((b << 5) | (2U * k));
                            l1_carries[cO_cnt].carry_val      = (int16_t)cy0;
                            cO_cnt++;
                        }
                        if (cy1 != 0) {
                            l1_carries[cO_cnt].block_lane_idx = (uint16_t)((b << 5) | (2U * k + 1U));
                            l1_carries[cO_cnt].carry_val      = (int16_t)cy1;
                            cO_cnt++;
                        }
                    }
                    (void)tmpA; (void)tmpB;
                    tbit0 |= (1ULL << b);
                    pO += 16U; pA += 16U; pB += 16U;
                    continue;
                }
            } else if (tA == WCS_TIER_CS8 && merged_k > 8) {
                int32_t rSum[32], rA[32], rB[32];
                wcs_unpack_block_residuals(tA, pA, cA, &save_iA, nA, b, rA);
                wcs_unpack_block_residuals(tB, pB, cB, &save_iB, nB, b, rB);
                uint32_t k16 = 0U;
                for (uint32_t j = 0U; j < 32U; ++j) {
                    rSum[j] = rA[j] + rB[j];
                    if (rSum[j] < -32768 || rSum[j] > 32767) k16++;
                }
                if ((int)k16 + 8 < merged_k) {
                    /* Promote to CS16 */
                    cO_cnt = prev_cO;
                    tbit0 |= (1ULL << b);
                    tbit1 |= (1ULL << b);
                    int16_t d16[32];
                    for (uint32_t j = 0U; j < 32U; ++j) {
                        int16_t b16 = (int16_t)(rSum[j] & 0xFFFF);
                        d16[j] = b16;
                        int32_t cy = (rSum[j] - (int32_t)b16) >> 16;
                        if (cy != 0) {
                            l1_carries[cO_cnt].block_lane_idx = (uint16_t)((b << 5) | j);
                            l1_carries[cO_cnt].carry_val      = (int16_t)cy;
                            cO_cnt++;
                        }
                    }
                    memcpy(pO, d16, 64U);
                    pO += 64U; pA += 32U; pB += 32U;
                    continue;
                }
            }

            if (tA & 1U) tbit0 |= (1ULL << b);
            if (tA & 2U) tbit1 |= (1ULL << b);
            pO += lenA; pA += lenA; pB += lenB;
        } else {
            /* Mixed-Tier Path (e.g. CS4 + CS8 -> CS8, CS8 + CS16 -> CS16) */
            int32_t rA[32], rB[32], rSum[32];
            wcs_unpack_block_residuals(tA, pA, cA, &iA, nA, b, rA);
            wcs_unpack_block_residuals(tB, pB, cB, &iB, nB, b, rB);
            pA += lenA; pB += lenB;

            uint32_t k8 = 0U, k16 = 0U;
            int32_t max_abs = 0;
            for (uint32_t j = 0U; j < 32U; ++j) {
                int32_t s = rA[j] + rB[j];
                rSum[j] = s;
                int32_t av = (s < 0) ? -s : s;
                if (av > max_abs) max_abs = av;
                if (s < -128 || s > 127) k8++;
                if (s < -32768 || s > 32767) k16++;
            }

            uint32_t out_tier = (k8 > k16 + 8U || max_abs > WCS_CARRY_I16_LIMIT * 256)
                                ? WCS_TIER_CS16 : WCS_TIER_CS8;
            if (out_tier == WCS_TIER_CS8) {
                tbit1 |= (1ULL << b);
                int8_t *d8 = (int8_t *)pO;
                for (uint32_t j = 0U; j < 32U; ++j) {
                    int8_t b8 = (int8_t)(rSum[j] & 0xFF);
                    d8[j] = b8;
                    int32_t cy = (rSum[j] - (int32_t)b8) >> 8;
                    if (cy != 0) {
                        l1_carries[cO_cnt].block_lane_idx = (uint16_t)((b << 5) | j);
                        l1_carries[cO_cnt].carry_val      = (int16_t)cy;
                        cO_cnt++;
                    }
                }
                pO += 32U;
            } else {
                tbit0 |= (1ULL << b);
                tbit1 |= (1ULL << b);
                int16_t d16[32];
                for (uint32_t j = 0U; j < 32U; ++j) {
                    int16_t b16 = (int16_t)(rSum[j] & 0xFFFF);
                    d16[j] = b16;
                    int32_t cy = (rSum[j] - (int32_t)b16) >> 16;
                    if (cy != 0) {
                        if (cy < -WCS_CARRY_I16_LIMIT || cy > WCS_CARRY_I16_LIMIT) {
                            return wcs_hpr_superblock_raw_i64(sbA, sbB, sbOut);
                        }
                        l1_carries[cO_cnt].block_lane_idx = (uint16_t)((b << 5) | j);
                        l1_carries[cO_cnt].carry_val      = (int16_t)cy;
                        cO_cnt++;
                    }
                }
                memcpy(pO, d16, 64U);
                pO += 64U;
            }
        }
    }

    hdrO->tier_bit0   = tbit0;
    hdrO->tier_bit1   = tbit1;
    hdrO->dense_bytes = (uint32_t)(pO - (sbOut + sizeof(wcs_superblock_hdr_t)));
    hdrO->carry_count = cO_cnt;
    hdrO->flags       = WCS_SB_FLAG_NONE;

    if (cO_cnt > 0U) {
        size_t cbytes = (size_t)cO_cnt * sizeof(wcs_carry_entry_t);
        memcpy(pO, l1_carries, cbytes);
        pO += cbytes;
    }
    return (size_t)(pO - sbOut);
}

size_t wcs_hpr_stream_avx2(
    const uint8_t * __restrict__ streamA,
    const uint8_t * __restrict__ streamB,
    uint8_t       * __restrict__ streamOut,
    uint32_t       num_sbs)
{
    const uint8_t *pA = streamA;
    const uint8_t *pB = streamB;
    uint8_t       *pO = streamOut;

    for (uint32_t s = 0U; s < num_sbs; ++s) {
        size_t bA = 0U, bB = 0U;
        size_t bO = wcs_hpr_superblock_avx2(pA, pB, pO, &bA, &bB);
        pA += bA;
        pB += bB;
        pO += bO;
    }
    return (size_t)(pO - streamOut);
}

/* =========================================================================
 * Algorithm 3: Single-Pass AVX2 Hillis-Steele Prefix-Sum DPR + NT Store
 * ========================================================================= */
void wcs_dpr_superblock_avx2(
    const uint8_t * __restrict__ src_sb,
    float         * __restrict__ dst_tile,
    double delta,
    int    use_nt_store)
{
    const wcs_superblock_hdr_t *hdr = (const wcs_superblock_hdr_t *)src_sb;
    const uint8_t *dense_ptr = src_sb + sizeof(wcs_superblock_hdr_t);

    /* Alignment check for _mm256_stream_ps (requires 32-byte alignment) */
    const int do_nt = use_nt_store && ((((uintptr_t)dst_tile) & 31U) == 0U);

    if (__builtin_expect(hdr->flags & WCS_SB_FLAG_RAW_I64, 0)) {
        const int64_t *raw = (const int64_t *)dense_ptr;
        for (uint32_t i = 0U; i < WCS_SB_ELEMS; ++i) {
            dst_tile[i] = (float)((double)raw[i] * delta);
        }
        return;
    }

    const wcs_carry_entry_t *carries = (const wcs_carry_entry_t *)(dense_ptr + hdr->dense_bytes);
    uint16_t c_idx = 0U, c_cnt = hdr->carry_count;

    const __m256 v_delta = _mm256_set1_ps((float)delta);
    const __m256 v_base  = _mm256_set1_ps((float)((double)hdr->anchor_outlier * delta));
    int32_t q_rel = 0;

    for (uint32_t b = 0U; b < WCS_SB_BLOCKS; ++b) {
        uint32_t tier = wcs_get_tier(hdr->tier_bit0, hdr->tier_bit1, b);
        float *out_b = dst_tile + (b << 5);

        if (tier == WCS_TIER_ZERO) {
            __m256 v_const = _mm256_fmadd_ps(_mm256_set1_ps((float)q_rel), v_delta, v_base);
            if (do_nt) {
                _mm256_stream_ps(out_b +  0, v_const);
                _mm256_stream_ps(out_b +  8, v_const);
                _mm256_stream_ps(out_b + 16, v_const);
                _mm256_stream_ps(out_b + 24, v_const);
            } else {
                _mm256_storeu_ps(out_b +  0, v_const);
                _mm256_storeu_ps(out_b +  8, v_const);
                _mm256_storeu_ps(out_b + 16, v_const);
                _mm256_storeu_ps(out_b + 24, v_const);
            }
            continue;
        }

        int32_t r_int[32] __attribute__((aligned(32)));
        if (tier == WCS_TIER_CS4) {
            __m128i p128 = _mm_loadu_si128((const __m128i *)dense_ptr);
            __m128i m0f  = _mm_set1_epi8(0x0F);
            __m128i bias = _mm_set1_epi8(8);
            __m128i lo   = _mm_sub_epi8(_mm_and_si128(p128, m0f), bias);
            __m128i hi   = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(p128, 4), m0f), bias);
            /* Interleave even (lo) and odd (hi) nibbles into 32 signed bytes */
            __m128i b0_15  = _mm_unpacklo_epi8(lo, hi);
            __m128i b16_31 = _mm_unpackhi_epi8(lo, hi);
            _mm256_store_si256((__m256i *)(r_int +  0), _mm256_cvtepi8_epi32(b0_15));
            _mm256_store_si256((__m256i *)(r_int +  8), _mm256_cvtepi8_epi32(_mm_srli_si128(b0_15, 8)));
            _mm256_store_si256((__m256i *)(r_int + 16), _mm256_cvtepi8_epi32(b16_31));
            _mm256_store_si256((__m256i *)(r_int + 24), _mm256_cvtepi8_epi32(_mm_srli_si128(b16_31, 8)));
            dense_ptr += 16U;

            while (c_idx < c_cnt && (uint32_t)(carries[c_idx].block_lane_idx >> 5) == b) {
                r_int[carries[c_idx].block_lane_idx & 31U] += ((int32_t)carries[c_idx].carry_val) << 4;
                c_idx++;
            }
        } else if (tier == WCS_TIER_CS8) {
            _mm256_store_si256((__m256i *)(r_int +  0), _mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(dense_ptr +  0))));
            _mm256_store_si256((__m256i *)(r_int +  8), _mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(dense_ptr +  8))));
            _mm256_store_si256((__m256i *)(r_int + 16), _mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(dense_ptr + 16))));
            _mm256_store_si256((__m256i *)(r_int + 24), _mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(dense_ptr + 24))));
            dense_ptr += 32U;

            while (c_idx < c_cnt && (uint32_t)(carries[c_idx].block_lane_idx >> 5) == b) {
                r_int[carries[c_idx].block_lane_idx & 31U] += ((int32_t)carries[c_idx].carry_val) << 8;
                c_idx++;
            }
        } else { /* WCS_TIER_CS16 */
            _mm256_store_si256((__m256i *)(r_int +  0), _mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i *)(dense_ptr +  0))));
            _mm256_store_si256((__m256i *)(r_int +  8), _mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i *)(dense_ptr + 16))));
            _mm256_store_si256((__m256i *)(r_int + 16), _mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i *)(dense_ptr + 32))));
            _mm256_store_si256((__m256i *)(r_int + 24), _mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i *)(dense_ptr + 48))));
            dense_ptr += 64U;

            while (c_idx < c_cnt && (uint32_t)(carries[c_idx].block_lane_idx >> 5) == b) {
                r_int[carries[c_idx].block_lane_idx & 31U] += ((int32_t)carries[c_idx].carry_val) << 16;
                c_idx++;
            }
        }

        __m256i s0 = _mm256_add_epi32(wcs_avx2_scan8_epi32(_mm256_load_si256((const __m256i *)(r_int +  0))), _mm256_set1_epi32(q_rel));
        __m256i s1 = _mm256_add_epi32(wcs_avx2_scan8_epi32(_mm256_load_si256((const __m256i *)(r_int +  8))), _mm256_set1_epi32(_mm256_extract_epi32(s0, 7)));
        __m256i s2 = _mm256_add_epi32(wcs_avx2_scan8_epi32(_mm256_load_si256((const __m256i *)(r_int + 16))), _mm256_set1_epi32(_mm256_extract_epi32(s1, 7)));
        __m256i s3 = _mm256_add_epi32(wcs_avx2_scan8_epi32(_mm256_load_si256((const __m256i *)(r_int + 24))), _mm256_set1_epi32(_mm256_extract_epi32(s2, 7)));
        q_rel = _mm256_extract_epi32(s3, 7);

        __m256 f0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s0), v_delta, v_base);
        __m256 f1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s1), v_delta, v_base);
        __m256 f2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s2), v_delta, v_base);
        __m256 f3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s3), v_delta, v_base);

        if (do_nt) {
            _mm256_stream_ps(out_b +  0, f0);
            _mm256_stream_ps(out_b +  8, f1);
            _mm256_stream_ps(out_b + 16, f2);
            _mm256_stream_ps(out_b + 24, f3);
        } else {
            _mm256_storeu_ps(out_b +  0, f0);
            _mm256_storeu_ps(out_b +  8, f1);
            _mm256_storeu_ps(out_b + 16, f2);
            _mm256_storeu_ps(out_b + 24, f3);
        }
    }
}
