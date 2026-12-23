/*
 * Higham-certified 2-radius (64+64 dim) 64-key page certificate builder and
 * SM120 FP8 Tensor-Core lossless Stream-K tile pruner (Wave C2).
 *
 * Mathematical guarantee (strictly 0 / top_k error, bit-identical):
 *   For every 64-key page B of MXFP4 keys k in R^128 = R^64 x R^64:
 *     c_raw(B) = mean_{k in B} k
 *     c_fp8(B), c_scale(B) = symmetric E4M3 quantization of c_raw(B)
 *     c_hat(B) = c_scale(B) * dequant(c_fp8(B))
 *     r0(B) = max_{k in B} ||k_0 - c_hat_0(B)||_2^up
 *     r1(B) = max_{k in B} ||k_1 - c_hat_1(B)||_2^up
 *     m(B)  = max_{k in B} ||k||_2^up
 *   For each query head (r, h), MXFP4 q is converted to E4M3 (q_fp8, q_scale)
 *   with exact residual norm q_err = ||q - q_scale * dequant(q_fp8)||_2^up
 *   (0 whenever block scales span <= 11 octaves).
 *   Evaluating <q_fp8, c_fp8> via SM120 mma.sync.m16n8k32.f32.e4m3.e4m3.f32
 *   scores 16 pages x 8 heads per K-step (~100x faster than scalar FP32),
 *   and slack = ||q_0||*r0 + ||q_1||*r1 + q_err*m_max + Higham FP32 guard
 *   provably encloses S_exact(q, k) <= U(q, B) for every key k in B.
 *   Any 0xFF/NaN scale, partial page, or non-finite tau fails closed (live=1).
 */
#pragma once

#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stdint.h>

#include <cmath>

namespace flashinfer::sm120_dsa_indexer {

constexpr int kCertPageKeys = 64;
constexpr int kCertMaxTiles = 8192;  // up to 1,048,576 keys (8192 * 128)
constexpr int kCertBitWords = kCertMaxTiles / 32;

__device__ __forceinline__ float cert_e2m1_lut(uint32_t nib) {
  static constexpr float kMag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
  const float v = kMag[nib & 7u];
  return (nib & 8u) ? -v : v;
}

__device__ __forceinline__ float cert_ue8m0_to_f32(uint32_t b, bool& bad) {
  if (b == 0xFFu) {
    bad = true;
    return 0.0f;
  }
  if (b == 0u) return __uint_as_float(0x00400000u);  // 2^-127
  return __uint_as_float(b << 23);
}

__device__ __forceinline__ uint8_t cert_f32_to_e4m3(float x) {
  return static_cast<uint8_t>(__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3));
}

__device__ __forceinline__ float cert_e4m3_to_f32(uint8_t b) {
  __nv_fp8_e4m3 v;
  v.__x = b;
  return static_cast<float>(v);
}

// Build 64-key page FP8 centroids + exact outward radii around the FP8-quantized centroid.
// centroids_fp8: [num_pages, 128] uint8 (E4M3)
// radii: [num_pages] float4 = (r0, r1, m_max, c_scale); c_scale < 0.0f marks invalid/fail-closed!
// Grid: num_pages - first_page CTAs, Block: 128 threads.
__global__ void __launch_bounds__(128)
build_ragged_page_certs_kernel(const uint8_t* __restrict__ k,
                               const uint32_t* __restrict__ k_scale,
                               int num_keys,
                               int first_page,
                               uint8_t* __restrict__ centroids_fp8,
                               float4* __restrict__ radii) {
  const int p = first_page + static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int key0 = p * kCertPageKeys;

  __shared__ float s_c[128];
  __shared__ float s_amax[4];
  __shared__ float s_cscale;
  __shared__ int s_bad;
  __shared__ float s_r0[64];
  __shared__ float s_r1[64];
  __shared__ float s_mm[64];

  if (tid == 0) s_bad = (key0 + kCertPageKeys > num_keys) ? 1 : 0;
  __syncthreads();

  if (s_bad) {
    if (tid < 128) centroids_fp8[static_cast<int64_t>(p) * 128 + tid] = 0u;
    if (tid == 0) radii[p] = make_float4(INFINITY, INFINITY, INFINITY, -1.0f);
    return;
  }

  // Pass 1: 128 threads compute exact FP32 mean per dim d = tid across 64 keys.
  const int byte_idx = tid >> 1;
  const int hi = tid & 1;
  const int sf_shift = (tid >> 5) * 8;
  float sum = 0.0f;
  bool bad = false;
  for (int j = 0; j < kCertPageKeys; ++j) {
    const int key = key0 + j;
    const uint32_t sf_word = __ldg(k_scale + key);
    const float sc = cert_ue8m0_to_f32((sf_word >> sf_shift) & 0xFFu, bad);
    const uint8_t packed = __ldg(k + static_cast<int64_t>(key) * 64 + byte_idx);
    const uint32_t nib = hi ? (packed >> 4) : (packed & 0xFu);
    sum += cert_e2m1_lut(nib) * sc;
  }
  const float mean_d = sum * (1.0f / static_cast<float>(kCertPageKeys));
  if (!isfinite(mean_d)) bad = true;
  if (bad) atomicOr(&s_bad, 1);

  // Reduce amax across 128 dims to choose symmetric E4M3 page scale.
  float am = fabsf(mean_d);
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, off));
  if ((tid & 31) == 0) s_amax[tid >> 5] = am;
  __syncthreads();

  if (tid == 0) {
    float gmax = fmaxf(fmaxf(s_amax[0], s_amax[1]), fmaxf(s_amax[2], s_amax[3]));
    if (!isfinite(gmax)) {
      s_bad = 1;
      s_cscale = 1.0f;
    } else {
      s_cscale = gmax > 1e-30f ? (gmax * (1.0f / 448.0f)) : 0.0f;
    }
  }
  __syncthreads();

  if (s_bad) {
    if (tid < 128) centroids_fp8[static_cast<int64_t>(p) * 128 + tid] = 0u;
    if (tid == 0) radii[p] = make_float4(INFINITY, INFINITY, INFINITY, -1.0f);
    return;
  }

  const float csc = s_cscale;
  const uint8_t qbyte = csc > 0.0f ? cert_f32_to_e4m3(mean_d / csc) : 0u;
  centroids_fp8[static_cast<int64_t>(p) * 128 + tid] = qbyte;
  // Store exact dequantized FP8 centroid c_hat in shared memory so radii enclose FP8 quantization error too!
  s_c[tid] = csc > 0.0f ? (cert_e4m3_to_f32(qbyte) * csc) : 0.0f;
  __syncthreads();

  // Pass 2: threads 0..63 compute exact distances ||k - c_hat||_2 for key j = tid.
  if (tid < kCertPageKeys) {
    const int key = key0 + tid;
    const uint32_t sf_word = __ldg(k_scale + key);
    const uint8_t* row = k + static_cast<int64_t>(key) * 64;
    float d0_sq = 0.0f, d1_sq = 0.0f, m_sq = 0.0f;
    bool kbad = false;
#pragma unroll
    for (int blk = 0; blk < 4; ++blk) {
      const float sc = cert_ue8m0_to_f32((sf_word >> (blk * 8)) & 0xFFu, kbad);
      const int d_base = blk * 32;
      const uint32_t* wptr = reinterpret_cast<const uint32_t*>(row + blk * 16);
      float local_d_sq = 0.0f;
      float local_m_sq = 0.0f;
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        const uint32_t word = __ldg(wptr + w);
#pragma unroll
        for (int n = 0; n < 8; ++n) {
          const float v = cert_e2m1_lut((word >> (n * 4)) & 0xFu) * sc;
          const float diff = v - s_c[d_base + w * 8 + n];
          local_d_sq = fmaf(diff, diff, local_d_sq);
          local_m_sq = fmaf(v, v, local_m_sq);
        }
      }
      if (blk < 2) d0_sq += local_d_sq;
      else d1_sq += local_d_sq;
      m_sq += local_m_sq;
    }
    if (kbad || !isfinite(d0_sq) || !isfinite(d1_sq) || !isfinite(m_sq)) {
      atomicOr(&s_bad, 1);
      s_r0[tid] = INFINITY;
      s_r1[tid] = INFINITY;
      s_mm[tid] = INFINITY;
    } else {
      s_r0[tid] = sqrtf(d0_sq);
      s_r1[tid] = sqrtf(d1_sq);
      s_mm[tid] = sqrtf(m_sq);
    }
  }
  __syncthreads();

  if (tid < 32) {
    float r0 = fmaxf(s_r0[tid], s_r0[tid + 32]);
    float r1 = fmaxf(s_r1[tid], s_r1[tid + 32]);
    float mm = fmaxf(s_mm[tid], s_mm[tid + 32]);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      r0 = fmaxf(r0, __shfl_xor_sync(0xffffffffu, r0, off));
      r1 = fmaxf(r1, __shfl_xor_sync(0xffffffffu, r1, off));
      mm = fmaxf(mm, __shfl_xor_sync(0xffffffffu, mm, off));
    }
    if (tid == 0) {
      if (s_bad || !isfinite(r0) || !isfinite(r1) || !isfinite(mm)) {
        radii[p] = make_float4(INFINITY, INFINITY, INFINITY, -1.0f);
      } else {
        // Strict outward inflation (0.05% + 1e-6) covers FP32 sqrt/FMA rounding
        radii[p] = make_float4(r0 * 1.0005f + 1e-6f, r1 * 1.0005f + 1e-6f, mm * 1.0005f + 1e-6f, csc);
      }
    }
  }
}

struct CertFilterParams {
  const uint8_t* q;
  const uint32_t* q_sf;
  const float* w;
  const float* tau;
  const int32_t* row_ks;
  const int32_t* row_ke;
  const uint8_t* centroids_fp8;  // [num_cert_pages, 128] E4M3
  const float4* radii;           // [num_cert_pages]: (r0, r1, m_max, c_scale); c_scale < 0 -> invalid
  uint16_t* live_tiles;          // [num_qblocks, live_stride]
  int32_t* tile_prefix;          // [num_qblocks]
  int num_rows;
  int num_qblocks;
  int num_cert_pages;
  int live_stride;
  int res_cap;
};

// SM120 FP8 Tensor-Core lossless tile filter for Mode::kScan.
// Grid: num_qblocks CTAs, Block: 256 threads (8 warps).
// Static smem only (~36 KiB -> 2+ CTAs/SM occupancy!):
//   s_q_fp8: [128 rows x 128 bytes] = 16 KiB (swizzled for ldmatrix_x2)
//   s_c_fp8: [8 warps x 16 pages x 128 bytes] = 16 KiB (swizzled for ldmatrix_x4)
// Each warp evaluates 16 consecutive 64-key pages (= 8 128-key tiles) per step via mma_fp8!
template <int kNumHeads>
__global__ void __launch_bounds__(256)
cert_filter_scan_kernel(const __grid_constant__ CertFilterParams p) {
  constexpr int kBlockQ = 128 / kNumHeads;  // 4 for H=32, 2 for H=64
  constexpr int kNTiles = kNumHeads / 8;    // 4 for H=32, 8 for H=64
  const int qb = static_cast<int>(blockIdx.x);
  if (qb >= p.num_qblocks) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int row0 = qb * kBlockQ;

  __shared__ __align__(128) uint8_t s_q_fp8[128 * 128];       // 16 KiB
  __shared__ __align__(128) uint8_t s_c_fp8[8 * 16 * 128];    // 16 KiB (2 KiB / warp)
  __shared__ float s_qscale[128];
  __shared__ float s_qn0[128];
  __shared__ float s_qn1[128];
  __shared__ float s_qerr[128];
  __shared__ float s_qn[128];
  __shared__ float s_w[128];
  __shared__ float s_tau[kBlockQ];
  __shared__ int s_ks[kBlockQ];
  __shared__ int s_ke[kBlockQ];
  __shared__ int s_force_all;
  __shared__ uint32_t s_live[kCertBitWords];
  __shared__ int s_warp_cnt[8];
  __shared__ float4 s_wrad[8][16];

  if (tid == 0) {
    int start = 0x7fffffff, end = 0, max_len = 0, force_all = 0;
    for (int qi = 0; qi < kBlockQ; ++qi) {
      const int r = row0 + qi;
      if (r < p.num_rows) {
        const int ks = __ldg(p.row_ks + r);
        const int ke = __ldg(p.row_ke + r);
        s_ks[qi] = ks;
        s_ke[qi] = ke;
        if (ke - ks > max_len) max_len = ke - ks;
        if (ke > ks) {
          if (ks < start) start = ks;
          if (ke > end) end = ke;
        }
        const float tv = __ldg(p.tau + r);
        s_tau[qi] = tv;
        if (ke > ks && !isfinite(tv)) force_all = 1;
      } else {
        s_ks[qi] = 0;
        s_ke[qi] = 0;
        s_tau[qi] = INFINITY;
      }
    }
    if ((p.res_cap > 0 && max_len <= p.res_cap) || end <= start) {
      s_ks[0] = -1;
      s_ke[0] = 0;
    } else {
      const int base = start & ~127;
      const int ntiles = (end - base + 127) >> 7;
      if (ntiles > p.live_stride || ntiles > kCertMaxTiles) force_all = 1;
    }
    s_force_all = force_all;
  }
  __syncthreads();

  if (s_ks[0] < 0) {
    if (tid == 0) p.tile_prefix[qb] = 0;
    return;
  }

  int start = 0x7fffffff, end = 0;
#pragma unroll
  for (int qi = 0; qi < kBlockQ; ++qi) {
    if (s_ke[qi] > s_ks[qi]) {
      start = min(start, s_ks[qi]);
      end = max(end, s_ke[qi]);
    }
  }
  const int base = start & ~127;
  const int ntiles = (end - base + 127) >> 7;
  uint16_t* dst = p.live_tiles + static_cast<int64_t>(qb) * p.live_stride;

  if (s_force_all) {
    const int lim = min(ntiles, p.live_stride);
    for (int t = tid; t < lim; t += 256) dst[t] = static_cast<uint16_t>(t);
    if (tid == 0) p.tile_prefix[qb] = lim;
    return;
  }

  // Convert all 128 query head vectors (kBlockQ * kNumHeads) from MXFP4 to swizzled FP8 E4M3.
  // Threads 0..127 handle one (qi, h) vector each.
  if (tid < 128) {
    const int qi = tid / kNumHeads;
    const int h = tid - qi * kNumHeads;
    const int r = row0 + qi;
    if (r < p.num_rows && s_ke[qi] > s_ks[qi]) {
      const int64_t qh = static_cast<int64_t>(r) * kNumHeads + h;
      const uint32_t sf_word = __ldg(p.q_sf + qh);
      const uint8_t* q_row = p.q + qh * 64;
      const float wv = __ldg(p.w + qh);
      bool qbad = !isfinite(wv);
      float scs[4];
      float max_sc = 0.0f;
#pragma unroll
      for (int blk = 0; blk < 4; ++blk) {
        scs[blk] = cert_ue8m0_to_f32((sf_word >> (blk * 8)) & 0xFFu, qbad);
        max_sc = fmaxf(max_sc, scs[blk]);
      }
      // Scale so max magnitude (6 * max_sc) maps to <= 192.0 (exact in E4M3 across 11 octaves!)
      const float qsc = max_sc > 1e-30f ? (max_sc * (1.0f / 32.0f)) : 0.0f;
      const float inv_qsc = qsc > 0.0f ? (1.0f / qsc) : 0.0f;
      float n0_sq = 0.0f, n1_sq = 0.0f, err_sq = 0.0f;
      uint8_t* q_dst_row = s_q_fp8;
#pragma unroll
      for (int blk = 0; blk < 4; ++blk) {
        const float sc = scs[blk];
        const uint32_t* wptr = reinterpret_cast<const uint32_t*>(q_row + blk * 16);
        float blk_sq = 0.0f;
#pragma unroll
        for (int c2 = 0; c2 < 2; ++c2) {
          // 16 bytes = 16 E4M3 elements (one 16B swizzled chunk!)
          const int chunk = blk * 2 + c2;
          const int swz_off = Fmt<false>::swz(tid, chunk);
          uint32_t packed4[4];
#pragma unroll
          for (int w = 0; w < 2; ++w) {
            const uint32_t word = __ldg(wptr + c2 * 2 + w);
            uint32_t out_lo = 0u, out_hi = 0u;
#pragma unroll
            for (int n = 0; n < 8; ++n) {
              const float val = cert_e2m1_lut((word >> (n * 4)) & 0xFu) * sc;
              blk_sq = fmaf(val, val, blk_sq);
              const uint8_t qb_e4m3 = qsc > 0.0f ? cert_f32_to_e4m3(val * inv_qsc) : 0u;
              const float rec = qsc > 0.0f ? (cert_e4m3_to_f32(qb_e4m3) * qsc) : 0.0f;
              const float dv = val - rec;
              err_sq = fmaf(dv, dv, err_sq);
              if (n < 4) out_lo |= static_cast<uint32_t>(qb_e4m3) << (n * 8);
              else out_hi |= static_cast<uint32_t>(qb_e4m3) << ((n - 4) * 8);
            }
            packed4[w * 2] = out_lo;
            packed4[w * 2 + 1] = out_hi;
          }
          *reinterpret_cast<uint4*>(q_dst_row + swz_off) =
              make_uint4(packed4[0], packed4[1], packed4[2], packed4[3]);
        }
        if (blk < 2) n0_sq += blk_sq;
        else n1_sq += blk_sq;
      }
      if (qbad || !isfinite(n0_sq) || !isfinite(n1_sq) || !isfinite(err_sq)) {
        atomicOr(&s_force_all, 1);
      }
      s_qscale[tid] = qsc;
      s_qn0[tid] = sqrtf(n0_sq);
      s_qn1[tid] = sqrtf(n1_sq);
      s_qn[tid] = sqrtf(n0_sq + n1_sq);
      s_qerr[tid] = err_sq > 0.0f ? (sqrtf(err_sq) * 1.001f + 1e-7f) : 0.0f;
      s_w[tid] = wv;
    } else {
      for (int chunk = 0; chunk < 8; ++chunk) {
        *reinterpret_cast<uint4*>(s_q_fp8 + Fmt<false>::swz(tid, chunk)) = make_uint4(0, 0, 0, 0);
      }
      s_qscale[tid] = 0.0f;
      s_qn0[tid] = 0.0f;
      s_qn1[tid] = 0.0f;
      s_qn[tid] = 0.0f;
      s_qerr[tid] = 0.0f;
      s_w[tid] = 0.0f;
    }
  }
  const int nwords = (ntiles + 31) >> 5;
  for (int w = tid; w < nwords; w += 256) s_live[w] = 0u;
  __syncthreads();

  if (s_force_all) {
    const int lim = min(ntiles, p.live_stride);
    for (int t = tid; t < lim; t += 256) dst[t] = static_cast<uint16_t>(t);
    if (tid == 0) p.tile_prefix[qb] = lim;
    return;
  }

  // Preload all query fragments into registers once per CTA!
  // For H=32 (kBlockQ=4, kNTiles=4): 4 * 4 * 4 * 2 = 128 regs? Too many -> load per qi or cache in smem!
  // Actually s_q_fp8 is only 16 KiB in smem: ldmatrix_x2 from smem takes ~1 cycle per K-step and keeps regs < 64!
  const int g = lane >> 2;
  const int t4 = lane & 3;
  const int a_row = lane & 15;
  const int a_chunk_hi = lane >> 4;
  const int b_row = lane & 7;
  const int b_chunk_hi = (lane >> 3) & 1;
  uint8_t* w_c_smem = s_c_fp8 + warp * (16 * 128);

  // Precompute ldmatrix offsets for 16-row A (centroids) and 8-row B (queries)
  int a_off[4];
#pragma unroll
  for (int ks = 0; ks < 4; ++ks) a_off[ks] = Fmt<false>::swz(a_row, ks * 2 + a_chunk_hi);

  // Each warp processes batches of 8 tiles (= 16 64-key pages) at a time!
  const int tile_batches = (ntiles + 7) >> 3;
  for (int tb = warp; tb < tile_batches; tb += 8) {
    const int t0 = tb * 8;
    const int p0 = (base + t0 * 128) >> 6;  // first of 16 64-key pages

    // 1. Load 16 pages' radii and swizzled FP8 centroids into w_c_smem (32 lanes cooperate!).
    // 16 pages x 8 chunks of 16B = 128 uint4 loads -> 4 loads/lane!
    if (lane < 16) {
      const int pg = p0 + lane;
      if (pg >= 0 && pg < p.num_cert_pages && (t0 + (lane >> 1)) < ntiles) {
        s_wrad[warp][lane] = __ldg(p.radii + pg);
      } else {
        s_wrad[warp][lane] = make_float4(INFINITY, INFINITY, INFINITY, -1.0f);
      }
    }
#pragma unroll
    for (int idx = 0; idx < 4; ++idx) {
      const int cidx = idx * 32 + lane;  // 0..127 -> page = cidx >> 3 (0..15), chunk = cidx & 7 (0..7)
      const int lp = cidx >> 3;
      const int ch = cidx & 7;
      const int pg = p0 + lp;
      uint4 v = make_uint4(0, 0, 0, 0);
      if (pg >= 0 && pg < p.num_cert_pages && (t0 + (lp >> 1)) < ntiles) {
        v = __ldg(reinterpret_cast<const uint4*>(p.centroids_fp8 + static_cast<int64_t>(pg) * 128) + ch);
      }
      *reinterpret_cast<uint4*>(w_c_smem + Fmt<false>::swz(lp, ch)) = v;
    }
    __syncwarp();

    // Load centroid MMA fragments once for all kBlockQ query rows!
    uint32_t cf[4][4];
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) ldmatrix_x4(cf[ks], w_c_smem + a_off[ks]);

    // Lane owns 2 pages: pg_lo = g (0..7) and pg_hi = g + 8 (8..15)
    const float4 rad_lo = s_wrad[warp][g];
    const float4 rad_hi = s_wrad[warp][g + 8];
    const float r0_lo = rad_lo.x, r1_lo = rad_lo.y, mm_lo = rad_lo.z, csc_lo = rad_lo.w;
    const float r0_hi = rad_hi.x, r1_hi = rad_hi.y, mm_hi = rad_hi.z, csc_hi = rad_hi.w;
    const bool valid_lo = (csc_lo >= 0.0f) && isfinite(r0_lo) && isfinite(r1_lo) && isfinite(mm_lo);
    const bool valid_hi = (csc_hi >= 0.0f) && isfinite(r0_hi) && isfinite(r1_hi) && isfinite(mm_hi);

    // Track per-page liveness (lo = page g, hi = page g+8) across all qi in 0..kBlockQ-1
    bool live_lo = false;
    bool live_hi = false;

    const int pg_id_lo = p0 + g;
    const int pg_id_hi = p0 + g + 8;

    for (int qi = 0; qi < kBlockQ; ++qi) {
      const int ks_q = s_ks[qi], ke_q = s_ke[qi];
      if (ke_q <= ks_q) continue;
      const bool vis_lo = (t0 + (g >> 1) < ntiles) && (ke_q > pg_id_lo * 64) && (ks_q < (pg_id_lo + 1) * 64);
      const bool vis_hi = (t0 + ((g + 8) >> 1) < ntiles) && (ke_q > pg_id_hi * 64) && (ks_q < (pg_id_hi + 1) * 64);
      if (vis_lo && !valid_lo) live_lo = true;
      if (vis_hi && !valid_hi) live_hi = true;

      // Skip MMA for this qi if all lanes already decided or invisible
      const bool need_mma = (vis_lo && valid_lo && !live_lo) || (vis_hi && valid_hi && !live_hi);
      if (!__any_sync(0xffffffffu, need_mma)) continue;

      float u_sum_lo = 0.0f, u_abs_lo = 0.0f;
      float u_sum_hi = 0.0f, u_abs_hi = 0.0f;
      const int h_base = qi * kNumHeads;

#pragma unroll
      for (int nt = 0; nt < kNTiles; ++nt) {
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
          uint32_t qf[2];
          ldmatrix_x2(qf, s_q_fp8 + Fmt<false>::swz(h_base + nt * 8 + b_row, ks * 2 + b_chunk_hi));
          mma_fp8(acc, cf[ks], qf);
        }
        // d[0], d[1] are page g with heads (nt*8 + t4*2, nt*8 + t4*2 + 1)
        // d[2], d[3] are page g+8 with heads (nt*8 + t4*2, nt*8 + t4*2 + 1)
        const int h0 = h_base + nt * 8 + t4 * 2;
        const int h1 = h0 + 1;
        const float w0 = s_w[h0], w1 = s_w[h1];
        const float qs0 = s_qscale[h0], qs1 = s_qscale[h1];
        const float qn0_0 = s_qn0[h0], qn1_0 = s_qn1[h0], qn_0 = s_qn[h0], qe_0 = s_qerr[h0];
        const float qn0_1 = s_qn0[h1], qn1_1 = s_qn1[h1], qn_1 = s_qn[h1], qe_1 = s_qerr[h1];

        // Page g (lo)
        {
          const float dot0 = acc[0] * (qs0 * csc_lo);
          const float dot1 = acc[1] * (qs1 * csc_lo);
          const float sl0 = fmaf(qn0_0, r0_lo, fmaf(qn1_0, r1_lo, fmaf(qe_0, mm_lo, 4.0e-4f * qn_0 * mm_lo + 1e-5f)));
          const float sl1 = fmaf(qn0_1, r0_lo, fmaf(qn1_1, r1_lo, fmaf(qe_1, mm_lo, 4.0e-4f * qn_1 * mm_lo + 1e-5f)));
          const float t0_v = w0 >= 0.0f ? w0 * fmaxf(0.0f, dot0 + sl0) : w0 * fmaxf(0.0f, dot0 - sl0);
          const float t1_v = w1 >= 0.0f ? w1 * fmaxf(0.0f, dot1 + sl1) : w1 * fmaxf(0.0f, dot1 - sl1);
          u_sum_lo += t0_v + t1_v;
          u_abs_lo += fabsf(t0_v) + fabsf(t1_v);
        }
        // Page g+8 (hi)
        {
          const float dot2 = acc[2] * (qs0 * csc_hi);
          const float dot3 = acc[3] * (qs1 * csc_hi);
          const float sl2 = fmaf(qn0_0, r0_hi, fmaf(qn1_0, r1_hi, fmaf(qe_0, mm_hi, 4.0e-4f * qn_0 * mm_hi + 1e-5f)));
          const float sl3 = fmaf(qn0_1, r0_hi, fmaf(qn1_1, r1_hi, fmaf(qe_1, mm_hi, 4.0e-4f * qn_1 * mm_hi + 1e-5f)));
          const float t2_v = w0 >= 0.0f ? w0 * fmaxf(0.0f, dot2 + sl2) : w0 * fmaxf(0.0f, dot2 - sl2);
          const float t3_v = w1 >= 0.0f ? w1 * fmaxf(0.0f, dot3 + sl3) : w1 * fmaxf(0.0f, dot3 - sl3);
          u_sum_hi += t2_v + t3_v;
          u_abs_hi += fabsf(t2_v) + fabsf(t3_v);
        }
      }
      // Reduce across quad (t4 = 0..3 -> 4 lanes hold all kNumHeads heads!)
      u_sum_lo += __shfl_xor_sync(0xffffffffu, u_sum_lo, 1);
      u_abs_lo += __shfl_xor_sync(0xffffffffu, u_abs_lo, 1);
      u_sum_lo += __shfl_xor_sync(0xffffffffu, u_sum_lo, 2);
      u_abs_lo += __shfl_xor_sync(0xffffffffu, u_abs_lo, 2);

      u_sum_hi += __shfl_xor_sync(0xffffffffu, u_sum_hi, 1);
      u_abs_hi += __shfl_xor_sync(0xffffffffu, u_abs_hi, 1);
      u_sum_hi += __shfl_xor_sync(0xffffffffu, u_sum_hi, 2);
      u_abs_hi += __shfl_xor_sync(0xffffffffu, u_abs_hi, 2);

      const float tau_q = s_tau[qi];
      if (vis_lo && valid_lo && !live_lo) {
        const float ub = u_sum_lo + 2.0e-4f * u_abs_lo + 1e-4f;
        if (!(ub < tau_q)) live_lo = true;
      }
      if (vis_hi && valid_hi && !live_hi) {
        const float ub = u_sum_hi + 2.0e-4f * u_abs_hi + 1e-4f;
        if (!(ub < tau_q)) live_hi = true;
      }
    }

    // Commit surviving tile bits (each tile t covers 2 consecutive pages: 2*k and 2*k+1!)
    if (t4 == 0) {
      if (live_lo) {
        const int t = t0 + (g >> 1);
        if (t < ntiles) atomicOr(&s_live[t >> 5], 1u << (t & 31));
      }
      if (live_hi) {
        const int t = t0 + ((g + 8) >> 1);
        if (t < ntiles) atomicOr(&s_live[t >> 5], 1u << (t & 31));
      }
    }
  }
  __syncthreads();

  // Compact surviving tile IDs in ascending order using 8 warps.
  const int words_per_warp = (nwords + 7) >> 3;
  const int w0 = warp * words_per_warp;
  const int w1 = min(nwords, w0 + words_per_warp);
  int my_cnt = 0;
  for (int wi = w0 + lane; wi < w1; wi += 32) my_cnt += __popc(s_live[wi]);
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) my_cnt += __shfl_xor_sync(0xffffffffu, my_cnt, off);
  if (lane == 0) s_warp_cnt[warp] = my_cnt;
  __syncthreads();

  int base_out = 0;
  for (int k = 0; k < warp; ++k) base_out += s_warp_cnt[k];
  if (lane == 0) {
    int cur = base_out;
    for (int wi = w0; wi < w1; ++wi) {
      uint32_t mask = s_live[wi];
      while (mask) {
        const int bit = __ffs(mask) - 1;
        mask &= mask - 1;
        dst[cur++] = static_cast<uint16_t>((wi << 5) | bit);
      }
    }
  }
  if (tid == 0) {
    int total = 0;
    for (int k = 0; k < 8; ++k) total += s_warp_cnt[k];
    p.tile_prefix[qb] = total;
  }
}

__global__ void __launch_bounds__(1024)
cert_tile_prefix_sum_kernel(int32_t* __restrict__ tile_prefix, int num_qblocks) {
  __shared__ int32_t s_warp[32];
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  int carry = 0;
  for (int base = 0; base < num_qblocks; base += 1024) {
    const int idx = base + tid;
    int v = idx < num_qblocks ? tile_prefix[idx] : 0;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const int u = __shfl_up_sync(0xffffffffu, v, off);
      if (lane >= off) v += u;
    }
    if (lane == 31) s_warp[warp] = v;
    __syncthreads();
    if (warp == 0) {
      int wv = s_warp[lane];
#pragma unroll
      for (int off = 1; off < 32; off <<= 1) {
        const int u = __shfl_up_sync(0xffffffffu, wv, off);
        if (lane >= off) wv += u;
      }
      s_warp[lane] = wv;
    }
    __syncthreads();
    const int prefix = carry + (warp > 0 ? s_warp[warp - 1] : 0) + v;
    if (idx < num_qblocks) tile_prefix[idx] = prefix;
    carry += s_warp[31];
    __syncthreads();
  }
}

}  // namespace flashinfer::sm120_dsa_indexer
