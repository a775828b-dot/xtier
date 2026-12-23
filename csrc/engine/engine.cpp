// Ported from lkqmoe 0.5.6 (commit 93edcc1).
// Independent NVFP4 CPU MoE, generic over the model: hidden size H and expert
// intermediate size I (both multiples of 64), 10..512 experts, top-k<=16, optional
// SwiGLU clamp limit, set per plan at creation. Qwen3.8 (2560/640), DeepSeek V4.1
// (5120/2304) and GLM-5.3 (4096/2048) shapes are template-specialised from the same code;
// other shapes use the runtime instantiation. Decode calls hold <=24 tokens (DECODE_M); synchronous prefill groups up to 2048.
// BF16 input; FP32 SiLU, intermediate, down projection, accumulation and output.
// Kernels: AVX512 BF16 (+VBMI) when compiled for it, else AVX2/FMA (Zen2 and other hosts
// without AVX512). CMake builds this file once per ISA (XTIER_IMPL_PREFIX set, one library each)
// and src/dispatch.cpp loads one at run time; a plain single build keeps the xtier_* names.
#include <immintrin.h>
#include <pthread.h>
#include <sched.h>
#include <linux/futex.h>
#include <linux/mempolicy.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <algorithm>
#include <cstdio>
#include <array>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#if defined(__AVX512BF16__) && defined(__AVX512BW__)
#define XTIER_AVX512 1
#elif defined(__AVX2__) && defined(__FMA__)
#define XTIER_AVX512 0
#else
#error "xtier needs AVX512 BF16/BW or AVX2+FMA (e.g. -march=x86-64-v3)"
#endif

namespace {
#ifndef XTIER_PREFILL_MICRO_TOKENS
#define XTIER_PREFILL_MICRO_TOKENS 8  // tokens per expert group (4 or 8)
#endif
#ifndef XTIER_DOWN_F32_LUT
#define XTIER_DOWN_F32_LUT 1  // Down: unpack NVFP4 straight to FP32 (same values and order)
#endif
#ifndef XTIER_VBMI_UNPACK
#define XTIER_VBMI_UNPACK 1          // VBMI FP4->BF16 unpack (bitwise identical to the generic one)
#endif
#ifndef XTIER_LANE_TIMING
#define XTIER_LANE_TIMING 0          // offline: print per-phase worker idle at the barriers (bench/ds41_lane_timing.py)
#endif
#ifndef XTIER_WIDE_ROWS_M
#define XTIER_WIDE_ROWS_M 2  // largest M that processes two rows per iteration in gate_rows (2 avoids ZMM/GP spills at M=3..6)
#endif
// Each switch below preserves every FP32 operation and accumulation order.
#ifndef XTIER_BALANCED_SMALL_DOWN
#define XTIER_BALANCED_SMALL_DOWN 1  // M=2..4: equal contiguous Down rows per worker
#endif
#ifndef XTIER_BALANCED_GATE
#define XTIER_BALANCED_GATE 1        // M<=4: cost-balanced contiguous Gate rows per worker
#endif
#ifndef XTIER_GATE_COST_A
#define XTIER_GATE_COST_A 2          // per-row cost = A + tokens sharing the row
#endif
#ifndef XTIER_HUGEPAGES
#define XTIER_HUGEPAGES 1            // MADV_HUGEPAGE on NUMA-bound weight mappings
#endif
#ifndef XTIER_NODE_BARRIER
#define XTIER_NODE_BARRIER 1         // node leaders gather local workers first
#endif
// Down rows per microkernel iteration for M<=4 (4, 2 or 1). Four rows of I/2 bytes interleave four
// short weight streams; 1 reads each row through in one stream, which DeepSeek V4.1 1017 MXFP4
// (I=2304) needs: Down -15% with XTIER_DOWN_GRAIN=24 (research/mxfp4/DOWN_R4.md). Row results do
// not depend on it.
#ifndef XTIER_DOWN_R4
#define XTIER_DOWN_R4 4
#endif
static_assert(XTIER_DOWN_R4==1||XTIER_DOWN_R4==2||XTIER_DOWN_R4==4,"XTIER_DOWN_R4 must be 1, 2 or 4");
constexpr int MAX_M=XTIER_PREFILL_MICRO_TOKENS,MAX_K=16,MAX_BATCH=2048,MAX_EXPERTS=512,
              MAX_ROUTES=MAX_EXPERTS+(MAX_BATCH*MAX_K+MAX_M-1)/MAX_M,MAX_NODES=16,DECODE_M=24;
static_assert(MAX_M==4||MAX_M==8,"XTIER_PREFILL_MICRO_TOKENS must be 4 or 8");
constexpr float fp4[16]={0,.5f,1,1.5f,2,3,4,6,-0.f,-.5f,-1,-1.5f,-2,-3,-4,-6};
constexpr uint16_t tobf(float v) { uint32_t u=__builtin_bit_cast(uint32_t,v);u+=0x7fff+((u>>16)&1);return uint16_t(u>>16); }
constexpr float pow2(int k) { float r=1;for(;k>0;k--)r*=2;for(;k<0;k++)r*=.5f;return r; }
// E4M3 value; same as ldexp(1+m/8,e-7) / ldexp(m,-9), exact.
constexpr float scale(int s) { int e=s>>3,m=s&7;return e ? (1.f+m/8.f)*pow2(e-7) : float(m)*pow2(-9); }
// Tables are constant-initialised: no load-time code runs from a build for an ISA the
// host may lack (both ISA builds live in one library).
alignas(64) constexpr auto lut=[] {
    std::array<std::array<uint16_t,16>,128> t{};
    for(int s=0;s<127;s++)for(int q=0;q<16;q++)t[s][q]=tobf(scale(s)*fp4[q]);
    return t;
}();

#if XTIER_AVX512
#if defined(__AVX512VBMI__) && XTIER_VBMI_UNPACK
// Same BF16 lanes as the generic unpack below, bit for bit, with three shuffles instead of six
// (Zen4 shuffle ports bound the old one: ~11.5 vs ~16 GB/s per core on a Down row loop).
// Output byte b is byte b%2 of weight j=b/2. After the vpermq, qword b/8 holds source bytes
// 0..7 (b<32) or 8..15, so nibble j sits at bit 8*((j/2)%8)+4*(j%2) of its qword; multishift
// rotates it to bits 1..4, and the index (bits&0x1E)|(b%2)|64*(j>=16) picks byte 2*code+b%2
// of the scale-s0 table or (bit 6) the scale-s1 table in vpermt2b.
alignas(64) constexpr auto unpack_shift=[] {
    std::array<uint8_t,64> t{};
    for(int b=0;b<64;b++){int j=b/2;t[b]=uint8_t((8*((j/2)%8)+4*(j%2)+63)&63);}
    return t;
}();
// Memory-folded vpmovzxwq unpack: each qword holds 2 bytes (4 nibbles) in bits 0..15, so within every
// qword bytes {0..7} shift by {63,63,3,3,7,7,11,11} (mod 64) to place each nibble in bits 1..4.
alignas(64) constexpr auto unpack_shift_zxwq=[] {
    std::array<uint8_t,64> t{};
    constexpr uint8_t pat[8]={63,63,3,3,7,7,11,11};
    for(int b=0;b<64;b++)t[b]=pat[b&7];
    return t;
}();
alignas(64) constexpr auto unpack_select=[] {
    std::array<uint8_t,64> t{};
    for(int b=0;b<64;b++)t[b]=uint8_t((b%2)|(b/2>=16?64:0));
    return t;
}();
inline __m512bh unpack(const uint8_t *p,const uint8_t *s, const std::array<uint16_t,16>* table=lut.data(), bool mx=false) {
    __m512i v=_mm512_cvtepu16_epi64(_mm_loadu_si128((const __m128i*)p));
    if(mx) {
        // MXFP4 shares one UE8M0 scale across all 32 weights: single table load + 1-source vpermb (bitwise identical).
        __m512i idx=_mm512_ternarylogic_epi32(_mm512_multishift_epi64_epi8(_mm512_load_si512(unpack_shift_zxwq.data()),v),
                                              _mm512_set1_epi8(0x1E),_mm512_set1_epi16(0x0100),0xEA);
        __m512i t0=_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i*)table[s[0]].data()));
        return (__m512bh)_mm512_permutexvar_epi8(idx,t0);
    }
    __m512i idx=_mm512_ternarylogic_epi32(_mm512_multishift_epi64_epi8(_mm512_load_si512(unpack_shift_zxwq.data()),v),
                                          _mm512_set1_epi8(0x1E),_mm512_load_si512(unpack_select.data()),0xEA);  // (a&b)|c
    __m512i t0=_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i*)table[s[0]].data()));
    __m512i t1=_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i*)table[s[1]].data()));
    return (__m512bh)_mm512_permutex2var_epi8(t0,idx,t1);
}
#if defined(__AVX512VL__)
// Pure 256-bit YMM Block-16 NVFP4 unpack (16 weights 8B + 1 E4M3 scale -> 16 BF16 in __m256bh):
// Uses vpbroadcastq ymm + in-lane 1-cycle vpermb ymm instead of 3-4 cycle 512-bit cross-lane vpermt2b zmm.
inline __m256bh unpack_nvfp4_ymm(const uint8_t *p8,uint8_t sc) {
    int64_t q;std::memcpy(&q,p8,8);
    __m256i v=_mm256_set1_epi64x(q);
    __m256i idx=_mm256_ternarylogic_epi32(_mm256_multishift_epi64_epi8(_mm256_load_si256((const __m256i*)unpack_shift.data()),v),
                                          _mm256_set1_epi8(0x1E),_mm256_load_si256((const __m256i*)unpack_select.data()),0xEA);
    __m256i t=_mm256_load_si256((const __m256i*)lut[sc].data());
    return (__m256bh)_mm256_permutexvar_epi8(idx,t);
}
inline __m128 hsum4_ps_ymm(__m256 a0,__m256 a1,__m256 a2,__m256 a3) {
    __m128 c0=_mm_add_ps(_mm256_castps256_ps128(a0),_mm256_extractf128_ps(a0,1));
    __m128 c1=_mm_add_ps(_mm256_castps256_ps128(a1),_mm256_extractf128_ps(a1,1));
    __m128 c2=_mm_add_ps(_mm256_castps256_ps128(a2),_mm256_extractf128_ps(a2,1));
    __m128 c3=_mm_add_ps(_mm256_castps256_ps128(a3),_mm256_extractf128_ps(a3,1));
    __m128 s01=_mm_add_ps(_mm_unpacklo_ps(c0,c1),_mm_unpackhi_ps(c0,c1));
    __m128 s23=_mm_add_ps(_mm_unpacklo_ps(c2,c3),_mm_unpackhi_ps(c2,c3));
    return _mm_add_ps(_mm_movelh_ps(s01,s23),_mm_movehl_ps(s23,s01));
}
inline float hsum1_ps_ymm(__m256 a) {
    __m128 c=_mm_add_ps(_mm256_castps256_ps128(a),_mm256_extractf128_ps(a,1));
    __m128 s=_mm_add_ps(c,_mm_movehdup_ps(c));
    return _mm_cvtss_f32(_mm_add_ss(s,_mm_movehl_ps(s,s)));
}
#endif
#else
inline __m512bh unpack(const uint8_t *p,const uint8_t *s, const std::array<uint16_t,16>* table=lut.data(), bool mx=false) {
    __m128i v=_mm_loadu_si128((const __m128i*)p),mask=_mm_set1_epi8(15);
    __m128i lo=_mm_and_si128(v,mask),hi=_mm_and_si128(_mm_srli_epi16(v,4),mask);
    __m256i codes=_mm256_set_m128i(_mm_unpackhi_epi8(lo,hi),_mm_unpacklo_epi8(lo,hi));
    __m512i idx=_mm512_cvtepu8_epi16(codes);
    idx=_mm512_mask_add_epi16(idx,0xffff0000u,idx,_mm512_set1_epi16(16));
    __m512i values=_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i*)table[s[0]].data()));
    values=_mm512_inserti64x4(values,_mm256_loadu_si256((const __m256i*)table[s[mx?0:1]].data()),1);
    return (__m512bh)_mm512_permutexvar_epi16(idx,values);
}
#endif
#endif  // XTIER_AVX512
// FP32 table per block scale, bit-for-bit the BF16 table widened: Down unpacks straight to
// FP32 lanes in the same weight order as asfloat(unpack()), with fewer instructions.
alignas(64) constexpr auto flut=[] {
    std::array<std::array<float,16>,128> t{};
    for(int s=0;s<128;s++)for(int q=0;q<16;q++)t[s][q]=__builtin_bit_cast(float,uint32_t(lut[s][q])<<16);
    return t;
}();
#if XTIER_AVX512
inline void unpack_f32(const uint8_t *p,const uint8_t *s,__m512 &lo,__m512 &hi, const std::array<float,16>* table=flut.data(), bool mx=false) {
    // Byte i holds weights 2i (low nibble) and 2i+1 (high nibble). Duplicate each byte into
    // two lanes, shift odd lanes by 4; vpermps reads only the low 4 index bits.
    const __m512i shift=_mm512_set_epi32(4,0,4,0,4,0,4,0,4,0,4,0,4,0,4,0);
    __m128i v=_mm_loadu_si128((const __m128i*)p);
    __m512i a=_mm512_srlv_epi32(_mm512_cvtepu8_epi32(_mm_unpacklo_epi8(v,v)),shift);
    __m512i b=_mm512_srlv_epi32(_mm512_cvtepu8_epi32(_mm_unpackhi_epi8(v,v)),shift);
    lo=_mm512_permutexvar_ps(a,_mm512_load_ps(table[s[0]].data()));
    hi=_mm512_permutexvar_ps(b,_mm512_load_ps(table[s[mx?0:1]].data()));
}
inline void asfloat(__m512bh a,__m512 &lo,__m512 &hi) {
    __m512i z=(__m512i)a;
    lo=_mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm512_castsi512_si256(z)),16));
    hi=_mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm512_extracti64x4_epi64(z,1)),16));
}
alignas(64) constexpr auto ue8m0_f32=[] {
    std::array<float,256> t{};
    for(int s=0;s<255;s++)t[s]=s?__builtin_bit_cast(float,uint32_t(s)<<23):pow2(-127);
    return t;
}();
inline __m512 e4m3x16_to_f32(__m128i bytes) {
    const __m512i u=_mm512_cvtepu8_epi32(bytes);
    const __m512i sign=_mm512_slli_epi32(_mm512_and_si512(u,_mm512_set1_epi32(0x80)),24);
    const __m512i mag=_mm512_and_si512(u,_mm512_set1_epi32(0x7F));
    const __m512i norm=_mm512_add_epi32(_mm512_slli_epi32(mag,20),_mm512_set1_epi32(120<<23));
    const __m512i sub_tbl=_mm512_setr_epi32(
        0x00000000,0x3b000000,0x3b800000,0x3bc00000,
        0x3c000000,0x3c200000,0x3c400000,0x3c600000,
        0,0,0,0,0,0,0,0);
    const __m512i sub=_mm512_permutexvar_epi32(mag,sub_tbl);
    const __mmask16 is_sub=_mm512_cmplt_epu32_mask(mag,_mm512_set1_epi32(8));
    const __mmask16 is_nan=_mm512_cmpeq_epi32_mask(mag,_mm512_set1_epi32(0x7F));
    __m512i bits=_mm512_mask_mov_epi32(norm,is_sub,sub);
    bits=_mm512_maskz_mov_epi32(~is_nan,_mm512_or_si512(sign,bits));
    return _mm512_castsi512_ps(bits);
}
inline void unpack_mxfp8_f32(const uint8_t *p,const uint8_t *s,__m512 &lo,__m512 &hi) {
    const __m512 sc=_mm512_set1_ps(ue8m0_f32[s[0]]);
    lo=_mm512_mul_ps(e4m3x16_to_f32(_mm_loadu_si128((const __m128i*)p)),sc);
    hi=_mm512_mul_ps(e4m3x16_to_f32(_mm_loadu_si128((const __m128i*)(p+16))),sc);
}
inline __m512bh unpack_mxfp8(const uint8_t *p,const uint8_t *s) {
    const int sc=s[0];
    if(__builtin_expect(sc>=10&&sc<=246,1)) {
        // Exact 32-wide BF16 decode without vpermw: E4M3FN has <=3 mantissa bits (exact in BF16) and UE8M0 is a pure power of 2.
        // For sc in [10..246], every E4M3 subnormal (exp>=118+sc-127>=1) and normal (exp<=135+sc-127<=254) stays normal BF16.
        // Subnormal correction (mag=1..7): true_unbiased - (mag<<4) fits in signed int8 * 16: {-17,-10,-7,-4,-3,-2,-1}*16.
        // Saturating +120 puts mag=0..7 at vpshufb indices 8..15 (bit7=0) and mag=8..127 at >=128 (bit7=1 -> 0).
        const __m256i raw=_mm256_loadu_si256((const __m256i*)p);
        const __m256i mask7f=_mm256_set1_epi8(0x7F);
        const __m256i mag=_mm256_and_si256(raw,mask7f);
        const __m256i idx=_mm256_adds_epu8(mag,_mm256_set1_epi8(120));
        const __m256i delta_tbl=_mm256_setr_epi8(
            0,0,0,0,0,0,0,0, 0,-17,-10,-7,-4,-3,-2,-1,
            0,0,0,0,0,0,0,0, 0,-17,-10,-7,-4,-3,-2,-1);
        const __m256i adj8=_mm256_add_epi8(mag,_mm256_shuffle_epi8(delta_tbl,idx));
        const __mmask32 valid=_mm256_test_epi8_mask(mag,mag)&_mm256_cmpneq_epi8_mask(mag,mask7f);
        const __mmask32 neg=_mm256_movepi8_mask(raw)&valid;
        const __m512i shifted=_mm512_slli_epi16(_mm512_cvtepi8_epi16(adj8),4);
        const __m512i val=_mm512_maskz_add_epi16(valid,shifted,_mm512_set1_epi16(int16_t((sc-7)<<7)));
        return (__m512bh)_mm512_mask_add_epi16(val,neg,val,_mm512_set1_epi16(int16_t(0x8000)));
    }
    __m512 lo,hi;
    unpack_mxfp8_f32(p,s,lo,hi);
    return _mm512_cvtne2ps_pbh(hi,lo);
}
#else
// AVX2: 32 weights (16 bytes, two E4M3 scales s[0], s[1]) -> FP32 weights 0..7, 8..15, 16..23,
// 24..31 in w[0..3], the BF16 table values widened. Per scale, two vpshufb pick the low and high
// bytes of the 16-entry BF16 table; the nibble split is shared by both blocks. Zen2 runs every
// byte shuffle on two FP pipes: vpermps or vcvtph2ps variants are slower there (llvm-mca znver2,
// bench/avx2_unpack_bench.cpp), and 32-weight steps halve the loop overhead.
// Low and high bytes of the 16 BF16 entries of each scale.
alignas(64) constexpr auto blut=[] {
    std::array<std::array<uint8_t,32>,128> t{};
    for(int s=0;s<128;s++)for(int q=0;q<16;q++){t[s][q]=uint8_t(lut[s][q]);t[s][16+q]=uint8_t(lut[s][q]>>8);}
    return t;
}();
inline void unpack32(const uint8_t *p,const uint8_t *s,__m256 w[4], const std::array<uint8_t,32>* table=blut.data(), bool mx=false) {
    __m128i v=_mm_loadu_si128((const __m128i*)p),mask=_mm_set1_epi8(15);
    __m128i lo=_mm_and_si128(v,mask),hi=_mm_and_si128(_mm_srli_epi16(v,4),mask);
    const __m128i codes[2]={_mm_unpacklo_epi8(lo,hi),_mm_unpackhi_epi8(lo,hi)};
    for(int b=0;b<2;b++) {
        const uint8_t *t=table[s[mx?0:b]].data();
        __m128i bl=_mm_shuffle_epi8(_mm_load_si128((const __m128i*)t),codes[b]);
        __m128i bh=_mm_shuffle_epi8(_mm_load_si128((const __m128i*)(t+16)),codes[b]);
        w[2*b]=_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_unpacklo_epi8(bl,bh)),16));
        w[2*b+1]=_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_unpackhi_epi8(bl,bh)),16));
    }
}
// 16 BF16 values -> FP32 (exact).
inline void bf16x16(const uint16_t *p,__m256 &lo,__m256 &hi) {
    __m256i v=_mm256_loadu_si256((const __m256i*)p);
    lo=_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(v)),16));
    hi=_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_extracti128_si256(v,1)),16));
}
inline float hsum(__m256 v) {
    __m128 s=_mm_add_ps(_mm256_castps256_ps128(v),_mm256_extractf128_ps(v,1));
    s=_mm_add_ps(s,_mm_movehl_ps(s,s));
    return _mm_cvtss_f32(_mm_add_ss(s,_mm_movehdup_ps(s)));
}
// BF16 rounding kept in FP32 (XTIER_DOWN_BF16 intermediate on AVX2).
inline float round_bf16(float v) {return __builtin_bit_cast(float,uint32_t(tobf(v))<<16);}
alignas(64) constexpr auto ue8m0_f32=[] {
    std::array<float,256> t{};
    for(int s=0;s<255;s++)t[s]=s?__builtin_bit_cast(float,uint32_t(s)<<23):pow2(-127);
    return t;
}();
inline __m256 e4m3x8_to_f32(const uint8_t *p) {
    const __m128i b=_mm_loadl_epi64((const __m128i*)p);
    const __m256i u=_mm256_cvtepu8_epi32(b);
    const __m256i sign=_mm256_slli_epi32(_mm256_and_si256(u,_mm256_set1_epi32(0x80)),24);
    const __m256i mag=_mm256_and_si256(u,_mm256_set1_epi32(0x7F));
    const __m256i norm=_mm256_add_epi32(_mm256_slli_epi32(mag,20),_mm256_set1_epi32(120<<23));
    const __m256i sub_tbl=_mm256_setr_epi32(
        0x00000000,0x3b000000,0x3b800000,0x3bc00000,
        0x3c000000,0x3c200000,0x3c400000,0x3c600000);
    const __m256i sub=_mm256_permutevar8x32_epi32(sub_tbl,mag);
    const __m256i is_sub=_mm256_cmpgt_epi32(_mm256_set1_epi32(8),mag);
    const __m256i is_nan=_mm256_cmpeq_epi32(mag,_mm256_set1_epi32(0x7F));
    __m256i bits=_mm256_blendv_epi8(norm,sub,is_sub);
    bits=_mm256_andnot_si256(is_nan,_mm256_or_si256(sign,bits));
    return _mm256_castsi256_ps(bits);
}
inline void unpack32_mxfp8(const uint8_t *p,const uint8_t *s,__m256 w[4]) {
    const __m256 sc=_mm256_set1_ps(ue8m0_f32[s[0]]);
    for(int k=0;k<4;k++)w[k]=_mm256_mul_ps(e4m3x8_to_f32(p+8*k),sc);
}
#endif  // XTIER_AVX512

// Worker nodes. Every expert's Gate/Up rows (I) and Down rows (H) are split evenly over the
// worker nodes; node v's shard lives on NUMA node memory[v] and is computed by v's workers.
// Read from sysfs once: each NUMA node with CPUs is a worker node (NPS1/2/4, one or two
// sockets), cores = the first SMT thread of each of its physical cores, siblings = their
// second thread in the same order. XTIER_SPLIT_NODES=k (testing) splits every node's cores
// into k worker nodes sharing that node's memory. Without sysfs: the original fixed host
// (4 nodes, cores 16v..16v+15, siblings 64+16v..). The split only decides which worker
// computes a row; every row and every output element is computed with the same operations
// in the same order, so outputs are bitwise identical for any node count.
struct Topology {
    int nodes=0;
    int memory[MAX_NODES]{};
    std::vector<int> cores[MAX_NODES],siblings[MAX_NODES];
    std::string describe;
};
std::vector<int> parse_cpulist(const std::string &s) {
    std::vector<int> out;size_t i=0;
    while(i<s.size()) {
        if(!std::isdigit(static_cast<unsigned char>(s[i]))){i++;continue;}
        size_t j=i;while(j<s.size()&&std::isdigit(static_cast<unsigned char>(s[j])))j++;
        int lo=std::stoi(s.substr(i,j-i)),hi=lo;
        if(j<s.size()&&s[j]=='-'){size_t k=j+1;while(k<s.size()&&std::isdigit(static_cast<unsigned char>(s[k])))k++;hi=std::stoi(s.substr(j+1,k-j-1));j=k;}
        for(int c=lo;c<=hi;c++)out.push_back(c);
        i=j;
    }
    return out;
}
bool read_text(const std::string &path,std::string &out) {
    FILE *f=std::fopen(path.c_str(),"r");if(!f)return false;
    char buf[4096];size_t n=std::fread(buf,1,sizeof buf-1,f);std::fclose(f);buf[n]=0;out=buf;return true;
}
// CPUs of this process's cgroup cpuset, sorted; empty when none is found (no limit). cgroup v2: cpuset.cpus.effective
// of the process's cgroup or the nearest ancestor that has the file (the root always does); v1: the cpuset hierarchy.
std::vector<int> cgroup_cpus() {
    std::string self,list;
    if(!read_text("/proc/self/cgroup",self))return {};
    std::vector<std::string> files;
    size_t start=0;
    while(start<self.size()) {
        size_t end=self.find('\n',start);if(end==std::string::npos)end=self.size();
        std::string line=self.substr(start,end-start);start=end+1;
        size_t a=line.find(':'),b=a==std::string::npos?a:line.find(':',a+1);
        if(b==std::string::npos)continue;
        std::string controllers=line.substr(a+1,b-a-1),path=line.substr(b+1);
        bool v2=controllers.empty(),v1=(","+controllers+",").find(",cpuset,")!=std::string::npos;
        if(!v2&&!v1)continue;
        for(;;) {   // the cgroup, then its ancestors
            std::string dir=(v2?"/sys/fs/cgroup":"/sys/fs/cgroup/cpuset")+(path=="/"?std::string():path);
            if(v2)files.push_back(dir+"/cpuset.cpus.effective");
            else {files.push_back(dir+"/cpuset.effective_cpus");files.push_back(dir+"/cpuset.cpus");}
            if(path.empty()||path=="/")break;
            size_t slash=path.rfind('/');path=slash==0||slash==std::string::npos?"/":path.substr(0,slash);
        }
    }
    for(const std::string &f:files)
        if(read_text(f,list)) {
            std::vector<int> cpus=parse_cpulist(list);
            if(!cpus.empty()){std::sort(cpus.begin(),cpus.end());return cpus;}
        }
    return {};
}
Topology detect_topology() {
    Topology t;
    std::string online;
    // XTIER_NODES=<NUMA node list> (e.g. 4-7): only these nodes become worker nodes. One process
    // per tensor-parallel rank uses its own nodes (python/xtier/tp.py sets it per rank).
    std::vector<int> only;
    if(const char *s=std::getenv("XTIER_NODES");s&&*s) {
        only=parse_cpulist(s);
        if(only.empty())throw std::runtime_error("Invalid XTIER_NODES");
    }
    // The CPUs of this process's cgroup cpuset (a container's): sysfs lists the host's, and binding a worker outside the
    // cpuset fails. Not the thread's affinity mask, which the host process narrows (XTIER_MAIN_CPUS) before children
    // start: workers may bind anywhere in the cpuset.
    const std::vector<int> own=cgroup_cpus();
    auto usable=[&](int c){return own.empty()||std::binary_search(own.begin(),own.end(),c);};
    if(read_text("/sys/devices/system/node/online",online)) {
        std::vector<int> nodes=parse_cpulist(online);
        for(int node:only)
            if(std::find(nodes.begin(),nodes.end(),node)==nodes.end())
                throw std::runtime_error("XTIER_NODES: NUMA node "+std::to_string(node)+" is not online");
        for(int node:nodes) {
            if(!only.empty()&&std::find(only.begin(),only.end(),node)==only.end())continue;
            std::string list;
            if(!read_text("/sys/devices/system/node/node"+std::to_string(node)+"/cpulist",list))continue;
            std::vector<int> cpus=parse_cpulist(list);
            cpus.erase(std::remove_if(cpus.begin(),cpus.end(),[&](int c){return !usable(c);}),cpus.end());
            if(cpus.empty())continue;   // memory-only node (e.g. CXL), or none of its CPUs ours: no workers
            if(t.nodes==MAX_NODES)throw std::runtime_error("Too many NUMA nodes");
            int v=t.nodes++;t.memory[v]=node;
            for(int c:cpus) {
                std::string sib;std::vector<int> group{c};
                if(read_text("/sys/devices/system/cpu/cpu"+std::to_string(c)+"/topology/thread_siblings_list",sib))group=parse_cpulist(sib);
                group.erase(std::remove_if(group.begin(),group.end(),[&](int g){return !usable(g);}),group.end());
                if(group.empty()||*std::min_element(group.begin(),group.end())!=c)continue;   // not the first (usable) thread of its core
                t.cores[v].push_back(c);
                for(int g:group)if(g!=c){t.siblings[v].push_back(g);break;}
            }
            if(!t.siblings[v].empty()&&t.siblings[v].size()!=t.cores[v].size())t.siblings[v].clear();
        }
    }
    if(!t.nodes&&!only.empty())throw std::runtime_error("XTIER_NODES: none of the listed NUMA nodes has CPUs");
    if(!t.nodes) {
        t=Topology{};t.nodes=4;
        for(int v=0;v<4;v++){t.memory[v]=v;for(int j=0;j<16;j++){t.cores[v].push_back(v*16+j);t.siblings[v].push_back(64+v*16+j);}}
    }
    int split=1;
    if(const char *s=std::getenv("XTIER_SPLIT_NODES"))split=std::stoi(s);
    if(split<1||t.nodes*split>MAX_NODES)throw std::runtime_error("Invalid XTIER_SPLIT_NODES");
    if(split>1) {
        Topology u;
        for(int v=0;v<t.nodes;v++) {
            int n=int(t.cores[v].size());
            if(n%split)throw std::runtime_error("XTIER_SPLIT_NODES must divide every node's core count");
            for(int k=0;k<split;k++) {
                int w=u.nodes++;u.memory[w]=t.memory[v];
                for(int j=k*n/split;j<(k+1)*n/split;j++) {
                    u.cores[w].push_back(t.cores[v][j]);
                    if(!t.siblings[v].empty())u.siblings[w].push_back(t.siblings[v][j]);
                }
            }
        }
        t=std::move(u);
    }
    for(int v=0;v<t.nodes;v++) {
        t.describe+=(v?" | ":"")+std::string("node ")+std::to_string(t.memory[v])+": "+std::to_string(t.cores[v].size())+" cores "+
                    std::to_string(t.cores[v].front())+".."+std::to_string(t.cores[v].back());
        if(!t.siblings[v].empty())t.describe+=" + SMT "+std::to_string(t.siblings[v].front())+".."+std::to_string(t.siblings[v].back());
    }
    return t;
}
const Topology &topology() {static const Topology t=detect_topology();return t;}
// XTIER_NODE_CORES=C (default: all physical cores of a node): lanes 0..C-1 of a node use its
// first C physical cores, the remaining lanes their SMT siblings, so the node's other cores
// stay free for the host process (e.g. C=15 with 112 threads on 4 nodes: 15 cores + 13 siblings).
int node_cores(int threads) {
    const auto &t=topology();
    if(threads<t.nodes||threads>128||threads%t.nodes)
        throw std::runtime_error("Thread count must be a multiple of the "+std::to_string(t.nodes)+" worker nodes, at most 128");
    size_t phys=t.cores[0].size(),sibs=t.siblings[0].size();
    for(int v=1;v<t.nodes;v++){phys=std::min(phys,t.cores[v].size());sibs=std::min(sibs,t.siblings[v].size());}
    int cores=int(phys);
    if(const char *s=std::getenv("XTIER_NODE_CORES"))cores=std::stoi(s);
    int lanes=threads/t.nodes;
    if(cores<1||size_t(cores)>phys||size_t(lanes)>size_t(cores)+std::min(sibs,phys))
        throw std::runtime_error("XTIER_NODE_CORES="+std::to_string(cores)+" does not fit "+std::to_string(lanes)+
                                 " threads per node ("+std::to_string(phys)+" cores per node)");
    return cores;
}
// CPU of worker i (node i % nodes, lane i / nodes).
int worker_cpu(int i,int cores) {
    const auto &t=topology();
    int node=i%t.nodes,lane=i/t.nodes;
    return lane<cores?t.cores[node][lane]:t.siblings[node][lane-cores];
}

struct Free {size_t size=0;void operator()(uint8_t *p) const {if(p)munmap(p,size);}};
using Bytes=std::unique_ptr<uint8_t,Free>;
Bytes alloc(size_t n,int node) {
    size_t page=size_t(sysconf(_SC_PAGESIZE)),bytes=(n+page-1)/page*page;
#if XTIER_HUGEPAGES
    static const bool thp=[]{const char *v=std::getenv("XTIER_THP");return !v||std::string(v)!="0";}();
    static const bool thp_populate=[]{const char *v=std::getenv("XTIER_THP_POPULATE");return v&&std::string(v)=="1";}();
#else
    constexpr bool thp=false,thp_populate=false;
#endif
    void *p=MAP_FAILED;
    constexpr size_t HUGE=size_t(2)<<20;
    if(thp&&bytes>=HUGE) {
        // 2 MiB virtual alignment so full huge-page spans fault cleanly without edge-fragmentation loss.
        void *raw=mmap(nullptr,bytes+HUGE,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
        if(raw==MAP_FAILED)throw std::bad_alloc();
        uintptr_t addr=reinterpret_cast<uintptr_t>(raw);
        uintptr_t aligned=(addr+HUGE-1)&~(HUGE-1);
        size_t lead=aligned-addr,tail=(addr+bytes+HUGE)-(aligned+bytes);
        if(lead)munmap(raw,lead);
        if(tail)munmap(reinterpret_cast<void*>(aligned+bytes),tail);
        p=reinterpret_cast<void*>(aligned);
    } else {
        p=mmap(nullptr,bytes,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
        if(p==MAP_FAILED)throw std::bad_alloc();
    }
    Bytes memory(static_cast<uint8_t*>(p),Free{bytes});
    unsigned long mask=1ul<<node;
    bool mbind_ok=true;
    // Override an inherited process-wide interleave policy for these weights only.
    // Preferred, not bound: under memory pressure on this node (e.g. page cache from model
    // loading) pages spill to another node instead of invoking the OOM killer.
    if(syscall(SYS_mbind,p,bytes,MPOL_PREFERRED,&mask,sizeof(mask)*8,0)) {
        // A container whose seccomp profile denies mbind (Docker's default without CAP_SYS_NICE, e.g. rented
        // GPU machines): the owning workers' first touch still puts the pages on their node.
        if(errno!=EPERM)throw std::runtime_error("Binding weight shard to its NUMA node failed");
        mbind_ok=false;
        static std::once_flag warned;
        std::call_once(warned,[]{std::fprintf(stderr,"[xtier] mbind not permitted: weight shards placed by the workers' first touch\n");});
    }
#if XTIER_HUGEPAGES
    // Advisory only: THP "madvise" policy; failure keeps 4KiB pages and identical math.
    if(thp) {
        madvise(p,bytes,MADV_HUGEPAGE);
        if(thp_populate&&mbind_ok&&bytes>=HUGE)madvise(p,bytes&~(HUGE-1),23 /* MADV_POPULATE_WRITE */);
    }
#endif
    return memory; // Pages are committed by their owning workers during initialization.
}
// Lossless 2-bit delta compression for MXFP4 UE8M0 block scales (Mxfp4Scale2b / s2b).
// Each row of M scale blocks is split into fixed 80-block chunks (e.g. H=5120 -> 2x80 = 42B/row,
// I=2304 -> 1x72 = 19B/row). Tag byte per chunk:
//   0x00        -> all zeros
//   0x01..0xFE  -> base scale `tag` + 2-bit LSB-first deltas (0..3)
//   0xFF        -> lossless escape sidecar (mixed 0x00, 0xFF, or span > 3); uint32 byte offset in payload[0..3].
constexpr int S2B_CHUNK_MAX=80;
inline int s2b_nchunks(int M){return (M+S2B_CHUNK_MAX-1)/S2B_CHUNK_MAX;}
inline int s2b_cstride(int M){int cb=std::min(M,S2B_CHUNK_MAX);return 1+std::max(4,(cb+3)/4);}
#if XTIER_AVX512 && defined(__AVX512VBMI__)
alignas(32) constexpr uint8_t s2b_ctrl32[32]={
    0,2,4,6,8,10,12,14, 16,18,20,22,24,26,28,30,
    32,34,36,38,40,42,44,46, 48,50,52,54,56,58,60,62
};
#endif
inline void s2b_encode_row(const uint8_t *src,int M,int n_chunks,int cstride,uint8_t *dst,std::vector<uint8_t> &esc) {
    for(int c=0;c<n_chunks;c++) {
        const int off=c*S2B_CHUNK_MAX;
        const int nb=std::min(S2B_CHUNK_MAX,M-off);
        uint8_t *cp=dst+size_t(c)*cstride;
        std::memset(cp,0,size_t(cstride));
        uint8_t mn=255,mx=0;
        for(int k=0;k<nb;k++){uint8_t v=src[off+k];if(v<mn)mn=v;if(v>mx)mx=v;}
        if(mx==0) {
            cp[0]=0x00;
        } else if(mn>=1&&mx<=254&&(mx-mn)<=3) {
            cp[0]=mn;
            uint8_t *pay=cp+1;
            for(int k=0;k<nb;k++)pay[k>>2]|=uint8_t((src[off+k]-mn)<<((k&3)*2));
        } else {
            cp[0]=0xFF;
            if(esc.size()+size_t(nb)>0xFFFFFFFFull)throw std::runtime_error("s2b escape sidecar overflow");
            uint32_t eoff=uint32_t(esc.size());
            std::memcpy(cp+1,&eoff,4);
            esc.insert(esc.end(),src+off,src+off+nb);
        }
    }
}
#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__)
__attribute__((noinline))
#else
inline
#endif
void s2b_decode_row(const uint8_t *src,const uint8_t *esc,uint8_t *dst,int M,int n_chunks,int cstride) {
    for(int c=0;c<n_chunks;c++) {
        const int off=c*S2B_CHUNK_MAX;
        const int nb=std::min(S2B_CHUNK_MAX,M-off);
        const uint8_t *cp=src+size_t(c)*cstride;
        uint8_t *out=dst+off;
        const uint8_t tag=cp[0];
        if(tag==0x00) {
            std::memset(out,0,size_t(nb));
        } else if(tag==0xFF) {
            uint32_t eoff=0;std::memcpy(&eoff,cp+1,4);
            std::memcpy(out,esc+eoff,size_t(nb));
        } else {
            const uint8_t *pay=cp+1;
            int k=0;
#if XTIER_AVX512 && defined(__AVX512VBMI__)
            const __m256i c32=_mm256_load_si256(reinterpret_cast<const __m256i*>(s2b_ctrl32));
            const __m256i m3=_mm256_set1_epi8(3);
            const __m256i tv=_mm256_set1_epi8(char(tag));
            for(;k+32<=nb;k+=32) {
                int64_t q;std::memcpy(&q,pay+(k>>2),8);
                __m256i v=_mm256_set1_epi64x(q);
                __m256i d=_mm256_and_si256(_mm256_multishift_epi64_epi8(c32,v),m3);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(out+k),_mm256_add_epi8(d,tv));
            }
            if(k+16<=nb) {
                uint32_t q32;std::memcpy(&q32,pay+(k>>2),4);
                __m128i v=_mm_set1_epi64x(int64_t(q32));
                __m128i d=_mm_and_si128(_mm_multishift_epi64_epi8(_mm256_castsi256_si128(c32),v),_mm256_castsi256_si128(m3));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(out+k),_mm_add_epi8(d,_mm256_castsi256_si128(tv)));
                k+=16;
            }
            if(k+8<=nb) {
                uint16_t q16;std::memcpy(&q16,pay+(k>>2),2);
                __m128i v=_mm_set1_epi64x(int64_t(q16));
                __m128i d=_mm_and_si128(_mm_multishift_epi64_epi8(_mm256_castsi256_si128(c32),v),_mm256_castsi256_si128(m3));
                _mm_storel_epi64(reinterpret_cast<__m128i*>(out+k),_mm_add_epi8(d,_mm256_castsi256_si128(tv)));
                k+=8;
            }
            for(;k<nb;k++)out[k]=uint8_t(tag+((pay[k>>2]>>((k&3)*2))&3));
#else
            const __m256i dup=_mm256_setr_epi8(
                0,0,0,0, 1,1,1,1, 2,2,2,2, 3,3,3,3,
                0,0,0,0, 1,1,1,1, 2,2,2,2, 3,3,3,3);
            const __m256i m0=_mm256_set1_epi32(0x00000003);
            const __m256i m1=_mm256_set1_epi32(0x00000300);
            const __m256i m2=_mm256_set1_epi32(0x00030000);
            const __m256i m3=_mm256_set1_epi32(0x03000000);
            const __m256i tv=_mm256_set1_epi8(char(tag));
            for(;k+32<=nb;k+=32) {
                uint32_t lo4,hi4;
                std::memcpy(&lo4,pay+(k>>2),4);std::memcpy(&hi4,pay+(k>>2)+4,4);
                __m256i raw=_mm256_set_epi32(0,0,0,int(hi4),0,0,0,int(lo4));
                __m256i b=_mm256_shuffle_epi8(raw,dup);
                __m256i d0=_mm256_and_si256(b,m0);
                __m256i d1=_mm256_and_si256(_mm256_srli_epi32(b,2),m1);
                __m256i d2=_mm256_and_si256(_mm256_srli_epi32(b,4),m2);
                __m256i d3=_mm256_and_si256(_mm256_srli_epi32(b,6),m3);
                __m256i d=_mm256_or_si256(_mm256_or_si256(d0,d1),_mm256_or_si256(d2,d3));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(out+k),_mm256_add_epi8(d,tv));
            }
            for(;k<nb;k++)out[k]=uint8_t(tag+((pay[k>>2]>>((k&3)*2))&3));
#endif
        }
    }
}
// Exact CUTLASS SWIZZLED_128x4 scatter for one row r of C scale bytes (C%4==0, expert total rows % 128 == 0).
inline void scatter_swizzle_128x4_row(const uint8_t *src,uint8_t *dst_expert,int r,int C) {
    uint8_t *base=dst_expert+size_t(r>>7)*size_t(128*C)+size_t(r&31)*16+size_t((r>>5)&3)*4;
    const int ncg=C>>2;
    for(int cg=0;cg<ncg;cg++) {
        uint32_t v;std::memcpy(&v,src+(cg<<2),4);
        std::memcpy(base+size_t(cg)*512,&v,4);
    }
}
// Sequential streaming SWIZZLED_128x4 pack from a 128-row L1-resident tile [128, C] (C%4==0) into dst_block [128*C].
// Writes 16 contiguous bytes per inner iteration in strictly ascending address order (zero strided RMW thrashing).
inline void pack_swizzle_128x4_block(const uint8_t *tile,uint8_t *dst_block,int C) {
    const int ncg=C>>2;
    for(int cg=0;cg<ncg;cg++) {
        uint8_t *out=dst_block+size_t(cg)*512;
        const size_t col=size_t(cg)<<2;
        for(int sr=0;sr<32;sr++) {
            uint32_t v0,v1,v2,v3;
            std::memcpy(&v0,tile+size_t(sr)*size_t(C)+col,4);
            std::memcpy(&v1,tile+size_t(sr+32)*size_t(C)+col,4);
            std::memcpy(&v2,tile+size_t(sr+64)*size_t(C)+col,4);
            std::memcpy(&v3,tile+size_t(sr+96)*size_t(C)+col,4);
            __m128i vec=_mm_set_epi32(int(v3),int(v2),int(v1),int(v0));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(out+size_t(sr)*16),vec);
        }
    }
}
// Lightweight helper thread pool for prefill chunk packing (never contends with Executor::call_lock).
class PackPool {
    std::mutex mu,work_mu;
    std::condition_variable cv,done_cv;
    std::vector<std::thread> threads;
    std::function<void(int)> fn;
    int n_items=0,active=0;
    std::atomic<int> next_item{0};
    uint64_t gen=0;
    bool quit=false;
public:
    explicit PackPool(int n) {
        threads.reserve(size_t(n));
        for(int i=0;i<n;i++)threads.emplace_back([this] {
            uint64_t seen=0;
            for(;;) {
                std::function<void(int)> local_fn;
                int total=0;
                {
                    std::unique_lock<std::mutex> lk(mu);
                    cv.wait(lk,[&]{return quit||gen!=seen;});
                    if(quit)return;
                    seen=gen;local_fn=fn;total=n_items;
                }
                for(;;) {
                    int idx=next_item.fetch_add(1,std::memory_order_relaxed);
                    if(idx>=total)break;
                    local_fn(idx);
                }
                {
                    std::lock_guard<std::mutex> lk(mu);
                    if(--active==0)done_cv.notify_one();
                }
            }
        });
    }
    ~PackPool() {
        {std::lock_guard<std::mutex> lk(mu);quit=true;}
        cv.notify_all();
        for(auto &t:threads)if(t.joinable())t.join();
    }
    void run(int count,std::function<void(int)> f) {
        if(count<=1){for(int i=0;i<count;i++)f(i);return;}
        std::lock_guard<std::mutex> wl(work_mu);
        {
            std::lock_guard<std::mutex> lk(mu);
            fn=std::move(f);n_items=count;next_item.store(0,std::memory_order_relaxed);
            active=int(threads.size());gen++;
        }
        cv.notify_all();
        std::unique_lock<std::mutex> lk(mu);
        done_cv.wait(lk,[&]{return active==0;});
        fn=nullptr;
    }
};
PackPool &pack_pool(){static PackPool pool(std::min(16,std::max(8,topology().nodes*2)));return pool;}

struct Shard {Bytes gate,up,down,sg,su,sd,esc_g,esc_u,esc_d;};
// row: first intermediate row of this group (prefix sum of counts; compact layout); slot: the RAM slot of the expert's weights.
struct Group {int expert=0,slot=0,count=0,row=0;int token[MAX_M]{};float route[MAX_M]{};};
struct alignas(64) Done {std::atomic<uint64_t> epoch{0};};

class Executor {
    int threads,nodes,base_lanes=0,max_lanes=0,base_threads=0,smt_threads=0;
    bool elastic_smt=false;
    int smt_park_ms=15;
    int smt_route_thresh=24;
    alignas(64) std::atomic<bool> prestash_abort{false};
    int spin_limit=32768;
    // Spins before sleeping after the current call: the full limit after decode-sized calls
    // (the next layer's call follows within ~1 ms), a short one after prefill calls so idle
    // workers free their CPUs for the framework's host work (kernel launches, scheduling).
    std::atomic<int> spin_budget{32768};
    int prefill_spin=2048;
    std::vector<std::thread> workers;
    std::unique_ptr<Done[]> done;
    Done node_done[MAX_NODES];
    alignas(64) std::atomic<uint32_t> epoch{0};
    alignas(64) std::atomic<int> sleeping_base{0};
    alignas(64) std::atomic<uint32_t> smt_epoch{0};
    alignas(64) std::atomic<int> sleeping_smt{0};
    alignas(64) std::atomic<int> active_lanes{0};
    std::atomic<bool> quit{false};
    std::atomic<int> affinity_error{0};
    using Task=void(*)(void*,int,int,int);
    Task current=nullptr;
    void *context=nullptr;
    float *scratch=nullptr;
    size_t scratch_floats=0;
public:
    std::mutex call_lock;
    // Gate->Down intermediate for prefill, shared by every plan: calls serialise on
    // call_lock, so one buffer sized for the largest call replaces one per plan/layer.
    // Decode uses a small per-plan buffer instead (see Plan::decode_mid).
    float *intermediate(size_t floats) {
        if(floats>scratch_floats) {
            size_t bytes=(floats*sizeof(float)+63)/64*64;
            void *p=std::aligned_alloc(64,bytes);
            if(!p)throw std::bad_alloc();
            std::free(scratch);scratch=static_cast<float*>(p);scratch_floats=bytes/sizeof(float);
        }
        return scratch;
    }
    explicit Executor(int n):threads(n),nodes(topology().nodes),done(new Done[n]) {
        if(const char *s=std::getenv("XTIER_SPIN_COUNT")) {
            spin_limit=std::stoi(s);
            if(spin_limit<1||spin_limit>4194304)throw std::runtime_error("Invalid spin count");
        }
        spin_budget.store(spin_limit);
        if(const char *s=std::getenv("XTIER_PREFILL_SPIN_COUNT")) {
            prefill_spin=std::stoi(s);
            if(prefill_spin<1||prefill_spin>4194304)throw std::runtime_error("Invalid prefill spin count");
        }
        const int cores=node_cores(n);
        max_lanes=n/nodes;
        base_lanes=std::min(cores,max_lanes);
        base_threads=base_lanes*nodes;
        smt_threads=n-base_threads;
        const char *es=std::getenv("XTIER_ELASTIC_SMT");
        elastic_smt=(smt_threads>0)&&(es&&std::string(es)=="1");
        if(const char *s=std::getenv("XTIER_SMT_PARK_MS"))smt_park_ms=std::max(0,std::stoi(s));
        if(const char *s=std::getenv("XTIER_SMT_ROUTE_THRESH"))smt_route_thresh=std::max(0,std::stoi(s));
        {
            static std::once_flag logged;
            std::call_once(logged,[&]{std::fprintf(stderr,"[xtier] %d worker nodes, %d threads (%d cores + %d SMT per node, elastic_smt=%d thresh=%d park=%dms): %s\n",
                                                   nodes,n,base_lanes,std::max(0,max_lanes-base_lanes),int(elastic_smt),smt_route_thresh,smt_park_ms,topology().describe.c_str());});
        }
        try {
            for(int i=0;i<n;i++)workers.emplace_back([this,i,cores] {
                // Lanes past the node's first `cores` physical cores run on their SMT siblings.
                const int node=i%nodes,lane=i/nodes,cpu=worker_cpu(i,cores);
                const bool is_smt=elastic_smt&&lane>=base_lanes;
                cpu_set_t cpus;CPU_ZERO(&cpus);CPU_SET(cpu,&cpus);
                if(pthread_setaffinity_np(pthread_self(),sizeof(cpus),&cpus))affinity_error.store(1);
                if(!is_smt) {
                    uint32_t seen=0;int spins=0;
                    while(!quit.load(std::memory_order_relaxed)) {
                        uint32_t e=epoch.load(std::memory_order_acquire);
                        if(e==seen) {
                            _mm_pause();
                            if(++spins>=spin_budget.load(std::memory_order_relaxed)) {
                                // SeqCst Dekker pair with dispatch(): eliminates FUTEX_WAKE syscalls in hot decode without lost wakeups.
                                sleeping_base.fetch_add(1,std::memory_order_seq_cst);
                                if(epoch.load(std::memory_order_seq_cst)==seen && !quit.load(std::memory_order_seq_cst))
                                    syscall(SYS_futex,&epoch,FUTEX_WAIT_PRIVATE,seen,nullptr,nullptr,0);
                                sleeping_base.fetch_sub(1,std::memory_order_relaxed);
                                spins=0;
                            }
                            continue;
                        }
                        if(quit.load(std::memory_order_relaxed))break;
#if XTIER_LANE_TIMING
                        lane_start[i]=now_ns();
#endif
                        spins=0;
                        const int al=active_lanes.load(std::memory_order_relaxed);
                        current(context,node,lane,al);seen=e;
#if XTIER_LANE_TIMING
                        lane_end[i]=now_ns();
#endif
#if XTIER_NODE_BARRIER
                        if(lane==0) {
                            // Gather this node's active workers on local cache lines; the caller
                            // then polls one flag per node instead of one per worker.
                            const int active_n=al*nodes;
                            for(int j=i+nodes;j<active_n;j+=nodes)while(done[j].epoch.load(std::memory_order_acquire)!=e)_mm_pause();
                            node_done[node].epoch.store(e,std::memory_order_release);
                            continue;
                        }
#endif
                        done[i].epoch.store(e,std::memory_order_release);
                    }
                } else {
                    uint32_t seen_smt=0;int spins=0;
                    auto last_active=std::chrono::steady_clock::now();
                    while(!quit.load(std::memory_order_relaxed)) {
                        uint32_t se=smt_epoch.load(std::memory_order_acquire);
                        if(se==seen_smt) {
                            _mm_pause();
                            ++spins;
                            bool park=false;
                            const int sb=spin_budget.load(std::memory_order_relaxed);
                            if(sb<spin_limit) {
                                park=(spins>=sb);
                            } else if(smt_park_ms<=0) {
                                park=(spins>=1024);
                            } else if((spins&4095)==0) {
                                auto elapsed=std::chrono::duration_cast<std::chrono::milliseconds>(
                                    std::chrono::steady_clock::now()-last_active).count();
                                park=(elapsed>=smt_park_ms);
                            }
                            if(park) {
                                sleeping_smt.fetch_add(1,std::memory_order_seq_cst);
                                if(smt_epoch.load(std::memory_order_seq_cst)==seen_smt && !quit.load(std::memory_order_seq_cst))
                                    syscall(SYS_futex,&smt_epoch,FUTEX_WAIT_PRIVATE,seen_smt,nullptr,nullptr,0);
                                sleeping_smt.fetch_sub(1,std::memory_order_relaxed);
                                spins=0;
                            }
                            continue;
                        }
                        if(quit.load(std::memory_order_relaxed))break;
                        const uint32_t e=epoch.load(std::memory_order_relaxed);
                        const int al=active_lanes.load(std::memory_order_relaxed);
#if XTIER_LANE_TIMING
                        lane_start[i]=now_ns();
#endif
                        spins=0;current(context,node,lane,al);seen_smt=se;
                        last_active=std::chrono::steady_clock::now();
#if XTIER_LANE_TIMING
                        lane_end[i]=now_ns();
#endif
                        done[i].epoch.store(e,std::memory_order_release);
                    }
                }
            });
            dispatch(nullptr,[](void*,int,int,int){},true);
            if(affinity_error.load())throw std::runtime_error("CPU affinity rejected");
        } catch(...) {stop();throw;}
    }
    // Set before dispatching a call: how long workers keep spinning after it.
    void set_decode(bool decode){spin_budget.store(decode?spin_limit:std::min(spin_limit,prefill_spin),std::memory_order_relaxed);}
    int smt_thresh() const{return smt_route_thresh;}
    bool prestash_aborted() const{return prestash_abort.load(std::memory_order_relaxed);}
#if XTIER_LANE_TIMING
    static int64_t now_ns(){return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();}
    int64_t lane_start[128]{},lane_end[128]{};
    // per tag (phase): calls, sum of wake(mean start), first end, mean end, last end, all relative to dispatch
    double acc[4][6]{};
public:
    int tag=0;
    void report() {
        const char *names[4]={"init","gate","down","?"};
        for(int t=1;t<3;t++)if(acc[t][0]>0) {
            double c=acc[t][0];
            std::fprintf(stderr,"[lane-timing] %s calls=%.0f wake_mean=%.1fus first_end=%.1fus mean_end=%.1fus last_end=%.1fus caller_seen=%.1fus barrier_idle=%.1f%%\n",
                names[t],c,acc[t][1]/c/1e3,acc[t][2]/c/1e3,acc[t][3]/c/1e3,acc[t][4]/c/1e3,acc[t][5]/c/1e3,
                100.0*(acc[t][4]-acc[t][3])/acc[t][4]);
        }
    }
#endif
    void dispatch(void *object,Task fn,bool use_smt=true) {
#if XTIER_LANE_TIMING
        int64_t t0=now_ns();
#endif
        const bool smt=elastic_smt&&use_smt;
        const int al=(!elastic_smt||smt)?max_lanes:base_lanes;
#if !XTIER_NODE_BARRIER || XTIER_LANE_TIMING
        const int active_n=al*nodes;
#endif
        context=object;current=fn;
        active_lanes.store(al,std::memory_order_relaxed);
        uint32_t e=epoch.load(std::memory_order_relaxed)+1;
        epoch.store(e,std::memory_order_seq_cst);
        if(sleeping_base.load(std::memory_order_seq_cst)>0)
            syscall(SYS_futex,&epoch,FUTEX_WAKE_PRIVATE,elastic_smt?base_threads:threads,nullptr,nullptr,0);
        if(smt) {
            uint32_t se=smt_epoch.load(std::memory_order_relaxed)+1;
            smt_epoch.store(se,std::memory_order_seq_cst);
            if(sleeping_smt.load(std::memory_order_seq_cst)>0)
                syscall(SYS_futex,&smt_epoch,FUTEX_WAKE_PRIVATE,smt_threads,nullptr,nullptr,0);
        }
#if XTIER_NODE_BARRIER
        for(int node=0;node<nodes;node++)while(node_done[node].epoch.load(std::memory_order_acquire)!=e)_mm_pause();
#else
        for(int i=0;i<active_n;i++)while(done[i].epoch.load(std::memory_order_acquire)!=e)_mm_pause();
#endif
#if XTIER_LANE_TIMING
        int64_t seen=now_ns();
        if(object&&tag>0&&tag<3) {
            double ws=0,me=0,fe=1e18,le=0;
            for(int i=0;i<active_n;i++){double a=lane_start[i]-t0,b=lane_end[i]-t0;ws+=a;me+=b;fe=std::min(fe,b);le=std::max(le,b);}
            auto &a=acc[tag];a[0]++;a[1]+=ws/active_n;a[2]+=fe;a[3]+=me/active_n;a[4]+=le;a[5]+=seen-t0;
        }
#endif
    }
    // Interruptible physical-core dispatch for L3 pre-stash: polls *watch_next and *watch_self and aborts in ~1 us.
    int dispatch_prestash(void *object,Task fn,const uint32_t *watch_next,const uint32_t *watch_self) {
        const int al=elastic_smt?base_lanes:max_lanes;
        auto triggered=[&]() -> bool {
            return (watch_next&&__atomic_load_n(watch_next,__ATOMIC_ACQUIRE)==1)
                || (watch_self&&__atomic_load_n(watch_self,__ATOMIC_ACQUIRE)==1);
        };
        if(triggered())return 1;
        prestash_abort.store(false,std::memory_order_relaxed);
        context=object;current=fn;
        active_lanes.store(al,std::memory_order_relaxed);
        uint32_t e=epoch.load(std::memory_order_relaxed)+1;
        epoch.store(e,std::memory_order_seq_cst);
        if(sleeping_base.load(std::memory_order_seq_cst)>0)
            syscall(SYS_futex,&epoch,FUTEX_WAKE_PRIVATE,elastic_smt?base_threads:threads,nullptr,nullptr,0);
        bool aborted=false;
#if XTIER_NODE_BARRIER
        for(int node=0;node<nodes;node++) {
            while(node_done[node].epoch.load(std::memory_order_acquire)!=e) {
                if(!aborted&&triggered()) {
                    prestash_abort.store(true,std::memory_order_release);
                    aborted=true;
                }
                _mm_pause();
            }
        }
#else
        const int active_n=al*nodes;
        for(int i=0;i<active_n;i++) {
            while(done[i].epoch.load(std::memory_order_acquire)!=e) {
                if(!aborted&&triggered()) {
                    prestash_abort.store(true,std::memory_order_release);
                    aborted=true;
                }
                _mm_pause();
            }
        }
#endif
        return aborted?1:0;
    }
    int size() const{return threads;}
    int node_count() const{return nodes;}
    void stop() {
        quit.store(true,std::memory_order_seq_cst);
        epoch.fetch_add(1,std::memory_order_seq_cst);
        syscall(SYS_futex,&epoch,FUTEX_WAKE_PRIVATE,threads,nullptr,nullptr,0);
        if(elastic_smt) {
            smt_epoch.fetch_add(1,std::memory_order_seq_cst);
            syscall(SYS_futex,&smt_epoch,FUTEX_WAKE_PRIVATE,threads,nullptr,nullptr,0);
        }
        for(auto &w:workers)if(w.joinable())w.join();
    }
    ~Executor(){
#if XTIER_LANE_TIMING
        report();
#endif
        stop();std::free(scratch);}
};
std::shared_ptr<Executor> get_executor(int threads) {
    static std::mutex mutex;
    static std::weak_ptr<Executor> existing;
    std::lock_guard<std::mutex> lock(mutex);
    auto pool=existing.lock();
    if(pool && pool->size()!=threads)throw std::runtime_error("Active plans must use the same thread count");
    if(!pool){pool=std::make_shared<Executor>(threads);existing=pool;}
    return pool;
}

// Per-worker private accumulation buffer (Down), grown on demand.
float *local_buffer(size_t floats) {
    static thread_local std::vector<float> buffer;
    if(buffer.size()<floats)buffer.resize(floats);
    return buffer.data();
}

// MXFP4 uses the same E2M1 nibbles, with one UE8M0 power-of-two scale per 32.
// Build only when requested, after ISA selection; existing NVFP4 tables stay constexpr.
struct MxTables {
    alignas(64) std::array<std::array<uint16_t,16>,256> bf{};
    alignas(64) std::array<std::array<float,16>,256> fp{};
    alignas(64) std::array<std::array<uint8_t,32>,256> bytes{};
    MxTables() {
        for(int s=0;s<255;s++)for(int q=0;q<16;q++) {
            uint16_t b=tobf(std::ldexp(fp4[q],s-127));
            bf[s][q]=b; fp[s][q]=__builtin_bit_cast(float,uint32_t(b)<<16);
            bytes[s][q]=uint8_t(b);bytes[s][16+q]=uint8_t(b>>8);
        }
    }
};
const MxTables& mx_tables(){static const MxTables tables;return tables;}

// One generic implementation, specialised once at plan construction. No format branch
// or variable scale stride remains in an NVFP4 weight loop.
// cold/store.cpp's reads, handed over by the dispatch library (it owns the store): xtier_cold_read (synchronous) and
// xtier_cold_submit / xtier_cold_finish (a ticket; finish waits for every job). dispatch.cpp has the same table.
using ColdRead=int(*)(void*,int,const int*,const long long*,void*const*,const size_t*,int);
using ColdSubmit=void*(*)(void*,int,const int*,const long long*,void*const*,const size_t*,int,const int*,int);
using ColdFinish=int(*)(void*,void*);
struct ColdIO {ColdRead read;ColdSubmit submit;ColdFinish finish;};
struct PlanBase {
    virtual ~PlanBase()=default;
    virtual int forward(int,int,const uint16_t*,const int32_t*,const float*,float*)=0;
    virtual int forward_decode(int,int,const uint16_t*,const int32_t*,const float*,float*)=0;
    virtual int prestash_l3(const int32_t*,int,const uint32_t*,const uint32_t*)=0;
    virtual void set_read_only(bool)=0;
    virtual void timings(double*)=0;
    virtual void shape(int*) const=0;
    virtual int localize()=0;
    virtual int node_count() const=0;
    virtual void shard(int,void**,size_t*) const=0;
    virtual void set_swiglu(float alpha,float beta)=0;
    virtual void set_situ(float gate_cap,float up_cap)=0;
    virtual int place(int expert,int slot)=0;
    virtual int slot_table(int32_t *table)=0;
    virtual int slot_pieces(int slot,int node,void **pointers,size_t *bytes) const=0;
    virtual int attach_cold(void *store,const ColdIO *io,const int32_t *files,const long long *offsets,const float *scores,
                            float half_life)=0;
    virtual int pin(int expert)=0;
    virtual void unpin(int slot)=0;
    virtual void cold_stats(double *out)=0;
    virtual void tail_stats(double *out)=0;
    virtual int compress_scales()=0;
    virtual int scales_compressed() const=0;
    virtual int scale_group() const=0;
    virtual int decode_scales(int slot,int node,int piece,uint8_t *dst,size_t dst_bytes) const=0;
    virtual int pack_chunk(int e0,int e1,int up_first,int interleave_scales,
                           uint8_t *dst_w13,uint8_t *dst_w2,uint8_t *dst_s13,uint8_t *dst_s2) const=0;
};
template<int FMT> class Plan: public PlanBase {
    static constexpr int scale_format=FMT,scale_shift=(FMT==0)?4:5,weight_shift=(FMT==2)?0:1;
    const std::array<uint16_t,16>* bf_table=lut.data();
#if XTIER_AVX512
    const std::array<float,16>* fp_table=flut.data();
    __m512bh unpack(const uint8_t* p,const uint8_t* s) const {
        if constexpr(FMT==2)return ::unpack_mxfp8(p,s);
        else if constexpr(FMT==1)return ::unpack(p,s,bf_table,true);
        else return ::unpack(p,s);
    }
    void unpack_f32(const uint8_t* p,const uint8_t* s,__m512& a,__m512& b) const {
        if constexpr(FMT==2)::unpack_mxfp8_f32(p,s,a,b);
        else if constexpr(FMT==1)::unpack_f32(p,s,a,b,fp_table,true);
        else ::unpack_f32(p,s,a,b);
    }
#else
    const std::array<uint8_t,32>* byte_table=blut.data();
    void unpack32(const uint8_t* p,const uint8_t* s,__m256 w[4]) const {
        if constexpr(FMT==2)::unpack32_mxfp8(p,s,w);
        else if constexpr(FMT==1)::unpack32(p,s,w,byte_table,true);
        else ::unpack32(p,s,w);
    }
#endif
    void copy_scales(uint8_t* dst,const uint8_t* src,size_t count) {
        std::memcpy(dst,src,count);
    }
    int hidden,inter,experts;
    float swiglu_limit;
    // GPT-OSS SwiGLU (MiniMax M3): gate*sigmoid(alpha*gate)*(up+beta) after the clamp; 1 / 0 = the plain SiLU path
    float swiglu_alpha=1.f,swiglu_beta=0.f;
    void set_swiglu(float alpha,float beta) override {swiglu_alpha=alpha;swiglu_beta=beta;}
    // Soft-capped SiTU (Inkling-2): (gcap*tanh(g/gcap))*sigmoid(g)*(ucap*tanh(u/ucap)); 0/0 disables
    float situ_gate_cap=0.f,situ_up_cap=0.f;
    void set_situ(float gcap,float ucap) override {situ_gate_cap=gcap;situ_up_cap=ucap;}
    std::shared_ptr<Executor> pool;
    std::vector<Shard> shards;  // one per worker node
    // RAM slots (xtier_create4, cold experts on NVMe): the shards hold `slots` experts' weights; slot_of[e] is expert
    // e's slot, -1 while it is only on NVMe. Without them slots == experts and slot e holds expert e.
    int slots=0;
    std::vector<int32_t> slot_of,expert_of;
    // Cold experts (xtier_cold_attach): every expert's record on NVMe (file, offset; file -1: it never leaves RAM). A
    // forward first reads the experts it routes to that are not in RAM (ensure_resident). resident_lock guards the
    // tables against the pins of readers on other threads; the forward itself is the only writer.
    void *cold_store=nullptr;
    ColdIO cold_io{};
    bool cold_overlap=true;           // XTIER_COLD_OVERLAP: a forward computes the experts in RAM while it reads the others
    std::vector<int> cold_taken;      // the slots the reads in flight land in
    std::vector<int32_t> cold_split;  // the routes of the two passes
    std::vector<float> cold_late;     // the second pass's output
    std::vector<int32_t> cold_file,pins;   // cold_file, cold_offset: per expert, node part and unit
    int cold_units=1;                      // XTIER_COLD_UNITS: a node part's units on the drives (1 or 3)
    bool stored(int e) const {return cold_file[size_t(e)*nodes*cold_units]>=0;}
    // XTIER_TAIL_SKIP (0: off; changes the output): see tail_skip. Counts: decode-path calls it looked at, the distinct
    // experts they routed to here, the ones it left out, of those the ones not in RAM (reads saved)
    int tail_rank=0,tail_total=0,tail_tokens=8;   // K, N of XTIER_TAIL_SKIP=K/N
    long long tail_calls=0,tail_experts=0,tail_skipped=0,cold_tail_skipped=0;
    std::vector<int32_t> tail_ids;
    std::vector<int> tail_min;
    std::vector<long long> cold_offset,cold_mark,cold_stamp;
    std::vector<double> cold_score;
    std::vector<int> cold_used,cold_miss;
    double cold_log=0;                       // log of the per-forward decay
    long long cold_forwards=0,cold_loads=0;
    double cold_seconds=0;
    long long cold_small_forwards=0,cold_small_loads=0;   // the forwards of at most DECODE_M tokens (decode calls)
    double cold_small_seconds=0;
    std::mutex resident_lock;
    int nodes=4;
    std::vector<float> globals13,globals2;
    int phase=0,m=0,groups_n=0;
    const uint8_t *source13,*source2,*scale13,*scale2;
    const uint16_t *input=nullptr;
    float *output=nullptr,*mid=nullptr;
    // Decode (m<=DECODE_M) intermediate, per plan: a buffer shared across layers would
    // be rewritten by the next layer's Gate while every core still holds its lines from
    // this layer's Down, costing cross-node invalidations on every store (~2% at M=4).
    std::unique_ptr<float,decltype(&std::free)> decode_mid{nullptr,&std::free};
    std::vector<Group> groups;
    std::mutex call_lock;
    double last_times[2]{};
    bool read_only=false;  // bench probe: stream the same bytes without computing
    // XTIER_DOWN_BF16=1: the Gate epilogue rounds the intermediate to BF16 and Down uses
    // BF16 dot products (FP32 accumulation). Still finer than the FP8 activations of the
    // DeepSeek V4 reference; off by default (Qwen3.8 keeps the FP32 path bit for bit).
    bool down_bf16=false;
    bool nvfp4_ymm=true;
    bool s2b_active=false;
    int s2b_g_chunks=0,s2b_g_cstride=0,s2b_g_rstride=0;
    int s2b_d_chunks=0,s2b_d_cstride=0,s2b_d_rstride=0;
    int32_t prestash_list[16]{};
    int prestash_n=0;
    // XTIER_DYNAMIC=1|2 (decode, m<=DECODE_M): workers of a node claim Gate/Down row chunks
    // from a node-local counter instead of a fixed equal share. Workers sharing a core
    // (SMT) or a busier node no longer hold the whole phase: measured 11-31% idle at the
    // phase barriers with 112 threads. Row results and the expert order of every output
    // element are unchanged, so outputs stay bit for bit identical.
    // =2 (guided): a claim takes max(grain, remaining/(2*lanes)) rows, so chunks start
    // long (contiguous weight streams for the prefetcher) and shrink towards the end.
    int dynamic=0,gate_grain=8,down_grain=4;  // smallest chunks (microkernel row multiples)
    struct alignas(64) Counter {std::atomic<int> v{0};};
    std::array<Counter,MAX_NODES> next_row;
    // Claims [begin, begin+size) of this node's `total` rows; size is a multiple of `unit`.
    int claim(int node,int total,int grain,int unit,int lanes,int &begin) {
        auto &c=next_row[node].v;
        if(dynamic==1) {
            begin=c.fetch_add(grain,std::memory_order_relaxed);
            return begin<total?std::min(grain,total-begin):0;
        }
        int q=c.load(std::memory_order_relaxed);
        while(q<total) {
            int size=std::max(grain,(total-q)/(2*lanes)/unit*unit);
            if(c.compare_exchange_weak(q,q+size,std::memory_order_relaxed)){begin=q;return std::min(size,total-q);}
        }
        return 0;
    }

    void initialize_shard(int node) {
        const size_t H=hidden,I=inter,IN=I/nodes,HN=H/nodes;auto &s=shards[node];
        for(size_t slot=0;slot<size_t(slots);slot++) {
            const size_t e=size_t(expert_of[slot]),gi=slot*IN,di=slot*HN;
            size_t srcg=e*2*I+node*IN,srcu=srcg+I;
            size_t srcd=e*H+node*HN;
            std::memcpy(s.gate.get()+gi*(H>>weight_shift),source13+srcg*(H>>weight_shift),IN*(H>>weight_shift));
            std::memcpy(s.up.get()+gi*(H>>weight_shift),source13+srcu*(H>>weight_shift),IN*(H>>weight_shift));
            copy_scales(s.sg.get()+gi*(H>>scale_shift),scale13+srcg*(H>>scale_shift),IN*(H>>scale_shift));
            copy_scales(s.su.get()+gi*(H>>scale_shift),scale13+srcu*(H>>scale_shift),IN*(H>>scale_shift));
            std::memcpy(s.down.get()+di*(I>>weight_shift),source2+srcd*(I>>weight_shift),HN*(I>>weight_shift));
            copy_scales(s.sd.get()+di*(I>>scale_shift),scale2+srcd*(I>>scale_shift),HN*(I>>scale_shift));
        }
    }

    int group_expert(int g) const {return groups[g].expert;}
    static inline float activate_val(float gate,float up,float limit,bool oai,float alpha,float beta,bool situ,float gcap,float ucap) {
        if(limit>0.f) {
            up=std::min(std::max(up,-limit),limit);
            gate=std::min(gate,limit);
        }
        if(situ) {
            float sig=1.f/(1.f+std::exp(-gate));
            float gc=gcap>0.f?gcap*std::tanh(gate/gcap):gate;
            float uc=ucap>0.f?ucap*std::tanh(up/ucap):up;
            return gc*sig*uc;
        }
        return oai?(gate/(1.f+std::exp(-alpha*gate)))*(up+beta):(gate/(1.f+std::exp(-gate)))*up;
    }
#if XTIER_AVX512
    // HC/IC: compile-time H and I for specialised shapes, 0 = runtime values.
    template<int M,int HC,int IC> void gate_rows(int node,int g,int begin,int end) {
        const int H=HC?HC:hidden,I=IC?IC:inter,IN=I/nodes;
        // Locals: stores into the intermediate must not force reloads of float members.
        float *__restrict const out_mid=mid;const float limit=swiglu_limit;
        const float alpha=swiglu_alpha,beta=swiglu_beta;const bool oai=alpha!=1.f||beta!=0.f;
        const float gcap=situ_gate_cap,ucap=situ_up_cap;const bool situ=gcap>0.f||ucap>0.f;
        const float scale_gate=globals13[2*group_expert(g)],scale_up=globals13[2*group_expert(g)+1];
        const auto &s=shards[node];const auto &group=groups[g];const size_t slot=size_t(group.slot);
        const uint16_t *xs[M];for(int t=0;t<M;t++)xs[t]=input+size_t(group.token[t])*H;
#if defined(__AVX512VL__) && defined(__AVX512VBMI__) && XTIER_VBMI_UNPACK
        if constexpr(FMT==0&&M<=4) {
            if(nvfp4_ymm) {
                const uint8_t *gp=s.gate.get(),*up=s.up.get(),*sgp=s.sg.get(),*sup=s.su.get();
                auto emit=[&](int r,int t,float gv,float uv) {
                    float value=activate_val(gv*scale_gate,uv*scale_up,limit,oai,alpha,beta,situ,gcap,ucap);
                    size_t at=(size_t(group.row)+t)*I+node*IN+r;
                    if(down_bf16)reinterpret_cast<uint16_t*>(out_mid)[at]=tobf(value);
                    else out_mid[at]=value;
                };
                if constexpr(M==1) {
                    for(int r=begin;r<end;r+=2) {
                        __m256 ag0=_mm256_setzero_ps(),au0=_mm256_setzero_ps(),ag1=_mm256_setzero_ps(),au1=_mm256_setzero_ps();
                        const size_t b0=slot*IN+r,b1=b0+1;
                        const uint8_t *g0=gp+b0*(H>>1),*u0=up+b0*(H>>1),*sg0=sgp+b0*(H>>4),*su0=sup+b0*(H>>4);
                        const uint8_t *g1=gp+b1*(H>>1),*u1=up+b1*(H>>1),*sg1=sgp+b1*(H>>4),*su1=sup+b1*(H>>4);
                        for(int c=0;c<H;c+=16) {
                            __m256bh xv=(__m256bh)_mm256_loadu_si256((const __m256i*)(xs[0]+c));
                            const int sb=c>>4,wb=c>>1;
                            ag0=_mm256_dpbf16_ps(ag0,unpack_nvfp4_ymm(g0+wb,sg0[sb]),xv);
                            au0=_mm256_dpbf16_ps(au0,unpack_nvfp4_ymm(u0+wb,su0[sb]),xv);
                            ag1=_mm256_dpbf16_ps(ag1,unpack_nvfp4_ymm(g1+wb,sg1[sb]),xv);
                            au1=_mm256_dpbf16_ps(au1,unpack_nvfp4_ymm(u1+wb,su1[sb]),xv);
                        }
                        alignas(16) float v[4];_mm_store_ps(v,hsum4_ps_ymm(ag0,ag1,au0,au1));
                        emit(r,0,v[0],v[2]);emit(r+1,0,v[1],v[3]);
                    }
                    return;
                } else if constexpr(M==2) {
                    int r=begin;
                    for(;r+4<=end;r+=4) {
                        __m256 ag[4][2],au[4][2];
                        for(int j=0;j<4;j++)for(int t=0;t<2;t++){ag[j][t]=_mm256_setzero_ps();au[j][t]=_mm256_setzero_ps();}
                        const uint8_t *gw[4],*uw[4],*gs[4],*us[4];
                        for(int j=0;j<4;j++){size_t b=slot*IN+r+j;gw[j]=gp+b*(H>>1);uw[j]=up+b*(H>>1);gs[j]=sgp+b*(H>>4);us[j]=sup+b*(H>>4);}
                        for(int c=0;c<H;c+=16) {
                            __m256bh x0=(__m256bh)_mm256_loadu_si256((const __m256i*)(xs[0]+c));
                            __m256bh x1=(__m256bh)_mm256_loadu_si256((const __m256i*)(xs[1]+c));
                            const int sb=c>>4,wb=c>>1;
                            for(int j=0;j<4;j++) {
                                __m256bh a=unpack_nvfp4_ymm(gw[j]+wb,gs[j][sb]);
                                __m256bh b=unpack_nvfp4_ymm(uw[j]+wb,us[j][sb]);
                                ag[j][0]=_mm256_dpbf16_ps(ag[j][0],a,x0);ag[j][1]=_mm256_dpbf16_ps(ag[j][1],a,x1);
                                au[j][0]=_mm256_dpbf16_ps(au[j][0],b,x0);au[j][1]=_mm256_dpbf16_ps(au[j][1],b,x1);
                            }
                        }
                        for(int t=0;t<2;t++) {
                            alignas(16) float gv[4],uv[4];
                            _mm_store_ps(gv,hsum4_ps_ymm(ag[0][t],ag[1][t],ag[2][t],ag[3][t]));
                            _mm_store_ps(uv,hsum4_ps_ymm(au[0][t],au[1][t],au[2][t],au[3][t]));
                            for(int j=0;j<4;j++)emit(r+j,t,gv[j],uv[j]);
                        }
                    }
                    for(;r<end;r+=2) {
                        __m256 ag[2][2],au[2][2];
                        for(int j=0;j<2;j++)for(int t=0;t<2;t++){ag[j][t]=_mm256_setzero_ps();au[j][t]=_mm256_setzero_ps();}
                        for(int c=0;c<H;c+=16) {
                            __m256bh x0=(__m256bh)_mm256_loadu_si256((const __m256i*)(xs[0]+c));
                            __m256bh x1=(__m256bh)_mm256_loadu_si256((const __m256i*)(xs[1]+c));
                            const int sb=c>>4,wb=c>>1;
                            for(int j=0;j<2;j++) {
                                size_t b=slot*IN+r+j;
                                __m256bh a=unpack_nvfp4_ymm(gp+b*(H>>1)+wb,sgp[b*(H>>4)+sb]);
                                __m256bh bu=unpack_nvfp4_ymm(up+b*(H>>1)+wb,sup[b*(H>>4)+sb]);
                                ag[j][0]=_mm256_dpbf16_ps(ag[j][0],a,x0);ag[j][1]=_mm256_dpbf16_ps(ag[j][1],a,x1);
                                au[j][0]=_mm256_dpbf16_ps(au[j][0],bu,x0);au[j][1]=_mm256_dpbf16_ps(au[j][1],bu,x1);
                            }
                        }
                        for(int t=0;t<2;t++) {
                            alignas(16) float v[4];_mm_store_ps(v,hsum4_ps_ymm(ag[0][t],ag[1][t],au[0][t],au[1][t]));
                            emit(r,t,v[0],v[2]);emit(r+1,t,v[1],v[3]);
                        }
                    }
                    return;
                } else {
                    for(int r=begin;r<end;r+=2) {
                        __m256 ag[2][M],au[2][M];
                        for(int j=0;j<2;j++)for(int t=0;t<M;t++){ag[j][t]=_mm256_setzero_ps();au[j][t]=_mm256_setzero_ps();}
                        for(int c=0;c<H;c+=16) {
                            __m256bh xv[M];for(int t=0;t<M;t++)xv[t]=(__m256bh)_mm256_loadu_si256((const __m256i*)(xs[t]+c));
                            const int sb=c>>4,wb=c>>1;
                            for(int j=0;j<2;j++) {
                                size_t b=slot*IN+r+j;
                                __m256bh a=unpack_nvfp4_ymm(gp+b*(H>>1)+wb,sgp[b*(H>>4)+sb]);
                                __m256bh bu=unpack_nvfp4_ymm(up+b*(H>>1)+wb,sup[b*(H>>4)+sb]);
                                for(int t=0;t<M;t++){ag[j][t]=_mm256_dpbf16_ps(ag[j][t],a,xv[t]);au[j][t]=_mm256_dpbf16_ps(au[j][t],bu,xv[t]);}
                            }
                        }
                        for(int t=0;t<M;t++) {
                            alignas(16) float v[4];_mm_store_ps(v,hsum4_ps_ymm(ag[0][t],ag[1][t],au[0][t],au[1][t]));
                            emit(r,t,v[0],v[2]);emit(r+1,t,v[1],v[3]);
                        }
                    }
                    return;
                }
            }
        }
#endif
        // Rows per iteration: 2 up to XTIER_WIDE_ROWS_M (default 2, avoiding ZMM/GP spills
        // at M=3..6), 1 beyond. Row results do not depend on R.
        constexpr int R=(M<=XTIER_WIDE_ROWS_M)?2:1;
        alignas(32) uint8_t sg_dec[FMT==1?R:1][FMT==1?1024:1];
        alignas(32) uint8_t su_dec[FMT==1?R:1][FMT==1?1024:1];
        (void)sg_dec;(void)su_dec;
        for(int r=begin;r<end;r+=R) {
            __m512 ag[R][M],au[R][M];
            for(int j=0;j<R;j++)for(int t=0;t<M;t++){ag[j][t]=_mm512_setzero_ps();au[j][t]=_mm512_setzero_ps();}
            const uint8_t *sg_row[R],*su_row[R];
            for(int j=0;j<R;j++) {
                size_t base=slot*IN+r+j;
                if constexpr(FMT==1) {
                    if(s2b_active) {
                        s2b_decode_row(s.sg.get()+base*s2b_g_rstride,s.esc_g.get(),sg_dec[j],H>>5,s2b_g_chunks,s2b_g_cstride);
                        s2b_decode_row(s.su.get()+base*s2b_g_rstride,s.esc_u.get(),su_dec[j],H>>5,s2b_g_chunks,s2b_g_cstride);
                        sg_row[j]=sg_dec[j];su_row[j]=su_dec[j];
                    } else {
                        sg_row[j]=s.sg.get()+base*(H>>scale_shift);su_row[j]=s.su.get()+base*(H>>scale_shift);
                    }
                } else {
                    sg_row[j]=s.sg.get()+base*(H>>scale_shift);su_row[j]=s.su.get()+base*(H>>scale_shift);
                }
            }
            for(int c=0;c<H;c+=32) {
                __m512bh x[M];for(int t=0;t<M;t++)x[t]=(__m512bh)_mm512_loadu_si512(xs[t]+c);
                for(int j=0;j<R;j++) {
                    size_t base=slot*IN+r+j;
                    __m512bh a=unpack(s.gate.get()+base*(H>>weight_shift)+(c>>weight_shift),sg_row[j]+(c>>scale_shift));
                    __m512bh b=unpack(s.up.get()+base*(H>>weight_shift)+(c>>weight_shift),su_row[j]+(c>>scale_shift));
                    for(int t=0;t<M;t++) {
                        ag[j][t]=_mm512_dpbf16_ps(ag[j][t],a,x[t]);au[j][t]=_mm512_dpbf16_ps(au[j][t],b,x[t]);
                    }
                }
            }
            // Reduce all ZMM accumulators to scalars before calling libm std::exp/tanh so the
            // compiler never spills 512-bit ZMM registers across ABI calls (bitwise identical).
            float gv[R][M],uv[R][M];
            for(int j=0;j<R;j++)for(int t=0;t<M;t++) {
                gv[j][t]=_mm512_reduce_add_ps(ag[j][t])*scale_gate;
                uv[j][t]=_mm512_reduce_add_ps(au[j][t])*scale_up;
            }
            for(int j=0;j<R;j++)for(int t=0;t<M;t++) {
                float gate=gv[j][t],up=uv[j][t];
                if(limit>0.f) {
                    // Clamped SwiGLU (DeepSeek V4 Expert): up to [-L,L], gate to (-inf,L].
                    up=std::min(std::max(up,-limit),limit);
                    gate=std::min(gate,limit);
                }
                float value;
                if(situ) {
                    float sig=1.f/(1.f+std::exp(-gate));
                    float gc=gcap>0.f?gcap*std::tanh(gate/gcap):gate;
                    float uc=ucap>0.f?ucap*std::tanh(up/ucap):up;
                    value=gc*sig*uc;
                } else {
                    value=oai?(gate/(1.f+std::exp(-alpha*gate)))*(up+beta):(gate/(1.f+std::exp(-gate)))*up;
                }
                size_t at=(size_t(group.row)+t)*I+node*IN+r+j;
                if(down_bf16)reinterpret_cast<uint16_t*>(out_mid)[at]=tobf(value);
                else out_mid[at]=value;
            }
        }
    }

    template<int M,int HC,int IC> void down_rows_bf16(int node,int g,int begin,int end,float *destination) {
        const int H=HC?HC:hidden,I=IC?IC:inter,HN=H/nodes;
        const auto &s=shards[node];const auto &group=groups[g];int e=group.expert;const size_t slot=size_t(group.slot);
        const uint16_t *__restrict const in_mid=reinterpret_cast<const uint16_t*>(mid);const float scale=globals2[e];
        float *__restrict const out=destination?destination:output;
        float route[M];int token[M];for(int t=0;t<M;t++){route[t]=group.route[t];token[t]=group.token[t];}
#if defined(__AVX512VL__) && defined(__AVX512VBMI__) && XTIER_VBMI_UNPACK
        if constexpr(FMT==0&&M<=4) {
            if(nvfp4_ymm&&((end-begin)&3)==0) {
                const uint8_t *dp=s.down.get(),*sdp=s.sd.get();
                for(int r=begin;r<end;r+=4) {
                    __m256 acc[4][M];
                    for(int j=0;j<4;j++)for(int t=0;t<M;t++)acc[j][t]=_mm256_setzero_ps();
                    const uint8_t *dw[4],*ds[4];
                    for(int j=0;j<4;j++){size_t b=slot*HN+r+j;dw[j]=dp+b*(I>>1);ds[j]=sdp+b*(I>>4);}
                    for(int c=0;c<I;c+=16) {
                        __m256bh xv[M];
                        for(int t=0;t<M;t++)xv[t]=(__m256bh)_mm256_loadu_si256((const __m256i*)(in_mid+(size_t(group.row)+t)*I+c));
                        const int sb=c>>4,wb=c>>1;
                        for(int j=0;j<4;j++) {
                            __m256bh w=unpack_nvfp4_ymm(dw[j]+wb,ds[j][sb]);
                            for(int t=0;t<M;t++)acc[j][t]=_mm256_dpbf16_ps(acc[j][t],w,xv[t]);
                        }
                    }
                    for(int t=0;t<M;t++) {
                        alignas(16) float v[4];
                        _mm_store_ps(v,hsum4_ps_ymm(acc[0][t],acc[1][t],acc[2][t],acc[3][t]));
                        const float sr=scale*route[t];
                        float *dst=out+size_t(token[t])*H+node*HN+r;
                        for(int j=0;j<4;j++)dst[j]+=v[j]*sr;
                    }
                }
                return;
            }
        }
#endif
        constexpr int R=M<=4?XTIER_DOWN_R4:(M<=XTIER_WIDE_ROWS_M?2:1);
        alignas(32) uint8_t sd_dec[FMT==1?R:1][FMT==1?1024:1];
        (void)sd_dec;
        for(int r=begin;r<end;r+=R) {
            __m512 acc[R][M];for(int j=0;j<R;j++)for(int t=0;t<M;t++)acc[j][t]=_mm512_setzero_ps();
            const uint8_t *sd_row[R];
            for(int j=0;j<R;j++) {
                size_t base=slot*HN+r+j;
                if constexpr(FMT==1) {
                    if(s2b_active) {
                        s2b_decode_row(s.sd.get()+base*s2b_d_rstride,s.esc_d.get(),sd_dec[j],I>>5,s2b_d_chunks,s2b_d_cstride);
                        sd_row[j]=sd_dec[j];
                    } else sd_row[j]=s.sd.get()+base*(I>>scale_shift);
                } else sd_row[j]=s.sd.get()+base*(I>>scale_shift);
            }
            for(int c=0;c<I;c+=32) {
                __m512bh x[M];
                for(int t=0;t<M;t++)x[t]=(__m512bh)_mm512_loadu_si512(in_mid+(size_t(group.row)+t)*I+c);
                for(int j=0;j<R;j++) {
                    size_t base=slot*HN+r+j;
                    __m512bh w=unpack(s.down.get()+base*(I>>weight_shift)+(c>>weight_shift),sd_row[j]+(c>>scale_shift));
                    for(int t=0;t<M;t++)acc[j][t]=_mm512_dpbf16_ps(acc[j][t],w,x[t]);
                }
            }
            for(int j=0;j<R;j++)for(int t=0;t<M;t++) {
                float val=_mm512_reduce_add_ps(acc[j][t])*scale;
                out[size_t(token[t])*H+node*HN+r+j]+=val*route[t];
            }
        }
    }

    template<int M,int HC,int IC> void down_rows(int node,int g,int begin,int end,float *destination=nullptr) {
        if(down_bf16){down_rows_bf16<M,HC,IC>(node,g,begin,end,destination);return;}
        const int H=HC?HC:hidden,I=IC?IC:inter,HN=H/nodes;
        const auto &s=shards[node];const auto &group=groups[g];int e=group.expert;const size_t slot=size_t(group.slot);
        const float *__restrict const in_mid=mid;const float scale=globals2[e];
        float *__restrict const out=destination?destination:output;
        float route[M];int token[M];for(int t=0;t<M;t++){route[t]=group.route[t];token[t]=group.token[t];}
        constexpr int R=M<=4?XTIER_DOWN_R4:(M<=XTIER_WIDE_ROWS_M?2:1);
        alignas(32) uint8_t sd_dec[FMT==1?R:1][FMT==1?1024:1];
        (void)sd_dec;
        for(int r=begin;r<end;r+=R) {
            __m512 acc[R][M];for(int j=0;j<R;j++)for(int t=0;t<M;t++)acc[j][t]=_mm512_setzero_ps();
            const uint8_t *sd_row[R];
            for(int j=0;j<R;j++) {
                size_t base=slot*HN+r+j;
                if constexpr(FMT==1) {
                    if(s2b_active) {
                        s2b_decode_row(s.sd.get()+base*s2b_d_rstride,s.esc_d.get(),sd_dec[j],I>>5,s2b_d_chunks,s2b_d_cstride);
                        sd_row[j]=sd_dec[j];
                    } else sd_row[j]=s.sd.get()+base*(I>>scale_shift);
                } else sd_row[j]=s.sd.get()+base*(I>>scale_shift);
            }
            for(int c=0;c<I;c+=32) {
                __m512 xl[M],xh[M];for(int t=0;t<M;t++) {
                    const float *row=in_mid+(size_t(group.row)+t)*I;
                    xl[t]=_mm512_loadu_ps(row+c);xh[t]=_mm512_loadu_ps(row+c+16);
                }
                for(int j=0;j<R;j++) {
                    size_t base=slot*HN+r+j;
                    __m512 lo,hi;
#if XTIER_DOWN_F32_LUT
                    unpack_f32(s.down.get()+base*(I>>weight_shift)+(c>>weight_shift),sd_row[j]+(c>>scale_shift),lo,hi);
#else
                    asfloat(unpack(s.down.get()+base*(I>>weight_shift)+(c>>weight_shift),sd_row[j]+(c>>scale_shift)),lo,hi);
#endif
                    for(int t=0;t<M;t++) {
                        acc[j][t]=_mm512_fmadd_ps(lo,xl[t],acc[j][t]);
                        acc[j][t]=_mm512_fmadd_ps(hi,xh[t],acc[j][t]);
                    }
                }
            }
            for(int j=0;j<R;j++)for(int t=0;t<M;t++) {
                float val=_mm512_reduce_add_ps(acc[j][t])*scale;
                out[size_t(token[t])*H+node*HN+r+j]+=val*route[t];
            }
        }
    }
#else
    // AVX2 (16 YMM registers): FP32 weights from the table, BF16 inputs widened, FMA into
    // FP32. Products are exact (<=6 significant weight bits x 8 input bits), so only the
    // summation order differs from the AVX512 BF16 dot products. R rows x MT tokens
    // (tokens t0.. of the group) per iteration; S=2 keeps the low and high eight weights
    // of a block in separate accumulators (two FMA chains) where registers allow.
    template<int R,int MT,int S,int HC,int IC> void gate_core(int node,int g,int begin,int end,int t0) {
        static_assert(R==1||MT==1,"two rows per iteration only for one token");
        const int H=HC?HC:hidden,I=IC?IC:inter,IN=I/nodes;
        float *__restrict const out_mid=mid;const float limit=swiglu_limit;const bool round=down_bf16;
        const float alpha=swiglu_alpha,beta=swiglu_beta;const bool oai=alpha!=1.f||beta!=0.f;
        const float gcap=situ_gate_cap,ucap=situ_up_cap;const bool situ=gcap>0.f||ucap>0.f;
        const float scale_gate=globals13[2*group_expert(g)],scale_up=globals13[2*group_expert(g)+1];
        const auto &s=shards[node];const auto &group=groups[g];const size_t slot=size_t(group.slot);
        const uint16_t *x1=input+size_t(group.token[t0])*H;
        // Several tokens: FP32 inputs once per call (thread-local), read by the FMAs from cache,
        // so the registers hold one row's weights and the accumulators only.
        const float *xf=nullptr;
        if constexpr(MT>1) {
            static thread_local std::vector<float> buffer;
            if(buffer.size()<size_t(MT)*H)buffer.resize(size_t(MT)*H);
            for(int t=0;t<MT;t++) {
                const uint16_t *src=input+size_t(group.token[t0+t])*H;float *dst=buffer.data()+size_t(t)*H;
                for(int c=0;c<H;c+=16){__m256 lo,hi;bf16x16(src+c,lo,hi);_mm256_storeu_ps(dst+c,lo);_mm256_storeu_ps(dst+c+8,hi);}
            }
            xf=buffer.data();
        }
        alignas(32) uint8_t sg_dec[FMT==1?R:1][FMT==1?1024:1];
        alignas(32) uint8_t su_dec[FMT==1?R:1][FMT==1?1024:1];
        (void)sg_dec;(void)su_dec;
        for(int r=begin;r<end;r+=R) {
            __m256 ag[R*MT*S],au[R*MT*S];
            for(int q=0;q<R*MT*S;q++){ag[q]=_mm256_setzero_ps();au[q]=_mm256_setzero_ps();}
            const uint8_t *gw[R],*uw[R],*gs[R],*us[R];
            for(int j=0;j<R;j++) {
                size_t base=slot*IN+r+j;
                gw[j]=s.gate.get()+base*(H>>weight_shift);uw[j]=s.up.get()+base*(H>>weight_shift);
                if constexpr(FMT==1) {
                    if(s2b_active) {
                        s2b_decode_row(s.sg.get()+base*s2b_g_rstride,s.esc_g.get(),sg_dec[j],H>>5,s2b_g_chunks,s2b_g_cstride);
                        s2b_decode_row(s.su.get()+base*s2b_g_rstride,s.esc_u.get(),su_dec[j],H>>5,s2b_g_chunks,s2b_g_cstride);
                        gs[j]=sg_dec[j];us[j]=su_dec[j];
                    } else {
                        gs[j]=s.sg.get()+base*(H>>scale_shift);us[j]=s.su.get()+base*(H>>scale_shift);
                    }
                } else {
                    gs[j]=s.sg.get()+base*(H>>scale_shift);us[j]=s.su.get()+base*(H>>scale_shift);
                }
            }
            for(int c=0;c<H;c+=32) {
                __m256 x[4];
                if constexpr(MT==1){bf16x16(x1+c,x[0],x[1]);bf16x16(x1+c+16,x[2],x[3]);}
                for(int j=0;j<R;j++) {
                    // Per accumulator the FMAs run block by block, low then high eight weights.
                    __m256 w[4];
                    unpack32(gw[j]+(c>>weight_shift),gs[j]+(c>>scale_shift),w);
                    for(int t=0;t<MT;t++) {
                        __m256 *ga=ag+(j*MT+t)*S;
                        for(int k=0;k<4;k++) {
                            __m256 xk;
                            if constexpr(MT==1)xk=x[k];else xk=_mm256_loadu_ps(xf+size_t(t)*H+c+8*k);
                            ga[(k&1)*(S-1)]=_mm256_fmadd_ps(w[k],xk,ga[(k&1)*(S-1)]);
                        }
                    }
                    unpack32(uw[j]+(c>>weight_shift),us[j]+(c>>scale_shift),w);
                    for(int t=0;t<MT;t++) {
                        __m256 *ua=au+(j*MT+t)*S;
                        for(int k=0;k<4;k++) {
                            __m256 xk;
                            if constexpr(MT==1)xk=x[k];else xk=_mm256_loadu_ps(xf+size_t(t)*H+c+8*k);
                            ua[(k&1)*(S-1)]=_mm256_fmadd_ps(w[k],xk,ua[(k&1)*(S-1)]);
                        }
                    }
                }
            }
            for(int j=0;j<R;j++)for(int t=0;t<MT;t++) {
                const __m256 *ga=ag+(j*MT+t)*S,*ua=au+(j*MT+t)*S;
                float gate=hsum(S==2?_mm256_add_ps(ga[0],ga[1]):ga[0])*scale_gate;
                float up=hsum(S==2?_mm256_add_ps(ua[0],ua[1]):ua[0])*scale_up;
                if(limit>0.f) {
                    up=std::min(std::max(up,-limit),limit);
                    gate=std::min(gate,limit);
                }
                float value;
                if(situ) {
                    float sig=1.f/(1.f+std::exp(-gate));
                    float gc=gcap>0.f?gcap*std::tanh(gate/gcap):gate;
                    float uc=ucap>0.f?ucap*std::tanh(up/ucap):up;
                    value=gc*sig*uc;
                } else {
                    value=oai?(gate/(1.f+std::exp(-alpha*gate)))*(up+beta):(gate/(1.f+std::exp(-gate)))*up;
                }
                // The intermediate stays FP32 here; XTIER_DOWN_BF16 rounds its values only.
                out_mid[(size_t(group.row)+t0+t)*I+node*IN+r+j]=round?round_bf16(value):value;
            }
        }
    }
    template<int M,int HC,int IC> void gate_rows(int node,int g,int begin,int end) {
        if constexpr(M==1)gate_core<2,1,2,HC,IC>(node,g,begin,end,0);
        else if constexpr(M<=4)gate_core<1,M,1,HC,IC>(node,g,begin,end,0);
        else {gate_core<1,4,1,HC,IC>(node,g,begin,end,0);gate_core<1,M-4,1,HC,IC>(node,g,begin,end,4);}
    }
    template<int R,int MT,int S,int HC,int IC> void down_core(int node,int g,int begin,int end,float *__restrict out,int t0) {
        const int H=HC?HC:hidden,I=IC?IC:inter,HN=H/nodes;
        const auto &s=shards[node];const auto &group=groups[g];int e=group.expert;const size_t slot=size_t(group.slot);
        const float scale=globals2[e];
        float route[MT];int token[MT];const float *rows[MT];
        for(int t=0;t<MT;t++){route[t]=group.route[t0+t];token[t]=group.token[t0+t];rows[t]=mid+(size_t(group.row)+t0+t)*I;}
        alignas(32) uint8_t sd_dec[FMT==1?R:1][FMT==1?1024:1];
        (void)sd_dec;
        for(int r=begin;r<end;r+=R) {
            __m256 acc[R*MT*S];for(int q=0;q<R*MT*S;q++)acc[q]=_mm256_setzero_ps();
            const uint8_t *dw[R],*ds[R];
            for(int j=0;j<R;j++) {
                size_t base=slot*HN+r+j;
                dw[j]=s.down.get()+base*(I>>weight_shift);
                if constexpr(FMT==1) {
                    if(s2b_active) {
                        s2b_decode_row(s.sd.get()+base*s2b_d_rstride,s.esc_d.get(),sd_dec[j],I>>5,s2b_d_chunks,s2b_d_cstride);
                        ds[j]=sd_dec[j];
                    } else ds[j]=s.sd.get()+base*(I>>scale_shift);
                } else ds[j]=s.sd.get()+base*(I>>scale_shift);
            }
            for(int c=0;c<I;c+=32) {
                for(int j=0;j<R;j++) {
                    __m256 w[4];unpack32(dw[j]+(c>>weight_shift),ds[j]+(c>>scale_shift),w);
                    for(int t=0;t<MT;t++) {
                        __m256 *a=acc+(j*MT+t)*S;
                        for(int k=0;k<4;k++)a[(k&1)*(S-1)]=_mm256_fmadd_ps(w[k],_mm256_loadu_ps(rows[t]+c+8*k),a[(k&1)*(S-1)]);
                    }
                }
            }
            for(int j=0;j<R;j++)for(int t=0;t<MT;t++) {
                const __m256 *a=acc+(j*MT+t)*S;
                float val=hsum(S==2?_mm256_add_ps(a[0],a[1]):a[0])*scale;
                out[size_t(token[t])*H+node*HN+r+j]+=val*route[t];
            }
        }
    }
    // Rows per iteration divide the four-row split boundaries, as in the AVX512 kernel.
    template<int M,int HC,int IC> void down_rows(int node,int g,int begin,int end,float *destination=nullptr) {
        float *out=destination?destination:output;
        if constexpr(M==1)down_core<4,1,2,HC,IC>(node,g,begin,end,out,0);
        else if constexpr(M<=3)down_core<4,M,1,HC,IC>(node,g,begin,end,out,0);
        else if constexpr(M==4)down_core<2,4,1,HC,IC>(node,g,begin,end,out,0);
        else down_core<1,M,1,HC,IC>(node,g,begin,end,out,0);
    }
#endif

    template<int HC,int IC> void gate_any(int count,int node,int g,int begin,int end) {
        switch(count) {
            case 1:gate_rows<1,HC,IC>(node,g,begin,end);break;
            case 2:gate_rows<2,HC,IC>(node,g,begin,end);break;
            case 3:gate_rows<3,HC,IC>(node,g,begin,end);break;
            case 4:gate_rows<4,HC,IC>(node,g,begin,end);break;
#if XTIER_PREFILL_MICRO_TOKENS == 8
            case 5:gate_rows<5,HC,IC>(node,g,begin,end);break;
            case 6:gate_rows<6,HC,IC>(node,g,begin,end);break;
            case 7:gate_rows<7,HC,IC>(node,g,begin,end);break;
            case 8:gate_rows<8,HC,IC>(node,g,begin,end);break;
#endif
        }
    }
    template<int HC,int IC> void down_any(int count,int node,int g,int begin,int end,float *destination=nullptr) {
        switch(count) {
            case 1:down_rows<1,HC,IC>(node,g,begin,end,destination);break;
            case 2:down_rows<2,HC,IC>(node,g,begin,end,destination);break;
            case 3:down_rows<3,HC,IC>(node,g,begin,end,destination);break;
            case 4:down_rows<4,HC,IC>(node,g,begin,end,destination);break;
#if XTIER_PREFILL_MICRO_TOKENS == 8
            case 5:down_rows<5,HC,IC>(node,g,begin,end,destination);break;
            case 6:down_rows<6,HC,IC>(node,g,begin,end,destination);break;
            case 7:down_rows<7,HC,IC>(node,g,begin,end,destination);break;
            case 8:down_rows<8,HC,IC>(node,g,begin,end,destination);break;
#endif
        }
    }

    template<int HC,int IC> void run(int node,int lane,int lanes) {
        const int H=HC?HC:hidden,I=IC?IC:inter,IN=I/nodes,HN=H/nodes;
        if(phase==1) {
            if(dynamic) {
                const int total=groups_n*IN;
                for(int q,size;(size=claim(node,total,gate_grain,2,lanes,q))>0;) {
                    int stop=q+size;
                    while(q<stop) {
                        int g=q/IN,begin=q%IN,end=std::min(IN,begin+(stop-q));
                        gate_any<HC,IC>(groups[g].count,node,g,begin,end);
                        q+=end-begin;
                    }
                }
                return;
            }
#if XTIER_BALANCED_GATE
            if(m<=DECODE_M) {
                // One contiguous span of the node's groups_n*IN Gate rows per worker,
                // split on the two-row microkernel boundary; spans may cross experts.
                // Rows are weighted by XTIER_GATE_COST_A + tokens, since a row shared
                // by several tokens costs more than a single-token row (mixed MTP routes).
                auto row_at=[&](long position) {
                    long cost=0;
                    for(int g=0;g<groups_n;g++) {
                        long unit=XTIER_GATE_COST_A+groups[g].count,span=long(IN)*unit;
                        if(position<cost+span) {
                            long r=(position-cost+unit-1)/unit;r+=r&1;
                            return g*IN+int(std::min<long>(r,IN));
                        }
                        cost+=span;
                    }
                    return groups_n*IN;
                };
                long total=0;
                for(int g=0;g<groups_n;g++)total+=long(IN)*(XTIER_GATE_COST_A+groups[g].count);
                int q=row_at(total*lane/lanes),stop=row_at(total*(lane+1)/lanes);
                while(q<stop) {
                    int g=q/IN,begin=q%IN,end=std::min(IN,begin+(stop-q));
                    gate_any<HC,IC>(groups[g].count,node,g,begin,end);
                    q+=end-begin;
                }
                return;
            }
#endif
            const int grain=16,per_group=IN/grain;
            for(int j=lane;j<groups_n*per_group;j+=lanes) {
                int g=j/per_group,begin=(j%per_group)*grain,end=begin+grain;
                gate_any<HC,IC>(groups[g].count,node,g,begin,end);
            }
        } else {
            if(dynamic&&size_t(m)*H<=16777216) {
                // Chunks keep the four-row microkernel boundaries and the private
                // accumulation of the static split below.
                float *local=local_buffer(size_t(m)*H);
                const int offset=node*HN;
                for(int begin,size;(size=claim(node,HN,down_grain,4,lanes,begin))>0;) {
                    int end=begin+size;
                    for(int t=0;t<m;t++)std::fill(local+size_t(t)*H+offset+begin,local+size_t(t)*H+offset+end,0.f);
                    if(m==1)for(int g=0;g<groups_n;g++)down_rows<1,HC,IC>(node,g,begin,end,local);
                    else for(int g=0;g<groups_n;g++)down_any<HC,IC>(groups[g].count,node,g,begin,end,local);
                    for(int t=0;t<m;t++)
                        std::memcpy(output+size_t(t)*H+offset+begin,local+size_t(t)*H+offset+begin,(end-begin)*sizeof(float));
                }
                return;
            }
            if(m==1) {
                // Four-row boundaries match the decode microkernel. Each worker
                // owns a contiguous, nearly equal span, with private accumulation.
                int begin=(lane*(HN/4)/lanes)*4;
                int end=((lane+1)*(HN/4)/lanes)*4;
                float *local=local_buffer(H);
                int offset=node*HN;
                std::fill(local+offset+begin,local+offset+end,0.f);
                for(int g=0;g<groups_n;g++)down_rows<1,HC,IC>(node,g,begin,end,local);
                std::memcpy(output+offset+begin,local+offset+begin,(end-begin)*sizeof(float));
                return;
            }
#if XTIER_BALANCED_SMALL_DOWN
            if(m<=DECODE_M) {
                // Same row split and private accumulation as M=1: equal rows per worker
                // instead of whole 16-row grains; expert order per output element unchanged.
                int begin=(lane*(HN/4)/lanes)*4;
                int end=((lane+1)*(HN/4)/lanes)*4;
                float *local=local_buffer(size_t(m)*H);
                int offset=node*HN;
                for(int t=0;t<m;t++)std::fill(local+size_t(t)*H+offset+begin,local+size_t(t)*H+offset+end,0.f);
                for(int g=0;g<groups_n;g++)down_any<HC,IC>(groups[g].count,node,g,begin,end,local);
                for(int t=0;t<m;t++)
                    std::memcpy(output+size_t(t)*H+offset+begin,local+size_t(t)*H+offset+begin,(end-begin)*sizeof(float));
                return;
            }
#endif
            const int grain=16;
            for(int j=lane;j<HN/grain;j+=lanes) {
                int begin=j*grain,end=begin+grain;
                for(int t=0;t<m;t++)std::fill(output+size_t(t)*H+node*HN+begin,output+size_t(t)*H+node*HN+end,0.f);
                for(int g=0;g<groups_n;g++)down_any<HC,IC>(groups[g].count,node,g,begin,end);
            }
        }
    }

    // Bench probe (xtier_read_probe): the Gate and Down phases stream exactly the weight
    // and scale bytes of the routed experts, split like the balanced decode rows, with no
    // arithmetic. Gives the memory ceiling for the compute kernels on this machine.
    void read_rows(int node,int lane,int lanes) {
        const size_t H=hidden,I=inter;const auto &s=shards[node];
#if XTIER_AVX512
        __m512i acc=_mm512_setzero_si512();
        auto stream=[&](const uint8_t *p,size_t n){
            size_t o=0;for(;n-o>=64;o+=64)acc=_mm512_xor_si512(acc,_mm512_loadu_si512(p+o));
            // Compact MXFP4 scale rows need not be a cache-line multiple.
            if(o<n){alignas(64) uint8_t tail[64]{};std::memcpy(tail,p+o,n-o);acc=_mm512_xor_si512(acc,_mm512_load_si512(tail));}
        };
#else
        __m256i acc=_mm256_setzero_si256();
        auto stream=[&](const uint8_t *p,size_t n){
            size_t o=0;for(;n-o>=32;o+=32)acc=_mm256_xor_si256(acc,_mm256_loadu_si256((const __m256i*)(p+o)));
            if(o<n){alignas(32) uint8_t tail[32]{};std::memcpy(tail,p+o,n-o);acc=_mm256_xor_si256(acc,_mm256_load_si256((const __m256i*)tail));}
        };
#endif
        size_t rows=phase==1?I/nodes:H/nodes,begin=rows*lane/lanes,end=rows*(lane+1)/lanes;
        const size_t sg_w=s2b_active?size_t(s2b_g_rstride):(H>>scale_shift);
        const size_t sd_w=s2b_active?size_t(s2b_d_rstride):(I>>scale_shift);
        for(int g=0;g<groups_n;g++) {
            size_t e=groups[g].slot;
            if(phase==1) {
                stream(s.gate.get()+(e*rows+begin)*(H>>weight_shift),(end-begin)*(H>>weight_shift));
                stream(s.up.get()+(e*rows+begin)*(H>>weight_shift),(end-begin)*(H>>weight_shift));
                stream(s.sg.get()+(e*rows+begin)*sg_w,(end-begin)*sg_w);
                stream(s.su.get()+(e*rows+begin)*sg_w,(end-begin)*sg_w);
            } else {
                stream(s.down.get()+(e*rows+begin)*(I>>weight_shift),(end-begin)*(I>>weight_shift));
                stream(s.sd.get()+(e*rows+begin)*sd_w,(end-begin)*sd_w);
            }
        }
#if XTIER_AVX512
        long long v=_mm512_reduce_add_epi64(acc);asm volatile("" : : "r"(v) : "memory");
#else
        long long v=_mm256_extract_epi64(acc,0)+_mm256_extract_epi64(acc,3);asm volatile("" : : "r"(v) : "memory");
#endif
    }
    void prestash_worker(int node,int lane,int lanes) {
        const size_t H=hidden,I=inter,IN=I/nodes,HN=H/nodes;
        const auto &s=shards[node];
        const size_t sg_w=s2b_active?size_t(s2b_g_rstride):(H>>scale_shift);
        const size_t sd_w=s2b_active?size_t(s2b_d_rstride):(I>>scale_shift);
        const size_t sizes[6]={IN*(H>>weight_shift),IN*(H>>weight_shift),IN*sg_w,IN*sg_w,HN*(I>>weight_shift),HN*sd_w};
        const uint8_t *base[6]={s.gate.get(),s.up.get(),s.sg.get(),s.su.get(),s.down.get(),s.sd.get()};
        constexpr size_t STRIPE=8192;
#if XTIER_AVX512
        __m512i acc=_mm512_setzero_si512();
#else
        __m256i acc=_mm256_setzero_si256();
#endif
        for(int k=0;k<prestash_n;k++) {
            if(pool->prestash_aborted())break;
            const int e=prestash_list[k];
            if(e<0||e>=experts)continue;
            const int sl=slot_of[e];
            if(sl<0)continue;
            for(int p=0;p<6;p++) {
                if(pool->prestash_aborted())goto done_prestash;
                const size_t nb=sizes[p];
                const size_t b0=nb*size_t(lane)/size_t(lanes),b1=nb*size_t(lane+1)/size_t(lanes);
                const uint8_t *ptr=base[p]+size_t(sl)*nb;
                for(size_t off=b0;off<b1;off+=STRIPE) {
                    if(pool->prestash_aborted())goto done_prestash;
                    const size_t end=std::min(b1,off+STRIPE);
                    size_t o=off;
#if XTIER_AVX512
                    for(;o+256<=end;o+=256) {
                        _mm_prefetch(reinterpret_cast<const char*>(ptr+o+1024),_MM_HINT_T1);
                        __m512i v0=_mm512_loadu_si512(ptr+o);
                        __m512i v1=_mm512_loadu_si512(ptr+o+64);
                        __m512i v2=_mm512_loadu_si512(ptr+o+128);
                        __m512i v3=_mm512_loadu_si512(ptr+o+192);
                        acc=_mm512_xor_si512(acc,_mm512_xor_si512(_mm512_xor_si512(v0,v1),_mm512_xor_si512(v2,v3)));
                    }
#else
                    for(;o+128<=end;o+=128) {
                        _mm_prefetch(reinterpret_cast<const char*>(ptr+o+512),_MM_HINT_T1);
                        __m256i v0=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr+o));
                        __m256i v1=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr+o+32));
                        __m256i v2=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr+o+64));
                        __m256i v3=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr+o+96));
                        acc=_mm256_xor_si256(acc,_mm256_xor_si256(_mm256_xor_si256(v0,v1),_mm256_xor_si256(v2,v3)));
                    }
#endif
                }
            }
        }
done_prestash:
#if XTIER_AVX512
        long long sink=_mm512_reduce_add_epi64(acc);asm volatile("" : : "r"(sink) : "memory");
#else
        long long sink=_mm256_extract_epi64(acc,0)+_mm256_extract_epi64(acc,3);asm volatile("" : : "r"(sink) : "memory");
#endif
    }
    void compress_shard(int node) {
        if constexpr(FMT==1) {
            const size_t H=hidden,I=inter,IN=I/nodes,HN=H/nodes,S=size_t(slots);
            const int mem=topology().memory[node];
            auto &sh=shards[node];
            const size_t g_rows=S*IN,d_rows=S*HN;
            const int g_m=int(H>>5),d_m=int(I>>5);
            Bytes nsg=alloc(g_rows*size_t(s2b_g_rstride)+64,mem);
            Bytes nsu=alloc(g_rows*size_t(s2b_g_rstride)+64,mem);
            Bytes nsd=alloc(d_rows*size_t(s2b_d_rstride)+64,mem);
            std::vector<uint8_t> eg,eu,ed;
            for(size_t r=0;r<g_rows;r++) {
                s2b_encode_row(sh.sg.get()+r*size_t(g_m),g_m,s2b_g_chunks,s2b_g_cstride,nsg.get()+r*size_t(s2b_g_rstride),eg);
                s2b_encode_row(sh.su.get()+r*size_t(g_m),g_m,s2b_g_chunks,s2b_g_cstride,nsu.get()+r*size_t(s2b_g_rstride),eu);
            }
            for(size_t r=0;r<d_rows;r++) {
                s2b_encode_row(sh.sd.get()+r*size_t(d_m),d_m,s2b_d_chunks,s2b_d_cstride,nsd.get()+r*size_t(s2b_d_rstride),ed);
            }
            auto store_esc=[&](const std::vector<uint8_t> &v) -> Bytes {
                if(v.empty())return Bytes(nullptr,Free{0});
                Bytes b=alloc(v.size()+64,mem);
                std::memcpy(b.get(),v.data(),v.size());
                return b;
            };
            sh.esc_g=store_esc(eg);sh.esc_u=store_esc(eu);sh.esc_d=store_esc(ed);
            sh.sg=std::move(nsg);sh.su=std::move(nsu);sh.sd=std::move(nsd);
        }
    }
    void task(int node,int lane,int lanes) {
        if(phase==0) {if(lane==0&&source13)initialize_shard(node);return;}   // no sources: the caller fills them
        if(phase==3) {prestash_worker(node,lane,lanes);return;}
        if(phase==4) {if(lane==0)compress_shard(node);return;}
        if(read_only){read_rows(node,lane,lanes);return;}
        if(hidden==2560&&inter==640)run<2560,640>(node,lane,lanes);        // Qwen3.8 Flash Next
        else if(hidden==5120&&inter==2304)run<5120,2304>(node,lane,lanes); // DeepSeek V4.1 Flash
        else if(hidden==4096&&inter==2048)run<4096,2048>(node,lane,lanes); // GLM-5.3 Flash
        else if(hidden==1536&&inter==1536)run<1536,1536>(node,lane,lanes); // Hunyuan-4-Flash
        else if(hidden==4608&&inter==2304)run<4608,2304>(node,lane,lanes); // Inkling-2-Small
        else run<0,0>(node,lane,lanes);
    }

    void dispatch(int p,bool use_smt=true) {
        for(auto &c:next_row)c.v.store(0,std::memory_order_relaxed);
#if XTIER_LANE_TIMING
        pool->tag=p;
#endif
        phase=p;pool->dispatch(this,[](void *self,int node,int lane,int lanes){
            static_cast<Plan*>(self)->task(node,lane,lanes);
        },use_smt);
    }

public:
    Plan(int h,int i,int e,int n,float limit,const uint8_t *w13,const uint8_t *w2,const uint8_t *s13,
         const uint8_t *s2,const float *g13,const float *g2,int format=0,int slot_count=0,const int32_t *resident=nullptr)
        :hidden(h),inter(i),experts(e),swiglu_limit(limit),pool(get_executor(n)),globals13(g13,g13+e*2),
         globals2(g2,g2+e),source13(w13),source2(w2),scale13(s13),scale2(s2),groups(MAX_ROUTES) {
        if(format<0||format>2)throw std::runtime_error("Unknown scale format");
        if(format==1) {
            bf_table=mx_tables().bf.data();
#if XTIER_AVX512
            fp_table=mx_tables().fp.data();
#else
            byte_table=mx_tables().bytes.data();
#endif
        }
        if(e<10 || e>MAX_EXPERTS)throw std::runtime_error("E=10..512");
        slots=slot_count>0?slot_count:e;
        if(slots>e)throw std::runtime_error("More RAM slots than experts");
        slot_of.assign(e,-1);expert_of.assign(slots,-1);
        for(int j=0;j<slots;j++) {
            const int x=resident?resident[j]:j;
            if(x<0||x>=e||slot_of[x]>=0)throw std::runtime_error("Invalid resident experts");
            slot_of[x]=j;expert_of[j]=x;
        }
        if(h<64 || h>32768 || h%64 || i<64 || i>32768 || i%64)throw std::runtime_error("hidden and intermediate must be multiples of 64");
        nodes=pool->node_count();
        // Every node's share of the I and H rows must stay a multiple of the 16-row grains.
        if(i%(16*nodes) || h%(16*nodes))
            throw std::runtime_error("hidden "+std::to_string(h)+" / intermediate "+std::to_string(i)+" cannot be split over "+
                                     std::to_string(nodes)+" worker nodes (need multiples of "+std::to_string(16*nodes)+")");
        shards.resize(nodes);
        if(!std::isfinite(limit) || limit<0)throw std::runtime_error("Invalid SwiGLU limit");
        for(float g:globals13)if(!std::isfinite(g)||g<=0)throw std::runtime_error("Invalid global scale");
        for(float g:globals2)if(!std::isfinite(g)||g<=0)throw std::runtime_error("Invalid global scale");
        const size_t E=e,H=h,I=i;
        if(s13) {   // without sources the caller writes the shards and checks their scales (xtier/backend/direct.py)
            for(size_t j=0;j<E*2*I*H/(format?32:16);j++)if(s13[j]>(format?254:126))throw std::runtime_error("Unsupported block scale");
            for(size_t j=0;j<E*H*I/(format?32:16);j++)if(s2[j]>(format?254:126))throw std::runtime_error("Unsupported block scale");
        }
        const size_t IN=I/nodes,HN=H/nodes,S=slots;
        for(int node=0;node<nodes;node++) {
            auto &s=shards[node];const int mem=topology().memory[node];
            s.gate=alloc(S*IN*(H>>weight_shift),mem);s.up=alloc(S*IN*(H>>weight_shift),mem);
            s.sg=alloc(S*IN*(H>>scale_shift),mem);s.su=alloc(S*IN*(H>>scale_shift),mem);
            s.down=alloc(S*HN*(I>>weight_shift),mem);s.sd=alloc(S*HN*(I>>scale_shift),mem);
        }
        if(const char *v=std::getenv("XTIER_DOWN_BF16"))down_bf16=std::string(v)=="1";
        if(const char *v=std::getenv("XTIER_NVFP4_YMM"))nvfp4_ymm=std::string(v)!="0";
        if(const char *v=std::getenv("XTIER_DYNAMIC"))dynamic=std::stoi(v);
        if(dynamic<0||dynamic>2)throw std::runtime_error("XTIER_DYNAMIC must be 0, 1 or 2");
        if(const char *v=std::getenv("XTIER_GATE_GRAIN"))gate_grain=std::stoi(v);
        if(const char *v=std::getenv("XTIER_DOWN_GRAIN"))down_grain=std::stoi(v);
        if(gate_grain<2||gate_grain%2||down_grain<4||down_grain%4)
            throw std::runtime_error("XTIER_GATE_GRAIN must be even, XTIER_DOWN_GRAIN a multiple of 4");
        // XTIER_TAIL_SKIP=K/N (keep/total, see tail_skip); unset, empty or 0: off
        if(const char *v=std::getenv("XTIER_TAIL_SKIP");v&&*v&&std::string(v)!="0") {
            // digits/digits, nothing else (xtier/cache/tail.py setting: the same rule)
            const std::string s(v);const size_t slash=s.find('/');
            bool ok=slash!=std::string::npos&&slash>=1&&slash<=4&&s.size()-slash-1>=1&&s.size()-slash-1<=4;
            for(size_t j=0;ok&&j<s.size();j++)ok=j==slash||std::isdigit(static_cast<unsigned char>(s[j]));
            if(ok){tail_rank=std::stoi(s.substr(0,slash));tail_total=std::stoi(s.substr(slash+1));}
            if(!ok||tail_rank<1||tail_rank>=tail_total)
                throw std::runtime_error("XTIER_TAIL_SKIP must be keep/total, e.g. 5/6 (got "+s+")");
        }
        // 0: never (XTIER_TAIL_SKIP_EVAL alone)
        if(const char *v=std::getenv("XTIER_TAIL_SKIP_TOKENS"))tail_tokens=*v?std::max(0,std::atoi(v)):8;
        size_t decode_bytes=(size_t(DECODE_M)*MAX_K*I*sizeof(float)+63)/64*64;
        decode_mid.reset(static_cast<float*>(std::aligned_alloc(64,decode_bytes)));
        if(!decode_mid)throw std::bad_alloc();
        std::memset(decode_mid.get(),0,decode_bytes);
        std::lock_guard<std::mutex> lock(pool->call_lock);dispatch(0,false);
    }
    int forward(int tokens,int k,const uint16_t *x,const int32_t *ids,const float *rw,float *y) {
        return run(tokens,k,x,ids,rw,y,false);
    }
    // The decode path's forward (the CUDA bridge's slots: decode steps, verify windows, short prompts): XTIER_TAIL_SKIP
    int forward_decode(int tokens,int k,const uint16_t *x,const int32_t *ids,const float *rw,float *y) override {
        return run(tokens,k,x,ids,rw,y,true);
    }
    int prestash_l3(const int32_t *exps,int count,const uint32_t *watch_next,const uint32_t *watch_self) override {
        if(cold_store||!exps||count<=0)return 0;
        std::unique_lock<std::mutex> guard(call_lock,std::try_to_lock);
        if(!guard.owns_lock())return 0;
        std::unique_lock<std::mutex> slock(pool->call_lock,std::try_to_lock);
        if(!slock.owns_lock())return 0;
        prestash_n=std::min(count,16);
        for(int j=0;j<prestash_n;j++)prestash_list[j]=exps[j];
        phase=3;
        return pool->dispatch_prestash(this,[](void *self,int node,int lane,int lanes){
            static_cast<Plan*>(self)->task(node,lane,lanes);
        },watch_next,watch_self);
    }
    int run(int tokens,int k,const uint16_t *x,const int32_t *ids,const float *rw,float *y,bool decode) {
        std::unique_lock<std::mutex> guard(call_lock,std::try_to_lock);
        if(!guard.owns_lock())throw std::runtime_error("Plan does not permit concurrent callers");
        if(tokens<1||tokens>MAX_BATCH||k<1||k>MAX_K||!x||!ids||!rw||!y)throw std::runtime_error("Invalid input");
        if(decode)ids=tail_skip(tokens,k,ids,rw);
        void *reads=cold_store?ensure_resident(tokens,k,ids):nullptr;
        if(!reads)return compute(tokens,k,x,ids,rw,y);
        // Experts being read (overlap): first the routes to the experts in RAM, then the others once their reads
        // landed, into a second buffer added to the first (two FP32 sums: not bitwise the one-pass order)
        const size_t n=size_t(tokens)*k,rows=size_t(tokens)*hidden;
        cold_split.resize(2*n);
        int32_t *early=cold_split.data(),*late=early+n;
        bool any=false;
        for(size_t j=0;j<n;j++) {
            const int e=ids[j];const bool wait=e>=0&&e<experts&&slot_of[e]<0;
            early[j]=wait?-1:e;late[j]=wait?e:-1;any|=!wait&&e>=0;
        }
        if(!any){finish_reads(reads,tokens);return compute(tokens,k,x,late,rw,y);}
        int first=0;
        try{first=compute(tokens,k,x,early,rw,y);}
        catch(...){try{finish_reads(reads,tokens);}catch(...){}throw;}
        const double phases[2]={last_times[0],last_times[1]};
        finish_reads(reads,tokens);
        cold_late.resize(rows);
        const int second=compute(tokens,k,x,late,rw,cold_late.data());
        for(size_t j=0;j<rows;j++)y[j]+=cold_late[j];
        last_times[0]+=phases[0];last_times[1]+=phases[1];
        return first+second;
    }
    // XTIER_TAIL_SKIP=K/N (keep/total; Strata's STRATA_ROUTE_TAIL_SKIP=K, which skips experts on NVMe only; N must be
    // the call's top-k): a decode-path call (forward_decode) of at most XTIER_TAIL_SKIP_TOKENS tokens (8: a decode
    // step, one request's speculative verify window) leaves out every expert it routes to that no token of the call
    // has among its K largest routes (by weight within the token's top-N; ties: the earlier route first), in RAM or
    // not: neither read nor computed, its routes become -1 (they add nothing), the other routes keep their weights (no
    // renormalisation). Routes that come as -1 (the GPU's: the expert pool) are not computed here; their weights still
    // count for the ranks. Returns ids, or a copy with those routes taken out.
    const int32_t *tail_skip(int tokens,int k,const int32_t *ids,const float *rw) {
        if(tail_rank<=0||k!=tail_total||tokens>tail_tokens)return ids;
        tail_min.assign(experts,k);
        int distinct=0;
        for(int t=0;t<tokens;t++)for(int q=0;q<k;q++) {
            const int e=ids[t*k+q];
            if(e<0||e>=experts)continue;
            const float w=rw[t*k+q];int r=0;
            for(int p=0;p<k;p++){const float v=rw[t*k+p];r+=v>w||(v==w&&p<q);}
            distinct+=tail_min[e]==k;
            tail_min[e]=std::min(tail_min[e],r);
        }
        tail_calls++;tail_experts+=distinct;
        bool any=false;
        for(int t=0;t<tokens*k&&!any;t++){const int e=ids[t];any=e>=0&&e<experts&&tail_min[e]>=tail_rank;}
        if(!any)return ids;
        tail_ids.assign(ids,ids+size_t(tokens)*k);
        for(int j=0;j<tokens*k;j++) {
            const int e=tail_ids[j];
            if(e<0||e>=experts||tail_min[e]<tail_rank)continue;
            if(tail_min[e]<k) {   // counted once a call
                tail_skipped++;
                if(cold_store&&slot_of[e]<0)cold_tail_skipped++;
                tail_min[e]=k+1;
            }
            tail_ids[j]=-1;
        }
        return tail_ids.data();
    }
    // One pass over the routes (-1: skipped) into y.
    int compute(int tokens,int k,const uint16_t *x,const int32_t *ids,const float *rw,float *y) {
        m=tokens;input=x;output=y;groups_n=0;
        std::array<int,MAX_EXPERTS> last_group;
        if(m>4)last_group.fill(-1);
        for(int t=0;t<m;t++)for(int q=0;q<k;q++) {
            int e=ids[t*k+q];float weight=rw[t*k+q];
            if(e==-1)continue;  // route computed elsewhere (hybrid CPU/GPU prefill)
            if(e<0||e>=experts||!std::isfinite(weight))throw std::runtime_error("Invalid route");
            int g=0;
            if(m<=4) {
                for(;g<groups_n;g++)if(groups[g].expert==e)break;
            } else {
                g=last_group[e];
                if(g<0 || (groups[g].count==MAX_M && groups[g].token[MAX_M-1]!=t))g=groups_n;
            }
            if(g==groups_n) {
                if(slot_of[e]<0)throw std::runtime_error("Expert "+std::to_string(e)+" is not in RAM");
                groups[g]=Group{};groups[g].expert=e;groups[g].slot=slot_of[e];groups_n++;
            }
            if(m>4)last_group[e]=g;
            auto &group=groups[g];int j=0;for(;j<group.count;j++)if(group.token[j]==t)break;
            if(j==group.count){group.token[j]=t;group.route[j]=weight;group.count++;}
            else group.route[j]+=weight;
        }
        // Same-expert subgroups are adjacent for weight-cache reuse. Keep the
        // existing small-decode ordering and arithmetic completely unchanged.
        if(m>4)std::stable_sort(groups.begin(),groups.begin()+groups_n,
                              [](const Group&a,const Group&b){return a.expert<b.expert;});
        int rows=0;
        for(int g=0;g<groups_n;g++){groups[g].row=rows;rows+=groups[g].count;}
        std::lock_guard<std::mutex> shared_lock(pool->call_lock);
        mid=m<=DECODE_M?decode_mid.get():pool->intermediate(size_t(rows)*inter);
        pool->set_decode(m<=DECODE_M);
        const bool use_smt=(m>DECODE_M)||(rows>=pool->smt_thresh());
        auto a=std::chrono::steady_clock::now();dispatch(1,use_smt);
        auto b=std::chrono::steady_clock::now();dispatch(2,use_smt);
        auto c=std::chrono::steady_clock::now();
        last_times[0]=std::chrono::duration<double,std::micro>(b-a).count();
        last_times[1]=std::chrono::duration<double,std::micro>(c-b).count();
        return groups_n;
    }
    void set_read_only(bool v){read_only=v;}
    void timings(double *out) {out[0]=last_times[0];out[1]=last_times[1];}
    void shape(int *out) const {out[0]=hidden;out[1]=inter;out[2]=experts;out[3]=DECODE_M;}
    // Move shard pages that landed on another node (MPOL_PREFERRED under memory pressure
    // while the model loads) back to their own node, then restore the preferred policy.
    // Call once after loading, before the shards are pinned for GPU upload.
    // Returns the number of ranges that could not be fully moved.
    int localize() {
        int failed=0;
        for(int node=0;node<nodes;node++) {
            auto &s=shards[node];
            Bytes *all[9]={&s.gate,&s.up,&s.sg,&s.su,&s.down,&s.sd,&s.esc_g,&s.esc_u,&s.esc_d};
            unsigned long mask=1ul<<topology().memory[node];
            for(auto *b:all) {
                void *p=b->get();size_t n=b->get_deleter().size;
                if(!p||!n)continue;
                if(syscall(SYS_mbind,p,n,MPOL_BIND,&mask,sizeof(mask)*8,MPOL_MF_MOVE))failed++;
                syscall(SYS_mbind,p,n,MPOL_PREFERRED,&mask,sizeof(mask)*8,0);
            }
        }
        return failed;
    }
    int node_count() const {return nodes;}
    // Cold experts: the experts this call routes to that are not in RAM are read (one job per node part, all at once)
    // into the slots of the experts with the lowest decayed use counts that this call does not use, nobody pinned and
    // that have a record on NVMe. A reserved slot (expert_of -2) belongs to no expert until its read lands: it can be
    // neither pinned nor chosen again for another expert of the same call. With cold_overlap the reads are only
    // started: returns their ticket (finish_reads); else returns nullptr once they landed.
    void *ensure_resident(int tokens,int k,const int32_t *ids) {
        const long long now=++cold_forwards;
        if(tokens<=DECODE_M)cold_small_forwards++;
        cold_used.clear();
        for(int j=0;j<tokens*k;j++) {
            const int e=ids[j];
            if(e<0||e>=experts||cold_mark[e]==now)continue;   // invalid routes fail in the grouping below
            cold_mark[e]=now;cold_used.push_back(e);
        }
        for(int e:cold_used){cold_score[e]=cold_score[e]*std::exp(cold_log*double(now-cold_stamp[e]))+1;cold_stamp[e]=now;}
        cold_miss.clear();
        for(int e:cold_used)if(slot_of[e]<0)cold_miss.push_back(e);
        if(cold_miss.empty())return nullptr;
        const auto t0=std::chrono::steady_clock::now();
        std::vector<int> taken;
        {
            std::lock_guard<std::mutex> g(resident_lock);
            // a call that cannot have all its experts in RAM fails, and the slots it reserved so far are free again
            // (their experts stay on NVMe): kept reserved they would be lost to every later call (2026-11-10 audit R5)
            auto fail=[&](const std::string &why) {
                for(int s:taken)expert_of[s]=-1;
                throw std::runtime_error(why);
            };
            for(int e:cold_miss) {
                if(!stored(e))fail("Expert "+std::to_string(e)+" is neither in RAM nor on NVMe");
                int best=-1;double low=0;
                for(int s=0;s<slots;s++) {
                    if(pins[s])continue;
                    const int v=expert_of[s];double u=-1;   // a free slot first
                    if(v==-2)continue;                      // reserved for another expert of this call
                    if(v>=0) {
                        if(cold_mark[v]==now||!stored(v))continue;
                        u=cold_score[v]*std::exp(cold_log*double(now-cold_stamp[v]));
                    }
                    if(best<0||u<low){best=s;low=u;}
                }
                if(best<0)fail("No RAM slot for expert "+std::to_string(e)+": the call routes to "+
                               std::to_string(cold_used.size())+" experts, "+std::to_string(cold_miss.size())+
                               " of them not in RAM, "+std::to_string(slots)+" RAM slots");
                if(expert_of[best]>=0)slot_of[expert_of[best]]=-1;
                expert_of[best]=-2;
                taken.push_back(best);
            }
        }
        const size_t H=hidden,I=inter,IN=I/nodes,HN=H/nodes;
        const size_t sizes[6]={IN*(H>>weight_shift),IN*(H>>weight_shift),IN*(H>>scale_shift),IN*(H>>scale_shift),HN*(I>>weight_shift),HN*(I>>scale_shift)};
        // a job per unit of a node part (cold.py _unit_pieces): one unit, the six pieces; three units of four pieces each,
        // the gate piece and the up piece each in four 512-byte aligned quarters, then the scales and the down piece
        const int U=cold_units,n=U==1?6:4;
        const size_t W=sizes[0];
        const size_t quarter=W/4/512*512;   // gate, up and down are all W bytes
        const size_t halfq=quarter/2/512*512;
        const int jobs=int(cold_miss.size())*nodes*U;
        std::vector<int> files(jobs);std::vector<long long> offsets(jobs);
        std::vector<void*> dst(size_t(jobs)*n);std::vector<size_t> len(size_t(jobs)*n);
        for(size_t q=0;q<cold_miss.size();q++)for(int node=0;node<nodes;node++)for(int t=0;t<U;t++) {
            const size_t j=(q*nodes+node)*U+t,s=size_t(taken[q]);const int e=cold_miss[q];const auto &sh=shards[node];
            uint8_t *base[6]={sh.gate.get(),sh.up.get(),sh.sg.get(),sh.su.get(),sh.down.get(),sh.sd.get()};
            const size_t at=(size_t(e)*nodes+node)*U+t;
            files[j]=cold_file[at];offsets[j]=cold_offset[at];
            if(U==1)for(int p=0;p<6;p++){dst[j*6+p]=base[p]+s*sizes[p];len[j*6+p]=sizes[p];}
            else if(U==3) {
                if(t<2)for(int r=0;r<4;r++){dst[j*4+r]=base[t]+s*sizes[t]+r*quarter;len[j*4+r]=r<3?quarter:W-3*quarter;}
                else for(int p=2;p<6;p++){dst[j*4+p-2]=base[p]+s*sizes[p];len[j*4+p-2]=sizes[p];}
            } else {
                // U==4: contiguous 4-way split of [gate, up, sg, su, down, sd] (~25% each, 4 pieces each)
                auto put=[&](int r,int p,size_t off,size_t nb){dst[j*4+r]=base[p]+s*sizes[p]+off;len[j*4+r]=nb;};
                if(t==0){put(0,0,0,quarter);put(1,0,quarter,quarter);put(2,0,2*quarter,halfq);put(3,0,2*quarter+halfq,quarter-halfq);}
                else if(t==1){put(0,0,3*quarter,W-3*quarter);put(1,1,0,quarter);put(2,1,quarter,halfq);put(3,1,quarter+halfq,quarter-halfq);}
                else if(t==2){put(0,1,2*quarter,W-2*quarter);put(1,2,0,sizes[2]);put(2,3,0,sizes[3]);put(3,4,0,quarter);}
                else {put(0,4,quarter,quarter);put(1,4,2*quarter,quarter);put(2,4,3*quarter,W-3*quarter);put(3,5,0,sizes[5]);}
            }
        }
        cold_taken=taken;
        if(cold_overlap) {
            std::vector<int> group(size_t(jobs),0);
            void *ticket=cold_io.submit(cold_store,jobs,files.data(),offsets.data(),dst.data(),len.data(),n,group.data(),1);
            if(!ticket){release_taken();throw std::runtime_error("Reading cold experts from NVMe failed");}
            return ticket;
        }
        if(cold_io.read(cold_store,jobs,files.data(),offsets.data(),dst.data(),len.data(),n)) {
            release_taken();
            throw std::runtime_error("Reading cold experts from NVMe failed");
        }
        land(tokens,t0);
        return nullptr;
    }
    // The reads ensure_resident started (overlap) end: their experts are in RAM. Counted: the time the forward waited.
    void finish_reads(void *ticket,int tokens) {
        const auto t0=std::chrono::steady_clock::now();
        if(cold_io.finish(cold_store,ticket)){release_taken();throw std::runtime_error("Reading cold experts from NVMe failed");}
        land(tokens,t0);
    }
    void release_taken() {   // the reserved slots are free again; the experts they held are still on NVMe
        std::lock_guard<std::mutex> g(resident_lock);
        for(int s:cold_taken)expert_of[s]=-1;
    }
    void land(int tokens,std::chrono::steady_clock::time_point t0) {
        {
            std::lock_guard<std::mutex> g(resident_lock);
            for(size_t q=0;q<cold_miss.size();q++){slot_of[cold_miss[q]]=cold_taken[q];expert_of[cold_taken[q]]=cold_miss[q];}
        }
        const double spent=std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count();
        cold_loads+=(long long)cold_miss.size();cold_seconds+=spent;
        if(tokens<=DECODE_M){cold_small_loads+=(long long)cold_miss.size();cold_small_seconds+=spent;}
    }
    int attach_cold(void *store,const ColdIO *io,const int32_t *files,const long long *offsets,const float *scores,
                    float half_life) override {
        std::unique_lock<std::mutex> guard(call_lock,std::try_to_lock);
        if(!guard.owns_lock()||!store||!io||!io->read||!io->submit||!io->finish||!files||!offsets||!(half_life>0))return -1;
        // per expert, node part and unit ([(e*nodes+n)*units+t]): where the unit's pieces are in the store (cold.py: one
        // unit of the part's six pieces, or three units, see ensure_resident)
        // xtier/cache/cold.py _units checked it and wrote it back as 1 or 3; anything else would read another layout
        const std::string units=std::getenv("XTIER_COLD_UNITS")?std::getenv("XTIER_COLD_UNITS"):"1";
        if(units!="1"&&units!="3"&&units!="4")return -1;
        cold_units=std::stoi(units);
        const size_t entries=size_t(experts)*nodes*cold_units;
        cold_file.assign(files,files+entries);cold_offset.assign(offsets,offsets+entries);
        for(int e=0;e<experts;e++)if(slot_of[e]<0&&!stored(e))return -1;   // in neither RAM nor the store
        cold_score.assign(experts,0.0);
        if(scores)for(int e=0;e<experts;e++)cold_score[e]=scores[e];
        cold_stamp.assign(experts,0);cold_mark.assign(experts,0);pins.assign(slots,0);
        cold_log=std::log(0.5)/double(half_life);
        cold_io=*io;cold_store=store;
        const char *overlap=std::getenv("XTIER_COLD_OVERLAP");
        cold_overlap=!overlap||std::string(overlap)!="0";
        return 0;
    }
    // A slot another thread reads (the GPU pool's copy of an expert): its expert stays until unpin. -1: not in RAM.
    int pin(int expert) override {
        std::lock_guard<std::mutex> g(resident_lock);
        if(expert<0||expert>=experts)return -1;
        const int s=slot_of[expert];
        if(s>=0&&!pins.empty())pins[s]++;
        return s;
    }
    void unpin(int slot) override {
        std::lock_guard<std::mutex> g(resident_lock);
        if(slot>=0&&slot<int(pins.size())&&pins[slot]>0)pins[slot]--;
    }
    // forwards, experts read from NVMe, seconds spent reading; the same for the forwards of at most 24 tokens; experts
    // not in RAM XTIER_TAIL_SKIP left out (reads saved, once a call)
    void cold_stats(double *out) override {
        out[0]=double(cold_forwards);out[1]=double(cold_loads);out[2]=cold_seconds;
        out[3]=double(cold_small_forwards);out[4]=double(cold_small_loads);out[5]=cold_small_seconds;
        out[6]=double(cold_tail_skipped);
    }
    // XTIER_TAIL_SKIP: the decode-path calls it looked at, the distinct experts they routed to here, the ones left out
    void tail_stats(double *out) override {
        out[0]=double(tail_calls);out[1]=double(tail_experts);out[2]=double(tail_skipped);
    }
    // Placement, from the plan's one caller between forwards (the call lock guards it): expert into slot; the expert
    // the slot held, -1 if none; -2 invalid, -3 a forward in progress.
    int place(int expert,int slot) override {
        if(expert<0||expert>=experts||slot<0||slot>=slots)return -2;
        std::unique_lock<std::mutex> guard(call_lock,std::try_to_lock);
        if(!guard.owns_lock())return -3;
        std::lock_guard<std::mutex> g(resident_lock);
        if(!pins.empty()&&pins[slot])return -3;
        const int previous=expert_of[slot];
        if(previous>=0)slot_of[previous]=-1;
        if(slot_of[expert]>=0)expert_of[slot_of[expert]]=-1;
        slot_of[expert]=slot;expert_of[slot]=expert;
        return previous;
    }
    int slot_table(int32_t *table) override {
        std::unique_lock<std::mutex> guard(call_lock,std::try_to_lock);
        if(!guard.owns_lock())return -3;
        std::copy(slot_of.begin(),slot_of.end(),table);return slots;
    }
    // One slot's six pieces on one node (gate, up, gate scales, up scales, down, down scales), as in xtier_shard.
    int slot_pieces(int slot,int node,void **pointers,size_t *bytes) const override {
        if(slot<0||slot>=slots||node<0||node>=nodes)return -1;
        const size_t H=hidden,I=inter,IN=I/nodes,HN=H/nodes,S=size_t(slot);const auto &s=shards[node];
        const size_t sg_w=s2b_active?size_t(s2b_g_rstride):(H>>scale_shift);
        const size_t sd_w=s2b_active?size_t(s2b_d_rstride):(I>>scale_shift);
        uint8_t *base[6]={s.gate.get(),s.up.get(),s.sg.get(),s.su.get(),s.down.get(),s.sd.get()};
        const size_t sizes[6]={IN*(H>>weight_shift),IN*(H>>weight_shift),IN*sg_w,IN*sg_w,HN*(I>>weight_shift),HN*sd_w};
        for(int j=0;j<6;j++){pointers[j]=base[j]+S*sizes[j];bytes[j]=sizes[j];}
        return 0;
    }
    void shard(int node,void **pointers,size_t *bytes) const override {
        const size_t E=slots,H=hidden,I=inter,IN=I/nodes,HN=H/nodes;const auto &s=shards[node];
        const size_t sg_w=s2b_active?size_t(s2b_g_rstride):(H>>scale_shift);
        const size_t sd_w=s2b_active?size_t(s2b_d_rstride):(I>>scale_shift);
        const Bytes *all[6]={&s.gate,&s.up,&s.sg,&s.su,&s.down,&s.sd};
        size_t sizes[6]={E*IN*(H>>weight_shift),E*IN*(H>>weight_shift),E*IN*sg_w,E*IN*sg_w,E*HN*(I>>weight_shift),E*HN*sd_w};
        for(int j=0;j<6;j++){pointers[j]=all[j]->get();bytes[j]=sizes[j];}
    }
    int compress_scales() override {
        if constexpr(FMT!=1)return 1;
        if(slots!=experts||cold_store)return 1;
        if(s2b_active)return 0;
        std::unique_lock<std::mutex> guard(call_lock,std::try_to_lock);
        if(!guard.owns_lock())return -3;
        if(s2b_active)return 0;
        const int g_m=hidden>>5,d_m=inter>>5;
        s2b_g_chunks=s2b_nchunks(g_m);s2b_g_cstride=s2b_cstride(g_m);s2b_g_rstride=s2b_g_chunks*s2b_g_cstride;
        s2b_d_chunks=s2b_nchunks(d_m);s2b_d_cstride=s2b_cstride(d_m);s2b_d_rstride=s2b_d_chunks*s2b_d_cstride;
        std::lock_guard<std::mutex> shared_lock(pool->call_lock);
        dispatch(4,false);
        s2b_active=true;
        return 0;
    }
    int scales_compressed() const override {return s2b_active?1:0;}
    int scale_group() const override {return 1<<scale_shift;}
    int decode_scales(int slot,int node,int piece,uint8_t *dst,size_t dst_bytes) const override {
        if(!dst||slot<0||slot>=slots||node<0||node>=nodes)return -1;
        const size_t H=hidden,I=inter,IN=I/nodes,HN=H/nodes;
        const auto &sh=shards[node];
        if(piece==2||piece==3) {
            const size_t M=H>>scale_shift,need=IN*M;
            if(dst_bytes<need)return -1;
            const uint8_t *src=(piece==2)?sh.sg.get():sh.su.get();
            const uint8_t *esc=(piece==2)?sh.esc_g.get():sh.esc_u.get();
            if(!s2b_active) {
                std::memcpy(dst,src+size_t(slot)*need,need);
            } else {
                const size_t base=size_t(slot)*IN;
                for(size_t r=0;r<IN;r++)
                    s2b_decode_row(src+(base+r)*size_t(s2b_g_rstride),esc,dst+r*M,int(M),s2b_g_chunks,s2b_g_cstride);
            }
            return 0;
        }
        if(piece==5) {
            const size_t M=I>>scale_shift,need=HN*M;
            if(dst_bytes<need)return -1;
            if(!s2b_active) {
                std::memcpy(dst,sh.sd.get()+size_t(slot)*need,need);
            } else {
                const size_t base=size_t(slot)*HN;
                for(size_t r=0;r<HN;r++)
                    s2b_decode_row(sh.sd.get()+(base+r)*size_t(s2b_d_rstride),sh.esc_d.get(),dst+r*M,int(M),s2b_d_chunks,s2b_d_cstride);
            }
            return 0;
        }
        return -1;
    }
    int pack_chunk(int e0,int e1,int up_first,int interleave_scales,
                   uint8_t *dst_w13,uint8_t *dst_w2,uint8_t *dst_s13,uint8_t *dst_s2) const override {
        if(e0<0||e1>experts||e0>e1)return -1;
        const int count=e1-e0;
        if(count==0)return 0;
        const int H=hidden,I=inter,IN=I/nodes,HN=H/nodes;
        const int gw_w=H>>weight_shift,dw_w=I>>weight_shift;
        const int gs_w=H>>scale_shift,ds_w=I>>scale_shift;
        if(interleave_scales) {
            if(dst_s13&&((2*I)%128!=0||(gs_w%4)!=0))return -1;
            if(dst_s2&&((H%128)!=0||(ds_w%4)!=0))return -1;
        }
        for(int idx=0;idx<count;idx++)if(slot_of[e0+idx]<0)return -1;
        const size_t w13_e=size_t(2*I)*size_t(gw_w),w2_e=size_t(H)*size_t(dw_w);
        const size_t s13_e=size_t(2*I)*size_t(gs_w),s2_e=size_t(H)*size_t(ds_w);
        const bool split_scale=(!dst_w13&&!dst_w2&&dst_s13&&dst_s2);
        const int n_tasks=split_scale?(count*2):count;
        pack_pool().run(n_tasks,[&](int task) {
            const int idx=split_scale?(task>>1):task;
            const bool do_s13=dst_s13&&(!split_scale||((task&1)==0));
            const bool do_s2=dst_s2&&(!split_scale||((task&1)==1));
            const size_t sl=size_t(slot_of[e0+idx]);
            if(dst_w13) {
                uint8_t *out=dst_w13+size_t(idx)*w13_e;
                const int g0=up_first?I:0,u0=up_first?0:I;
                for(int n=0;n<nodes;n++) {
                    const auto &sh=shards[n];
                    const size_t nb=size_t(IN)*size_t(gw_w);
                    std::memcpy(out+size_t(g0+n*IN)*size_t(gw_w),sh.gate.get()+sl*nb,nb);
                    std::memcpy(out+size_t(u0+n*IN)*size_t(gw_w),sh.up.get()+sl*nb,nb);
                }
            }
            if(dst_w2) {
                uint8_t *out=dst_w2+size_t(idx)*w2_e;
                for(int n=0;n<nodes;n++) {
                    const auto &sh=shards[n];
                    const size_t nb=size_t(HN)*size_t(dw_w);
                    std::memcpy(out+size_t(n*HN)*size_t(dw_w),sh.down.get()+sl*nb,nb);
                }
            }
            if(do_s13) {
                uint8_t *out=dst_s13+size_t(idx)*s13_e;
                if(interleave_scales&&gs_w<=512) {
                    alignas(64) uint8_t tile[128*512];
                    const int total_r=2*I;
                    for(int r0=0;r0<total_r;r0+=128) {
                        for(int dr=0;dr<128;dr++) {
                            const int gr=r0+dr;
                            const bool is_up=up_first?(gr<I):(gr>=I);
                            const int lr=gr<I?gr:(gr-I);
                            const int n=lr/IN,r=lr-n*IN;
                            const auto &sh=shards[n];
                            const size_t row_idx=sl*size_t(IN)+size_t(r);
                            uint8_t *dst_r=tile+size_t(dr)*size_t(gs_w);
                            if(s2b_active) {
                                const uint8_t *sp=(is_up?sh.su.get():sh.sg.get())+row_idx*size_t(s2b_g_rstride);
                                const uint8_t *ep=is_up?sh.esc_u.get():sh.esc_g.get();
                                s2b_decode_row(sp,ep,dst_r,gs_w,s2b_g_chunks,s2b_g_cstride);
                            } else {
                                const uint8_t *sp=(is_up?sh.su.get():sh.sg.get())+row_idx*size_t(gs_w);
                                std::memcpy(dst_r,sp,size_t(gs_w));
                            }
                        }
                        pack_swizzle_128x4_block(tile,out+size_t(r0)*size_t(gs_w),gs_w);
                    }
                } else {
                    alignas(32) uint8_t tmp[1024];
                    const int g0=up_first?I:0,u0=up_first?0:I;
                    for(int n=0;n<nodes;n++) {
                        const auto &sh=shards[n];
                        const size_t base=sl*size_t(IN);
                        for(int r=0;r<IN;r++) {
                            const uint8_t *pg,*pu;
                            if(s2b_active) {
                                s2b_decode_row(sh.sg.get()+(base+size_t(r))*size_t(s2b_g_rstride),sh.esc_g.get(),tmp,gs_w,s2b_g_chunks,s2b_g_cstride);
                                pg=tmp;
                                if(interleave_scales)scatter_swizzle_128x4_row(pg,out,g0+n*IN+r,gs_w);
                                else std::memcpy(out+size_t(g0+n*IN+r)*size_t(gs_w),pg,size_t(gs_w));
                                s2b_decode_row(sh.su.get()+(base+size_t(r))*size_t(s2b_g_rstride),sh.esc_u.get(),tmp,gs_w,s2b_g_chunks,s2b_g_cstride);
                                pu=tmp;
                                if(interleave_scales)scatter_swizzle_128x4_row(pu,out,u0+n*IN+r,gs_w);
                                else std::memcpy(out+size_t(u0+n*IN+r)*size_t(gs_w),pu,size_t(gs_w));
                            } else {
                                pg=sh.sg.get()+(base+size_t(r))*size_t(gs_w);
                                pu=sh.su.get()+(base+size_t(r))*size_t(gs_w);
                                if(interleave_scales) {
                                    scatter_swizzle_128x4_row(pg,out,g0+n*IN+r,gs_w);
                                    scatter_swizzle_128x4_row(pu,out,u0+n*IN+r,gs_w);
                                } else {
                                    std::memcpy(out+size_t(g0+n*IN+r)*size_t(gs_w),pg,size_t(gs_w));
                                    std::memcpy(out+size_t(u0+n*IN+r)*size_t(gs_w),pu,size_t(gs_w));
                                }
                            }
                        }
                    }
                }
            }
            if(do_s2) {
                uint8_t *out=dst_s2+size_t(idx)*s2_e;
                if(interleave_scales&&ds_w<=512) {
                    alignas(64) uint8_t tile[128*512];
                    for(int r0=0;r0<H;r0+=128) {
                        for(int dr=0;dr<128;dr++) {
                            const int gr=r0+dr;
                            const int n=gr/HN,r=gr-n*HN;
                            const auto &sh=shards[n];
                            const size_t row_idx=sl*size_t(HN)+size_t(r);
                            uint8_t *dst_r=tile+size_t(dr)*size_t(ds_w);
                            if(s2b_active) {
                                s2b_decode_row(sh.sd.get()+row_idx*size_t(s2b_d_rstride),sh.esc_d.get(),dst_r,ds_w,s2b_d_chunks,s2b_d_cstride);
                            } else {
                                std::memcpy(dst_r,sh.sd.get()+row_idx*size_t(ds_w),size_t(ds_w));
                            }
                        }
                        pack_swizzle_128x4_block(tile,out+size_t(r0)*size_t(ds_w),ds_w);
                    }
                } else {
                    alignas(32) uint8_t tmp[1024];
                    for(int n=0;n<nodes;n++) {
                        const auto &sh=shards[n];
                        const size_t base=sl*size_t(HN);
                        for(int r=0;r<HN;r++) {
                            const uint8_t *pd;
                            if(s2b_active) {
                                s2b_decode_row(sh.sd.get()+(base+size_t(r))*size_t(s2b_d_rstride),sh.esc_d.get(),tmp,ds_w,s2b_d_chunks,s2b_d_cstride);
                                pd=tmp;
                            } else {
                                pd=sh.sd.get()+(base+size_t(r))*size_t(ds_w);
                            }
                            if(interleave_scales)scatter_swizzle_128x4_row(pd,out,n*HN+r,ds_w);
                            else std::memcpy(out+size_t(n*HN+r)*size_t(ds_w),pd,size_t(ds_w));
                        }
                    }
                }
            }
        });
        return 0;
    }
};
thread_local std::string last_error;
struct Handle {std::shared_ptr<PlanBase> plan;};
}

// Per-ISA builds (XTIER_IMPL_PREFIX=avx512_ / avx2_, one library each) export prefixed names that
// src/dispatch.cpp looks up after dlopen; a single build without the prefix exports xtier_* itself.
#ifdef XTIER_IMPL_PREFIX
#define XTIER_CAT2(a,b) a##b
#define XTIER_CAT(a,b) XTIER_CAT2(a,b)
#define XTIER_API(name) XTIER_CAT(XTIER_IMPL_PREFIX,name)
#pragma GCC visibility push(default)
#else
#define XTIER_API(name) name
#endif
extern "C" {
const char *XTIER_API(xtier_last_error)(){return last_error.c_str();}
const char *XTIER_API(xtier_isa)(){return XTIER_AVX512?"avx512":"avx2";}
void *XTIER_API(xtier_create3)(int hidden,int inter,int experts,int threads,float swiglu_limit,int scale_format,
                    const uint8_t *w13,const uint8_t *w2,const uint8_t *s13,const uint8_t *s2,
                    const float *g13,const float *g2) {
    try {
#if XTIER_AVX512
        if(!__builtin_cpu_supports("avx512bf16")||!__builtin_cpu_supports("avx512bw"))
            throw std::runtime_error("AVX512 BF16/BW required");
#else
        if(!__builtin_cpu_supports("avx2")||!__builtin_cpu_supports("fma"))
            throw std::runtime_error("AVX2/FMA required");
#endif
        const bool empty=!w13&&!w2&&!s13&&!s2;   // all four null: shards allocated, not filled
        if(experts<10||experts>MAX_EXPERTS||threads<1||threads>128||(!empty&&(!w13||!w2||!s13||!s2))||!g13||!g2)
            throw std::runtime_error("Invalid create arguments");
        if(scale_format==2)return new Handle{std::make_shared<Plan<2>>(hidden,inter,experts,threads,swiglu_limit,w13,w2,s13,s2,g13,g2,2)};
        if(scale_format==1)return new Handle{std::make_shared<Plan<1>>(hidden,inter,experts,threads,swiglu_limit,w13,w2,s13,s2,g13,g2,1)};
        if(scale_format!=0)throw std::runtime_error("Unknown scale format");
        return new Handle{std::make_shared<Plan<0>>(hidden,inter,experts,threads,swiglu_limit,w13,w2,s13,s2,g13,g2,0)};
    }catch(const std::exception &e){last_error=e.what();return nullptr;}
}
void *XTIER_API(xtier_create4)(int hidden,int inter,int experts,int slots,int threads,float swiglu_limit,int scale_format,
                    const uint8_t *w13,const uint8_t *w2,const uint8_t *s13,const uint8_t *s2,
                    const float *g13,const float *g2,const int32_t *resident) {
    try {
#if XTIER_AVX512
        if(!__builtin_cpu_supports("avx512bf16")||!__builtin_cpu_supports("avx512bw"))
            throw std::runtime_error("AVX512 BF16/BW required");
#else
        if(!__builtin_cpu_supports("avx2")||!__builtin_cpu_supports("fma"))
            throw std::runtime_error("AVX2/FMA required");
#endif
        const bool empty=!w13&&!w2&&!s13&&!s2;   // all four null: slots allocated, not filled
        if(experts<10||experts>MAX_EXPERTS||slots<1||slots>experts||threads<1||threads>128
           ||(!empty&&(!w13||!w2||!s13||!s2))||!g13||!g2||!resident)
            throw std::runtime_error("Invalid create arguments");
        if(scale_format==2)
            return new Handle{std::make_shared<Plan<2>>(hidden,inter,experts,threads,swiglu_limit,w13,w2,s13,s2,g13,g2,2,
                                                        slots,resident)};
        if(scale_format==1)
            return new Handle{std::make_shared<Plan<1>>(hidden,inter,experts,threads,swiglu_limit,w13,w2,s13,s2,g13,g2,1,
                                                        slots,resident)};
        if(scale_format!=0)throw std::runtime_error("Unknown scale format");
        return new Handle{std::make_shared<Plan<0>>(hidden,inter,experts,threads,swiglu_limit,w13,w2,s13,s2,g13,g2,0,
                                                    slots,resident)};
    }catch(const std::exception &e){last_error=e.what();return nullptr;}
}
int XTIER_API(xtier_cold_attach)(void *plan,void *store,void *io,const int32_t *files,const long long *offsets,
                                  const float *scores,float half_life) {
    if(!plan){last_error="Null plan";return -1;}
    int rc=static_cast<Handle*>(plan)->plan->attach_cold(store,static_cast<const ColdIO*>(io),files,offsets,scores,half_life);
    if(rc)last_error="Invalid cold attach (an expert in neither RAM nor the store, or a forward in progress)";
    return rc;
}
int XTIER_API(xtier_slot_pin)(void *plan,int expert) {return plan?static_cast<Handle*>(plan)->plan->pin(expert):-1;}
void XTIER_API(xtier_slot_unpin)(void *plan,int slot) {if(plan)static_cast<Handle*>(plan)->plan->unpin(slot);}
void XTIER_API(xtier_cold_plan_stats)(void *plan,double *out) {if(plan&&out)static_cast<Handle*>(plan)->plan->cold_stats(out);}
int XTIER_API(xtier_place)(void *plan,int expert,int slot) {
    if(!plan){last_error="Null plan";return -2;}
    int rc=static_cast<Handle*>(plan)->plan->place(expert,slot);
    if(rc<-1)last_error=rc==-3?"Placement during a forward":"Invalid placement";
    return rc;
}
int XTIER_API(xtier_slot_table)(void *plan,int32_t *table) {
    if(!plan||!table){last_error="Invalid slot table query";return -1;}
    int rc=static_cast<Handle*>(plan)->plan->slot_table(table);
    if(rc<0)last_error="Slot table query during a forward";
    return rc;
}
int XTIER_API(xtier_slot_pieces)(void *plan,int slot,int node,void **pointers,size_t *bytes) {
    if(!plan||!pointers||!bytes){last_error="Invalid slot query";return -1;}
    int rc=static_cast<Handle*>(plan)->plan->slot_pieces(slot,node,pointers,bytes);
    if(rc<0)last_error="Invalid slot or node";
    return rc;
}
int XTIER_API(xtier_set_swiglu)(void *plan,float alpha,float beta) {
    if(!plan||!(alpha>0.f)){last_error="Invalid SwiGLU parameters";return -1;}
    static_cast<Handle*>(plan)->plan->set_swiglu(alpha,beta);return 0;
}
int XTIER_API(xtier_set_situ)(void *plan,float gate_cap,float up_cap) {
    if(!plan||!std::isfinite(gate_cap)||gate_cap<0.f||!std::isfinite(up_cap)||up_cap<0.f){
        last_error="Invalid SiTU parameters";return -1;
    }
    static_cast<Handle*>(plan)->plan->set_situ(gate_cap,up_cap);return 0;
}
int XTIER_API(xtier_shape)(void *plan,int *out) {
    if(!plan||!out){last_error="Invalid shape query";return -1;}
    static_cast<Handle*>(plan)->plan->shape(out);return 0;
}
int XTIER_API(xtier_read_probe)(void *plan,int m,int k,const uint16_t *x,const int32_t *ids,const float *rw,float *y) {
    try {
        if(!plan)throw std::runtime_error("Null plan");
        auto &p=*static_cast<Handle*>(plan)->plan;
        p.set_read_only(true);int rc=p.forward(m,k,x,ids,rw,y);p.set_read_only(false);return rc;
    }catch(const std::exception &e){last_error=e.what();return -1;}
}
int XTIER_API(xtier_forward)(void *plan,int m,int k,const uint16_t *x,const int32_t *ids,const float *rw,float *y) {
    try {if(!plan)throw std::runtime_error("Null plan");return static_cast<Handle*>(plan)->plan->forward(m,k,x,ids,rw,y);}
    catch(const std::exception &e){last_error=e.what();return -1;}
}
int XTIER_API(xtier_forward_decode)(void *plan,int m,int k,const uint16_t *x,const int32_t *ids,const float *rw,float *y) {
    try {if(!plan)throw std::runtime_error("Null plan");return static_cast<Handle*>(plan)->plan->forward_decode(m,k,x,ids,rw,y);}
    catch(const std::exception &e){last_error=e.what();return -1;}
}
int XTIER_API(xtier_prestash_l3)(void *plan,const int32_t *experts,int count,const uint32_t *watch_next,const uint32_t *watch_self) {
    try {if(!plan)return 0;return static_cast<Handle*>(plan)->plan->prestash_l3(experts,count,watch_next,watch_self);}
    catch(...){return 0;}
}
void XTIER_API(xtier_tail_stats)(void *plan,double *out) {if(plan&&out)static_cast<Handle*>(plan)->plan->tail_stats(out);}
void *XTIER_API(xtier_retain)(void *plan) {
    try {if(!plan)throw std::runtime_error("Null plan");return new Handle{static_cast<Handle*>(plan)->plan};}
    catch(const std::exception&e){last_error=e.what();return nullptr;}
}
void XTIER_API(xtier_destroy)(void *plan){delete static_cast<Handle*>(plan);}
void XTIER_API(xtier_last_timings)(void *plan,double *out){if(plan&&out)static_cast<Handle*>(plan)->plan->timings(out);}
int XTIER_API(xtier_localize)(void *plan) {
    try {if(!plan)throw std::runtime_error("Null plan");return static_cast<Handle*>(plan)->plan->localize();}
    catch(const std::exception &e){last_error=e.what();return -1;}
}
int XTIER_API(xtier_shard)(void *plan,int node,void **pointers,size_t *bytes) {
    if(!plan||node<0||node>=static_cast<Handle*>(plan)->plan->node_count()||!pointers||!bytes){last_error="Invalid shard query";return -1;}
    static_cast<Handle*>(plan)->plan->shard(node,pointers,bytes);return 0;
}
int XTIER_API(xtier_compress_scales)(void *plan) {
    try {
        if(!plan)throw std::runtime_error("Null plan");
        return static_cast<Handle*>(plan)->plan->compress_scales();
    }catch(const std::exception &e){last_error=e.what();return -1;}
}
int XTIER_API(xtier_scales_compressed)(void *plan) {
    if(!plan){last_error="Null plan";return -1;}
    return static_cast<Handle*>(plan)->plan->scales_compressed();
}
int XTIER_API(xtier_scale_group)(void *plan) {
    if(!plan){last_error="Null plan";return -1;}
    return static_cast<Handle*>(plan)->plan->scale_group();
}
int XTIER_API(xtier_decode_scales)(void *plan,int slot,int node,int piece,uint8_t *dst,size_t dst_bytes) {
    if(!plan||!dst){last_error="Invalid decode_scales arguments";return -1;}
    int rc=static_cast<Handle*>(plan)->plan->decode_scales(slot,node,piece,dst,dst_bytes);
    if(rc<0)last_error="Invalid slot, node, piece or buffer size";
    return rc;
}
int XTIER_API(xtier_pack_chunk)(void *plan,int e0,int e1,int up_first,int interleave_scales,
                                uint8_t *dst_w13,uint8_t *dst_w2,uint8_t *dst_s13,uint8_t *dst_s2) {
    try {
        if(!plan)throw std::runtime_error("Null plan");
        int rc=static_cast<Handle*>(plan)->plan->pack_chunk(e0,e1,up_first,interleave_scales,dst_w13,dst_w2,dst_s13,dst_s2);
        if(rc<0)last_error="Invalid pack_chunk arguments or alignment";
        return rc;
    }catch(const std::exception &e){last_error=e.what();return -1;}
}
int XTIER_API(xtier_nodes)(void *plan) {
    if(!plan){last_error="Null plan";return -1;}
    return static_cast<Handle*>(plan)->plan->node_count();
}
int XTIER_API(xtier_topology_nodes)() {
    try {return topology().nodes;}
    catch(const std::exception &e){last_error=e.what();return -1;}
}
int XTIER_API(xtier_worker_cpus)(int threads,int *cpus,int capacity) {
    try {
        int cores=node_cores(threads);
        if(!cpus||capacity<threads)throw std::runtime_error("CPU buffer too small");
        for(int i=0;i<threads;i++)cpus[i]=worker_cpu(i,cores);
        return threads;
    }catch(const std::exception &e){last_error=e.what();return -1;}
}
}
#ifdef XTIER_IMPL_PREFIX
#pragma GCC visibility pop
#endif
