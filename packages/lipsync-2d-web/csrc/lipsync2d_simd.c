/*
 * Standalone zero-libc WebAssembly SIMD128 inference engine for lipsync-2d.
 * Implements exact 10-block CausalConvNeXt (offline batch + O(1) ring-buffer streaming)
 * loading compact .ls2d weights (FP16, Q8_g64, or Q4_g64 < 2.0 MiB).
 *
 * Parity target vs lipsync_student_offline_fp32.onnx: < 1e-5 (FP16 weights) / 100% argmax.
 * License: Apache-2.0
 */

#include <stdint.h>
#include <stddef.h>
#if defined(__wasm_simd128__)
#include <wasm_simd128.h>
#endif

#define N_MELS 80
#define CHANNELS 288
#define HIDDEN 576
#define KERNEL_SIZE 5
#define N_BLOCKS 10
#define VG_MAX_BLOCKS 8
#define N_V15 15
#define N_R9 9
#define N_MC 3
#define LN_EPS 1e-6f
#define QUANT_GROUP 64

extern unsigned char __heap_base;
static uintptr_t g_heap_base = 0;
static uintptr_t g_heap_ptr = 0;
static uintptr_t g_io_mark = 0;

static void *arena_alloc(size_t bytes) {
    if (g_heap_ptr == 0) {
        g_heap_base = ((uintptr_t)&__heap_base + 15u) & ~(uintptr_t)15u;
        g_heap_ptr = g_heap_base;
    }
    uintptr_t p = (g_heap_ptr + 15u) & ~(uintptr_t)15u;
    g_heap_ptr = p + bytes;
    return (void *)p;
}

static void mem_zero(void *dst, size_t n) {
    unsigned char *p = (unsigned char *)dst;
    for (size_t i = 0; i < n; ++i) p[i] = 0;
}

static void mem_copy(void *dst, const void *src, size_t n) {
    unsigned char *d = (unsigned char *)dst;
    const unsigned char *s = (const unsigned char *)src;
    for (size_t i = 0; i < n; ++i) d[i] = s[i];
}

static inline float fp16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            exp = 1u;
            while ((mant & 0x0400u) == 0u) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x03FFu;
            bits = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
    }
    union { uint32_t u; float f; } cvt;
    cvt.u = bits;
    return cvt.f;
}

static inline float fast_sqrtf(float x) {
#if defined(__wasm__)
    return __builtin_sqrtf(x);
#else
    float g = x > 0.0f ? x : 0.0f;
    if (g == 0.0f) return 0.0f;
    union { float f; uint32_t u; } u = { g };
    u.u = (u.u >> 1) + 0x1FC00000u;
    float y = u.f;
    y = 0.5f * (y + g / y);
    y = 0.5f * (y + g / y);
    y = 0.5f * (y + g / y);
    return y;
#endif
}

static inline float fast_expf(float x) {
    if (x < -80.0f) return 0.0f;
    if (x > 80.0f) return 5.540622e34f;
    const float inv_ln2 = 1.4426950408889634f;
    const float ln2_hi = 0.693359375f;
    const float ln2_lo = -2.12194440e-4f;
    float kf = x * inv_ln2;
    int32_t k = (int32_t)(kf >= 0.0f ? kf + 0.5f : kf - 0.5f);
    float r = (x - (float)k * ln2_hi) - (float)k * ln2_lo;
    float p = 1.0f + r * (1.0f + r * (0.5f + r * (0.16666667f + r * (0.041666668f + r * 0.008333334f))));
    union { uint32_t u; float f; } sc;
    sc.u = (uint32_t)(k + 127) << 23;
    return p * sc.f;
}

static inline float fast_erff(float x) {
    float sign = x < 0.0f ? -1.0f : 1.0f;
    float ax = x < 0.0f ? -x : x;
    if (ax > 5.5f) return sign;
    float t = 1.0f / (1.0f + 0.3275911f * ax);
    float poly = t * (0.254829592f + t * (-0.284496736f + t * (1.421413741f + t * (-1.453152027f + t * 1.061405429f))));
    return sign * (1.0f - poly * fast_expf(-ax * ax));
}

typedef struct {
    int n_blocks;
    int lookahead;
    int dilations[N_BLOCKS];
    /* Linear weights stored transposed [N, K] for peak SIMD128 dot-product throughput in BOTH offline & M=1 streaming */
    float *stem_wt;   /* [288, 160] */
    float *stem_b;    /* [288] */
    float *stem_ln_w; /* [288] */
    float *stem_ln_b; /* [288] */
    float *dw_w[N_BLOCKS];   /* [5, 288] */
    float *dw_b[N_BLOCKS];   /* [288] */
    float *ln_w[N_BLOCKS];   /* [288] */
    float *ln_b[N_BLOCKS];   /* [288] */
    float *pw1_wt[N_BLOCKS]; /* [576, 288] */
    float *pw1_b[N_BLOCKS];  /* [576] */
    float *pw2_wt[N_BLOCKS]; /* [288, 576] */
    float *pw2_b[N_BLOCKS];  /* [288] */
    float *gamma[N_BLOCKS];  /* [288] */
    float *out_ln_w; /* [288] */
    float *out_ln_b; /* [288] */
    float *v15_wt;   /* [15, 288] */
    float *v15_b;    /* [15] */
    float *r9_wt;    /* [9, 288] */
    float *r9_b;     /* [9] */
    float *mc_wt;    /* [3, 288] */
    float *mc_b;     /* [3] */

    float *ring[N_BLOCKS];
    int ring_len[N_BLOCKS];
    int ring_pos[N_BLOCKS];

    float *s_x;
    float *s_y;
    float *s_h;
} ModelState;

static ModelState g_m;
static int g_loaded = 0;

typedef struct {
    int n_blocks;
    int channels;
    int hidden;
    int lookahead;
    int dilations[VG_MAX_BLOCKS];
    float *stem_wt;
    float *stem_b;
    float *stem_ln_w;
    float *stem_ln_b;
    float *dw_w[VG_MAX_BLOCKS];
    float *dw_b[VG_MAX_BLOCKS];
    float *ln_w[VG_MAX_BLOCKS];
    float *ln_b[VG_MAX_BLOCKS];
    float *pw1_wt[VG_MAX_BLOCKS];
    float *pw1_b[VG_MAX_BLOCKS];
    float *pw2_wt[VG_MAX_BLOCKS];
    float *pw2_b[VG_MAX_BLOCKS];
    float *gamma[VG_MAX_BLOCKS];
    float *out_ln_w;
    float *out_ln_b;
    float *head_wt;
    float *head_b;
} VGateState;

static VGateState g_vg;
static int g_vg_loaded = 0;

#if defined(__wasm_simd128__)
static inline float hsum4(v128_t v) {
    v128_t sh = wasm_i32x4_shuffle(v, v, 2, 3, 0, 1);
    v128_t s1 = wasm_f32x4_add(v, sh);
    v128_t sh2 = wasm_i32x4_shuffle(s1, s1, 1, 0, 3, 2);
    return wasm_f32x4_extract_lane(wasm_f32x4_add(s1, sh2), 0);
}
#endif

/* C[M, N] = A[M, K] @ Bt[N, K]^T + bias[N], where K is a multiple of 16 */
static void gemm_nt_bias_simd(
    const float *restrict A,
    const float *restrict Bt,
    const float *restrict bias,
    float *restrict C,
    int M,
    int N,
    int K
) {
#if defined(__wasm_simd128__)
    int m = 0;
    /* 4x4 register-blocked microkernel for M >= 4 (cuts B memory loads by 2x vs 2x4!) */
    for (; m + 3 < M; m += 4) {
        const float *a0 = A + (size_t)(m + 0) * K;
        const float *a1 = A + (size_t)(m + 1) * K;
        const float *a2 = A + (size_t)(m + 2) * K;
        const float *a3 = A + (size_t)(m + 3) * K;
        float *c0 = C + (size_t)(m + 0) * N;
        float *c1 = C + (size_t)(m + 1) * N;
        float *c2 = C + (size_t)(m + 2) * N;
        float *c3 = C + (size_t)(m + 3) * N;
        int n = 0;
        for (; n + 3 < N; n += 4) {
            const float *b0 = Bt + (size_t)(n + 0) * K;
            const float *b1 = Bt + (size_t)(n + 1) * K;
            const float *b2 = Bt + (size_t)(n + 2) * K;
            const float *b3 = Bt + (size_t)(n + 3) * K;
            v128_t z = wasm_f32x4_splat(0.0f);
            v128_t s00 = z, s01 = z, s02 = z, s03 = z;
            v128_t s10 = z, s11 = z, s12 = z, s13 = z;
            v128_t s20 = z, s21 = z, s22 = z, s23 = z;
            v128_t s30 = z, s31 = z, s32 = z, s33 = z;
            for (int k = 0; k < K; k += 4) {
                v128_t va0 = wasm_v128_load(a0 + k);
                v128_t va1 = wasm_v128_load(a1 + k);
                v128_t va2 = wasm_v128_load(a2 + k);
                v128_t va3 = wasm_v128_load(a3 + k);
                v128_t vb0 = wasm_v128_load(b0 + k);
                v128_t vb1 = wasm_v128_load(b1 + k);
                v128_t vb2 = wasm_v128_load(b2 + k);
                v128_t vb3 = wasm_v128_load(b3 + k);
                s00 = wasm_f32x4_add(s00, wasm_f32x4_mul(va0, vb0));
                s01 = wasm_f32x4_add(s01, wasm_f32x4_mul(va0, vb1));
                s02 = wasm_f32x4_add(s02, wasm_f32x4_mul(va0, vb2));
                s03 = wasm_f32x4_add(s03, wasm_f32x4_mul(va0, vb3));
                s10 = wasm_f32x4_add(s10, wasm_f32x4_mul(va1, vb0));
                s11 = wasm_f32x4_add(s11, wasm_f32x4_mul(va1, vb1));
                s12 = wasm_f32x4_add(s12, wasm_f32x4_mul(va1, vb2));
                s13 = wasm_f32x4_add(s13, wasm_f32x4_mul(va1, vb3));
                s20 = wasm_f32x4_add(s20, wasm_f32x4_mul(va2, vb0));
                s21 = wasm_f32x4_add(s21, wasm_f32x4_mul(va2, vb1));
                s22 = wasm_f32x4_add(s22, wasm_f32x4_mul(va2, vb2));
                s23 = wasm_f32x4_add(s23, wasm_f32x4_mul(va2, vb3));
                s30 = wasm_f32x4_add(s30, wasm_f32x4_mul(va3, vb0));
                s31 = wasm_f32x4_add(s31, wasm_f32x4_mul(va3, vb1));
                s32 = wasm_f32x4_add(s32, wasm_f32x4_mul(va3, vb2));
                s33 = wasm_f32x4_add(s33, wasm_f32x4_mul(va3, vb3));
            }
            float bi0 = bias ? bias[n + 0] : 0.0f;
            float bi1 = bias ? bias[n + 1] : 0.0f;
            float bi2 = bias ? bias[n + 2] : 0.0f;
            float bi3 = bias ? bias[n + 3] : 0.0f;
            c0[n + 0] = hsum4(s00) + bi0; c0[n + 1] = hsum4(s01) + bi1; c0[n + 2] = hsum4(s02) + bi2; c0[n + 3] = hsum4(s03) + bi3;
            c1[n + 0] = hsum4(s10) + bi0; c1[n + 1] = hsum4(s11) + bi1; c1[n + 2] = hsum4(s12) + bi2; c1[n + 3] = hsum4(s13) + bi3;
            c2[n + 0] = hsum4(s20) + bi0; c2[n + 1] = hsum4(s21) + bi1; c2[n + 2] = hsum4(s22) + bi2; c2[n + 3] = hsum4(s23) + bi3;
            c3[n + 0] = hsum4(s30) + bi0; c3[n + 1] = hsum4(s31) + bi1; c3[n + 2] = hsum4(s32) + bi2; c3[n + 3] = hsum4(s33) + bi3;
        }
        for (; n < N; ++n) {
            const float *bn = Bt + (size_t)n * K;
            v128_t z = wasm_f32x4_splat(0.0f);
            v128_t s0 = z, s1 = z, s2 = z, s3 = z;
            for (int k = 0; k < K; k += 4) {
                v128_t vb = wasm_v128_load(bn + k);
                s0 = wasm_f32x4_add(s0, wasm_f32x4_mul(wasm_v128_load(a0 + k), vb));
                s1 = wasm_f32x4_add(s1, wasm_f32x4_mul(wasm_v128_load(a1 + k), vb));
                s2 = wasm_f32x4_add(s2, wasm_f32x4_mul(wasm_v128_load(a2 + k), vb));
                s3 = wasm_f32x4_add(s3, wasm_f32x4_mul(wasm_v128_load(a3 + k), vb));
            }
            float bi = bias ? bias[n] : 0.0f;
            c0[n] = hsum4(s0) + bi; c1[n] = hsum4(s1) + bi; c2[n] = hsum4(s2) + bi; c3[n] = hsum4(s3) + bi;
        }
    }
    /* 2x4 register-blocked microkernel for remaining M >= 2 */
    for (; m + 1 < M; m += 2) {
        const float *a0 = A + (size_t)m * K;
        const float *a1 = a0 + K;
        float *c0 = C + (size_t)m * N;
        float *c1 = c0 + N;
        int n = 0;
        for (; n + 3 < N; n += 4) {
            const float *b0 = Bt + (size_t)(n + 0) * K;
            const float *b1 = Bt + (size_t)(n + 1) * K;
            const float *b2 = Bt + (size_t)(n + 2) * K;
            const float *b3 = Bt + (size_t)(n + 3) * K;
            v128_t s00 = wasm_f32x4_splat(0.0f), s01 = s00, s02 = s00, s03 = s00;
            v128_t s10 = s00, s11 = s00, s12 = s00, s13 = s00;
            for (int k = 0; k < K; k += 4) {
                v128_t va0 = wasm_v128_load(a0 + k);
                v128_t va1 = wasm_v128_load(a1 + k);
                v128_t vb0 = wasm_v128_load(b0 + k);
                v128_t vb1 = wasm_v128_load(b1 + k);
                v128_t vb2 = wasm_v128_load(b2 + k);
                v128_t vb3 = wasm_v128_load(b3 + k);
                s00 = wasm_f32x4_add(s00, wasm_f32x4_mul(va0, vb0));
                s01 = wasm_f32x4_add(s01, wasm_f32x4_mul(va0, vb1));
                s02 = wasm_f32x4_add(s02, wasm_f32x4_mul(va0, vb2));
                s03 = wasm_f32x4_add(s03, wasm_f32x4_mul(va0, vb3));
                s10 = wasm_f32x4_add(s10, wasm_f32x4_mul(va1, vb0));
                s11 = wasm_f32x4_add(s11, wasm_f32x4_mul(va1, vb1));
                s12 = wasm_f32x4_add(s12, wasm_f32x4_mul(va1, vb2));
                s13 = wasm_f32x4_add(s13, wasm_f32x4_mul(va1, vb3));
            }
            c0[n + 0] = hsum4(s00) + (bias ? bias[n + 0] : 0.0f);
            c0[n + 1] = hsum4(s01) + (bias ? bias[n + 1] : 0.0f);
            c0[n + 2] = hsum4(s02) + (bias ? bias[n + 2] : 0.0f);
            c0[n + 3] = hsum4(s03) + (bias ? bias[n + 3] : 0.0f);
            c1[n + 0] = hsum4(s10) + (bias ? bias[n + 0] : 0.0f);
            c1[n + 1] = hsum4(s11) + (bias ? bias[n + 1] : 0.0f);
            c1[n + 2] = hsum4(s12) + (bias ? bias[n + 2] : 0.0f);
            c1[n + 3] = hsum4(s13) + (bias ? bias[n + 3] : 0.0f);
        }
        for (; n < N; ++n) {
            const float *bn = Bt + (size_t)n * K;
            v128_t s0 = wasm_f32x4_splat(0.0f), s1 = s0;
            for (int k = 0; k < K; k += 4) {
                v128_t vb = wasm_v128_load(bn + k);
                s0 = wasm_f32x4_add(s0, wasm_f32x4_mul(wasm_v128_load(a0 + k), vb));
                s1 = wasm_f32x4_add(s1, wasm_f32x4_mul(wasm_v128_load(a1 + k), vb));
            }
            c0[n] = hsum4(s0) + (bias ? bias[n] : 0.0f);
            c1[n] = hsum4(s1) + (bias ? bias[n] : 0.0f);
        }
    }
    /* M=1 streaming fast path: 4-way output unroll with 2x k-unrolling (8 v128 accumulators, zero L1 writes!) */
    for (; m < M; ++m) {
        const float *a0 = A + (size_t)m * K;
        float *c0 = C + (size_t)m * N;
        int n = 0;
        for (; n + 3 < N; n += 4) {
            const float *b0 = Bt + (size_t)(n + 0) * K;
            const float *b1 = Bt + (size_t)(n + 1) * K;
            const float *b2 = Bt + (size_t)(n + 2) * K;
            const float *b3 = Bt + (size_t)(n + 3) * K;
            v128_t s0a = wasm_f32x4_splat(0.0f), s1a = s0a, s2a = s0a, s3a = s0a;
            v128_t s0b = s0a, s1b = s0a, s2b = s0a, s3b = s0a;
            for (int k = 0; k < K; k += 8) {
                v128_t va0 = wasm_v128_load(a0 + k);
                v128_t va1 = wasm_v128_load(a0 + k + 4);
                s0a = wasm_f32x4_add(s0a, wasm_f32x4_mul(va0, wasm_v128_load(b0 + k)));
                s1a = wasm_f32x4_add(s1a, wasm_f32x4_mul(va0, wasm_v128_load(b1 + k)));
                s2a = wasm_f32x4_add(s2a, wasm_f32x4_mul(va0, wasm_v128_load(b2 + k)));
                s3a = wasm_f32x4_add(s3a, wasm_f32x4_mul(va0, wasm_v128_load(b3 + k)));
                s0b = wasm_f32x4_add(s0b, wasm_f32x4_mul(va1, wasm_v128_load(b0 + k + 4)));
                s1b = wasm_f32x4_add(s1b, wasm_f32x4_mul(va1, wasm_v128_load(b1 + k + 4)));
                s2b = wasm_f32x4_add(s2b, wasm_f32x4_mul(va1, wasm_v128_load(b2 + k + 4)));
                s3b = wasm_f32x4_add(s3b, wasm_f32x4_mul(va1, wasm_v128_load(b3 + k + 4)));
            }
            c0[n + 0] = hsum4(wasm_f32x4_add(s0a, s0b)) + (bias ? bias[n + 0] : 0.0f);
            c0[n + 1] = hsum4(wasm_f32x4_add(s1a, s1b)) + (bias ? bias[n + 1] : 0.0f);
            c0[n + 2] = hsum4(wasm_f32x4_add(s2a, s2b)) + (bias ? bias[n + 2] : 0.0f);
            c0[n + 3] = hsum4(wasm_f32x4_add(s3a, s3b)) + (bias ? bias[n + 3] : 0.0f);
        }
        for (; n < N; ++n) {
            const float *bn = Bt + (size_t)n * K;
            v128_t s0 = wasm_f32x4_splat(0.0f);
            for (int k = 0; k < K; k += 4) {
                s0 = wasm_f32x4_add(s0, wasm_f32x4_mul(wasm_v128_load(a0 + k), wasm_v128_load(bn + k)));
            }
            c0[n] = hsum4(s0) + (bias ? bias[n] : 0.0f);
        }
    }
#else
    for (int m = 0; m < M; ++m) {
        const float *a0 = A + (size_t)m * K;
        float *c0 = C + (size_t)m * N;
        for (int n = 0; n < N; ++n) {
            const float *bn = Bt + (size_t)n * K;
            float s = bias ? bias[n] : 0.0f;
            for (int k = 0; k < K; ++k) s += a0[k] * bn[k];
            c0[n] = s;
        }
    }
#endif
}

static void layer_norm_inplace(float *x, const float *w, const float *b, int T, int C) {
    for (int t = 0; t < T; ++t) {
        float *row = x + (size_t)t * C;
#if defined(__wasm_simd128__)
        v128_t vsum = wasm_f32x4_splat(0.0f);
        int c = 0;
        for (; c + 3 < C; c += 4) vsum = wasm_f32x4_add(vsum, wasm_v128_load(row + c));
        float sum = hsum4(vsum);
        for (; c < C; ++c) sum += row[c];
        float mean = sum / (float)C;
        v128_t vmean = wasm_f32x4_splat(mean);
        v128_t vvar = wasm_f32x4_splat(0.0f);
        c = 0;
        for (; c + 3 < C; c += 4) {
            v128_t d = wasm_f32x4_sub(wasm_v128_load(row + c), vmean);
            vvar = wasm_f32x4_add(vvar, wasm_f32x4_mul(d, d));
        }
        float var_sum = hsum4(vvar);
        for (; c < C; ++c) { float d = row[c] - mean; var_sum += d * d; }
        v128_t vinv = wasm_f32x4_splat(1.0f / fast_sqrtf(var_sum / (float)C + LN_EPS));
        c = 0;
        for (; c + 3 < C; c += 4) {
            v128_t v = wasm_f32x4_sub(wasm_v128_load(row + c), vmean);
            v = wasm_f32x4_mul(wasm_f32x4_mul(v, vinv), wasm_v128_load(w + c));
            wasm_v128_store(row + c, wasm_f32x4_add(v, wasm_v128_load(b + c)));
        }
        float inv_std = 1.0f / fast_sqrtf(var_sum / (float)C + LN_EPS);
        for (; c < C; ++c) row[c] = (row[c] - mean) * inv_std * w[c] + b[c];
#else
        float sum = 0.0f;
        for (int c = 0; c < C; ++c) sum += row[c];
        float mean = sum / (float)C;
        float var_sum = 0.0f;
        for (int c = 0; c < C; ++c) {
            float d = row[c] - mean;
            var_sum += d * d;
        }
        float inv_std = 1.0f / fast_sqrtf(var_sum / (float)C + LN_EPS);
        for (int c = 0; c < C; ++c) {
            row[c] = (row[c] - mean) * inv_std * w[c] + b[c];
        }
#endif
    }
}

#if defined(__wasm_simd128__)
static inline v128_t fast_exp4(v128_t x) {
    x = wasm_f32x4_pmax(wasm_f32x4_pmin(x, wasm_f32x4_splat(80.0f)), wasm_f32x4_splat(-80.0f));
    v128_t kf = wasm_f32x4_mul(x, wasm_f32x4_splat(1.4426950408889634f));
    v128_t k_round = wasm_f32x4_nearest(kf);
    v128_t r = wasm_f32x4_sub(wasm_f32x4_sub(x, wasm_f32x4_mul(k_round, wasm_f32x4_splat(0.693359375f))),
                              wasm_f32x4_mul(k_round, wasm_f32x4_splat(-2.12194440e-4f)));
    v128_t p = wasm_f32x4_add(wasm_f32x4_splat(0.041666668f), wasm_f32x4_mul(r, wasm_f32x4_splat(0.008333334f)));
    p = wasm_f32x4_add(wasm_f32x4_splat(0.16666667f), wasm_f32x4_mul(r, p));
    p = wasm_f32x4_add(wasm_f32x4_splat(0.5f), wasm_f32x4_mul(r, p));
    p = wasm_f32x4_add(wasm_f32x4_splat(1.0f), wasm_f32x4_mul(r, p));
    p = wasm_f32x4_add(wasm_f32x4_splat(1.0f), wasm_f32x4_mul(r, p));
    v128_t ki = wasm_i32x4_add(wasm_i32x4_trunc_sat_f32x4(k_round), wasm_i32x4_splat(127));
    v128_t sc = wasm_i32x4_shl(ki, 23);
    return wasm_f32x4_mul(p, sc);
}
#endif

static void gelu_inplace(float *x, size_t n) {
    const float inv_sqrt2 = 0.7071067811865476f;
    size_t i = 0;
#if defined(__wasm_simd128__)
    v128_t v_isq2 = wasm_f32x4_splat(inv_sqrt2);
    v128_t v_one = wasm_f32x4_splat(1.0f);
    v128_t v_half = wasm_f32x4_splat(0.5f);
    v128_t v_p = wasm_f32x4_splat(0.3275911f);
    v128_t v_a1 = wasm_f32x4_splat(0.254829592f);
    v128_t v_a2 = wasm_f32x4_splat(-0.284496736f);
    v128_t v_a3 = wasm_f32x4_splat(1.421413741f);
    v128_t v_a4 = wasm_f32x4_splat(-1.453152027f);
    v128_t v_a5 = wasm_f32x4_splat(1.061405429f);
    v128_t sign_mask = wasm_i32x4_splat((int32_t)0x80000000u);
    for (; i + 3 < n; i += 4) {
        v128_t v = wasm_v128_load(x + i);
        v128_t z = wasm_f32x4_mul(v, v_isq2);
        v128_t az = wasm_f32x4_abs(z);
        v128_t t = wasm_f32x4_div(v_one, wasm_f32x4_add(v_one, wasm_f32x4_mul(v_p, az)));
        v128_t poly = wasm_f32x4_add(v_a4, wasm_f32x4_mul(t, v_a5));
        poly = wasm_f32x4_add(v_a3, wasm_f32x4_mul(t, poly));
        poly = wasm_f32x4_add(v_a2, wasm_f32x4_mul(t, poly));
        poly = wasm_f32x4_add(v_a1, wasm_f32x4_mul(t, poly));
        poly = wasm_f32x4_mul(t, poly);
        v128_t erf_abs = wasm_f32x4_sub(v_one, wasm_f32x4_mul(poly, fast_exp4(wasm_f32x4_neg(wasm_f32x4_mul(az, az)))));
        v128_t erf_v = wasm_v128_or(erf_abs, wasm_v128_and(z, sign_mask));
        v128_t out = wasm_f32x4_mul(wasm_f32x4_mul(v_half, v), wasm_f32x4_add(v_one, erf_v));
        wasm_v128_store(x + i, out);
    }
#endif
    for (; i < n; ++i) {
        float v = x[i];
        x[i] = 0.5f * v * (1.0f + fast_erff(v * inv_sqrt2));
    }
}

static void read_fp16_vec(const uint8_t **ptr, float **dst, size_t count) {
    float *buf = (float *)arena_alloc(count * sizeof(float));
    const uint8_t *p = *ptr;
    for (size_t i = 0; i < count; ++i) {
        uint16_t h = (uint16_t)p[0] | ((uint16_t)p[1] << 8);
        buf[i] = fp16_to_f32(h);
        p += 2;
    }
    *ptr = p;
    *dst = buf;
}

/* Read [K, N] FP16 matrix and store transposed [N, K] for SIMD dot-product layout */
static void read_fp16_mat_transposed(const uint8_t **ptr, float **dst, int K, int N) {
    float *buf = (float *)arena_alloc((size_t)N * K * sizeof(float));
    const uint8_t *p = *ptr;
    for (int k = 0; k < K; ++k) {
        for (int n = 0; n < N; ++n) {
            uint16_t h = (uint16_t)p[0] | ((uint16_t)p[1] << 8);
            buf[(size_t)n * K + k] = fp16_to_f32(h);
            p += 2;
        }
    }
    *ptr = p;
    *dst = buf;
}

/* Read [K, N] PW matrix (FP16, Q4_g64, or Q8_g64) and store transposed [N, K] */
static void read_pw_mat_transposed(const uint8_t **ptr, float **dst, int K, int N, int qmode) {
    if (qmode == 0) {
        read_fp16_mat_transposed(ptr, dst, K, N);
        return;
    }
    size_t count = (size_t)K * N;
    float *buf = (float *)arena_alloc(count * sizeof(float));
    const uint8_t *p = *ptr;
    size_t n_groups = (count + QUANT_GROUP - 1) / QUANT_GROUP;
    const uint8_t *scales_p = p;
    p += n_groups * 2;
    if (qmode == 1) {
        size_t n_bytes = (count + 1) / 2;
        const uint8_t *q_p = p;
        p += n_bytes;
        for (size_t g = 0; g < n_groups; ++g) {
            uint16_t sh = (uint16_t)scales_p[2 * g] | ((uint16_t)scales_p[2 * g + 1] << 8);
            float sc = fp16_to_f32(sh);
            size_t base = g * QUANT_GROUP;
            size_t end = base + QUANT_GROUP < count ? base + QUANT_GROUP : count;
            for (size_t idx = base; idx < end; ++idx) {
                uint8_t b = q_p[idx >> 1];
                int32_t q = ((idx & 1u) == 0u) ? (int32_t)(b & 0x0Fu) - 8 : (int32_t)((b >> 4) & 0x0Fu) - 8;
                size_t k = idx / (size_t)N;
                size_t n = idx % (size_t)N;
                buf[n * (size_t)K + k] = (float)q * sc;
            }
        }
    } else if (qmode == 2) {
        const int8_t *q_p = (const int8_t *)p;
        p += count;
        for (size_t g = 0; g < n_groups; ++g) {
            uint16_t sh = (uint16_t)scales_p[2 * g] | ((uint16_t)scales_p[2 * g + 1] << 8);
            float sc = fp16_to_f32(sh);
            size_t base = g * QUANT_GROUP;
            size_t end = base + QUANT_GROUP < count ? base + QUANT_GROUP : count;
            for (size_t idx = base; idx < end; ++idx) {
                size_t k = idx / (size_t)N;
                size_t n = idx % (size_t)N;
                buf[n * (size_t)K + k] = (float)q_p[idx] * sc;
            }
        }
    }
    *ptr = p;
    *dst = buf;
}

static uint32_t read_u32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

__attribute__((export_name("ls2d_get_io_ptr")))
uint32_t ls2d_get_io_ptr(void) {
    if (g_io_mark == 0) {
        g_heap_base = ((uintptr_t)&__heap_base + 15u) & ~(uintptr_t)15u;
        return (uint32_t)g_heap_base;
    }
    return (uint32_t)g_io_mark;
}

__attribute__((export_name("ls2d_stream_reset")))
void ls2d_stream_reset(void) {
    if (!g_loaded) return;
    for (int b = 0; b < g_m.n_blocks; ++b) {
        mem_zero(g_m.ring[b], (size_t)g_m.ring_len[b] * CHANNELS * sizeof(float));
        g_m.ring_pos[b] = 0;
    }
}

__attribute__((export_name("ls2d_load_ls2d")))
int32_t ls2d_load_ls2d(uint32_t src_ptr, uint32_t byte_len) {
    if (byte_len < 64) return -1;
    const uint8_t *raw = (const uint8_t *)(uintptr_t)src_ptr;
    if (raw[0] != 'L' || raw[1] != 'S' || raw[2] != '2' || raw[3] != 'D') return -2;

    uint32_t version = read_u32(raw + 4);
    uint32_t n_blocks = read_u32(raw + 8);
    uint32_t channels = read_u32(raw + 12);
    uint32_t hidden = read_u32(raw + 16);
    uint32_t lookahead = read_u32(raw + 20);
    uint32_t qmode = read_u32(raw + 24);
    if (version != 1 || n_blocks != N_BLOCKS || channels != CHANNELS || hidden != HIDDEN) return -3;

    g_heap_base = (((uintptr_t)src_ptr + byte_len) + 15u) & ~(uintptr_t)15u;
    g_heap_ptr = g_heap_base;
    g_vg_loaded = 0;

    g_m.n_blocks = (int)n_blocks;
    g_m.lookahead = (int)lookahead;
    const uint8_t *p = raw + 28;
    for (int b = 0; b < N_BLOCKS; ++b) {
        g_m.dilations[b] = (int)read_u32(p);
        p += 4;
    }

    read_fp16_mat_transposed(&p, &g_m.stem_wt, 160, CHANNELS);
    read_fp16_vec(&p, &g_m.stem_b, CHANNELS);
    read_fp16_vec(&p, &g_m.stem_ln_w, CHANNELS);
    read_fp16_vec(&p, &g_m.stem_ln_b, CHANNELS);

    for (int b = 0; b < N_BLOCKS; ++b) {
        read_fp16_vec(&p, &g_m.dw_w[b], KERNEL_SIZE * CHANNELS);
        read_fp16_vec(&p, &g_m.dw_b[b], CHANNELS);
        read_fp16_vec(&p, &g_m.ln_w[b], CHANNELS);
        read_fp16_vec(&p, &g_m.ln_b[b], CHANNELS);
        read_pw_mat_transposed(&p, &g_m.pw1_wt[b], CHANNELS, HIDDEN, (int)qmode);
        read_fp16_vec(&p, &g_m.pw1_b[b], HIDDEN);
        read_pw_mat_transposed(&p, &g_m.pw2_wt[b], HIDDEN, CHANNELS, (int)qmode);
        read_fp16_vec(&p, &g_m.pw2_b[b], CHANNELS);
        read_fp16_vec(&p, &g_m.gamma[b], CHANNELS);
    }

    read_fp16_vec(&p, &g_m.out_ln_w, CHANNELS);
    read_fp16_vec(&p, &g_m.out_ln_b, CHANNELS);
    read_fp16_mat_transposed(&p, &g_m.v15_wt, CHANNELS, N_V15);
    read_fp16_vec(&p, &g_m.v15_b, N_V15);
    read_fp16_mat_transposed(&p, &g_m.r9_wt, CHANNELS, N_R9);
    read_fp16_vec(&p, &g_m.r9_b, N_R9);
    read_fp16_mat_transposed(&p, &g_m.mc_wt, CHANNELS, N_MC);
    read_fp16_vec(&p, &g_m.mc_b, N_MC);

    /* Optional trailing VGAT chunk for standalone causal VocalGate */
    if ((size_t)(p - raw) + 28u <= (size_t)byte_len &&
        p[0] == 'V' && p[1] == 'G' && p[2] == 'A' && p[3] == 'T') {
        uint32_t vg_ver = read_u32(p + 4);
        uint32_t vg_nb = read_u32(p + 8);
        uint32_t vg_c = read_u32(p + 12);
        uint32_t vg_h = read_u32(p + 16);
        uint32_t vg_la = read_u32(p + 20);
        uint32_t vg_qm = read_u32(p + 24);
        if (vg_ver != 1 || vg_nb == 0 || vg_nb > VG_MAX_BLOCKS ||
            vg_c == 0 || (vg_c & 7u) != 0 || vg_h == 0 || (vg_h & 7u) != 0) {
            return -4;
        }
        p += 28;
        g_vg.n_blocks = (int)vg_nb;
        g_vg.channels = (int)vg_c;
        g_vg.hidden = (int)vg_h;
        g_vg.lookahead = (int)vg_la;
        for (int b = 0; b < g_vg.n_blocks; ++b) {
            g_vg.dilations[b] = (int)read_u32(p);
            p += 4;
        }
        read_fp16_mat_transposed(&p, &g_vg.stem_wt, 160, g_vg.channels);
        read_fp16_vec(&p, &g_vg.stem_b, (size_t)g_vg.channels);
        read_fp16_vec(&p, &g_vg.stem_ln_w, (size_t)g_vg.channels);
        read_fp16_vec(&p, &g_vg.stem_ln_b, (size_t)g_vg.channels);
        for (int b = 0; b < g_vg.n_blocks; ++b) {
            read_fp16_vec(&p, &g_vg.dw_w[b], (size_t)KERNEL_SIZE * (size_t)g_vg.channels);
            read_fp16_vec(&p, &g_vg.dw_b[b], (size_t)g_vg.channels);
            read_fp16_vec(&p, &g_vg.ln_w[b], (size_t)g_vg.channels);
            read_fp16_vec(&p, &g_vg.ln_b[b], (size_t)g_vg.channels);
            read_pw_mat_transposed(&p, &g_vg.pw1_wt[b], g_vg.channels, g_vg.hidden, (int)vg_qm);
            read_fp16_vec(&p, &g_vg.pw1_b[b], (size_t)g_vg.hidden);
            read_pw_mat_transposed(&p, &g_vg.pw2_wt[b], g_vg.hidden, g_vg.channels, (int)vg_qm);
            read_fp16_vec(&p, &g_vg.pw2_b[b], (size_t)g_vg.channels);
            read_fp16_vec(&p, &g_vg.gamma[b], (size_t)g_vg.channels);
        }
        read_fp16_vec(&p, &g_vg.out_ln_w, (size_t)g_vg.channels);
        read_fp16_vec(&p, &g_vg.out_ln_b, (size_t)g_vg.channels);
        read_fp16_mat_transposed(&p, &g_vg.head_wt, g_vg.channels, 1);
        read_fp16_vec(&p, &g_vg.head_b, 1);
        g_vg_loaded = 1;
    }

    for (int b = 0; b < N_BLOCKS; ++b) {
        int rlen = (KERNEL_SIZE - 1) * g_m.dilations[b] + 1;
        g_m.ring_len[b] = rlen;
        g_m.ring[b] = (float *)arena_alloc((size_t)rlen * CHANNELS * sizeof(float));
        g_m.ring_pos[b] = 0;
    }
    g_m.s_x = (float *)arena_alloc(CHANNELS * sizeof(float));
    g_m.s_y = (float *)arena_alloc(CHANNELS * sizeof(float));
    g_m.s_h = (float *)arena_alloc(HIDDEN * sizeof(float));

    g_io_mark = (g_heap_ptr + 15u) & ~(uintptr_t)15u;
    g_loaded = 1;
    ls2d_stream_reset();
    return 0;
}

/* Exact offline CausalConvNeXt forward matching numpy_infer.py & ONNX FP32 (< 1e-5 diff on FP16) */
__attribute__((export_name("ls2d_forward_offline")))
int32_t ls2d_forward_offline(
    uint32_t mel_ptr,
    int32_t t10,
    uint32_t v15_out_ptr,
    uint32_t r9_out_ptr,
    uint32_t mc_out_ptr,
    uint32_t scratch_ptr
) {
    if (!g_loaded || t10 < 2) return -1;
    int la = g_m.lookahead;
    int T_out = t10 / 2;
    int T = T_out + la;
    const float *mel = (const float *)(uintptr_t)mel_ptr;
    float *v15_out = (float *)(uintptr_t)v15_out_ptr;
    float *r9_out = (float *)(uintptr_t)r9_out_ptr;
    float *mc_out = (float *)(uintptr_t)mc_out_ptr;

    uintptr_t sp = ((uintptr_t)scratch_ptr + 15u) & ~(uintptr_t)15u;
    float *mel_pad = (float *)sp; sp += (size_t)T * 160 * sizeof(float);
    float *x = (float *)sp;       sp += (size_t)T * CHANNELS * sizeof(float);
    float *y = (float *)sp;       sp += (size_t)T * CHANNELS * sizeof(float);
    float *h = (float *)sp;       sp += (size_t)T * HIDDEN * sizeof(float);

    /* Pad mel right with la*2 zero 10ms frames matching numpy_infer.py (preserve odd trailing frame) */
    int t_even = 2 * T;
    int copy_rows = t10 < t_even ? t10 : t_even;
    mem_copy(mel_pad, mel, (size_t)copy_rows * N_MELS * sizeof(float));
    if (copy_rows < t_even) {
        mem_zero(mel_pad + (size_t)copy_rows * N_MELS, (size_t)(t_even - copy_rows) * N_MELS * sizeof(float));
    }

    /* Stem: [T, 160] @ [288, 160]^T + b -> LN -> GELU */
    gemm_nt_bias_simd(mel_pad, g_m.stem_wt, g_m.stem_b, x, T, CHANNELS, 160);
    layer_norm_inplace(x, g_m.stem_ln_w, g_m.stem_ln_b, T, CHANNELS);
    gelu_inplace(x, (size_t)T * CHANNELS);

    for (int b = 0; b < g_m.n_blocks; ++b) {
        int d = g_m.dilations[b];
        const float *dw = g_m.dw_w[b];
        const float *db = g_m.dw_b[b];
        for (int t = 0; t < T; ++t) {
            float *y_row = y + (size_t)t * CHANNELS;
            mem_copy(y_row, db, CHANNELS * sizeof(float));
            for (int k = 0; k < KERNEL_SIZE; ++k) {
                int src_t = t - (KERNEL_SIZE - 1 - k) * d;
                if (src_t < 0) continue;
                const float *x_row = x + (size_t)src_t * CHANNELS;
                const float *wk = dw + (size_t)k * CHANNELS;
#if defined(__wasm_simd128__)
                for (int c = 0; c < CHANNELS; c += 4) {
                    v128_t vy = wasm_v128_load(y_row + c);
                    v128_t vx = wasm_v128_load(x_row + c);
                    v128_t vw = wasm_v128_load(wk + c);
                    wasm_v128_store(y_row + c, wasm_f32x4_add(vy, wasm_f32x4_mul(vx, vw)));
                }
#else
                for (int c = 0; c < CHANNELS; ++c) y_row[c] += x_row[c] * wk[c];
#endif
            }
        }
        layer_norm_inplace(y, g_m.ln_w[b], g_m.ln_b[b], T, CHANNELS);
        gemm_nt_bias_simd(y, g_m.pw1_wt[b], g_m.pw1_b[b], h, T, HIDDEN, CHANNELS);
        gelu_inplace(h, (size_t)T * HIDDEN);
        gemm_nt_bias_simd(h, g_m.pw2_wt[b], g_m.pw2_b[b], y, T, CHANNELS, HIDDEN);
        const float *gm = g_m.gamma[b];
        for (int t = 0; t < T; ++t) {
            float *xr = x + (size_t)t * CHANNELS;
            const float *yr = y + (size_t)t * CHANNELS;
#if defined(__wasm_simd128__)
            for (int c = 0; c < CHANNELS; c += 4) {
                v128_t vx = wasm_v128_load(xr + c);
                v128_t vy = wasm_v128_load(yr + c);
                v128_t vg = wasm_v128_load(gm + c);
                wasm_v128_store(xr + c, wasm_f32x4_add(vx, wasm_f32x4_mul(vy, vg)));
            }
#else
            for (int c = 0; c < CHANNELS; ++c) xr[c] += yr[c] * gm[c];
#endif
        }
    }

    /* Slice x[la:] -> out_ln -> heads */
    float *feat = x + (size_t)la * CHANNELS;
    layer_norm_inplace(feat, g_m.out_ln_w, g_m.out_ln_b, T_out, CHANNELS);
    gemm_nt_bias_simd(feat, g_m.v15_wt, g_m.v15_b, v15_out, T_out, N_V15, CHANNELS);
    gemm_nt_bias_simd(feat, g_m.r9_wt, g_m.r9_b, r9_out, T_out, N_R9, CHANNELS);
    gemm_nt_bias_simd(feat, g_m.mc_wt, g_m.mc_b, mc_out, T_out, N_MC, CHANNELS);
    for (int i = 0; i < T_out * N_MC; ++i) {
        mc_out[i] = 1.0f / (1.0f + fast_expf(-mc_out[i]));
    }
    return T_out;
}

__attribute__((export_name("ls2d_has_vgate")))
int32_t ls2d_has_vgate(void) {
    return g_vg_loaded;
}

__attribute__((export_name("ls2d_vgate_offline")))
int32_t ls2d_vgate_offline(
    uint32_t raw_mel_ptr,
    int32_t t10,
    uint32_t probs_out_ptr,
    uint32_t scratch_ptr
) {
    if (!g_vg_loaded || t10 < 2) return -1;
    int la = g_vg.lookahead;
    int C = g_vg.channels;
    int H = g_vg.hidden;
    int T_out = t10 / 2;
    int T = T_out + la;
    const float *mel = (const float *)(uintptr_t)raw_mel_ptr;
    float *out = (float *)(uintptr_t)probs_out_ptr;

    uintptr_t sp = ((uintptr_t)scratch_ptr + 15u) & ~(uintptr_t)15u;
    float *mel_pad = (float *)sp; sp += (size_t)T * 160 * sizeof(float);
    float *x = (float *)sp;       sp += (size_t)T * (size_t)C * sizeof(float);
    float *y = (float *)sp;       sp += (size_t)T * (size_t)C * sizeof(float);
    float *h = (float *)sp;       sp += (size_t)T * (size_t)H * sizeof(float);

    int t_even = 2 * T;
    int copy_rows = t10 < t_even ? t10 : t_even;
    mem_copy(mel_pad, mel, (size_t)copy_rows * N_MELS * sizeof(float));
    if (copy_rows < t_even) {
        mem_zero(mel_pad + (size_t)copy_rows * N_MELS, (size_t)(t_even - copy_rows) * N_MELS * sizeof(float));
    }

    gemm_nt_bias_simd(mel_pad, g_vg.stem_wt, g_vg.stem_b, x, T, C, 160);
    layer_norm_inplace(x, g_vg.stem_ln_w, g_vg.stem_ln_b, T, C);
    gelu_inplace(x, (size_t)T * (size_t)C);

    for (int b = 0; b < g_vg.n_blocks; ++b) {
        int d = g_vg.dilations[b];
        const float *dw = g_vg.dw_w[b];
        const float *db = g_vg.dw_b[b];
        for (int t = 0; t < T; ++t) {
            float *y_row = y + (size_t)t * (size_t)C;
            mem_copy(y_row, db, (size_t)C * sizeof(float));
            for (int k = 0; k < KERNEL_SIZE; ++k) {
                int src_t = t - (KERNEL_SIZE - 1 - k) * d;
                if (src_t < 0) continue;
                const float *x_row = x + (size_t)src_t * (size_t)C;
                const float *wk = dw + (size_t)k * (size_t)C;
#if defined(__wasm_simd128__)
                for (int c = 0; c < C; c += 4) {
                    v128_t vy = wasm_v128_load(y_row + c);
                    v128_t vx = wasm_v128_load(x_row + c);
                    v128_t vw = wasm_v128_load(wk + c);
                    wasm_v128_store(y_row + c, wasm_f32x4_add(vy, wasm_f32x4_mul(vx, vw)));
                }
#else
                for (int c = 0; c < C; ++c) y_row[c] += x_row[c] * wk[c];
#endif
            }
        }
        layer_norm_inplace(y, g_vg.ln_w[b], g_vg.ln_b[b], T, C);
        gemm_nt_bias_simd(y, g_vg.pw1_wt[b], g_vg.pw1_b[b], h, T, H, C);
        gelu_inplace(h, (size_t)T * (size_t)H);
        gemm_nt_bias_simd(h, g_vg.pw2_wt[b], g_vg.pw2_b[b], y, T, C, H);
        const float *gm = g_vg.gamma[b];
        for (int t = 0; t < T; ++t) {
            float *xr = x + (size_t)t * (size_t)C;
            const float *yr = y + (size_t)t * (size_t)C;
#if defined(__wasm_simd128__)
            for (int c = 0; c < C; c += 4) {
                v128_t vx = wasm_v128_load(xr + c);
                v128_t vy = wasm_v128_load(yr + c);
                v128_t vg = wasm_v128_load(gm + c);
                wasm_v128_store(xr + c, wasm_f32x4_add(vx, wasm_f32x4_mul(vy, vg)));
            }
#else
            for (int c = 0; c < C; ++c) xr[c] += yr[c] * gm[c];
#endif
        }
    }

    float *feat = x + (size_t)la * (size_t)C;
    layer_norm_inplace(feat, g_vg.out_ln_w, g_vg.out_ln_b, T_out, C);
    gemm_nt_bias_simd(feat, g_vg.head_wt, g_vg.head_b, out, T_out, 1, C);
    for (int i = 0; i < T_out; ++i) {
        float v = out[i];
        if (v < -60.0f) v = -60.0f;
        if (v > 60.0f) v = 60.0f;
        out[i] = 1.0f / (1.0f + fast_expf(-v));
    }
    return T_out;
}

/* Stateful O(1) ring-buffer streaming step matching streaming ONNX exactly */
__attribute__((export_name("ls2d_stream_step")))
int32_t ls2d_stream_step(
    uint32_t mel_ptr,
    int32_t t10,
    uint32_t v15_out_ptr,
    uint32_t r9_out_ptr,
    uint32_t mc_out_ptr
) {
    if (!g_loaded || t10 < 2) return -1;
    int T = t10 / 2;
    const float *mel = (const float *)(uintptr_t)mel_ptr;
    float *v15_out = (float *)(uintptr_t)v15_out_ptr;
    float *r9_out = (float *)(uintptr_t)r9_out_ptr;
    float *mc_out = (float *)(uintptr_t)mc_out_ptr;

    float *x = g_m.s_x;
    float *y = g_m.s_y;
    float *h = g_m.s_h;

    for (int t = 0; t < T; ++t) {
        gemm_nt_bias_simd(mel + (size_t)t * 160, g_m.stem_wt, g_m.stem_b, x, 1, CHANNELS, 160);
        layer_norm_inplace(x, g_m.stem_ln_w, g_m.stem_ln_b, 1, CHANNELS);
        gelu_inplace(x, CHANNELS);

        for (int b = 0; b < g_m.n_blocks; ++b) {
            int d = g_m.dilations[b];
            int rlen = g_m.ring_len[b];
            int pos = g_m.ring_pos[b];
            float *ring = g_m.ring[b];

            mem_copy(ring + (size_t)pos * CHANNELS, x, CHANNELS * sizeof(float));

            const float *dw = g_m.dw_w[b];
            mem_copy(y, g_m.dw_b[b], CHANNELS * sizeof(float));
            for (int k = 0; k < KERNEL_SIZE; ++k) {
                int lag = (KERNEL_SIZE - 1 - k) * d;
                int ridx = pos - lag;
                if (ridx < 0) ridx += rlen;
                const float *xr = ring + (size_t)ridx * CHANNELS;
                const float *wk = dw + (size_t)k * CHANNELS;
#if defined(__wasm_simd128__)
                for (int c = 0; c < CHANNELS; c += 4) {
                    v128_t vy = wasm_v128_load(y + c);
                    v128_t vx = wasm_v128_load(xr + c);
                    v128_t vw = wasm_v128_load(wk + c);
                    wasm_v128_store(y + c, wasm_f32x4_add(vy, wasm_f32x4_mul(vx, vw)));
                }
#else
                for (int c = 0; c < CHANNELS; ++c) y[c] += xr[c] * wk[c];
#endif
            }
            g_m.ring_pos[b] = (pos + 1 == rlen) ? 0 : (pos + 1);

            layer_norm_inplace(y, g_m.ln_w[b], g_m.ln_b[b], 1, CHANNELS);
            gemm_nt_bias_simd(y, g_m.pw1_wt[b], g_m.pw1_b[b], h, 1, HIDDEN, CHANNELS);
            gelu_inplace(h, HIDDEN);
            gemm_nt_bias_simd(h, g_m.pw2_wt[b], g_m.pw2_b[b], y, 1, CHANNELS, HIDDEN);
            const float *gm = g_m.gamma[b];
#if defined(__wasm_simd128__)
            for (int c = 0; c < CHANNELS; c += 4) {
                v128_t vx = wasm_v128_load(x + c);
                v128_t vy = wasm_v128_load(y + c);
                v128_t vg = wasm_v128_load(gm + c);
                wasm_v128_store(x + c, wasm_f32x4_add(vx, wasm_f32x4_mul(vy, vg)));
            }
#else
            for (int c = 0; c < CHANNELS; ++c) x[c] += y[c] * gm[c];
#endif
        }

        layer_norm_inplace(x, g_m.out_ln_w, g_m.out_ln_b, 1, CHANNELS);
        gemm_nt_bias_simd(x, g_m.v15_wt, g_m.v15_b, v15_out + (size_t)t * N_V15, 1, N_V15, CHANNELS);
        gemm_nt_bias_simd(x, g_m.r9_wt, g_m.r9_b, r9_out + (size_t)t * N_R9, 1, N_R9, CHANNELS);
        gemm_nt_bias_simd(x, g_m.mc_wt, g_m.mc_b, mc_out + (size_t)t * N_MC, 1, N_MC, CHANNELS);
        for (int c = 0; c < N_MC; ++c) {
            float v = mc_out[(size_t)t * N_MC + c];
            mc_out[(size_t)t * N_MC + c] = 1.0f / (1.0f + fast_expf(-v));
        }
    }
    return T;
}
