/*
 * Zero-dependency C11 CausalConvNeXt + Radix-2 STFT + Kaiser-sinc resampler
 * for Krita 5.x (whose embedded Python does not ship NumPy).
 *
 * Parity target: < 1e-5 max abs diff vs lipsync_student_offline_fp32.onnx.
 * License: Apache-2.0
 */

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef __APPLE__
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
#include <Accelerate/Accelerate.h>
#pragma clang diagnostic pop
#endif

#if defined(_WIN32)
#define LS2D_EXPORT __declspec(dllexport)
#else
#define LS2D_EXPORT __attribute__((visibility("default")))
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

static inline float fp16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) {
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
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

LS2D_EXPORT void ls2d_fp16_to_f32(const uint16_t *src, float *dst, int count) {
    if (!src || !dst || count <= 0) {
        return;
    }
    for (int i = 0; i < count; ++i) {
        dst[i] = fp16_to_f32(src[i]);
    }
}

LS2D_EXPORT void ls2d_q4_g64_to_f32(const uint8_t *packed, const uint16_t *scales_fp16, float *dst, int count) {
    if (!packed || !scales_fp16 || !dst || count <= 0) {
        return;
    }
    const int grp = 64;
    for (int i = 0; i < count; ++i) {
        float sc = fp16_to_f32(scales_fp16[i / grp]);
        uint8_t b = packed[i >> 1];
        int q = ((i & 1) == 0) ? ((int)(b & 0x0Fu) - 8) : ((int)((b >> 4) & 0x0Fu) - 8);
        dst[i] = (float)q * sc;
    }
}

LS2D_EXPORT void ls2d_q8_g64_to_f32(const int8_t *qvals, const uint16_t *scales_fp16, float *dst, int count) {
    if (!qvals || !scales_fp16 || !dst || count <= 0) {
        return;
    }
    const int grp = 64;
    for (int i = 0; i < count; ++i) {
        float sc = fp16_to_f32(scales_fp16[i / grp]);
        dst[i] = (float)qvals[i] * sc;
    }
}

/* C[M, N] = A[M, K] @ B[K, N] + bias[N] (row-major) */
static void gemm_bias(
    const float *A,
    const float *B,
    const float *bias,
    float *C,
    int M,
    int N,
    int K
) {
#ifdef __APPLE__
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    cblas_sgemm(
        CblasRowMajor, CblasNoTrans, CblasNoTrans,
        M, N, K,
        1.0f, A, K,
        B, N,
        0.0f, C, N
    );
#pragma clang diagnostic pop
    if (bias != NULL) {
        for (int m = 0; m < M; ++m) {
            float *row = C + (size_t)m * (size_t)N;
            for (int n = 0; n < N; ++n) {
                row[n] += bias[n];
            }
        }
    }
#else
    for (int m = 0; m < M; ++m) {
        float *c_row = C + (size_t)m * (size_t)N;
        if (bias != NULL) {
            memcpy(c_row, bias, (size_t)N * sizeof(float));
        } else {
            memset(c_row, 0, (size_t)N * sizeof(float));
        }
        const float *a_row = A + (size_t)m * (size_t)K;
        for (int k = 0; k < K; ++k) {
            float a = a_row[k];
            const float *b_row = B + (size_t)k * (size_t)N;
            for (int n = 0; n < N; ++n) {
                c_row[n] += a * b_row[n];
            }
        }
    }
#endif
}

static void layer_norm_inplace(float *x, const float *w, const float *b, int T, int C) {
    for (int t = 0; t < T; ++t) {
        float *row = x + (size_t)t * (size_t)C;
        double sum = 0.0;
        for (int c = 0; c < C; ++c) {
            sum += (double)row[c];
        }
        float mean = (float)(sum / (double)C);
        double var_sum = 0.0;
        for (int c = 0; c < C; ++c) {
            float d = row[c] - mean;
            var_sum += (double)(d * d);
        }
        float inv_std = 1.0f / sqrtf((float)(var_sum / (double)C) + LN_EPS);
        for (int c = 0; c < C; ++c) {
            row[c] = (row[c] - mean) * inv_std * w[c] + b[c];
        }
    }
}

static void gelu_inplace(float *x, size_t n) {
    const float inv_sqrt2 = 0.7071067811865476f;
    for (size_t i = 0; i < n; ++i) {
        float v = x[i];
        x[i] = 0.5f * v * (1.0f + erff(v * inv_sqrt2));
    }
}

typedef struct {
    int n_blocks;
    int lookahead;
    int dilations[N_BLOCKS];
    float *stem_w;    /* [160, 288] */
    float *stem_b;    /* [288] */
    float *stem_ln_w; /* [288] */
    float *stem_ln_b; /* [288] */
    float *dw_w[N_BLOCKS];  /* [5, 288] */
    float *dw_b[N_BLOCKS];  /* [288] */
    float *ln_w[N_BLOCKS];  /* [288] */
    float *ln_b[N_BLOCKS];  /* [288] */
    float *pw1_w[N_BLOCKS]; /* [288, 576] */
    float *pw1_b[N_BLOCKS]; /* [576] */
    float *pw2_w[N_BLOCKS]; /* [576, 288] */
    float *pw2_b[N_BLOCKS]; /* [288] */
    float *gamma[N_BLOCKS]; /* [288] */
    float *out_ln_w; /* [288] */
    float *out_ln_b; /* [288] */
    float *v15_w;    /* [288, 15] */
    float *v15_b;    /* [15] */
    float *r9_w;     /* [288, 9] */
    float *r9_b;     /* [9] */
    float *mc_w;     /* [288, 3] */
    float *mc_b;     /* [3] */
} LS2DModel;

static int replace_f32(float **dst, const float *src, size_t n) {
    if (!src) {
        return -1;
    }
    float *p = (float *)malloc(n * sizeof(float));
    if (!p) {
        return -1;
    }
    memcpy(p, src, n * sizeof(float));
    free(*dst);
    *dst = p;
    return 0;
}

LS2D_EXPORT void *ls2d_model_create(int n_blocks, int lookahead, const int *dilations) {
    if (n_blocks <= 0 || n_blocks > N_BLOCKS || lookahead < 0 || lookahead > 32 || !dilations) {
        return NULL;
    }
    for (int i = 0; i < n_blocks; ++i) {
        if (dilations[i] <= 0) {
            return NULL;
        }
    }
    LS2DModel *m = (LS2DModel *)calloc(1, sizeof(LS2DModel));
    if (!m) {
        return NULL;
    }
    m->n_blocks = n_blocks;
    m->lookahead = lookahead;
    for (int i = 0; i < n_blocks; ++i) {
        m->dilations[i] = dilations[i];
    }
    return m;
}

LS2D_EXPORT void ls2d_model_destroy(void *handle) {
    LS2DModel *m = (LS2DModel *)handle;
    if (!m) {
        return;
    }
    free(m->stem_w);
    free(m->stem_b);
    free(m->stem_ln_w);
    free(m->stem_ln_b);
    for (int i = 0; i < m->n_blocks; ++i) {
        free(m->dw_w[i]);
        free(m->dw_b[i]);
        free(m->ln_w[i]);
        free(m->ln_b[i]);
        free(m->pw1_w[i]);
        free(m->pw1_b[i]);
        free(m->pw2_w[i]);
        free(m->pw2_b[i]);
        free(m->gamma[i]);
    }
    free(m->out_ln_w);
    free(m->out_ln_b);
    free(m->v15_w);
    free(m->v15_b);
    free(m->r9_w);
    free(m->r9_b);
    free(m->mc_w);
    free(m->mc_b);
    free(m);
}

LS2D_EXPORT int ls2d_model_set_stem_and_heads(
    void *handle,
    const float *stem_w,
    const float *stem_b,
    const float *stem_ln_w,
    const float *stem_ln_b,
    const float *out_ln_w,
    const float *out_ln_b,
    const float *v15_w,
    const float *v15_b,
    const float *r9_w,
    const float *r9_b,
    const float *mc_w,
    const float *mc_b
) {
    LS2DModel *m = (LS2DModel *)handle;
    if (!m) return -1;
    if (replace_f32(&m->stem_w, stem_w, (size_t)(N_MELS * 2) * CHANNELS) != 0) return -1;
    if (replace_f32(&m->stem_b, stem_b, CHANNELS) != 0) return -1;
    if (replace_f32(&m->stem_ln_w, stem_ln_w, CHANNELS) != 0) return -1;
    if (replace_f32(&m->stem_ln_b, stem_ln_b, CHANNELS) != 0) return -1;
    if (replace_f32(&m->out_ln_w, out_ln_w, CHANNELS) != 0) return -1;
    if (replace_f32(&m->out_ln_b, out_ln_b, CHANNELS) != 0) return -1;
    if (replace_f32(&m->v15_w, v15_w, (size_t)CHANNELS * N_V15) != 0) return -1;
    if (replace_f32(&m->v15_b, v15_b, N_V15) != 0) return -1;
    if (replace_f32(&m->r9_w, r9_w, (size_t)CHANNELS * N_R9) != 0) return -1;
    if (replace_f32(&m->r9_b, r9_b, N_R9) != 0) return -1;
    if (replace_f32(&m->mc_w, mc_w, (size_t)CHANNELS * N_MC) != 0) return -1;
    if (replace_f32(&m->mc_b, mc_b, N_MC) != 0) return -1;
    return 0;
}

LS2D_EXPORT int ls2d_model_set_block(
    void *handle,
    int idx,
    const float *dw_w,
    const float *dw_b,
    const float *ln_w,
    const float *ln_b,
    const float *pw1_w,
    const float *pw1_b,
    const float *pw2_w,
    const float *pw2_b,
    const float *gamma
) {
    LS2DModel *m = (LS2DModel *)handle;
    if (!m || idx < 0 || idx >= m->n_blocks) return -1;
    if (replace_f32(&m->dw_w[idx], dw_w, (size_t)KERNEL_SIZE * CHANNELS) != 0) return -1;
    if (replace_f32(&m->dw_b[idx], dw_b, CHANNELS) != 0) return -1;
    if (replace_f32(&m->ln_w[idx], ln_w, CHANNELS) != 0) return -1;
    if (replace_f32(&m->ln_b[idx], ln_b, CHANNELS) != 0) return -1;
    if (replace_f32(&m->pw1_w[idx], pw1_w, (size_t)CHANNELS * HIDDEN) != 0) return -1;
    if (replace_f32(&m->pw1_b[idx], pw1_b, HIDDEN) != 0) return -1;
    if (replace_f32(&m->pw2_w[idx], pw2_w, (size_t)HIDDEN * CHANNELS) != 0) return -1;
    if (replace_f32(&m->pw2_b[idx], pw2_b, CHANNELS) != 0) return -1;
    if (replace_f32(&m->gamma[idx], gamma, CHANNELS) != 0) return -1;
    return 0;
}

static int model_is_ready(const LS2DModel *m) {
    if (!m->stem_w || !m->stem_b || !m->stem_ln_w || !m->stem_ln_b ||
        !m->out_ln_w || !m->out_ln_b || !m->v15_w || !m->v15_b ||
        !m->r9_w || !m->r9_b || !m->mc_w || !m->mc_b) {
        return 0;
    }
    for (int i = 0; i < m->n_blocks; ++i) {
        if (!m->dw_w[i] || !m->dw_b[i] || !m->ln_w[i] || !m->ln_b[i] ||
            !m->pw1_w[i] || !m->pw1_b[i] || !m->pw2_w[i] || !m->pw2_b[i] ||
            !m->gamma[i]) {
            return 0;
        }
    }
    return 1;
}

LS2D_EXPORT int ls2d_model_forward(
    void *handle,
    const float *mel,
    int t_10ms,
    float *out_v15,
    float *out_r9,
    float *out_mc
) {
    LS2DModel *m = (LS2DModel *)handle;
    if (!m || !mel || !out_v15 || !out_r9 || !out_mc || !model_is_ready(m)) {
        return -1;
    }
    if (t_10ms < 2) {
        return 0;
    }
    if (t_10ms > 3000000) {
        return -1;
    }

    int la = m->lookahead;
    int t_pad = t_10ms + la * 2;
    int t_even = (t_pad / 2) * 2;
    int T = t_even / 2;
    int T_out = T - la;
    if (T_out <= 0) {
        return 0;
    }

    float *pair = (float *)calloc((size_t)T * (N_MELS * 2), sizeof(float));
    float *x = (float *)malloc((size_t)T * CHANNELS * sizeof(float));
    float *h = (float *)malloc((size_t)T * CHANNELS * sizeof(float));
    float *mid = (float *)malloc((size_t)T * HIDDEN * sizeof(float));
    if (!pair || !x || !h || !mid) {
        free(pair);
        free(x);
        free(h);
        free(mid);
        return -1;
    }

    int copy_rows = t_10ms < t_even ? t_10ms : t_even;
    memcpy(pair, mel, (size_t)copy_rows * N_MELS * sizeof(float));

    gemm_bias(pair, m->stem_w, m->stem_b, x, T, CHANNELS, N_MELS * 2);
    free(pair);
    layer_norm_inplace(x, m->stem_ln_w, m->stem_ln_b, T, CHANNELS);
    gelu_inplace(x, (size_t)T * CHANNELS);

    for (int b = 0; b < m->n_blocks; ++b) {
        int d = m->dilations[b];
        const float *dw = m->dw_w[b];
        const float *db = m->dw_b[b];
        int pad_left = (KERNEL_SIZE - 1) * d;

        for (int t = 0; t < T; ++t) {
            float *h_row = h + (size_t)t * CHANNELS;
            memcpy(h_row, db, CHANNELS * sizeof(float));
            for (int j = 0; j < KERNEL_SIZE; ++j) {
                int src_t = t - pad_left + j * d;
                if (src_t >= 0 && src_t < T) {
                    const float *x_row = x + (size_t)src_t * CHANNELS;
                    const float *w_row = dw + (size_t)j * CHANNELS;
                    for (int c = 0; c < CHANNELS; ++c) {
                        h_row[c] += x_row[c] * w_row[c];
                    }
                }
            }
        }

        layer_norm_inplace(h, m->ln_w[b], m->ln_b[b], T, CHANNELS);
        gemm_bias(h, m->pw1_w[b], m->pw1_b[b], mid, T, HIDDEN, CHANNELS);
        gelu_inplace(mid, (size_t)T * HIDDEN);
        gemm_bias(mid, m->pw2_w[b], m->pw2_b[b], h, T, CHANNELS, HIDDEN);

        const float *g = m->gamma[b];
        for (int t = 0; t < T; ++t) {
            float *x_row = x + (size_t)t * CHANNELS;
            const float *h_row = h + (size_t)t * CHANNELS;
            for (int c = 0; c < CHANNELS; ++c) {
                x_row[c] += h_row[c] * g[c];
            }
        }
    }

    float *feat = x + (size_t)la * CHANNELS;
    layer_norm_inplace(feat, m->out_ln_w, m->out_ln_b, T_out, CHANNELS);

    gemm_bias(feat, m->v15_w, m->v15_b, out_v15, T_out, N_V15, CHANNELS);
    gemm_bias(feat, m->r9_w, m->r9_b, out_r9, T_out, N_R9, CHANNELS);
    gemm_bias(feat, m->mc_w, m->mc_b, out_mc, T_out, N_MC, CHANNELS);
    for (int i = 0; i < T_out * N_MC; ++i) {
        float v = out_mc[i];
        if (v < -60.0f) v = -60.0f;
        if (v > 60.0f) v = 60.0f;
        out_mc[i] = 1.0f / (1.0f + expf(-v));
    }

    free(x);
    free(h);
    free(mid);
    return T_out;
}

typedef struct {
    int n_blocks;
    int channels;
    int hidden;
    int lookahead;
    int dilations[VG_MAX_BLOCKS];
    float *stem_w;
    float *stem_b;
    float *stem_ln_w;
    float *stem_ln_b;
    float *dw_w[VG_MAX_BLOCKS];
    float *dw_b[VG_MAX_BLOCKS];
    float *ln_w[VG_MAX_BLOCKS];
    float *ln_b[VG_MAX_BLOCKS];
    float *pw1_w[VG_MAX_BLOCKS];
    float *pw1_b[VG_MAX_BLOCKS];
    float *pw2_w[VG_MAX_BLOCKS];
    float *pw2_b[VG_MAX_BLOCKS];
    float *gamma[VG_MAX_BLOCKS];
    float *out_ln_w;
    float *out_ln_b;
    float *head_w;
    float *head_b;
} LS2DVGate;

LS2D_EXPORT void *ls2d_vgate_create(int n_blocks, int channels, int hidden, int lookahead, const int *dilations) {
    if (n_blocks <= 0 || n_blocks > VG_MAX_BLOCKS || channels <= 0 || channels > 256 ||
        hidden <= 0 || hidden > 512 || lookahead < 0 || lookahead > 32 || !dilations) {
        return NULL;
    }
    for (int i = 0; i < n_blocks; ++i) {
        if (dilations[i] <= 0) return NULL;
    }
    LS2DVGate *v = (LS2DVGate *)calloc(1, sizeof(LS2DVGate));
    if (!v) return NULL;
    v->n_blocks = n_blocks;
    v->channels = channels;
    v->hidden = hidden;
    v->lookahead = lookahead;
    for (int i = 0; i < n_blocks; ++i) v->dilations[i] = dilations[i];
    return v;
}

LS2D_EXPORT void ls2d_vgate_destroy(void *handle) {
    LS2DVGate *v = (LS2DVGate *)handle;
    if (!v) return;
    free(v->stem_w); free(v->stem_b); free(v->stem_ln_w); free(v->stem_ln_b);
    for (int i = 0; i < v->n_blocks; ++i) {
        free(v->dw_w[i]); free(v->dw_b[i]); free(v->ln_w[i]); free(v->ln_b[i]);
        free(v->pw1_w[i]); free(v->pw1_b[i]); free(v->pw2_w[i]); free(v->pw2_b[i]);
        free(v->gamma[i]);
    }
    free(v->out_ln_w); free(v->out_ln_b); free(v->head_w); free(v->head_b);
    free(v);
}

LS2D_EXPORT int ls2d_vgate_set_stem_and_head(
    void *handle,
    const float *stem_w,
    const float *stem_b,
    const float *stem_ln_w,
    const float *stem_ln_b,
    const float *out_ln_w,
    const float *out_ln_b,
    const float *head_w,
    const float *head_b
) {
    LS2DVGate *v = (LS2DVGate *)handle;
    if (!v) return -1;
    size_t C = (size_t)v->channels;
    if (replace_f32(&v->stem_w, stem_w, (size_t)(N_MELS * 2) * C) != 0) return -1;
    if (replace_f32(&v->stem_b, stem_b, C) != 0) return -1;
    if (replace_f32(&v->stem_ln_w, stem_ln_w, C) != 0) return -1;
    if (replace_f32(&v->stem_ln_b, stem_ln_b, C) != 0) return -1;
    if (replace_f32(&v->out_ln_w, out_ln_w, C) != 0) return -1;
    if (replace_f32(&v->out_ln_b, out_ln_b, C) != 0) return -1;
    if (replace_f32(&v->head_w, head_w, C) != 0) return -1;
    if (replace_f32(&v->head_b, head_b, 1) != 0) return -1;
    return 0;
}

LS2D_EXPORT int ls2d_vgate_set_block(
    void *handle,
    int idx,
    const float *dw_w,
    const float *dw_b,
    const float *ln_w,
    const float *ln_b,
    const float *pw1_w,
    const float *pw1_b,
    const float *pw2_w,
    const float *pw2_b,
    const float *gamma
) {
    LS2DVGate *v = (LS2DVGate *)handle;
    if (!v || idx < 0 || idx >= v->n_blocks) return -1;
    size_t C = (size_t)v->channels;
    size_t H = (size_t)v->hidden;
    if (replace_f32(&v->dw_w[idx], dw_w, (size_t)KERNEL_SIZE * C) != 0) return -1;
    if (replace_f32(&v->dw_b[idx], dw_b, C) != 0) return -1;
    if (replace_f32(&v->ln_w[idx], ln_w, C) != 0) return -1;
    if (replace_f32(&v->ln_b[idx], ln_b, C) != 0) return -1;
    if (replace_f32(&v->pw1_w[idx], pw1_w, C * H) != 0) return -1;
    if (replace_f32(&v->pw1_b[idx], pw1_b, H) != 0) return -1;
    if (replace_f32(&v->pw2_w[idx], pw2_w, H * C) != 0) return -1;
    if (replace_f32(&v->pw2_b[idx], pw2_b, C) != 0) return -1;
    if (replace_f32(&v->gamma[idx], gamma, C) != 0) return -1;
    return 0;
}

static int vgate_is_ready(const LS2DVGate *v) {
    if (!v->stem_w || !v->stem_b || !v->stem_ln_w || !v->stem_ln_b ||
        !v->out_ln_w || !v->out_ln_b || !v->head_w || !v->head_b) {
        return 0;
    }
    for (int i = 0; i < v->n_blocks; ++i) {
        if (!v->dw_w[i] || !v->dw_b[i] || !v->ln_w[i] || !v->ln_b[i] ||
            !v->pw1_w[i] || !v->pw1_b[i] || !v->pw2_w[i] || !v->pw2_b[i] || !v->gamma[i]) {
            return 0;
        }
    }
    return 1;
}

LS2D_EXPORT int ls2d_vgate_forward(
    void *handle,
    const float *raw_mel,
    int t_10ms,
    float *out_probs
) {
    LS2DVGate *v = (LS2DVGate *)handle;
    if (!v || !raw_mel || !out_probs || !vgate_is_ready(v)) return -1;
    if (t_10ms < 2) return 0;
    if (t_10ms > 3000000) return -1;

    int la = v->lookahead;
    int C = v->channels;
    int H = v->hidden;
    int t_pad = t_10ms + la * 2;
    int t_even = (t_pad / 2) * 2;
    int T = t_even / 2;
    int T_out = T - la;
    if (T_out <= 0) return 0;

    float *pair = (float *)calloc((size_t)T * (N_MELS * 2), sizeof(float));
    float *x = (float *)malloc((size_t)T * (size_t)C * sizeof(float));
    float *h = (float *)malloc((size_t)T * (size_t)C * sizeof(float));
    float *mid = (float *)malloc((size_t)T * (size_t)H * sizeof(float));
    if (!pair || !x || !h || !mid) {
        free(pair); free(x); free(h); free(mid);
        return -1;
    }

    int copy_rows = t_10ms < t_even ? t_10ms : t_even;
    memcpy(pair, raw_mel, (size_t)copy_rows * N_MELS * sizeof(float));

    gemm_bias(pair, v->stem_w, v->stem_b, x, T, C, N_MELS * 2);
    free(pair);
    layer_norm_inplace(x, v->stem_ln_w, v->stem_ln_b, T, C);
    gelu_inplace(x, (size_t)T * (size_t)C);

    for (int b = 0; b < v->n_blocks; ++b) {
        int d = v->dilations[b];
        const float *dw = v->dw_w[b];
        const float *db = v->dw_b[b];
        int pad_left = (KERNEL_SIZE - 1) * d;
        for (int t = 0; t < T; ++t) {
            float *h_row = h + (size_t)t * (size_t)C;
            memcpy(h_row, db, (size_t)C * sizeof(float));
            for (int j = 0; j < KERNEL_SIZE; ++j) {
                int src_t = t - pad_left + j * d;
                if (src_t >= 0 && src_t < T) {
                    const float *x_row = x + (size_t)src_t * (size_t)C;
                    const float *w_row = dw + (size_t)j * (size_t)C;
                    for (int c = 0; c < C; ++c) h_row[c] += x_row[c] * w_row[c];
                }
            }
        }
        layer_norm_inplace(h, v->ln_w[b], v->ln_b[b], T, C);
        gemm_bias(h, v->pw1_w[b], v->pw1_b[b], mid, T, H, C);
        gelu_inplace(mid, (size_t)T * (size_t)H);
        gemm_bias(mid, v->pw2_w[b], v->pw2_b[b], h, T, C, H);
        const float *g = v->gamma[b];
        for (int t = 0; t < T; ++t) {
            float *x_row = x + (size_t)t * (size_t)C;
            const float *h_row = h + (size_t)t * (size_t)C;
            for (int c = 0; c < C; ++c) x_row[c] += h_row[c] * g[c];
        }
    }

    float *feat = x + (size_t)la * (size_t)C;
    layer_norm_inplace(feat, v->out_ln_w, v->out_ln_b, T_out, C);
    gemm_bias(feat, v->head_w, v->head_b, out_probs, T_out, 1, C);
    for (int i = 0; i < T_out; ++i) {
        float val = out_probs[i];
        if (val < -60.0f) val = -60.0f;
        if (val > 60.0f) val = 60.0f;
        out_probs[i] = 1.0f / (1.0f + expf(-val));
    }

    free(x); free(h); free(mid);
    return T_out;
}

/* Pure C11 Radix-2 FFT (N=512) STFT power spectrogram [n_frames, 257] */
static void fft512(double *re, double *im) {
    const int N = 512;
    int j = 0;
    for (int i = 1; i < N; ++i) {
        int bit = N >> 1;
        while (j & bit) {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if (i < j) {
            double tr = re[i]; re[i] = re[j]; re[j] = tr;
            double ti = im[i]; im[i] = im[j]; im[j] = ti;
        }
    }
    for (int len = 2; len <= N; len <<= 1) {
        double ang = -2.0 * 3.14159265358979323846 / (double)len;
        double wlen_r = cos(ang);
        double wlen_i = sin(ang);
        int half = len >> 1;
        for (int i = 0; i < N; i += len) {
            double wr = 1.0, wi = 0.0;
            for (int k = 0; k < half; ++k) {
                int u = i + k;
                int v = u + half;
                double vr = re[v] * wr - im[v] * wi;
                double vi = re[v] * wi + im[v] * wr;
                re[v] = re[u] - vr;
                im[v] = im[u] - vi;
                re[u] += vr;
                im[u] += vi;
                double nwr = wr * wlen_r - wi * wlen_i;
                wi = wr * wlen_i + wi * wlen_r;
                wr = nwr;
            }
        }
    }
}

LS2D_EXPORT int ls2d_stft_power_512(
    const float *wav,
    int n_samples,
    int left_pad,
    int win_len,
    int hop_len,
    const float *window,
    float *out_power
) {
    if (!wav || !window || !out_power || n_samples < 0 || left_pad < 0 ||
        win_len <= 0 || win_len > 512 || hop_len <= 0) {
        return -1;
    }
    int64_t total64 = (int64_t)n_samples + (int64_t)left_pad;
    if (total64 < (int64_t)win_len) {
        return 0;
    }
    int64_t n_frames64 = 1 + (total64 - (int64_t)win_len) / (int64_t)hop_len;
    if (n_frames64 > INT32_MAX) {
        return -1;
    }
    int n_frames = (int)n_frames64;
    double re[512];
    double im[512];

    for (int f = 0; f < n_frames; ++f) {
        int64_t base = (int64_t)f * (int64_t)hop_len - (int64_t)left_pad;
        for (int i = 0; i < win_len; ++i) {
            int64_t idx = base + (int64_t)i;
            double s = (idx >= 0 && idx < (int64_t)n_samples) ? (double)wav[idx] : 0.0;
            re[i] = s * (double)window[i];
            im[i] = 0.0;
        }
        for (int i = win_len; i < 512; ++i) {
            re[i] = 0.0;
            im[i] = 0.0;
        }
        fft512(re, im);
        float *row = out_power + (size_t)f * 257;
        for (int k = 0; k < 257; ++k) {
            row[k] = (float)(re[k] * re[k] + im[k] * im[k]);
        }
    }
    return n_frames;
}

static double bessel_i0(double x) {
    double sum = 1.0;
    double term = 1.0;
    double y = 0.25 * x * x;
    for (int k = 1; k <= 25; ++k) {
        term *= y / ((double)k * (double)k);
        sum += term;
        if (term < 1e-15 * sum) break;
    }
    return sum;
}

LS2D_EXPORT int ls2d_resample_kaiser(
    const float *src,
    int n_in,
    int orig_sr,
    int target_sr,
    float *dst,
    int max_out
) {
    if (!src || !dst || n_in <= 0 || orig_sr <= 0 || target_sr <= 0 || max_out <= 0) {
        return 0;
    }
    if (orig_sr == target_sr) {
        int n = n_in < max_out ? n_in : max_out;
        memcpy(dst, src, (size_t)n * sizeof(float));
        return n;
    }
    double ratio = (double)target_sr / (double)orig_sr;
    int out_len = (int)llround((double)n_in * ratio);
    if (out_len < 1) out_len = 1;
    if (out_len > max_out) out_len = max_out;

    double cutoff = ratio < 1.0 ? ratio : 1.0;
    int half_w = (int)ceil(16.0 / cutoff);
    double beta = 5.0;
    double i0_beta = bessel_i0(beta);
    const double pi = 3.14159265358979323846;

    for (int i = 0; i < out_len; ++i) {
        double pos = (double)i / ratio;
        int center = (int)floor(pos);
        double frac = pos - (double)center;
        double acc = 0.0;
        double wsum = 0.0;
        for (int tap = -half_w; tap <= half_w; ++tap) {
            double dx = (double)tap - frac;
            double u = dx / (double)half_w;
            if (u < -1.0 || u > 1.0) continue;
            double win = bessel_i0(beta * sqrt(fmax(0.0, 1.0 - u * u))) / i0_beta;
            double xs = dx * cutoff;
            double sinc = (fabs(xs) < 1e-12) ? 1.0 : (sin(pi * xs) / (pi * xs));
            double w = sinc * win;
            wsum += w;
            int idx = center + tap;
            if (idx >= 0 && idx < n_in) {
                acc += (double)src[idx] * w;
            }
        }
        dst[i] = (float)(fabs(wsum) > 1e-12 ? (acc / wsum) : acc);
    }
    return out_len;
}
