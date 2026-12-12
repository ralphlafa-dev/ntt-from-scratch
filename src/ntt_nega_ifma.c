#include "ntt_nega_ifma.h"

#if defined(__x86_64__) && \
    ((defined(__clang__) && __clang_major__ >= 16) || \
     (!defined(__clang__) && defined(__GNUC__) && __GNUC__ >= 13))

#include "mod_arith.h"
#include <immintrin.h>
#include <stdlib.h>

// Enabled per function, so the rest of the library runs on any x86-64
#define IFMA_FN __attribute__((target("avx2,avxifma")))

struct ntt_ifma_ctx {
    size_t n;
    uint64_t q;
    uint64_t n_inv, n_inv_quot;     // 1/n
    uint64_t n_inv_w, n_inv_w_quot; // 1/n times the last inverse twiddle
    // Four arrays of n inside one allocation. A *_quot entry is the 52-bit
    // Shoup quotient floor(w * 2^52 / q).
    uint64_t *fwd, *fwd_quot, *inv, *inv_quot;
};

// Multiplier vector with its quotients
typedef struct {
    __m256i w, quot;
} vtwiddle;

static uint64_t quot52(uint64_t w, uint64_t q) {
    return (uint64_t)(((__uint128_t)w << 52) / q);
}

ntt_ifma_ctx *ntt_ifma_create(size_t n, uint64_t q, const uint64_t *fwd,
                              const uint64_t *inv, uint64_t n_inv) {
    // Lazy values reach 4q and must fit the 52-bit multiplier inputs.
    // Two vectors is the smallest size the shuffled stages handle.
    if (n < 8 || q >= (1ULL << 50))
        return NULL;
    if (!__builtin_cpu_supports("avx2") || !__builtin_cpu_supports("avxifma"))
        return NULL;
    if (n > SIZE_MAX / (4 * sizeof(uint64_t)))
        return NULL;

    ntt_ifma_ctx *ctx = malloc(sizeof(*ctx));
    // n >= 8, so the size is a multiple of the alignment
    uint64_t *mem = aligned_alloc(64, 4 * n * sizeof(uint64_t));
    if (!ctx || !mem) {
        free(ctx);
        free(mem);
        return NULL;
    }
    ctx->n = n;
    ctx->q = q;
    ctx->fwd = mem;
    ctx->fwd_quot = mem + n;
    ctx->inv = mem + 2 * n;
    ctx->inv_quot = mem + 3 * n;
    for (size_t i = 0; i < n; i++) {
        ctx->fwd[i] = fwd[i];
        ctx->fwd_quot[i] = quot52(fwd[i], q);
        ctx->inv[i] = inv[i];
        ctx->inv_quot[i] = quot52(inv[i], q);
    }
    ctx->n_inv = n_inv;
    ctx->n_inv_quot = quot52(n_inv, q);
    ctx->n_inv_w = mod_mul(n_inv, inv[1], q);
    ctx->n_inv_w_quot = quot52(ctx->n_inv_w, q);
    return ctx;
}

void ntt_ifma_destroy(ntt_ifma_ctx *ctx) {
    if (!ctx)
        return;
    free(ctx->fwd); // owns all four arrays
    free(ctx);
}

IFMA_FN static inline __m256i load(const uint64_t *p) {
    return _mm256_loadu_si256((const __m256i *)p);
}

IFMA_FN static inline void store(uint64_t *p, __m256i v) {
    _mm256_storeu_si256((__m256i *)p, v);
}

IFMA_FN static inline __m256i set1(uint64_t x) {
    return _mm256_set1_epi64x((long long)x);
}

IFMA_FN static inline vtwiddle tw_set1(uint64_t w, uint64_t quot) {
    vtwiddle t = {set1(w), set1(quot)};
    return t;
}

// [w0, w0, w1, w1]: one twiddle per 4-element block
IFMA_FN static inline __m256i load_dup2(const uint64_t *p) {
    __m128i v = _mm_loadu_si128((const __m128i *)p);
    return _mm256_permute4x64_epi64(_mm256_castsi128_si256(v), 0x50);
}

// x >= m ? x - m : x, for x, m < 2^63
IFMA_FN static inline __m256i cond_sub(__m256i x, __m256i m) {
    __m256i lt = _mm256_cmpgt_epi64(m, x);
    return _mm256_sub_epi64(x, _mm256_andnot_si256(lt, m));
}

// Shoup multiplication x * w mod q, result in [0, 2q) for any x < 2^52.
// The result fits in 52 bits, so low halves mod 2^52 are enough.
IFMA_FN static inline __m256i mul_lazy(__m256i x, vtwiddle t, __m256i q) {
    const __m256i zero = _mm256_setzero_si256();
    const __m256i mask = set1((1ULL << 52) - 1);
    __m256i hi = _mm256_madd52hi_avx_epu64(zero, x, t.quot);
    __m256i lo = _mm256_madd52lo_avx_epu64(zero, x, t.w);
    __m256i hq = _mm256_madd52lo_avx_epu64(zero, hi, q);
    return _mm256_and_si256(_mm256_sub_epi64(lo, hq), mask);
}

// Cooley-Tukey: x, y in [0, 4q) -> [0, 4q)
IFMA_FN static inline void ct_butterfly(__m256i *x, __m256i *y, vtwiddle t,
                                        __m256i q, __m256i q2) {
    __m256i u = cond_sub(*x, q2);
    __m256i v = mul_lazy(*y, t, q);
    *x = _mm256_add_epi64(u, v);
    *y = _mm256_add_epi64(_mm256_sub_epi64(u, v), q2);
}

// Gentleman-Sande: x, y in [0, 2q) -> [0, 2q)
IFMA_FN static inline void gs_butterfly(__m256i *x, __m256i *y, vtwiddle t,
                                        __m256i q, __m256i q2) {
    __m256i u = *x, v = *y;
    *x = cond_sub(_mm256_add_epi64(u, v), q2);
    *y = mul_lazy(_mm256_add_epi64(_mm256_sub_epi64(u, v), q2), t, q);
}

IFMA_FN void ntt_ifma_forward(const ntt_ifma_ctx *ctx, uint64_t *a) {
    const size_t n = ctx->n;
    const __m256i q = set1(ctx->q), q2 = set1(2 * ctx->q);
    const uint64_t *w = ctx->fwd, *wq = ctx->fwd_quot;

    for (size_t m = 1, t = n / 2; t >= 4; m <<= 1, t >>= 1) {
        for (size_t i = 0; i < m; i++) {
            const vtwiddle tw = tw_set1(w[m + i], wq[m + i]);
            uint64_t *px = a + 2 * i * t;
            uint64_t *py = px + t;
            for (size_t j = 0; j < t; j += 4) {
                __m256i x = load(px + j), y = load(py + j);
                ct_butterfly(&x, &y, tw, q, q2);
                store(px + j, x);
                store(py + j, y);
            }
        }
    }

    // Stages t = 2 and t = 1 together, on two 4-element blocks a and b
    for (size_t i = 0; i < n; i += 8) {
        __m256i va = load(a + i), vb = load(a + i + 4);

        __m256i x = _mm256_permute2x128_si256(va, vb, 0x20); // a0 a1 b0 b1
        __m256i y = _mm256_permute2x128_si256(va, vb, 0x31); // a2 a3 b2 b3
        size_t k = n / 4 + i / 4;
        vtwiddle t2 = {load_dup2(w + k), load_dup2(wq + k)};
        ct_butterfly(&x, &y, t2, q, q2);

        __m256i u = _mm256_unpacklo_epi64(x, y); // a0 a2 b0 b2
        __m256i v = _mm256_unpackhi_epi64(x, y); // a1 a3 b1 b3
        k = n / 2 + i / 2;
        vtwiddle t1 = {load(w + k), load(wq + k)};
        ct_butterfly(&u, &v, t1, q, q2);
        u = cond_sub(cond_sub(u, q2), q);
        v = cond_sub(cond_sub(v, q2), q);

        x = _mm256_unpacklo_epi64(u, v); // a0 a1 b0 b1
        y = _mm256_unpackhi_epi64(u, v); // a2 a3 b2 b3
        store(a + i, _mm256_permute2x128_si256(x, y, 0x20));
        store(a + i + 4, _mm256_permute2x128_si256(x, y, 0x31));
    }
}

IFMA_FN void ntt_ifma_inverse(const ntt_ifma_ctx *ctx, uint64_t *a) {
    const size_t n = ctx->n;
    const __m256i q = set1(ctx->q), q2 = set1(2 * ctx->q);
    const uint64_t *w = ctx->inv, *wq = ctx->inv_quot;

    // Stages t = 1 and t = 2 together, mirroring the end of the forward
    for (size_t i = 0; i < n; i += 8) {
        __m256i va = load(a + i), vb = load(a + i + 4);

        __m256i x = _mm256_permute2x128_si256(va, vb, 0x20); // a0 a1 b0 b1
        __m256i y = _mm256_permute2x128_si256(va, vb, 0x31); // a2 a3 b2 b3
        __m256i u = _mm256_unpacklo_epi64(x, y);             // a0 a2 b0 b2
        __m256i v = _mm256_unpackhi_epi64(x, y);             // a1 a3 b1 b3
        size_t k = n / 2 + i / 2;
        vtwiddle t1 = {load(w + k), load(wq + k)};
        gs_butterfly(&u, &v, t1, q, q2);

        x = _mm256_unpacklo_epi64(u, v); // a0 a1 b0 b1
        y = _mm256_unpackhi_epi64(u, v); // a2 a3 b2 b3
        k = n / 4 + i / 4;
        vtwiddle t2 = {load_dup2(w + k), load_dup2(wq + k)};
        gs_butterfly(&x, &y, t2, q, q2);

        store(a + i, _mm256_permute2x128_si256(x, y, 0x20));
        store(a + i + 4, _mm256_permute2x128_si256(x, y, 0x31));
    }

    for (size_t m = n / 8, t = 4; m > 1; m >>= 1, t <<= 1) {
        for (size_t i = 0; i < m; i++) {
            const vtwiddle tw = tw_set1(w[m + i], wq[m + i]);
            uint64_t *px = a + 2 * i * t;
            uint64_t *py = px + t;
            for (size_t j = 0; j < t; j += 4) {
                __m256i x = load(px + j), y = load(py + j);
                gs_butterfly(&x, &y, tw, q, q2);
                store(px + j, x);
                store(py + j, y);
            }
        }
    }

    // Last stage (m = 1), with the 1/n scaling folded into both multipliers
    const vtwiddle n_inv = tw_set1(ctx->n_inv, ctx->n_inv_quot);
    const vtwiddle n_inv_w = tw_set1(ctx->n_inv_w, ctx->n_inv_w_quot);
    uint64_t *px = a, *py = a + n / 2;
    for (size_t j = 0; j < n / 2; j += 4) {
        __m256i u = load(px + j), v = load(py + j);
        __m256i s = _mm256_add_epi64(u, v);
        __m256i d = _mm256_add_epi64(_mm256_sub_epi64(u, v), q2);
        store(px + j, cond_sub(mul_lazy(s, n_inv, q), q));
        store(py + j, cond_sub(mul_lazy(d, n_inv_w, q), q));
    }
}

#else // no AVX-IFMA support in this compiler or on this architecture

ntt_ifma_ctx *ntt_ifma_create(size_t n, uint64_t q, const uint64_t *fwd,
                              const uint64_t *inv, uint64_t n_inv) {
    (void)n, (void)q, (void)fwd, (void)inv, (void)n_inv;
    return NULL;
}
void ntt_ifma_destroy(ntt_ifma_ctx *ctx) { (void)ctx; }
void ntt_ifma_forward(const ntt_ifma_ctx *ctx, uint64_t *a) {
    (void)ctx, (void)a;
}
void ntt_ifma_inverse(const ntt_ifma_ctx *ctx, uint64_t *a) {
    (void)ctx, (void)a;
}

#endif
