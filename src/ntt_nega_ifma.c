#include "ntt_nega_ifma.h"

#if defined(__x86_64__) && \
    ((defined(__clang__) && __clang_major__ >= 16) || \
     (!defined(__clang__) && defined(__GNUC__) && __GNUC__ >= 13))

#include "mod_arith.h"
#include <immintrin.h>
#include <stdbool.h>
#include <stdlib.h>

// Enabled per function, so the rest of the library runs on any x86-64
#define IFMA_FN __attribute__((target("avx2,avxifma")))

struct ntt_ifma_ctx {
    size_t n;
    uint64_t q;
    uint64_t n_inv, n_inv_k;     // 1/n
    uint64_t n_inv_w, n_inv_w_k; // 1/n times the last inverse twiddle
    // Four arrays of n inside one allocation, see vtwiddle for the encoding
    uint64_t *fwd, *fwd_k, *inv, *inv_k;
};

// Multiplier for Montgomery multiplication with R = 2^52:
//   w = value * R mod q,  k = w * q^-1 mod R
typedef struct {
    __m256i w, k;
} vtwiddle;

#define MASK52 ((1ULL << 52) - 1)

// Software prefetch only pays off once the data outgrows the near caches
// (measured: a slight loss at n = 4096, 1-3% gain around n = 2^16 to 2^18).
#define PREFETCH_MIN_N ((size_t)1 << 16)
#define PREFETCH_AHEAD 64 // elements

static uint64_t to_mont(uint64_t x, uint64_t q) {
    return (uint64_t)(((__uint128_t)x << 52) % q);
}

// q^-1 mod 2^64 for odd q; each Newton step doubles the correct bits
static uint64_t inv_pow2(uint64_t q) {
    uint64_t x = q; // correct to 3 bits
    for (int i = 0; i < 5; i++)
        x *= 2 - q * x;
    return x;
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
    ctx->fwd_k = mem + n;
    ctx->inv = mem + 2 * n;
    ctx->inv_k = mem + 3 * n;
    const uint64_t qi = inv_pow2(q);
    for (size_t i = 0; i < n; i++) {
        ctx->fwd[i] = to_mont(fwd[i], q);
        ctx->fwd_k[i] = (ctx->fwd[i] * qi) & MASK52;
        ctx->inv[i] = to_mont(inv[i], q);
        ctx->inv_k[i] = (ctx->inv[i] * qi) & MASK52;
    }
    ctx->n_inv = to_mont(n_inv, q);
    ctx->n_inv_k = (ctx->n_inv * qi) & MASK52;
    ctx->n_inv_w = to_mont(mod_mul(n_inv, inv[1], q), q);
    ctx->n_inv_w_k = (ctx->n_inv_w * qi) & MASK52;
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

IFMA_FN static inline vtwiddle tw_set1(uint64_t w, uint64_t k) {
    vtwiddle t = {set1(w), set1(k)};
    return t;
}

// Prefetch for a radix-4 pass: one line in each quarter of the block
IFMA_FN static inline void prefetch4(const uint64_t *p, size_t h) {
    for (size_t i = 0; i < 4; i++)
        _mm_prefetch((const char *)(p + i * h + PREFETCH_AHEAD), _MM_HINT_T0);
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

// Constants shared by every butterfly
typedef struct {
    __m256i q, q2, neg_q;
    __m256i sel; // [-q, q] in each lane, indexed by a comparison mask
} vconst;

IFMA_FN static inline vconst make_const(uint64_t q) {
    long long p = (long long)q;
    vconst c = {set1(q), set1(2 * q), _mm256_set1_epi64x(-p),
                _mm256_setr_epi64x(-p, p, -p, p)};
    return c;
}

// Montgomery product plus q: x * value + q (mod q), in (0, 2q), x < 2^52.
// x*w and lo(x*k)*q agree mod 2^52, so the high halves subtract exactly and
// no masking is needed; the difference lies in (-q, q).
IFMA_FN static inline __m256i mul_lazy(__m256i x, vtwiddle t, const vconst *c) {
    const __m256i zero = _mm256_setzero_si256();
    __m256i k = _mm256_madd52lo_avx_epu64(zero, x, t.k);
    __m256i hi = _mm256_madd52hi_avx_epu64(zero, x, t.w);
    return _mm256_sub_epi64(hi, _mm256_madd52hi_avx_epu64(c->neg_q, k, c->q));
}

// Cooley-Tukey: x, y in [0, 4q) -> [0, 4q)
IFMA_FN static inline void ct_butterfly(__m256i *x, __m256i *y, vtwiddle t,
                                        const vconst *c) {
    const __m256i zero = _mm256_setzero_si256();
    // u = (x mod 2q) + q in one add: pick -q or +q by comparison
    __m256i lt = _mm256_cmpgt_epi64(c->q2, *x);
    __m256i off = _mm256_castpd_si256(_mm256_permutevar_pd(
        _mm256_castsi256_pd(c->sel), lt));
    __m256i u = _mm256_add_epi64(*x, off);
    __m256i k = _mm256_madd52lo_avx_epu64(zero, *y, t.k);
    __m256i kq = _mm256_madd52hi_avx_epu64(zero, k, c->q);
    // u + product, with the addition done by the multiply-accumulate
    *x = _mm256_sub_epi64(_mm256_madd52hi_avx_epu64(u, *y, t.w), kq);
    // u - product
    *y = _mm256_sub_epi64(_mm256_add_epi64(u, u), *x);
}

// Gentleman-Sande: x, y in [0, 2q) -> [0, 2q)
IFMA_FN static inline void gs_butterfly(__m256i *x, __m256i *y, vtwiddle t,
                                        const vconst *c) {
    __m256i u = *x, v = *y;
    *x = cond_sub(_mm256_add_epi64(u, v), c->q2);
    *y = mul_lazy(_mm256_add_epi64(_mm256_sub_epi64(u, v), c->q2), t, c);
}

// Hand-written butterflies for the radix-4 passes. Same arithmetic as
// ct_butterfly and gs_butterfly, but the compiler's register copies and spills
// are gone: each pass needs exactly the 16 registers available (4 data,
// 3 scratch, 3 constants, 3 twiddle pairs). {vex} selects the AVX-IFMA
// encoding over the AVX-512 one.
#define CT_ASM(X, Y, W, K)                                     \
    "vpcmpgtq " X ", %t[q2], %t[s]\n\t"                        \
    "vpermilpd %t[s], %t[sel], %t[s]\n\t"                      \
    "vpaddq %t[s], " X ", " X "\n\t"                           \
    "vpaddq " X ", " X ", %t[s]\n\t"                           \
    "vpxor %x[k], %x[k], %x[k]\n\t"                            \
    "vpxor %x[h], %x[h], %x[h]\n\t"                            \
    "%{vex%} vpmadd52luq " K ", " Y ", %t[k]\n\t"              \
    "%{vex%} vpmadd52huq " W ", " Y ", " X "\n\t"              \
    "%{vex%} vpmadd52huq %t[q], %t[k], %t[h]\n\t"              \
    "vpsubq %t[h], " X ", " X "\n\t"                           \
    "vpsubq " X ", %t[s], " Y "\n\t"

#define GS_ASM(X, Y, W, K)                                     \
    "vpsubq " Y ", " X ", %t[s]\n\t"                           \
    "vpaddq " Y ", " X ", " X "\n\t"                           \
    "vpaddq %t[q2], %t[s], %t[s]\n\t"                          \
    "vpcmpgtq " X ", %t[q2], %t[k]\n\t"                        \
    "vpandn %t[q2], %t[k], %t[k]\n\t"                          \
    "vpsubq %t[k], " X ", " X "\n\t"                           \
    "vpxor %x[k], %x[k], %x[k]\n\t"                            \
    "vpxor " Y ", " Y ", " Y "\n\t"                            \
    "vmovdqa %t[neg_q], %t[h]\n\t"                             \
    "%{vex%} vpmadd52luq " K ", %t[s], %t[k]\n\t"              \
    "%{vex%} vpmadd52huq " W ", %t[s], " Y "\n\t"              \
    "%{vex%} vpmadd52huq %t[q], %t[k], %t[h]\n\t"              \
    "vpsubq %t[h], " Y ", " Y "\n\t"

// Two forward stages on one vector from each quarter of a block
IFMA_FN static inline void ct4_step(uint64_t *p, size_t h, vtwiddle ta,
                                    vtwiddle tb, vtwiddle tc, const vconst *c) {
    __m256i x0 = load(p), x1 = load(p + h);
    __m256i x2 = load(p + 2 * h), x3 = load(p + 3 * h);
    __m256i s, k, hi;
    __asm__(CT_ASM("%t[x0]", "%t[x2]", "%t[aw]", "%t[ak]")
            CT_ASM("%t[x1]", "%t[x3]", "%t[aw]", "%t[ak]")
            CT_ASM("%t[x0]", "%t[x1]", "%t[bw]", "%t[bk]")
            CT_ASM("%t[x2]", "%t[x3]", "%t[cw]", "%t[ck]")
            : [x0] "+x"(x0), [x1] "+x"(x1), [x2] "+x"(x2), [x3] "+x"(x3),
              [s] "=&x"(s), [k] "=&x"(k), [h] "=&x"(hi)
            : [q] "x"(c->q), [q2] "x"(c->q2), [sel] "x"(c->sel),
              [aw] "x"(ta.w), [ak] "x"(ta.k), [bw] "x"(tb.w), [bk] "x"(tb.k),
              [cw] "x"(tc.w), [ck] "x"(tc.k));
    store(p, x0);
    store(p + h, x1);
    store(p + 2 * h, x2);
    store(p + 3 * h, x3);
}

// Two inverse stages on one vector from each quarter of a block
IFMA_FN static inline void gs4_step(uint64_t *p, size_t h, vtwiddle ta,
                                    vtwiddle tb, vtwiddle tc, const vconst *c) {
    __m256i x0 = load(p), x1 = load(p + h);
    __m256i x2 = load(p + 2 * h), x3 = load(p + 3 * h);
    __m256i s, k, hi;
    __asm__(GS_ASM("%t[x0]", "%t[x1]", "%t[aw]", "%t[ak]")
            GS_ASM("%t[x2]", "%t[x3]", "%t[bw]", "%t[bk]")
            GS_ASM("%t[x0]", "%t[x2]", "%t[cw]", "%t[ck]")
            GS_ASM("%t[x1]", "%t[x3]", "%t[cw]", "%t[ck]")
            : [x0] "+x"(x0), [x1] "+x"(x1), [x2] "+x"(x2), [x3] "+x"(x3),
              [s] "=&x"(s), [k] "=&x"(k), [h] "=&x"(hi)
            : [q] "x"(c->q), [q2] "x"(c->q2), [neg_q] "x"(c->neg_q),
              [aw] "x"(ta.w), [ak] "x"(ta.k), [bw] "x"(tb.w), [bk] "x"(tb.k),
              [cw] "x"(tc.w), [ck] "x"(tc.k));
    store(p, x0);
    store(p + h, x1);
    store(p + 2 * h, x2);
    store(p + 3 * h, x3);
}

// Final Gentleman-Sande stage with 1/n folded in: [0, 2q) -> [0, q)
IFMA_FN static inline void gs_last(__m256i *x, __m256i *y, vtwiddle n_inv,
                                   vtwiddle n_inv_w, const vconst *c) {
    __m256i s = _mm256_add_epi64(*x, *y);
    __m256i d = _mm256_add_epi64(_mm256_sub_epi64(*x, *y), c->q2);
    *x = cond_sub(mul_lazy(s, n_inv, c), c->q);
    *y = cond_sub(mul_lazy(d, n_inv_w, c), c->q);
}

IFMA_FN void ntt_ifma_forward(const ntt_ifma_ctx *ctx, uint64_t *a) {
    const size_t n = ctx->n;
    const vconst c = make_const(ctx->q);
    const bool far = n >= PREFETCH_MIN_N;
    const uint64_t *w = ctx->fwd, *wk = ctx->fwd_k;

    size_t m = 1, t = n / 2;
    // Pair up the stages with t >= 4; if their count is odd, do one alone
    if (__builtin_ctzll(n) % 2 != 0) {
        const vtwiddle tw = tw_set1(w[1], wk[1]);
        for (size_t j = 0; j < t; j += 4) {
            __m256i x = load(a + j), y = load(a + t + j);
            ct_butterfly(&x, &y, tw, &c);
            store(a + j, x);
            store(a + t + j, y);
        }
        m = 2;
        t >>= 1;
    }
    // Two stages per pass, to halve the loads and stores
    for (; t >= 8; m <<= 2, t >>= 2) {
        const size_t h = t / 2;
        for (size_t i = 0; i < m; i++) {
            const size_t e = 2 * (m + i);
            const vtwiddle ta = tw_set1(w[m + i], wk[m + i]);
            const vtwiddle tb = tw_set1(w[e], wk[e]);
            const vtwiddle tc = tw_set1(w[e + 1], wk[e + 1]);
            uint64_t *p = a + 2 * i * t;
            if (h == 4) {
                ct4_step(p, h, ta, tb, tc, &c);
                continue;
            }
            for (size_t j = 0; j < h; j += 8) {
                if (far)
                    prefetch4(p + j, h);
                ct4_step(p + j, h, ta, tb, tc, &c);
                ct4_step(p + j + 4, h, ta, tb, tc, &c);
            }
        }
    }

    // Stages t = 2 and t = 1 together, on two 4-element blocks a and b
    for (size_t i = 0; i < n; i += 8) {
        __m256i va = load(a + i), vb = load(a + i + 4);

        __m256i x = _mm256_permute2x128_si256(va, vb, 0x20); // a0 a1 b0 b1
        __m256i y = _mm256_permute2x128_si256(va, vb, 0x31); // a2 a3 b2 b3
        size_t e = n / 4 + i / 4;
        vtwiddle t2 = {load_dup2(w + e), load_dup2(wk + e)};
        ct_butterfly(&x, &y, t2, &c);

        __m256i u = _mm256_unpacklo_epi64(x, y); // a0 a2 b0 b2
        __m256i v = _mm256_unpackhi_epi64(x, y); // a1 a3 b1 b3
        e = n / 2 + i / 2;
        vtwiddle t1 = {load(w + e), load(wk + e)};
        ct_butterfly(&u, &v, t1, &c);
        u = cond_sub(cond_sub(u, c.q2), c.q);
        v = cond_sub(cond_sub(v, c.q2), c.q);

        x = _mm256_unpacklo_epi64(u, v); // a0 a1 b0 b1
        y = _mm256_unpackhi_epi64(u, v); // a2 a3 b2 b3
        store(a + i, _mm256_permute2x128_si256(x, y, 0x20));
        store(a + i + 4, _mm256_permute2x128_si256(x, y, 0x31));
    }
}

IFMA_FN void ntt_ifma_inverse(const ntt_ifma_ctx *ctx, uint64_t *a) {
    const size_t n = ctx->n;
    const vconst c = make_const(ctx->q);
    const bool far = n >= PREFETCH_MIN_N;
    const uint64_t *w = ctx->inv, *wk = ctx->inv_k;

    // Stages t = 1 and t = 2 together, mirroring the end of the forward
    for (size_t i = 0; i < n; i += 8) {
        __m256i va = load(a + i), vb = load(a + i + 4);

        __m256i x = _mm256_permute2x128_si256(va, vb, 0x20); // a0 a1 b0 b1
        __m256i y = _mm256_permute2x128_si256(va, vb, 0x31); // a2 a3 b2 b3
        __m256i u = _mm256_unpacklo_epi64(x, y);             // a0 a2 b0 b2
        __m256i v = _mm256_unpackhi_epi64(x, y);             // a1 a3 b1 b3
        size_t e = n / 2 + i / 2;
        vtwiddle t1 = {load(w + e), load(wk + e)};
        gs_butterfly(&u, &v, t1, &c);

        x = _mm256_unpacklo_epi64(u, v); // a0 a1 b0 b1
        y = _mm256_unpackhi_epi64(u, v); // a2 a3 b2 b3
        e = n / 4 + i / 4;
        vtwiddle t2 = {load_dup2(w + e), load_dup2(wk + e)};
        gs_butterfly(&x, &y, t2, &c);

        store(a + i, _mm256_permute2x128_si256(x, y, 0x20));
        store(a + i + 4, _mm256_permute2x128_si256(x, y, 0x31));
    }

    // Last stage twiddles, with the 1/n scaling folded into both multipliers
    const vtwiddle n_inv = tw_set1(ctx->n_inv, ctx->n_inv_k);
    const vtwiddle n_inv_w = tw_set1(ctx->n_inv_w, ctx->n_inv_w_k);

    size_t m = n / 8, t = 4;
    if (m == 1) {
        __m256i x = load(a), y = load(a + 4);
        gs_last(&x, &y, n_inv, n_inv_w, &c);
        store(a, x);
        store(a + 4, y);
        return;
    }
    // Pair up the remaining stages; if their count is odd, do one alone
    if (__builtin_ctzll(n) % 2 != 0) {
        for (size_t i = 0; i < m; i++) {
            const vtwiddle tw = tw_set1(w[m + i], wk[m + i]);
            uint64_t *p = a + 8 * i;
            __m256i x = load(p), y = load(p + 4);
            gs_butterfly(&x, &y, tw, &c);
            store(p, x);
            store(p + 4, y);
        }
        m >>= 1;
        t <<= 1;
    }
    // Two stages per pass: m blocks of 2t, then m/2 blocks of 4t
    for (; m > 2; m >>= 2, t <<= 2) {
        for (size_t i = 0; i < m / 2; i++) {
            const size_t e = m + 2 * i;
            const vtwiddle ta = tw_set1(w[e], wk[e]);
            const vtwiddle tb = tw_set1(w[e + 1], wk[e + 1]);
            const vtwiddle tc = tw_set1(w[e / 2], wk[e / 2]);
            uint64_t *p = a + 4 * i * t;
            if (t == 4) {
                gs4_step(p, t, ta, tb, tc, &c);
                continue;
            }
            for (size_t j = 0; j < t; j += 8) {
                if (far)
                    prefetch4(p + j, t);
                gs4_step(p + j, t, ta, tb, tc, &c);
                gs4_step(p + j + 4, t, ta, tb, tc, &c);
            }
        }
    }
    // Final two stages (m = 2, then m = 1)
    const vtwiddle ta = tw_set1(w[2], wk[2]), tb = tw_set1(w[3], wk[3]);
    for (size_t j = 0; j < t; j += 4) {
        __m256i x0 = load(a + j), x1 = load(a + t + j);
        __m256i x2 = load(a + 2 * t + j), x3 = load(a + 3 * t + j);
        gs_butterfly(&x0, &x1, ta, &c);
        gs_butterfly(&x2, &x3, tb, &c);
        gs_last(&x0, &x2, n_inv, n_inv_w, &c);
        gs_last(&x1, &x3, n_inv, n_inv_w, &c);
        store(a + j, x0);
        store(a + t + j, x1);
        store(a + 2 * t + j, x2);
        store(a + 3 * t + j, x3);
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
