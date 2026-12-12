#include "ntt_nega.h"
#include "mod_arith.h"
#include "ntt_nega_ifma.h"
#include <stdlib.h>

// A constant multiplier w with its Shoup quotient floor(w * 2^64 / q).
// Kept together so each twiddle costs one cache line access.
typedef struct {
    uint64_t w;
    uint64_t quot;
} twiddle;

struct ntt_nega_ctx {
    size_t n;
    uint64_t q;
    twiddle n_inv;   // 1/n
    twiddle n_inv_w; // 1/n times the twiddle of the last inverse stage
    twiddle *fwd;    // fwd[i] = psi^bitrev(i)
    twiddle *inv;    // inv[i] = psi^-bitrev(i)
    ntt_ifma_ctx *ifma; // NULL: use the scalar code
};

static twiddle make_twiddle(uint64_t w, uint64_t q) {
    twiddle t = {w, (uint64_t)(((__uint128_t)w << 64) / q)};
    return t;
}

// Shoup multiplication: x * w mod q, result in [0, 2q) for any 64-bit x
static inline uint64_t mul_lazy(uint64_t x, twiddle t, uint64_t q) {
    uint64_t hi = (uint64_t)(((__uint128_t)x * t.quot) >> 64);
    return x * t.w - hi * q;
}

// x - m if x >= m, else x
static inline uint64_t cond_sub(uint64_t x, uint64_t m) {
    return x >= m ? x - m : x;
}

// x + m if x is negative as a signed value, else x. Masked rather than
// compared: compilers turn the compare form into an unpredictable branch.
static inline uint64_t cond_add(uint64_t x, uint64_t m) {
    return x + (m & (0 - (x >> 63)));
}

// Fills out[i] = base^bitrev(i) for i in [0, n)
static void fill_twiddles(twiddle *out, size_t n, uint64_t base, uint64_t q) {
    out[0] = make_twiddle(1, q);
    // Setting bit m of the index sets bit n/(2m) of the exponent
    for (size_t m = 1; m < n; m <<= 1) {
        uint64_t step = mod_pow(base, n / (2 * m), q);
        for (size_t i = 0; i < m; i++)
            out[m + i] = make_twiddle(mod_mul(out[i].w, step, q), q);
    }
}

ntt_nega_ctx *ntt_nega_create_scalar(size_t n, uint64_t q, uint64_t psi) {
    if (n < 2 || (n & (n - 1)) != 0)
        return NULL;
    // Lazy values reach 4q and must fit in 64 bits
    if (q < 3 || q >= (1ULL << 62) || psi >= q)
        return NULL;
    if (mod_pow(psi, n, q) != q - 1)
        return NULL;
    if (n > SIZE_MAX / sizeof(twiddle))
        return NULL;

    ntt_nega_ctx *ctx = malloc(sizeof(*ctx));
    if (!ctx)
        return NULL;
    ctx->n = n;
    ctx->q = q;
    ctx->ifma = NULL;
    ctx->fwd = malloc(n * sizeof(twiddle));
    ctx->inv = malloc(n * sizeof(twiddle));
    if (!ctx->fwd || !ctx->inv) {
        ntt_nega_destroy(ctx);
        return NULL;
    }

    fill_twiddles(ctx->fwd, n, psi, q);
    fill_twiddles(ctx->inv, n, mod_inv(psi, q), q);

    uint64_t n_inv = mod_inv((uint64_t)n % q, q);
    ctx->n_inv = make_twiddle(n_inv, q);
    ctx->n_inv_w = make_twiddle(mod_mul(n_inv, ctx->inv[1].w, q), q);
    return ctx;
}

ntt_nega_ctx *ntt_nega_create(size_t n, uint64_t q, uint64_t psi) {
    ntt_nega_ctx *ctx = ntt_nega_create_scalar(n, q, psi);
    if (!ctx)
        return NULL;

    uint64_t *w = malloc(2 * n * sizeof(uint64_t));
    if (w) {
        for (size_t i = 0; i < n; i++) {
            w[i] = ctx->fwd[i].w;
            w[n + i] = ctx->inv[i].w;
        }
        ctx->ifma = ntt_ifma_create(n, q, w, w + n, ctx->n_inv.w);
        free(w);
    }
    return ctx;
}

const char *ntt_nega_impl(const ntt_nega_ctx *ctx) {
    return ctx->ifma ? "avx-ifma" : "scalar";
}

void ntt_nega_destroy(ntt_nega_ctx *ctx) {
    if (!ctx)
        return;
    ntt_ifma_destroy(ctx->ifma);
    free(ctx->fwd);
    free(ctx->inv);
    free(ctx);
}

// Cooley-Tukey butterflies with Harvey's lazy reduction.
// Invariant: values are in [0, 4q) between stages.
static void forward_scalar(const ntt_nega_ctx *ctx, uint64_t *a) {
    const size_t n = ctx->n;
    const uint64_t q = ctx->q, q2 = 2 * q;
    const twiddle *tw = ctx->fwd;

    for (size_t m = 1, t = n / 2; t > 1; m <<= 1, t >>= 1) {
        for (size_t i = 0; i < m; i++) {
            const twiddle w = tw[m + i];
            uint64_t *x = a + 2 * i * t;
            uint64_t *y = x + t;
            // t is even here
            for (size_t j = 0; j < t; j += 2) {
                uint64_t u0 = cond_sub(x[j], q2);
                uint64_t u1 = cond_sub(x[j + 1], q2);
                uint64_t v0 = mul_lazy(y[j], w, q);
                uint64_t v1 = mul_lazy(y[j + 1], w, q);
                x[j] = u0 + v0;
                x[j + 1] = u1 + v1;
                y[j] = u0 - v0 + q2;
                y[j + 1] = u1 - v1 + q2;
            }
        }
    }

    // Last stage (t = 1), also reducing from [0, 4q) to [0, q)
    // u - v lies in (-2q, 2q), so its sign bit is valid for q < 2^62
    for (size_t i = 0; i < n / 2; i++) {
        uint64_t u = cond_sub(a[2 * i], q2);
        uint64_t v = mul_lazy(a[2 * i + 1], tw[n / 2 + i], q);
        a[2 * i] = cond_sub(cond_sub(u + v, q2), q);
        a[2 * i + 1] = cond_sub(cond_add(u - v, q2), q);
    }
}

// Gentleman-Sande butterflies, undoing the forward stages in reverse.
// Invariant: values are in [0, 2q) between stages.
static void inverse_scalar(const ntt_nega_ctx *ctx, uint64_t *a) {
    const size_t n = ctx->n;
    const uint64_t q = ctx->q, q2 = 2 * q;
    const twiddle *tw = ctx->inv;

    if (n > 2) {
        // First stage (t = 1)
        for (size_t i = 0; i < n / 2; i++) {
            uint64_t u = a[2 * i], v = a[2 * i + 1];
            a[2 * i] = cond_sub(u + v, q2);
            a[2 * i + 1] = mul_lazy(u - v + q2, tw[n / 2 + i], q);
        }
    }

    for (size_t m = n / 4, t = 2; m > 1; m >>= 1, t <<= 1) {
        for (size_t i = 0; i < m; i++) {
            const twiddle w = tw[m + i];
            uint64_t *x = a + 2 * i * t;
            uint64_t *y = x + t;
            // t is even here
            for (size_t j = 0; j < t; j += 2) {
                uint64_t u0 = x[j], u1 = x[j + 1];
                uint64_t v0 = y[j], v1 = y[j + 1];
                x[j] = cond_sub(u0 + v0, q2);
                x[j + 1] = cond_sub(u1 + v1, q2);
                y[j] = mul_lazy(u0 - v0 + q2, w, q);
                y[j + 1] = mul_lazy(u1 - v1 + q2, w, q);
            }
        }
    }

    // Last stage (m = 1), with the 1/n scaling folded into both multipliers
    const twiddle n_inv = ctx->n_inv, n_inv_w = ctx->n_inv_w;
    uint64_t *x = a, *y = a + n / 2;
    for (size_t j = 0; j < n / 2; j++) {
        uint64_t u = x[j], v = y[j];
        x[j] = cond_sub(mul_lazy(u + v, n_inv, q), q);
        y[j] = cond_sub(mul_lazy(u - v + q2, n_inv_w, q), q);
    }
}

void ntt_nega_forward(const ntt_nega_ctx *ctx, uint64_t *a) {
    if (ctx->ifma)
        ntt_ifma_forward(ctx->ifma, a);
    else
        forward_scalar(ctx, a);
}

void ntt_nega_inverse(const ntt_nega_ctx *ctx, uint64_t *a) {
    if (ctx->ifma)
        ntt_ifma_inverse(ctx->ifma, a);
    else
        inverse_scalar(ctx, a);
}
