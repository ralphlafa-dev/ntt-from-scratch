#ifndef NTT_NEGA_H
#define NTT_NEGA_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Negacyclic NTT over Z_q[x]/(x^n + 1) with precomputed twiddles.
// Read-only after creation, so one context can be shared between threads.
typedef struct ntt_nega_ctx ntt_nega_ctx;

// n:   power of 2, n >= 2
// q:   prime, q = 1 (mod 2n), q < 2^62
// psi: primitive 2n-th root of unity mod q
// Returns NULL if psi^n != -1, n or q is out of range, or allocation fails.
// Primality of q is not checked.
// Uses AVX-IFMA when the CPU has it, n >= 8 and q < 2^50; scalar otherwise.
ntt_nega_ctx *ntt_nega_create(size_t n, uint64_t q, uint64_t psi);
// Same, but always scalar: reference for tests and benchmarks.
ntt_nega_ctx *ntt_nega_create_scalar(size_t n, uint64_t q, uint64_t psi);
void ntt_nega_destroy(ntt_nega_ctx *ctx);

// "avx-ifma" or "scalar"
const char *ntt_nega_impl(const ntt_nega_ctx *ctx);

// In-place, inputs and outputs in [0, q). Any alignment works; 32 bytes or
// more is faster with AVX-IFMA.
// Forward: natural order in, bit-reversed order out:
//   out[bitrev(k)] = a(psi^(2k+1))
// Inverse: bit-reversed order in, natural order out, scaled by 1/n.
void ntt_nega_forward(const ntt_nega_ctx *ctx, uint64_t *a);
void ntt_nega_inverse(const ntt_nega_ctx *ctx, uint64_t *a);

#ifdef __cplusplus
}
#endif

#endif
