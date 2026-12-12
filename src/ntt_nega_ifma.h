#ifndef NTT_NEGA_IFMA_H
#define NTT_NEGA_IFMA_H

// Internal to ntt_nega.c: AVX-IFMA (256-bit, VEX-encoded) backend.

#include <stddef.h>
#include <stdint.h>

typedef struct ntt_ifma_ctx ntt_ifma_ctx;

// fwd[i] = psi^bitrev(i), inv[i] = psi^-bitrev(i), n entries each.
// Returns NULL if the CPU, compiler, n or q is unsupported, or on allocation
// failure; the caller then stays on the scalar code.
ntt_ifma_ctx *ntt_ifma_create(size_t n, uint64_t q, const uint64_t *fwd,
                              const uint64_t *inv, uint64_t n_inv);
void ntt_ifma_destroy(ntt_ifma_ctx *ctx);
void ntt_ifma_forward(const ntt_ifma_ctx *ctx, uint64_t *a);
void ntt_ifma_inverse(const ntt_ifma_ctx *ctx, uint64_t *a);

#endif
