#ifndef NTT_H
#define NTT_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

// Forward NTT: transforms a[] in-place, n must be power of 2
void ntt_forward(uint64_t *a, size_t n, uint64_t p, uint64_t root);

// Inverse NTT: transforms a[] in-place, n must be power of 2
void ntt_inverse(uint64_t *a, size_t n, uint64_t p, uint64_t root);

// Polynomial multiplication via NTT
// a has degree deg_a, b has degree deg_b
// result must have space for (deg_a + deg_b + 1) elements (caller allocates)
// returns the size of the result (deg_a + deg_b + 1)
size_t ntt_multiply(const uint64_t *a, size_t deg_a,
                    const uint64_t *b, size_t deg_b,
                    uint64_t *result, uint64_t p, uint64_t root);

// Naive O(n^2) polynomial multiplication for comparison
void naive_multiply(const uint64_t *a, size_t len_a,
                    const uint64_t *b, size_t len_b,
                    uint64_t *result, uint64_t p);

#ifdef __cplusplus
}
#endif

#endif
