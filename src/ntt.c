#include "ntt.h"
#include "mod_arith.h"
#include <string.h>

// Bit-reversal permutation — reorders array for iterative butterfly
static void bit_reverse(uint64_t *a, size_t n) {
    for (size_t i = 1, j = 0; i < n; i++) {
        size_t bit = n >> 1;
        for (; j & bit; bit >>= 1)
            j ^= bit;
        j ^= bit;
        if (i < j) {
            uint64_t tmp = a[i];
            a[i] = a[j];
            a[j] = tmp;
        }
    }
}

void ntt_forward(uint64_t *a, size_t n, uint64_t p, uint64_t root) {
    bit_reverse(a, n);

    // Cooley-Tukey iterative butterfly
    for (size_t len = 2; len <= n; len <<= 1) {
        // w_n = root^((p-1)/len) mod p
        uint64_t w_n = mod_pow(root, (p - 1) / len, p);
        for (size_t i = 0; i < n; i += len) {
            uint64_t w = 1;
            for (size_t j = 0; j < len / 2; j++) {
                uint64_t u = a[i + j];
                uint64_t v = mod_mul(a[i + j + len / 2], w, p);
                a[i + j]           = mod_add(u, v, p);
                a[i + j + len / 2] = mod_sub(u, v, p);
                w = mod_mul(w, w_n, p);
            }
        }
    }
}

void ntt_inverse(uint64_t *a, size_t n, uint64_t p, uint64_t root) {
    // Inverse NTT = forward NTT with inverse root, then scale by n^(-1)
    uint64_t inv_root = mod_inv(root, p);
    ntt_forward(a, n, p, inv_root);

    uint64_t inv_n = mod_inv((uint64_t)n, p);
    for (size_t i = 0; i < n; i++)
        a[i] = mod_mul(a[i], inv_n, p);
}

// Round up to next power of 2
static size_t next_pow2(size_t v) {
    v--;
    v |= v >> 1;
    v |= v >> 2;
    v |= v >> 4;
    v |= v >> 8;
    v |= v >> 16;
    v |= v >> 32;
    v++;
    return v;
}

size_t ntt_multiply(const uint64_t *a, size_t deg_a,
                    const uint64_t *b, size_t deg_b,
                    uint64_t *result, uint64_t p, uint64_t root) {
    size_t result_len = deg_a + deg_b + 1;
    size_t n = next_pow2(result_len);

    // Allocate padded buffers on the stack (VLA)
    uint64_t fa[n], fb[n];
    memset(fa, 0, n * sizeof(uint64_t));
    memset(fb, 0, n * sizeof(uint64_t));
    memcpy(fa, a, (deg_a + 1) * sizeof(uint64_t));
    memcpy(fb, b, (deg_b + 1) * sizeof(uint64_t));

    // Forward NTT
    ntt_forward(fa, n, p, root);
    ntt_forward(fb, n, p, root);

    // Pointwise multiply
    for (size_t i = 0; i < n; i++)
        fa[i] = mod_mul(fa[i], fb[i], p);

    // Inverse NTT
    ntt_inverse(fa, n, p, root);

    // Copy result
    memcpy(result, fa, result_len * sizeof(uint64_t));
    return result_len;
}

void naive_multiply(const uint64_t *a, size_t len_a,
                    const uint64_t *b, size_t len_b,
                    uint64_t *result, uint64_t p) {
    size_t result_len = len_a + len_b - 1;
    memset(result, 0, result_len * sizeof(uint64_t));
    for (size_t i = 0; i < len_a; i++)
        for (size_t j = 0; j < len_b; j++)
            result[i + j] = mod_add(result[i + j], mod_mul(a[i], b[j], p), p);
}
