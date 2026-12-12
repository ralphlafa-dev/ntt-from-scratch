#ifndef MOD_ARITH_H
#define MOD_ARITH_H

#include <stdint.h>

// NTT-friendly prime: 998244353 = 119 * 2^23 + 1
// primitive root: 3
#define NTT_MOD  998244353ULL
#define NTT_ROOT 3ULL

#ifdef __cplusplus
extern "C" {
#endif

uint64_t mod_add(uint64_t a, uint64_t b, uint64_t p);
uint64_t mod_sub(uint64_t a, uint64_t b, uint64_t p);
uint64_t mod_mul(uint64_t a, uint64_t b, uint64_t p);
uint64_t mod_pow(uint64_t base, uint64_t exp, uint64_t p);
uint64_t mod_inv(uint64_t a, uint64_t p);

#ifdef __cplusplus
}
#endif

#endif
