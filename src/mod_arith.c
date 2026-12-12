#include "mod_arith.h"

uint64_t mod_add(uint64_t a, uint64_t b, uint64_t p) {
    uint64_t sum = a + b;
    return sum >= p ? sum - p : sum;
}

uint64_t mod_sub(uint64_t a, uint64_t b, uint64_t p) {
    return a >= b ? a - b : p - b + a;
}

uint64_t mod_mul(uint64_t a, uint64_t b, uint64_t p) {
    return ((__uint128_t)a * b) % p;
}

uint64_t mod_pow(uint64_t base, uint64_t exp, uint64_t p) {
    uint64_t result = 1;
    base %= p;
    while (exp > 0) {
        if (exp & 1)
            result = mod_mul(result, base, p);
        base = mod_mul(base, base, p);
        exp >>= 1;
    }
    return result;
}

// Fermat's little theorem: a^(-1) = a^(p-2) mod p (p prime)
uint64_t mod_inv(uint64_t a, uint64_t p) {
    return mod_pow(a, p - 2, p);
}
