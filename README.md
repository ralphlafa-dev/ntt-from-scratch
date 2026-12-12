# ntt-from-scratch

Number Theoretic Transform in C, built up from a textbook version to a
256-bit AVX-IFMA one, and benchmarked against
[Intel HEXL](https://github.com/IntelLabs/hexl).

## Results

N = 4096, q = 1125899906826241 (50-bit), negacyclic, in-place, single thread.
Median core cycles on a P-core of an Intel Core Ultra 7 258V, GCC 16.2:

| Version | Forward | Inverse |
|---|---:|---:|
| Textbook (`ntt.c`) | 822k | 869k |
| Scalar (`ntt_nega.c`) | 83.8k | 80.3k |
| **AVX-IFMA (`ntt_nega_ifma.c`)** | **21.4k** | **20.9k** |
| Intel HEXL, scalar path | 88.5k | 81.1k |

**This is not a comparison with HEXL's AVX-512 code.** HEXL's vector NTT needs
AVX-512, which this CPU lacks, so HEXL runs its scalar radix-2 fallback here.
These numbers come from one machine.

The textbook row includes the extra multiplications by powers of psi that turn
its cyclic transform into a negacyclic one.

## What changed at each step

1. **Textbook** (`ntt.c`): iterative Cooley-Tukey, `__uint128_t %` for every
   product, twiddles computed on the fly.
2. **Scalar** (`ntt_nega.c`): precomputed twiddles with psi merged in, Shoup
   multiplication, lazy reduction, no bit-reversal pass. Works for q < 2^62.
3. **AVX-IFMA** (`ntt_nega_ifma.c`): four lanes, with the last two stages done
   together using in-register shuffles. Needs q < 2^50 and n >= 8. First version
   with 52-bit Shoup multiplication: 25.1k / 23.6k cycles. Then:
   - Montgomery multiplication with R = 2^52, which needs no masking and folds
     an addition into the multiply-accumulate.
   - Radix-4 passes, unrolled twice, with inline-asm butterflies that use all
     16 vector registers without spilling.
   - Software prefetch for n >= 2^16 only. It gains about 1-3% around 2^16 to
     2^18 and slightly hurts at n = 4096.

## Usage

```c
#include "ntt_nega.h"

// q prime, q = 1 (mod 2n); psi a primitive 2n-th root of unity mod q
ntt_nega_ctx *ctx = ntt_nega_create(n, q, psi);
ntt_nega_forward(ctx, a);   // natural order in, bit-reversed order out
ntt_nega_inverse(ctx, a);   // bit-reversed order in, natural order out
ntt_nega_destroy(ctx);
```

`ntt_nega_create` checks the CPU at runtime and falls back to scalar code when
AVX-IFMA cannot be used. No special compiler flags are needed.

This code has not been audited and makes no constant-time guarantee.

## Build and test

Needs a C11/C++17 compiler, CMake >= 3.14 and GoogleTest. The AVX-IFMA code is
compiled with GCC >= 13 or Clang >= 16.

```sh
cmake -B build && cmake --build build
ctest --test-dir build --output-on-failure
```

## Benchmark

Linux only. The first configure downloads HEXL at a pinned commit.

```sh
cmake -S bench -B build-bench && cmake --build build-bench
./build-bench/bench_ntt      # optional argument: CPU to pin to
```

Every version's output is checked against HEXL before anything is timed.
Compare cycles rather than microseconds, since the clock frequency moves.
