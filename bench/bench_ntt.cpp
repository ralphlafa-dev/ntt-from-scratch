// Compares our NTT against Intel HEXL: N = 4096, 50-bit prime, negacyclic.
// Outputs are verified first; timings are only printed if they match.

#include <linux/perf_event.h>
#include <sched.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <new>
#include <random>
#include <vector>

#include "hexl/hexl.hpp"
#include "mod_arith.h"
#include "ntt.h"
#include "ntt_nega.h"

// Cache-line aligned, so vector code is not timed on split loads
template <class T>
struct AlignedAlloc {
    using value_type = T;
    AlignedAlloc() = default;
    template <class U>
    AlignedAlloc(const AlignedAlloc<U> &) {}
    T *allocate(size_t n) {
        return static_cast<T *>(::operator new(n * sizeof(T), std::align_val_t(64)));
    }
    void deallocate(T *p, size_t) { ::operator delete(p, std::align_val_t(64)); }
    bool operator==(const AlignedAlloc &) const { return true; }
    bool operator!=(const AlignedAlloc &) const { return false; }
};

using Poly = std::vector<uint64_t, AlignedAlloc<uint64_t>>;
using NegaPtr = std::unique_ptr<ntt_nega_ctx, decltype(&ntt_nega_destroy)>;

static constexpr size_t N = 4096;
static constexpr int LOG_N = 12;
// Largest prime below 2^50 with q = 1 (mod 2N); HEXL's IFMA path needs q < 2^50
static constexpr uint64_t Q = 1125899906826241ULL;
static_assert(Q < (1ULL << 50) && Q % (2 * N) == 1);

// Smallest quadratic non-residue. g^((q-1)/m) then has order exactly m for
// every power of two m dividing q-1, which is all ntt_forward() needs.
static uint64_t find_non_residue(uint64_t q) {
    uint64_t g = 2;
    while (mod_pow(g, (q - 1) / 2, q) != q - 1)
        g++;
    return g;
}

static size_t bit_reverse(size_t x, int bits) {
    size_t r = 0;
    for (int i = 0; i < bits; i++)
        r |= ((x >> i) & 1) << (bits - 1 - i);
    return r;
}

// Negacyclic NTT on top of the existing cyclic one: scale a[i] by psi^i.
// Output k is a(psi^(2k+1)) in natural order.
struct Baseline {
    uint64_t g, psi;
    Poly psi_pow, psi_inv_pow;

    Baseline() : g(find_non_residue(Q)), psi(mod_pow(g, (Q - 1) / (2 * N), Q)),
                 psi_pow(N), psi_inv_pow(N) {
        uint64_t psi_inv = mod_inv(psi, Q);
        psi_pow[0] = psi_inv_pow[0] = 1;
        for (size_t i = 1; i < N; i++) {
            psi_pow[i] = mod_mul(psi_pow[i - 1], psi, Q);
            psi_inv_pow[i] = mod_mul(psi_inv_pow[i - 1], psi_inv, Q);
        }
    }
    void forward(uint64_t *a) const {
        for (size_t i = 0; i < N; i++)
            a[i] = mod_mul(a[i], psi_pow[i], Q);
        ntt_forward(a, N, Q, g);
    }
    void inverse(uint64_t *a) const {
        ntt_inverse(a, N, Q, g);
        for (size_t i = 0; i < N; i++)
            a[i] = mod_mul(a[i], psi_inv_pow[i], Q);
    }
};

static bool verify(const Baseline &base, const ntt_nega_ctx *scalar,
                   const ntt_nega_ctx *best, intel::hexl::NTT &hexl, const Poly &input) {
    Poly a = input, b = input, c = input, d = input;
    base.forward(a.data());
    ntt_nega_forward(scalar, b.data());
    ntt_nega_forward(best, d.data());
    hexl.ComputeForward(c.data(), c.data(), 1, 1);
    // HEXL and ntt_nega both emit bit-reversed order
    if (b != c || d != c)
        return false;
    for (size_t i = 0; i < N; i++)
        if (a[i] != c[bit_reverse(i, LOG_N)])
            return false;

    base.inverse(a.data());
    ntt_nega_inverse(scalar, b.data());
    ntt_nega_inverse(best, d.data());
    hexl.ComputeInverse(c.data(), c.data(), 1, 1);
    return a == input && b == input && c == input && d == input;
}

// User-space core cycles. Wall time alone is misleading here: the clock moves
// with the power state. Only opens on P-cores (generic event on hybrid CPUs).
class CycleCounter {
public:
    CycleCounter() {
        perf_event_attr attr{};
        attr.size = sizeof(attr);
        attr.type = PERF_TYPE_HARDWARE;
        attr.config = PERF_COUNT_HW_CPU_CYCLES;
        attr.exclude_kernel = 1;
        attr.exclude_hv = 1;
        fd_ = (int)syscall(SYS_perf_event_open, &attr, 0, -1, -1, 0);
    }
    ~CycleCounter() {
        if (fd_ >= 0)
            close(fd_);
    }
    CycleCounter(const CycleCounter &) = delete;
    CycleCounter &operator=(const CycleCounter &) = delete;

    uint64_t read_cycles() const {
        uint64_t v = 0;
        if (fd_ < 0 || read(fd_, &v, sizeof(v)) != sizeof(v))
            return 0;
        return v;
    }

private:
    int fd_;
};

struct Timing {
    double us, cycles; // medians per transform; cycles is 0 if unavailable
};

static double median(std::vector<double> &v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

// Runs in-place on its own output, which stays a valid reduced input.
template <class F>
static Timing measure(const CycleCounter &counter, Poly a, F f) {
    using clock = std::chrono::steady_clock;
    constexpr int SAMPLES = 200, ITERS = 10;
    auto warm_end = clock::now() + std::chrono::milliseconds(500);
    while (clock::now() < warm_end)
        f(a.data());

    std::vector<double> us, cycles;
    for (int s = 0; s < SAMPLES; s++) {
        uint64_t c0 = counter.read_cycles();
        auto t0 = clock::now();
        for (int i = 0; i < ITERS; i++)
            f(a.data());
        std::chrono::duration<double, std::micro> dt = clock::now() - t0;
        uint64_t c1 = counter.read_cycles();
        us.push_back(dt.count() / ITERS);
        cycles.push_back((double)(c1 - c0) / ITERS);
    }
    volatile uint64_t sink = a[0];
    (void)sink;
    return {median(us), median(cycles)};
}

static void print_row(const char *op, const char *impl, const Timing &t) {
    if (t.cycles > 0)
        std::printf("%-8s %-6s %12.0f %10.2f %8.2f\n", op, impl, t.cycles,
                    t.us, t.cycles / t.us / 1e3);
    else
        std::printf("%-8s %-6s %12s %10.2f %8s\n", op, impl, "n/a", t.us, "n/a");
}

static const char *hexl_path() {
    // Mirrors the dispatch in hexl/ntt/ntt-internal.cpp for this Q
    if (__builtin_cpu_supports("avx512ifma"))
        return "AVX512-IFMA (52-bit)";
    if (__builtin_cpu_supports("avx512dq"))
        return "AVX512-DQ (64-bit)";
    return "scalar radix-2";
}

// Usage: bench_ntt [cpu]   (default: cpu 0)
int main(int argc, char **argv) {
    int cpu = argc > 1 ? std::atoi(argv[1]) : 0;
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    if (sched_setaffinity(0, sizeof(set), &set) != 0) {
        std::perror("sched_setaffinity");
        return 1;
    }

    Baseline base;
    intel::hexl::NTT hexl(N, Q, base.psi);
    NegaPtr scalar_owner(ntt_nega_create_scalar(N, Q, base.psi), ntt_nega_destroy);
    NegaPtr best_owner(ntt_nega_create(N, Q, base.psi), ntt_nega_destroy);
    const ntt_nega_ctx *scalar = scalar_owner.get(), *best = best_owner.get();
    if (!scalar || !best) {
        std::fprintf(stderr, "ntt_nega_create failed\n");
        return 1;
    }

    std::printf("N = %zu, q = %llu, psi = %llu, cpu = %d\n", N,
                (unsigned long long)Q, (unsigned long long)base.psi, cpu);
    std::printf("Expected HEXL path: %s\n", hexl_path());
    std::printf("ntt_nega best path: %s\n", ntt_nega_impl(best));

    std::mt19937_64 rng(42);
    std::uniform_int_distribution<uint64_t> dist(0, Q - 1);
    Poly input(N);
    bool ok = verify(base, scalar, best, hexl, Poly(N, 0)) && verify(base, scalar, best, hexl, Poly(N, Q - 1));
    for (int t = 0; t < 100 && ok; t++) {
        for (auto &x : input)
            x = dist(rng);
        ok = verify(base, scalar, best, hexl, input);
    }
    std::printf("Outputs match: %s\n\n", ok ? "YES" : "NO");
    if (!ok)
        return 1;

    CycleCounter cc;
    struct Row {
        const char *name;
        Timing fwd, inv;
    };
    const Row rows[] = {
        {"base", measure(cc, input, [&](uint64_t *a) { base.forward(a); }),
         measure(cc, input, [&](uint64_t *a) { base.inverse(a); })},
        {"scalar", measure(cc, input, [&](uint64_t *a) { ntt_nega_forward(scalar, a); }),
         measure(cc, input, [&](uint64_t *a) { ntt_nega_inverse(scalar, a); })},
        {"best", measure(cc, input, [&](uint64_t *a) { ntt_nega_forward(best, a); }),
         measure(cc, input, [&](uint64_t *a) { ntt_nega_inverse(best, a); })},
        {"hexl", measure(cc, input, [&](uint64_t *a) { hexl.ComputeForward(a, a, 1, 1); }),
         measure(cc, input, [&](uint64_t *a) { hexl.ComputeInverse(a, a, 1, 1); })},
    };

    std::printf("%-8s %-6s %12s %10s %8s   (medians)\n", "", "", "cycles", "us", "GHz");
    for (const Row &r : rows)
        print_row("forward", r.name, r.fwd);
    for (const Row &r : rows)
        print_row("inverse", r.name, r.inv);

    const Row &ref = rows[3];
    if (ref.fwd.cycles > 0 && ref.inv.cycles > 0) {
        std::printf("\ncycles relative to hexl (lower is better):\n");
        for (const Row &r : rows)
            if (&r != &ref)
                std::printf("  %-6s forward %.2fx, inverse %.2fx\n", r.name,
                            r.fwd.cycles / ref.fwd.cycles,
                            r.inv.cycles / ref.inv.cycles);
    } else {
        std::printf("\nNo cycle counter on this core; compare us with care.\n");
    }
    return 0;
}
