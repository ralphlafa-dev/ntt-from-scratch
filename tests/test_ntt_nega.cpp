#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <random>
#include <string>
#include <tuple>
#include <vector>

#include "mod_arith.h"
#include "ntt_nega.h"

using Poly = std::vector<uint64_t>;

static uint64_t find_psi(size_t n, uint64_t q) {
    uint64_t g = 2;
    while (mod_pow(g, (q - 1) / 2, q) != q - 1)
        g++;
    return mod_pow(g, (q - 1) / (2 * n), q);
}

static size_t bit_reverse(size_t x, size_t n) {
    size_t r = 0;
    for (size_t m = 1; m < n; m <<= 1, x >>= 1)
        r = (r << 1) | (x & 1);
    return r;
}

static constexpr uint64_t Q50 = 1125899906826241ULL;    // just below 2^50
static constexpr uint64_t Q62 = 4611686018427322369ULL; // just below 2^62

class NttNega : public testing::TestWithParam<std::tuple<size_t, uint64_t, bool>> {
protected:
    void SetUp() override {
        bool scalar;
        std::tie(n, q, scalar) = GetParam();
        psi = find_psi(n, q);
        ctx = (scalar ? ntt_nega_create_scalar : ntt_nega_create)(n, q, psi);
        ASSERT_NE(ctx, nullptr);
    }
    void TearDown() override { ntt_nega_destroy(ctx); }

    Poly random_poly() {
        std::uniform_int_distribution<uint64_t> dist(0, q - 1);
        Poly a(n);
        for (auto &x : a)
            x = dist(rng);
        return a;
    }

    size_t n = 0;
    uint64_t q = 0, psi = 0;
    ntt_nega_ctx *ctx = nullptr;
    std::mt19937_64 rng{42};
};

TEST_P(NttNega, ForwardMatchesDirectEvaluation) {
    for (const Poly &a : {random_poly(), Poly(n, q - 1)}) {
        Poly f = a;
        ntt_nega_forward(ctx, f.data());
        // A stride keeps the quadratic check cheap for large n
        for (size_t k = 0; k < n; k += std::max<size_t>(1, n / 61)) {
            uint64_t x = mod_pow(psi, 2 * k + 1, q), y = 0;
            for (size_t i = n; i-- > 0;)
                y = mod_add(mod_mul(y, x, q), a[i], q);
            ASSERT_EQ(f[bit_reverse(k, n)], y) << "k = " << k;
        }
    }
}

TEST_P(NttNega, RoundTripAndReducedOutput) {
    for (const Poly &a : {random_poly(), Poly(n, 0), Poly(n, q - 1)}) {
        Poly f = a;
        ntt_nega_forward(ctx, f.data());
        for (uint64_t x : f)
            ASSERT_LT(x, q);
        ntt_nega_inverse(ctx, f.data());
        ASSERT_EQ(f, a);
    }
}

TEST_P(NttNega, MultiplyMatchesSchoolbook) {
    if (n > 1024)
        GTEST_SKIP() << "quadratic reference too slow";
    Poly a = random_poly(), b = random_poly(), want(n, 0);
    for (size_t i = 0; i < n; i++)
        for (size_t j = 0; j < n; j++) {
            uint64_t p = mod_mul(a[i], b[j], q);
            size_t k = (i + j) % n;
            // x^n = -1
            want[k] = i + j < n ? mod_add(want[k], p, q) : mod_sub(want[k], p, q);
        }
    ntt_nega_forward(ctx, a.data());
    ntt_nega_forward(ctx, b.data());
    for (size_t i = 0; i < n; i++)
        a[i] = mod_mul(a[i], b[i], q);
    ntt_nega_inverse(ctx, a.data());
    ASSERT_EQ(a, want);
}

INSTANTIATE_TEST_SUITE_P(
    Sizes, NttNega,
    testing::Combine(testing::Values(2, 4, 8, 16, 256, 1024, 4096),
                     testing::Values(NTT_MOD, Q50, Q62), testing::Bool()));

// Exact agreement with the scalar code, on a deliberately misaligned buffer
TEST(NttNegaIfma, MatchesScalar) {
    std::mt19937_64 rng(7);
    for (size_t n = 8; n <= 8192; n *= 2) {
        // 8192 needs q = 1 (mod 16384), which both primes satisfy
        for (uint64_t q : {(uint64_t)NTT_MOD, Q50}) {
            uint64_t psi = find_psi(n, q);
            ntt_nega_ctx *fast = ntt_nega_create(n, q, psi);
            ntt_nega_ctx *ref = ntt_nega_create_scalar(n, q, psi);
            ASSERT_NE(fast, nullptr);
            ASSERT_NE(ref, nullptr);
            if (std::string(ntt_nega_impl(fast)) == "scalar") {
                ntt_nega_destroy(fast);
                ntt_nega_destroy(ref);
                GTEST_SKIP() << "AVX-IFMA not available";
            }
            for (int round = 0; round < 50; round++) {
                Poly a(n + 1), b;
                // Mix in extremes, where lazy bounds are tightest
                for (auto &x : a)
                    x = round % 2 ? rng() % q : (rng() & 1 ? q - 1 : 0);
                b = a;
                ntt_nega_forward(fast, a.data() + 1);
                ntt_nega_forward(ref, b.data() + 1);
                ASSERT_EQ(a, b) << "forward, n = " << n;
                ntt_nega_inverse(fast, a.data() + 1);
                ntt_nega_inverse(ref, b.data() + 1);
                ASSERT_EQ(a, b) << "inverse, n = " << n;
            }
            ntt_nega_destroy(fast);
            ntt_nega_destroy(ref);
        }
    }
}

// Sizes on both sides of the software prefetch threshold
TEST(NttNegaIfma, LargeSizesMatchScalar) {
    const uint64_t q = 1125899846025217ULL; // 50-bit, q = 1 (mod 2^21)
    std::mt19937_64 rng(11);
    for (size_t n = 1 << 14; n <= 1 << 18; n *= 2) {
        uint64_t psi = find_psi(n, q);
        ntt_nega_ctx *fast = ntt_nega_create(n, q, psi);
        ntt_nega_ctx *ref = ntt_nega_create_scalar(n, q, psi);
        ASSERT_NE(fast, nullptr);
        ASSERT_NE(ref, nullptr);
        Poly a(n);
        for (auto &x : a)
            x = rng() % q;
        Poly b = a;
        ntt_nega_forward(fast, a.data());
        ntt_nega_forward(ref, b.data());
        EXPECT_TRUE(a == b) << "forward, n = " << n;
        ntt_nega_inverse(fast, a.data());
        ntt_nega_inverse(ref, b.data());
        EXPECT_TRUE(a == b) << "inverse, n = " << n;
        ntt_nega_destroy(fast);
        ntt_nega_destroy(ref);
    }
}

TEST(NttNegaIfma, FallsBackToScalar) {
    ntt_nega_ctx *small = ntt_nega_create(4, Q50, find_psi(4, Q50));
    ntt_nega_ctx *big_q = ntt_nega_create(4096, Q62, find_psi(4096, Q62));
    EXPECT_STREQ(ntt_nega_impl(small), "scalar");
    EXPECT_STREQ(ntt_nega_impl(big_q), "scalar");
    ntt_nega_destroy(small);
    ntt_nega_destroy(big_q);
}

TEST(NttNegaCreate, RejectsBadParameters) {
    uint64_t psi = find_psi(8, Q50);
    EXPECT_EQ(ntt_nega_create(0, Q50, psi), nullptr);
    EXPECT_EQ(ntt_nega_create(1, Q50, psi), nullptr);
    EXPECT_EQ(ntt_nega_create(12, Q50, psi), nullptr);
    EXPECT_EQ(ntt_nega_create(16, Q50, psi), nullptr); // order 16, needs 32
    EXPECT_EQ(ntt_nega_create(8, Q50, 1), nullptr);
    EXPECT_EQ(ntt_nega_create(8, 1ULL << 62, psi), nullptr);
    ntt_nega_destroy(nullptr);
}
