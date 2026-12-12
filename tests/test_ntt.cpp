#include <gtest/gtest.h>
#include <cstring>

#include "mod_arith.h"
#include "ntt.h"

// ── Modular Arithmetic ───────────────────────────────────

TEST(ModArith, AddBasic) {
    EXPECT_EQ(mod_add(1, 2, NTT_MOD), 3u);
}

TEST(ModArith, AddWraparound) {
    EXPECT_EQ(mod_add(NTT_MOD - 1, 1, NTT_MOD), 0u);
}

TEST(ModArith, SubBasic) {
    EXPECT_EQ(mod_sub(5, 3, NTT_MOD), 2u);
}

TEST(ModArith, SubUnderflow) {
    EXPECT_EQ(mod_sub(0, 1, NTT_MOD), NTT_MOD - 1);
}

TEST(ModArith, MulBasic) {
    EXPECT_EQ(mod_mul(3, 7, NTT_MOD), 21u);
}

TEST(ModArith, MulNegOneSquared) {
    EXPECT_EQ(mod_mul(NTT_MOD - 1, NTT_MOD - 1, NTT_MOD), 1u);
}

TEST(ModArith, PowSmall) {
    EXPECT_EQ(mod_pow(2, 10, NTT_MOD), 1024u);
}

TEST(ModArith, PowFermat) {
    EXPECT_EQ(mod_pow(NTT_ROOT, NTT_MOD - 1, NTT_MOD), 1u);
}

TEST(ModArith, InverseFive) {
    uint64_t inv5 = mod_inv(5, NTT_MOD);
    EXPECT_EQ(mod_mul(5, inv5, NTT_MOD), 1u);
}

TEST(ModArith, InverseRoot) {
    uint64_t inv_root = mod_inv(NTT_ROOT, NTT_MOD);
    EXPECT_EQ(mod_mul(NTT_ROOT, inv_root, NTT_MOD), 1u);
}

// ── NTT Roundtrip ────────────────────────────────────────

TEST(NttRoundtrip, ForwardChangesValues) {
    uint64_t a[] = {1, 2, 3, 4, 5, 6, 7, 8};
    uint64_t orig[8];
    std::memcpy(orig, a, sizeof(a));

    ntt_forward(a, 8, NTT_MOD, NTT_ROOT);

    bool changed = false;
    for (size_t i = 0; i < 8; i++) {
        if (a[i] != orig[i]) { changed = true; break; }
    }
    EXPECT_TRUE(changed);
}

TEST(NttRoundtrip, InverseRecoversOriginal) {
    uint64_t a[] = {1, 2, 3, 4, 5, 6, 7, 8};
    uint64_t orig[8];
    std::memcpy(orig, a, sizeof(a));

    ntt_forward(a, 8, NTT_MOD, NTT_ROOT);
    ntt_inverse(a, 8, NTT_MOD, NTT_ROOT);

    for (size_t i = 0; i < 8; i++) {
        EXPECT_EQ(a[i], orig[i]) << "mismatch at index " << i;
    }
}

// ── Polynomial Multiplication ────────────────────────────

TEST(PolyMultiply, ResultLength) {
    uint64_t a[] = {1, 2, 3};
    uint64_t b[] = {4, 5};
    uint64_t result[4];
    size_t len = ntt_multiply(a, 2, b, 1, result, NTT_MOD, NTT_ROOT);
    EXPECT_EQ(len, 4u);
}

TEST(PolyMultiply, MatchesExpected) {
    uint64_t a[] = {1, 2, 3};
    uint64_t b[] = {4, 5};
    uint64_t expected[] = {4, 13, 22, 15};
    uint64_t result[4];
    ntt_multiply(a, 2, b, 1, result, NTT_MOD, NTT_ROOT);

    for (size_t i = 0; i < 4; i++) {
        EXPECT_EQ(result[i], expected[i]) << "mismatch at index " << i;
    }
}

TEST(PolyMultiply, MatchesNaive) {
    uint64_t a[] = {1, 2, 3};
    uint64_t b[] = {4, 5};
    uint64_t ntt_result[4];
    uint64_t naive_result[4] = {};
    ntt_multiply(a, 2, b, 1, ntt_result, NTT_MOD, NTT_ROOT);
    naive_multiply(a, 3, b, 2, naive_result, NTT_MOD);

    for (size_t i = 0; i < 4; i++) {
        EXPECT_EQ(ntt_result[i], naive_result[i]) << "mismatch at index " << i;
    }
}

TEST(PolyMultiply, LargeMatchesNaive) {
    constexpr size_t n = 128;
    uint64_t a[n], b[n];
    for (size_t i = 0; i < n; i++) {
        a[i] = i + 1;
        b[i] = i + 1;
    }

    size_t result_len = 2 * n - 1;
    auto *ntt_result = new uint64_t[result_len];
    auto *naive_result = new uint64_t[result_len]();
    ntt_multiply(a, n - 1, b, n - 1, ntt_result, NTT_MOD, NTT_ROOT);
    naive_multiply(a, n, b, n, naive_result, NTT_MOD);

    for (size_t i = 0; i < result_len; i++) {
        EXPECT_EQ(ntt_result[i], naive_result[i]) << "mismatch at index " << i;
    }

    delete[] ntt_result;
    delete[] naive_result;
}
