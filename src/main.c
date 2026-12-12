#include "mod_arith.h"
#include "ntt.h"
#include <stdio.h>
#include <string.h>

static void print_poly(const char *label, const uint64_t *p, size_t len) {
  printf("%s = [", label);
  for (size_t i = 0; i < len; i++) {
    printf("%lu", p[i]);
    if (i + 1 < len)
      printf(", ");
  }
  printf("]\n");
}

int main(void) {
  printf("=== NTT Polynomial Multiplication ===\n");
  printf("Prime p = %llu, primitive root g = %llu\n\n", NTT_MOD, NTT_ROOT);

  // a(x) = 1 + 2x + 3x^2  (coefficients: [1, 2, 3])
  // b(x) = 4 + 5x          (coefficients: [4, 5])
  // a * b = 4 + 13x + 22x^2 + 15x^3
  uint64_t a[] = {1, 2, 3};
  uint64_t b[] = {4, 5};
  size_t deg_a = 2; // degree of a
  size_t deg_b = 1; // degree of b

  print_poly("a(x)", a, deg_a + 1);
  print_poly("b(x)", b, deg_b + 1);

  // NTT multiplication
  uint64_t ntt_result[deg_a + deg_b + 1];
  size_t result_len =
      ntt_multiply(a, deg_a, b, deg_b, ntt_result, NTT_MOD, NTT_ROOT);
  print_poly("\nNTT  a*b", ntt_result, result_len);

  // Naive multiplication for comparison
  uint64_t naive_result[deg_a + deg_b + 1];
  memset(naive_result, 0, sizeof(naive_result));
  naive_multiply(a, deg_a + 1, b, deg_b + 1, naive_result, NTT_MOD);
  print_poly("Naive a*b", naive_result, result_len);

  // Verify
  int match = 1;
  for (size_t i = 0; i < result_len; i++) {
    if (ntt_result[i] != naive_result[i]) {
      match = 0;
      break;
    }
  }
  printf("\nResults match: %s\n", match ? "YES" : "NO");

  return match ? 0 : 1;
}
