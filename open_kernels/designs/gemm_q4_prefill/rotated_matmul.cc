// Reuse the native BF16/FP32 microkernel, with one C tile per token slab.
#define DIM_M 32
#define DIM_K 64
#define DIM_N 32
#define bf16_f32_ONLY
#include "mm.cc"

extern "C" void rotated_matmul(bfloat16 *w, bfloat16 *x, float *y) {
  // Keep the calls sequential and out of line; the two accumulators never alias.
  [[clang::noinline]] matmul_bf16_f32(w, x, y);
  [[clang::noinline]] matmul_bf16_f32(w, x + DIM_K * DIM_N, y + DIM_M * DIM_N);
}

extern "C" void rotated_zero(float *y) {
  zero_vectorized<float, 2 * DIM_M, DIM_N>(y);
}
