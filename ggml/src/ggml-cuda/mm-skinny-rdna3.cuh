#pragma once

#include "common-context.cuh"

// one-kernel bf16 x f32 -> f32 matmul for skinny weights (M <= 32 or M == 48) on RDNA3 prompt processing (more than 8 tokens); false when not applicable
bool ggml_cuda_mul_mat_skinny_rdna3(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
